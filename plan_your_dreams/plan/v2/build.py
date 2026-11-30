"""A measured reading (page px) -> plan.json (metres, the PlanSpec contract).

Code decides the geometry, the reading the meaning: walls keep their snapped centrelines and measured thickness,
openings sit on their host wall, rooms keep their rebuilt polygons, fixtures are snapped against the nearest wall
face (the same placement reader v1 uses). Entries the checks held back are left out and stay in `questions` with
the entry they would add. Columns, beams and shafts that do not fit inside one room (against a wall, a shaft of its
own) go to `x_structure` for the builder, so they are not lost.
"""

from __future__ import annotations

import math
import re
from typing import Any

from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

from plan_your_dreams import spec
from plan_your_dreams.core import geom
from plan_your_dreams.plan import vocab
from plan_your_dreams.plan.pipeline import place_symbols, repair

DEFAULT_CEILING = 2.6
DEFAULT_DOOR = 2.1  # m: an interior door's height when the sheet prints none
DEFAULT_SILL = 0.9  # m: a window with a sill, when the sheet gives no height
DEFAULT_WINDOW = 1.2  # m: that window's glass height
DEFAULT_RAILING = 1.0  # m: a balcony railing, when the sheet prints none
LOWERED_DROP = 0.3  # m: a lowered ceiling with no printed height sits this far under the ceiling
DEFAULT_BEAM_DEPTH = 0.3  # m
SCREEN_HEIGHT = 1.8  # m: a privacy screen between balconies
VENT_Z = 1.2  # m: a wall-mounted ventilation unit's base, when the legend gives none
VENT_H = 0.8  # m: its height
KITCHEN_DEPTH = 0.62  # m: a worktop run's depth (kinds.json kitchen_run)
WALL_LIGHT_OVER = 1.8  # m: a wall light over a mirror or basin, when the legend gives no height
HEATING = {"underfloor", "radiators", "convector_pits", "mixed", "unknown"}


def _id(text: str, used: set[str], prefix: str = "r") -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", (text or "").lower()).strip("_-") or prefix
    if not s[0].isalnum():
        s = f"{prefix}{s}"
    out, n = s, 2
    while out in used:
        out, n = f"{s}_{n}", n + 1
    used.add(out)
    return out


PID_PREFIX = {"walls": ("w", "rl"), "railings": ("rl", "w"), "doors": ("d",), "windows": ("g",)}


def plan_id(rid: Any, key: str, used: set[str] | None = None, fallback: str = "") -> str:
    """the plan.json id of a reading element: its reading id (made a safe id, with its kind's letter in front when it
    has none), so ids stay the same when another element is removed, held or added; the check pages before and after
    an answer label the same things alike. `used` (mutated) keeps ids unique."""
    s = re.sub(r"[^a-z0-9_-]+", "_", str(rid or "").lower()).strip("_-")
    if not s or s == "none":
        s = fallback or PID_PREFIX.get(key, ("x",))[0]
    if not s.startswith(PID_PREFIX.get(key, (s[:1],))):
        s = f"{PID_PREFIX.get(key, ('x',))[0]}_{s}"
    if used is None:
        return s
    out, n = s, 2
    while out in used:
        out, n = f"{s}_{n}", n + 1
    used.add(out)
    return out


def to_plan(
    rd: dict,
    px_per_m: float,
    *,
    source: dict | None = None,
    questions: list[dict] | None = None,
    scale_method: str | None = None,
) -> tuple[dict, list[str]]:
    """(plan.json, what was left out to make it valid)."""
    walls_px = [w for w in rd.get("walls") or [] if w.get("a") is not None and w.get("b") is not None]
    xs = [p[0] for w in walls_px for p in (w["a"], w["b"])] or [0.0]
    ys = [p[1] for w in walls_px for p in (w["a"], w["b"])] or [0.0]
    ox, oy = min(xs) - 0.5 * px_per_m, max(ys) + 0.5 * px_per_m  # a margin keeps every coordinate positive
    k = px_per_m

    def m(p: Any) -> tuple[float, float]:
        return (round((float(p[0]) - ox) / k, 4), round((oy - float(p[1])) / k, 4))

    st = rd.get("storey") or {}
    ch = st.get("ceiling_height_m")
    ceiling = float(ch) if isinstance(ch, int | float) and 2.0 <= ch <= 4.5 else DEFAULT_CEILING
    heating = str(st.get("heating") or "unknown").lower().replace(" ", "_")
    # the defaults register: every fact that changes what renders, with its value and where it came from
    defaults: list[dict] = []

    def register(field: str, value: Any, source: str, evidence: str = "", impact: float = 0.5) -> None:
        defaults.append({"field": field, "value": value, "source": source, "evidence": evidence,
                         "impact": impact})  # fmt: skip

    printed_ch = isinstance(ch, int | float) and 2.0 <= ch <= 4.5
    register("storey.ceiling_height", ceiling, "printed" if printed_ch else "default",
             str(st.get("ceiling_evidence") or "") if printed_ch else "not printed", 0.7)  # fmt: skip
    fl = st.get("floor_level")
    try:
        floor_level = int(fl) if fl is not None and str(fl).strip() not in ("", "None") else None
    except (TypeError, ValueError):
        floor_level = None
    register("storey.floor_level", floor_level, "printed" if floor_level is not None else "unknown",
             str(st.get("floor_level_evidence") or ""), 0.7)  # fmt: skip
    dh = st.get("door_height_m")
    door_h = float(dh) if isinstance(dh, int | float) and 1.9 <= dh <= min(3.2, ceiling) else min(DEFAULT_DOOR, ceiling)
    printed_dh = isinstance(dh, int | float) and 1.9 <= dh <= min(3.2, ceiling)
    register("openings.door.height", door_h, "printed" if printed_dh else "default", "" if printed_dh else
             "not printed", 0.5)  # fmt: skip
    full = [o for o in rd.get("windows") or [] if _is_full(o)]
    heads = [h for h in (_full_band(o, ceiling, door_h)[1] for o in full) if h >= 1.8]
    glass_head = max(heads) if heads else None  # a glass door in a full-height facade reaches the same head
    plan: dict[str, Any] = {
        "schema": spec.tag("plan"),
        "source": {**(source or {}), "px_per_m": round(k, 4), "origin_px": [round(ox, 2), round(oy, 2)]},
        "storey": {
            "ceiling_height": ceiling,
            "heating": heating if heating in HEATING else "unknown",
            **({"floor_level": floor_level} if floor_level is not None else {}),
        },
        "walls": [],
        "openings": [],
        "rooms": [],
        "fixtures": [],
        "points": [],
        "unknowns": [],
        "questions": list(questions or []),
    }
    if ceiling == DEFAULT_CEILING and ch is None:
        plan["unknowns"].append({"field": "storey.ceiling_height", "value": ceiling, "reason": "not printed: default"})
    plan["unknowns"].append({"field": "source.px_per_m", "value": round(k, 3), "reason": f"scale from {scale_method}"})

    # walls (ids from the reading's, so an element keeps its id when another one is removed or held)
    wid_used: set[str] = set()
    for i, w in enumerate(walls_px):
        kind = vocab.wall_kind(w.get("type", ""))
        screen = _has_word(w.get("type", ""), ("screen", "privacy"))
        if screen:
            kind = "railing"
        sure = w.get("sure") is not False
        plan["walls"].append(
            {
                "id": plan_id(w.get("id"), "walls", wid_used, f"w{i + 1}"),
                "a": list(m(w["a"])),
                "b": list(m(w["b"])),
                "thickness": round(max(0.05, float(w.get("thickness_px") or 0.1 * k) / k), 3),
                "kind": kind,
                **({"height": None} if kind not in ("railing", "parapet", "low") else {}),
                **({"height": SCREEN_HEIGHT, "x_screen": True} if screen else {}),
                "prov": {
                    "src": "vision",
                    "conf": (0.9 if w.get("snapped") else 0.7) if sure else 0.4,
                    "note": "snapped to the drawn wall" if w.get("snapped") else "as read",
                },
            }
        )
    for w in plan["walls"]:
        if w.get("height", 0) is None:
            del w["height"]
    # railings, privacy screens and parapets: low or see-through walls at the height the sheet prints
    for j, r in enumerate(rd.get("railings") or []):
        if r.get("a") is None or r.get("b") is None or r.get("held"):
            continue
        rk = vocab.words(str(r.get("kind") or "railing"))
        screen = any(x in rk for x in ("screen", "privacy"))
        parapet = "parapet" in rk or "low_wall" in rk
        h = r.get("height_m")
        given = isinstance(h, int | float) and 0.3 <= h <= 3.0
        height = float(h) if given else (SCREEN_HEIGHT if screen else DEFAULT_RAILING)
        wid = plan_id(r.get("id"), "railings", wid_used, f"rl{j + 1}")
        plan["walls"].append({
            "id": wid, "a": list(m(r["a"])), "b": list(m(r["b"])),
            "thickness": 0.2 if parapet else 0.05, "kind": "parapet" if parapet else "railing", "height": height,
            **({"x_screen": True} if screen else {}),
            "prov": {"src": "vision", "conf": 0.7, "note": str(r.get("evidence") or "")[:120]},
        })  # fmt: skip
        what = "privacy screen" if screen else "parapet" if parapet else "railing"
        register(f"walls.{wid}.height", height, "printed" if given else "default",
                 str(r.get("evidence") or "") if given else f"{what}: no height printed", 0.5)  # fmt: skip

    # rooms (ids from the reading's labels; the reading's ids are mapped for doors and fixtures)
    used: set[str] = set()
    rid: dict[str, str] = {}
    # lowered ceilings by room: the reader names the room by its id or its label
    lowered = {
        vocab.words(str(x.get("room"))): x.get("height_m")
        for x in rd.get("lowered_ceilings") or []
        if isinstance(x, dict) and x.get("room")
    }
    for r in rd.get("rooms") or []:
        pts = [m(q) for q in r.get("polygon") or []]
        if len(pts) < 3:
            continue
        poly = Polygon(pts).buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.is_empty or poly.area < 0.2:
            continue
        poly = orient(poly.simplify(0.01))
        new = _id(str(r.get("id", "")), used)
        rid[str(r.get("id", ""))] = new
        room: dict[str, Any] = {
            "id": new,
            "name": str(r.get("id", "")).replace("_", " "),
            "kind": vocab.room_kind(r.get("type", ""), r.get("id", "")),
            "polygon": [[round(x, 3), round(y, 3)] for x, y in list(poly.exterior.coords)[:-1]],
            "prov": {"src": "vision", "conf": 0.8 if r.get("polygon_read") else 0.6},
        }
        if r.get("outdoor") or room["kind"] in ("balcony", "terrace", "garden", "loggia"):
            room["outdoor"] = True
        pa = r.get("printed_area_m2")
        if isinstance(pa, int | float) and pa > 0:
            room["printed_area"] = float(pa)
        keys = (vocab.words(str(r.get("id", ""))), vocab.words(str(r.get("label", ""))))
        low_key = next((k for k in keys if k in lowered), None)
        if low_key is not None:
            h = lowered[low_key]
            room["ceiling_height"] = (
                float(h) if isinstance(h, int | float) and 1.8 <= h < ceiling else ceiling - LOWERED_DROP
            )
            given = isinstance(h, int | float) and 1.8 <= h < ceiling
            register(f"rooms.{new}.ceiling_height", round(room["ceiling_height"], 3), "printed" if given else "default",
                     "" if given else f"lowered ceiling drawn, height not printed: {LOWERED_DROP:g} m under the "
                     "ceiling", 0.5)  # fmt: skip
            if not isinstance(h, int | float):
                plan["unknowns"].append(
                    {
                        "field": f"rooms.{new}.ceiling_height",
                        "value": room["ceiling_height"],
                        "reason": "lowered, height not printed",
                    }
                )
        plan["rooms"].append(room)
    # an outline around several rooms (a unit's total) is not a room
    polys0 = {r["id"]: Polygon(r["polygon"]) for r in plan["rooms"]}
    outlines = {
        k for k, p in polys0.items()
        if sum(1 for j, q in polys0.items() if j != k and q.area > 0 and p.intersection(q).area > 0.8 * q.area) >= 2
    }  # fmt: skip
    plan["rooms"] = [r for r in plan["rooms"] if r["id"] not in outlines]
    # rooms reach the wall faces (the raster and the simplification leave a hairline), and never overlap:
    # later ones give way
    solid = unary_union([geom.wall_footprint(w) for w in plan["walls"] if w["kind"] != "railing"])
    taken: list[Polygon] = []
    for room in plan["rooms"]:
        p = Polygon(room["polygon"]).buffer(0)
        if not room.get("outdoor"):
            p = p.buffer(0.04, join_style="mitre").difference(solid)
        for t in taken:
            p = p.difference(t.buffer(0.005))
        p = p.buffer(0)
        if p.geom_type in ("MultiPolygon", "GeometryCollection"):
            parts = [g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"]
            if not parts:
                room["polygon"] = []
                continue
            p = max(parts, key=lambda g: g.area)
        if p.is_empty:
            room["polygon"] = []
            continue
        pts = _rounded(orient(p.simplify(0.005)))
        if pts is None:
            room["polygon"] = []
            continue
        room["polygon"] = pts
        taken.append(Polygon(pts))
    plan["rooms"] = [r for r in plan["rooms"] if len(r["polygon"]) >= 3 and Polygon(r["polygon"]).area >= 0.2]
    if outlines:
        plan["unknowns"].append(
            {"field": "rooms", "value": sorted(outlines), "reason": "outlines around several rooms: left out"}
        )

    # openings on their host wall
    walls = plan["walls"]

    def host(pt: tuple[float, float], reach: float) -> tuple[dict, float] | None:
        best = None
        for w in walls:
            a, b = w["a"], w["b"]
            L = math.dist(a, b)
            if L < 1e-6:
                continue
            u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
            s = (pt[0] - a[0]) * u[0] + (pt[1] - a[1]) * u[1]
            off = abs((pt[0] - a[0]) * u[1] - (pt[1] - a[1]) * u[0]) - w["thickness"] / 2
            if -0.05 <= s <= L + 0.05 and off <= reach and (best is None or off < best[2]):
                best = (w, min(max(s, 0.0), L), off)
        return (best[0], best[1]) if best else None

    def blocked(w: dict) -> list[tuple[float, float]]:
        """stretches of wall w (distance from a) where another wall meets it: an opening may not cross them."""
        out = []
        line = LineString([w["a"], w["b"]])
        for w2 in walls:
            if w2["id"] == w["id"]:
                continue
            for end in (w2["a"], w2["b"]):
                if line.distance(Point(end)) <= w["thickness"] / 2 + 0.02:
                    t = line.project(Point(end))
                    out.append((t - w2["thickness"] / 2 - 0.02, t + w2["thickness"] / 2 + 0.02))
        return out

    def clear(w: dict, s: float, width: float, min_width: float) -> tuple[float, float]:
        """the opening's centre and width fitted into the free stretch of its wall nearest it (between the walls
        that meet it and the wall's ends): a model or the snap often puts a door's edge on the wall it meets."""
        L = math.dist(w["a"], w["b"])
        free, x = [], 0.0
        for b0, b1 in sorted(blocked(w)):
            if b0 > x:
                free.append((x, min(b0, L)))
            x = max(x, b1)
        if x < L:
            free.append((x, L))
        free = [(a, b) for a, b in free if b - a >= min_width]
        if not free:
            return s, width
        a, b = min(free, key=lambda f: 0.0 if f[0] <= s <= f[1] else min(abs(s - f[0]), abs(s - f[1])))
        if abs(s - min(max(s, a), b)) > 0.5:  # the nearest free stretch is too far: not this door's place
            return s, width
        width = min(width, b - a)
        s = min(max(s, a + width / 2), b - width / 2)
        return s, width

    n = 0
    op_used: set[str] = set()
    lost: list[str] = []
    for o in rd.get("doors") or []:
        if o.get("at") is None or o.get("held"):
            continue
        h = host(m(o["at"]), 0.15)
        if h is None and o.get("confirmed"):  # a confirmed door with no wall around it gets a short one
            walls.append(_stub_wall(walls, m(o["at"]), float(o.get("width_px") or 0.85 * k) / k, wid_used))
            h = host(m(o["at"]), 0.15)
        if h is None:
            lost.append(f"door at {m(o['at'])} has no wall within 0.15 m: left out")
            continue
        w, s = h
        width = float(o.get("width_px") or 0.85 * k) / k
        width = min(max(width, 0.5), 2.5)
        s, width = clear(w, s, width, 0.6)
        kind = vocab.door_kind(o.get("kind", ""))
        n += 1
        op: dict[str, Any] = {
            "id": plan_id(o.get("id"), "doors", op_used, f"d{n}"),
            "wall": w["id"],
            "kind": kind,
            "at": round(s, 3),
            "width": round(width, 3),
            "height": _door_height(o, kind, door_h, ceiling, glass_head),
            "sill": 0.0,
            "prov": {"src": "vision", "conf": 0.9 if o.get("snapped") else 0.6},
        }
        if kind in geom.DOOR_KINDS or kind == "glass_door":
            sw = rid.get(str(o.get("swings_into", "")), "outside" if o.get("swings_into") == "outside" else None)
            hinge, hsrc = _hinge(o, w, s, m)
            op["door"] = {"hinge": hinge, "swing": sw or "outside"}
            if kind != "double_door":
                register(f"openings.{op['id']}.hinge", hinge, hsrc[0], hsrc[1], 0.3)
        plan["openings"].append(op)
    for o in rd.get("windows") or []:
        if o.get("held"):
            continue
        a, b = m(o["a"]), m(o["b"])
        h = host(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), 0.2)
        if h is None:
            continue
        w, s = h
        wa, wb = w["a"], w["b"]
        L = math.dist(wa, wb)
        u = ((wb[0] - wa[0]) / L, (wb[1] - wa[1]) / L)
        s0, s1 = sorted((p[0] - wa[0]) * u[0] + (p[1] - wa[1]) * u[1] for p in (a, b))
        s0, s1 = max(0.0, s0), min(L, s1)
        # a window read across the end of a wall that meets the facade is two windows, one either side of it
        pieces = [(s0, s1)]
        for b0, b1 in sorted(blocked(w)):
            pieces = [q for a0, a1 in pieces for q in ((a0, min(a1, b0)), (max(a0, b1), a1)) if q[1] - q[0] > 0]
        sill, height, band_src = _glazing_band(o, ceiling, door_h)
        n_piece = 0
        for p0, p1 in pieces:
            if p1 - p0 < 0.2:
                continue
            n += 1
            n_piece += 1
            gid = plan_id(o.get("id"), "windows", None, f"g{n}")
            gid = plan_id(gid if n_piece == 1 else f"{gid}_{n_piece}", "windows", op_used)
            plan["openings"].append(
                {
                    "id": gid,
                    "wall": w["id"],
                    "kind": "window",
                    "at": round((p0 + p1) / 2, 3),
                    "width": round(p1 - p0, 3),
                    "height": height,
                    "sill": sill,
                    "prov": {"src": "vision", "conf": 0.7},
                }
            )
            # where the glass starts and ends are two facts: one printed leaves the other a default, asked
            register(f"openings.{gid}.sill", sill, *band_src["sill"], 0.85)
            register(f"openings.{gid}.head", round(sill + height, 3), *band_src["head"], 0.85 if _is_full(o) else 0.6)
    _trim_windows(plan)
    first = {d["field"]: d for d in defaults}
    for o in plan["openings"]:  # the pieces a door cut a window into (g5_2) share the first piece's facts
        base = o.get("x_piece_of")
        for part in ("sill", "head") if base else ():
            e = first.get(f"openings.{base}.{part}")
            if e:
                register(f"openings.{o['id']}.{part}", e["value"], e["source"], e["evidence"], e["impact"])
        o.pop("x_piece_of", None)
    _fix_swings(plan)

    # fixtures, structure, light points (ids from the reading's: b1 -> b1_beam, f3 -> f3_toilet)
    syms = []
    structure = []
    sids = rd.get("struct_ids") or {}
    for key, kind in (("columns", "column"), ("beams", "beam"), ("shafts", "shaft")):
        names = sids.get(key) or []
        for i, b in enumerate(rd.get(key) or []):
            if isinstance(b, list | tuple) and len(b) >= 4:
                structure.append((kind, b, True, names[i] if i < len(names) else f"{key[0]}{i + 1}"))
    structure, merged = _merge_nested(structure)
    lost += merged
    for f in rd.get("fixtures") or []:
        kind = vocab.fixture_kind(f.get("kind", ""))
        if not kind or f.get("held") or not isinstance(f.get("box"), list | tuple) or len(f["box"]) < 4:
            continue
        if kind in vocab.STRUCTURE:
            structure.append((kind, f["box"], f.get("sure") is not False, str(f.get("id") or kind)))
            continue
        bm = _fit_box(plan, f["box"], m)
        extra = _fixture_extra(f, kind, rd.get("fixtures") or [])
        for piece in _kitchen_runs(plan, bm) if kind == "kitchen_run" else [bm]:
            syms.append({"what": "fixture", "kind": kind, "box": piece, "call": None, "rid": f.get("id"), **extra})
    notes: list[dict] = []
    for sym in syms:  # one at a time, so a fixture that does not fit gets a second try clipped to its room
        n0, k0 = len(plan["fixtures"]), len(notes)
        _place_one(plan, sym, notes, n0, k0)
    fx_used: set[str] = set()
    for i, fx in enumerate(plan["fixtures"], 1):
        fx["id"] = _id(f"{fx.pop('x_rid', None) or f'f{i}'}_{fx['kind']}", fx_used, "f")
    for fx in plan["fixtures"]:
        z = (fx.get("box") or {}).get("z")
        if fx["kind"] == "boiler" and "ventilation" in str(fx.get("desc", "")):
            why = "legend height" if fx.get("x_z_printed") else "wall-mounted unit, no height in the legend"
            register(f"fixtures.{fx['id']}.z", z, "printed" if fx.get("x_z_printed") else "default", why, 0.3)
        fx.pop("x_z_printed", None)
    polys = geom.room_polygons(plan)
    xs_: list[dict] = []
    depth_of = {str(x.get("id")): x.get("depth_m") for x in rd.get("beam_info") or [] if isinstance(x, dict)}
    for kind, b, _sure, sid in structure:
        p0, p1 = m((b[0], b[1])), m((b[2], b[3]))
        x0, x1 = sorted((p0[0], p1[0]))
        y0, y1 = sorted((p0[1], p1[1]))
        if x1 - x0 < 0.03 or y1 - y0 < 0.03:
            continue
        pid = _id(f"{sid}_{kind}", fx_used, "s")
        depth = DEFAULT_BEAM_DEPTH
        if kind == "beam":
            dm = depth_of.get(sid)
            given = isinstance(dm, int | float) and 0.1 <= dm <= 1.2
            depth = float(dm) if given else DEFAULT_BEAM_DEPTH
            register(f"fixtures.{pid}.depth", depth, "printed" if given else "default",
                     "" if given else "not printed", 0.6)  # fmt: skip
        size = [round(x1 - x0, 3), round(y1 - y0, 3), depth if kind == "beam" else ceiling]
        bx = {"at": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3)], "size": size, "facing": 90.0}
        if kind == "beam":
            bx["z"] = round(ceiling - depth, 3)
        room = geom.room_at(plan, tuple(bx["at"]), polys)
        fits = room != "outside" and polys[room].buffer(0.06).contains(geom.box_polygon(bx))
        item = {"id": pid, "kind": kind, "box": bx, "prov": {"src": "vision", "conf": 0.8}}
        if fits:
            plan["fixtures"].append({**item, "room": room})
        else:
            xs_.append({**item, "room": room})
    if xs_:
        plan["x_structure"] = xs_
    pt_used: set[str] = set()
    for i, p in enumerate(rd.get("light_points") or []):
        if p.get("at") is None or p.get("held"):
            continue
        kind = vocab.light_kind(p.get("kind", ""))
        at = _light_spot(m(p.get("snapped_at") or p["at"]), rid.get(str(p.get("room"))), polys)
        if at is None:
            lost.append(f"light point at {m(p['at'])} lies in no room: left out")
            continue
        room = geom.room_at(plan, at, polys, tol=0.1)
        pt: dict[str, Any] = {
            "id": _id(str(p.get("id") or f"p{i + 1}"), pt_used, "p"),
            "kind": kind,
            "at": [round(at[0], 3), round(at[1], 3)],
            "room": room,
            "prov": {"src": "vision", "conf": 0.6},
        }
        if p.get("serves"):
            pt["serves"] = str(p["serves"])
            _at_host(plan, pt)
        if isinstance(p.get("height_m"), int | float):
            pt["height"] = float(p["height_m"])
        plan["points"].append(pt)
    removed = repair(plan)
    for fx in plan["fixtures"]:
        fx.pop("x_z_printed", None)
    plan["x_defaults"] = defaults
    return plan, lost + removed + [n["detail"] for n in notes]


def _place_one(plan: dict, sym: dict, notes: list[dict], n0: int, k0: int) -> None:
    """one fixture placed against its wall; if it does not fit, again clipped to its room, else as drawn. The
    reading's mounting words and height go onto the placed fixture (`desc`, `box.z`)."""
    base = {k: sym[k] for k in ("what", "kind", "box", "call")}
    place_symbols(plan, [base], lambda p: p, notes)  # boxes are in metres already
    if len(plan["fixtures"]) == n0:
        clipped = _clip_to_room(plan, sym["box"])
        if clipped is not None:
            place_symbols(plan, [{**base, "box": clipped}], lambda p: p, [])
            if len(plan["fixtures"]) == n0:
                _place_as_drawn(plan, sym["kind"], clipped)  # pushing it to a wall took it out of its room
            if len(plan["fixtures"]) > n0:
                del notes[k0:]
    if len(plan["fixtures"]) > n0:
        fx = plan["fixtures"][-1]
        if sym.get("rid"):
            fx["x_rid"] = str(sym["rid"])
        if sym.get("desc"):
            fx["desc"] = sym["desc"]
        if sym.get("z") is not None:
            fx["box"]["z"] = round(float(sym["z"]), 3)
        if sym.get("height") is not None:
            fx["box"]["size"][2] = round(float(sym["height"]), 3)
        if sym.get("z_printed"):
            fx["x_z_printed"] = True


def _fixture_extra(f: dict, kind: str, fixtures: list[dict]) -> dict:
    """what the reading says about a fixture beyond its box: mounting words for `desc`, a ventilation unit's height
    on the wall, a dryer stacked on the washer."""
    note = str(f.get("note") or "")
    words = vocab.words(f"{f.get('kind', '')} {note}")
    mount = str(f.get("mount") or "").lower()
    desc = []
    if ("wall" in mount and "hung" in mount) or "wall_hung" in words or "wall_mounted" in words:
        desc.append("wall-hung")
    elif mount == "floor":
        desc.append("floor-standing")
    out: dict[str, Any] = {}
    h = f.get("height_m")
    if kind == "boiler" and any(x in words for x in ("ventilation", "heat_recovery", "mvhr", "hrv", "wtw")):
        desc.append("ventilation unit (heat recovery), wall-mounted")
        given = isinstance(h, int | float) and 0.3 <= h <= 2.5
        out.update(z=float(h) if given else VENT_Z, height=VENT_H, z_printed=given)
    if kind == "washer":
        stacked = "stack" in words or any(
            vocab.fixture_kind(x.get("kind", "")) == "dryer" and _touch(x.get("box"), f.get("box")) for x in fixtures
        )
        if stacked or "dryer" in words:
            desc.append("washer with a dryer stacked on top")
            out["height"] = 1.7
    if note and not desc:
        desc.append(note[:80])
    if desc:
        out["desc"] = "; ".join(desc)
    return out


def _touch(a: Any, b: Any) -> bool:
    """two px boxes that overlap or touch (a dryer drawn on the washer's spot)."""
    try:
        pa = box(min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3]))
        pb = box(min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))
    except (TypeError, IndexError, ValueError):
        return False
    return bool(pa.buffer(5).intersects(pb))


def _is_full(o: dict) -> bool:
    """glazing the reading calls full height (glass down to the floor or a low step, as in a glass facade)."""
    g = str(o.get("glazing") or "").lower()
    return g == "full_height" or (not g and bool(o.get("floor_to_ceiling")))


Band = dict[str, tuple[str, str]]  # "sill" / "head" -> (source, evidence)


def _full_band(o: dict, ceiling: float, door_h: float) -> tuple[float, float, Band]:
    """(sill, head, {"sill": (source, evidence), "head": ...}) of full-height glass. Real full-height glazing has a
    frame at both ends, so without heights from the sheet or an answer it runs from `geom.FULL_GLASS_SILL` to
    `FULL_GLASS_HEAD_GAP` under the ceiling, never lower than the doors. The owner may say "to the ceiling"
    (`to_ceiling`: the head at the ceiling, the sill as printed or 0) or give heights. Each end has its own source: a
    printed sill says nothing about the head, which stays a default (and is asked)."""
    s_m, h_m = o.get("sill_m"), o.get("head_m")
    s_ok = isinstance(s_m, int | float) and 0 <= s_m <= 0.5
    h_ok = isinstance(h_m, int | float) and 1.0 <= h_m <= ceiling
    s_src = ("printed", "glass foot from the sheet") if s_ok else None
    if o.get("to_ceiling") is True:
        sill = float(s_m) if s_ok else 0.0
        return sill, ceiling, {"sill": s_src or ("user", "full-height glass to the floor and the ceiling"),
                               "head": ("user", "full-height glass to the ceiling")}  # fmt: skip
    sill = float(s_m) if s_ok else geom.FULL_GLASS_SILL
    head = float(h_m) if h_ok else min(ceiling, max(ceiling - geom.FULL_GLASS_HEAD_GAP, door_h))
    gap = round(ceiling - head, 3)
    return (
        sill,
        head,
        {
            "sill": s_src or ("default", f"full-height glass: frame {sill:g} m at the foot (not printed)"),
            "head": ("printed", "glass top from the sheet")
            if h_ok
            else ("default", f"full-height glass: top {gap:g} m under the ceiling, a frame above it (not printed)"),
        },
    )


def _glazing_band(o: dict, ceiling: float, door_h: float = DEFAULT_DOOR) -> tuple[float, float, Band]:
    """(sill, glass height, {"sill": (source, evidence), "head": ...}) of a stretch of glazing: the heights the sheet
    gives, else (full height glass) a frame at both ends (`_full_band`), else a window on a 0.9 m sill. Each end has
    its own source: one printed height leaves the other a default."""
    g = str(o.get("glazing") or "").lower()
    s_m, h_m = o.get("sill_m"), o.get("head_m")
    s_ok = isinstance(s_m, int | float) and 0 <= s_m <= 1.5
    h_ok = isinstance(h_m, int | float) and 1.0 <= h_m <= ceiling
    if _is_full(o):
        sill, head, src = _full_band(o, ceiling, door_h)
    else:
        sill = float(s_m) if s_ok else DEFAULT_SILL
        h_ok = h_ok and h_m > sill + 0.3
        head = float(h_m) if h_ok else min(sill + DEFAULT_WINDOW, ceiling - 0.1)
        none = "window with a sill: no heights printed" if g == "window" else "glazing type not read"
        src = {
            "sill": ("printed", "heights from the sheet") if s_ok else ("default", none),
            "head": ("printed", "heights from the sheet")
            if h_ok
            else ("default", none if not s_ok else f"window top: {DEFAULT_WINDOW:g} m of glass over the sill"),
        }
    return round(sill, 3), round(max(0.3, head - sill), 3), src


def _door_height(o: dict, kind: str, door_h: float, ceiling: float, glass_head: float | None) -> float:
    """a door's height: printed for it, else a glass door to the head of its full-height facade, else the storey's
    door height."""
    h = o.get("height_m")
    if isinstance(h, int | float) and 1.8 <= h <= ceiling:
        return round(float(h), 3)
    if kind in ("glass_door", "sliding_door"):
        return round(glass_head if glass_head else max(door_h, min(2.3, ceiling)), 3)
    return round(door_h, 3)


def _hinge(o: dict, w: dict, s: float, m: Any) -> tuple[str, tuple[str, str]]:
    """which end of its opening a door turns on ("a": the end nearer the wall's a), and where that came from: the
    reader's `hinge_at` (the frame post at the centre of the swing arc, page px) projected onto the wall, else "a" as
    a default. `s` is the opening's centre along the wall (m)."""
    p = o.get("hinge_at")
    try:
        q = m(p)
    except (TypeError, ValueError, IndexError):
        return "a", ("default", "hinge side not read")
    L = math.dist(w["a"], w["b"]) or 1.0
    u = ((w["b"][0] - w["a"][0]) / L, (w["b"][1] - w["a"][1]) / L)
    t = (q[0] - w["a"][0]) * u[0] + (q[1] - w["a"][1]) * u[1]
    if abs(t - s) < 0.05:  # on the centre: it names no end
        return "a", ("default", "hinge side not read")
    sure = o.get("hinge_sure") is not False
    return ("a" if t < s else "b"), (
        "reader" if sure else "default",
        "from the swing arc" + ("" if sure else " (unsure)"),
    )


def _has_word(text: Any, keys: tuple[str, ...]) -> bool:
    w = vocab.words(str(text or "")).split("_")
    return any(k in w for k in keys)


def _stub_wall(walls: list[dict], at: tuple[float, float], width: float, used: set[str]) -> dict:
    """a short wall for a confirmed door that no wall reaches: along the nearest wall's direction, 0.2 m longer than
    the door."""
    best = min(walls, key=lambda w: LineString([w["a"], w["b"]]).distance(Point(at)), default=None)
    if best is not None:
        L = math.dist(best["a"], best["b"]) or 1.0
        u = ((best["b"][0] - best["a"][0]) / L, (best["b"][1] - best["a"][1]) / L)
    else:
        u = (1.0, 0.0)
    h = width / 2 + 0.1
    return {
        "id": plan_id("wstub", "walls", used),
        "a": [round(at[0] - u[0] * h, 4), round(at[1] - u[1] * h, 4)],
        "b": [round(at[0] + u[0] * h, 4), round(at[1] + u[1] * h, 4)],
        "thickness": 0.1,
        "kind": "interior",
        "prov": {"src": "user", "conf": 0.6, "note": "added for a confirmed door"},
    }


def _trim_windows(plan: dict) -> None:
    """a window read across a door in the same wall (a glazed front with a glass door in it) gives way to the door:
    it keeps the parts either side, or goes when nothing useful is left. Before, the plan's repair dropped
    whichever of the two it trusted less, sometimes the door."""
    doors = [o for o in plan["openings"] if o["kind"] != "window"]
    keep = []
    for o in plan["openings"]:
        if o["kind"] != "window":
            keep.append(o)
            continue
        pieces = [geom.opening_span(o)]
        for d in doors:
            if d["wall"] != o["wall"]:
                continue
            d0, d1 = geom.opening_span(d)
            pieces = [
                q for a0, a1 in pieces for q in ((a0, min(a1, d0 - 0.02)), (max(a0, d1 + 0.02), a1)) if q[1] > q[0]
            ]
        pieces = [q for q in pieces if q[1] - q[0] >= 0.3]
        for i, (a0, a1) in enumerate(pieces):
            piece = {**o, "at": round((a0 + a1) / 2, 3), "width": round(a1 - a0, 3)}
            if i:
                piece.update(id=f"{o['id']}_{i + 1}", x_piece_of=o["id"])
            keep.append(piece)
    seen: set[str] = set()
    for o in keep:  # a piece's id is unique (g1_2 cut again keeps its own)
        base, n = o["id"], 2
        while o["id"] in seen:
            o["id"], n = f"{base}_{n}", n + 1
        seen.add(o["id"])
    plan["openings"] = keep


def _kitchen_runs(plan: dict, b: tuple[float, float, float, float]) -> list[tuple[float, float, float, float]]:
    """a kitchen read as one box: the runs along the walls it stands against. An L-shaped kitchen drawn as one
    outline comes back as its bounding box; built whole it fills the corner of the room solid."""
    x0, y0, x1, y1 = b
    D = KITCHEN_DEPTH
    if min(x1 - x0, y1 - y0) <= D + 0.3:
        return [b]  # already a run
    walls = [geom.wall_footprint(w) for w in plan["walls"] if w["kind"] not in ("railing", "low")]
    solid = unary_union(walls).buffer(0.25) if walls else None

    def against(seg: LineString) -> bool:  # a wall runs along at least half of this side
        return solid is not None and seg.intersection(solid).length >= 0.5 * seg.length

    sides = {
        "bottom": LineString([(x0, y0), (x1, y0)]),
        "top": LineString([(x0, y1), (x1, y1)]),
        "left": LineString([(x0, y0), (x0, y1)]),
        "right": LineString([(x1, y0), (x1, y1)]),
    }
    hit = sorted((k for k, seg in sides.items() if against(seg)), key=lambda k: -sides[k].length)
    if not hit:
        return [b]  # free-standing: an island, kept as read
    runs: list[tuple[float, float, float, float]] = []
    cx0, cy0, cx1, cy1 = x0, y0, x1, y1  # what is left of the box after the runs so far
    for k in hit:
        if k == "bottom":
            runs.append((cx0, y0, cx1, y0 + D))
            cy0 = y0 + D
        elif k == "top":
            runs.append((cx0, y1 - D, cx1, y1))
            cy1 = y1 - D
        elif k == "left":
            runs.append((x0, cy0, x0 + D, cy1))
            cx0 = x0 + D
        else:
            runs.append((x1 - D, cy0, x1, cy1))
            cx1 = x1 - D
    return [r for r in runs if r[2] - r[0] >= 0.3 and r[3] - r[1] >= 0.3]


def _at_host(plan: dict, pt: dict) -> None:
    """a wall light that serves a fixture (a mirror, a basin) goes to the wall behind it, at the legend's height;
    symbols are drawn beside things to stay readable. A ceiling light keeps where it is drawn: "serves the kitchen"
    or "the table" says what it lights, not that it hangs over the worktop."""
    if pt.get("kind") != "wall_light":
        return
    serves = vocab.words(pt.get("serves", "")).split("_")
    kinds = ("basin", "sink") if {"mirror", "basin", "washbasin", "sink"} & set(serves) else None
    if kinds is None:
        k = vocab.fixture_kind(pt.get("serves", ""))
        kinds = (k,) if k else ()
    cands = [f for f in plan["fixtures"] if f["kind"] in kinds and f.get("room") == pt.get("room")]
    if not cands:
        return
    f = min(cands, key=lambda f: math.dist(f["box"]["at"], pt["at"]))
    fx, fy = geom.heading_vec(f["box"]["facing"])
    d = f["box"]["size"][1] / 2 - 0.05
    pt["at"] = [round(f["box"]["at"][0] - fx * d, 3), round(f["box"]["at"][1] - fy * d, 3)]
    pt.setdefault("height", WALL_LIGHT_OVER)


def _light_spot(at: tuple[float, float], named: str | None, polys: dict[str, Polygon]) -> tuple[float, float] | None:
    """where a light point goes: as drawn when it lies in a room (its own, or another: the drawing wins over the
    label); a point just outside its own room (a wall light on the facade line, drawn on the wall) goes to the nearest
    spot of that room, outdoor ones included; else to the nearest room within 0.6 m; else nowhere."""
    p = Point(at)
    if named in polys and polys[named].buffer(0.1).contains(p):
        return at
    inside = [k for k, q in polys.items() if q.buffer(0.02).contains(p)]
    if inside:
        return at
    cands = [(polys[named].distance(p), named)] if named in polys else []
    cands = [c for c in cands if c[0] <= 0.6] or sorted((q.distance(p), k) for k, q in polys.items() if q.distance(
        p) <= 0.6)  # fmt: skip
    if not cands:
        return None
    q = polys[cands[0][1]]
    inner = q.buffer(-0.05)
    target = inner if not inner.is_empty else q
    spot = nearest_points(target, p)[0]
    return (spot.x, spot.y)


def _merge_nested(structure: list[tuple]) -> tuple[list[tuple], list[str]]:
    """a shaft or column read inside another of its kind (the close-up and the first read both saw it) is one: the
    smaller goes when most of it (80%) lies inside the larger."""
    keep, out = list(structure), []
    boxes = [box(min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])) for _, b, *_ in keep]
    gone: set[int] = set()
    for i, (kind, *_rest) in enumerate(keep):
        if kind not in ("shaft", "column") or boxes[i].area <= 0:
            continue
        for j, (kind2, *_r) in enumerate(keep):
            if j == i or j in gone or kind2 != kind or boxes[j].area < boxes[i].area:
                continue
            if boxes[j].area == boxes[i].area and j > i:
                continue  # two alike: the first stays
            if boxes[i].intersection(boxes[j]).area >= 0.8 * boxes[i].area:
                gone.add(i)
                out.append(f"{kind} {keep[i][3]} lies inside {kind} {keep[j][3]}: merged into it")
                break
    return [x for i, x in enumerate(keep) if i not in gone], out


def _clip_to_room(plan: dict, b: Any) -> tuple[float, float, float, float] | None:
    """a fixture box (metres) cut to the room it overlaps most, when a good part of it is in that room: a symbol drawn
    across a wall line, or a room outline a few cm short, should not lose the toilet (place_symbols drops it)."""
    x0, y0, x1, y1 = b
    fp = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if fp.area <= 0:
        return None
    polys = geom.room_polygons(plan)
    best = max(((fp.intersection(p).area, k) for k, p in polys.items()), default=(0.0, None))
    if best[1] is None or best[0] < 0.3 * fp.area:
        return None
    inner = fp.intersection(polys[best[1]].buffer(-0.02))
    if inner.is_empty or inner.area < 0.05:
        return None
    # the largest box inside: shrink the bounds until the box lies in the room
    bx0, by0, bx1, by1 = inner.bounds
    room = polys[best[1]].buffer(0.01)
    for _ in range(8):
        cand = box(bx0, by0, bx1, by1)
        if room.contains(cand):
            return (round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4))
        dx, dy = 0.06 * (bx1 - bx0), 0.06 * (by1 - by0)
        bx0, by0, bx1, by1 = bx0 + dx, by0 + dy, bx1 - dx, by1 - dy
    return None


def _place_as_drawn(plan: dict, kind: str, b: tuple[float, float, float, float]) -> None:
    """a fixture box (metres, already inside its room) placed where it is drawn, not pushed against a wall."""
    x0, y0, x1, y1 = b
    c = ((x0 + x1) / 2, (y0 + y1) / 2)
    room = geom.room_at(plan, c)
    if room == "outside":
        return
    size = [round(max(0.1, x1 - x0), 3), round(max(0.1, y1 - y0), 3), geom.kind_info(kind)["size"][2]]
    plan["fixtures"].append({
        "id": f"f{len(plan['fixtures']) + 1}_{kind}", "kind": kind, "room": room,
        "box": {"at": [round(c[0], 3), round(c[1], 3)], "size": size, "facing": 90.0},
        "prov": {"src": "vision", "conf": 0.5, "note": "placed as drawn"},
    })  # fmt: skip


def _fit_box(plan: dict, b: Any, m: Any) -> tuple[float, float, float, float]:
    """a fixture box (page px) in metres, clipped to its room when it pokes into a wall: a symbol drawn over the
    wall line is still that fixture, and a box that does not fit its room is left out later."""
    p0, p1 = m((b[0], b[1])), m((b[2], b[3]))
    x0, x1 = sorted((p0[0], p1[0]))
    y0, y1 = sorted((p0[1], p1[1]))
    fp = box(x0, y0, x1, y1)
    polys = geom.room_polygons(plan)
    room = geom.room_at(plan, (fp.centroid.x, fp.centroid.y), polys)
    if room != "outside" and fp.area > 0 and not polys[room].contains(fp):
        inner = fp.intersection(polys[room].buffer(-0.005))
        if not inner.is_empty and inner.area >= 0.5 * fp.area:
            return tuple(round(v, 4) for v in inner.bounds)  # type: ignore[return-value]
    return (x0, y0, x1, y1)


def _rounded(p: Polygon) -> list[list[float]] | None:
    """the polygon's ring rounded to mm, still a valid simple polygon (rounding can fold a sliver over itself)."""
    for _ in range(3):
        pts = [[round(x, 3), round(y, 3)] for x, y in list(p.exterior.coords)[:-1]]
        q = Polygon(pts)
        if len(pts) >= 3 and q.is_valid and q.area > 0:
            return pts
        q = q.buffer(0)
        parts = [g for g in getattr(q, "geoms", [q]) if g.geom_type == "Polygon" and not g.is_empty]
        if not parts:
            return None
        p = orient(max(parts, key=lambda g: g.area).simplify(0.002))
    return None


def _fix_swings(plan: dict) -> None:
    """a door's swing is one of the two spaces it joins; a read room that does not touch the door gives way to the
    side that does."""
    for o in plan["openings"]:
        if "door" not in o:
            continue
        j = geom.rooms_joined(plan, o)
        if o["door"]["swing"] not in j.values():
            inside = [v for v in j.values() if v != "outside"]
            o["door"]["swing"] = inside[0] if inside else "outside"


def room_of(plan: dict, p: tuple[float, float]) -> str:
    for r in plan["rooms"]:
        if Polygon(r["polygon"]).buffer(0.05).contains(Point(p)):
            return r["id"]
    return "outside"
