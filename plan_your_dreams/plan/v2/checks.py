"""Plausibility checks on a measured reading: rules a home obeys, each one an error a model read has let through.

Consistency checks (the schema, `plan_errors`) passed 100 doors in a one-bedroom flat; these ask whether the plan
could be a real home. A check never invents geometry. It may fix what is certain (a door's kind), hold back an
entry it doubts (held entries are not built: a wrong object standing in a room is worse than a missing one) and
ask a question about it, ordered later by how visible a wrong answer would be.

All positions in page px; `ppm` is the measured scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from plan_your_dreams.plan import vocab

WET = {"bathroom", "toilet"}
SANITARY = {"toilet", "shower", "bathtub", "basin", "sink"}
FREE_STANDING = {"radiator", "column", "kitchen_island", "stair", "fireplace", "tall_unit", "boiler"}
NARROW_OK = {"storage", "utility", "other"}


@dataclass
class Finding:
    rule: str
    detail: str
    action: str  # fixed | held | dropped | asked
    at: tuple[float, float] | None = None
    question: str | None = None
    impact: float = 0.5
    about: list[str] = field(default_factory=list)
    proposal: dict | None = None
    options: list[str] = field(default_factory=list)
    default: Any = None  # the answer that stands until someone answers
    entry: Any = field(default=None, repr=False, compare=False)  # the reading entry it is about (not serialised)


def _poly(r: dict) -> Polygon | None:
    try:
        p = Polygon(r["polygon"]).buffer(0)
    except (ValueError, TypeError, KeyError):
        return None
    return p if not p.is_empty and p.area > 0 else None


def _room_map(rd: dict) -> dict[str, dict]:
    return {str(r.get("id")): r for r in rd.get("rooms") or [] if len(r.get("polygon") or []) >= 3}


def _indoor(rooms: dict[str, dict]) -> dict[str, Polygon]:
    out = {}
    for k, r in rooms.items():
        p = _poly(r)
        if (
            p is not None
            and not r.get("outdoor")
            and vocab.room_kind(r.get("type", ""), k)
            not in (
                "balcony",
                "terrace",
                "garden",
                "loggia",
            )
        ):
            out[k] = p
    return out


def _side_rooms(polys: dict[str, Polygon], a: Any, b: Any, reach: float) -> tuple[str, str]:
    """the indoor rooms (or 'outside') on either side of the segment's middle."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    L = math.hypot(bx - ax, by - ay) or 1.0
    nx, ny = -(by - ay) / L, (bx - ax) / L
    mx, my = (ax + bx) / 2, (ay + by) / 2
    out = []
    for sgn in (1, -1):
        p = Point(mx + sgn * nx * reach, my + sgn * ny * reach)
        out.append(next((k for k, q in polys.items() if q.buffer(2).contains(p)), "outside"))
    return out[0], out[1]


def _in_wall(p: Point, half: float, w: dict, tol: float) -> bool:
    """a door at p (half its width) stands in wall w: on the wall's line and over it, or in a gap at its end."""
    a, b = np.array(w["a"][:2], float), np.array(w["b"][:2], float)
    L = float(np.linalg.norm(b - a))
    if L == 0:
        return False
    u = (b - a) / L
    d = np.array([p.x, p.y]) - a
    off = abs(float(d[0] * u[1] - d[1] * u[0])) - float(w.get("thickness_px") or 0) / 2
    t = float(d @ u)
    return off <= tol and -half - tol <= t <= L + half + tol


def check(rd: dict, ppm: float) -> list[Finding]:
    """run every rule; mutates rd (held / dropped flags, fixed kinds, snapped light points)."""
    f: list[Finding] = []
    rooms = _room_map(rd)
    indoor = _indoor(rooms)
    walls = [w for w in rd.get("walls") or [] if w.get("a") is not None and w.get("b") is not None]
    doors = [o for o in rd.get("doors") or [] if o.get("at") is not None]
    m = lambda x: x * ppm

    # walls: a thin line with the same room on both sides is a line drawn inside the room (a shower screen, a floor
    # change, an opening edge), not a wall. Thickness alone does not tell: some drawings draw real walls 4-7 cm wide.
    for w in walls:
        t = float(w.get("thickness_px") or 0) / ppm
        if not 0 < t < 0.06:
            continue
        s1, s2 = _side_rooms(indoor, w["a"], w["b"], t * ppm / 2 + m(0.1))
        line = LineString([w["a"], w["b"]])
        has_door = any(line.distance(Point(o["at"])) <= t * ppm / 2 + m(0.05) for o in doors)
        if s1 == s2 and s1 != "outside" and not has_door:
            w["held"] = True
            mid = ((w["a"][0] + w["b"][0]) / 2, (w["a"][1] + w["b"][1]) / 2)
            f.append(Finding("thin_wall", f"a {100 * t:.0f} cm line inside {s1} is read as a wall", "held", mid,
                             "Is this line a wall, or only a line on the floor (an opening, a change of floor)?", 0.8,
                             ["wall"], options=["a wall", "no wall here"], entry=w))  # fmt: skip

    # doors: width, joins two spaces, exactly one front door
    for o in doors:
        kind = vocab.door_kind(o.get("kind", ""))
        w = float(o.get("width_px") or 0) / ppm if o.get("width_px") else None
        wide_ok = 2.6 if kind in ("double_door", "glass_door", "sliding_door", "opening") else 1.25
        if w is not None and w < 0.5:
            o["held"] = True
            f.append(Finding("door_width", f"a {w:.2f} m door is too narrow to be a door", "held", tuple(o["at"]),
                             f"Is there a door here ({w * 100:.0f} cm wide as read)?", 0.6, proposal={"list": "doors", "item": dict(o)}, entry=o))  # fmt: skip
        elif w is not None and w > wide_ok:
            f.append(Finding("door_width", f"a {w:.2f} m {kind} is wider than doors are", "asked", tuple(o["at"]),
                             f"Is this {w:.1f} m opening one door, a double door, or an open passage?", 0.6,
                             options=["one door", "double door", "sliding door", "open passage"], entry=o))  # fmt: skip
        b = [str(x) for x in o.get("between") or []]
        if len(b) == 2 and b[0] == b[1]:
            o["held"] = True
            f.append(Finding("door_joins", f"a door with {b[0]} on both sides", "held", tuple(o["at"]),
                             f"Which two spaces does the door at this position join? (read as {b[0]} on both sides)", 0.6, entry=o))  # fmt: skip
    # a door needs a wall to stand in: one with none around it (read off its wall, or in a gap no wall reaches) is
    # not built until someone confirms it; then it gets a short wall of its own
    for o in doors:
        if o.get("held") or o.get("confirmed"):
            continue
        p, half = Point(o["at"]), float(o.get("width_px") or 0) / 2
        near = any(_in_wall(p, half, w, m(0.15)) for w in walls if not w.get("held"))
        if not near:
            o["held"] = True
            f.append(Finding("door_wall", "a door with no wall around it", "held", tuple(o["at"]),
                             "Is there a door here? No wall was found around it.", 0.6,
                             proposal={"list": "doors", "item": dict(o)}, entry=o))  # fmt: skip
    fronts = [o for o in doors if vocab.door_kind(o.get("kind", "")) == "front_door" and not o.get("held")]
    if len(fronts) > 1:
        hallish = lambda o: any(
            vocab.room_kind(rooms.get(x, {}).get("type", ""), x) in ("hall", "corridor") for x in o.get("between") or []
        )
        keep = max(fronts, key=lambda o: (hallish(o), -fronts.index(o)))
        for o in fronts:
            if o is not keep:
                o["kind"] = "hinged"
        f.append(Finding("front_door", f"{len(fronts)} front doors read; kept the one into the hall", "fixed", tuple(keep["at"]),
                         "Is this the front door of the home?", 0.7, options=["yes", "no"], entry=keep))  # fmt: skip
    elif not fronts:
        out_doors = [o for o in doors if "outside" in [str(x) for x in o.get("between") or []] and not o.get("held")]
        cand = [o for o in out_doors if vocab.door_kind(o.get("kind", "")) not in ("glass_door", "sliding_door")]
        if len(cand) == 1:
            cand[0]["kind"] = "front door"
            f.append(Finding("front_door", "no front door read; the one door to the outside is taken as it", "fixed",
                             tuple(cand[0]["at"]), "Is this the front door of the home?", 0.7, options=["yes", "no"], entry=cand[0]))  # fmt: skip
        else:
            f.append(Finding("front_door", "no front door read", "asked", None, "Which door is the front door?", 0.8))

    # every room reachable from the front door (doors, and open sides between rooms with no wall)
    graph: dict[str, set[str]] = {k: set() for k in indoor}
    graph["outside"] = set()
    for o in doors:
        if o.get("held"):
            continue
        b = [str(x) if str(x) in indoor else "outside" for x in o.get("between") or []]
        if len(b) == 2:
            graph.setdefault(b[0], set()).add(b[1])
            graph.setdefault(b[1], set()).add(b[0])
    wall_shape = unary_union([LineString([w["a"], w["b"]]).buffer(float(w.get("thickness_px") or 6) / 2 + 2) for w in walls]) if walls else None  # fmt: skip
    keys = list(indoor)
    for i, a in enumerate(keys):
        for b2 in keys[i + 1 :]:
            shared = indoor[a].buffer(m(0.08)).intersection(indoor[b2].buffer(m(0.08)))
            if shared.is_empty:
                continue
            open_part = shared.difference(wall_shape) if wall_shape is not None else shared
            if open_part.area > m(0.5) * m(0.1):
                graph[a].add(b2)
                graph[b2].add(a)
    front = next((o for o in doors if vocab.door_kind(o.get("kind", "")) == "front_door" and not o.get("held")), None)
    if front is not None:
        start = [str(x) for x in front.get("between") or [] if str(x) in indoor]
        seen: set[str] = set()
        todo = list(start)
        while todo:
            r = todo.pop()
            if r in seen or r == "outside":
                continue
            seen.add(r)
            todo += list(graph.get(r, ()))
        for k in indoor:
            if k in seen:
                continue
            small = vocab.room_kind(rooms[k].get("type", ""), k) in ("storage", "utility", "other")
            c = indoor[k].representative_point()
            f.append(Finding("reachable", f"{k} cannot be reached from the front door through the doors read", "asked",
                             (c.x, c.y), f"How do you get into {k}? A door may be missing.", 0.3 if small else 0.6,
                             about=[k]))  # fmt: skip

    # windows only on exterior walls
    for o in rd.get("windows") or []:
        s1, s2 = _side_rooms(indoor, o["a"], o["b"], m(0.35))
        if s1 != "outside" and s2 != "outside" and s1 != s2:
            o["held"] = True
            mid = ((o["a"][0] + o["b"][0]) / 2, (o["a"][1] + o["b"][1]) / 2)
            f.append(Finding("window_interior", f"a window between {s1} and {s2}, not on an exterior wall", "held", mid,
                             f"Is there really a window between {s1} and {s2}?", 0.7,
                             proposal={"list": "windows", "item": dict(o)}, entry=o))  # fmt: skip

    # thin rooms are annotation strips or wall cavities, unless a cupboard or shaft
    for k, p in list(indoor.items()):
        kind = vocab.room_kind(rooms[k].get("type", ""), k)
        if kind in NARROW_OK:
            continue
        if p.buffer(-m(0.28)).is_empty:
            rooms[k]["held"] = True
            c = p.representative_point()
            f.append(Finding("thin_room", f"{k} is narrower than 0.6 m", "held", (c.x, c.y),
                             f"Is {k} a room? It is narrower than 60 cm (it may be a drawn strip or a wall cavity).", 0.5,
                             about=[k], options=["a room", "not a room"], entry=rooms[k]))  # fmt: skip

    # wet rooms have sanitary fixtures; printed areas agree
    fx = [x for x in rd.get("fixtures") or [] if isinstance(x.get("box"), list | tuple) and len(x["box"]) >= 4]
    for k, p in indoor.items():
        kind = vocab.room_kind(rooms[k].get("type", ""), k)
        here = {
            vocab.fixture_kind(x.get("kind", "")) for x in fx if p.buffer(m(0.1)).contains(box(*_bx(x["box"])).centroid)
        }
        if kind in WET and not here & SANITARY:
            c = p.representative_point()
            f.append(Finding("wet_room", f"{k} is a {kind} with no sanitary fixture read", "asked", (c.x, c.y),
                             f"What is in {k}: shower, bath, toilet, basin?", 0.6, about=[k]))  # fmt: skip
        pa = rooms[k].get("printed_area_m2")
        if isinstance(pa, int | float) and pa > 1:
            area = p.area / ppm**2
            if abs(area / pa - 1) > 0.15:
                c = p.representative_point()
                f.append(Finding("area", f"{k} measures {area:.1f} m2, the plan prints {pa} m2", "asked", (c.x, c.y),
                                 f"{k} measures {area:.1f} m2 but the plan prints {pa} m2: which outline is right?", 0.5,
                                 about=[k]))  # fmt: skip

    # contradictions: an item also listed as not a building element at the same place
    nb = [(str(x.get("what", "")).lower(), x.get("where")) for x in rd.get("not_building") or [] if isinstance(x, dict)]
    for x in fx:
        b = box(*_bx(x["box"]))
        for what, where in nb:
            try:
                pt = Point(float(where[0]), float(where[1]))
            except (TypeError, ValueError, IndexError):
                continue
            if b.buffer(m(0.15)).contains(pt) and any(
                t in what for t in ("label", "text", "annotation", "tag", "type ")
            ):
                x["held"] = True
                c = b.centroid
                f.append(Finding("contradiction", f"{x.get('kind')} is also read as '{what}'", "held", (c.x, c.y),
                                 f"Is there a {x.get('kind')} here, or is it only a label?", 0.5,
                                 proposal={"list": "fixtures", "item": dict(x)}, entry=x))  # fmt: skip
                break

    # heating is a plan fact; uncertain free-standing items are not built
    heating = str((rd.get("storey") or {}).get("heating") or "unknown").lower()
    for x in fx:
        kind = vocab.fixture_kind(x.get("kind", ""))
        if x.get("held") or kind not in FREE_STANDING:
            continue
        if kind == "radiator" and heating in ("radiators", "mixed") and x.get("sure") is not False:
            continue
        if kind != "radiator" and x.get("sure") is not False:
            continue
        x["held"] = True
        b = box(*_bx(x["box"]))
        size = math.sqrt(b.area) / ppm
        why = (
            f"the home is heated by {heating}"
            if kind == "radiator" and heating != "unknown"
            else "the reading is unsure"
        )
        f.append(Finding("free_standing", f"{kind} held back: {why}", "held", (b.centroid.x, b.centroid.y),
                         f"Is there a {kind.replace('_', ' ')} here?", min(0.9, 0.4 + 0.3 * size),
                         proposal={"list": "fixtures", "item": dict(x)}, entry=x))  # fmt: skip
    if heating == "unknown":
        f.append(Finding("heating", "the heating system is not read", "asked", None,
                         "How is the home heated: underfloor heating, radiators or convector pits?", 0.3,
                         options=["underfloor", "radiators", "convector pits"]))  # fmt: skip
    # structure (columns, beams, shafts) is kept even when doubted: leaving out a column is the worse error

    # light points go to what they serve
    for p in rd.get("light_points") or []:
        if p.get("at") is None:
            continue
        serves = str(p.get("serves") or "").lower()
        room = rooms.get(str(p.get("room")))
        rp = _poly(room) if room else None
        if serves and rp is not None:
            target = next(
                (x for x in fx if rp.buffer(m(0.1)).contains(box(*_bx(x["box"])).centroid)
                 and vocab.fixture_kind(x.get("kind", "")) in (("basin", "sink") if "mirror" in serves or "basin" in serves else (vocab.fixture_kind(serves),))),
                None,
            )  # fmt: skip
            if target is not None:
                c = box(*_bx(target["box"])).centroid
                p["snapped_at"] = [c.x, c.y]
                f.append(
                    Finding(
                        "light_host",
                        f"{p.get('kind')} moved to the {target.get('kind')} it serves",
                        "fixed",
                        (c.x, c.y),
                    )
                )
    return f


def _bx(b: Any) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in b[:4])
    return (min(x0, x1), min(y0, y1), max(x0, x1) + 1e-6, max(y0, y1) + 1e-6)


def apply(rd: dict) -> dict:
    """the reading without held entries (what gets built and scored), rooms held as thin dropped."""
    out = {**rd}
    for k in ("walls", "doors", "windows", "fixtures", "light_points"):
        out[k] = [x for x in rd.get(k) or [] if not x.get("held")]
    out["rooms"] = [r for r in rd.get("rooms") or [] if not r.get("held")]
    return out
