"""Build check (docs/specs/03-builder.md): the built scene, seen from above, compared with plan.json by code.

Looking at paints alone cannot tell whether the 3D model matches the plan: a missing wall, a door without its frame
or a column that was never built still renders as a plausible picture. This check reads the geometry layer's objects
(the same ones Blender instantiates) and asks, element by element: is every wall built where the plan has it and
nothing where it has none; does every door and window have its frame (and a window its glass); is every fixture and
piece of structure built on its footprint and at its height (columns floor to ceiling, beams at the ceiling,
railings low); does every room have its floor and, indoors, its ceiling at the room's height. It costs nothing (no
model, no render) and writes `work/build/check.json`, `check.md` and `topview.png`; mismatches are reported, not
fatal.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from plan_your_dreams.build.scene import Obj, Scene
from plan_your_dreams.core import geom

TOL = 0.03  # m


def _hull(o: Obj) -> Polygon | None:
    pts = [(v[0], v[1]) for m in o.meshes() for v in m[0]]
    if len(pts) < 3:
        return None
    h = MultiPoint(pts).convex_hull
    return h if isinstance(h, Polygon) and h.area > 0 else None


def _z(o: Obj) -> tuple[float, float]:
    zs = [v[2] for m in o.meshes() for v in m[0]] or [0.0]
    return min(zs), max(zs)


def check(plan: dict, scene: Scene) -> dict[str, Any]:
    """plan: the normalized plan the scene was built from. -> {ok, mismatches: [..], counts: {..}, walls: {..}}."""
    objs = scene.objects
    by_ref: dict[str, list[Obj]] = {}
    for o in objs:
        if o.spec == "plan" and o.ref:
            by_ref.setdefault(o.ref, []).append(o)
    out: list[str] = []
    ceiling = plan["storey"]["ceiling_height"]
    rooms = {r["id"]: r for r in plan["rooms"]}

    # walls: the built skins against the plan's wall footprints, from above
    full = [w for w in plan["walls"] if w["kind"] not in ("railing", "parapet", "low")]
    want = unary_union([geom.wall_footprint(w) for w in full]) if full else Polygon()
    # from above, a wall is its skins, and over an opening its lintel, sill or frame
    shell = ("wall", "door_frame", "window_frame", "glass")
    skins = [h for o in objs if o.spec == "plan" and o.kind in shell and (h := _hull(o)) is not None]
    got = unary_union(skins).buffer(0) if skins else Polygon()
    missing = want.difference(got.buffer(TOL))
    extra = got.difference(want.buffer(TOL))
    walls = {
        "plan_m2": round(want.area, 2),
        "built_m2": round(got.area, 2),
        "missing_m2": round(missing.area, 3),
        "extra_m2": round(extra.area, 3),
    }
    for w in full:
        fp = geom.wall_footprint(w)
        if fp.area > 0 and fp.intersection(got.buffer(TOL)).area < 0.5 * fp.area:
            out.append(f"wall {w['id']}: not built (under half of its footprint has a wall)")
    for w in plan["walls"]:
        if w["kind"] in ("railing", "parapet", "low"):
            built = [o for o in by_ref.get(w["id"], []) if o.kind in ("railing", "wall")]
            top = max((_z(o)[1] for o in built), default=None)
            if top is None:
                out.append(f"{w['kind']} {w['id']}: not built")
            elif top > w.get("height", 1.0) + 0.05:
                out.append(f"{w['kind']} {w['id']}: built {top:.2f} m high, the plan says {w.get('height', 1.0):.2f} m")
    # wall where the plan has none: pieces wider than a corner fill or a rounding sliver
    core = extra.buffer(-0.02).buffer(0.02)
    for g in getattr(core, "geoms", [core]):
        if not g.is_empty and g.area >= 0.04:
            c = g.centroid
            out.append(f"walls: {g.area:.2f} m2 of wall where the plan has none (near {c.x:.1f}, {c.y:.1f})")

    # openings
    for o in plan["openings"]:
        if o["kind"] == "opening":
            continue
        parts = {x.kind for x in objs if x.opening == o["id"]}
        if not parts & {"door_frame", "window_frame"}:
            out.append(f"opening {o['id']}: no frame built")
        if o["kind"] == "window" and "glass" not in parts:
            out.append(f"window {o['id']}: no glass")
        if o["kind"] in geom.DOOR_KINDS and "door" in o and o["id"] not in scene.leaves:
            out.append(f"door {o['id']}: no leaf")

    # fixtures and structure: on their footprint, at their height
    items = [*plan.get("fixtures", []), *plan.get("x_structure", [])]
    for it in items:
        built = by_ref.get(it["id"], [])
        if not built:
            out.append(f"{it['kind']} {it['id']}: not built")
            continue
        fp = geom.box_polygon(it["box"])
        hull = unary_union([h for o in built if (h := _hull(o)) is not None])
        if fp.area > 0 and hull.intersection(fp.buffer(TOL)).area < 0.6 * min(fp.area, max(hull.area, 1e-9)):
            out.append(f"{it['kind']} {it['id']}: built away from its footprint")
        z0, z1 = min(_z(o)[0] for o in built), max(_z(o)[1] for o in built)
        room = rooms.get(it.get("room", ""))
        ch = room.get("ceiling_height", ceiling) if room and not room.get("outdoor") else ceiling
        if it["kind"] in ("column", "shaft") and (z0 > TOL or abs(z1 - ch) > TOL):
            out.append(f"{it['kind']} {it['id']}: runs {z0:.2f}-{z1:.2f} m, not floor to ceiling ({ch:.2f} m)")
        if it["kind"] == "beam" and (abs(z1 - ch) > TOL or z0 < 1.5):
            out.append(f"beam {it['id']}: runs {z0:.2f}-{z1:.2f} m, not under the ceiling ({ch:.2f} m)")

    # rooms: floors, ceilings at their height
    for r in plan["rooms"]:
        built = by_ref.get(r["id"], [])
        if not any(o.kind == "floor" for o in built):
            out.append(f"room {r['id']}: no floor")
        ceil = [o for o in built if o.kind == "ceiling"]
        if not r.get("outdoor"):
            if not ceil:
                out.append(f"room {r['id']}: no ceiling")
            elif abs(_z(ceil[0])[0] - r.get("ceiling_height", ceiling)) > TOL:
                out.append(f"room {r['id']}: ceiling at {_z(ceil[0])[0]:.2f} m, the plan says {r['ceiling_height']}")

    # light points
    for p in plan.get("points", []):
        if p["kind"] in ("ceiling_light", "wall_light") and not by_ref.get(p["id"]):
            out.append(f"{p['kind']} {p['id']}: not built")

    # nothing extra: every plan object refers to an entry of the plan
    known = {
        x["id"] for k in ("walls", "openings", "rooms", "fixtures", "points", "x_structure") for x in plan.get(k, [])
    }
    stray = sorted({o.ref for o in objs if o.spec == "plan" and o.ref and o.ref not in known})
    if stray:
        out.append(f"built objects not in plan.json: {', '.join(stray[:10])}")

    counts = {
        "walls": len(plan["walls"]),
        "openings": len(plan["openings"]),
        "rooms": len(plan["rooms"]),
        "fixtures": len(plan.get("fixtures", [])),
        "structure_outside_rooms": len(plan.get("x_structure", [])),
        "points": len(plan.get("points", [])),
    }
    return {"ok": not out, "mismatches": out, "counts": counts, "walls": walls}


def topview(plan: dict, scene: Scene, path: Path, px_per_m: float = 60.0) -> None:
    """the built scene from above (grey: walls, blue: windows, dark red: door frames, orange: fixtures, dark grey:
    structure) with the plan's walls outlined in red, so a person can see a mismatch at a glance."""
    polys: list[tuple[Polygon, tuple[int, int, int]]] = []
    for o in scene.objects:
        if o.spec != "plan" or o.kind in ("ceiling", "light") or (h := _hull(o)) is None:
            continue
        colour = {
            "floor": (238, 238, 238),
            "wall": (120, 120, 120),
            "railing": (170, 170, 220),
            "door_frame": (60, 60, 200),
            "window_frame": (210, 150, 60),
            "glass": (230, 190, 120),
        }.get(o.kind)
        if colour is None:
            colour = (60, 60, 60) if any(k in o.name for k in ("column", "shaft", "beam")) else (40, 150, 240)
        polys.append((h, colour))
    if not polys:
        return
    x0, y0, x1, y1 = unary_union([p for p, _ in polys]).bounds
    m = 0.5
    W, H = math.ceil((x1 - x0 + 2 * m) * px_per_m), math.ceil((y1 - y0 + 2 * m) * px_per_m)
    im = np.full((H, W, 3), 255, np.uint8)

    def P(pts: Any) -> np.ndarray:
        return np.array([((x - x0 + m) * px_per_m, (y1 + m - y) * px_per_m) for x, y in pts], np.int32)

    order = {(238, 238, 238): 0, (120, 120, 120): 1, (170, 170, 220): 1, (60, 60, 200): 2, (210, 150, 60): 2}
    for p, c in sorted(polys, key=lambda pc: order.get(pc[1], 2)):
        cv2.fillPoly(im, [P(p.exterior.coords)], c)
    for w in plan["walls"]:
        cv2.polylines(im, [P(geom.wall_footprint(w).exterior.coords)], True, (0, 0, 220), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), im)


def markdown(res: dict[str, Any]) -> str:
    lines = ["# Build check: the built scene against plan.json", ""]
    lines.append("All plan entries are built where and as the plan says." if res["ok"] else "Mismatches:")
    lines += [f"- {m}" for m in res["mismatches"]]
    w = res["walls"]
    lines += ["", f"Walls from above: plan {w['plan_m2']} m2, built {w['built_m2']} m2, missing {w['missing_m2']} m2, "
              f"extra {w['extra_m2']} m2.", f"Counts: {res['counts']}"]  # fmt: skip
    return "\n".join(lines) + "\n"
