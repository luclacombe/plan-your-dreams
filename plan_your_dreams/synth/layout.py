"""Hand-made layouts -> PlanSpecs: walls and openings are declared, room polygons are derived from the walls.

A layout names its walls (centrelines), its openings (by the centre's coordinate along the wall, which is easier to
read than a distance from wall.a) and one seed point per room. Room polygons are the faces of the plan left free by
the wall footprints, so they always match the walls exactly (the clear interior the contract asks for), and the
printed area is that polygon's area, as an architect would print it.
"""

from __future__ import annotations

import math
from typing import Any

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from plan_your_dreams import spec
from plan_your_dreams.core import geom

EXT, INT = 0.3, 0.1
OPENING_HEIGHT = {
    "door": 2.3,
    "front_door": 2.3,
    "double_door": 2.3,
    "sliding_door": 2.3,
    "glass_door": 2.35,
    "window": 1.5,
    "opening": 2.3,
}


def wall_shapes(plan: dict) -> list[Polygon]:
    """footprint of every wall as drawn: flat ends where a wall ends free, square ends where it meets another
    wall (so corners and T-junctions close). The same shapes are used to draw sheets and to score readings."""
    flat = [geom.wall_footprint(w) for w in plan["walls"]]
    out = []
    for i, w in enumerate(plan["walls"]):
        a, b = map(tuple, (w["a"], w["b"]))
        d = geom.wall_dir(w)
        ext = []
        for end, _sign in ((a, -1.0), (b, 1.0)):
            meets = any(j != i and f.distance(Point(end)) < 0.01 for j, f in enumerate(flat))
            ext.append(w["thickness"] / 2 if meets else 0.0)
        a2 = geom.add(a, geom.mul(d, -ext[0]))
        b2 = geom.add(b, geom.mul(d, ext[1]))
        out.append(geom.wall_footprint({**w, "a": a2, "b": b2}))
    return out


def rooms_from_walls(walls: list[dict], seeds: list[dict]) -> list[dict]:
    """room polygons: the free face of the plan that contains each seed, simplified, counter-clockwise."""
    solid = unary_union(wall_shapes({"walls": walls}))
    minx, miny, maxx, maxy = solid.bounds
    free = box(minx - 1, miny - 1, maxx + 1, maxy + 1).difference(solid)
    faces = list(free.geoms) if hasattr(free, "geoms") else [free]
    rooms = []
    for s in seeds:
        face = next((f for f in faces if f.contains(Point(s["seed"]))), None)
        if face is None:
            raise ValueError(f"room {s['id']}: seed {s['seed']} is not in a free face")
        poly = face.simplify(0.001)
        ring = list(poly.exterior.coords)[:-1]
        if not Polygon(ring).exterior.is_ccw:
            ring.reverse()
        r: dict[str, Any] = {
            "id": s["id"],
            "name": s["name"],
            "kind": s["kind"],
            "polygon": [[round(x, 3), round(y, 3)] for x, y in ring],
            "printed_area": round(poly.area, 1),
        }
        if r["kind"] in ("balcony", "terrace", "loggia", "garden"):
            r["outdoor"] = True
        rooms.append(r)
    return rooms


def opening(walls: list[dict], oid: str, wall: str, kind: str, centre: float, width: float, **kw: Any) -> dict:
    """an opening whose centre is given as a coordinate: x for a wall that runs mostly along x, y otherwise
    (for an angled wall, the distance from wall.a)."""
    w = next(w for w in walls if w["id"] == wall)
    dx, dy = geom.sub(w["b"], w["a"])
    if kw.pop("along", False) or (abs(dx) > 1e-6 and abs(dy) > 1e-6):
        at = centre
    elif abs(dx) > abs(dy):
        at = (centre - w["a"][0]) / dx * math.hypot(dx, dy)
    else:
        at = (centre - w["a"][1]) / dy * math.hypot(dx, dy)
    o: dict[str, Any] = {
        "id": oid,
        "wall": wall,
        "kind": kind,
        "at": round(at, 3),
        "width": width,
        "height": kw.pop("height", OPENING_HEIGHT[kind]),
    }
    if "sill" in kw:
        o["sill"] = kw.pop("sill")
    elif kind != "window":
        o["sill"] = 0
    else:
        o["sill"] = 0.9
    if kind in geom.DOOR_KINDS:
        o["door"] = {"hinge": kw.pop("hinge"), "swing": kw.pop("swing")}
    if kw:
        raise TypeError(f"unknown opening fields {sorted(kw)}")
    return o


def wall(
    wid: str, a: tuple[float, float], b: tuple[float, float], kind: str = "interior", t: float | None = None
) -> dict:
    t = t if t is not None else (INT if kind == "interior" else 0.05 if kind == "railing" else EXT)
    w = {"id": wid, "a": [a[0], a[1]], "b": [b[0], b[1]], "thickness": t, "kind": kind}
    if kind == "railing":
        w["height"] = 1.1
    return w


def outline(prefix: str, pts: list[tuple[float, float]], kinds: list[str], t: float = EXT) -> list[dict]:
    """the outer walls along a closed counter-clockwise outline, one wall per edge."""
    return [wall(f"{prefix}{i}", pts[i], pts[(i + 1) % len(pts)], kinds[i], t) for i in range(len(pts))]


def make_plan(
    walls: list[dict],
    openings: list[dict],
    rooms: list[dict],
    fixtures: list[dict] | None = None,
    points: list[dict] | None = None,
    ceiling: float = 2.6,
    floor_level: int = 0,
) -> dict:
    plan = {
        "schema": spec.tag("plan"),
        "storey": {"ceiling_height": ceiling, "floor_level": floor_level, "slab": 0.3},
        "walls": walls,
        "openings": openings,
        "rooms": rooms_from_walls(walls, rooms),
        "fixtures": fixtures or [],
        "points": points or [],
        "unknowns": [],
    }
    spec.validate(plan, "plan")
    from plan_your_dreams.spec import checks

    errs = checks.plan_errors(plan)
    if errs:
        raise ValueError("layout fails plan checks: " + "; ".join(errs))
    return plan


def fixture(
    fid: str, kind: str, room: str, at: tuple[float, float], facing: float, size: list[float] | None = None
) -> dict:
    size = size or list(geom.kind_info(kind)["size"])
    return {"id": fid, "kind": kind, "room": room, "box": {"at": list(at), "size": size, "facing": facing}}
