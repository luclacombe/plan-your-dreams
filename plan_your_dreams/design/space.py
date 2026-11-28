"""A plan seen from inside its rooms: wall edges with their openings, door and window keep-free zones, obstacles.

The layout engine, the furniture validators and the camera planner all need the same answers (which wall edge of a
room has a door on it, where a leaf sweeps, which items stand in the way), so they are computed here once from
`core.geom` and never re-derived.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from plan_your_dreams.core import geom

PASSAGES = {"door", "front_door", "double_door", "sliding_door", "glass_door", "opening"}  # you can walk through
MOUTH_DEPTH = 0.8  # m of floor kept free in front of a passage
WINDOW_DEPTH = 0.5  # m of floor in front of a window where tall furniture is not allowed
Vec = tuple[float, float]


@dataclass
class EdgeOpening:
    id: str
    kind: str
    t0: float  # distance along the edge (from edge.a) to the two ends
    t1: float
    sill: float
    height: float

    @property
    def passage(self) -> bool:
        return self.kind in PASSAGES

    @property
    def window(self) -> bool:
        return self.kind == "window"


@dataclass
class Edge:
    a: Vec
    b: Vec
    length: float
    dir: Vec  # unit, a -> b
    normal: Vec  # unit, pointing into the room
    openings: list[EdgeOpening] = field(default_factory=list)

    def point(self, s: float, off: float = 0.0) -> Vec:
        return (self.a[0] + self.dir[0] * s + self.normal[0] * off, self.a[1] + self.dir[1] * s + self.normal[1] * off)

    @property
    def heading(self) -> float:
        """heading of the inward normal, degrees."""
        return math.degrees(math.atan2(self.normal[1], self.normal[0]))

    def blocked(self, s0: float, s1: float, *, windows: bool = True, passages: bool = True) -> float:
        """length of the interval [s0, s1] covered by the chosen opening kinds."""
        total = 0.0
        for o in self.openings:
            if (o.window and windows) or (o.passage and passages):
                total += max(0.0, min(s1, o.t1) - max(s0, o.t0))
        return total


def unit(v: Vec) -> Vec:
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n)


def box_zone(at: Vec, facing: float, width: float, depth: float, off: float = 0.0) -> Polygon:
    """a rectangle `width` across and `depth` deep, its near edge `off` in front of `at` along `facing`."""
    return geom.box_polygon(
        {
            "at": geom.add(at, geom.mul(geom.heading_vec(facing), off + depth / 2)),
            "size": [width, depth, 1],
            "facing": facing,
        }
    )


def front_zone(box: dict, depth: float) -> Polygon:
    """the free floor in front of an item: its width, `depth` deep, starting at its front face."""
    w, d = box["size"][:2]
    return box_zone(box["at"], box["facing"], w, depth, off=d / 2)


class Space:
    """one normalized plan, analysed per room. Build once, reuse."""

    def __init__(self, plan: dict):
        self.plan: dict[str, Any] = geom.normalize(plan=plan)["plan"]
        self.rooms = {r["id"]: r for r in self.plan["rooms"]}
        self.polys = geom.room_polygons(self.plan)
        self.walls = geom.walls_by_id(self.plan)
        self.openings = {o["id"]: o for o in self.plan["openings"]}
        self.joined = {o["id"]: geom.rooms_joined(self.plan, o) for o in self.plan["openings"]}

    # ---- edges
    @cached_property
    def _edges(self) -> dict[str, list[Edge]]:
        return {rid: self._build_edges(rid) for rid in self.rooms}

    def edges(self, room: str) -> list[Edge]:
        return self._edges[room]

    def _build_edges(self, room: str) -> list[Edge]:
        poly = orient(self.polys[room], sign=1.0)  # counter-clockwise: the room is on the left of each edge
        pts = [tuple(p) for p in poly.exterior.coords][:-1]
        edges: list[Edge] = []
        for i, a in enumerate(pts):
            b = pts[(i + 1) % len(pts)]
            length = math.dist(a, b)
            if length < 0.2:
                continue
            d = unit(geom.sub(b, a))
            edges.append(Edge(a=a, b=b, length=length, dir=d, normal=(-d[1], d[0])))
        for e in edges:
            line = LineString([e.a, e.b])
            for o in self.plan["openings"]:
                w = self.walls[o["wall"]]
                c = geom.along(w, o["at"])
                wd = geom.wall_dir(w)
                if (
                    abs(wd[0] * e.dir[1] - wd[1] * e.dir[0]) > 0.1
                    or line.distance(Point(c)) > w["thickness"] / 2 + 0.08
                ):
                    continue
                e0, e1 = geom.opening_ends(self.plan, o)
                t0, t1 = sorted((line.project(Point(e0)), line.project(Point(e1))))
                e.openings.append(EdgeOpening(o["id"], o["kind"], t0, t1, o["sill"], o["height"]))
        return edges

    # ---- keep-free zones
    def passage_mouths(self, room: str) -> list[tuple[dict, Polygon, Vec]]:
        """[(opening, free-floor rectangle in this room, a point 0.5 m inside the room in front of it)]."""
        out = []
        for o in self.plan["openings"]:
            side = next((s for s, r in self.joined[o["id"]].items() if r == room), None)
            if side is None or o["kind"] not in PASSAGES:
                continue
            e0, e1 = geom.opening_ends(self.plan, o)
            n = geom.side_vec(self.walls[o["wall"]], side)
            poly = Polygon([e0, e1, geom.add(e1, geom.mul(n, MOUTH_DEPTH)), geom.add(e0, geom.mul(n, MOUTH_DEPTH))])
            mid = geom.mul(geom.add(e0, e1), 0.5)
            out.append((o, poly, geom.add(mid, geom.mul(n, 0.5))))
        return out

    def swing_zone(self, o: dict, upto: float = 90.0) -> Polygon | None:
        """the floor a door leaf sweeps from closed to `upto` degrees open."""
        first = geom.door_leaf(self.plan, o, 0.0)
        if first is None:
            return None
        pts = [first.hinge] + [geom.door_leaf(self.plan, o, a).tip for a in range(0, int(upto) + 1, 10)]  # type: ignore[union-attr]
        z = Polygon(pts)
        return z if z.is_valid and z.area > 1e-4 else z.buffer(0)

    def keep_free(self, room: str) -> list[tuple[str, Polygon]]:
        """(what, zone): floor that solid furniture must leave free: in front of each passage and under each leaf
        that swings into this room."""
        zones = [(f"the doorway {o['id']}", poly) for o, poly, _ in self.passage_mouths(room)]
        for o in self.plan["openings"]:
            if "door" in o and o["door"]["swing"] == room:
                z = self.swing_zone(o)
                if z is not None:
                    zones.append((f"the swing of door {o['id']}", z))
        return zones

    def window_zones(self, room: str) -> list[tuple[dict, Polygon]]:
        out = []
        for e in self.edges(room):
            for eo in e.openings:
                if eo.window:
                    p = Polygon(
                        [
                            e.point(eo.t0 - 0.05),
                            e.point(eo.t1 + 0.05),
                            e.point(eo.t1 + 0.05, WINDOW_DEPTH),
                            e.point(eo.t0 - 0.05, WINDOW_DEPTH),
                        ]
                    )
                    out.append((self.openings[eo.id], p))
        return out

    def fixtures(self, room: str) -> list[dict]:
        return [f for f in self.plan["fixtures"] if f["room"] == room]

    def points(self, room: str, kind: str) -> list[dict]:
        return [p for p in self.plan["points"] if p["kind"] == kind and p.get("room") == room]


# ---- items ---------------------------------------------------------------------------------------------------------
def footprint(item: dict) -> Polygon:
    return geom.box_polygon(item["box"])


def z_range(item: dict) -> tuple[float, float]:
    b = item["box"]
    z = b.get("z", 0.0)
    return z, z + b["size"][2]


def is_solid(item: dict) -> bool:
    return bool(geom.kind_info(item["kind"])["solid"])


def union(polys: list[Polygon]) -> Polygon:
    return unary_union(polys) if polys else Polygon()
