"""Geometry layer: the five specs -> a list of objects (meshes plus the contract's metadata), no Blender.

Everything the contract fixes is decided here, once: wall skins split at openings and room boundaries, door
leaves posed per shot, parts, identities and keys. The Blender script only instantiates what this writes to
`build/scene.json`. Deterministic: the same specs give the same objects in the same order, and keys are the rank
of each object's identity tuple, so they do not change between runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from plan_your_dreams import spec
from plan_your_dreams.build import colors
from plan_your_dreams.build.mesh import Mesh, frustum, prism, rounded
from plan_your_dreams.build.shapes import DARK, GLASS, METAL, VENT_Z, Piece, build_shape
from plan_your_dreams.core import geom

RGB = colors.RGB
SKIN_MIN = 0.01  # shorter wall pieces are dropped (m)
WALL_KINDS_SOLID = ("exterior", "facade", "party", "interior", "parapet", "low")
NEAR = 0.1  # depth range start (m)
SUN_BEARING = 200.0  # compass bearing of the sun: the afternoon south-west, so facades and rooms differ in light
SUN_ELEVATION = 38.0
REPEAT_TOL = 0.03  # m: slack when one column, shaft or beam is found to lie inside another
OUTDOOR_STEP = 0.1  # m: a balcony or terrace floor lies this far below the floor inside (the door threshold)
GROUND_GAP = (
    0.02  # m: the ground lies at least this far below the lowest outdoor floor, never in the plane of any floor
)
VOID_MIN = 0.1  # m2: a smaller indoor area that no room covers is a rounding sliver, not a void
VOID_SLIVER = 0.04  # m: a strip narrower than twice this between walls and rooms is a gap in the drawing, not an area
COPING = 0.03  # m: thickness of the cap on a parapet or low wall
SCREEN_MIN = 1.5  # m: a "railing" wall at least this tall is a privacy screen (frosted panels), not a railing
RAIL_POST = 0.05  # m: post and handrail section of a railing or screen
POST_SPACING = 1.5  # m: at most this between railing posts
METAL_WORDS = ("metal", "steel", "iron", "bar", "wire", "picket", "baluster", "balustrade", "aluminium", "aluminum")
FROSTED: RGB = (0.84, 0.88, 0.9)
MAX_PANE = 1.8  # m: wider glazing is split into panes by thin mullions
SASH = 0.05  # m: stile and top rail of a glass door's sash
SASH_FOOT = 0.1  # m: its bottom rail
BEAM_DEPTH = 0.3  # m: a beam's depth below the ceiling when the plan gives none
CATEGORY_KIND = {
    "fixture": "fixture",
    "furniture": "furniture",
    "decor": "decor",
    "light": "light",
    "outdoor": "outdoor",
}


@dataclass
class Obj:
    """one object of the contract: identity, metadata and the pieces (meshes with a clay colour) it is drawn with."""

    spec: str
    ref: str | None
    kind: str
    name: str
    part: str | None = None
    side: str | None = None
    seg: int | None = None
    opening: str | None = None
    room: str | None = None
    glass: bool = False
    pieces: list[Piece] = field(default_factory=list)
    key: int = 0

    def identity(self) -> tuple:
        return (self.spec, self.ref, self.kind, self.part, self.side, self.seg, self.opening)

    def sort_key(self) -> tuple:
        spec_, ref, kind, part, side, seg, opening = self.identity()
        return (spec_, ref or "", kind, part or "", side or "", -1 if seg is None else seg, opening or "")

    def meshes(self) -> list[Mesh]:
        return [p.mesh for p in self.pieces]


@dataclass
class Scene:
    objects: list[Obj]  # static objects, in key order
    leaves: dict[str, Obj]  # opening id -> door leaf object (no pieces: they depend on the shot)
    shots: dict[str, dict[str, Any]]  # shot id -> camera, resolution, per-opening leaf pieces
    lights: list[dict[str, Any]]
    sun: dict[str, float]
    world: dict[str, Any]
    warnings: list[str]
    merged: dict[str, str] = field(default_factory=dict)  # structure the plan repeats -> the element built for both

    def shot_objects(self, shot_id: str) -> list[Obj]:
        """every object of one shot (static objects and that shot's door leaves), in key order."""
        pieces = self.shots[shot_id]["leaf_pieces"]
        leaves = []
        for oid, o in self.leaves.items():
            leaf = Obj(**{**o.__dict__, "pieces": pieces.get(oid, [])})
            leaves.append(leaf)
        return sorted([*self.objects, *leaves], key=lambda o: o.key)

    def to_json(self) -> dict[str, Any]:
        def piece(p: Piece) -> dict[str, Any]:
            v, f = rounded(p.mesh)
            return {
                "color": [round(x, 4) for x in p.color],
                "glass": p.glass,
                "v": [list(t) for t in v],
                "f": [list(t) for t in f],
            }

        def obj(o: Obj) -> dict[str, Any]:
            return {"key": o.key, "name": o.name, "glass": o.glass, "pieces": [piece(p) for p in o.pieces]}

        shots = {}
        for sid, s in self.shots.items():
            shots[sid] = {
                **{k: v for k, v in s.items() if k != "leaf_pieces"},
                "leaves": [
                    obj(Obj(**{**self.leaves[oid].__dict__, "pieces": ps})) for oid, ps in s["leaf_pieces"].items()
                ],
            }
        return {
            "objects": [obj(o) for o in self.objects],
            "shots": shots,
            "lights": self.lights,
            "sun": self.sun,
            "world": self.world,
            "warnings": self.warnings,
        }


def structure_box(kind: str, box: dict, ceiling: float) -> dict:
    """columns and shafts run from the floor to the ceiling; a beam hangs from the ceiling: its top at the ceiling,
    its depth from the box (or BEAM_DEPTH), its underside at the plan's z when that is given and fits. Other kinds
    are unchanged. A beam is never built on the floor (a plan without z used to put it there)."""
    out = {**box, "size": list(box["size"])}
    z = float(box.get("z", 0.0) or 0.0)
    if kind in ("column", "shaft"):
        out["z"] = 0.0
        out["size"][2] = ceiling
    elif kind == "beam":
        depth = float(out["size"][2]) if 0.05 <= float(out["size"][2]) <= 1.2 else BEAM_DEPTH
        if z <= 0.01 or z + depth > ceiling + 0.02:
            z = ceiling - depth
        out["z"], out["size"][2] = round(z, 3), round(ceiling - z, 3)
    return out


def unassigned_areas(plan: dict) -> list[Polygon]:
    """areas inside the outer walls that no room and no wall covers (a plan read with rooms missing or split leaves
    them): the builder floors and ceils them as bare unassigned areas, and the build check reports each with its
    area. Needs a closed ring of exterior, facade or party walls; with an open shell nothing is inside."""
    solid = [w for w in plan["walls"] if w["kind"] in ("exterior", "facade", "party", "interior")]
    if not solid:
        return []
    shapes = geom.wall_shapes({"walls": solid})
    shell = [s for w, s in zip(solid, shapes, strict=True) if w["kind"] != "interior"]
    if not shell:
        return []
    closed = unary_union(shell).buffer(0.05).buffer(-0.05)
    envelope = unary_union([Polygon(g.exterior) for g in getattr(closed, "geoms", [closed]) if not g.is_empty])
    solids = [f for f in (*plan.get("fixtures", []), *plan.get("x_structure", [])) if f["kind"] in ("shaft", "column")]
    covered = unary_union(
        [*shapes, *(Polygon(r["polygon"]) for r in plan["rooms"]), *(geom.box_polygon(f["box"]) for f in solids)]
    )
    gap = envelope.difference(covered).buffer(-VOID_SLIVER).buffer(VOID_SLIVER)
    out = [g for g in getattr(gap, "geoms", [gap]) if not g.is_empty and g.area >= VOID_MIN]
    return sorted(out, key=lambda g: (round(g.centroid.y, 2), round(g.centroid.x, 2)))


def ground_level(plan: dict, warnings: list[str] | None = None) -> float:
    """height of the ground top. The home's floor is at z 0 and a balcony or terrace floor a step below it, so the
    ground is always below that step: it is never in the plane of a floor and never above one. With the storey
    known (storey.floor_level) it lies that many storeys down; with it unknown it lies one storey down (and the
    build report says so), so a floor never z-fights the ground and the outdoor floors show."""
    st = plan["storey"]
    storey = st["ceiling_height"] + st.get("slab", 0.3)
    level = st.get("floor_level")
    if level is None:
        ground = -storey
        if warnings is not None:
            warnings.append(
                f"storey unknown (storey.floor_level is missing): the ground is placed one storey ({storey:.2f} m) "
                "below the floor, so that it cannot cut the floors; the home's real height above the street is unknown"
            )
    else:
        ground = -level * storey
    return min(ground, -(OUTDOOR_STEP + GROUND_GAP))


def cross2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[1] - a[1] * b[0]


# ---- wall pieces ---------------------------------------------------------------------------------------------------
def wall_box(w: dict, a: float, b: float, o0: float, o1: float, z0: float, z1: float) -> Mesh:
    """the part of wall w between distances a..b along it and offsets o0..o1 from the centreline (positive = left)."""
    n = geom.wall_left(w)
    pa, pb = geom.along(w, a), geom.along(w, b)
    pts = [(p[0] + n[0] * o, p[1] + n[1] * o) for p, o in ((pa, o0), (pb, o0), (pb, o1), (pa, o1))]
    return prism(pts, z0, z1)


def skin_runs(plan: dict, w: dict, side: str) -> list[tuple[str, float, float]]:
    """[(room, a, b)] wall skin intervals on one side, without junctions, with the sampled boundaries of
    geom.rooms_along closed up: a skin runs into a junction (hidden inside the other wall) and two rooms meet at
    the middle of the gap between their last and first samples."""
    runs = geom.rooms_along(plan, w, side)
    out: list[tuple[str, float, float]] = []
    for i, (room, t0, t1) in enumerate(runs):
        if room == "junction":
            continue
        a = 0.0 if i == 0 else None
        b = geom.wall_len(w) if i == len(runs) - 1 else None
        if a is None:
            prev = runs[i - 1]
            a = prev[2] if prev[0] == "junction" else (prev[2] + t0) / 2
            if prev[0] == "junction":
                a = prev[2]  # the last sample inside the junction: no gap, the overlap is inside the other wall
        if b is None:
            nxt = runs[i + 1]
            b = nxt[1] if nxt[0] == "junction" else (t1 + nxt[1]) / 2
        if b - a >= SKIN_MIN:
            out.append((room, a, b))
    return out


def split_at_openings(a: float, b: float, openings: list[dict]) -> list[tuple[str, float, float, dict | None]]:
    """cut an interval at the openings that overlap it: ('seg', a, b, None) between them, ('open', a, b, o) for each."""
    out: list[tuple[str, float, float, dict | None]] = []
    cur = a
    for o in sorted(openings, key=lambda o: geom.opening_span(o)):
        s0, s1 = geom.opening_span(o)
        lo, hi = max(a, s0), min(b, s1)
        if hi - lo < SKIN_MIN:
            continue
        if lo - cur >= SKIN_MIN:
            out.append(("seg", cur, lo, None))
        out.append(("open", lo, hi, o))
        cur = hi
    if b - cur >= SKIN_MIN:
        out.append(("seg", cur, b, None))
    return out


class Builder:
    def __init__(self, specs: dict[str, Any]):
        n = geom.normalize(specs["plan"], specs["furnish"], specs["shots"], specs["site"])
        self.plan, self.furnish, self.shots, self.site = n["plan"], n["furnish"], n["shots"], n["site"]
        self.style = specs["style"]
        self.rooms = {r["id"]: r for r in self.plan["rooms"]}
        self.polys = geom.room_polygons(self.plan)
        self.walls = geom.walls_by_id(self.plan)
        self.openings = self.plan["openings"]
        self.objs: list[Obj] = []
        self.warnings: list[str] = []
        st = self.plan["storey"]
        self.ceiling = st["ceiling_height"]
        self.slab = st.get("slab", 0.3)
        self.ground = ground_level(self.plan, self.warnings)
        self.merged: dict[str, str] = {}
        self.voids = unassigned_areas(self.plan)
        self.void_area = unary_union(self.voids) if self.voids else Polygon()
        self.materials = self.style.get("materials", {})

    # ---- helpers
    def add(self, o: Obj) -> Obj:
        self.objs.append(o)
        return o

    def color(self, kind: str, *texts: str | None) -> RGB:
        return colors.main_and_accent(*texts, self.materials.get(kind), kind=kind)[0]

    def surface_color(self, room_id: str | None, which: str) -> RGB:
        """clay colour of a room's wall, floor or ceiling from the style; no room: the style's own default surface."""
        room = self.rooms.get(room_id) or {"id": "", "kind": "other"}
        text = geom.surface(self.style, room, which)
        return colors.main_and_accent(text, kind={"wall": "wall", "floor": "floor", "ceiling": "ceiling"}[which])[0]

    def room_of_opening(self, o: dict) -> str:
        joined = geom.rooms_joined(self.plan, o)
        cands = [r for r in (joined["left"], joined["right"]) if r != "outside"]
        indoor = [r for r in cands if not self.rooms[r]["outdoor"]]
        return (indoor or cands or ["outside"])[0]

    # ---- the shell
    def walls_and_openings(self) -> None:
        by_wall: dict[str, list[dict]] = {}
        for o in self.openings:
            by_wall.setdefault(o["wall"], []).append(o)
        for w in self.plan["walls"]:
            if w["kind"] == "railing":
                self.railing(w)
                continue
            skins: list[Obj] = []
            ext_a, ext_b = self.corner_fill(w)
            for side in ("left", "right"):
                seg_i = 0
                for room, a, b in skin_runs(self.plan, w, side):
                    if room == "outside":  # close the notch at an outside corner, once
                        a, b = (a - ext_a if a == 0.0 else a), (b + ext_b if b == geom.wall_len(w) else b)
                    colour = (
                        self.surface_color(room, "wall")
                        if room != "outside"
                        else colors.DEFAULT_BY_KIND["wall"]
                        if self.faces_void(w, side, (a + b) / 2)
                        else colors.DEFAULT_BY_KIND["building"]
                    )
                    o0, o1 = (0.0, w["thickness"] / 2) if side == "left" else (-w["thickness"] / 2, 0.0)
                    # on a balcony or terrace the skin reaches down to its floor, a step below the floor inside
                    z0 = -OUTDOOR_STEP if room in self.rooms and self.rooms[room]["outdoor"] else 0.0
                    for what, lo, hi, op in split_at_openings(a, b, by_wall.get(w["id"], [])):
                        if what == "seg":
                            skins.append(
                                self.skin(
                                    w,
                                    side,
                                    "seg",
                                    room,
                                    colour,
                                    wall_box(w, lo, hi, o0, o1, z0, w["height"]),
                                    seg=seg_i,
                                )
                            )
                            seg_i += 1
                            continue
                        top = self.opening_z(w, op)[1]
                        if top < w["height"] - SKIN_MIN:
                            skins.append(
                                self.skin(
                                    w,
                                    side,
                                    "lintel",
                                    room,
                                    colour,
                                    wall_box(w, lo, hi, o0, o1, top, w["height"]),
                                    opening=op["id"],
                                )
                            )
                        if op["sill"] - z0 > SKIN_MIN:
                            skins.append(
                                self.skin(
                                    w,
                                    side,
                                    "sill",
                                    room,
                                    colour,
                                    wall_box(w, lo, hi, o0, o1, z0, op["sill"]),
                                    opening=op["id"],
                                )
                            )
            self.number_duplicates(skins)
            self.objs += skins
            for o in by_wall.get(w["id"], []):
                self.opening(w, o)
            if w["kind"] in ("parapet", "low"):
                self.coping(w)

    def faces_void(self, w: dict, side: str, t: float) -> bool:
        """is the face of w at distance t along it, on this side, an indoor area that no room covers?"""
        if self.void_area.is_empty:
            return False
        p = geom.add(geom.along(w, t), geom.mul(geom.side_vec(w, side), w["thickness"] / 2 + 0.05))
        return self.void_area.buffer(0.02).contains(Point(p))

    def corner_fill(self, w: dict) -> tuple[float, float]:
        """how far to extend the outside skins at the start and end of w, so that two walls meeting at a corner
        leave no notch: half the other wall's thickness, by the wall whose id sorts first (so it happens once)."""
        out = []
        for end in (w["a"], w["b"]):
            meet = [
                o
                for o in self.plan["walls"]
                if o["id"] != w["id"]
                and o["kind"] != "railing"
                and any(math.dist(end, e) < 0.02 for e in (o["a"], o["b"]))
                and abs(cross2(geom.wall_dir(w), geom.wall_dir(o))) > 0.1  # a corner, not a straight continuation
            ]
            out.append(max(o["thickness"] for o in meet) / 2 if meet and all(w["id"] < o["id"] for o in meet) else 0.0)
        return out[0], out[1]

    def skin(
        self,
        w: dict,
        side: str,
        part: str,
        room: str,
        colour: RGB,
        mesh: Mesh,
        seg: int | None = None,
        opening: str | None = None,
    ) -> Obj:
        tail = f"seg {seg}" if part == "seg" else f"{part} {opening}"
        return Obj(
            "plan",
            w["id"],
            "wall",
            f"{w['id']} {side} {tail}",
            part,
            side,
            seg,
            opening,
            room,
            pieces=[Piece(mesh, colour)],
        )

    @staticmethod
    def number_duplicates(skins: list[Obj]) -> None:
        """a lintel or sill cut in two by a room boundary would repeat its identity: number the pieces."""
        groups: dict[tuple, list[Obj]] = {}
        for s in skins:
            if s.part != "seg":
                groups.setdefault((s.ref, s.side, s.part, s.opening), []).append(s)
        for g in groups.values():
            if len(g) > 1:
                for i, s in enumerate(g):
                    s.seg = i
                    s.name += f" {i}"

    def railing(self, w: dict) -> None:
        """a railing wall is a glass balustrade (or metal bars when the style says metal) between posts, with a
        handrail, at the wall's height; one that is SCREEN_MIN tall or more is a privacy screen: frosted panels in
        a thin frame. Neither is a wall."""
        rooms = [geom.probe(self.plan, w, geom.wall_len(w) / 2, s, self.polys) for s in ("left", "right")]
        room = next((r for r in rooms if r != "outside"), "outside")
        z0 = -OUTDOOR_STEP if room == "outside" or self.rooms[room]["outdoor"] else 0.0
        length, h = geom.wall_len(w), w["height"]
        screen = bool(w.get("x_screen")) or h >= SCREEN_MIN
        text = (self.materials.get("railing") or "").lower()
        bars = not screen and any(k in text for k in METAL_WORDS) and "glass" not in text
        half = RAIL_POST / 2

        def box(a: float, b: float, za: float, zb: float, t: float = RAIL_POST) -> Mesh:
            return wall_box(w, a, b, -t / 2, t / 2, z0 + za, z0 + zb)

        n = max(1, math.ceil(length / POST_SPACING))
        posts = [length * i / n for i in range(n + 1)]
        metal = [box(max(0.0, x - half), min(length, x + half), 0.0, h) for x in posts]  # the posts
        metal.append(box(0.0, length, h - RAIL_POST, h))  # the handrail
        pieces: list[Piece] = []
        if bars:
            metal.append(box(0.0, length, 0.05, 0.05 + 0.03))  # the bottom rail
            k = max(1, math.ceil(length / 0.12))
            metal += [
                box(length * (i + 0.5) / k - 0.008, length * (i + 0.5) / k + 0.008, 0.08, h - RAIL_POST, 0.016)
                for i in range(k)
            ]
        else:
            metal.append(box(0.0, length, 0.0, 0.06 if not screen else RAIL_POST))  # the foot channel
            pane = [
                wall_box(w, a + half, b - half, -0.006, 0.006, z0 + 0.06, z0 + h - RAIL_POST)
                for a, b in pairwise(posts)
            ]
            pieces = [Piece(m, FROSTED if screen else GLASS, not screen) for m in pane]
        col = self.color("railing") if not screen else colors.shade(self.color("railing"), 1.6)
        self.add(
            Obj("plan", w["id"], "railing", f"railing {w['id']}", room=room, pieces=[Piece(m, col) for m in metal])
        )
        if pieces:
            part = "screen" if screen else "glass"
            name = f"{part} {w['id']}"
            self.add(Obj("plan", w["id"], "railing", name, part, room=room, glass=not screen, pieces=pieces))

    def coping(self, w: dict) -> None:
        """a parapet or low wall is capped: a slightly wider slab on top, so it reads as a parapet, not a plain wall."""
        t = w["thickness"] + 0.06
        mesh = wall_box(w, 0.0, geom.wall_len(w), -t / 2, t / 2, w["height"], w["height"] + COPING)
        self.add(
            Obj(
                "plan",
                w["id"],
                "railing",
                f"coping {w['id']}",
                "coping",
                pieces=[Piece(mesh, colors.WORDS["concrete"])],
            )
        )

    @staticmethod
    def opening_z(w: dict, o: dict) -> tuple[float, float]:
        """(sill, head) of an opening: from the plan, the head never above the top of its wall."""
        return o["sill"], min(o["sill"] + o["height"], w["height"])

    def opening(self, w: dict, o: dict) -> None:
        s0, s1 = geom.opening_span(o)
        t = w["thickness"]
        room = self.room_of_opening(o)
        z0, z1 = self.opening_z(w, o)
        if o["kind"] == "opening":
            return
        if o["kind"] in geom.DOOR_KINDS:
            bar, depth = 0.05, t
            col = self.color("door_frame", self.materials.get("door"))
            kind, name = "door_frame", f"door frame {o['id']}"
        else:
            bar, depth = 0.04, min(t, 0.07)
            col = self.color("window_frame")
            kind, name = "window_frame", f"window frame {o['id']}"
        d = depth / 2
        meshes = [
            wall_box(w, s0, s0 + bar, -d, d, z0, z1),
            wall_box(w, s1 - bar, s1, -d, d, z0, z1),
            wall_box(w, s0 + bar, s1 - bar, -d, d, z1 - bar, z1),
        ]
        gx0, gx1, gz0, gz1 = s0 + bar, s1 - bar, z0 + (bar if z0 > SKIN_MIN else 0.0), z1 - bar
        pieces = [Piece(m, col) for m in meshes]
        if kind == "window_frame":
            if z0 > SKIN_MIN:
                pieces.append(Piece(wall_box(w, gx0, gx1, -d, d, z0, z0 + bar), col))
            # wide glazing is a row of panes between thin mullions (a sliding door is at least two)
            panes = max(2 if o["kind"] == "sliding_door" else 1, math.ceil((gx1 - gx0) / MAX_PANE))
            for i in range(1, panes):
                mid = gx0 + (gx1 - gx0) * i / panes
                pieces.append(Piece(wall_box(w, mid - 0.015, mid + 0.015, -d, d, z0, z1), col))
            if o["kind"] == "glass_door":
                # a glass door is a door panel in the glazing: a sash (stiles, top and bottom rail) and a handle
                gx0, gx1, gz0, gz1 = gx0 + SASH, gx1 - SASH, max(gz0, z0) + SASH_FOOT, gz1 - SASH
                for a, b in ((s0 + bar, gx0), (gx1, s1 - bar)):
                    pieces.append(Piece(wall_box(w, a, b, -d, d, z0, z1 - bar), col))
                pieces.append(Piece(wall_box(w, gx0, gx1, -d, d, gz1, z1 - bar), col))
                pieces.append(Piece(wall_box(w, gx0, gx1, -d, d, z0, gz0), col))
                free = (
                    gx0 if o.get("door", {}).get("hinge") == "b" else gx1
                )  # the handle at the end away from the hinge
                hx = free - 0.04 if free == gx1 else free + 0.04
                for side in (1, -1):
                    pieces.append(
                        Piece(
                            wall_box(w, hx - 0.01, hx + 0.01, *sorted((side * d, side * (d + 0.04))), 0.9, 1.15), DARK
                        )
                    )
        self.add(Obj("plan", o["id"], kind, name, "frame", room=room, opening=o["id"], pieces=pieces))
        if kind == "window_frame":
            glass = wall_box(w, gx0, gx1, -0.006, 0.006, gz0, gz1)
            self.add(
                Obj(
                    "plan",
                    o["id"],
                    "glass",
                    f"glass {o['id']}",
                    "glass",
                    room=room,
                    opening=o["id"],
                    glass=True,
                    pieces=[Piece(glass, GLASS, True)],
                )
            )

    def door_pieces(self, o: dict, angle: float) -> list[Piece]:
        """the leaf (or both leaves of a double door) at the given angle, with a handle on the free end."""
        leaves = [geom.door_leaf(self.plan, o, angle)]
        if o["kind"] == "double_door":
            other = {**o, "door": {**o["door"], "hinge": "b" if o["door"]["hinge"] == "a" else "a"}}
            leaves.append(geom.door_leaf(self.plan, other, angle))
        col = self.color("door")
        out: list[Piece] = []
        z0, z1 = self.opening_z(self.walls[o["wall"]], o)
        h = z1 - 0.05  # the leaf stops a little under the frame head
        for lf in leaves:
            if lf is None:
                continue
            dx, dy = geom.sub(lf.tip, lf.hinge)
            length = math.hypot(dx, dy)
            u, n = (dx / length, dy / length), (-dy / length, dx / length)

            def rect(t0: float, t1: float, half: float, z0: float, z1: float, lf=lf, u=u, n=n) -> Mesh:
                p = lambda s, o_: (lf.hinge[0] + u[0] * s + n[0] * o_, lf.hinge[1] + u[1] * s + n[1] * o_)
                return prism([p(t0, -half), p(t1, -half), p(t1, half), p(t0, half)], z0, z1)

            out.append(Piece(rect(0, length, 0.02, z0, h), col))
            out.append(Piece(rect(length - 0.14, length - 0.06, 0.05, z0 + 0.98, z0 + 1.02), DARK))  # handle
        return out

    def rooms_floors_ceilings(self) -> None:
        for r in self.plan["rooms"]:
            poly = [tuple(p) for p in r["polygon"]]
            # a balcony or terrace is a slab: it has thickness and no ceiling
            top = -OUTDOOR_STEP if r["outdoor"] else 0.0  # a balcony or terrace is a step below the floor inside
            floor = prism(poly, -self.slab if r["outdoor"] else -0.01, top)
            self.add(
                Obj(
                    "plan",
                    r["id"],
                    "floor",
                    f"floor {r['id']}",
                    room=r["id"],
                    pieces=[Piece(floor, self.surface_color(r["id"], "floor"))],
                )
            )
            if not r["outdoor"]:
                ch = r["ceiling_height"]
                self.add(
                    Obj(
                        "plan",
                        r["id"],
                        "ceiling",
                        f"ceiling {r['id']}",
                        room=r["id"],
                        pieces=[Piece(prism(poly, ch, ch + 0.02), self.surface_color(r["id"], "ceiling"))],
                    )
                )
        # indoor area that no room covers: a bare floor and ceiling (the build check reports it with its area)
        for i, g in enumerate(self.voids):
            ring = list(g.exterior.coords)[:-1]
            for kind, z0, z1, col in (
                ("floor", -0.01, 0.0, self.surface_color(None, "floor")),
                ("ceiling", self.ceiling, self.ceiling + 0.02, self.surface_color(None, "ceiling")),
            ):
                self.add(
                    Obj(
                        "context",
                        f"unassigned{i}",
                        kind,
                        f"unassigned {kind} {i}",
                        pieces=[Piece(prism(ring, z0, z1), col)],
                    )
                )

    # ---- items
    def items(self) -> None:
        # structure that touches walls or lies outside rooms (plan x_structure) is built like any fixture
        sources = [("plan", f) for f in [*self.plan["fixtures"], *self.plan.get("x_structure", [])]]
        sources += [("furnish", f) for f in self.furnish["items"]]
        heating = self.plan["storey"].get("heating")
        mirrored = self.mirrored_basins()
        defaults: dict[str, list[str]] = {}
        self.merged = self.repeated_structure(sources)
        for spec_name, it in sources:
            if it["id"] in self.merged and spec_name == "plan":
                continue  # built once, as the element it repeats
            room = self.rooms.get(it["room"])
            ceiling = room.get("ceiling_height", self.ceiling) if room else self.ceiling
            kind = it["kind"]
            if kind == "radiator" and spec_name == "furnish" and heating == "underfloor":
                # the plan says how the home is heated; a radiator there must come from the plan's own symbols
                self.warnings.append(f"{it['id']}: no radiator in a home with underfloor heating: left out")
                continue
            it = {**it, "box": structure_box(kind, it["box"], ceiling)}
            if room and room["outdoor"]:  # an outdoor floor is a step down
                it["box"]["z"] = it["box"].get("z", 0.0) - OUTDOOR_STEP
            if kind not in spec.kinds():
                self.warnings.append(f"{it['id']}: unknown kind {kind!r}, built as a plain box")
            info = geom.kind_info(kind)
            opts = {"hung_default": self.site.get("dwelling") != "house", "mirror": it["id"] in mirrored}
            shape = build_shape(
                kind, it["box"], it.get("parts"), it.get("desc"), self.materials.get(kind), ceiling, opts
            )
            for d in shape.defaults:
                defaults.setdefault(d, []).append(it["id"])
            for p in shape.missing:
                self.warnings.append(f"{it['id']}: part {p!r} is not drawn by the {kind} shape")
            okind = CATEGORY_KIND.get(info["category"], "other")
            if shape.main:
                self.add(Obj(spec_name, it["id"], okind, it["id"], room=it["room"], pieces=shape.main))
            for part, pieces in shape.parts.items():
                glass = any(p.glass for p in pieces)
                self.add(
                    Obj(
                        spec_name,
                        it["id"],
                        okind,
                        f"{it['id']} {part}",
                        part,
                        room=it["room"],
                        glass=glass,
                        pieces=pieces,
                    )
                )

        said = {
            "toilet": "wall-hung (the plan gives no hint; the default for an apartment)",
            "basin": "wall-hung (the plan gives no hint)",
            "vent": f"wall-mounted at {VENT_Z} m (the plan gives no height)",
        }
        for what, ids in defaults.items():
            self.warnings.append(f"{what} {', '.join(ids)}: built {said[what]}")

    def repeated_structure(self, sources: list[tuple[str, dict]]) -> dict[str, str]:
        """structure the plan lists twice: a column, shaft or beam of the same kind and height whose footprint lies
        inside another's is the same piece of building read twice (a shaft drawn inside the shaft that holds it).
        It would be built over the other, unseen and wasteful: it is built once, and the build says so.
        -> {repeated id: id of the element that is built}."""
        cands = []
        for spec_name, it in sources:
            if spec_name != "plan" or it["kind"] not in ("column", "shaft", "beam"):
                continue
            room = self.rooms.get(it["room"])
            ch = room.get("ceiling_height", self.ceiling) if room else self.ceiling
            box = structure_box(it["kind"], it["box"], ch)
            cands.append((it, geom.box_polygon(box), round(box.get("z", 0.0), 2), round(box["size"][2], 2)))
        # the larger footprint is kept; on a tie the earlier entry
        cands.sort(key=lambda c: -c[1].area)
        merged: dict[str, str] = {}
        for i, (it, fp, z, h) in enumerate(cands):
            for other, ofp, oz, oh in cands[:i]:
                if other["id"] in merged or other["kind"] != it["kind"] or (z, h) != (oz, oh):
                    continue
                if fp.area > 0 and fp.difference(ofp.buffer(REPEAT_TOL)).area <= 0.02 * fp.area:
                    merged[it["id"]] = other["id"]
                    self.warnings.append(
                        f"{it['kind']} {it['id']}: lies inside {other['kind']} {other['id']} (same kind and height): "
                        f"built once, as {other['id']}"
                    )
                    break
        return merged

    def mirrored_basins(self) -> set[str]:
        """ids of the basins a mirror light serves: the nearest basin in the light's room, for each light."""
        basins = [f for f in self.plan["fixtures"] if f["kind"] == "basin"]
        out: set[str] = set()
        for p in self.plan["points"]:
            if p["kind"] != "wall_light" or "mirror" not in (p.get("serves") or "").lower():
                continue
            room = p.get("room") or geom.room_at(self.plan, tuple(p["at"]), self.polys, tol=0.1)
            near = [b for b in basins if b["room"] == room] or basins
            if near:
                out.add(min(near, key=lambda b: math.dist(b["box"]["at"], p["at"]))["id"])
        return out

    def point_lights(self) -> None:
        for p in self.plan["points"]:
            room = p.get("room") or geom.room_at(self.plan, tuple(p["at"]), self.polys, tol=0.1)
            x, y = p["at"]
            ch = (
                self.rooms[room]["ceiling_height"]
                if room in self.rooms and not self.rooms[room]["outdoor"]
                else self.ceiling
            )
            if p["kind"] == "ceiling_light":
                m = frustum(x, y, 0.13, 0.13, ch - 0.03, ch, top=1.0)
                self.add(
                    Obj(
                        "plan",
                        p["id"],
                        "light",
                        f"ceiling light {p['id']}",
                        room=room,
                        pieces=[Piece(m, (0.95, 0.94, 0.9))],
                    )
                )
            elif p["kind"] == "wall_light":
                z = p.get("height", 2.0)
                m = prism(
                    [(x - 0.07, y - 0.07), (x + 0.07, y - 0.07), (x + 0.07, y + 0.07), (x - 0.07, y + 0.07)],
                    z - 0.1,
                    z + 0.1,
                )
                lamp = (0.9, 0.89, 0.85) if "mirror" in (p.get("serves") or "").lower() else METAL
                self.add(Obj("plan", p["id"], "light", f"wall light {p['id']}", room=room, pieces=[Piece(m, lamp)]))

    # ---- context
    def footprint(self, outdoor: bool = False) -> Polygon | MultiPolygon:
        parts = [
            geom.wall_footprint(w)
            for w in self.plan["walls"]
            if w["kind"] in WALL_KINDS_SOLID and w["kind"] not in ("parapet", "low")
        ]
        parts += [Polygon(r["polygon"]) for r in self.plan["rooms"] if not r["outdoor"]]
        return unary_union(parts).buffer(0.02).buffer(-0.02).simplify(0.005)

    def context(self) -> None:
        fp = self.footprint()
        polys = [fp] if isinstance(fp, Polygon) else list(fp.geoms)
        storey = self.ceiling + self.slab
        above = self.site.get("storeys_above", 0)
        for i, poly in enumerate(polys):
            ring = list(poly.exterior.coords)[:-1]
            sfx = "" if len(polys) == 1 else f" {i}"
            self.add(
                Obj(
                    "context",
                    f"slab{i or ''}",
                    "context",
                    f"slab{sfx}",
                    room="outside",
                    pieces=[Piece(prism(ring, -self.slab, -0.011), colors.DEFAULT_BY_KIND["slab"])],
                )
            )
            if self.ground < -self.slab:
                self.add(
                    Obj(
                        "context",
                        f"building_below{i or ''}",
                        "context",
                        f"building below{sfx}",
                        room="outside",
                        pieces=[Piece(prism(ring, self.ground, -self.slab), colors.DEFAULT_BY_KIND["building"])],
                    )
                )
            if above:
                top = self.ceiling + above * storey
                self.add(
                    Obj(
                        "context",
                        f"building_above{i or ''}",
                        "context",
                        f"building above{sfx}",
                        room="outside",
                        pieces=[Piece(prism(ring, self.ceiling + 0.025, top), colors.DEFAULT_BY_KIND["building"])],
                    )
                )
        ctx = self.site.get("context", {})
        green = ctx.get("kind") in ("suburb", "rural", "village", "garden")
        gcol = (0.38, 0.5, 0.3) if green else colors.DEFAULT_BY_KIND["ground"]
        ends = [p for w in self.plan["walls"] for p in (w["a"], w["b"])] or [(0.0, 0.0)]
        c = [sum(p[i] for p in ends) / len(ends) for i in (0, 1)]
        g = 500.0
        ground = prism(
            [(c[0] - g, c[1] - g), (c[0] + g, c[1] - g), (c[0] + g, c[1] + g), (c[0] - g, c[1] + g)],
            self.ground - 0.5,
            self.ground,
        )
        self.add(Obj("context", "ground", "context", "ground", room="outside", pieces=[Piece(ground, gcol)]))
        ncol = self.color("neighbour", ctx.get("view") if "brick" in (ctx.get("view") or "").lower() else None)
        for i, nb in enumerate(self.site.get("neighbours", [])):
            box = nb["box"]
            poly = geom.box_corners(box)
            z0 = self.ground + box.get("z", 0.0)
            self.add(
                Obj(
                    "site",
                    f"neighbour_{i}",
                    "context",
                    f"neighbour {i}",
                    room="outside",
                    pieces=[Piece(prism(poly, z0, z0 + box["size"][2]), ncol)],
                )
            )

    # ---- lights, shots
    def lights_and_sun(self) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """a soft fill under each indoor ceiling (the clay is lit by daylight but interiors must not go black) and
        the sun from a fixed compass bearing, turned into plan axes by the site's north."""
        lights = []
        for r in self.plan["rooms"]:
            if r["outdoor"]:
                continue
            poly = self.polys[r["id"]]
            x0, y0, x1, y1 = poly.bounds
            c = poly.representative_point()
            lights.append(
                {
                    "pos": [round(c.x, 3), round(c.y, 3), round(r["ceiling_height"] - 0.05, 3)],
                    "size": round(max(0.5, 0.6 * min(x1 - x0, y1 - y0)), 3),
                    "energy": round(12.0 * poly.area, 1),
                }
            )
        north = self.site.get("north_deg", 90.0)
        sun = {"heading": round(north - SUN_BEARING, 2), "elevation": SUN_ELEVATION, "strength": 3.0}
        return lights, sun

    def shot_info(self, sh: dict, res: list[int], sensor: float) -> dict[str, Any]:
        pieces: dict[str, list[Piece]] = {}
        for o in self.openings:
            if o["kind"] in geom.DOOR_KINDS and "door" in o:
                pieces[o["id"]] = self.door_pieces(o, float(sh["doors"].get(o["id"], geom.door_angle(o, sh))))
        return {
            "camera": {
                "at": [float(sh["at"][0]), float(sh["at"][1])],
                "z": float(sh["eye"]),
                "heading": float(sh["heading"]),
                "pitch": float(sh["pitch"]),
                "lens": float(sh["lens"]),
                "sensor_mm": float(sensor),
            },
            "resolution": list(res),
            "leaf_pieces": pieces,
        }

    def build(self) -> Scene:
        self.walls_and_openings()
        self.rooms_floors_ceilings()
        self.items()
        self.point_lights()
        self.context()
        leaves = {}
        for o in self.openings:
            if o["kind"] in geom.DOOR_KINDS and "door" in o:
                swing = o["door"]["swing"]
                leaves[o["id"]] = Obj(
                    "plan", o["id"], "door_leaf", f"door leaf {o['id']}", "leaf", room=swing, opening=o["id"]
                )
        everything = sorted([*self.objs, *leaves.values()], key=Obj.sort_key)
        for i, o in enumerate(everything, 1):
            o.key = i
        if len(everything) >= 32768:
            raise ValueError(f"{len(everything)} objects do not fit the 15-bit ID code")
        res = self.shots.get("resolution", [1280, 720])
        shots = {sh["id"]: self.shot_info(sh, res, self.shots["sensor_mm"]) for sh in self.shots["shots"]}
        lights, sun = self.lights_and_sun()
        for s in shots.values():
            s["near"], s["far"] = (
                NEAR,
                far_for(
                    s, [*self.objs, *(Obj(**{**leaves[k].__dict__, "pieces": v}) for k, v in s["leaf_pieces"].items())]
                ),
            )
        return Scene(
            objects=[o for o in everything if not any(o is leaf for leaf in leaves.values())],
            leaves=leaves,
            shots=shots,
            lights=lights,
            sun=sun,
            world={"ground": self.ground},
            warnings=self.warnings,
            merged=dict(self.merged),
        )


def far_for(shot: dict, objs: list[Obj]) -> float:
    """the far end of the depth range: the farthest vertex of any object except the endless ground, rounded up."""
    cx, cy = shot["camera"]["at"]
    cz = shot["camera"]["z"]
    far = 0.0
    for o in objs:
        if o.ref == "ground":
            continue
        for m in o.meshes():
            for x, y, z in m[0]:
                far = max(far, math.dist((x, y, z), (cx, cy, cz)))
    return float(math.ceil(max(far, 12.0)) + 1)


def build_scene(specs: dict[str, Any]) -> Scene:
    return Builder(specs).build()
