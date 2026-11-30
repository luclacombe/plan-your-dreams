"""Rule-based furniture layout: a sensible, validated set for every room, from the plan alone.

One generic placer does the work: it proposes candidate boxes (against each wall edge, or free on a grid), a recipe
scores them with taste rules (bed head away from the door, sofa facing the TV point, dining table under the ceiling
light, desk by a window), and the first candidate that passes every validator (`validate.item_problems`, then the
walkway check) is placed. A set that cannot be placed is skipped with a note, never forced.

Each item records `layer: style` (the rule-based set). Descriptions come from the style's `materials`, so the
layout can be redescribed when the style changes (`describe`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from shapely.geometry import Point

from plan_your_dreams.core import geom
from plan_your_dreams.design.space import Edge, Space, footprint
from plan_your_dreams.design.validate import item_problems, walkway_problems

KITCHEN_KINDS = {
    "kitchen_run",
    "kitchen_island",
    "tall_unit",
    "fridge",
    "oven",
    "dishwasher",
    "hob",
    "sink",
    "extractor",
}
OUTDOOR = {"balcony", "terrace", "loggia", "garden"}
MAX_TRIES = 80  # candidates validated per placement, best first


# ---- descriptions --------------------------------------------------------------------------------------------------
def describe(item: dict, materials: dict[str, str]) -> str:
    """what the painter must make of an item: its plain description plus the style's material for its kind."""
    kind, w = item["kind"], item["box"]["size"][0]
    base = {
        "sofa": f"a {'three' if w >= 2.0 else 'two'}-seat sofa",
        "armchair": "an armchair",
        "coffee_table": "a low coffee table",
        "side_table": "a small side table",
        "tv_unit": "a low media unit with a flat-screen TV on it",
        "bookshelf": "a tall open bookshelf with a few books and objects",
        "sideboard": "a sideboard",
        "dining_table": "a rectangular dining table",
        "dining_chair": "a dining chair",
        "bed": f"a {'double' if w >= 1.3 else 'single'} bed with a headboard",
        "bedside_table": "a small bedside table with a table lamp",
        "wardrobe": "a freestanding wardrobe",
        "dresser": "a chest of drawers",
        "desk": "a desk",
        "desk_chair": "a desk chair",
        "stool": "a stool",
        "bench": "a bench",
        "ottoman": "an ottoman",
        "rug": "a flat rug",
        "plant": "a tall leafy plant in a pot",
        "art": "a framed picture",
        "mirror": "a mirror",
        "curtain": "a pair of curtains",
        "floor_lamp": "a floor lamp",
        "table_lamp": "a table lamp",
        "pendant_lamp": "a pendant lamp hanging from the ceiling",
        "wall_lamp": "a wall lamp",
        "outdoor_chair": "an outdoor chair",
        "outdoor_table": "a small outdoor table",
        "planter": "a planter with plants",
    }.get(kind, f"a {kind.replace('_', ' ')}")
    mat = materials.get(kind)
    return f"{base}, {mat}" if mat else base


# ---- geometry helpers ----------------------------------------------------------------------------------------------
def r3(x: float) -> float:
    return round(x, 3)


def norm_deg(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def angle_diff(a: float, b: float) -> float:
    return abs(norm_deg(a - b))


def bearing(a: geom.Vec, b: geom.Vec) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def make_box(at: geom.Vec, size: Iterable[float], facing: float, z: float = 0.0) -> dict:
    box: dict[str, Any] = {"at": [r3(at[0]), r3(at[1])], "size": [r3(s) for s in size], "facing": r3(norm_deg(facing))}
    if z:
        box["z"] = r3(z)
    return box


@dataclass
class Cand:
    box: dict
    edge: Edge | None = None
    s: float = 0.0
    score: float = 0.0

    @property
    def at(self) -> geom.Vec:
        return (self.box["at"][0], self.box["at"][1])


class RoomPlacer:
    """places furniture in one room, validating each item against the plan's fixtures and what is already there."""

    def __init__(self, space: Space, room_id: str):
        self.space, self.id = space, room_id
        self.room = space.rooms[room_id]
        self.poly = space.polys[room_id]
        self.area = self.poly.area
        self.fixtures = [{**f, "layer": "shell"} for f in space.fixtures(room_id)]
        self.items: list[dict] = []
        self.notes: list[str] = []
        self._tmp = 0
        self.edges = space.edges(room_id)
        self.mouths = space.passage_mouths(room_id)
        kit = [footprint(f) for f in self.fixtures if f["kind"] in KITCHEN_KINDS]
        self.kitchen: Point | None = None
        if kit:
            from shapely.ops import unary_union

            self.kitchen = unary_union(kit).centroid
        self.lights = [tuple(p["at"]) for p in space.points(room_id, "ceiling_light")]

    # ---- bookkeeping
    def others(self) -> list[dict]:
        return self.fixtures + self.items

    def make(self, name: str, kind: str, box: dict, reason: str) -> dict:
        self._tmp += 1
        id_ = f"{self.id}_{name}#{self._tmp}"  # provisional; commit() gives the final unique id
        return {"id": id_, "kind": kind, "room": self.id, "box": box, "layer": "style", "reason": reason}

    def commit(self, group: list[dict]) -> None:
        taken = {i["id"] for i in self.items}
        for it in group:
            base = it["id"].split("#")[0]
            id_, n = base, 2
            while id_ in taken:
                id_, n = f"{base}_{n}", n + 1
            it["id"] = id_
            taken.add(id_)
        self.items += group

    def fits(self, group: list[dict], walk: bool = True) -> bool:
        trial = self.items + group
        for it in group:
            others = self.fixtures + [o for o in trial if o is not it]
            if item_problems(self.space, it, others):
                return False
        if walk:
            return not walkway_problems(self.space, self.id, self.fixtures, self.fixtures + trial)
        return True

    def place(
        self, name: str, kind: str, cands: list[Cand], reason: str, extra: Callable[[Cand], list[dict]] | None = None
    ) -> tuple[dict, Cand] | None:
        """place the best valid candidate (and the items `extra(cand)` builds around it, all or nothing)."""
        for c in sorted(cands, key=lambda c: -c.score)[:MAX_TRIES]:
            item = self.make(name, kind, c.box, reason)
            group = [item] + (extra(c) if extra else [])
            if self.fits(group):
                self.commit(group)
                return item, c
        return None

    def skip(self, what: str, why: str) -> None:
        self.notes.append(f"{self.id}: no {what} ({why})")

    # ---- candidate generators
    def wall_cands(self, size: list[float], step: float = 0.1, gap: float = 0.02, z: float = 0.0) -> list[Cand]:
        w, d = size[0], size[1]
        out = []
        for e in self.edges:
            if e.length < w + 0.05:
                continue
            n = int((e.length - w) / step)
            for i in range(n + 1):
                s = w / 2 + i * step if n else e.length / 2
                out.append(Cand(make_box(e.point(s, d / 2 + gap), size, e.heading, z), e, s))
        return out

    def corner_cands(self, size: list[float], inset: float = 0.05) -> list[Cand]:
        out = []
        pts = [tuple(p) for p in self.poly.exterior.coords][:-1]
        for i, v in enumerate(pts):
            prev, nxt = pts[i - 1], pts[(i + 1) % len(pts)]
            u1, u2 = geom.sub(prev, v), geom.sub(nxt, v)
            n1, n2 = math.hypot(*u1), math.hypot(*u2)
            if not n1 or not n2:
                continue
            bis = (u1[0] / n1 + u2[0] / n2, u1[1] / n1 + u2[1] / n2)
            nb = math.hypot(*bis)
            if nb < 0.2:
                continue
            off = size[0] / 2 + inset  # that far from each of the two walls
            at = (v[0] + u1[0] / n1 * off + u2[0] / n2 * off, v[1] + u1[1] / n1 * off + u2[1] / n2 * off)
            if self.poly.contains(Point(at)):  # reflex corners fall outside
                out.append(Cand(make_box(at, size, bearing(v, nxt) + 90), None, 0.0))
        return out

    def grid_cands(
        self, size: list[float], facings: Iterable[float], step: float = 0.25, margin: float = 0.3, z: float = 0.0
    ) -> list[Cand]:
        minx, miny, maxx, maxy = self.poly.bounds
        out = []
        x = minx + margin
        while x <= maxx - margin:
            y = miny + margin
            while y <= maxy - margin:
                if self.poly.contains(Point(x, y)):
                    for f in facings:
                        out.append(Cand(make_box((x, y), size, f, z)))
                y += step
            x += step
        return out

    # ---- scoring helpers
    def edge_flags(self, c: Cand) -> tuple[float, float]:
        """(length of doorways, length of windows) the candidate's back covers on its wall."""
        if not c.edge:
            return 0.0, 0.0
        w = c.box["size"][0]
        s0, s1 = c.s - w / 2, c.s + w / 2
        return c.edge.blocked(s0, s1, windows=False), c.edge.blocked(s0, s1, passages=False)

    def mouth_dist(self, at: geom.Vec) -> float:
        return min((math.dist(at, m) for _, _, m in self.mouths), default=4.0)

    def door_edges(self) -> list[Edge]:
        return [e for e in self.edges if any(o.passage for o in e.openings)]

    def light_dist(self, at: geom.Vec) -> float:
        return min((math.dist(at, p) for p in self.lights), default=0.0)


# ---- recipes -------------------------------------------------------------------------------------------------------
def size_of(kind: str, **over: float) -> list[float]:
    s = list(geom.kind_info(kind)["size"])
    for i, k in enumerate(("w", "d", "h")):
        if k in over:
            s[i] = over[k]
    return s


def _plant(p: RoomPlacer, name: str = "plant") -> None:
    size = size_of("plant")
    cands = p.corner_cands(size)
    for c in cands:
        near = [math.dist(c.at, o["box"]["at"]) for o in p.others() if o["kind"] != "rug"]
        win = sum(1 for _, z in p.space.window_zones(p.id) if z.distance(Point(c.at)) < 1.6)
        c.score = min(min(near, default=3.0), 3.0) * 0.4 + win * 0.6 + p.mouth_dist(c.at) * 0.2
    if not p.place(name, "plant", cands, "a plant softens the corner"):
        p.skip("plant", "no free corner")


def bedroom(p: RoomPlacer) -> None:
    bed_size = size_of("bed", w=1.4, d=2.0) if p.area < 7 else size_of("bed", w=1.8) if p.area >= 14 else size_of("bed")
    doors = p.door_edges()
    door_pts = [m for _, _, m in p.mouths]
    cands = p.wall_cands(bed_size)
    for c in cands:
        e, w = c.edge, bed_size[0]
        assert e is not None
        door_len, win_len = p.edge_flags(c)
        sc = -3.0 * (door_len > 0) - 1.5 * (win_len > 0.1)
        sc -= 4.0 * any(e is d for d in doors)  # the head wall should not be the door wall at all
        side_l, side_r = c.s - w / 2, e.length - c.s - w / 2
        sc += 0.6 * (min(side_l, side_r) >= 0.5) + 0.25 * (max(side_l, side_r) >= 0.5)
        sc -= 0.5 * abs(c.s - e.length / 2) / max(e.length, 1.0)
        foot = geom.add(c.at, geom.mul(geom.heading_vec(c.box["facing"]), bed_size[1] / 2 + 0.8))
        sc += 0.2 * min(p.mouth_dist(foot), 3.0)
        sc += 0.8 * any(angle_diff(e.heading, bearing(m, c.at)) < 40 for m in door_pts)  # faces the door
        c.score = sc
    placed = p.place("bed", "bed", cands, "the bed's head stands against a wall away from the door")
    if not placed:
        p.skip("bed", "no wall fits it")
        return
    bed, c = placed
    e = c.edge
    assert e is not None
    bw = size_of("bedside_table")
    for tag, sign in (("l", -1), ("r", 1)):
        s = c.s + sign * (bed_size[0] / 2 + 0.05 + bw[0] / 2)
        if bw[0] / 2 <= s <= e.length - bw[0] / 2:
            cc = Cand(make_box(e.point(s, bw[1] / 2 + 0.02), bw, e.heading), e, s)
            p.place(f"bedside_{tag}", "bedside_table", [cc], "beside the head of the bed")
    if p.area >= 8:
        wsize = size_of("wardrobe", w=2.0 if p.area >= 12 else 1.5 if p.area >= 9 else 1.0)
        for ws in (wsize, size_of("wardrobe")):
            wc = p.wall_cands(ws)
            for k in wc:
                door_len, win_len = p.edge_flags(k)
                near_corner = min(k.s - ws[0] / 2, k.edge.length - k.s - ws[0] / 2)  # type: ignore[union-attr]
                k.score = (
                    -2.0 * (win_len > 0)
                    - 1.0 * (door_len > 0)
                    - 3.0 * (k.edge is e)
                    - near_corner * 0.8
                    + 0.1 * p.mouth_dist(k.at)
                )
            if p.place("wardrobe", "wardrobe", wc, "storage on a wall without windows, doors clear"):
                break
        else:
            p.skip("wardrobe", "no free wall")
    if p.area >= 9:
        f = geom.heading_vec(bed["box"]["facing"])
        foot_edge = geom.add(bed["box"]["at"], geom.mul(f, bed_size[1] / 2))
        for depth in (1.8, 1.4):
            at = geom.add(foot_edge, geom.mul(f, depth / 2 - 0.8))
            box = make_box(at, [bed_size[0] + 0.8, depth, 0.01], bed["box"]["facing"])
            rug = p.make("rug", "rug", box, "anchors the bed")
            if not item_problems(p.space, rug, p.others(), clear=False):
                p.commit([rug])
                break
    if p.area >= 12:
        _plant(p)


def desk_with_chair(p: RoomPlacer, reason: str = "a desk by the window") -> bool:
    """a desk on the best free wall with its chair, all or nothing."""
    desk = size_of("desk")
    chair = size_of("desk_chair")
    cands = p.wall_cands(desk)
    for c in cands:
        door_len, win_len = p.edge_flags(c)
        sc = 2.0 * (win_len / desk[0]) - 3.0 * (door_len > 0) + 0.15 * min(p.mouth_dist(c.at), 4.0)
        sc += 0.8 * any(o.window and o.t0 - 0.3 <= c.s <= o.t1 + 0.3 for o in c.edge.openings)  # type: ignore[union-attr]
        c.score = sc

    def chair_for(c: Cand) -> list[dict]:
        f = c.box["facing"]
        at = geom.add(c.at, geom.mul(geom.heading_vec(f), desk[1] / 2 + chair[1] / 2 - 0.1))
        return [p.make("chair", "desk_chair", make_box(at, chair, f + 180), "seat for the desk")]

    return p.place("desk", "desk", cands, reason, chair_for) is not None


def study(p: RoomPlacer) -> None:
    if not desk_with_chair(p):
        p.skip("desk", "no wall fits it with a chair")
    shelf = size_of("bookshelf")
    wc = p.wall_cands(shelf)
    for c in wc:
        door_len, win_len = p.edge_flags(c)
        c.score = -2.0 * (win_len > 0) - 3.0 * (door_len > 0) + 0.1 * p.mouth_dist(c.at)
    if p.area >= 8 and not p.place("bookshelf", "bookshelf", wc, "shelves for books"):
        p.skip("bookshelf", "no free wall")
    if p.area >= 10:
        _plant(p)


def _tv_wall(p: RoomPlacer) -> tuple[dict, Cand] | None:
    tv = size_of("tv_unit")
    pts = [tuple(q["at"]) for q in p.space.points(p.id, "tv")]
    cands = p.wall_cands(tv)
    for c in cands:
        e = c.edge
        assert e is not None
        door_len, win_len = p.edge_flags(c)
        sc = -3.0 * (door_len > 0) - 2.0 * (win_len > 0.1)
        on_edge = [
            q for q in pts if geom.sub(q, e.point(0))[0] * e.normal[0] + geom.sub(q, e.point(0))[1] * e.normal[1] < 0.4
        ]
        if on_edge:
            q = min(on_edge, key=lambda q: abs((q[0] - e.a[0]) * e.dir[0] + (q[1] - e.a[1]) * e.dir[1] - c.s))
            sc += 3.0 - 1.5 * abs((q[0] - e.a[0]) * e.dir[0] + (q[1] - e.a[1]) * e.dir[1] - c.s)
        elif not pts:
            sc += 0.15 * e.length + (0.2 * math.dist(c.at, p.kitchen.coords[0]) if p.kitchen else 0.0)
        else:
            sc -= 2.0
        c.score = sc
    return p.place("tv_unit", "tv_unit", cands, "the TV point on the plan, or the main free wall")


def _seating(p: RoomPlacer) -> None:
    tv = _tv_wall(p)
    sofa = size_of("sofa")
    focus_f = tv[0]["box"]["facing"] if tv else None
    cands: list[Cand] = []
    if tv:
        tvb = tv[0]["box"]
        f = geom.heading_vec(tvb["facing"])
        perp = (-f[1], f[0])
        for dist in [2.0 + 0.2 * i for i in range(14)]:
            for lat in (-0.6, -0.3, 0.0, 0.3, 0.6):
                at = geom.add(geom.add(tvb["at"], geom.mul(f, tvb["size"][1] / 2 + dist)), geom.mul(perp, lat))
                c = Cand(make_box(at, sofa, tvb["facing"] + 180))
                c.s = dist
                c.score = -abs(dist - 3.0) * 0.8 - abs(lat) * 0.5
                cands.append(c)
        for c in p.wall_cands(sofa):
            if angle_diff(c.box["facing"], tvb["facing"] + 180) < 25:
                dist = math.dist(c.at, tvb["at"]) - tvb["size"][1] / 2
                lat = abs(geom.sub(c.at, tvb["at"])[0] * perp[0] + geom.sub(c.at, tvb["at"])[1] * perp[1])
                c.score = -abs(dist - 3.0) * 0.8 - lat * 0.5 + 0.3
                cands.append(c)

    def tune(cs: list[Cand]) -> list[Cand]:
        for c in cs:
            if p.kitchen is not None:
                c.score += -3.0 if math.dist(c.at, p.kitchen.coords[0]) < 2.0 else 0.0
                c.score += 0.4 if p.room["kind"] == "living_kitchen" and c.edge is None else 0.0
            if len(p.lights) == 1 and p.kitchen is None:
                c.score -= 0.15 * min(p.light_dist(c.at), 4.0)
        return cs

    placed = p.place("sofa", "sofa", tune(cands), "seating facing the TV") if cands else None
    if not placed:  # no spot faces the TV (a tight room): the sofa goes on the main free wall instead
        walls = p.wall_cands(sofa)
        for c in walls:
            door_len, win_len = p.edge_flags(c)
            c.score = 0.2 * c.edge.length - 3.0 * (door_len > 0) - 1.0 * (win_len > 0.1)  # type: ignore[union-attr]
        placed = p.place("sofa", "sofa", tune(walls), "seating on the main wall")
    if not placed:
        p.skip("sofa", "no spot with clear walkways")
        return
    sofa_item, _ = placed
    sb = sofa_item["box"]
    f = geom.heading_vec(sb["facing"])
    perp = (-f[1], f[0])
    ct = size_of("coffee_table")
    ct_box = None
    for gap in (0.45, 0.35):
        at = geom.add(sb["at"], geom.mul(f, sb["size"][1] / 2 + gap + ct[1] / 2))
        cc = Cand(make_box(at, ct, sb["facing"] + 180))
        if p.place("coffee_table", "coffee_table", [cc], "in front of the sofa"):
            ct_box = cc.box
            break
    else:
        p.skip("coffee table", "no room in front of the sofa")
    for rw, rd in ((2.4, 1.7), (2.0, 1.4)):
        at = geom.add(sb["at"], geom.mul(f, sb["size"][1] / 2 + rd / 2 - 0.25))
        rug = p.make("rug", "rug", make_box(at, [rw, rd, 0.01], sb["facing"]), "anchors the seating area")
        if not item_problems(p.space, rug, p.others(), clear=False):
            p.commit([rug])
            break
    if p.area >= 16 and ct_box:
        arm = size_of("armchair")
        cands = []
        for side in (-1, 1):
            at = geom.add(ct_box["at"], geom.mul(perp, side * (ct[0] / 2 + 0.5 + arm[0] / 2)))
            cands.append(Cand(make_box(at, arm, bearing(at, ct_box["at"]))))
        for c in cands:
            c.score = p.mouth_dist(c.at)
        if not p.place("armchair", "armchair", cands, "a second seat beside the coffee table"):
            p.skip("armchair", "no free spot")
    lamp = size_of("floor_lamp")
    cands = []
    for side in (-1, 1):
        at = geom.add(sb["at"], geom.mul(perp, side * (sb["size"][0] / 2 + 0.3)))
        cands.append(Cand(make_box(at, lamp, sb["facing"]), None, 0.0, p.mouth_dist(at)))
    if not p.place("floor_lamp", "floor_lamp", cands, "reading light beside the sofa"):
        p.skip("floor lamp", "no free spot")
    if focus_f is None and tv is None:
        p.notes.append(f"{p.id}: no TV point and no free wall for a TV unit")


def _dining(p: RoomPlacer, size: tuple[float, float] = (1.6, 0.9), chairs_per_side: int = 2) -> None:
    table = size_of("dining_table", w=size[0], d=size[1])
    chair = size_of("dining_chair")
    sofa = next((i for i in p.items if i["kind"] == "sofa"), None)
    light = None
    if p.lights:
        light = min(p.lights, key=lambda q: math.dist(q, p.kitchen.coords[0])) if p.kitchen else p.lights[0]
        if sofa and len(p.lights) > 1:
            light = max(p.lights, key=lambda q: math.dist(q, sofa["box"]["at"]))
    cands = [
        c
        for c in p.grid_cands(table, (0.0, 90.0), step=0.25, margin=0.9)
        if p.poly.contains(footprint({"box": c.box}).buffer(0.3))
    ]
    long_axis_x = (p.poly.bounds[2] - p.poly.bounds[0]) >= (p.poly.bounds[3] - p.poly.bounds[1])
    for c in cands:
        sc = 0.3 * (angle_diff(c.box["facing"], 90) < 1) * long_axis_x + 0.3 * (angle_diff(c.box["facing"], 0) < 1) * (
            not long_axis_x
        )
        if light:
            d = math.dist(c.at, light)
            sc -= 2.0 * d
        if p.kitchen:
            sc -= 0.5 * abs(math.dist(c.at, p.kitchen.coords[0]) - 2.6)
        if sofa:
            sc -= 3.0 * max(0.0, 1.9 - math.dist(c.at, sofa["box"]["at"]))
        c.score = sc

    def chairs(c: Cand) -> list[dict]:
        f = c.box["facing"]
        fv = geom.heading_vec(f)
        perp = (-fv[1], fv[0])
        out = []
        for side in (1, -1):
            for k in range(chairs_per_side):
                lat = (k - (chairs_per_side - 1) / 2) * (table[0] / chairs_per_side)
                at = geom.add(geom.add(c.at, geom.mul(fv, side * (table[1] / 2 + 0.05))), geom.mul(perp, lat))
                out.append(
                    p.make(
                        "chair", "dining_chair", make_box(at, chair, f + (180 if side > 0 else 0)), "seat at the table"
                    )
                )
        return out

    placed = p.place(
        "dining_table", "dining_table", cands, "dining area under the ceiling light, near the kitchen", chairs
    )
    if not placed:
        p.skip("dining table", "no clear spot with chairs")
        return
    _, c = placed
    if light and math.dist(c.at, light) < 0.5:
        pend = size_of("pendant_lamp")
        p.commit(
            [
                p.make(
                    "pendant",
                    "pendant_lamp",
                    make_box(light, pend, 0.0, z=1.75),
                    "hangs from the ceiling light point over the table",
                )
            ]
        )


def living(p: RoomPlacer) -> None:
    dine = p.room["kind"] == "living_kitchen" or (p.kitchen is not None and p.area >= 22)
    _seating(p)
    if dine:
        _dining(p, (1.8, 0.9) if p.area >= 28 else (1.6, 0.9))
    if p.area >= 20:
        shelf = size_of("bookshelf")
        wc = p.wall_cands(shelf)
        for c in wc:
            door_len, win_len = p.edge_flags(c)
            c.score = -2.0 * (win_len > 0) - 3.0 * (door_len > 0) + 0.15 * p.mouth_dist(c.at)
        if not p.place("bookshelf", "bookshelf", wc, "shelves along a free wall"):
            p.skip("bookshelf", "no free wall")
    _plant(p)
    if p.area >= 26:
        _plant(p, "plant_2")


def dining(p: RoomPlacer) -> None:
    _dining(p)
    if p.area >= 12:
        sb = size_of("sideboard")
        wc = p.wall_cands(sb)
        for c in wc:
            door_len, win_len = p.edge_flags(c)
            c.score = -2.0 * (win_len > 0) - 3.0 * (door_len > 0)
        if not p.place("sideboard", "sideboard", wc, "storage along a wall"):
            p.skip("sideboard", "no free wall")


def kitchen(p: RoomPlacer) -> None:
    if p.area >= 10:
        _dining(p, (1.2, 0.8), 1)


def hall(p: RoomPlacer) -> None:
    if p.area < 6:
        return
    bench = size_of("bench")
    wc = p.wall_cands(bench)
    for c in wc:
        door_len, win_len = p.edge_flags(c)
        c.score = -3.0 * (door_len > 0) - 2.0 * (win_len > 0) - 0.3 * min(p.mouth_dist(c.at), 5.0) * -1
    placed = p.place("bench", "bench", wc, "somewhere to sit and put shoes on")
    if placed:
        _, c = placed
        e = c.edge
        assert e is not None
        mir = size_of("mirror")
        at = e.point(c.s, mir[1] / 2 + 0.02)
        p.commit([p.make("mirror", "mirror", make_box(at, mir, e.heading, z=0.9), "a mirror above the bench")])
    else:
        p.skip("bench", "no free wall")


def outdoor(p: RoomPlacer) -> None:
    if p.area < 2.5:
        return
    table, chair = size_of("outdoor_table"), size_of("outdoor_chair")
    cands = p.wall_cands(table, gap=0.05)
    for c in cands:
        door_len, win_len = p.edge_flags(c)
        c.score = (
            -3.0 * (door_len > 0)
            - 2.0 * (win_len > 0.1)
            + 0.4 * min(p.mouth_dist(c.at), 4.0)
            + 1.0 * (not any(o.passage for o in c.edge.openings))  # type: ignore[union-attr]
            - 0.6 * abs(c.s - c.edge.length / 2)  # type: ignore[union-attr]
        )

    def chairs(c: Cand) -> list[dict]:
        e = c.edge
        assert e is not None
        out = []
        space_each = table[0] / 2 + chair[0] / 2 + 0.1
        for tag, sign in (("a", -1), ("b", 1)):
            s = c.s + sign * space_each
            if chair[0] / 2 <= s <= e.length - chair[0] / 2:
                out.append(
                    p.make(
                        f"chair_{tag}",
                        "outdoor_chair",
                        make_box(
                            e.point(s, chair[1] / 2 + 0.05),
                            chair,
                            math.degrees(math.atan2(-sign * e.dir[1], -sign * e.dir[0])),
                        ),
                        "seat at the table",
                    )
                )
            else:  # no room along the wall: a chair on the open side
                at = geom.add(c.at, geom.mul(e.normal, table[1] / 2 + chair[1] / 2 + 0.05))
                out.append(
                    p.make(f"chair_{tag}", "outdoor_chair", make_box(at, chair, e.heading + 180), "seat at the table")
                )
        return out

    if not p.place("table", "outdoor_table", cands, "a bistro set at the far end", chairs):
        p.skip("outdoor table", "no free spot")
    if p.area >= 4.5:
        corners = p.corner_cands(size_of("planter"))
        for c in corners:
            c.score = min((math.dist(c.at, o["box"]["at"]) for o in p.items), default=2.0) + 0.3 * p.mouth_dist(c.at)
        if not p.place("planter", "planter", corners, "greenery in a corner"):
            p.skip("planter", "no free corner")


RECIPES: dict[str, Callable[[RoomPlacer], None]] = {
    "bedroom": bedroom,
    "study": study,
    "living": living,
    "living_kitchen": living,
    "dining": dining,
    "kitchen": kitchen,
    "hall": hall,
    "balcony": outdoor,
    "terrace": outdoor,
    "loggia": outdoor,
}


def layout(plan: dict, space: Space | None = None) -> tuple[list[dict], list[str]]:
    """the rule-based furniture for a whole plan: (items, notes about sets that could not be placed)."""
    space = space or Space(plan)
    items: list[dict] = []
    notes: list[str] = []
    for room in space.plan["rooms"]:
        recipe = RECIPES.get(room["kind"])
        if not recipe or geom.is_planted(room):  # a green roof is planted, not furnished
            continue
        p = RoomPlacer(space, room["id"])
        recipe(p)
        items += p.items
        notes += p.notes
    return items, notes
