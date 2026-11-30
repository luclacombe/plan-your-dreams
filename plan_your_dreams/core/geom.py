"""Shared geometry: the one place that says what the plan's fields mean in space.

Every stage that needs an opening's ends, a door's hinge and leaf, which room is on which side of a wall, or the
defaults the contract leaves out, calls these functions, so five components cannot each re-derive them slightly
differently. Pure Python plus shapely; no Blender.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

from shapely.geometry import LineString, Point, Polygon

from plan_your_dreams.spec import kinds

Vec = tuple[float, float]
EPS = 0.02  # probe offset beyond a wall face (m)

DEFAULT_CEILING = 2.6
DEFAULT_EYE = 1.6
DEFAULT_EYE_OUTDOOR = 1.5
DEFAULT_DOOR_OPEN = 90.0
DOOR_KINDS = {"door", "front_door", "double_door"}
SILL_DEFAULT = {"window": 0.9}  # every other opening kind starts at the floor
HEIGHT_DEFAULT = {"window": 1.2}  # m: an opening the plan gives no height for; every other kind is a door, 2.1 m
DOOR_HEIGHT = 2.1  # m, and never above the storey's ceiling less its sill
FULL_GLASS_SILL = 0.10  # m: full-height glazing has a frame under it, not glass down to the floor
OUTDOOR_KINDS = (
    "balcony",
    "terrace",
    "loggia",
    "garden",
)  # room kinds that are outdoors unless the plan says otherwise
FULL_GLASS_HEAD_GAP = 0.25  # m: ... and a frame and header between its head and the ceiling (never below a door)


# ---- vectors -------------------------------------------------------------------------------------------------------
def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1])


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1])


def mul(a: Vec, k: float) -> Vec:
    return (a[0] * k, a[1] * k)


def heading_vec(deg: float) -> Vec:
    r = math.radians(deg)
    return (math.cos(r), math.sin(r))


# ---- walls ---------------------------------------------------------------------------------------------------------
def wall_len(w: dict) -> float:
    return math.dist(w["a"], w["b"])


def wall_dir(w: dict) -> Vec:
    """unit vector from a to b."""
    d = sub(w["b"], w["a"])
    n = math.hypot(*d)
    return (d[0] / n, d[1] / n)


def wall_left(w: dict) -> Vec:
    """unit normal pointing to the left of a -> b (the 'left' side in objects.json)."""
    dx, dy = wall_dir(w)
    return (-dy, dx)


def along(w: dict, t: float) -> Vec:
    """point on the centreline at distance t from a."""
    return add(tuple(w["a"]), mul(wall_dir(w), t))


def side_vec(w: dict, side: str) -> Vec:
    n = wall_left(w)
    return n if side == "left" else mul(n, -1)


# ---- rooms ---------------------------------------------------------------------------------------------------------
def room_polygons(plan: dict) -> dict[str, Polygon]:
    return {r["id"]: Polygon(r["polygon"]) for r in plan["rooms"]}


def room_at(plan: dict, p: Vec, polys: dict[str, Polygon] | None = None, tol: float = 0.0) -> str:
    """id of the room containing p, or 'outside'."""
    polys = polys or room_polygons(plan)
    pt = Point(p)
    for rid, poly in polys.items():
        if poly.contains(pt) or (tol and poly.distance(pt) <= tol):
            return rid
    return "outside"


def probe(plan: dict, w: dict, t: float, side: str, polys: dict[str, Polygon] | None = None) -> str:
    """room just beyond the face of wall w at distance t along it, on the given side."""
    p = add(along(w, t), mul(side_vec(w, side), w["thickness"] / 2 + EPS))
    return room_at(plan, p, polys)


def wall_footprint(w: dict) -> Polygon:
    return LineString([w["a"], w["b"]]).buffer(w["thickness"] / 2, cap_style="flat")


def wall_shapes(plan: dict) -> list[Polygon]:
    """footprint of every wall as drawn: flat ends where a wall ends free, square ends where it meets another
    wall (so corners and T-junctions close). Used to draw sheets, to score plan readings, and wherever a plan's
    walls are needed as solid shapes."""
    flat = [wall_footprint(w) for w in plan["walls"]]
    out = []
    for i, w in enumerate(plan["walls"]):
        a, b = map(tuple, (w["a"], w["b"]))
        d = wall_dir(w)
        ext = []
        for end in (a, b):
            meets = any(j != i and f.distance(Point(end)) < 0.01 for j, f in enumerate(flat))
            ext.append(w["thickness"] / 2 if meets else 0.0)
        a2 = add(a, mul(d, -ext[0]))
        b2 = add(b, mul(d, ext[1]))
        out.append(wall_footprint({**w, "a": a2, "b": b2}))
    return out


def rooms_along(plan: dict, w: dict, side: str, step: float = 0.05) -> list[tuple[str, float, float]]:
    """[(room, t0, t1)] intervals along wall w where each room touches the given side, in order from a.

    'junction' marks where another wall meets this face (no skin there); 'outside' is the exterior.
    """
    polys = room_polygons(plan)
    others = [wall_footprint(o) for o in plan["walls"] if o["id"] != w["id"]]
    n = max(2, int(wall_len(w) / step) + 1)
    ts = [wall_len(w) * i / (n - 1) for i in range(n)]
    out: list[tuple[str, float, float]] = []
    for t in ts:
        pt = Point(add(along(w, t), mul(side_vec(w, side), w["thickness"] / 2 + EPS)))
        r = "junction" if any(f.distance(pt) <= 0.011 for f in others) else probe(plan, w, t, side, polys)
        if out and out[-1][0] == r:
            out[-1] = (r, out[-1][1], t)
        else:
            out.append((r, t, t))
    return out


# ---- openings ------------------------------------------------------------------------------------------------------
def walls_by_id(plan: dict) -> dict[str, dict]:
    return {w["id"]: w for w in plan["walls"]}


def opening_span(o: dict) -> tuple[float, float]:
    """(t0, t1): distances from wall.a to the two ends of the opening."""
    return (o["at"] - o["width"] / 2, o["at"] + o["width"] / 2)


def opening_ends(plan: dict, o: dict) -> tuple[Vec, Vec]:
    w = walls_by_id(plan)[o["wall"]]
    t0, t1 = opening_span(o)
    return along(w, t0), along(w, t1)


def rooms_joined(plan: dict, o: dict) -> dict[str, str]:
    """{'left': room, 'right': room} on the two sides of the opening centre ('outside' when none)."""
    w = walls_by_id(plan)[o["wall"]]
    polys = room_polygons(plan)
    return {side: probe(plan, w, o["at"], side, polys) for side in ("left", "right")}


@dataclass(frozen=True)
class Leaf:
    hinge: Vec  # hinge point on the centreline
    tip: Vec  # free end of the leaf at the given angle
    side: str  # side of the wall the leaf swings into
    width: float


def door_leaf(plan: dict, o: dict, open_deg: float) -> Leaf | None:
    """the leaf of a hinged door opened open_deg into its swing room (0 = closed, lying in the opening)."""
    if o["kind"] not in DOOR_KINDS or "door" not in o:
        return None
    w = walls_by_id(plan)[o["wall"]]
    t0, t1 = opening_span(o)
    hinge_t, free_t = (t0, t1) if o["door"]["hinge"] == "a" else (t1, t0)
    hinge = along(w, hinge_t)
    closed = sub(along(w, free_t), hinge)  # hinge -> free end when closed
    joined = rooms_joined(plan, o)
    swing = o["door"]["swing"]
    side = next((s for s, r in joined.items() if r == swing), "left")
    into = side_vec(w, side)
    a = math.radians(open_deg)
    width = o["width"] if o["kind"] != "double_door" else o["width"] / 2
    u = (closed[0] / math.hypot(*closed), closed[1] / math.hypot(*closed))
    tip_dir = add(mul(u, math.cos(a)), mul(into, math.sin(a)))
    return Leaf(hinge=hinge, tip=add(hinge, mul(tip_dir, width)), side=side, width=width)


def door_angle(o: dict, shot: dict | None = None) -> float:
    """leaf angle for a shot: the shot's own setting, else front doors closed and other doors open 90."""
    if shot and o["id"] in shot.get("doors", {}):
        return float(shot["doors"][o["id"]])
    return 0.0 if o["kind"] == "front_door" else DEFAULT_DOOR_OPEN


# ---- defaults ------------------------------------------------------------------------------------------------------
def normalize(
    plan: dict | None = None, furnish: dict | None = None, shots: dict | None = None, site: dict | None = None
) -> dict[str, Any]:
    """copies of the specs with every contract default filled in, so no stage hard-codes its own.

    plan: wall height (storey ceiling for full walls), opening sill, room ceiling height.
    furnish / fixtures / site boxes: z = 0. shots: eye 1.6 (1.5 outdoors), pitch 0, kind, doors per opening.
    """
    out: dict[str, Any] = {}
    if plan is not None:
        p = copy.deepcopy(plan)
        ceiling = p["storey"]["ceiling_height"]
        for w in p["walls"]:
            if w.get("height") is None:
                w["height"] = ceiling if w["kind"] not in ("railing", "parapet", "low") else 1.0
        for o in p["openings"]:
            o.setdefault("sill", SILL_DEFAULT.get(o["kind"], 0.0))
            o.setdefault("height", min(HEIGHT_DEFAULT.get(o["kind"], DOOR_HEIGHT), max(ceiling - o["sill"], 0.1)))
        for r in p["rooms"]:
            r.setdefault("outdoor", r["kind"] in OUTDOOR_KINDS)
            if not r["outdoor"]:
                r.setdefault("ceiling_height", ceiling)
        for f in p.get("fixtures", []):
            f["box"].setdefault("z", 0.0)
        p.setdefault("fixtures", [])
        p.setdefault("points", [])
        p.setdefault("unknowns", [])
        out["plan"] = p
    if furnish is not None:
        f = copy.deepcopy(furnish)
        for it in f["items"]:
            it["box"].setdefault("z", 0.0)
        out["furnish"] = f
    if site is not None:
        s = copy.deepcopy(site)
        for n in s.get("neighbours", []):
            n["box"].setdefault("z", 0.0)
        out["site"] = s
    if shots is not None:
        s = copy.deepcopy(shots)
        s.setdefault("sensor_mm", 36.0)
        doors = [o for o in (plan or {}).get("openings", []) if o["kind"] in DOOR_KINDS]
        for sh in s["shots"]:
            sh.setdefault("kind", "interior")
            sh.setdefault("eye", DEFAULT_EYE_OUTDOOR if sh["kind"] == "outdoor" else DEFAULT_EYE)
            sh.setdefault("pitch", 0.0)
            sh.setdefault("user_directed", False)
            sh.setdefault("warnings", [])
            # every door gets a state; ids the plan does not know are kept so the checks can report them
            sh["doors"] = {**{o["id"]: door_angle(o, sh) for o in doors}, **sh.get("doors", {})}
        out["shots"] = s
    return out


# ---- boxes and style -----------------------------------------------------------------------------------------------
def box_corners(box: dict) -> list[Vec]:
    """footprint corners, counter-clockwise (back pair first, then front pair)."""
    (cx, cy), (w, d) = box["at"], box["size"][:2]
    fx, fy = heading_vec(box["facing"])
    sx, sy = -fy, fx  # across the front, to the item's right when you face it
    return [
        (cx + sx * w / 2 * i + fx * d / 2 * j, cy + sy * w / 2 * i + fy * d / 2 * j)
        for i, j in ((1, -1), (-1, -1), (-1, 1), (1, 1))
    ]


def box_polygon(box: dict) -> Polygon:
    return Polygon(box_corners(box))


def kind_info(kind: str) -> dict[str, Any]:
    return kinds().get(kind, kinds()["other"])


# ---- outdoor floors --------------------------------------------------------------------------------------------------
# An outdoor room never takes the home's interior floor. Its floor comes from the style (by_room, then by_kind) and,
# when the style says nothing, from here: first what the room's own name says it is (a green roof, a gravel strip, a
# lawn), then its kind. Matching is on the room's name and id, whole words, so "gravel" never makes a balcony gravel.
PLANTED_FLOOR = "low planted green roof: a dense carpet of small succulent plants in muted green"
GRAVEL_FLOOR = "loose pale grey gravel"
LAWN_FLOOR = "short green lawn with low planting"
HARD_FLOOR = "light grey concrete tiles"
OUTDOOR_FLOOR_WORDS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"succulent", "succulents", "greenroof", "planted", "planting", "vegetated"}), PLANTED_FLOOR),
    (frozenset({"gravel", "shingle", "pebbles", "pebble", "ballast"}), GRAVEL_FLOOR),
    (frozenset({"lawn", "grass", "meadow"}), LAWN_FLOOR),
)
OUTDOOR_FLOOR_BY_KIND = {"garden": LAWN_FLOOR}  # every other outdoor kind: HARD_FLOOR
PLANTED_PHRASES = ("green roof", "living roof", "roof garden")


def is_outdoor(room: dict) -> bool:
    return bool(room.get("outdoor")) or room.get("kind") in OUTDOOR_KINDS


def _room_words(room: dict) -> tuple[str, set[str]]:
    text = " ".join(str(room.get(k) or "") for k in ("name", "id")).lower().replace("_", " ").replace("-", " ")
    return text, set(text.split())


def named_floor(room: dict) -> str | None:
    """the outdoor floor a room's own name asks for (a green roof, a gravel strip, a lawn), or None."""
    text, words = _room_words(room)
    if any(p in text for p in PLANTED_PHRASES) or (room.get("kind") == "garden" and "roof" in words):
        return PLANTED_FLOOR  # a garden on a roof is a green roof
    return next((floor for keys, floor in OUTDOOR_FLOOR_WORDS if words & keys), None)


def outdoor_floor(room: dict) -> str:
    """the floor text of an outdoor room when the style gives none: what its name says it is, else by kind."""
    return named_floor(room) or OUTDOOR_FLOOR_BY_KIND.get(room.get("kind", ""), HARD_FLOOR)


def is_planted(room: dict) -> bool:
    """an outdoor room whose floor is planting (a green roof): nobody stands furniture on it."""
    return is_outdoor(room) and named_floor(room) == PLANTED_FLOOR


def surface(style: dict, room: dict, which: str) -> str | None:
    """the style text for a room's wall, floor or ceiling: by room id, then by room kind, then the default. An outdoor
    room's floor never falls back to the default (interior) floor: the room's own name (a green roof, a gravel strip)
    decides before the style's text for its kind, and `outdoor_floor` gives the answer when the style has none."""
    outdoor = which == "floor" and is_outdoor(room)
    by_room = style.get("by_room", {}).get(room["id"])
    if by_room and by_room.get(which):
        return by_room[which]
    if outdoor and (named := named_floor(room)):
        return named  # the room says what it is
    by_kind = style.get("by_kind", {}).get(room["kind"])
    if by_kind and by_kind.get(which):
        return by_kind[which]
    if outdoor:
        return outdoor_floor(room)
    default = style.get("surfaces")
    return default[which] if default and default.get(which) else None
