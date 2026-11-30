"""Furniture validators (spec 02): the semantic checks every furnishing answer must pass, whether the rule-based
layout or a model's edit produced it. Each returns readable errors that name the items, so a rejected answer can be
sent back with reasons.

Rules: inside the room (spec.checks does this too), no collisions, door swings and doorways clear, walkways of at
least 0.8 m, tall items do not block windows, clearance in front of storage and appliances, brief items present.
"""

from __future__ import annotations

import re
from typing import Any

from shapely.geometry import Point, Polygon

from plan_your_dreams.core import geom
from plan_your_dreams.design.space import Space, footprint, front_zone, is_solid, z_range

WALKWAY = 0.8  # m
OVERLAP_AREA = 0.01  # m2 of footprint overlap that counts as a collision
EXEMPT = {"rug", "art", "mirror", "curtain", "wall_lamp"}  # lie on the floor or hang on a wall: overlap anything
TUCK = {  # may be pushed under (a chair under its table)
    "dining_chair": {"dining_table"},
    "desk_chair": {"desk"},
    "stool": {"kitchen_island", "desk", "dining_table", "outdoor_table"},
    "outdoor_chair": {"outdoor_table"},
}
NO_BLOCK = {
    "plant",
    "floor_lamp",
    "curtain",
    "rug",
    "art",
    "mirror",
    "table_lamp",
    "wall_lamp",
    "pendant_lamp",
    "planter",
}
MIN_CLEARANCE = 0.7  # items whose kinds.json clearance is at least this keep it free (doors, drawers, appliances)
WINDOW_COVER = 0.4  # m of glass an item may hide above its top before it counts as blocking a window


def collides(a: dict, b: dict) -> bool:
    ka, kb = a["kind"], b["kind"]
    if ka in EXEMPT or kb in EXEMPT or kb in TUCK.get(ka, ()) or ka in TUCK.get(kb, ()):
        return False
    (a0, a1), (b0, b1) = z_range(a), z_range(b)
    if a1 <= b0 + 0.02 or b1 <= a0 + 0.02:
        return False  # one stands on or hangs above the other
    return footprint(a).intersection(footprint(b)).area > OVERLAP_AREA


def _blocking(item: dict) -> bool:
    return is_solid(item) and item["kind"] not in EXEMPT


def item_problems(space: Space, item: dict, others: list[dict], clear: bool = True) -> list[str]:
    """why `item` cannot stand where it is, given the other items of its room (fixtures included)."""
    room = space.rooms[item["room"]]
    errs: list[str] = []
    fp = footprint(item)
    if geom.is_planted(room) and geom.kind_info(item["kind"])["category"] in ("furniture", "outdoor"):
        errs.append(
            f"item {item['id']} ({item['kind']}): room {room['id']} is planted (a green roof): no furniture on it"
        )
    if not space.polys[room["id"]].buffer(0.06).contains(fp):
        errs.append(f"item {item['id']}: footprint leaves room {room['id']}")
    for o in others:
        if o["id"] != item["id"] and collides(item, o):
            errs.append(f"item {item['id']} ({item['kind']}) collides with {o['id']} ({o['kind']})")
    if _blocking(item):
        for what, zone in space.keep_free(room["id"]):
            if fp.intersection(zone).area > OVERLAP_AREA:
                errs.append(f"item {item['id']} blocks {what}")
    top = z_range(item)[1]
    if item["kind"] not in NO_BLOCK and geom.kind_info(item["kind"])["category"] in ("furniture", "fixture"):
        for w, zone in space.window_zones(room["id"]):
            if top > w["sill"] + WINDOW_COVER and fp.intersection(zone).area > OVERLAP_AREA:
                errs.append(f"item {item['id']} ({item['kind']}, {top:.1f} m tall) stands in front of window {w['id']}")
    if clear:
        errs += clearance_problems(item, others)
    return errs


def clearance_problems(item: dict, others: list[dict]) -> list[str]:
    """the free floor in front of `item` (wardrobe doors, oven door ...) must not hold other solid furniture, and
    `item` must not stand in front of someone else's."""
    errs: list[str] = []
    for owner, other in [(item, o) for o in others] + [(o, item) for o in others]:
        if owner["id"] == other["id"]:
            continue
        need = geom.kind_info(owner["kind"])["clearance"]
        if need < MIN_CLEARANCE or not _blocking(other) or owner["kind"] in ("kitchen_island",):
            continue
        if other.get("layer", "shell") == "shell" and owner.get("layer", "shell") == "shell":
            continue  # two parts of the plan: not ours to judge
        if footprint(other).intersection(front_zone(owner["box"], need)).area > OVERLAP_AREA:
            errs.append(
                f"item {other['id']} ({other['kind']}) stands in front of {owner['id']} ({owner['kind']}), "
                f"which needs {need} m free"
            )
    return sorted(set(errs))


def _with_gaps(space: Space, room: str, items: list[dict], shrink: float) -> tuple[Polygon, list[Polygon]]:
    obstacles = [footprint(i).buffer(shrink) for i in items if _blocking(i) and z_range(i)[0] < 1.8]
    return space.polys[room].buffer(-shrink), obstacles


def _components(space: Space, room: str, items: list[dict]) -> list[Polygon]:
    area, obstacles = _with_gaps(space, room, items, WALKWAY / 2 - 0.01)
    free = area
    for ob in obstacles:
        free = free.difference(ob)
    return [g for g in (getattr(free, "geoms", [free])) if not g.is_empty and g.area > 1e-4]


def walkway_problems(space: Space, room: str, base: list[dict], items: list[dict]) -> list[str]:
    """a person (0.8 m wide) must still reach every doorway and the front of every item that has one, wherever they
    could before the furniture came. `base` = the plan's fixtures, `items` = fixtures plus furniture."""
    targets: dict[str, Point] = {f"the doorway {o['id']}": Point(p) for o, _, p in space.passage_mouths(room)}
    for it in items:
        need = geom.kind_info(it["kind"])["clearance"]
        if need >= MIN_CLEARANCE and it.get("layer", "shell") != "shell":
            zone = front_zone(it["box"], 0.1)
            targets[f"the front of {it['id']}"] = zone.centroid
    before = _components(space, room, base)
    after = _components(space, room, items)

    def group(comps: list[Polygon], p: Point) -> int | None:
        best = min(range(len(comps)), key=lambda i: comps[i].distance(p), default=None)
        return best if best is not None and comps[best].distance(p) <= 0.55 else None

    reachable_before = {k: group(before, p) for k, p in targets.items()}
    errs = []
    names = [k for k, g in reachable_before.items() if g is not None]
    if len(names) < 2:
        return errs
    anchor = names[0]
    for k in names[1:]:
        if reachable_before[k] == reachable_before[anchor]:
            ga, gk = group(after, targets[anchor]), group(after, targets[k])
            if ga is None or gk is None or ga != gk:
                errs.append(f"room {room}: the walkway (0.8 m) between {anchor} and {k} is blocked by furniture")
    return errs


def furniture_errors(plan: dict, furnish: dict, space: Space | None = None) -> list[str]:
    """all validators over a whole furnish.json."""
    space = space or Space(plan)
    errs: list[str] = []
    by_room: dict[str, list[dict]] = {}
    for it in furnish["items"]:
        by_room.setdefault(it["room"], []).append(it)
    for room, items in by_room.items():
        if room not in space.rooms:
            errs.append(f"unknown room {room}")
            continue
        fixtures = [{**f, "layer": "shell"} for f in space.fixtures(room) if _fixture_counts(f)]
        for it in items:
            others = [o for o in fixtures + items if o["id"] != it["id"]]
            errs += item_problems(space, it, others, clear=False)
        errs += clearance_problems_room(fixtures + items)
        errs += walkway_problems(space, room, fixtures, fixtures + items)
    return _once(errs)


def _once(errs: list[str]) -> list[str]:
    """each collision is found from both items: report it once."""
    seen: set[frozenset[str]] = set()
    out = []
    for e in errs:
        m = re.match(r"item (\S+) \(.*?\) collides with (\S+) ", e)
        key = frozenset(m.groups()) if m else frozenset([e])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def clearance_problems_room(items: list[dict]) -> list[str]:
    errs: list[str] = []
    for it in items:
        errs += [
            e for e in clearance_problems(it, [o for o in items if o is not it]) if f"in front of {it['id']} " in e
        ]
    return sorted(set(errs))


def _fixture_counts(f: dict) -> bool:
    return geom.kind_info(f["kind"])["solid"]


def wanted_errors(items: list[dict], wanted: list[dict[str, Any]], unwanted: list[dict[str, Any]]) -> list[str]:
    """the items the brief asks for are there, and the ones it rules out are not (the model states both lists, the
    code checks them against what its edits actually produced)."""
    errs = []
    for w in wanted:
        if not any(i["kind"] == w["kind"] and (not w.get("room") or i["room"] == w["room"]) for i in items):
            where = f" in {w['room']}" if w.get("room") else ""
            errs.append(f"the brief asks for a {w['kind']}{where}, but none is in the furniture after your edits")
    for u in unwanted:
        if any(i["kind"] == u["kind"] and (not u.get("room") or i["room"] == u["room"]) for i in items):
            where = f" in {u['room']}" if u.get("room") else ""
            errs.append(f"the brief rules out a {u['kind']}{where}, but one is still in the furniture after your edits")
    return errs
