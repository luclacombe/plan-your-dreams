"""Cross-file checks that a JSON Schema cannot express. Each function returns readable errors ([] = fine)."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

from shapely.geometry import LineString, Point

from plan_your_dreams.core import geom

TOL = 0.06  # m: drawing tolerance for "inside" and "touching"
MIN_LEAF_CLEARANCE = 0.5  # m: a camera closer than this to an open door leaf paints it as an extra door


def _dupes(items: list[dict], what: str) -> list[str]:
    return [f"{what}: duplicate id {i}" for i, n in Counter(x["id"] for x in items).items() if n > 1]


def _inside(box: dict, room: dict) -> bool:
    return geom.Polygon(room["polygon"]).buffer(TOL).contains(geom.box_polygon(box))


def _parts(item: dict, what: str) -> list[str]:
    legal = set(geom.kind_info(item["kind"])["parts"])
    return [
        f"{what} {item['id']}: part {p!r} is not a part of {item['kind']} (kinds.json)"
        for p in item.get("parts", {})
        if p not in legal
    ]


def plan_errors(plan: dict) -> list[str]:
    errs: list[str] = []
    for key in ("walls", "openings", "rooms", "fixtures", "points"):
        errs += _dupes(plan.get(key, []), key)
    walls = geom.walls_by_id(plan)
    rooms = {r["id"]: r for r in plan["rooms"]}
    polys = geom.room_polygons(plan)
    for w in plan["walls"]:
        if geom.wall_len(w) < 0.05:
            errs.append(f"wall {w['id']}: shorter than 5 cm")
    for r in plan["rooms"]:
        if not polys[r["id"]].is_valid:
            errs.append(f"room {r['id']}: polygon is self-intersecting")
        elif geom.Polygon(r["polygon"]).exterior.is_ccw is False:
            errs.append(f"room {r['id']}: polygon is not counter-clockwise")
    ids = list(polys)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if polys[a].intersection(polys[b]).area > 0.01:
                errs.append(f"rooms {a} and {b} overlap")
    by_wall: dict[str, list[dict]] = {}
    for o in plan["openings"]:
        w = walls.get(o["wall"])
        if not w:
            errs.append(f"opening {o['id']}: unknown wall {o['wall']}")
            continue
        by_wall.setdefault(w["id"], []).append(o)
        t0, t1 = geom.opening_span(o)
        if t0 < -TOL or t1 > geom.wall_len(w) + TOL:
            errs.append(f"opening {o['id']}: runs past the ends of wall {w['id']}")
        if "door" in o:
            joined = geom.rooms_joined(plan, o)
            if o["door"]["swing"] not in joined.values():
                errs.append(
                    f"opening {o['id']}: swings into {o['door']['swing']}, but it joins "
                    f"{joined['left']} and {joined['right']}"
                )
        elif o["kind"] in geom.DOOR_KINDS:
            errs.append(f"opening {o['id']}: a {o['kind']} needs door.hinge and door.swing")
        # an opening must not cut through a wall that meets this one (a T-junction)
        for w2 in plan["walls"]:
            if w2["id"] == w["id"]:
                continue
            for end in (w2["a"], w2["b"]):
                line = LineString([w["a"], w["b"]])
                if line.distance(Point(end)) > w["thickness"] / 2 + TOL:
                    continue
                t = line.project(Point(end))
                if t0 - w2["thickness"] / 2 + TOL < t < t1 + w2["thickness"] / 2 - TOL:
                    errs.append(f"opening {o['id']}: cuts through the junction with wall {w2['id']}")
    for wid, ops in by_wall.items():
        spans = sorted((geom.opening_span(o), o["id"]) for o in ops)
        for (s1, a), (s2, b) in pairwise(spans):
            if s2[0] < s1[1] - TOL:
                errs.append(f"openings {a} and {b} overlap on wall {wid}")
    for f in plan.get("fixtures", []):
        if f["room"] not in rooms:
            errs.append(f"fixture {f['id']}: unknown room {f['room']}")
        elif not _inside(f["box"], rooms[f["room"]]):
            errs.append(f"fixture {f['id']}: footprint leaves room {f['room']}")
        errs += _parts(f, "fixture")
    for p in plan.get("points", []):
        if p.get("room") and p["room"] not in rooms:
            errs.append(f"point {p['id']}: unknown room {p['room']}")
        elif p.get("room") and geom.room_at(plan, tuple(p["at"]), polys, tol=TOL) != p["room"]:
            errs.append(f"point {p['id']}: not inside room {p['room']}")
    return errs


def furnish_errors(plan: dict, furnish: dict) -> list[str]:
    rooms = {r["id"]: r for r in plan["rooms"]}
    errs = _dupes(furnish["items"], "furnish items")
    for it in furnish["items"]:
        if it["room"] not in rooms:
            errs.append(f"item {it['id']}: unknown room {it['room']}")
        elif not _inside(it["box"], rooms[it["room"]]):
            errs.append(f"item {it['id']}: footprint leaves room {it['room']}")
        errs += _parts(it, "item")
    return errs


def shots_errors(plan: dict, shots: dict, furnish: dict | None = None) -> list[str]:
    n = geom.normalize(plan=plan, shots=shots)
    plan, shots = n["plan"], n["shots"]
    rooms = {r["id"]: r for r in plan["rooms"]}
    openings = {o["id"]: o for o in plan["openings"]}
    errs = _dupes(shots["shots"], "shots")
    solid = [
        (f["id"], f["box"])
        for f in plan["fixtures"] + (furnish or {}).get("items", [])
        if geom.kind_info(f["kind"])["solid"]
    ]
    for s in shots["shots"]:
        at = tuple(s["at"])
        if s["room"] not in rooms:
            errs.append(f"shot {s['id']}: unknown room {s['room']}")
            continue
        if not geom.Polygon(rooms[s["room"]]["polygon"]).contains(Point(at)):
            errs.append(f"shot {s['id']}: camera is not inside room {s['room']}")
        for oid in s["doors"]:
            if oid not in openings:
                errs.append(f"shot {s['id']}: door state for unknown opening {oid}")
        for id_, box in solid:
            top = box.get("z", 0) + box["size"][2]
            if geom.box_polygon(box).contains(Point(at)) and s["eye"] < top:
                errs.append(f"shot {s['id']}: camera stands inside {id_}")
        for oid, deg in s["doors"].items():
            leaf = geom.door_leaf(plan, openings[oid], deg) if deg > 0 and oid in openings else None
            if leaf and LineString([leaf.hinge, leaf.tip]).distance(Point(at)) < MIN_LEAF_CLEARANCE:
                errs.append(f"shot {s['id']}: within {MIN_LEAF_CLEARANCE} m of the open leaf of {oid}")
    return errs


def objects_errors(objects: dict) -> list[str]:
    """builder output: unique keys, colours and identities; wall skins and opening parts fully tagged."""
    errs: list[str] = []
    objs = objects["objects"]
    for what, keyf in (
        ("key", lambda o: o["key"]),
        ("color", lambda o: tuple(o["color"])),
        ("identity", lambda o: (o["spec"], o["ref"], o["kind"], o["part"], o["side"], o["seg"], o["opening"])),
    ):
        for k, n in Counter(keyf(o) for o in objs).items():
            if n > 1:
                errs.append(f"objects: {n} objects share the same {what} {k}")
    for o in objs:
        if o["kind"] == "wall" and o["spec"] == "plan":
            if o["side"] is None or o["part"] not in ("seg", "lintel", "sill"):
                errs.append(f"object {o['name']}: a wall skin needs a side and part seg, lintel or sill")
            elif o["part"] == "seg" and o["seg"] is None:
                errs.append(f"object {o['name']}: a wall segment needs its seg index")
            elif o["part"] in ("lintel", "sill") and not o["opening"]:
                errs.append(f"object {o['name']}: a {o['part']} needs its opening id")
        if o["kind"] in ("door_leaf", "door_frame", "window_frame", "glass") and not o["opening"]:
            errs.append(f"object {o['name']}: {o['kind']} needs its opening id")
    return errs
