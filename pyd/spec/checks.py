"""Cross-file consistency checks the JSON schemas cannot express. Each returns a list of readable errors."""
import math


def wall_len(w):
    return math.dist(w["a"], w["b"])


def point_in_poly(p, poly, tol=0.0):
    x, y = p
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    if inside or tol <= 0:
        return inside
    return any(_seg_dist(p, a, b) <= tol for a, b in zip(poly, poly[1:] + poly[:1]))


def _seg_dist(p, a, b):
    ax, ay, bx, by = *a, *b
    dx, dy = bx - ax, by - ay
    t = max(0, min(1, ((p[0] - ax) * dx + (p[1] - ay) * dy) / ((dx * dx + dy * dy) or 1)))
    return math.dist(p, (ax + t * dx, ay + t * dy))


def area(poly):
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1])) / 2


def box_corners(box):
    (cx, cy), (w, d) = box["at"], box["size"][:2]
    f = math.radians(box.get("facing", 0))
    fx, fy = math.cos(f), math.sin(f)    # front direction
    sx, sy = -fy, fx                      # across the front
    return [(cx + sx * w / 2 * i + fx * d / 2 * j, cy + sy * w / 2 * i + fy * d / 2 * j)
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _dupes(items, what):
    seen, errs = set(), []
    for it in items:
        if it["id"] in seen:
            errs.append(f"{what}: duplicate id {it['id']}")
        seen.add(it["id"])
    return errs


def plan_errors(plan, tol=0.06):
    errs = []
    walls = {w["id"]: w for w in plan["walls"]}
    rooms = {r["id"]: r for r in plan["rooms"]}
    for key in ("walls", "openings", "rooms", "fixtures", "points"):
        errs += _dupes(plan.get(key, []), key)
    for w in plan["walls"]:
        if wall_len(w) < 0.05:
            errs.append(f"wall {w['id']}: shorter than 5 cm")
    for o in plan["openings"]:
        w = walls.get(o["wall"])
        if not w:
            errs.append(f"opening {o['id']}: unknown wall {o['wall']}")
            continue
        if o["at"] - o["width"] / 2 < -tol or o["at"] + o["width"] / 2 > wall_len(w) + tol:
            errs.append(f"opening {o['id']}: runs past the ends of wall {w['id']}")
        sw = (o.get("door") or {}).get("swing")
        if sw and sw not in rooms:
            errs.append(f"opening {o['id']}: swings into unknown room {sw}")
    for r in plan["rooms"]:
        if area(r["polygon"]) <= 0:
            errs.append(f"room {r['id']}: polygon is not counter-clockwise (or empty)")
    for f in plan.get("fixtures", []):
        errs += _in_room(f, rooms, "fixture", tol)
    for p in plan.get("points", []):
        if p.get("room") and p["room"] in rooms and not point_in_poly(p["at"], rooms[p["room"]]["polygon"], tol):
            errs.append(f"point {p['id']}: not inside room {p['room']}")
        elif p.get("room") and p["room"] not in rooms:
            errs.append(f"point {p['id']}: unknown room {p['room']}")
    return errs


def _in_room(item, rooms, what, tol):
    r = rooms.get(item["room"])
    if not r:
        return [f"{what} {item['id']}: unknown room {item['room']}"]
    out = [c for c in box_corners(item["box"]) if not point_in_poly(c, r["polygon"], tol)]
    return [f"{what} {item['id']}: footprint leaves room {item['room']}"] if out else []


def furnish_errors(plan, furnish, tol=0.06):
    rooms = {r["id"]: r for r in plan["rooms"]}
    errs = _dupes(furnish["items"], "furnish items")
    for it in furnish["items"]:
        errs += _in_room(it, rooms, "item", tol)
    return errs


def shots_errors(plan, shots, furnish=None):
    rooms = {r["id"]: r for r in plan["rooms"]}
    errs = _dupes(shots["shots"], "shots")
    solid = [(f["id"], f["box"]) for f in plan.get("fixtures", [])] + \
            [(i["id"], i["box"]) for i in (furnish or {}).get("items", []) if i["kind"] != "rug"]
    for s in shots["shots"]:
        r = rooms.get(s["room"])
        if not r:
            errs.append(f"shot {s['id']}: unknown room {s['room']}")
        elif s.get("kind", "interior") != "exterior" and not point_in_poly(s["at"], r["polygon"]):
            errs.append(f"shot {s['id']}: camera is not inside room {s['room']}")
        for id_, box in solid:
            if point_in_poly(s["at"], box_corners(box)) and s.get("eye", 1.6) < (box["size"][2] if len(box["size"]) > 2 else 3) + box.get("z", 0):
                errs.append(f"shot {s['id']}: camera stands inside {id_}")
    return errs
