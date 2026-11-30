"""Plausibility checks on a measured reading: rules a home obeys, each one an error a model read has let through.

Consistency checks (the schema, `plan_errors`) passed 100 doors in a one-bedroom flat; these ask whether the plan
could be a real home. A check never invents geometry. It may fix what is certain (a door's kind), hold back an
entry it doubts (held entries are not built: a wrong object standing in a room is worse than a missing one) and
ask a question about it, ordered later by how visible a wrong answer would be.

All positions in page px; `ppm` is the measured scale.

Doors are checked against the geometry, not the reader's labels: the rooms on either side of a door are the room
polygons along its host wall's normal (`door_sides`), and reachability, doors with no room on either side, rooms with
no door, and doors the reader's `between` contradicts all follow from them. Each question a check asks carries its
options and, per option, the edits that make it true (`Finding.effects`, the vocabulary of `answers.py`), so an answer
is applied by code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from plan_your_dreams.core import geom
from plan_your_dreams.plan import vocab
from plan_your_dreams.plan.v2 import answers as A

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
    kind: str = ""  # choice | yes_no | number (empty: from the options)
    unit: str = ""  # of a number answer
    effects: dict[str, list] = field(default_factory=dict, repr=False, compare=False)  # option -> edits (answers.py)
    number: list | None = field(default=None, repr=False, compare=False)  # the edits a number answer goes into
    range: tuple[float, float] | None = field(default=None, repr=False, compare=False)  # a number's bounds (m)
    extra: list = field(default_factory=list, repr=False, compare=False)  # more held entries released with `entry`
    apply_default: bool = False  # the default's edits are made unless someone answers (nothing is built or removed)
    why: str = ""  # what changes in the 3D model


def _poly(r: dict) -> Polygon | None:
    try:
        p = Polygon(r["polygon"]).buffer(0)
    except (ValueError, TypeError, KeyError):
        return None
    return p if not p.is_empty and p.area > 0 else None


def _room_map(rd: dict) -> dict[str, dict]:
    return {str(r.get("id")): r for r in rd.get("rooms") or [] if len(r.get("polygon") or []) >= 3}


def _planted(k: str, r: dict) -> bool:
    """a planted roof or bed (a green roof): outdoors whatever the reading's flag says, and nobody walks in, so it
    needs no door."""
    like = {"id": k, "name": str(r.get("label") or k), "kind": vocab.room_kind(r.get("type", ""), k), "outdoor": True}
    return geom.is_planted(like)


def _indoor(rooms: dict[str, dict]) -> dict[str, Polygon]:
    """the indoor rooms (any size: a cupboard is a room) as polygons; outdoor and planted ones are left out."""
    out = {}
    for k, r in rooms.items():
        p = _poly(r)
        if (
            p is not None
            and not r.get("outdoor")
            and not _planted(k, r)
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


def _name(k: Any) -> str:
    return str(k).replace("_", " ")


def _norm_room(k: str, rooms: dict[str, dict]) -> str:
    return vocab.room_kind(rooms.get(k, {}).get("type", ""), k)


def _is_rail(w: dict) -> bool:
    return "rail" in str(w.get("type", "")).lower()


def _footprints(walls: list[dict]) -> Any:
    """the area the walls cover (railings are not walls)."""
    shapes = [
        LineString([w["a"], w["b"]]).buffer(float(w.get("thickness_px") or 6) / 2, cap_style=2)
        for w in walls
        if not _is_rail(w)
    ]
    return unary_union(shapes) if shapes else Polygon()


def _host_wall(o: dict, walls: list[dict], tol: float) -> dict | None:
    """the wall a door stands in: of the walls it is on the line of and over, the nearest."""
    p, half = Point(o["at"]), float(o.get("width_px") or 0) / 2
    best = None
    for w in walls:
        if _is_rail(w) or not _in_wall(p, half, w, tol):
            continue
        d = LineString([w["a"], w["b"]]).distance(p)
        if best is None or d < best[0]:
            best = (d, w)
    return best[1] if best else None


def door_sides(polys: dict[str, Polygon], o: dict, wall: dict, ppm: float) -> tuple[str, str]:
    """the indoor rooms (or 'outside') on the two sides of door o, from the room polygons along its host wall's
    normal (not the reader's `between` labels)."""
    ax, ay = float(wall["a"][0]), float(wall["a"][1])
    bx, by = float(wall["b"][0]), float(wall["b"][1])
    L = math.hypot(bx - ax, by - ay) or 1.0
    nx, ny = -(by - ay) / L, (bx - ax) / L
    t = float(wall.get("thickness_px") or 0)
    px, py = float(o["at"][0]), float(o["at"][1])
    out = []
    for sgn in (1, -1):
        hit = None
        for reach in (t / 2 + 0.25 * ppm, t / 2 + 0.5 * ppm):
            p = Point(px + sgn * nx * reach, py + sgn * ny * reach)
            hit = next((k for k, q in polys.items() if q.buffer(2).contains(p)), None)
            if hit:
                break
        out.append(hit or "outside")
    return out[0], out[1]


def _envelope(footprints: Any, indoor: dict[str, Polygon]) -> Any:
    """the outline of the home: the walls and indoor rooms with their holes filled."""
    u = unary_union([footprints, *indoor.values()]).buffer(0.5)
    parts = list(u.geoms) if hasattr(u, "geoms") else [u]
    return unary_union([Polygon(p.exterior) for p in parts if not p.is_empty]).buffer(-0.5)


def _coords(poly: Any) -> list[list[float]]:
    p = poly.simplify(0.5)
    return [[round(x, 1), round(y, 1)] for x, y in list(p.exterior.coords)[:-1]]


# what a door needs next to it: the rooms a missing door most likely leads to, best first
_NEIGHBOUR_RANK = {"corridor": 0, "hall": 0, "living": 1, "living_kitchen": 1, "dining": 1, "kitchen": 2,
                   "bedroom": 2, "study": 2, "storage": 3, "utility": 3, "other": 3, "bathroom": 4, "toilet": 4}  # fmt: skip
_IMPACT_BY_KIND = {"bathroom": 0.8, "toilet": 0.75, "bedroom": 0.75, "kitchen": 0.75, "living": 0.75, "study": 0.7,
                   "living_kitchen": 0.75, "dining": 0.7, "corridor": 0.6, "hall": 0.6}  # fmt: skip


def _door_candidates(
    k: str, polys: dict[str, Polygon], rooms: dict[str, dict], walls: list[dict], doors: list[dict], ppm: float
) -> tuple[list[str], dict[str, list]]:
    """where a door into room k could go: on a wall it shares with another room, at least 1 m of it clear of other
    doors. (option labels, option -> edits that add the door)."""
    m = lambda x: x * ppm
    kind = _norm_room(k, rooms)
    small = polys[k].area < m(2.0) * m(1.0)
    ranked = []
    for j, pj in polys.items():
        if j == k:
            continue
        near = polys[k].buffer(m(0.3)).intersection(pj.buffer(m(0.3)))
        if near.is_empty or near.area < m(0.3) * m(0.3):
            continue
        c = near.centroid
        best = None
        for w in walls:
            if _is_rail(w):
                continue
            d = LineString([w["a"], w["b"]]).distance(c)
            if d <= float(w.get("thickness_px") or 6) / 2 + m(0.35) and (best is None or d < best[0]):
                best = (d, w)
        if best is None:
            continue  # no wall between them: the rooms are open to each other
        w = best[1]
        a, b = np.array(w["a"][:2], float), np.array(w["b"][:2], float)
        L = float(np.linalg.norm(b - a))
        need = m(0.75) if small else m(1.0)  # a cupboard's door is narrow, and so is the wall it is in
        if need > L:
            continue
        u = (b - a) / L
        pts = shapely_coords(near)
        s = [float((q - a) @ u) for q in pts]
        s0, s1 = max(min(s), 0.0), min(max(s), L)
        if s1 - s0 < need:
            continue
        at = a + u * ((s0 + s1) / 2)
        if any(math.dist(o["at"], at) < m(0.6) for o in doors if not o.get("held")):
            continue
        rank = _NEIGHBOUR_RANK.get(_norm_room(j, rooms), 3)
        if kind in ("bathroom", "toilet") and _norm_room(j, rooms) == "bedroom":
            rank = 1
        ranked.append((rank, -(s1 - s0), j, [float(at[0]), float(at[1])]))
    ranked.sort()
    options: list[str] = []
    effects: dict[str, list] = {}
    narrow = kind in ("bathroom", "toilet", "storage", "utility")
    for _, _, j, at in ranked[:4]:
        label = f"a door to the {_name(j)}"
        options.append(label)
        effects[label] = [{"op": "add", "list": "doors", "item": {
            "at": [round(at[0], 1), round(at[1], 1)], "width_px": round(m(0.6 if small else 0.8 if narrow else 0.9), 1),
            "between": [k, j], "kind": "hinged", "swings_into": k}}]  # fmt: skip
    return options, effects


def shapely_coords(g: Any) -> np.ndarray:
    import shapely

    return np.asarray(shapely.get_coordinates(g), float)


def _free_spot(
    room: Polygon, size: tuple[float, float], taken: list[Polygon], doors: list[Any], ppm: float
) -> list[float] | None:
    """a box of this size (px) against a wall of the room, clear of fixtures and 0.9 m from every door: [x0, y0, x1,
    y1], the spot farthest from the doors, or None."""
    x0, y0, x1, y1 = room.bounds
    step = 0.1 * ppm
    inner = room.buffer(0.03 * ppm)
    wall_line = room.exterior
    taken_u = unary_union([t.buffer(0.05 * ppm) for t in taken]) if taken else Polygon()
    best = None
    for w, d in (size, size[::-1]) if size[0] != size[1] else (size,):
        y = y0
        while y + d <= y1:
            x = x0
            while x + w <= x1:
                b = box(x, y, x + w, y + d)
                if inner.contains(b) and not b.intersects(taken_u) and wall_line.distance(b) <= 0.12 * ppm:
                    dist = min((b.distance(Point(p)) for p in doors), default=10 * ppm)
                    if dist >= 0.9 * ppm and (best is None or dist > best[0]):
                        best = (dist, [x, y, x + w, y + d])
                x += step
            y += step
    return [round(v, 1) for v in best[1]] if best else None


def _wet_options(
    k: str, kind: str, p: Polygon, fx: list[dict], doors: list[dict], rd: dict, ppm: float
) -> tuple[list[str], dict[str, list], str]:
    """what to ask for a bathroom with no shower or bath, or a toilet room with no toilet: options that add the
    fixture in a free spot against a wall, and the default (nothing added)."""
    taken = [box(*_bx(x["box"])) for x in fx if p.buffer(0.1 * ppm).contains(box(*_bx(x["box"])).centroid)]
    dpts = [tuple(o["at"]) for o in doors if not o.get("held") and p.buffer(0.5 * ppm).contains(Point(o["at"]))]
    wants = (
        [("a shower", "shower", (0.9, 0.9)), ("a bath", "bathtub", (1.7, 0.75))]
        if kind == "bathroom"
        else [("a toilet", "toilet", (0.4, 0.7))]
    )
    options, effects = [], {}
    for label, fk, (wm, dm) in wants:
        spot = _free_spot(p, (wm * ppm, dm * ppm), taken, dpts, ppm)
        if spot is not None:
            options.append(label)
            effects[label] = [{"op": "add", "list": "fixtures", "item": {"kind": fk, "room": k, "box": spot}}]
    none = "neither" if kind == "bathroom" else "no toilet"
    options.append(none)
    effects[none] = []
    return options, effects, none


def _struct_boxes(rd: dict, key: str) -> list[tuple[str, list[float]]]:
    ids = (rd.get("struct_ids") or {}).get(key) or []
    out = []
    for i, b in enumerate(rd.get(key) or []):
        if isinstance(b, list | tuple) and len(b) >= 4:
            out.append((ids[i] if i < len(ids) else f"{key[0]}{i + 1}", [float(v) for v in b[:4]]))
    return out


def _door_question(
    f: list[Finding],
    k: str,
    kind: str,
    indoor: dict[str, Polygon],
    rooms: dict[str, dict],
    walls: list[dict],
    live: list[dict],
    ppm: float,
    rule: str,
    detail: str,
    text: str,
) -> None:
    """a question for a room no door leads into (or only into rooms the front door does not reach): the places a
    door could go, and "no door (as read)" as the default (a door is never added unasked)."""
    options, effects = _door_candidates(k, indoor, rooms, walls, live, ppm)
    c = indoor[k].representative_point()
    if not options:
        f.append(Finding(rule, detail + "; no wall it shares with another room could hold one", "noted", (c.x, c.y)))
        return
    none = "no door: no access (as read)"
    options.append(none)
    effects[none] = []
    small = kind in ("storage", "utility", "other")
    f.append(
        Finding(
            rule,
            detail,
            "asked",
            (c.x, c.y),
            text,
            0.3 if small else _IMPACT_BY_KIND.get(kind, 0.6),
            [k],
            options=options,
            default=none,
            kind="choice",
            effects=effects,
            why="a room with a door, or a closed box",
        )
    )


def check(rd: dict, ppm: float) -> list[Finding]:
    """run every rule; mutates rd (held / dropped flags, fixed kinds and door sides, snapped light points, ids)."""
    A.ensure_ids(rd)
    f: list[Finding] = []
    rooms = _room_map(rd)
    indoor = _indoor(rooms)
    m = lambda x: x * ppm
    doors = [o for o in rd.get("doors") or [] if o.get("at") is not None]

    # a wall code added only to host a door nobody drew a wall for (`register.walls_for_doors`) is a guess, and a
    # wall across a corridor is the most visible thing a guess can do: it is held with its door until someone
    # confirms it (a missing door is far less visible than an invented wall)
    for w in rd.get("walls") or []:
        if w.get("a") is None or w.get("b") is None or not w.get("added_for_door") or w.get("sure") is not False:
            continue
        if w.get("held") or w.get("confirmed"):
            continue
        t = float(w.get("thickness_px") or 6)
        mine = [
            o for o in doors
            if not o.get("held") and _in_wall(Point(o["at"]), float(o.get("width_px") or 0) / 2, w, m(0.15))
        ]  # fmt: skip
        proposal = (
            {"list": "doors", "item": dict(mine[0]), "wall": dict(w)} if mine else {"list": "walls", "item": dict(w)}
        )
        w["held"] = True
        for o in mine:
            o["held"] = True
        s1, s2 = _side_rooms(indoor, w["a"], w["b"], t / 2 + m(0.2))
        mid = ((w["a"][0] + w["b"][0]) / 2, (w["a"][1] + w["b"][1]) / 2)
        L = math.dist(w["a"], w["b"]) / ppm
        between = f" between the {_name(s1)} and the {_name(s2)}" if s1 != s2 else f" in the {_name(s1)}"
        text = (
            f"Is there a wall here{between}, about {L:.1f} m long? A door was read in this spot but no wall was "
            "drawn; if you say yes the wall and the door are built, if no neither is."
        )
        f.append(
            Finding(
                "added_wall",
                f"a {L:.1f} m wall added only to hold a door, no wall was drawn: held, with its door",
                "held",
                mid,
                text,
                0.75,
                [str(o.get("id")) for o in mine],
                proposal=proposal,
                options=["yes", "no"],
                default="no",
                entry=w,
                extra=mine,
                kind="yes_no",
                why="a wall across the space (and the door in it), or an open space",
            )
        )
    walls = [
        w for w in rd.get("walls") or [] if w.get("a") is not None and w.get("b") is not None and not w.get("held")
    ]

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
                             [str(w.get("id"))], options=["a wall", "no wall here"], default="no wall here", entry=w,
                             kind="choice"))  # fmt: skip
    walls = [w for w in walls if not w.get("held")]

    # doors: width, joins two spaces, exactly one front door
    for o in doors:
        if o.get("held"):
            continue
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
                             options=["one door", "double door", "sliding door", "open passage"],
                             default={"double_door": "double door", "sliding_door": "sliding door",
                                      "opening": "open passage"}.get(kind, "one door"), entry=o, kind="choice"))  # fmt: skip
    # a door needs a wall to stand in: one with none around it (read off its wall, or in a gap no wall reaches) is
    # not built until someone confirms it; then it gets a short wall of its own
    for o in doors:
        if o.get("held") or o.get("confirmed"):
            continue
        p, half = Point(o["at"]), float(o.get("width_px") or 0) / 2
        near = any(_in_wall(p, half, w, m(0.15)) for w in walls)
        if not near:
            o["held"] = True
            f.append(Finding("door_wall", "a door with no wall around it", "held", tuple(o["at"]),
                             "Is there a door here? No wall was found around it.", 0.6,
                             proposal={"list": "doors", "item": dict(o)}, entry=o))  # fmt: skip

    # the rooms on either side of each door, from the geometry
    lab = lambda x: x if x in indoor else "outside"
    sides: dict[int, tuple[str, str]] = {}
    for o in doors:
        if o.get("held"):
            continue
        host = _host_wall(o, walls, m(0.15))
        if host is None:
            continue
        s = door_sides(indoor, o, host, ppm)
        sides[id(o)] = s
        read = [lab(str(x)) for x in o.get("between") or []]
        if s[0] != "outside" and s[1] != "outside" and s[0] != s[1] and set(read) != set(s):
            f.append(Finding("door_sides", f"the door at this position joins {s[0]} and {s[1]} by geometry; the reading "
                             f"said {' and '.join(read) or 'nothing'}", "fixed", tuple(o["at"])))  # fmt: skip
            o["between"] = list(s)
        elif s[0] == s[1] and s[0] != "outside":
            o["held"] = True
            f.append(Finding("door_joins", f"a door with {s[0]} on both sides", "held", tuple(o["at"]),
                             f"A door was read inside the {_name(s[0])}, with the same room on both sides of it. "
                             "Is there a door here?", 0.6, proposal={"list": "doors", "item": dict(o)}, entry=o))  # fmt: skip
    for o in doors:  # a door no wall was found for keeps the reader's labels
        if not o.get("held") and id(o) not in sides:
            b = [lab(str(x)) for x in o.get("between") or []]
            if len(b) == 2:
                sides[id(o)] = (b[0], b[1])
                if b[0] == b[1] and b[0] != "outside":
                    o["held"] = True
                    f.append(Finding("door_joins", f"a door with {b[0]} on both sides", "held", tuple(o["at"]),
                                     f"Which two spaces does the door at this position join? (read as {b[0]} on both sides)", 0.6, entry=o))  # fmt: skip
    live = [o for o in doors if not o.get("held")]

    # a door joining outside to outside, inside the outline of the home, stands in a wall around nothing
    env = _envelope(_footprints(walls), indoor)
    for o in live:
        if sides.get(id(o)) == ("outside", "outside") and env.contains(Point(o["at"])):
            w = float(o.get("width_px") or 0) / ppm
            f.append(Finding("door_outside", "a door with no room on either side, inside the outline of the home", "asked",
                             tuple(o["at"]), f"A {w:.1f} m door was read where no room lies on either side of it, inside the "
                             "outline of the home. Is it a door?", 0.6, [str(o.get("id"))], options=["keep the door", "remove the door"],
                             default="keep the door", entry=o, kind="choice",
                             effects={"keep the door": [], "remove the door": [{"op": "remove", "id": str(o.get("id"))}]},
                             why="a door in the wall, or none"))  # fmt: skip

    fronts = [o for o in live if vocab.door_kind(o.get("kind", "")) == "front_door"]
    if len(fronts) > 1:
        hallish = lambda o: any(
            vocab.room_kind(rooms.get(x, {}).get("type", ""), x) in ("hall", "corridor") for x in sides.get(id(o), ())
        )
        keep = max(fronts, key=lambda o: (hallish(o), -fronts.index(o)))
        for o in fronts:
            if o is not keep:
                o["kind"] = "hinged"
        f.append(Finding("front_door", f"{len(fronts)} front doors read; kept the one into the hall", "fixed", tuple(keep["at"]),
                         "Is this the front door of the home?", 0.7, options=["yes", "no"], default="yes", entry=keep, kind="yes_no"))  # fmt: skip
    elif not fronts:
        out_doors = [o for o in live if "outside" in sides.get(id(o), ())]
        cand = [o for o in out_doors if vocab.door_kind(o.get("kind", "")) not in ("glass_door", "sliding_door")]
        if len(cand) == 1:
            cand[0]["kind"] = "front door"
            f.append(Finding("front_door", "no front door read; the one door to the outside is taken as it", "fixed",
                             tuple(cand[0]["at"]), "Is this the front door of the home?", 0.7, options=["yes", "no"],
                             default="yes", entry=cand[0], kind="yes_no"))  # fmt: skip
        else:
            labels: dict[str, list] = {}
            for o in sorted(cand or out_doors, key=lambda o: -float(o.get("width_px") or 0))[:5]:
                s = [_name(x) for x in sides.get(id(o), ())]
                base = f"the door between {s[0]} and {s[1]}" if len(s) == 2 else f"the door {o.get('id')}"
                lbl = base if base not in labels else f"{base} ({o.get('id')})"
                labels[lbl] = [{"op": "set", "id": str(o.get("id")), "field": "kind", "value": "front door"}]
            none = "none of these"
            labels[none] = []
            f.append(Finding("front_door", "no front door read", "asked", None,
                             "Which door is the front door of the home?", 0.8, options=list(labels), default=none,
                             kind="choice", effects=labels))  # fmt: skip
    # the front door's width: standard ones are about 0.9 m, and 0.8 m is the least a front door is
    for o in live:
        w = float(o.get("width_px") or 0) / ppm
        if vocab.door_kind(o.get("kind", "")) == "front_door" and 0.5 <= w < 0.8:
            f.append(Finding("front_door_width", f"the front door reads {w:.2f} m wide", "asked", tuple(o["at"]),
                             f"The front door reads {w:.2f} m wide, narrower than front doors usually are (0.9 m or more). "
                             "How wide is it, in metres?", 0.75, [str(o.get("id"))], default=round(w, 2), kind="number",
                             unit="m", number=[{"op": "set", "id": str(o.get("id")), "field": "width_px", "value": "$answer"}],
                             range=(0.5, 2.6), why="the front door's width"))  # fmt: skip

    _facade_doors(f, rd, indoor, walls, live, ppm)

    # every room reachable from the front door: by the doors (by geometry) and the open sides between rooms
    graph: dict[str, set[str]] = {k: set() for k in indoor}
    graph["outside"] = set()
    with_door: set[str] = set()
    for o in live:
        b = sides.get(id(o))
        if b is None:
            continue
        graph.setdefault(b[0], set()).add(b[1])
        graph.setdefault(b[1], set()).add(b[0])
        with_door |= {x for x in b if x in indoor}
    foot = _footprints(walls)
    wall_shape = foot.buffer(2) if not foot.is_empty else None
    keys = list(indoor)
    open_sides: set[str] = set()
    for i, a in enumerate(keys):
        for b2 in keys[i + 1 :]:
            shared = indoor[a].buffer(m(0.08)).intersection(indoor[b2].buffer(m(0.08)))
            if shared.is_empty:
                continue
            open_part = shared.difference(wall_shape) if wall_shape is not None else shared
            if open_part.area > m(0.5) * m(0.1):
                graph[a].add(b2)
                graph[b2].add(a)
                open_sides |= {a, b2}
    front = next((o for o in live if vocab.door_kind(o.get("kind", "")) == "front_door"), None)
    fx = [x for x in rd.get("fixtures") or [] if isinstance(x.get("box"), list | tuple) and len(x["box"]) >= 4]
    skip_kinds = {"shaft"}
    for k in keys:  # a room with no door at all (and no open side): where is its door?
        kind = _norm_room(k, rooms)
        if k in with_door or k in open_sides or kind in skip_kinds:
            continue  # any size: a small cupboard with no door is a sealed box, unless someone says no access
        _door_question(f, k, kind, indoor, rooms, walls, live, ppm, "no_door",
                       f"the {_name(k)} has no door", f"Where is the door of the {_name(k)}? No door into it was read.")  # fmt: skip
    if front is not None:
        seen: set[str] = set()
        todo = [x for x in sides.get(id(front), ()) if x in indoor]
        while todo:
            r = todo.pop()
            if r in seen or r == "outside":
                continue
            seen.add(r)
            todo += list(graph.get(r, ()))
        for k in indoor:
            kind = _norm_room(k, rooms)
            if k in seen or (k not in with_door and k not in open_sides) or kind in skip_kinds:
                continue  # (rooms with no door at all were asked about above)
            _door_question(f, k, kind, indoor, rooms, walls, live, ppm, "reachable",
                           f"{k} cannot be reached from the front door through the doors found",
                           f"How do you get into the {_name(k)}? Its doors lead only to rooms the front door does not reach, or nowhere.")  # fmt: skip

    # indoor voids: floor inside the outline of the home that no room covers
    # (a shaft or a column read there fills it: solid to the ceiling)
    solid = [box(*_bx(b)) for k in ("shafts", "columns") for _, b in _struct_boxes(rd, k)]
    every = unary_union([p for p in (_poly(r) for r in rooms.values()) if p is not None] + [foot, *solid])
    void = env.difference(every).buffer(-m(0.12)).buffer(m(0.12))
    parts = [g for g in (void.geoms if hasattr(void, "geoms") else [void]) if g.geom_type == "Polygon"]
    for g in sorted(parts, key=lambda g: -g.area)[:4]:
        area = g.area / ppm**2
        if area < 0.5:
            continue
        # rooms it touches can take it over; rooms across a wall (up to 0.4 m) only say where it is
        touch = sorted(((g.buffer(m(0.08)).intersection(p).area, k) for k, p in indoor.items()), reverse=True)
        near = [(a, k) for a, k in touch if a > m(0.2) * m(0.08)][:3]
        beside_ = sorted(((g.buffer(m(0.4)).intersection(p).area, k) for k, p in indoor.items()), reverse=True)
        beside_ = [k for a, k in beside_ if a > m(0.2) * m(0.2)]
        poly = _coords(g)
        options, effects = [], {}
        for _, k in near:
            lbl = f"part of the {_name(k)}"
            options.append(lbl)
            effects[lbl] = [{"op": "fill", "id": k, "polygon": poly}]
        options.append("a cupboard")
        effects["a cupboard"] = [
            {"op": "add", "list": "rooms", "item": {"id": "cupboard", "type": "storage", "polygon": poly}}
        ]
        if g.area / max(g.envelope.area, 1.0) >= 0.6 and area <= 4:
            options.append("a shaft")
            effects["a shaft"] = [{"op": "add", "list": "shafts", "item": {"box": [round(v, 1) for v in g.bounds]}}]
        options.append("leave it empty")
        effects["leave it empty"] = []
        # a floor and a ceiling beat none. A small closed box with no door is a shaft (solid to the ceiling); a
        # cupboard has a door
        doored = any(d.get("at") is not None and g.distance(Point(d["at"])) <= m(0.3) for d in rd.get("doors") or [])
        small_shut = "a shaft" in options and not doored and area <= 2.5
        default = options[0] if near else ("a shaft" if small_shut else "a cupboard")
        c = g.representative_point()
        beside = f" next to the {_name(beside_[0])}" if beside_ else ""
        f.append(Finding("void", f"{area:.1f} m2 inside the home belongs to no room", "fixed",
                         (c.x, c.y), f"{area:.1f} m2 inside the home{beside} belongs to no room, so it would have no floor or "
                         "ceiling. What is it?", min(0.8, 0.45 + 0.08 * area), beside_[:1], options=options,
                         default=default, kind="choice", effects=effects, apply_default=True,
                         why="a floor and ceiling where there would be none"))  # fmt: skip

    # a beam rests on something at both ends: a column, a shaft or a wall
    holds = unary_union(
        [box(*_bx(b)) for _, b in (*_struct_boxes(rd, "columns"), *_struct_boxes(rd, "shafts"))]
        + [box(*_bx(x["box"])) for x in fx if vocab.fixture_kind(x.get("kind", "")) in ("column", "shaft")]
        + [foot]
    )
    for bid, b in _struct_boxes(rd, "beams"):
        x0, y0, x1, y1 = _bx(b)
        horiz = x1 - x0 >= y1 - y0
        s = min(max(min(x1 - x0, y1 - y0), m(0.25)), m(0.4))
        if horiz:
            cy = (y0 + y1) / 2
            ends = [("west", LineString([(x0, y0), (x0, y1)]), [x0, cy - s / 2, x0 + s, cy + s / 2]),
                    ("east", LineString([(x1, y0), (x1, y1)]), [x1 - s, cy - s / 2, x1, cy + s / 2])]  # fmt: skip
        else:
            cx = (x0 + x1) / 2
            ends = [("north", LineString([(x0, y0), (x1, y0)]), [cx - s / 2, y0, cx + s / 2, y0 + s]),
                    ("south", LineString([(x0, y1), (x1, y1)]), [cx - s / 2, y1 - s, cx + s / 2, y1])]  # fmt: skip
        bare = [(n, c) for n, line, c in ends if holds.is_empty or line.distance(holds) > m(0.5)]
        if not bare:
            continue
        both = len(bare) == 2
        label = "columns at both ends" if both else f"a column at the {bare[0][0]} end"
        c = box(x0, y0, x1, y1).centroid
        f.append(Finding("beam_support", f"beam {bid} has nothing under its {' and '.join(n for n, _ in bare)} end", "asked",
                         (c.x, c.y), f"The beam {bid} ({max(x1 - x0, y1 - y0) / ppm:.1f} m long) has no column or wall "
                         f"under its {' or '.join(n for n, _ in bare)} end. Is there a column there?", 0.8 if both else 0.6,
                         [bid], options=[label, "no columns"], default="no columns", kind="choice",
                         effects={label: [{"op": "add", "list": "columns", "item": {"box": [round(v, 1) for v in cc]}} for _, cc in bare],
                                  "no columns": []}, why="a beam standing on nothing, or on columns"))  # fmt: skip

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

    # wet rooms: a bathroom has a shower or a bath (a basin alone is not one), a toilet room a toilet; printed areas
    # agree with the measured ones
    for k, p in indoor.items():
        kind = _norm_room(k, rooms)
        here = {
            vocab.fixture_kind(x.get("kind", "")) for x in fx if p.buffer(m(0.1)).contains(box(*_bx(x["box"])).centroid)
        }
        need = {"bathroom": {"shower", "bathtub"}, "toilet": {"toilet"}}.get(kind)
        if need and not here & need:
            c = p.representative_point()
            options, effects, none = _wet_options(k, kind, p, fx, live, rd, ppm)
            what = "shower or bath" if kind == "bathroom" else "toilet"
            f.append(Finding("wet_room", f"{k} is a {kind} with no {what} read", "asked", (c.x, c.y),
                             f"The {_name(k)} is a {kind}, but no {what} was read in it. What is there?", 0.6, [k],
                             options=options, default=none, kind="choice", effects=effects,
                             why="the room's main fixture"))  # fmt: skip
        pa = rooms[k].get("printed_area_m2")
        if isinstance(pa, int | float) and pa > 1:
            area = p.area / ppm**2
            if abs(area / pa - 1) > 0.15:
                c = p.representative_point()
                f.append(Finding("area", f"{k} measures {area:.1f} m2, the plan prints {pa} m2", "noted", (c.x, c.y),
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
        if x.get("sure") is False and x.get("absent_in_closeup"):
            continue  # unsure in the reading and not seen in the close-up: left out, nothing to ask
        b = box(*_bx(x["box"]))
        size = math.sqrt(b.area) / ppm
        where = f" in the {_name(str(x['room']))}" if x.get("room") in rooms else ""
        why = (
            f"the home is heated by {heating}"
            if kind == "radiator" and heating != "unknown"
            else "the reading is unsure"
        )
        f.append(Finding("free_standing", f"{kind} held back: {why}", "held", (b.centroid.x, b.centroid.y),
                         f"Is there a {kind.replace('_', ' ')}{where} at the marked spot?", min(0.9, 0.4 + 0.3 * size),
                         proposal={"list": "fixtures", "item": dict(x)}, entry=x))  # fmt: skip
    if heating == "unknown":
        f.append(Finding("heating", "the heating system is not read", "asked", None,
                         "How is the home heated: underfloor heating, radiators or convector pits?", 0.3,
                         options=["underfloor", "radiators", "convector pits", "mixed", "not sure"], default="not sure",
                         kind="choice"))  # fmt: skip
    # structure (columns, beams, shafts) is kept even when doubted: leaving out a column is the worse error

    # light points: a wall light goes to what it serves (a mirror, a basin); a ceiling light stays where it is drawn
    # (it lights the table or the kitchen, it does not hang over it); one the reader is unsure of is asked, not built
    for p in rd.get("light_points") or []:
        if p.get("at") is None or p.get("held"):
            continue
        if p.get("sure") is False and not p.get("confirmed"):
            p["held"] = True
            kind = vocab.light_kind(p.get("kind", "")).replace("_", " ")
            where = f" in the {_name(p['room'])}" if p.get("room") in rooms else ""
            serves = f" over the {p['serves']}" if p.get("serves") and p.get("serves") != "room" else ""
            f.append(Finding("light_unsure", f"{kind}{where} read unsure: held", "held", tuple(p["at"]),
                             f"Is there a {kind}{serves}{where} at the marked spot?", 0.3, [str(p.get("id"))],
                             proposal={"list": "light_points", "item": dict(p)}, entry=p))  # fmt: skip
            continue
        if vocab.light_kind(p.get("kind", "")) != "wall_light":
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


def _facade_doors(
    f: list[Finding], rd: dict, indoor: dict[str, Polygon], walls: list[dict], live: list[dict], ppm: float
) -> None:
    """glass in the facade that may be a door, asked one panel at a time (yes or no), never as one choice among
    panels: several panels can be doors. A panel the reader marks `may_be_door` (an opening leaf or a step drawn on
    it) defaults to what it read, a window; a glass door it is unsure of defaults to a door. "a door" puts a glass
    door in the panel (the whole panel when it is at most 1.4 m wide, else a 1.0 m door at its middle, the rest
    staying glass); "a window" turns a door into full-height glass across its width."""
    m = lambda x: x * ppm
    for o in rd.get("windows") or []:
        if o.get("held") or not o.get("may_be_door") or o.get("a") is None or o.get("b") is None:
            continue
        a, b = np.array(o["a"][:2], float), np.array(o["b"][:2], float)
        L = float(np.linalg.norm(b - a))
        seg = LineString([o["a"][:2], o["b"][:2]])
        if m(0.5) > L or any(seg.distance(Point(d["at"][:2])) <= m(0.15) for d in live):
            continue  # too narrow for a door, or a door is already read in it
        mid = (a + b) / 2
        s1, s2 = _side_rooms(indoor, o["a"], o["b"], m(0.35))
        room = next((x for x in (s1, s2) if x != "outside"), str(o.get("room") or "outside"))
        whole = m(1.4) >= L
        door = {"at": [round(float(mid[0]), 1), round(float(mid[1]), 1)], "width_px": round(L if whole else m(1.0), 1),
                "kind": "glass door", "between": [room, "outside"], "swings_into": room}  # fmt: skip
        yes = ([{"op": "remove", "id": str(o.get("id"))}] if whole else []) + [
            {"op": "add", "list": "doors", "item": door}
        ]
        place = f" in the {_name(room)}" if room != "outside" else ""
        f.append(Finding("facade_door", f"glass panel {o.get('id')}{place} may be a door", "asked", tuple(mid),
                         f"Is the glass panel{place} (marked, {L / ppm:.1f} m wide) a door you can walk out through? "
                         "Answer for this panel only: other panels are asked on their own.", 0.75, [str(o.get("id"))],
                         options=["a door", "a window"], default="a window", kind="choice",
                         effects={"a door": yes, "a window": []}, why="a glass door in the facade, or fixed glass"))  # fmt: skip
    for o in live:
        kind = vocab.door_kind(o.get("kind", ""))
        if kind not in ("glass_door", "sliding_door") or o.get("sure") is not False or o.get("confirmed"):
            continue
        host = _host_wall(o, walls, m(0.15))
        w = float(o.get("width_px") or m(0.9))
        no: list[dict] = [{"op": "remove", "id": str(o.get("id"))}]
        if host is not None:
            ha, hb = np.array(host["a"][:2], float), np.array(host["b"][:2], float)
            u = (hb - ha) / (float(np.linalg.norm(hb - ha)) or 1.0)
            c = np.array(o["at"][:2], float)
            pa, pb = c - u * w / 2, c + u * w / 2
            no.append({"op": "add", "list": "windows", "item": {
                "a": [round(float(pa[0]), 1), round(float(pa[1]), 1)], "b": [round(float(pb[0]), 1), round(float(pb[1]), 1)],
                "glazing": "full_height"}})  # fmt: skip
        sides = [x for x in o.get("between") or [] if x in indoor]
        place = f" in the {_name(sides[0])}" if sides else ""
        f.append(Finding("facade_door", f"glass door {o.get('id')}{place} read unsure", "asked", tuple(o["at"]),
                         f"Is the glass panel{place} (marked, {w / ppm:.1f} m wide) a door you can walk out through? "
                         "Answer for this panel only: other panels are asked on their own.", 0.75, [str(o.get("id"))],
                         options=["a door", "a window"], default="a door", kind="choice",
                         effects={"a door": [], "a window": no}, why="a glass door in the facade, or fixed glass"))  # fmt: skip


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
