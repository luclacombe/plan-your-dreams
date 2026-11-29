"""Furniture edits from the brief: the answer format of the `designer` furniture card, how an edit is applied, and the
check that decides whether an answer is accepted.

A model returns edits (add, remove, move, describe), not a new layout, so each edit can be validated on its own and a
rejected answer can be sent back with the exact reasons.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import geom
from plan_your_dreams.design import layout
from plan_your_dreams.design.space import Space
from plan_your_dreams.design.validate import TUCK, furniture_errors, item_problems, wanted_errors

OPS = ("add", "remove", "move", "describe")


def furniture_kinds() -> list[str]:
    return list(spec.output_schema("furnish")["properties"]["items"]["items"]["properties"]["kind"]["enum"])


def edits_schema() -> dict[str, Any]:
    kind = {"enum": furniture_kinds()}
    xy = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    want = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"kind": kind, "room": {"type": "string"}},
            "required": ["kind"],
            "additionalProperties": False,
        },
    }
    return {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {"enum": list(OPS)},
                        "id": {"type": "string", "description": "the item to change; for add, a new id like piano_1"},
                        "kind": kind,
                        "room": {"type": "string"},
                        "at": xy,
                        "facing": {"type": "number"},
                        "size": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "z": {"type": "number"},
                        "desc": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["op", "id", "reason"],
                    "additionalProperties": False,
                },
            },
            "wanted": {**want, "description": "every furniture kind the brief explicitly asks for (code checks them)"},
            "unwanted": {**want, "description": "every furniture kind the brief explicitly rules out"},
            "notes": {"type": "string"},
        },
        "required": ["edits", "wanted", "unwanted"],
        "additionalProperties": False,
    }


STEP = 0.1  # m between the spots tried when an item has to be moved to a valid place
REACH = 1.2  # m an item may be moved from where the model put it
OFFSETS = sorted(
    (
        (i * STEP, j * STEP)
        for i in range(-12, 13)
        for j in range(-12, 13)
        if (i or j) and math.hypot(i * STEP, j * STEP) <= REACH + 1e-9
    ),
    key=lambda p: (math.hypot(*p), p),
)


def room_errors(space: Space, room: str, items: list[dict]) -> set[str]:
    return set(furniture_errors(space.plan, {"items": [i for i in items if i["room"] == room]}, space))


def settle(
    space: Space, items: list[dict], ids: list[str], allowed: set[str], prefer: list[tuple[float, float]]
) -> Any:
    """move the items `ids` (one group, shifted together) the least distance from where they are until their room has
    no error beyond `allowed`. Returns the shift used ((0, 0) when they were fine), or None when nothing within REACH
    works. `prefer` lists shifts to try before staying put (a chair follows its desk)."""
    group = [i for i in items if i["id"] in ids]
    if not group:
        return (0.0, 0.0)
    room = group[0]["room"]
    start = [list(g["box"]["at"]) for g in group]
    fixtures = [{**f, "layer": "shell"} for f in space.fixtures(room)]
    mates = fixtures + [i for i in items if i["room"] == room]

    def at(d: tuple[float, float]) -> None:
        for g, a in zip(group, start, strict=True):
            g["box"]["at"] = [layout.r3(a[0] + d[0]), layout.r3(a[1] + d[1])]

    def fine(d: tuple[float, float]) -> bool:
        at(d)
        if any(set(item_problems(space, g, mates)) - allowed for g in group):
            return False
        return not room_errors(space, room, items) - allowed

    for d in [*prefer, (0.0, 0.0), *OFFSETS]:
        if fine(d):
            return d
    at((0.0, 0.0))
    return None


def apply_edits(
    items: list[dict],
    edits: list[dict],
    space: Space,
    materials: dict[str, str],
    *,
    nudge: bool = True,
    keep_valid: bool = False,
) -> tuple[list[dict], list[str], list[str]]:
    """the items after the edits, the reasons an edit could not be applied, and notes on what was adjusted.

    nudge: an added or moved item that stands somewhere invalid is moved to the nearest valid spot (the model's
    coordinates are rarely exact); one that cannot be placed stays and the validators report it.
    keep_valid: apply the edits one by one and drop each one that cannot be applied or leaves a new error (salvage)."""
    out = copy.deepcopy(items)
    errs: list[str] = []
    notes: list[str] = []
    fixture_ids = {f["id"] for f in space.plan["fixtures"]}
    shifts: dict[str, tuple[float, float]] = {}  # items added or moved in this answer, and how far they were moved
    for n, e in enumerate(edits, 1):
        op, id_ = e["op"], e["id"]
        label = f"edit {n} ({op} {id_})"
        snapshot = copy.deepcopy(out)
        errs_before = len(errs)
        cur = next((i for i in out if i["id"] == id_), None)
        if op == "add":
            if cur or id_ in fixture_ids:
                errs.append(f"{label}: id {id_!r} is already taken; choose a new id")
                continue
            if bad := spec.id_errors(id_):  # furnish.json would be refused later, and the answer is cached by then
                errs.append(f"{label}: {id_!r} is not a valid id ({bad[0]}); use lowercase letters, digits, _ or -")
                continue
            if not (e.get("kind") and e.get("room") and e.get("at") is not None):
                errs.append(f"{label}: an add needs kind, room and at (and facing, size if they matter)")
                continue
            if e["room"] not in space.rooms:
                errs.append(f"{label}: unknown room {e['room']!r}; rooms are {', '.join(space.rooms)}")
                continue
            size = e.get("size") or geom.kind_info(e["kind"])["size"]
            box = layout.make_box(tuple(e["at"]), size, e.get("facing", 0.0), e.get("z", 0.0))
            item = {
                "id": id_,
                "kind": e["kind"],
                "room": e["room"],
                "box": box,
                "layer": "brief",
                "reason": e["reason"],
            }
            item["desc"] = e.get("desc") or layout.describe(item, materials)
            allowed = room_errors(space, e["room"], out)
            out.append(item)
            moved = [id_]
        elif cur is None:
            why = "it is part of the plan and cannot be changed" if id_ in fixture_ids else "no such furniture item"
            errs.append(f"{label}: {why}")
            continue
        elif op == "remove":
            out.remove(cur)
            continue
        elif op == "move":
            if e.get("at") is None and e.get("facing") is None and e.get("room") is None:
                errs.append(f"{label}: a move needs at, facing or room")
                continue
            if e.get("room") and e["room"] not in space.rooms:
                errs.append(f"{label}: unknown room {e['room']!r}")
                continue
            room_before = e.get("room") or cur["room"]
            allowed = room_errors(space, cur["room"], out) | room_errors(space, room_before, out)
            if e.get("room"):
                cur["room"] = e["room"]
            if e.get("at") is not None:
                cur["box"]["at"] = [layout.r3(v) for v in e["at"]]
            if e.get("facing") is not None:
                cur["box"]["facing"] = layout.r3(layout.norm_deg(e["facing"]))
            cur["layer"] = "brief"
            cur["reason"] = e["reason"]
            moved = [id_]
        else:  # describe
            if not (e.get("desc") or "").strip():
                errs.append(f"{label}: a describe needs desc")
                continue
            cur["desc"] = e["desc"]
            cur["x_described"] = "brief"
            continue

        kind = next(i for i in out if i["id"] == id_)["kind"]
        here = next(i for i in out if i["id"] == id_)["box"]["at"]
        prefer = [  # a chair next to a desk the answer already shifted follows it
            shifts[o["id"]]
            for o in out
            if o["id"] in shifts and kind in TUCK and o["kind"] in TUCK[kind] and math.dist(o["box"]["at"], here) < 1.5
        ]
        stuck = False
        if nudge or keep_valid:
            d = settle(space, out, moved, allowed, prefer)
            if d is None:
                stuck = True
            elif d != (0.0, 0.0):
                shifts[id_] = d
                notes.append(f"{label}: moved {math.hypot(*d):.1f} m to the nearest valid spot")
        if stuck and keep_valid:
            out = snapshot
            del errs[errs_before:]
            notes.append(f"{label}: dropped, there is no valid place for it near where it was put")
    if keep_valid:
        notes += [f"{e}: dropped" for e in errs]
        errs = []
    return out, errs, notes


def provide(space: Space, items: list[dict], kind: str, room: str, materials: dict[str, str]) -> list[dict] | None:
    """items for a kind the brief asks for, placed by the rule-based engine in a room that has none: a desk (with its
    chair) or one item of the kind on a free wall. None when nothing fits."""
    p = layout.RoomPlacer(space, room)
    p.items = [i for i in items if i["room"] == room]
    n = len(p.items)
    if kind == "desk":
        ok = layout.desk_with_chair(p, "the brief asks for a desk")
    else:
        size = layout.size_of(kind)
        ok = p.place(kind, kind, p.wall_cands(size), "the brief asks for it") is not None
    if not ok:
        return None
    new = p.items[n:]
    for it in new:
        it["layer"] = "brief"
        it["desc"] = layout.describe(it, materials)
    return new


class FurnitureCheck:
    """check(card, answer) for furniture cards: edits apply (nudged to valid spots), no new validator error, wanted and
    unwanted kinds hold. Remembers the last answer it saw, for salvage when the card ends up failing."""

    def __init__(self, space: Space, base: list[dict], materials: dict[str, str]):
        self.space, self.base, self.materials = space, base, materials
        self.before = set(furniture_errors(space.plan, {"items": base}, space))
        self.last: Any = None

    def __call__(self, card: dict, answer: Any) -> list[str]:
        self.last = answer
        items, errs, _ = apply_edits(self.base, answer["edits"], self.space, self.materials)
        if errs:
            return errs
        errs += sorted(set(furniture_errors(self.space.plan, {"items": items}, self.space)) - self.before)
        errs += wanted_errors(items, answer["wanted"], answer["unwanted"])
        for w in answer["wanted"] + answer["unwanted"]:
            if w.get("room") and w["room"] not in self.space.rooms:
                errs.append(f"unknown room {w['room']!r} in wanted/unwanted")
        return errs

    def salvage(self) -> tuple[list[dict], list[str]] | None:
        """the last answer's edits that can stand on their own (each nudged or dropped), or None without an answer."""
        if not self.last:
            return None
        items, _, notes = apply_edits(self.base, self.last["edits"], self.space, self.materials, keep_valid=True)
        for w in self.last["wanted"]:  # a kind the brief asks for that did not survive: let the engine place it
            if w.get("room") in self.space.rooms and wanted_errors(items, [w], []):
                new = provide(self.space, items, w["kind"], w["room"], self.materials)
                if new:
                    items += new
                    notes.append(f"placed the {w['kind']} for {w['room']} with the rule-based layout")
        notes += [f"validator: {e}" for e in wanted_errors(items, self.last["wanted"], self.last["unwanted"])]
        return items, notes


def make_check(space: Space, base: list[dict], materials: dict[str, str]) -> FurnitureCheck:
    return FurnitureCheck(space, base, materials)
