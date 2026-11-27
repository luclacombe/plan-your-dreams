"""Furniture edits from the brief: the answer format of the `designer` furniture card, how an edit is applied, and the
check that decides whether an answer is accepted.

A model returns edits (add, remove, move, describe), not a new layout, so each edit can be validated on its own and a
rejected answer can be sent back with the exact reasons.
"""

from __future__ import annotations

import copy
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import geom
from plan_your_dreams.design import layout
from plan_your_dreams.design.space import Space
from plan_your_dreams.design.validate import furniture_errors, wanted_errors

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


def apply_edits(
    items: list[dict], edits: list[dict], space: Space, materials: dict[str, str]
) -> tuple[list[dict], list[str]]:
    """the items after the edits, and the reasons any edit could not be applied."""
    out = copy.deepcopy(items)
    errs: list[str] = []
    fixture_ids = {f["id"] for f in space.plan["fixtures"]}
    for n, e in enumerate(edits, 1):
        op, id_ = e["op"], e["id"]
        label = f"edit {n} ({op} {id_})"
        cur = next((i for i in out if i["id"] == id_), None)
        if op == "add":
            if cur or id_ in fixture_ids:
                errs.append(f"{label}: id {id_!r} is already taken; choose a new id")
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
            out.append(item)
        elif cur is None:
            why = "it is part of the plan and cannot be changed" if id_ in fixture_ids else "no such furniture item"
            errs.append(f"{label}: {why}")
        elif op == "remove":
            out.remove(cur)
        elif op == "move":
            if e.get("at") is None and e.get("facing") is None and e.get("room") is None:
                errs.append(f"{label}: a move needs at, facing or room")
                continue
            if e.get("room"):
                if e["room"] not in space.rooms:
                    errs.append(f"{label}: unknown room {e['room']!r}")
                    continue
                cur["room"] = e["room"]
            if e.get("at") is not None:
                cur["box"]["at"] = [layout.r3(v) for v in e["at"]]
            if e.get("facing") is not None:
                cur["box"]["facing"] = layout.r3(layout.norm_deg(e["facing"]))
            cur["layer"] = "brief"
            cur["reason"] = e["reason"]
        elif op == "describe":
            if not (e.get("desc") or "").strip():
                errs.append(f"{label}: a describe needs desc")
                continue
            cur["desc"] = e["desc"]
            cur["x_described"] = "brief"
    return out, errs


def make_check(space: Space, base: list[dict], materials: dict[str, str]) -> Any:
    """check(card, answer) for furniture cards: edits apply, no new validator error, wanted and unwanted kinds hold."""
    before = set(furniture_errors(space.plan, {"items": base}, space))

    def check(card: dict, answer: Any) -> list[str]:
        items, errs = apply_edits(base, answer["edits"], space, materials)
        if errs:
            return errs
        errs += sorted(set(furniture_errors(space.plan, {"items": items}, space)) - before)
        errs += wanted_errors(items, answer["wanted"], answer["unwanted"])
        for w in answer["wanted"] + answer["unwanted"]:
            if w.get("room") and w["room"] not in space.rooms:
                errs.append(f"unknown room {w['room']!r} in wanted/unwanted")
        return errs

    return check
