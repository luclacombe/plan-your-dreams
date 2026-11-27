"""Cross-file checks catch the mistakes a model (or a person) makes when writing specs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from plan_your_dreams.spec import checks

PASSES = Path(__file__).resolve().parent / "fixtures" / "passes-minimal" / "synthetic_living"


def _o(plan: dict, oid: str) -> dict:
    return next(o for o in plan["openings"] if o["id"] == oid)


def _has(errs: list[str], *words: str) -> bool:
    return any(all(w in e for w in words) for e in errs)


def test_duplicate_ids(sample: dict) -> None:
    plan = sample["plan"]
    plan["walls"].append(copy.deepcopy(plan["walls"][0]))
    assert _has(checks.plan_errors(plan), "w_south")


def test_opening_past_its_wall(sample: dict) -> None:
    plan = sample["plan"]
    _o(plan, "win_living_w")["at"] = 0.5
    assert _has(checks.plan_errors(plan), "win_living_w")


def test_opening_through_a_junction(sample: dict) -> None:
    plan = sample["plan"]
    _o(plan, "d_living")["at"] = 3.6  # w_bath_e meets w_living_n at x = 3.6
    assert _has(checks.plan_errors(plan), "d_living")


def test_door_swing_into_a_room_it_does_not_join(sample: dict) -> None:
    plan = sample["plan"]
    _o(plan, "d_living")["door"]["swing"] = "bedroom"
    assert _has(checks.plan_errors(plan), "d_living")


def test_overlapping_rooms(sample: dict) -> None:
    plan = sample["plan"]
    plan["rooms"].append({**copy.deepcopy(plan["rooms"][0]), "id": "living_copy"})
    assert _has(checks.plan_errors(plan), "overlap")


def test_illegal_part(sample: dict) -> None:
    plan = sample["plan"]
    tall = next(f for f in plan["fixtures"] if f["kind"] == "tall_unit")
    tall["parts"]["dishwasher"] = "a dishwasher"
    assert _has(checks.plan_errors(plan), "dishwasher")


def test_camera_outside_its_room(sample: dict) -> None:
    plan, shots = sample["plan"], sample["shots"]
    shots["shots"][0]["at"] = [20.0, 20.0]
    assert _has(checks.shots_errors(plan, shots), shots["shots"][0]["id"])


def test_camera_next_to_an_open_leaf(sample: dict) -> None:
    plan, shots = sample["plan"], sample["shots"]
    hall = next(s for s in shots["shots"] if s["room"] == "hall")
    hall["at"] = [3.9, 4.9]  # beside d_living's leaf, opened 90 into the hall
    hall["doors"] = {"d_living": 90}
    assert _has(checks.shots_errors(plan, shots), "d_living")


def test_unknown_door_in_shot(sample: dict) -> None:
    plan, shots = sample["plan"], sample["shots"]
    shots["shots"][0]["doors"] = {"d_nowhere": 90}
    assert _has(checks.shots_errors(plan, shots), "d_nowhere")


def test_furniture_outside_its_room(sample: dict) -> None:
    plan, furnish = sample["plan"], sample["furnish"]
    furnish["items"][0]["box"]["at"] = [30.0, 30.0]
    assert checks.furnish_errors(plan, furnish)


def test_objects_identity_and_wall_tags() -> None:
    doc = json.loads((PASSES / "objects.json").read_text(encoding="utf-8"))
    seg = next(o for o in doc["objects"] if o["part"] == "seg")
    twin = {**copy.deepcopy(seg), "key": 999, "color": [1, 2, 3]}
    doc["objects"].append(twin)
    assert _has(checks.objects_errors(doc), "identity")
    doc["objects"].pop()
    seg["side"] = None
    assert _has(checks.objects_errors(doc), seg["name"])
