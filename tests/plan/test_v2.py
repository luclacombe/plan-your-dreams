"""Reader v2's code steps on a small drawn plan (no model): register and measure, checks, questions, verify's
plumbing, and the real-plan scoring."""

from __future__ import annotations

import copy
from typing import Any

import cv2
import numpy as np
import pytest

from plan_your_dreams import spec
from plan_your_dreams.plan import realscore as RS
from plan_your_dreams.plan import vocab
from plan_your_dreams.plan.v2 import checks as K
from plan_your_dreams.plan.v2 import pipeline as P
from plan_your_dreams.plan.v2 import verify as VF
from plan_your_dreams.spec import checks

PPM = 100.0  # px per metre of the drawing below


def drawing() -> np.ndarray:
    """two rooms side by side: 6 x 4 m outside centres, 20 px outer walls, a 10 px wall between with a 0.9 m door,
    a 1 m window in the top wall and a 0.9 m front door in the bottom wall."""
    g = np.full((600, 800), 255, np.uint8)
    cv2.rectangle(g, (90, 90), (710, 510), 0, -1)
    cv2.rectangle(g, (110, 110), (690, 490), 255, -1)
    cv2.rectangle(g, (395, 110), (405, 490), 0, -1)
    cv2.rectangle(g, (395, 250), (405, 340), 255, -1)  # door gap
    cv2.rectangle(g, (200, 90), (300, 110), 255, -1)  # window: two thin lines in the gap
    cv2.line(g, (200, 97), (300, 97), 0, 1)
    cv2.line(g, (200, 103), (300, 103), 0, 1)
    cv2.rectangle(g, (505, 490), (595, 510), 255, -1)  # front door gap
    return g


def reading() -> dict[str, Any]:
    """what a model might return: walls a few px off and too thin, the middle wall split at its door, a slight tilt."""
    return {
        "scale": {"px_per_m": 97.0},
        "walls": [
            {"a": [104, 96], "b": [704, 98], "thickness_px": 14, "type": "exterior"},
            {"a": [704, 98], "b": [704, 498], "thickness_px": 14, "type": "exterior"},
            {"a": [704, 498], "b": [104, 498], "thickness_px": 14, "type": "exterior"},
            {"a": [104, 498], "b": [104, 96], "thickness_px": 14, "type": "exterior"},
            {"a": [404, 104], "b": [404, 250], "thickness_px": 8, "type": "interior"},
            {"a": [404, 340], "b": [404, 494], "thickness_px": 8, "type": "interior"},
        ],
        "doors": [
            {"at": [404, 292], "width_px": 80, "between": ["room_a", "room_b"], "kind": "hinged"},
            {"at": [548, 500], "width_px": 85, "between": ["room_b", "outside"], "kind": "front door"},
        ],
        "windows": [{"a": [205, 97], "b": [295, 97], "room": "room_a"}],
        "rooms": [
            {"id": "room_a", "type": "bedroom", "polygon": [[112, 112], [396, 112], [396, 488], [112, 488]]},
            {"id": "room_b", "type": "living room", "polygon": [[406, 112], [688, 112], [688, 488], [406, 488]]},
        ],
        "storey": {"heating": "unknown"},
        "questions": [{"q": "Is the window in room_a fixed or opening?", "at": [250, 100]}],
    }


def test_vocab_maps_free_text_to_kinds() -> None:
    assert vocab.room_kind("Living room") == "living"
    assert vocab.room_kind("", "a1_9_wc_khh") in ("toilet", "bathroom")
    assert vocab.fixture_kind("WC") == "toilet" and vocab.fixture_kind("wash basin") == "basin"
    assert vocab.door_kind("front door") == "front_door" and vocab.door_kind("sliding door") == "sliding_door"


def test_register_snaps_walls_to_the_ink_and_squares_them() -> None:
    gray = drawing()
    steps, ppm, scale, _, _ = P.measure(reading(), gray)
    walls = steps["walls"]["walls"]
    top = min(walls, key=lambda w: (w["a"][1] + w["b"][1]) / 2)
    assert abs(top["a"][1] - 100) <= 2 and abs(top["b"][1] - 100) <= 2  # onto the band, and level
    assert 17 <= top["thickness_px"] <= 23
    middle = [w for w in walls if abs(w["a"][0] - 400) < 8 and abs(w["b"][0] - 400) < 8]
    assert len(middle) == 1, "the wall split at its door is one wall again"
    door = next(o for o in steps["openings"]["doors"] if o["kind"] == "hinged")
    assert door["snapped"] and abs(door["width_px"] - 90) <= 4 and abs(door["at"][1] - 295) <= 3
    assert scale["method"] == "model" and ppm == 97.0


def test_printed_dimensions_set_the_scale() -> None:
    gray = drawing()
    text = [{"text": "6000", "x": 400, "y": 60}, {"text": "4000", "x": 760, "y": 300}]
    _, ppm, scale, _, _ = P.measure(reading(), gray, text)
    assert scale["method"] == "dimensions" and abs(ppm / PPM - 1) < 0.01


def test_the_plan_is_valid_and_carries_questions() -> None:
    res = P.run_code(reading(), drawing())
    spec.validate(res.plan, "plan")
    assert checks.plan_errors(res.plan) == []
    kinds = sorted(o["kind"] for o in res.plan["openings"])
    assert kinds == ["door", "front_door", "window"]
    qs = res.plan["questions"]
    assert [q["id"] for q in qs] == [f"q{i + 1}" for i in range(len(qs))]
    assert [q["impact"] for q in qs] == sorted((q["impact"] for q in qs), reverse=True)
    assert {"reader", "check"} <= {q["source"] for q in qs}  # the reader's question and the heating question


def test_checks_hold_what_cannot_be_a_home() -> None:
    rd = copy.deepcopy(reading())
    rd["doors"].append({"at": [250, 498], "width_px": 30, "between": ["room_a", "outside"], "kind": "front door"})
    rd["walls"].append({"a": [120, 200], "b": [390, 200], "thickness_px": 4, "type": "interior"})  # a line in room_a
    found = K.check(rd, PPM)
    rules = {f.rule for f in found}
    assert {"door_width", "thin_wall", "heating"} <= rules
    built = K.apply(rd)
    assert len(built["doors"]) == 2 and len(built["walls"]) == len(reading()["walls"])


def test_scoring_a_plan_against_itself_is_perfect() -> None:
    res = P.run_code(reading(), drawing())
    px = RS.from_plan(res.plan, (800, 600))
    px["px_per_m"] = res.px_per_m
    s = RS.score(px, px, RS.ALL)
    assert s["wall_precision"] == 1.0 and s["wall_recall"] == 1.0
    assert s["room_iou"] == 1.0 and s["door_recall"] == 1.0 and s["invented_windows"] == 0
    assert s["room_iou_merged"] >= s["room_iou"]
    summary = RS.summarize({"a": s})
    assert summary["gate"]["wall_precision"]["pass"] is True


def test_room_iou_merged_forgives_a_split_nobody_drew() -> None:
    truth = RS.empty(PPM, (800, 600))
    truth["rooms"] = [
        {"id": "a", "kind": "living", "polygon": [(0, 0), (200, 0), (200, 100), (0, 100)], "outdoor": False},
        {"id": "b", "kind": "kitchen", "polygon": [(200, 0), (300, 0), (300, 100), (200, 100)], "outdoor": False},
    ]
    pred = RS.empty(PPM, (800, 600))
    pred["rooms"] = [
        {"id": "x", "kind": "living", "polygon": [(0, 0), (300, 0), (300, 100), (0, 100)], "outdoor": False}
    ]
    s = RS.score(pred, truth, ["rooms"])
    assert s["room_iou"] < 0.7 and s["room_iou_merged"] == 1.0


def test_verify_applies_the_reread_and_redraws(monkeypatch: pytest.MonkeyPatch) -> None:
    rd = reading()
    img = VF.redraw(rd, (800, 600))
    assert img.shape == (600, 800, 3) and (img == 0).any()
    view = VF.RD.View((0, 0, 800, 600), 1.0)
    items, ids = VF._local(rd, (380, 90, 430, 520))
    assert any(x["kind"] == "wall" for x in items)
    wid = next(k for k, (name, _) in ids.items() if name == "walls")
    fixes = [
        {"diff": 1, "verdict": "real", "remove": [wid], "add": {"columns": [[300, 300, 320, 320]]}},
        {"diff": 2, "verdict": "unsure", "question": "Is there a step here?"},
        {"diff": 3, "verdict": "not_real"},
    ]
    crops = [({"at": [400, 200]}, view, ids), ({"at": [500, 300]}, view, {}), ({"at": [1, 1]}, view, {})]
    out, unsure, n = VF.apply_fixes(rd, fixes, crops)
    assert n == 2 and len(out["walls"]) == len(rd["walls"]) - 1 and out["columns"] == [[300.0, 300.0, 320.0, 320.0]]
    assert unsure == [{"text": "Is there a step here?", "at": [500, 300]}]
