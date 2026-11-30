"""Reader v2's code steps on a small drawn plan (no model): register and measure, checks, questions, verify's
plumbing, and the real-plan scoring."""

from __future__ import annotations

import copy
import itertools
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
    assert len({q["id"] for q in qs}) == len(qs)
    again = P.run_code(reading(), drawing()).plan
    assert [q["id"] for q in again["questions"]] == [q["id"] for q in qs]  # ids are stable: answers find them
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
    # verify proposes, it does not delete: the wall the reader saw stays, its removal is a question
    assert n == 1 and len(out["walls"]) == len(rd["walls"]) and out["columns"] == [[300.0, 300.0, 320.0, 320.0]]
    assert unsure[1] == {"text": "Is there a step here?", "at": [500, 300]}
    assert unsure[0]["proposal"]["action"] == "remove" and unsure[0]["proposal"]["list"] == "walls"
    # a removal with an addition of the same kind nearby is a move, and is made
    w = rd["walls"][ids[wid][1]]
    shifted = {"a": [w["a"][0] + 6, w["a"][1]], "b": [w["b"][0] + 6, w["b"][1]], "thickness_px": 8}
    moved = [{"diff": 1, "verdict": "real", "remove": [wid], "add": {"walls": [shifted]}}]
    out, unsure, n = VF.apply_fixes(rd, moved, crops)
    assert n == 2 and not unsure and len(out["walls"]) == len(rd["walls"])
    assert out["walls"][-1]["a"][0] == w["a"][0] + 6


def test_the_plan_stage_runs_reader_v2_by_default(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from plan_your_dreams.core import stages
    from plan_your_dreams.core.runfolder import new_run

    img = tmp_path / "plan.png"
    cv2.imwrite(str(img), drawing())
    run = new_run(tmp_path / "run", plan=str(img))

    def fake_read_plan(run, page_rel, work, **kw):  # the model read replaced by a fixed reading
        assert kw.get("text_items") is None  # an image has no text layer
        return P.run_code(reading(), drawing(), source={"file": page_rel, "page": 1}, answers=kw.get("answers"))

    monkeypatch.setattr(P, "read_plan", fake_read_plan)
    assert stages.run_stage(run, "plan") == "ran"  # reader v2 is the default
    plan = spec.load(run.path("plan.json"), "plan")
    assert plan["questions"] and run.path("work", "plan", "overlay.png").exists()
    assert run.path("work", "plan", "check.html").exists() and run.path("work", "plan", "check.png").exists()
    assert "Open questions" in run.path("work", "plan", "report.md").read_text()
    assert stages.run_stage(run, "plan") == "up to date"
    # answering reruns the stage (the answers file is an input) and the answered question leaves the list
    run.path("plan_answers.json").write_text('{"answers": {"heating": "radiators"}}')
    assert stages.run_stage(run, "plan") == "ran"
    plan = spec.load(run.path("plan.json"), "plan")
    assert plan["storey"]["heating"] == "radiators" and "heating" not in {q["id"] for q in plan["questions"]}


def _pdf_with_text(path, text: str, x: float, y: float) -> None:
    """a one-page 200 x 100 pt PDF with `text` at (x, y) in PDF points (origin bottom left)."""
    content = f"BT /F1 12 Tf {x} {y} Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(out)


def test_the_pdf_text_layer_comes_in_page_pixels(tmp_path) -> None:
    from plan_your_dreams.plan import vision as V
    from plan_your_dreams.plan.v2 import read as RD

    pdf = tmp_path / "sheet.pdf"
    _pdf_with_text(pdf, "6000", 50, 40)
    items = RD.text_layer(pdf)
    gray = V.load_page(pdf)
    assert items and items[0]["text"] == "6000"
    k = gray.shape[1] / 200  # px per pt of the rasterised page
    assert 50 * k < items[0]["x"] < 90 * k and abs(items[0]["y"] - (100 - 44) * k) < 8 * k
    assert RD.text_layer(tmp_path / "plan.png") is None


def test_answers_build_held_entries_set_the_scale_and_leave_the_list() -> None:
    from plan_your_dreams.plan.v2 import questions as Q

    rd = copy.deepcopy(reading())
    rd["walls"].append({"a": [120, 200], "b": [390, 200], "thickness_px": 4, "type": "interior"})  # a thin line
    res = P.run_code(rd, drawing())
    thin = next(q for q in res.plan["questions"] if "only a line on the floor" in q["text"])
    scale_q = next(q for q in res.plan["questions"] if q["id"] == "scale")
    assert scale_q["default"] == pytest.approx(0.93, abs=0.03)  # the model's estimate of the front door's width
    n_walls = len(res.plan["walls"])
    ans = {thin["id"]: "a wall", "scale": 0.9, "heating": "underfloor"}
    res2 = P.run_code(rd, drawing(), answers=ans)
    assert len(res2.plan["walls"]) == n_walls + 1  # the confirmed wall is built
    assert res2.plan["storey"]["heating"] == "underfloor"
    door_px = next(o for o in res2.measured["doors"] if "front" in o["kind"])["width_px"]
    assert res2.plan["source"]["px_per_m"] == pytest.approx(door_px / 0.9, rel=1e-3)
    left = {q["id"] for q in res2.plan["questions"]}
    assert not {thin["id"], "scale", "heating"} & left
    assert {r["id"] for r in res2.plan["x_answers"]} == set(ans)
    assert Q.qid("check", "x", (100, 100)) == Q.qid("check", "x", (104, 96))  # ids survive small moves


def test_a_removal_verify_proposes_waits_for_the_user() -> None:
    from plan_your_dreams.plan.v2 import questions as Q

    res = P.run_code(reading(), drawing())
    cur = res.measured
    wall = max(cur["walls"], key=lambda w: abs(w["a"][0] - w["b"][0]))  # a long horizontal wall
    diffs = [{"text": "The checker thinks this wall is not in the drawing: remove it?",
              "at": [(wall["a"][0] + wall["b"][0]) / 2, (wall["a"][1] + wall["b"][1]) / 2],
              "proposal": {"action": "remove", "list": "walls", "item": copy.deepcopy(wall)}}]  # fmt: skip
    plan, *_ = P.finish(cur, res.px_per_m, diffs, scale=res.scale)
    q = next(q for q in plan["questions"] if q["source"] == "verify")
    assert q["default"] == "keep it" and len(plan["walls"]) == len(res.plan["walls"])
    assert q["id"] == Q.qid("verify", vocab.words(diffs[0]["text"])[:40], diffs[0]["at"])
    plan2, *_ = P.finish(cur, res.px_per_m, diffs, scale=res.scale, answers={q["id"]: "remove it"})
    assert len(plan2["walls"]) == len(res.plan["walls"]) - 1


def test_the_check_page_shows_both_pictures_counts_and_questions(tmp_path) -> None:
    from plan_your_dreams.plan.v2 import confirm

    res = P.run_code(reading(), drawing())
    c = confirm.counts(res.plan)
    assert c["spaces"] == 2 and c["doors"] == 2 and c["windows"] == 1
    png, page = confirm.write(res.plan, drawing(), tmp_path, "test")
    im = cv2.imread(str(png))
    assert im.shape[1] > 2 * im.shape[0] * 0.9  # two pictures side by side
    text = page.read_text()
    assert "check.png" in text and res.plan["questions"][0]["id"] in text and "plan_answers.json" in text
    assert "open question" in confirm.summary(res.plan)


def _box_plan() -> dict:
    """a 4 x 3 m room (inside faces) with 0.2 m walls on the centrelines around it, in metres."""
    t = 0.2
    pts = [(0, 0), (4 + t, 0), (4 + t, 3 + t), (0, 3 + t)]
    walls = [
        {"id": f"w{i + 1}", "a": list(pts[i]), "b": list(pts[(i + 1) % 4]), "thickness": t, "kind": "exterior"}
        for i in range(4)
    ]
    room = {"id": "kitchen", "kind": "kitchen", "polygon": [[0.1, 0.1], [4.1, 0.1], [4.1, 3.1], [0.1, 3.1]]}
    return {"walls": walls, "rooms": [room], "openings": [], "fixtures": []}


def test_an_l_shaped_kitchen_read_as_one_box_becomes_two_runs() -> None:
    from plan_your_dreams.plan.v2 import build as B

    plan = _box_plan()
    runs = B._kitchen_runs(plan, (0.1, 1.1, 2.6, 3.1))  # the corner top left, 2.5 x 2.0 m: an L's bounding box
    assert len(runs) == 2
    area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in runs)
    assert area < 0.5 * 2.5 * 2.0  # not the solid block
    assert all(min(r[2] - r[0], r[3] - r[1]) == pytest.approx(B.KITCHEN_DEPTH) for r in runs)
    assert B._kitchen_runs(plan, (1.5, 1.2, 2.7, 2.2)) == [(1.5, 1.2, 2.7, 2.2)]  # an island stays as read
    assert B._kitchen_runs(plan, (0.1, 2.5, 2.5, 3.1)) == [(0.1, 2.5, 2.5, 3.1)]  # already a run


def test_a_fixture_drawn_across_the_wall_line_is_kept_inside_its_room() -> None:
    from plan_your_dreams.plan.v2 import build as B

    plan = _box_plan()
    clipped = B._clip_to_room(plan, (3.6, 1.0, 4.4, 1.6))  # pokes 0.3 m into the right wall
    assert clipped is not None and clipped[2] <= 4.11 and clipped[0] == pytest.approx(3.6, abs=0.05)
    assert B._clip_to_room(plan, (4.0, 1.0, 5.0, 1.6)) is None  # mostly outside: not this room's


def test_a_wall_light_over_the_mirror_goes_to_the_wall_behind_the_basin() -> None:
    from plan_your_dreams.plan.v2 import build as B

    plan = _box_plan()
    plan["fixtures"] = [
        {
            "id": "f1",
            "kind": "basin",
            "room": "kitchen",
            "box": {"at": [2.0, 0.33], "size": [0.6, 0.45, 0.85], "facing": 90.0},
        }
    ]
    pt = {"id": "p1", "kind": "wall_light", "at": [2.6, 0.9], "room": "kitchen", "serves": "mirror"}
    B._at_host(plan, pt)
    assert pt["at"] == pytest.approx([2.0, 0.155], abs=0.01) and pt["height"] == B.WALL_LIGHT_OVER


def test_a_door_no_wall_reaches_waits_for_the_user_then_gets_a_wall() -> None:
    rd = copy.deepcopy(reading())
    # a door read 0.7 m outside the right wall, where no wall stands
    rd["doors"].append({"at": [770, 300], "width_px": 80, "between": ["room_b", "outside"], "kind": "hinged"})
    res = P.run_code(rd, drawing())
    q = next(q for q in res.plan["questions"] if "No wall was found" in q["text"])
    assert q["default"] == "no"
    n_doors, n_walls = len(res.plan["openings"]), len(res.plan["walls"])
    res2 = P.run_code(rd, drawing(), answers={q["id"]: "yes"})
    assert len(res2.plan["openings"]) == n_doors + 1 and len(res2.plan["walls"]) == n_walls + 1  # its own wall
    assert checks.plan_errors(res2.plan) == []
    # a door standing in the gap of a wall split at it is hosted: no question
    assert not [q for q in P.run_code(reading(), drawing()).plan["questions"] if "No wall was found" in q["text"]]


def test_a_window_read_across_a_door_gives_way_to_it() -> None:
    from plan_your_dreams.plan.v2 import build as B

    plan = {"openings": [
        {"id": "o1", "kind": "window", "wall": "w1", "at": 2.0, "width": 3.0},
        {"id": "o2", "kind": "glass_door", "wall": "w1", "at": 2.0, "width": 0.9},
        {"id": "o3", "kind": "window", "wall": "w2", "at": 1.0, "width": 1.0},
    ]}  # fmt: skip
    B._trim_windows(plan)
    spans = sorted((o["at"] - o["width"] / 2, o["at"] + o["width"] / 2) for o in plan["openings"] if o["wall"] == "w1")
    assert len(spans) == 3 and all(b <= c for (_, b), (c, _) in itertools.pairwise(spans))
    assert any(o["id"] == "o3" for o in plan["openings"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "inf", "nan", 0, "0 m", -1.2, "-3", {"length_m": 0}])
def test_a_scale_answer_that_cannot_be_a_length_is_a_clear_error(bad) -> None:
    from plan_your_dreams.plan.v2 import answers as A

    measure = {"what": "How wide is the front door", "px": 90.0, "at": [10.0, 10.0]}
    with pytest.raises(ValueError, match=r"plan_answers\.json: the scale length"):
        A.scale_from(bad, measure, {})
    with pytest.raises(ValueError, match=r"plan_answers\.json"):
        P.run_code(copy.deepcopy(reading()), drawing(), answers={"scale": bad})  # the stage stops, no NaN scale


@pytest.mark.parametrize("bad", ["lots", None, "", 0, -4, float("nan"), float("inf"), "12 m2 maybe"])
def test_a_room_area_answer_must_be_a_positive_number(bad) -> None:
    from plan_your_dreams.plan.v2 import answers as A

    rd = {"rooms": [{"id": "living", "polygon": [[0, 0], [100, 0], [100, 80], [0, 80]]}]}
    with pytest.raises(ValueError, match="area_m2"):
        A.scale_from({"room": "living", "area_m2": bad}, None, rd)


def test_good_scale_answers_still_work_and_odd_text_is_just_not_applied() -> None:
    from plan_your_dreams.plan.v2 import answers as A

    rd = {"rooms": [{"id": "living", "polygon": [[0, 0], [100, 0], [100, 80], [0, 80]]}]}
    measure = {"px": 90.0}
    assert A.scale_from("0.9", measure, rd) == pytest.approx(100.0)
    assert A.scale_from("900 mm", measure, rd) == pytest.approx(100.0)
    assert A.scale_from({"length_m": 0.9}, measure, rd) == pytest.approx(100.0)
    assert A.scale_from({"room": "living", "area_m2": 0.8}, None, rd) == pytest.approx(100.0)
    assert A.scale_from("about the width of a door", measure, rd) is None  # not a number: left for the host agent
    assert A.scale_from(0.9, None, rd) is None  # nothing to measure against
    assert A.scale_from({"room": "nowhere", "area_m2": 8}, None, rd) is None
