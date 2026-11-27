"""The geometry half of plan reading, free: sheets drawn at test time, text taken from their truth files."""

from __future__ import annotations

import json

import numpy as np
import pytest

from plan_your_dreams import spec
from plan_your_dreams.plan import evals as E
from plan_your_dreams.plan import pipeline as P
from plan_your_dreams.plan import read as R
from plan_your_dreams.plan import report
from plan_your_dreams.plan import scale as scl
from plan_your_dreams.plan import score as S
from plan_your_dreams.plan import vision as V
from plan_your_dreams.plan.vision import Seg
from plan_your_dreams.spec import checks


def _read(png, truth):
    return P.read_plan_offline(V.load_page(png), R.region_from_truth(truth), R.text_from_truth(truth))


def test_truth_affine_puts_walls_on_ink(sheets):
    png, truth = sheets["solid"]
    gray = V.load_page(png)
    m = np.array(truth["affine"])
    for w in truth["plan"]["walls"]:
        if w["kind"] == "railing":
            continue
        pts = [np.array(w["a"]) + f * (np.array(w["b"]) - np.array(w["a"])) for f in np.linspace(0.05, 0.95, 19)]
        on = [gray[round(y), round(x)] < 128 for x, y in (m[:, :2] @ p + m[:, 2] for p in pts)]
        assert sum(on) >= 0.5 * len(on), w["id"]  # openings cut some of it


@pytest.mark.parametrize("name", ["solid", "hatched-rotate", "grey"])
def test_reading_meets_the_dev_targets(sheets, name):
    """spec 01 targets: wall IoU >= 0.9, opening recall >= 0.9, scale error <= 2%; the plan passes the contract."""
    png, truth = sheets[name]
    res = _read(png, truth)
    plan = res.reading.plan
    spec.validate(plan, "plan")
    assert checks.plan_errors(plan) == []
    sc = S.score(plan, truth["plan"], truth["px_per_m"])
    assert sc["wall_iou"] >= 0.9, sc
    assert sc["opening_recall"] >= 0.9, sc
    assert sc["scale_error"] <= 0.02, sc
    assert sc["room_recall"] >= 0.9, sc
    if name == "hatched-rotate":
        assert abs(res.reading.deskew_deg - truth["rotate_deg"]) < 0.3
    if name == "solid":
        assert res.reading.scale.method == "dimensions"
        assert sc["door_swing_accuracy"] == 1.0


def test_overlay_and_report(sheets, tmp_path):
    png, truth = sheets["solid"]
    res = _read(png, truth)
    report.overlay(res, tmp_path / "overlay.png")
    assert (tmp_path / "overlay.png").stat().st_size > 10_000
    md = report.markdown(res)
    assert "## Found" in md and "## Not found or unsure" in md and "contract checks: pass" in md


def test_missing_labels_are_reported(sheets):
    png, truth = sheets["solid"]
    text = R.text_from_truth(truth)
    text.rooms = text.rooms[:1]
    text.dims = []
    res = P.read_plan_offline(V.load_page(png), R.region_from_truth(truth), text)
    assert res.reading.scale.method != "dimensions"
    assert checks.plan_errors(res.reading.plan) == []
    assert any(u["field"] for u in res.reading.plan["unknowns"])


def test_scale_from_dimensions_votes_out_a_wrong_label():
    # three vertical walls 400 px apart at 100 px/m, one label misread
    lines = [Seg((x, 0.0), (x, 500.0), 20.0, "v") for x in (100.0, 500.0, 900.0)]
    dims = [
        {"value_m": 4.0, "at": (300.0, 550.0), "orientation": "horizontal", "text": "4000"},
        {"value_m": 4.0, "at": (700.0, 550.0), "orientation": "horizontal", "text": "4000"},
        {"value_m": 8.0, "at": (500.0, 600.0), "orientation": "horizontal", "text": "8000"},
        {"value_m": 3.1, "at": (700.0, 550.0), "orientation": "horizontal", "text": "3100"},
    ]
    sc = scl.from_dimensions(lines, dims)
    assert sc.method == "dimensions" and abs(sc.px_per_m - 100.0) < 1.0
    assert sc.inliers >= 3


def test_area_and_door_fallbacks():
    sc = scl.from_areas([(100.0**2 * 12.0, 12.0), (100.0**2 * 8.0, 8.0), (100.0**2 * 20.0, 20.0)])
    assert abs(sc.px_per_m - 100.0) < 0.5
    # outline drawn 2 px inside the true face: printed * s^2 = area + d * perimeter
    rooms = []
    for w, h in ((3.0, 4.0), (2.0, 2.5), (5.0, 3.5), (1.5, 6.0)):
        a, b = w * 100 - 4, h * 100 - 4
        rooms.append((a * b, 2 * (a + b), w * h))
    s, d = scl.ink_spread(rooms, None)
    assert abs(s - 100.0) < 1.5 and abs(d - 2.0) < 0.6
    assert abs(scl.from_doors([85.0, 86.0, 84.0]).px_per_m - 100.0) < 1.0


def test_plan_geometry_eval_runs_free(sheets, run, tmp_path):
    d = tmp_path / "set"
    d.mkdir()
    for name in ("solid", "grey"):
        png, truth = sheets[name]
        (d / png.name).write_bytes(png.read_bytes())
        (d / png.with_suffix(".truth.json").name).write_text(json.dumps(truth))
    metrics, _ = E.EVALS["plan-geometry"].run(run, d)
    assert metrics["sheets"] == 2 and metrics["failed"] == 0
    assert metrics["wall_iou"] >= 0.9 and run.spent() == 0
