"""The plan stage end to end with a fake model that answers from the drawn sheet's truth (free), the card checks,
and one paid run with the real models on the sample's sheet."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from plan_your_dreams import spec
from plan_your_dreams.core import openrouter, stages
from plan_your_dreams.core.runfolder import new_run
from plan_your_dreams.plan import assemble as A
from plan_your_dreams.plan import cards as C
from plan_your_dreams.plan import pipeline as P
from plan_your_dreams.plan import read as R
from plan_your_dreams.plan import score as S
from plan_your_dreams.plan import vision as V
from plan_your_dreams.spec import checks

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample-01"
SAMPLE_PNG = SAMPLE / "plan.png"
SAMPLE_PLAN = SAMPLE / "plan.json"


@pytest.fixture(autouse=True)
def _reader_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    """these tests drive reader v1 (the eval baseline); reader v2, the default, is tested in test_v2.py."""
    monkeypatch.setenv("DREAMS_PLAN_READER", "v1")


def truth_answers(truth: dict):
    """a reply function for FakeOpenRouter: each card answered as a perfect reader would, in its own frame."""
    w, h = truth["size"]
    page = C.View("sheet", (0, 0, w, h))
    x0, y0, x1, y1 = truth["regions"]["drawing"]
    drawing = [*page.to_frame(x0, y0), *page.to_frame(x1, y1)]

    def reply(body: dict) -> str:
        prompt = next(p["text"] for p in body["messages"][-1]["content"] if p["type"] == "text")
        if prompt.startswith(C.PROMPTS["triage"][:40]):
            return json.dumps(
                {
                    "drawing": [round(v, 1) for v in drawing],
                    "legend": None,
                    "title_block": None,
                    "scale_bar": None,
                    "north_arrow": None,
                    "units": truth["units"],
                    "language": truth["language"],
                    "scale_text": "1:100",
                    "floor_level": None,
                    "ceiling_height_m": None,
                    "plans_on_sheet": 1,
                }
            )
        pad = 0.02 * max(w, h)
        region = (max(0, round(x0 - pad)), max(0, round(y0 - pad)), min(w, round(x1 + pad)), min(h, round(y1 + pad)))
        [tile] = P.tiles(region)
        v = C.View("tile", tile)
        if prompt.startswith(C.PROMPTS["text"][:40]):
            t = truth["text"]
            return json.dumps(
                {
                    "rooms": [
                        {"name": r["name"], "kind": r["kind"], "area_m2": r["area"], **_xy(v, r["at_px"])}
                        for r in t["rooms"]
                    ],
                    "dimensions": [
                        {"text": d["text"], "metres": d["value_m"], "orientation": d["orientation"]}
                        | _xy(v, d["at_px"])
                        for d in t["dims"]
                    ],
                }
            )
        return json.dumps({"fixtures": [], "points": []})

    return reply


def _xy(v: C.View, p: list[float]) -> dict[str, float]:
    x, y = v.to_frame(*p)
    return {"x": round(x, 1), "y": round(y, 1)}


def test_stage_writes_a_valid_plan(tmp_path, fake, sheets):
    png, truth = sheets["solid"]
    run = new_run(tmp_path / "run", plan=str(png), budget=0.5)
    fake.replies = [truth_answers(truth)] * 10
    status = stages.run_stage(run, "plan")
    assert status == "ran"
    plan = spec.load(run.path("plan.json"), "plan")  # the contract: schema ...
    assert checks.plan_errors(plan) == []  # ... and plan_errors
    sc = S.score(plan, truth["plan"], truth["px_per_m"])
    assert sc["wall_iou"] >= 0.9 and sc["opening_recall"] >= 0.9 and sc["scale_error"] <= 0.02
    assert {r["kind"] for r in plan["rooms"]} >= {"bedroom", "bathroom", "hall", "living_kitchen", "balcony"}
    assert run.path("work/plan/overlay.png").exists() and run.path("work/plan/report.md").exists()
    assert len(fake.requests) == 3  # triage, text, symbols
    assert stages.run_stage(run, "plan") == "up to date"


def test_running_out_of_credit_in_the_symbols_step_does_not_end_the_stage_as_done(tmp_path, fake, sheets):
    png, truth = sheets["solid"]
    run = new_run(tmp_path / "run", plan=str(png), budget=0.5)
    fake.replies = [truth_answers(truth)] * 2 + [openrouter.CreditError("OpenRouter 402: out of credit")]
    with pytest.raises(openrouter.CreditError):
        stages.run_stage(run, "plan")  # fixtures are an extra, but no credit means no stage
    assert run.info["stages"]["plan"]["status"] == "failed" and not run.exists("plan")


def test_a_failed_symbols_step_is_a_note_not_a_failed_stage(tmp_path, fake, sheets):
    png, truth = sheets["solid"]
    run = new_run(tmp_path / "run", plan=str(png), budget=0.5)
    fake.replies = [truth_answers(truth)] * 2 + [openrouter.ProviderError("OpenRouter 500")]
    assert stages.run_stage(run, "plan") == "ran"
    assert "fixtures and points were not read" in run.path("work/plan/report.md").read_text(encoding="utf-8")


def test_a_huge_page_is_scaled_down_and_read_in_a_bounded_number_of_tiles(tmp_path):
    big = np.full((1000, V.MAX_PAGE_SIDE + 1800), 255, np.uint8)
    cv2.imwrite(str(tmp_path / "big.png"), big)
    page = V.load_page(tmp_path / "big.png")
    assert max(page.shape) == V.MAX_PAGE_SIDE and page.shape[0] < 1000  # same aspect, fewer pixels
    small = np.full((300, 400), 255, np.uint8)
    cv2.imwrite(str(tmp_path / "small.png"), small)
    assert V.load_page(tmp_path / "small.png").shape == (300, 400)  # ordinary input is untouched
    for side in (V.MAX_PAGE_SIDE, 10 * V.MAX_PAGE_SIDE):  # and the tile count has a ceiling of its own
        assert len(P.tiles((0, 0, side, side))) <= P.MAX_TILES_PER_SIDE**2 == 9
    assert len(P.tiles((0, 0, P.TILE, P.TILE))) == 1


def test_a_poster_size_pdf_is_rasterised_below_the_page_limit(tmp_path):
    from reportlab.pdfgen import canvas

    pdf = tmp_path / "a0.pdf"
    c = canvas.Canvas(str(pdf), pagesize=(2384, 3370))  # A0 in points: 14000 px high at 300 dpi
    c.rect(100, 100, 2000, 3000)
    c.save()
    page = V.load_page(pdf)
    assert max(page.shape) <= V.MAX_PAGE_SIDE and max(page.shape) > 0.95 * V.MAX_PAGE_SIDE


@pytest.mark.parametrize(
    ("name", "slug"),
    [
        ("Séjour", "sejour"),
        ("Küche", "kuche"),
        ("Entrée", "entree"),
        ("寝室", "bedroom"),
        ("Salle de bain", "salle_de_bain"),
    ],
)
def test_room_ids_from_accented_and_non_latin_names_are_valid_ids(name, slug):
    rid = A._slug(name, "bedroom", set())
    assert rid == slug and spec.id_errors(rid) == []
    assert A._slug(name, "bedroom", {rid}) != rid  # a second one gets a number


def test_stage_without_a_plan_says_how_to_add_one(tmp_path):
    run = new_run(tmp_path / "run", budget=0.1)
    with pytest.raises(FileNotFoundError, match="--plan"):
        stages.run_stage(run, "plan")


def test_triage_check_wants_the_whole_plan_in_the_box():
    walls = np.zeros((1001, 1001), bool)
    walls[200:800, 100:110] = True
    walls[200:800, 690:700] = True
    check = C.triage_check(walls)
    base = {"legend": None, "title_block": None, "scale_bar": None, "north_arrow": None}
    assert check({}, {**base, "drawing": [50, 150, 750, 850]}) == []
    errs = check({}, {**base, "drawing": [50, 150, 400, 850]})
    assert errs and "none of your boxes" in errs[0]
    assert check({}, {**base, "drawing": [10, 10, 20, 20]})
    # strokes in the legend box are explained by it; the sheet's border frame is ignored
    walls[100:300, 850:950] = True
    walls[:, 0:5] = True
    assert check({}, {**base, "drawing": [50, 150, 750, 850]})
    assert check({}, {**base, "drawing": [50, 150, 750, 850], "legend": [840, 90, 960, 310]}) == []


def test_text_check_catches_misread_numbers_and_empty_spots():
    ink = np.zeros((1001, 1001), bool)
    ink[500:510, 500:540] = True
    check = C.text_check({"c": ink})
    ok = {"rooms": [], "dimensions": [{"text": "3600", "metres": 3.6, "orientation": "horizontal", "x": 520, "y": 505}]}
    assert check({"id": "c"}, ok) == []
    bad_value = {"rooms": [], "dimensions": [{**ok["dimensions"][0], "metres": 36.5}]}
    assert "does not match" in check({"id": "c"}, bad_value)[0]
    nowhere = {"rooms": [{"name": "Hall", "kind": "hall", "area_m2": 4.0, "x": 100, "y": 100}], "dimensions": []}
    assert "nothing is printed" in check({"id": "c"}, nowhere)[0]


def test_text_from_truth_round_trips_through_card_frames(sheets):
    _, truth = sheets["solid"]
    v = C.View("x", (100, 50, 1100, 850))
    for r in R.text_from_truth(truth).rooms:
        assert np.allclose(v.to_page(*v.to_frame(*r["at"])), r["at"])


@pytest.mark.paid
def test_sample_sheet_with_the_real_models(tmp_path):
    """spec 01 acceptance (a), with the real models: costs about $0.05."""
    run = new_run(tmp_path / "run", plan=str(SAMPLE_PNG), budget=0.15)
    assert stages.run_stage(run, "plan") == "ran"
    plan = spec.load(run.path("plan.json"), "plan")
    assert checks.plan_errors(plan) == []
    truth_plan = json.loads(SAMPLE_PLAN.read_text())
    sc = S.score(plan, truth_plan, 80.0)  # examples/sample-01/plan.png is drawn at 80 px/m
    assert sc["wall_iou"] >= 0.9 and sc["opening_recall"] >= 0.9 and sc["scale_error"] <= 0.02, sc
    assert run.spent() <= 0.15
