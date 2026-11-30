"""Report stage, built on the render-minimal fixture: a PDF with the expected pages and a review page that lists
every attempt with its sha256 and exports labels the eval harness can load."""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from plan_your_dreams.core import cli, evals, stages
from plan_your_dreams.core.runfolder import Run, new_run, write_json
from plan_your_dreams.report import data

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "examples" / "sample-01"
RENDER = ROOT / "tests" / "fixtures" / "render-minimal" / "synthetic_living"
CLAY = ROOT / "tests" / "fixtures" / "passes-minimal" / "synthetic_living" / "clay.png"
SHA = "10788b49a725e7366411141ab55a224796747a656c52386960f4b5ae97c68682"


def _result(shot: str, outcome: str) -> dict:
    r = json.loads((RENDER / "result.json").read_text(encoding="utf-8"))
    r["shot"] = shot
    r["outcome"] = outcome
    if outcome == "needs_look":
        r["problems"] = [
            {"severity": "minor", "part": "object", "type": "changed", "item": "", "text": "the plant is wrong"},
            {
                "severity": "major",
                "part": "building",
                "type": "missing",
                "item": "",
                "text": "no window <b>& more</b> → x",
            },
        ]
        r["stopped_by"] = "cap"
    if outcome == "failed":
        r.update(chosen=None, chosen_sha256=None, stopped_by="budget")
        r["attempts"][0]["verdict"]["verdict"] = "fail"
    return r


@pytest.fixture
def rendered(tmp_path: Path) -> Run:
    """the sample's specs plus a render result per shot: pass, needs_look, failed, then passes, and one not rendered."""
    run = new_run(tmp_path / "run", from_dir=str(SAMPLE), budget=3.0)
    shots = [s["id"] for s in run.load("shots")["shots"]]
    outcomes = ["pass", "needs_look", "failed", "pass", "pass", "pass"]
    for sid, outcome in zip(shots, outcomes, strict=False):  # the last shot has no result
        d = run.path("render", sid)
        (d / "paints").mkdir(parents=True)
        shutil.copy(RENDER / "paints" / "v1-1.png", d / "paints" / "v1-1.png")
        write_json(d / "result.json", _result(sid, outcome))
    failed = run.path("passes", shots[2])
    failed.mkdir(parents=True)
    shutil.copy(CLAY, failed / "clay.png")
    (run.dir / "ledger.jsonl").write_text(json.dumps({"call": "c1", "usd": 0.5}) + "\n", encoding="utf-8")
    return run


def _text(pdf: Path) -> tuple[int, str]:
    doc = pdfium.PdfDocument(str(pdf))
    return len(doc), "\n".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))


def _run_cli(*argv: str) -> int:
    with pytest.raises(SystemExit) as e:
        cli.main(list(argv))
    return int(e.value.code or 0)


def test_dreams_report_makes_pdf_and_review(rendered: Run) -> None:
    assert _run_cli("report", str(rendered.dir)) == 0
    pdf = rendered.path("report", "report.pdf")
    pages, text = _text(pdf)
    assert pages >= 8  # cover, six rooms, summary
    assert "warm-modern" in text and "7 views" in text
    assert "not right yet" in text  # the needs_look shot is labelled
    assert "no window" in text  # with the judge's main problem
    assert "No usable image after 1 attempt" in text and "run budget ran out" in text  # the failed shot says why
    assert "Not rendered yet" in text
    assert "not calibrated" in text  # judge.calibration is null in the fixture
    assert "$0.50 spent of a $3.00 budget" in text  # cost comes from the ledger
    assert rendered.path("report", "review.html").exists()


def test_pages_follow_the_view_numbers_not_the_room_order_of_plan_json(rendered: Run) -> None:
    shots = rendered.load("shots")
    shots["shots"].reverse()  # views numbered in a different order than the rooms are listed in plan.json
    write_json(rendered.path("shots.json"), shots)
    assert _run_cli("report", str(rendered.dir)) == 0
    text = _text(rendered.path("report", "report.pdf"))[1]
    numbers = [int(n) for n in re.findall(r"(?m)^(\d+)\. ", text)]
    assert numbers == sorted(numbers) and len(numbers) >= 6, numbers
    assert data.collect(rendered).shots[0].id == shots["shots"][0]["id"]


def test_an_unjudged_framing_failure_says_what_failed(rendered: Run) -> None:
    why = "framing check failed: the paint is zoomed out 12%, past the 5% limit; not judged"
    r = _result("hall", "needs_look")
    a = r["attempts"][0]
    a.update(verdict=None, majors=0, x_status="big", x_why=why)
    a["framing"] = {"zoom": 12.0, "dx": 0.0, "dy": 0.0, "ok": False}
    r["problems"] = [{"severity": "major", "part": "view", "type": "framing", "item": "", "text": why}]
    write_json(rendered.path("render", "living_to_kitchen", "result.json"), r | {"shot": "living_to_kitchen"})
    assert _run_cli("report", str(rendered.dir)) == 0
    _, text = _text(rendered.path("report", "report.pdf"))
    flat = " ".join(text.split())
    assert "Why this image was not judged" in flat and "zoomed out 12%, past the 5% limit; not judged" in flat
    page = _page_data(rendered.path("report", "review.html").read_text(encoding="utf-8"))
    assert page["shots"][1]["attempts"][0]["why"] == why


def test_report_stage_is_make_like(rendered: Run) -> None:
    assert stages.run_stage(rendered, "report") == "ran"
    assert stages.run_stage(rendered, "report") == "up to date"
    write_json(rendered.path("render", "hall", "result.json"), _result("hall", "needs_look"))
    assert "render" in rendered.stale()["report"]  # a changed render result makes the report stale


def _page_data(html: str) -> dict:
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))


def test_review_lists_every_attempt_with_its_sha(rendered: Run) -> None:
    assert _run_cli("report", str(rendered.dir)) == 0
    html = rendered.path("report", "review.html").read_text(encoding="utf-8")
    data = _page_data(html)
    assert [s["outcome"] for s in data["shots"]] == ["pass", "needs_look", "failed", "pass", "pass", "pass", "missing"]
    for s in data["shots"][:6]:
        assert [a["sha256"] for a in s["attempts"]] == [SHA]
        assert rendered.path(s["attempts"][0]["path"]).exists()  # run-relative path
        assert s["attempts"][0]["src"].startswith("../render/")  # page link, relative to report/
    assert data["shots"][2]["clay"] == "../passes/hall/clay.png"
    assert "text/javascript" not in html and "http" not in re.sub(r"https?://www\.w3\.org", "", html)  # no network


def test_model_text_cannot_break_the_page_or_the_pdf(rendered: Run) -> None:
    r = _result("hall", "needs_look")
    r["problems"][0]["text"] = "</script><img src=x onerror=alert(1)>"
    write_json(rendered.path("render", "living_to_kitchen", "result.json"), r | {"shot": "living_to_kitchen"})
    assert _run_cli("report", str(rendered.dir)) == 0
    html = rendered.path("report", "review.html").read_text(encoding="utf-8")
    assert html.count("</script>") == 2  # the data block and the code block, nothing injected
    assert _page_data(html)["shots"][1]["problems"][0]["text"].startswith("</script>")


def test_no_less_than_sign_is_left_in_the_data_block(rendered: Run) -> None:
    r = _result("hall", "needs_look")
    r["problems"][0]["text"] = "<!--<script> a < b </script>"  # "<!--<script" makes HTML swallow a later </script>
    write_json(rendered.path("render", "living_to_kitchen", "result.json"), r | {"shot": "living_to_kitchen"})
    assert _run_cli("report", str(rendered.dir)) == 0
    html = rendered.path("report", "review.html").read_text(encoding="utf-8")
    block = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert "<" not in block
    assert _page_data(html)["shots"][1]["problems"][0]["text"] == "<!--<script> a < b </script>"


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_exported_labels_load_in_the_eval_harness(rendered: Run, tmp_path: Path) -> None:
    assert _run_cli("report", str(rendered.dir)) == 0
    html = rendered.path("report", "review.html").read_text(encoding="utf-8")
    fn = re.search(r"// BEGIN labelLines\n(.*?)// END labelLines", html, re.S).group(1)
    labels = {
        SHA: {"verdict": "good", "notes": "kitchen right", "image": "render/hall/paints/v1-1.png", "shot": "hall"}
    }
    meta = {"schema": _page_data(html)["label_schema"], "run": "run", "labeller": "me", "ts": "2026-11-27T10:00:00Z"}
    script = f"{fn}\nconsole.log(labelLines({json.dumps(labels)}, {json.dumps(meta)}).join('\\n'))"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    path = tmp_path / "labels.jsonl"
    path.write_text(out, encoding="utf-8")
    loaded = evals.load_labels(path)  # validates every line against dreams.label
    assert loaded[SHA]["verdict"] == "good" and loaded[SHA]["labeller"] == "me"


def test_missing_inputs_are_clear_errors(tmp_path: Path) -> None:
    run = new_run(tmp_path / "r", from_dir=str(SAMPLE))
    assert _run_cli("report", str(run.dir)) == 2  # no render results yet: usage-class error with the fix in the text
    with pytest.raises(FileNotFoundError, match="render stage"):
        data.collect(run)


def test_invalid_result_is_a_contract_error(rendered: Run) -> None:
    bad = copy.deepcopy(_result("hall", "pass"))
    bad["outcome"] = "great"
    write_json(rendered.path("render", "hall", "result.json"), bad)
    assert _run_cli("report", str(rendered.dir)) == 5
