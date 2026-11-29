"""The render loop against fake models: pass, edit, repaint, faint items left out, caps, budget stop, resume."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
from urllib.error import URLError

import pytest
from conftest import SHOT, FakeModels, make_run, verdict

from plan_your_dreams import spec
from plan_your_dreams.core import cli as core_cli
from plan_your_dreams.core import openrouter, stages
from plan_your_dreams.core.models import calibration
from plan_your_dreams.core.runfolder import BudgetExceeded, Run, read_json, write_json
from plan_your_dreams.render import cli, loop
from plan_your_dreams.render import stage as render_stage


@pytest.fixture(autouse=True)
def sequential(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop, "PARALLEL", False)  # paints in a fixed order, so queued verdicts match


def main_code(*argv: str) -> int:
    with pytest.raises(SystemExit) as e:
        core_cli.main(list(argv))
    return e.value.code


def result(run: Run) -> dict[str, Any]:
    return spec.validate(read_json(run.path("render", SHOT, "result.json")), "result")


def test_first_paint_passes_and_the_better_pass_is_chosen(frun: Run, models: FakeModels) -> None:
    models.verdicts = [
        verdict(("minor", "object", "changed", "plant"), ("minor", "view", "style", ""), score=7),
        verdict(("minor", "object", "changed", "plant"), score=8),
    ]
    assert stages.run_stage(frun, "render") == "ran"
    r = result(frun)
    assert r["outcome"] == "pass" and r["chosen"] == "paints/v1-2.png" and r["stopped_by"] is None
    assert models.n_paints() == 2 and models.n_judge() == 2
    entry = calibration("judge", r["judge"]["model"], r["judge"]["prompt_sha256"])
    assert r["judge"]["calibration"] == (entry["id"] if entry else None) and len(r["judge"]["prompt_sha256"]) == 64
    assert r["cost_usd"] == pytest.approx(2 * 0.04 + 2 * 0.002)
    assert all(len(a["calls"]) == 2 for a in r["attempts"])
    assert frun.info["stages"]["render"]["status"] == "done"


def test_small_object_majors_get_one_edit_on_a_fresh_paint(frun: Run, models: FakeModels) -> None:
    models.verdicts = [
        verdict(("major", "object", "moved", "sofa")),
        verdict(("major", "building", "added", "")),
        verdict(("minor", "object", "changed", "plant")),
    ]
    stages.run_stage(frun, "render")
    r = result(frun)
    edit = r["attempts"][-1]
    assert edit["kind"] == "edit" and edit["of"] == 1 and r["chosen"] == edit["file"] and r["outcome"] == "pass"
    edit_request = models.requests[-2]["messages"][-1]["content"][0]["text"]
    assert "moved sofa" in edit_request and "Edit image 1" in edit_request


def test_faint_items_painted_wrong_are_left_out_of_the_next_prompt(tmp_path: Path, models: FakeModels) -> None:
    run = make_run(tmp_path)
    ctx = loop.prepare(run, render_stage.scene(run), render_stage.shots(run)[0])
    ctx.faint = {"plant"}  # the fixture has no barely visible item; pretend the plant is one
    models.verdicts = [
        verdict(("major", "building", "added", ""), faint=("plant",)),
        verdict(("major", "building", "moved", "")),
        verdict(("major", "object", "missing", "plant")),  # its absence is expected now: waived
        verdict(("major", "building", "added", "")),
    ]
    res = loop.run_loop([ctx], say=lambda s: None)[SHOT]
    assert res["left_out"] == ["plant"] and res["outcome"] == "pass" and res["chosen"] == "paints/v2-3.png"
    v2 = run.path("render", SHOT, "prompts", "v2.txt").read_text()
    assert "leafy plant" not in v2 and "leafy plant" in run.path("render", SHOT, "prompts", "v1.txt").read_text()
    assert "not listed below" in v2
    assert res["problems"] == []  # the waived 'missing plant' is not an open problem


def test_caps_end_in_needs_look_and_repeated_majors_are_reported(frun: Run, models: FakeModels) -> None:
    models.verdicts = [
        verdict(
            ("major", "building", "added", ""),
            ("major", "object", "duplicated", "sofa"),
            ("major", "object", "moved", "plant"),
        )
    ] * 6
    stages.run_stage(frun, "render", cap=4)
    r = result(frun)
    assert r["outcome"] == "needs_look" and r["stopped_by"] == "cap"
    assert models.n_paints() == 4 and all(a["kind"] == "paint" for a in r["attempts"])
    assert any(x.startswith("sofa: duplicated in 4 paints") for x in r["repeated"])
    assert r["chosen"] and r["problems"]


def test_a_framing_drift_skips_the_judge(frun: Run, models: FakeModels) -> None:
    models.paints = ["zoomed", "ok"]
    models.verdicts = [verdict()]
    stages.run_stage(frun, "render")
    r = result(frun)
    bad = r["attempts"][0]
    assert not bad["framing"]["ok"] and bad["framing"]["zoom"] > 5 and bad["verdict"] is None
    assert models.n_judge() == 1 and r["chosen"] == "paints/v1-2.png"


def test_the_judge_must_name_checklist_items(frun: Run, models: FakeModels) -> None:
    models.verdicts = [
        verdict(("minor", "object", "changed", "lamp")),
        verdict(("minor", "object", "changed", "plant")),
        verdict(),
    ]
    stages.run_stage(frun, "render", cap=1)
    assert models.n_judge() == 2  # the first answer was sent back with the reason
    second = models.requests[2]["messages"][-1]["content"][-1]["text"]
    assert '"lamp" is not a checklist label' in second
    assert result(frun)["outcome"] == "pass"


def test_budget_stop_is_breadth_first_and_resumes(tmp_path: Path, models: FakeModels) -> None:
    run = make_run(tmp_path, budget=0.2)  # one step of two paints (estimate 2 x (0.06 + 0.015)) fits, two do not
    models.verdicts = [verdict(("major", "building", "added", ""))] * 3 + [verdict()]
    with pytest.raises(BudgetExceeded):  # exit code 4, after the result is written
        stages.run_stage(run, "render")
    r = result(run)
    assert r["outcome"] == "needs_look" and r["stopped_by"] == "budget" and len(r["attempts"]) == 2
    assert run.info["stages"]["render"]["status"] == "failed"  # so the next run resumes it, no --force needed
    run.set_budget(1.0)
    assert stages.run_stage(run, "render") == "ran"
    r = result(run)
    assert [a["n"] for a in r["attempts"]] == [1, 2, 3, 4] and r["outcome"] == "pass" and r["stopped_by"] is None
    assert models.n_paints() == 4  # the first two were not repainted


def test_no_budget_for_a_first_paint_still_writes_a_result(tmp_path: Path, models: FakeModels) -> None:
    run = make_run(tmp_path, budget=0.05)
    with pytest.raises(BudgetExceeded):
        stages.run_stage(run, "render")
    r = result(run)
    assert r["outcome"] == "needs_look" and r["stopped_by"] == "budget" and r["chosen"] is None
    assert models.n_paints() == 0


def test_a_paint_without_an_image_is_counted_not_retried_forever(frun: Run, models: FakeModels) -> None:
    models.paints = ["none", "none", "ok"]
    models.verdicts = [verdict()]
    stages.run_stage(frun, "render", cap=3)
    r = result(frun)
    assert r["outcome"] == "pass" and len(r["x_failed_calls"]) == 2 and models.n_paints() == 3


def test_cli_partial_run_is_pending_and_dry_run_is_free(frun: Run, models: FakeModels) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())
    a = parser.parse_args(["render", str(frun.dir), "--dry-run"])
    assert a.func(a) == 0
    assert frun.path("work", "render", SHOT, "prompts", "v1.txt").exists()
    assert frun.path("work", "render", SHOT, "checklist.txt").exists()
    assert not frun.path("render").exists() and models.requests == []
    assert "render" not in frun.info.get("stages", {})
    models.verdicts = [verdict(), verdict()]
    a = parser.parse_args(["render", str(frun.dir), "--shots", SHOT])
    assert a.func(a) == 0
    assert frun.info["stages"]["render"]["status"] == "pending"


def test_a_changed_prompt_moves_the_old_paints_aside(frun: Run, models: FakeModels) -> None:
    models.verdicts = [verdict(score=7), verdict(score=8)]
    stages.run_stage(frun, "render", cap=1)
    shot = frun.path("render", SHOT)
    old = (shot / "paints" / "v1-1.png").read_bytes()
    state = read_json(shot / "state.json")
    write_json(shot / "state.json", {**state, "fingerprint": "0" * 64})  # as if the prompt had changed
    models.verdicts = [verdict(score=8)]
    stages.run_stage(frun, "render", force=True, cap=1)
    assert (shot / "superseded" / ("0" * 12) / "paints" / "v1-1.png").read_bytes() == old
    assert (shot / "paints" / "v1-1.png").exists() and result(frun)["outcome"] == "pass"


# ---- money stops, judge errors, resume -----------------------------------------------------------------------------
@pytest.fixture
def tail_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """render and report only: the earlier stages' outputs in these runs are test fixtures, not a build's."""
    monkeypatch.setattr(stages, "STAGES", {n: m for n, m in stages.STAGES.items() if n in ("render", "report")})


@pytest.mark.usefixtures("tail_only")
def test_running_out_of_credit_stops_the_render_with_exit_code_4_and_still_writes_the_report(
    frun: Run, models: FakeModels, capsys: pytest.CaptureFixture
) -> None:
    models.paints = [openrouter.CreditError("OpenRouter 402: out of credit")]
    code = main_code("run", str(frun.dir))
    r = result(frun)
    assert code == 4 and "credit:" in capsys.readouterr().err
    assert r["outcome"] == "needs_look" and r["stopped_by"] == "credit" and r["chosen"] is None
    assert frun.info["stages"]["render"]["status"] == "failed"  # the next run resumes it
    assert frun.path("report", "report.pdf").exists() and frun.path("report", "review.html").exists()


@pytest.mark.usefixtures("tail_only")
def test_running_out_of_budget_exits_4_and_names_the_budget_command(frun: Run, models: FakeModels, capsys) -> None:
    frun.set_budget(0.05)
    code = main_code("run", str(frun.dir))
    err = capsys.readouterr().err
    assert code == 4 and err.startswith("budget:") and "dreams budget" in err
    assert result(frun)["stopped_by"] == "budget"


ERRORS = [openrouter.ProviderError("OpenRouter 503"), URLError("network down"), TimeoutError()]


@pytest.mark.parametrize("error", ERRORS)
def test_an_unreachable_judge_keeps_the_paint_buys_no_more_and_the_rerun_judges_it(
    frun: Run, models: FakeModels, error: Exception
) -> None:
    models.verdicts = [error]
    with pytest.raises(loop.JudgeUnavailable, match="not reachable"):
        stages.run_stage(frun, "render")  # the default cap of 6 paints, two per step
    r = result(frun)
    assert models.n_paints() == 1 and models.n_judge() == 1  # one paint, no more bought
    assert r["attempts"][0]["x_why"] == "not judged: judge unavailable" and r["stopped_by"] == "judge"
    assert r["outcome"] == "needs_look" and frun.info["stages"]["render"]["status"] == "failed"
    models.verdicts = [verdict()]  # the judge is back
    assert stages.run_stage(frun, "render") == "ran"  # no --force
    r = result(frun)
    assert models.n_paints() == 1 and models.n_judge() == 2  # judged once, not repainted
    assert r["outcome"] == "pass" and r["chosen"] == "paints/v1-1.png" and r["stopped_by"] is None
    assert "x_why" not in r["attempts"][0]


def test_a_judge_that_never_comes_back_costs_one_paint_per_shot_and_exits_1(
    tmp_path: Path, models: FakeModels, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stages, "STAGES", {"render": stages.STAGES["render"]})
    run = make_run(tmp_path, budget=3.0)
    other = {**read_json(run.path("shots.json"))["shots"][0], "id": "second", "at": [3.1, 2.4]}
    shots = read_json(run.path("shots.json"))
    shots["shots"].append(other)
    write_json(run.path("shots.json"), shots)
    shutil.copytree(run.path("passes", SHOT), run.path("passes", "second"))
    models.verdicts = [openrouter.ProviderError("OpenRouter 503")] * 20
    assert main_code("run", str(run.dir)) == 1
    err = capsys.readouterr().err
    assert "not reachable" in err and "run the same command again" in err.lower()
    assert models.n_paints() <= 2 and models.n_judge() == models.n_paints()  # not 2 shots x 6 paints
    unpainted = 0
    for shot in (SHOT, "second"):
        r = spec.validate(read_json(run.path("render", shot, "result.json")), "result")
        assert r["stopped_by"] == "judge" and len(r["attempts"]) <= 1
        unpainted += not r["attempts"]  # a shot that had not started when the judge was found down
    models.verdicts = [verdict()] * 2  # back again: the rerun judges what was bought, nothing is repainted
    paints = models.n_paints()
    assert main_code("run", str(run.dir)) == 0
    assert models.n_paints() == paints + unpainted
    assert run.info["stages"]["render"]["status"] == "done"


def test_a_judge_whose_answers_are_rejected_is_a_failed_verdict_and_the_loop_goes_on(
    frun: Run, models: FakeModels
) -> None:
    bad = {"verdict": "pass", "score": 99}  # does not match the schema, three times
    models.verdicts = [bad, bad, bad, verdict()]
    stages.run_stage(frun, "render", cap=2)
    r = result(frun)
    assert r["attempts"][0]["x_why"] == "judge failed" and r["outcome"] == "pass" and models.n_paints() == 2


def test_a_paint_left_unjudged_by_the_budget_is_judged_on_the_resumed_run(tmp_path: Path, models: FakeModels) -> None:
    run = make_run(tmp_path, budget=0.1)
    models.paint_cost = 0.095  # what is left after the paint does not cover its judge call
    with pytest.raises(BudgetExceeded):
        stages.run_stage(run, "render", cap=1)
    r = result(run)
    assert r["attempts"][0]["x_why"] == "not judged: budget" and models.n_judge() == 0
    run.set_budget(1.0)
    models.verdicts = [verdict()]
    assert stages.run_stage(run, "render", cap=1) == "ran"
    r = result(run)
    assert models.n_paints() == 1 and models.n_judge() == 1  # judged, not repainted
    assert r["outcome"] == "pass" and r["chosen"] == "paints/v1-1.png" and "x_why" not in r["attempts"][0]


def test_render_without_passes_says_so(tmp_path: Path, models: FakeModels, capsys: pytest.CaptureFixture) -> None:
    run = make_run(tmp_path)
    shutil.rmtree(run.path("passes"))
    assert main_code("render", str(run.dir)) == 2
    assert "no passes" in capsys.readouterr().err


def test_a_style_reference_must_be_a_file_inside_the_runs_input_refs(tmp_path: Path) -> None:
    from plan_your_dreams.render.compile import _own_ref

    run = make_run(tmp_path)
    refs = run.path("input", "refs")
    refs.mkdir(parents=True)
    (refs / "oak.png").write_bytes(b"x")
    outside = tmp_path / "secret.txt"
    outside.write_text("the key", encoding="utf-8")
    try:
        (refs / "link.png").symlink_to(outside)
        linked = True
    except OSError:  # Windows without the symlink privilege
        linked = False
    (run.path("input") / "brief.md").write_text("x", encoding="utf-8")
    assert _own_ref(run.dir, "input/refs/oak.png")
    assert not _own_ref(run.dir, "input/refs/missing.png")
    assert not _own_ref(run.dir, str(outside))  # an absolute path replaces the run folder when joined
    assert not _own_ref(run.dir, "input/refs/../../../secret.txt")
    assert not linked or not _own_ref(run.dir, "input/refs/link.png")  # a link out of the folder
    assert not _own_ref(run.dir, "input/brief.md")  # inside the run, but not a reference image
    assert not _own_ref(run.dir, "run.json")
