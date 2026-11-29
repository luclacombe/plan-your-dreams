"""The stage protocol and the command line: provided files, hand edits, staleness, up-to-date skips, exit codes."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from plan_your_dreams import spec
from plan_your_dreams.core import cli, openrouter, runfolder, stages, tasks, tools
from plan_your_dreams.core.runfolder import BudgetExceeded, HandEdited, Run, new_run, read_json, write_json


def fake_stage(name: str, ins: list[str], outs: list[str], calls: list[str]) -> SimpleNamespace:
    def run(run: Run, **_: object) -> None:
        calls.append(name)
        for o in outs:
            write_json(run.path(o), {"by": name, "n": len(calls)})

    return SimpleNamespace(NAME=name, inputs=lambda r: ins, outputs=lambda r: outs, run=run)


@pytest.fixture
def two_stages(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    mods = {
        "first": fake_stage("first", ["plan.json"], ["work/a.json"], calls),
        "second": fake_stage("second", ["work/a.json"], ["work/b.json"], calls),
    }
    monkeypatch.setattr(stages, "STAGES", dict.fromkeys(mods, "fake"))
    monkeypatch.setattr(stages, "module", lambda name: mods[name])
    return calls


def test_up_to_date_stages_are_skipped(run: Run, two_stages: list[str]) -> None:
    assert stages.run_all(run, report=lambda _: None) == {"first": "ran", "second": "ran"}
    assert stages.run_all(run, report=lambda _: None) == {"first": "up to date", "second": "up to date"}
    assert two_stages == ["first", "second"]


def test_changed_input_reruns_the_stage_and_marks_later_ones_stale(run: Run, two_stages: list[str]) -> None:
    stages.run_all(run, report=lambda _: None)
    plan = read_json(run.path("plan.json"))
    plan["x_note"] = "moved a wall"
    write_json(run.path("plan.json"), plan)
    assert run.stale() == {"first": ["plan.json"]}
    assert stages.run_stage(run, "first") == "ran"
    assert "second" in run.stale()


def test_provided_outputs_are_used_as_they_are(run: Run, two_stages: list[str]) -> None:
    write_json(run.path("work", "a.json"), {"by": "hand"})
    assert stages.run_stage(run, "first") == "provided"
    assert run.info["stages"]["first"]["note"] == "provided" and two_stages == []


def test_hand_edit_is_kept_when_inputs_are_unchanged(run: Run, two_stages: list[str]) -> None:
    stages.run_all(run, report=lambda _: None)
    write_json(run.path("work", "a.json"), {"by": "hand", "fixed": True})
    assert stages.run_stage(run, "first") == "provided"
    assert read_json(run.path("work", "a.json"))["fixed"] is True
    assert "hand-edited" in run.info["stages"]["first"]["note"]
    assert stages.run_stage(run, "second") == "ran"  # the edit flows downstream


def test_hand_edit_conflicts_with_a_rerun_unless_forced(run: Run, two_stages: list[str]) -> None:
    stages.run_all(run, report=lambda _: None)
    write_json(run.path("work", "a.json"), {"by": "hand"})
    plan = read_json(run.path("plan.json"))
    plan["x_note"] = "changed"
    write_json(run.path("plan.json"), plan)
    with pytest.raises(HandEdited):
        stages.run_stage(run, "first")
    assert stages.run_stage(run, "first", force=True) == "ran"


def test_guided_mode_pauses_after_checkpoints(run: Run, two_stages: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(stages.CHECKPOINTS, "guided", ("first",))
    info = run.info
    info["mode"] = "guided"
    write_json(run.path("run.json"), info)
    with pytest.raises(stages.Paused):
        stages.run_all(run, report=lambda _: None)
    assert stages.run_all(run, report=lambda _: None) == {"first": "up to date", "second": "ran"}


def test_failed_stage_is_recorded(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(run: Run, **_: object) -> None:
        raise ValueError("no walls found")

    monkeypatch.setattr(stages, "STAGES", {"bad": "fake"})
    bad = SimpleNamespace(inputs=lambda r: [], outputs=lambda r: ["x.json"], run=boom)
    monkeypatch.setattr(stages, "module", lambda name: bad)
    with pytest.raises(ValueError):
        stages.run_stage(run, "bad")
    assert run.info["stages"]["bad"]["status"] == "failed" and "no walls" in run.info["stages"]["bad"]["note"]


# ---- command line --------------------------------------------------------------------------------------------------
def dreams(*args: str) -> int:
    with pytest.raises(SystemExit) as e:
        cli.main(list(args))
    return e.value.code


def test_cli_new_status_validate(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample-01"
    r = str(tmp_path / "r")
    assert dreams("new", r, "--from", str(sample), "--budget", "2") == cli.OK
    assert dreams("new", r) == cli.USAGE  # exists
    capsys.readouterr()
    assert dreams("status", r, "--json") == cli.OK
    st = json.loads(capsys.readouterr().out)
    assert st["budget_usd"] == 2 and all(not e for e in st["specs"].values())
    assert dreams("validate", r) == cli.OK
    plan = read_json(Path(r) / "plan.json")
    plan["walls"][0]["thickness"] = -1
    write_json(Path(r) / "plan.json", plan)
    assert dreams("validate", r) == cli.INVALID


def test_cli_run_provided_stages(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample-01"
    r = str(tmp_path / "r")
    dreams("new", r, "--from", str(sample))
    assert dreams("run", r, "--until", "cameras") == cli.OK
    assert {n: s["note"] for n, s in read_json(Path(r) / "run.json")["stages"].items()} == {
        "plan": "provided",
        "design": "provided",
        "cameras": "provided",
    }


def test_cli_missing_run_folder_is_a_usage_error(tmp_path: Path) -> None:
    assert dreams("status", str(tmp_path / "nope")) == cli.USAGE


# ---- budgets -------------------------------------------------------------------------------------------------------
def test_cli_new_defaults_to_a_budget_and_no_budget_lifts_it(tmp_path: Path) -> None:
    assert dreams("new", str(tmp_path / "a")) == cli.OK
    assert dreams("new", str(tmp_path / "b"), "--no-budget") == cli.OK
    assert dreams("new", str(tmp_path / "c"), "--budget", "0.5") == cli.OK
    assert read_json(tmp_path / "a" / "run.json")["budget_usd"] == 3.0
    assert "budget_usd" not in read_json(tmp_path / "b" / "run.json")
    assert read_json(tmp_path / "c" / "run.json")["budget_usd"] == 0.5


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "-1", "abc"])
def test_cli_rejects_budgets_that_would_not_bound_anything(tmp_path: Path, bad: str) -> None:
    assert dreams("new", str(tmp_path / "r"), "--budget", bad) == cli.USAGE
    assert not (tmp_path / "r").exists()
    assert dreams("new", str(tmp_path / "r"), "--budget", "1", "--no-budget") == cli.USAGE  # one or the other


def test_dreams_eval_has_a_default_budget_too() -> None:
    p = cli.build_parser()
    assert cli._chosen_budget(p.parse_args(["eval", "judge-calibration"])) == 1.0
    assert cli._chosen_budget(p.parse_args(["eval", "judge-calibration", "--no-budget"])) is None
    assert cli._chosen_budget(p.parse_args(["eval", "judge-calibration", "--budget", "2.5"])) == 2.5


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, True, "3"])
def test_a_budget_is_checked_wherever_it_is_made_or_loaded(tmp_path: Path, run: Run, bad: object) -> None:
    with pytest.raises(spec.SpecError):
        new_run(tmp_path / "x", budget=bad)  # type: ignore[arg-type]
    with pytest.raises(spec.SpecError):
        run.set_budget(bad)  # type: ignore[arg-type]
    info = run.info
    info["budget_usd"] = bad
    (run.dir / "run.json").write_text(json.dumps(info), encoding="utf-8")  # NaN is written as NaN, which json reads
    with pytest.raises(spec.SpecError):
        run.reserve(0.01)
    assert dreams("status", str(run.dir)) == cli.INVALID


def test_a_run_with_no_budget_is_never_refused_and_a_capped_one_is(tmp_path: Path) -> None:
    free, capped = new_run(tmp_path / "free"), new_run(tmp_path / "capped", budget=1.0)
    assert free.budget_left() is None
    free.reserve(1e9)  # no cap: allowed, which is why the CLI defaults to one
    with pytest.raises(BudgetExceeded):
        capped.reserve(1.01)
    capped.reserve(0.6)
    with pytest.raises(BudgetExceeded):
        capped.reserve(0.6)  # what is in flight counts


def test_cli_budget_shows_and_sets_the_cap(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    r = str(tmp_path / "r")
    dreams("new", r, "--budget", "2")
    capsys.readouterr()
    assert dreams("budget", r) == cli.OK
    assert capsys.readouterr().out.strip() == "spent $0.000, cap $2.00, left $2.00"
    run = Run(r)
    run.settle(0.0, {"call": "x", "usd": 0.5})
    assert dreams("budget", r, "5") == cli.OK
    assert read_json(Path(r) / "run.json")["budget_usd"] == 5.0
    assert "spent $0.500, cap $5.00, left $4.50" in capsys.readouterr().out
    assert dreams("budget", r, "nan") == cli.USAGE and dreams("budget", r, "-1") == cli.USAGE
    assert read_json(Path(r) / "run.json")["budget_usd"] == 5.0
    assert dreams("budget", str(tmp_path / "nope")) == cli.USAGE
    dreams("new", r + "2", "--no-budget")
    capsys.readouterr()
    assert dreams("budget", r + "2", "--json") == cli.OK
    assert json.loads(capsys.readouterr().out)["budget_usd"] is None


# ---- exit codes through main ---------------------------------------------------------------------------------------
def raising_stage(monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> None:
    def run(run: Run, **_: object) -> None:
        raise exc

    mod = SimpleNamespace(inputs=lambda r: [], outputs=lambda r: ["x.json"], run=run)
    monkeypatch.setattr(stages, "STAGES", {"bad": "fake"})
    monkeypatch.setattr(stages, "module", lambda name: mod)


def test_exit_code_3_when_task_cards_wait_for_the_host(run: Run, monkeypatch, capsys) -> None:
    raising_stage(monkeypatch, tasks.TaskPending(["design-look"]))
    assert dreams("run", str(run.dir)) == cli.PENDING == 3
    assert "dreams task show" in capsys.readouterr().err


def test_exit_code_4_for_budget_and_for_credit_with_different_messages(run: Run, monkeypatch, capsys) -> None:
    raising_stage(monkeypatch, BudgetExceeded("run budget $1.00 reached"))
    assert dreams("run", str(run.dir)) == cli.BUDGET == 4
    err = capsys.readouterr().err
    assert err.startswith("budget:") and f"dreams budget {run.dir}" in err
    raising_stage(monkeypatch, openrouter.CreditError("OpenRouter 402: out of credit"))
    assert dreams("run", str(run.dir)) == 4
    err = capsys.readouterr().err
    assert err.startswith("credit:") and "dreams budget" not in err


def test_exit_code_7_when_a_hand_edit_conflicts_with_a_rerun(run: Run, two_stages: list[str], capsys) -> None:
    stages.run_all(run, report=lambda _: None)
    write_json(run.path("work", "a.json"), {"by": "hand"})
    plan = read_json(run.path("plan.json"))
    plan["x_note"] = "changed"
    write_json(run.path("plan.json"), plan)
    assert dreams("run", str(run.dir)) == cli.EDITED == 7
    assert "--force" in capsys.readouterr().err


def test_exit_code_8_when_paused_at_a_guided_checkpoint(run: Run, two_stages: list[str], monkeypatch, capsys) -> None:
    monkeypatch.setitem(stages.CHECKPOINTS, "guided", ("first",))
    info = run.info
    info["mode"] = "guided"
    write_json(run.path("run.json"), info)
    assert dreams("run", str(run.dir)) == cli.PAUSED == 8
    assert "paused after 'first'" in capsys.readouterr().err
    assert dreams("run", str(run.dir)) == cli.OK


@pytest.mark.parametrize(
    ("exc", "code", "words"),
    [
        (tasks.TaskFailed("task style failed after 3 attempts"), 1, "task style failed"),
        (tools.ToolFailed("Blender (scene_script.py)", 1, "boom"), 1, "boom"),
        (openrouter.ProviderError("OpenRouter 503: overloaded"), 1, "overloaded"),
        (urllib.error.URLError("dns failure"), 1, "dns failure"),
        (runfolder.InputError("cannot read image plan.png"), 2, "cannot read image"),
        (spec.SpecError("plan.json", ["rooms: too few"]), 5, "plan.json"),
        (tools.ToolMissing("Blender not found"), 6, "Blender not found"),
    ],
)
def test_expected_failures_get_a_plain_message_and_a_stable_code(
    run: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, exc: BaseException, code: int, words: str
) -> None:
    raising_stage(monkeypatch, exc)
    assert dreams("run", str(run.dir)) == code
    err = capsys.readouterr().err
    assert words in err and "DREAMS_DEBUG" not in err and type(exc).__name__ + ":" not in err


def test_an_internal_value_error_is_unexpected_not_a_usage_error(run: Run, monkeypatch, capsys) -> None:
    raising_stage(monkeypatch, ValueError("operands could not be broadcast"))
    assert dreams("run", str(run.dir)) == cli.UNEXPECTED
    err = capsys.readouterr().err
    assert "ValueError: operands could not be broadcast" in err and "DREAMS_DEBUG" in err


def test_a_broken_ledger_line_names_the_file(run: Run, capsys: pytest.CaptureFixture) -> None:
    run.settle(0.0, {"call": "x", "usd": 0.1})
    with run.path("ledger.jsonl").open("a", encoding="utf-8") as f:
        f.write("{broken\n")
    assert dreams("status", str(run.dir)) == cli.INVALID
    err = capsys.readouterr().err
    assert "ledger.jsonl:2" in err and "not valid JSON" in err


def test_unusable_input_is_a_usage_error_at_its_sites(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample-01"
    r = str(tmp_path / "r")
    dreams("new", r, "--from", str(sample))
    (Path(r) / "input").mkdir(exist_ok=True)
    (Path(r) / "input" / "plan.png").write_bytes(b"not an image")
    assert dreams("build", r, "--shots", "nope") == cli.USAGE  # no such shot
    assert "unknown shot" in capsys.readouterr().err
    from plan_your_dreams.plan import vision

    with pytest.raises(runfolder.InputError):
        vision.load_page(Path(r) / "input" / "plan.png")


def test_a_broken_json_file_names_the_file_and_exits_5(run: Run, capsys: pytest.CaptureFixture) -> None:
    run.path("plan.json").write_text('{"schema": "dreams.plan/0.1",\n oops', encoding="utf-8")
    assert dreams("validate", str(run.dir)) == cli.INVALID
    out = capsys.readouterr().out
    assert "plan.json" in out and "not valid JSON" in out
    assert dreams("status", str(run.dir)) == cli.OK  # reports it instead of crashing
    assert "not valid JSON" in capsys.readouterr().out
    with pytest.raises(spec.SpecError, match=r"plan\.json"):
        run.load("plan")
    assert dreams("validate", str(run.path("plan.json"))) == cli.INVALID


def test_a_missing_blender_exits_with_the_missing_tool_code(run: Run, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("DREAMS_BLENDER", str(run.dir / "nope"))  # needs no Blender, so it runs on every machine
    assert dreams("build", str(run.dir)) == cli.MISSING == 6
    assert "Blender" in capsys.readouterr().err


def test_an_unknown_eval_is_a_usage_error_not_a_key_error(capsys: pytest.CaptureFixture) -> None:
    assert dreams("eval", "nope", "--dataset", "x") == cli.USAGE
    assert "no eval named 'nope'" in capsys.readouterr().err


def test_a_label_for_an_image_that_does_not_exist_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    labels = tmp_path / "labels.jsonl"
    assert dreams("label", str(tmp_path / "typo.png"), "good", "--labels", str(labels)) == cli.USAGE
    assert not labels.exists() and "no such image" in capsys.readouterr().err
    img = tmp_path / "a.png"
    img.write_bytes(b"not really a png")
    assert dreams("label", str(img), "bad", "--labels", str(labels)) == cli.OK
    assert len(labels.read_text(encoding="utf-8").splitlines()) == 1


def test_task_show_refuses_an_id_that_is_a_path(run: Run, capsys: pytest.CaptureFixture) -> None:
    (run.dir / "secret.json").write_text("{}", encoding="utf-8")
    assert dreams("task", "show", str(run.dir), "../secret") == cli.USAGE
    assert dreams("task", "done", str(run.dir), "x\n") == cli.USAGE
    assert "not a card id" in capsys.readouterr().err


# ---- resume and protection (stops midway, provided files, partial runs) --------------------------------------------
def stopping_stage(calls: list[str], stop_after: int) -> SimpleNamespace:
    """writes shots one by one into render/ and stops (like a budget stop) after stop_after shots on its first run."""

    def run(run: Run, **_: object) -> None:
        calls.append("run")
        for i in range(3):
            write_json(run.path("render", f"s{i}.json"), {"style": read_json(run.path("plan.json")).get("x_style")})
            if len(calls) == 1 and i + 1 == stop_after:
                raise RuntimeError("budget reached")

    return SimpleNamespace(inputs=lambda r: ["plan.json"], outputs=lambda r: ["render"], run=run)


@pytest.fixture
def render_stage(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    mod = stopping_stage(calls, stop_after=1)
    monkeypatch.setattr(stages, "STAGES", {"render": "fake"})
    monkeypatch.setattr(stages, "module", lambda name: mod)
    return calls


def test_a_stage_that_stopped_midway_runs_again(run: Run, render_stage: list[str]) -> None:
    with pytest.raises(RuntimeError):
        stages.run_stage(run, "render")
    assert run.info["stages"]["render"]["status"] == "failed"
    assert stages.run_stage(run, "render") == "ran"
    assert run.path("render", "s2.json").exists() and run.info["stages"]["render"]["status"] == "done"


def test_a_rerun_that_stops_midway_is_not_taken_for_a_hand_edit(run: Run, render_stage: list[str]) -> None:
    render_stage.append("first run done")  # skip the first-run stop
    stages.run_stage(run, "render")
    plan = read_json(run.path("plan.json"))
    plan["x_style"] = "new"
    write_json(run.path("plan.json"), plan)
    render_stage.clear()  # the next run stops after one shot
    with pytest.raises(RuntimeError):
        stages.run_stage(run, "render")
    assert stages.run_stage(run, "render") == "ran"
    assert all(read_json(run.path("render", f"s{i}.json"))["style"] == "new" for i in range(3))
    assert run.stale() == {}


def test_waiting_for_the_host_is_pending_not_failed(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    from plan_your_dreams.core.tasks import TaskPending

    def wait(run: Run, **_: object) -> None:
        raise TaskPending(["style"])

    mod = SimpleNamespace(inputs=lambda r: [], outputs=lambda r: ["style.json"], run=wait)
    monkeypatch.setattr(stages, "STAGES", {"design": "fake"})
    monkeypatch.setattr(stages, "module", lambda name: mod)
    run.path("style.json").unlink()
    with pytest.raises(TaskPending):
        stages.run_stage(run, "design")
    assert run.info["stages"]["design"]["status"] == "pending"


def test_provided_outputs_are_never_replaced_silently(run: Run, two_stages: list[str]) -> None:
    write_json(run.path("work", "a.json"), {"by": "hand"})
    assert stages.run_stage(run, "first") == "provided"
    plan = read_json(run.path("plan.json"))
    plan["x_note"] = "changed"
    write_json(run.path("plan.json"), plan)
    with pytest.raises(HandEdited):
        stages.run_stage(run, "first")
    assert read_json(run.path("work", "a.json")) == {"by": "hand"}
    assert stages.run_stage(run, "first", force=True) == "ran"


def test_someone_elses_file_among_the_outputs_is_protected(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    mod = fake_stage("design", ["plan.json"], ["work/site.json", "work/style.json"], calls)
    monkeypatch.setattr(stages, "STAGES", {"design": "fake"})
    monkeypatch.setattr(stages, "module", lambda name: mod)
    write_json(run.path("work", "site.json"), {"by": "hand"})
    with pytest.raises(HandEdited):
        stages.run_stage(run, "design")
    assert calls == []


def test_a_partial_run_is_never_done(run: Run, two_stages: list[str]) -> None:
    assert stages.run_stage(run, "first", partial=True) == "ran"
    assert run.info["stages"]["first"]["status"] == "pending"
    assert stages.run_stage(run, "first") == "ran"
    assert run.info["stages"]["first"]["status"] == "done"
