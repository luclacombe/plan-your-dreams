"""The stage protocol and the command line: provided files, hand edits, staleness, up-to-date skips, exit codes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from plan_your_dreams.core import cli, stages
from plan_your_dreams.core.runfolder import HandEdited, Run, read_json, write_json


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
