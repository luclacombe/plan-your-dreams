"""judge-calibration against fake models: metrics, AUC, and the prompt hash the stage stamps."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import SHOT, FakeModels, verdict

from plan_your_dreams.core import evals as core_evals
from plan_your_dreams.core import stages
from plan_your_dreams.core.runfolder import Run, read_json
from plan_your_dreams.render import evals, judge


def test_judge_calibration_on_a_tiny_dataset(
    frun: Run, models: FakeModels, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evals, "WORKERS", 1)  # judge calls in label order, so the queued verdicts match
    models.verdicts = [verdict(("minor", "object", "changed", "plant"))]
    stages.run_stage(frun, "render", cap=1)
    folder = frun.path("render", SHOT)
    # a second, different paint for the bad label
    (folder / "paints" / "x.png").write_bytes((frun.path("passes", SHOT, "id.png")).read_bytes())
    paints = sorted((folder / "paints").glob("*.png"))
    labels = []
    for p, v in zip(paints, ("good", "bad"), strict=True):
        labels.append(core_evals.add_label(tmp_path / "l.jsonl", p, v))
    data = tmp_path / "dataset"
    evals.make_dataset(data, [(folder, frun.path("passes", SHOT, "clay.png"))], labels)
    models.verdicts = [verdict(score=8), verdict(("major", "object", "added", ""), score=3)]
    result, path = core_evals.run_eval("judge-calibration", data, root=tmp_path / "evals")
    m = result["metrics"]
    assert m["n"] == 2 and m["keeps_good"] == 1.0 and m["passes_bad"] == 0.0 and m["auc_score"] == 1.0
    assert result["prompts"] == {"judge": judge.prompt_sha256()} and result["dataset"]["public"] is False
    assert read_json(path)["models"] == {"judge": "google/gemini-4-argon"}
    assert read_json(folder / "result.json")["judge"]["prompt_sha256"] == judge.prompt_sha256()
    # a rerun reuses the earlier run's verdicts (same inputs, same hash): no new calls, same numbers
    first = next((tmp_path / "evals" / "runs").iterdir())
    first.rename(first.with_name("judge-calibration-earlier"))
    models.verdicts = []
    again, _ = core_evals.run_eval("judge-calibration", data, root=tmp_path / "evals")
    assert again["cost_usd"] == 0 and again["metrics"]["auc_score"] == 1.0 and again["metrics"]["seeded_verdicts"] == 2


def test_auc() -> None:
    assert evals.auc([(8, True), (3, False)]) == 1.0
    assert evals.auc([(5, True), (5, False)]) == 0.5
    assert evals.auc([(5, True)]) is None
