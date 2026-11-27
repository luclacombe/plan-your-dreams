"""One real design run on the sample brief: the designer answers both cards, the files validate, and the run stays
within the spec's $0.10. Run with DREAMS_ALLOW_PAID=1 (about 5-10 cents)."""

from __future__ import annotations

from pathlib import Path

import pytest
from design_helpers import SAMPLE

from plan_your_dreams.core import cli, stages
from plan_your_dreams.core.runfolder import new_run
from plan_your_dreams.design.space import Space
from plan_your_dreams.design.validate import furniture_errors

pytestmark = pytest.mark.paid


def test_sample_brief_designed_by_the_real_designer(tmp_path: Path) -> None:
    run = new_run(tmp_path / "sample", from_dir=str(SAMPLE), budget=0.25)
    for f in ("site.json", "style.json", "furnish.json", "shots.json"):
        run.path(f).unlink()
    assert run.path("input", "brief.md").read_text(encoding="utf-8").strip()
    assert stages.run_stage(run, "design") == "ran"
    assert stages.run_stage(run, "cameras") == "ran"
    assert {f: e for f, e in cli.spec_report(run).items() if e} == {}
    plan, furnish = run.load("plan"), run.load("furnish")
    assert furniture_errors(plan, furnish, Space(plan)) == []
    assert run.load("style")["x_source"]["brief"], "the look card should have been answered"
    assert run.path("work", "design", "topdown.png").exists()
    assert run.spent() <= 0.10
