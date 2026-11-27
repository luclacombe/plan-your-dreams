"""Fixtures for the design component: the hand-made plans under tests/design/plans and scratch runs made from them."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from design_helpers import HERE, PLAN_NAMES, SAMPLE, load_plan

from plan_your_dreams.core.runfolder import Run, new_run


@pytest.fixture(params=("sample", *PLAN_NAMES))
def any_plan(request: pytest.FixtureRequest) -> tuple[str, dict[str, Any]]:
    return request.param, load_plan(request.param)


@pytest.fixture
def make_run(tmp_path: Path) -> Callable[..., Run]:
    """a scratch run holding only a plan (and optionally a brief): the design stages write everything else."""
    n = {"i": 0}

    def make(
        plan: str = "studio", brief: str | None = None, executor: str = "openrouter", budget: float | None = 1.0
    ) -> Run:
        n["i"] += 1
        run = new_run(tmp_path / f"run{n['i']}", executor=executor, budget=budget)
        run.path("plan.json").write_text(json.dumps(load_plan(plan), indent=1), encoding="utf-8")
        if brief is not None:
            (run.path("input")).mkdir(exist_ok=True)
            run.path("input", "brief.md").write_text(brief, encoding="utf-8")
        return run

    return make


@pytest.fixture
def sample_run(tmp_path: Path) -> Run:
    """the sample apartment with its style, furniture, site and shots removed: design and cameras redo them."""
    run = new_run(tmp_path / "sample", from_dir=str(SAMPLE), budget=1.0)
    for f in ("site.json", "style.json", "furnish.json", "shots.json"):
        run.path(f).unlink()
    run.path("input", "brief.md").unlink()  # the sample's brief would make the designer cards fire
    return run


def copy_plan(run: Run, name: str) -> None:
    shutil.copyfile(HERE / "plans" / f"{name}.json", run.path("plan.json"))
