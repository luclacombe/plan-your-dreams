"""Report: render results -> report/report.pdf and report/review.html.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/05-report-and-packaging.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run

NAME = "report"


def inputs(run: Run) -> list[str]:
    return ["render", "shots.json", "plan.json"]


def outputs(run: Run) -> list[str]:
    return ["report/report.pdf", "report/review.html"]


def run(run: Run, **opts: Any) -> None:
    raise NotImplementedError("stage 'report' is not built yet (docs/specs/05-report-and-packaging.md)")
