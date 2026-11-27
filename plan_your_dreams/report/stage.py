"""Report: render results -> report/report.pdf and report/review.html.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/05-report-and-packaging.md. No model calls and no network: it only reads the run folder.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.report import data, pdf, review

NAME = "report"


def inputs(run: Run) -> list[str]:
    # style.json is optional: the report shows its name when it exists
    return ["render", "shots.json", "plan.json", "style.json"]


def outputs(run: Run) -> list[str]:
    return ["report/report.pdf", "report/review.html"]


def run(run: Run, **opts: Any) -> None:
    d = data.collect(run)
    pdf.write_pdf(d, run.path("report", "report.pdf"))
    review.write_review(d, run.dir, run.path("report", "review.html"))
