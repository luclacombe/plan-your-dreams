"""Plan reading: the floor plan image or PDF -> plan.json.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/01-plan-reading.md. Diagnostics (card images and answers, overlay.png, report.md) go to
work/plan/; they are not outputs, so they never decide whether the stage is up to date.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.plan import pipeline
from plan_your_dreams.plan import report as rep
from plan_your_dreams.spec import checks

NAME = "plan"
WORK = "work/plan"


def inputs(run: Run) -> list[str]:
    return [p for p in [run.info.get("inputs", {}).get("plan")] if p]


def outputs(run: Run) -> list[str]:
    return ["plan.json"]


def run(run: Run, **opts: Any) -> None:
    """opts: page (PDF page, default 1), symbols (read fixtures and points, default True)."""
    src = inputs(run)
    if not src:
        raise FileNotFoundError("no floor plan in this run: create it with `dreams new <run> --plan <image or pdf>`")
    res = pipeline.read_plan(run, src[0], WORK, page=int(opts.get("page") or 1), symbols=opts.get("symbols", True))
    plan = res.reading.plan
    rep.overlay(res, run.path(WORK, "overlay.png"))
    run.path(WORK, "report.md").write_text(rep.markdown(res), encoding="utf-8")
    errs = checks.plan_errors(plan)
    if errs:
        raise spec.SpecError("plan.json", [*errs, f"see {WORK}/report.md and overlay.png"])
    run.save("plan.json", plan)
