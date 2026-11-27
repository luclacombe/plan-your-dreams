"""Plan reading: the floor plan image or PDF -> plan.json.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/01-plan-reading.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run

NAME = "plan"


def inputs(run: Run) -> list[str]:
    return [p for p in [run.info.get("inputs", {}).get("plan")] if p]


def outputs(run: Run) -> list[str]:
    return ["plan.json"]


def run(run: Run, **opts: Any) -> None:
    raise NotImplementedError("stage 'plan' is not built yet (docs/specs/01-plan-reading.md)")
