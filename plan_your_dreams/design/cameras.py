"""Camera planner: plan.json + furnish.json -> shots.json (at least one shot per room).

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/02-design.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run

NAME = "cameras"


def inputs(run: Run) -> list[str]:
    return ["plan.json", "furnish.json", "input/shots.json"]  # user-directed cameras, when given


def outputs(run: Run) -> list[str]:
    return ["shots.json"]


def run(run: Run, **opts: Any) -> None:
    raise NotImplementedError("stage 'cameras' is not built yet (docs/specs/02-design.md)")
