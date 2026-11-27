"""Design: plan.json + the brief -> site.json, style.json, furnish.json.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/02-design.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run

NAME = "design"


def inputs(run: Run) -> list[str]:
    return ["plan.json", "input/brief.md", "input/refs"]


def outputs(run: Run) -> list[str]:
    return ["site.json", "style.json", "furnish.json"]


def run(run: Run, **opts: Any) -> None:
    raise NotImplementedError("stage 'design' is not built yet (docs/specs/02-design.md)")
