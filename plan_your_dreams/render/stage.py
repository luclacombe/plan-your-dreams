"""Render: passes + style + furnishing -> render/<shot>/ (paint, judge, retry loop).

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/04-render.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run

NAME = "render"


def inputs(run: Run) -> list[str]:
    return ["passes", "style.json", "furnish.json", "shots.json"]


def outputs(run: Run) -> list[str]:
    return ["render"]


def run(run: Run, **opts: Any) -> None:
    raise NotImplementedError("stage 'render' is not built yet (docs/specs/04-render.md)")
