"""Builder: the five spec files -> build/scene.blend and passes/<shot>/ (Blender).

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/03-builder.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core.runfolder import Run

NAME = "build"


def inputs(run: Run) -> list[str]:
    return ["plan.json", "site.json", "style.json", "furnish.json", "shots.json"]


def outputs(run: Run) -> list[str]:
    return ["build/scene.blend", "passes"]


def run(run: Run, **opts: Any) -> None:
    raise NotImplementedError("stage 'build' is not built yet (docs/specs/03-builder.md)")
