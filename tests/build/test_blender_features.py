"""Build the generic feature plan in Blender (clay, a few samples) and check what the audit found wrong: floors that
rendered black because the ground plane was level with them. Skipped when no Blender is found."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.core import stages
from plan_your_dreams.core.runfolder import Run, new_run
from plan_your_dreams.spec import checks
from tests.build.test_build_features import FEATURES

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Run:
    run = new_run(tmp_path_factory.mktemp("features") / "run", from_dir=str(FEATURES))
    assert stages.run_stage(run, "build", samples=8) == "ran"
    return run


def test_every_shot_renders_and_its_objects_are_valid(built):
    import json

    for shot in ("living_glazing", "bath_basin", "bath_shower", "store", "balcony", "hall", "bed"):
        doc = json.loads(built.path("passes", shot, "objects.json").read_text(encoding="utf-8"))
        assert spec.errors(doc, "objects") == [] and checks.objects_errors(doc) == []
        assert Image.open(built.path("passes", shot, "clay.png")).size == (960, 540)


def test_indoor_floors_are_not_black(built):
    """the ground plane used to sit level with the floors and z-fight them: the floor rendered black."""
    clay = np.asarray(Image.open(built.path("passes", "hall", "clay.png")).convert("L"), dtype=float)
    bottom = clay[-90:]  # the floor and the foot of the walls
    assert (bottom < 12).mean() < 0.02 and bottom.mean() > 90


def test_the_build_report_names_the_void_and_the_defaults(built):
    md = built.path("work", "build", "check.md").read_text(encoding="utf-8")
    assert "unassigned area" in md and "wall-hung" in md and "Not modelled by design" in md
