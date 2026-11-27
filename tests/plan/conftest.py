"""Sheets drawn at test time (nothing binary is committed): the sample's plan in two styles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from plan_your_dreams.synth.sheets import write_sheet

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PLAN = ROOT / "examples" / "sample-01" / "plan.json"
SPECS = ROOT / "evals" / "plan" / "specs"


def draw(out_dir: Path, plan_path: Path, style: str, perturb: str = "none", seed: int = 1) -> tuple[Path, dict]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    png = out_dir / f"{plan_path.stem}-{style}-{perturb}.png"
    write_sheet(plan, png, style=style, perturb=perturb, seed=seed)
    return png, json.loads(png.with_suffix(".truth.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def sheets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, dict[str, Any]]]:
    d = tmp_path_factory.mktemp("sheets")
    return {
        "solid": draw(d, SAMPLE_PLAN, "solid"),
        "hatched-rotate": draw(d, SAMPLE_PLAN, "hatched", "rotate"),
        "grey": draw(d, SPECS / "threebed.json", "grey"),
    }
