"""Shared helpers for the design tests (plain module: the tests directory is not a package)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
SAMPLE = HERE.parent.parent / "examples" / "sample-01"
PLAN_NAMES = ("studio", "railway", "lshape")


def load_plan(name: str) -> dict[str, Any]:
    path = SAMPLE / "plan.json" if name == "sample" else HERE / "plans" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))
