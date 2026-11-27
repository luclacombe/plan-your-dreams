"""The example run folders must match the contracts (schemas + cross-file checks)."""
import json
from pathlib import Path

import pytest

from pyd import spec
from pyd.spec import checks

EXAMPLES = sorted(p for p in (Path(__file__).parent.parent / "examples").iterdir() if p.is_dir())


def load(d, name):
    p = d / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


@pytest.mark.parametrize("d", EXAMPLES, ids=lambda d: d.name)
def test_schemas(d):
    for f in sorted(d.glob("*.json")):
        assert spec.errors(json.loads(f.read_text())) == [], f.name


@pytest.mark.parametrize("d", EXAMPLES, ids=lambda d: d.name)
def test_cross_checks(d):
    plan, furnish, shots = load(d, "plan"), load(d, "furnish"), load(d, "shots")
    assert checks.plan_errors(plan) == []
    if furnish:
        assert checks.furnish_errors(plan, furnish) == []
    if shots:
        assert checks.shots_errors(plan, shots, furnish) == []


def test_schema_names():
    for n in spec.NAMES:
        assert spec.schema(n)["properties"]["schema"]["const"] == f"pyd.{n}/0.1"
