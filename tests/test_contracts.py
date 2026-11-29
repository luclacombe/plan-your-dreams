"""Contracts: generated schemas are committed as generated, and every example and fixture matches them."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.spec import checks

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted(p for p in (ROOT / "examples").iterdir() if p.is_dir())
PASSES = ROOT / "tests" / "fixtures" / "passes-minimal" / "synthetic_living"
RENDER = ROOT / "tests" / "fixtures" / "render-minimal" / "synthetic_living"


def _tool(name: str):
    sp = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def test_committed_schemas_are_generated() -> None:
    for name, text in _tool("gen_schemas").files().items():
        assert (ROOT / "plan_your_dreams" / "spec" / name).read_text(encoding="utf-8") == text, (
            f"{name} is stale: run `uv run python tools/gen_schemas.py`"
        )


def test_schema_tags() -> None:
    for n in spec.NAMES:
        assert spec.tag(n) == f"dreams.{n}/0.1"


@pytest.mark.parametrize("d", EXAMPLES, ids=lambda d: d.name)
def test_examples_match_schemas(d: Path) -> None:
    for f in sorted(d.glob("*.json")):
        assert spec.errors(json.loads(f.read_text(encoding="utf-8"))) == [], f.name


@pytest.mark.parametrize("d", EXAMPLES, ids=lambda d: d.name)
def test_examples_pass_cross_checks(d: Path) -> None:
    load = lambda n: json.loads((d / f"{n}.json").read_text(encoding="utf-8")) if (d / f"{n}.json").exists() else None
    plan, furnish, shots = load("plan"), load("furnish"), load("shots")
    assert checks.plan_errors(plan) == []
    if furnish:
        assert checks.furnish_errors(plan, furnish) == []
    if shots:
        assert checks.shots_errors(plan, shots, furnish) == []


def test_unknown_field_is_an_error_but_x_fields_are_allowed(sample: dict) -> None:
    plan = sample["plan"]
    plan["rooms"][0]["colour"] = "red"
    assert any("colour" in e for e in spec.errors(plan))
    del plan["rooms"][0]["colour"]
    plan["rooms"][0]["x_colour"] = "red"
    assert spec.errors(plan) == []


def test_unknown_schema_tag() -> None:
    with pytest.raises(spec.SpecError):
        spec.validate({"schema": "other.plan/0.1"})


def test_kinds_parts_are_used_by_the_schema() -> None:
    k = spec.kinds()
    assert "fridge" in k["tall_unit"]["parts"] and k["kitchen_run"]["parts"] == []
    assert k["sofa"]["category"] == "furniture" and k["sink"]["category"] == "fixture"


# ---- the shared fixtures -------------------------------------------------------------------------------------------
def _pixels(path: Path, color: list[int]) -> int:
    return int(np.all(np.array(Image.open(path).convert("RGB")) == color, axis=-1).sum())


def test_passes_fixture_is_valid_and_has_its_cases() -> None:
    doc = spec.load(PASSES / "objects.json", "objects")
    assert checks.objects_errors(doc) == []
    by = {o["name"]: o for o in doc["objects"]}
    for f in doc["files"].values():
        assert (PASSES / f).exists()
    # glass: hidden in id, shown in id_glass
    g = by["glass win_living_w"]
    assert _pixels(PASSES / "id.png", g["color"]) == 0 < _pixels(PASSES / "id_glass.png", g["color"])
    # a part that is in frame but fully hidden
    oven = by["kitchen_tall oven"]
    assert 0 <= oven["bbox"][0] < oven["bbox"][2] <= 1 and _pixels(PASSES / "id.png", oven["color"]) == 0
    assert _pixels(PASSES / "id.png", by["kitchen_tall fridge"]["color"]) > 0
    # a door leaf running off the frame keeps its unclipped bbox
    assert by["door leaf d_living"]["bbox"][0] < 0
    # depth is 16 bit
    assert Image.open(PASSES / "depth.png").mode.startswith("I")


def test_render_fixture_is_valid() -> None:
    result = spec.load(RENDER / "result.json", "result")
    assert (RENDER / result["chosen"]).exists()


def test_output_schema_is_self_contained_and_untagged() -> None:
    out = spec.output_schema("verdict")
    assert "$ref" not in json.dumps(out) and "$defs" not in out and "schema" not in out["properties"]
    import jsonschema

    answer = {
        "verdict": "fail",
        "score": 4,
        "faint_items_wrong": [],
        "problems": [{"severity": "major", "part": "building", "type": "missing", "item": "", "text": "no window"}],
    }
    jsonschema.Draft202012Validator(out).validate(answer)


def test_output_schema_drops_keywords_providers_reject() -> None:
    text = json.dumps(spec.output_schema("style"))
    assert "propertyNames" not in text and "patternProperties" not in text


# ---- a spec file is checked against its own schema whether or not it says which ------------------------------------
def test_the_id_pattern_rejects_a_trailing_newline_and_anything_else() -> None:
    assert spec.id_errors("living_2") == []
    for bad in ("id\n", "Id", "", "-a", "a b", "../x", "a/b"):
        assert spec.id_errors(bad), repr(bad)
    assert spec.errors({"schema": "dreams.label/0.1", "image_sha256": "a" * 64 + "\n"}, "label")  # sha256 too


def test_the_five_spec_files_are_always_validated(tmp_path: Path) -> None:
    from plan_your_dreams.core.runfolder import new_run, write_json

    run = new_run(tmp_path / "run", from_dir=str(ROOT / "examples" / "sample-01"))
    shots = json.loads(run.path("shots.json").read_text(encoding="utf-8"))
    del shots["schema"]
    shots["shots"][0]["id"] = "../../../escaped"
    write_json(run.path("shots.json"), shots)
    with pytest.raises(spec.SpecError):
        run.load("shots")  # without the key the file used to load unchecked, and the id became a path
    with pytest.raises(spec.SpecError):
        run.save("shots.json", shots)
    shots["schema"] = "dreams.shots/0.1"
    shots["shots"][0]["id"] = "living\n"
    with pytest.raises(spec.SpecError):
        run.save("shots", shots)
    run.path("plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(spec.SpecError):
        run.load("plan")
