"""The dev set's sheets stay put when a layout is added: a redrawn sheet would change the dataset and miss the cache."""

from __future__ import annotations

import json
from pathlib import Path

from plan_your_dreams.synth.sheets import dev_manifest


def test_new_spec_leaves_listed_sheets_alone(tmp_path: Path) -> None:
    specs = [tmp_path / f"{n}.json" for n in ("alpha", "beta", "gamma")]
    first = dev_manifest(specs[:2])
    fixed: dict[str, list[list[str]]] = {}
    for sp, style, perturb in first:
        fixed.setdefault(sp.stem, []).append([style, perturb])
    again = dev_manifest(specs, json.loads(json.dumps(fixed)))
    assert [s for s in again if s[0].stem != "gamma"] == first  # alpha, beta unchanged
    assert len([s for s in again if s[0].stem == "gamma"]) == 2
    early = dev_manifest([tmp_path / "aardvark.json", *specs[:2]], fixed)  # a new name that sorts first
    assert [s for s in early if s[0].stem != "aardvark"] == first
