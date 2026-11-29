"""The CubiCasa5K converter on a hand-written two-room SVG in its format (no download)."""

from __future__ import annotations

import pytest

from plan_your_dreams.core import geom
from plan_your_dreams.synth import heldout

# 6 m x 4 m box of 20 cm walls (mitred), a partition at x = 4 m with a door, a window in the south wall.
# svg units are cm, y down; image height 600.
SVG = """<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600"><g class="Model"><g class="Floor">
<g class="Floorplan Floor-1" transform="matrix(1,0,0,1,0,0)">
 <g class="Space Bedroom"><polygon points="110,110 395,110 395,490 110,490"/></g>
 <g class="Space LivingRoom"><polygon points="405,110 690,110 690,490 405,490"/></g>
 <g class="Wall External"><polygon points="90,90 710,90 690,110 110,110"/></g>
 <g class="Wall External"><polygon points="90,510 710,510 690,490 110,490"/>
  <g class="Window Regular"><polygon points="200,510 320,510 320,490 200,490"/></g></g>
 <g class="Wall External"><polygon points="90,90 110,110 110,490 90,510"/></g>
 <g class="Wall External"><polygon points="710,90 690,110 690,490 710,510"/></g>
 <g class="Wall"><polygon points="395,110 405,110 405,490 395,490"/>
  <g class="Door Swing Beside"><polygon points="395,300 405,300 405,390 395,390"/>
   <g class="Panel Right Positive"><path d="M400,300 q-90,0 -90,90 l90,0Z"/></g></g></g>
</g></g></g></svg>"""


def test_convert_cubicasa_svg(tmp_path):
    p = tmp_path / "model.svg"
    p.write_text(SVG)
    plan, bbox = heldout.convert(p, 600.0)
    assert bbox == [90.0, 90.0, 710.0, 510.0]
    walls = {w["id"]: w for w in plan["walls"]}
    south = walls["w2"]
    assert south["kind"] == "exterior" and abs(south["thickness"] - 0.2) < 1e-6
    assert sorted([tuple(south["a"]), tuple(south["b"])]) == [(1.0, 1.0), (7.0, 1.0)]
    part = walls["w5"]
    assert part["kind"] == "interior" and abs(part["thickness"] - 0.1) < 1e-6
    win = next(o for o in plan["openings"] if o["kind"] == "window")
    a, b = geom.opening_ends(plan, win)
    assert sorted([a[0], b[0]]) == pytest.approx([2.0, 3.2])
    door = next(o for o in plan["openings"] if o["kind"] == "door")
    assert abs(door["width"] - 0.9) < 1e-6
    # hinge at svg (400, 390) -> (4.0, 2.1) m; the leaf opens towards -x: into the bedroom
    leaf = geom.door_leaf(plan, door, 90)
    assert abs(leaf.hinge[0] - 4.0) < 1e-6 and abs(leaf.hinge[1] - 2.1) < 1e-6
    assert leaf.tip[0] < 4.0
    assert door["door"]["swing"] == next(r["id"] for r in plan["rooms"] if r["kind"] == "bedroom")
    assert {r["kind"] for r in plan["rooms"]} == {"bedroom", "living"}


def _cache_with(tmp_path, item: str):
    cache = tmp_path / "cache"
    (cache / "raw" / item.replace("/", "-")).mkdir(parents=True)
    (cache / "test_order.txt").write_text(item + "\n", encoding="utf-8")
    for f in ("model.svg", "F1_scaled.png"):
        (cache / "raw" / item.replace("/", "-") / f).write_bytes(b"not the real file")
    return cache


def test_the_manifest_pins_the_splits():
    items = {k.rsplit("/", 1)[0] for k in heldout.MANIFEST}
    assert len(items) == 50 and len(heldout.MANIFEST) == 100
    assert len(heldout.SPLITS["dev"]) == 30 and len(heldout.SPLITS["heldout"]) == 20
    assert not set(heldout.SPLITS["dev"]) & set(heldout.SPLITS["heldout"])
    assert items == set(heldout.SPLITS["dev"]) | set(heldout.SPLITS["heldout"])
    assert all(len(v) == 64 for v in heldout.MANIFEST.values())


def test_a_file_that_differs_from_the_manifest_is_refused(tmp_path):
    cache = _cache_with(tmp_path, "high_quality_architectural/1191")  # a listed plan with other bytes
    with pytest.raises(heldout.Mismatch, match=r"1191/model\.svg"):
        heldout.fetch(1, cache)  # cached, so nothing is downloaded


def test_a_plan_the_manifest_does_not_list_is_not_checked(tmp_path):
    cache = _cache_with(tmp_path, "high_quality_architectural/99999")
    assert [p.name for p in heldout.fetch(1, cache)] == ["high_quality_architectural-99999"]
