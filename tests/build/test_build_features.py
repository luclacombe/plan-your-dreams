"""Builder fixes found by an independent audit of a built model, on a generic feature plan (no Blender needed).

The plan is `tests/fixtures/build-features`: a small flat with a glazed facade, a balcony with a glass railing and a
privacy screen, a bathroom, a storage room and one indoor area that no room covers.
"""

from __future__ import annotations

import copy
import json

import pytest
from shapely.geometry import Polygon

from plan_your_dreams.build import check
from plan_your_dreams.build.scene import GROUND_GAP, OUTDOOR_STEP, Obj, build_scene
from plan_your_dreams.core import geom
from tests.conftest import FIXTURES

FEATURES = FIXTURES / "build-features"


def load() -> dict:
    return {
        n: json.loads((FEATURES / f"{n}.json").read_text(encoding="utf-8"))
        for n in ("plan", "site", "style", "furnish", "shots")
    }


@pytest.fixture(scope="module")
def specs() -> dict:
    return load()


@pytest.fixture(scope="module")
def scene(specs):
    return build_scene(specs)


def find(scene, **want) -> list[Obj]:
    return [o for o in scene.objects if all(getattr(o, k) == v for k, v in want.items())]


def zrange(o: Obj) -> tuple[float, float]:
    zs = [v[2] for m in o.meshes() for v in m[0]]
    return min(zs), max(zs)


def checked(specs: dict, scene=None) -> dict:
    return check.check(geom.normalize(specs["plan"])["plan"], scene or build_scene(specs))


# ---- 1. the ground plane --------------------------------------------------------------------------------------------
def floor_tops(scene) -> list[float]:
    return [zrange(o)[1] for o in scene.objects if o.kind == "floor" and o.spec == "plan"]


@pytest.mark.parametrize("level", [None, 0, 1, 2, 4])
def test_the_ground_is_always_below_every_floor_top(specs, level):
    s = copy.deepcopy(specs)
    if level is None:
        del s["plan"]["storey"]["floor_level"]
    else:
        s["plan"]["storey"]["floor_level"] = level
    sc = build_scene(s)
    ground = zrange(find(sc, ref="ground")[0])[1]
    assert sc.world["ground"] == ground
    assert ground <= -(OUTDOOR_STEP + GROUND_GAP) + 1e-9
    assert all(t > ground + GROUND_GAP / 2 for t in floor_tops(sc))  # indoor floors (0) and outdoor floors (-0.1)
    assert min(floor_tops(sc)) == pytest.approx(-OUTDOOR_STEP)  # the balcony floor is a step down and shows


def test_an_unknown_storey_puts_the_ground_one_storey_down_and_says_so(specs):
    s = copy.deepcopy(specs)
    del s["plan"]["storey"]["floor_level"]
    sc = build_scene(s)
    assert sc.world["ground"] == pytest.approx(-(2.6 + 0.3))
    assert any("storey unknown" in w and "floor_level" in w for w in sc.warnings)
    res = checked(s, sc)
    assert any("storey unknown" in n for n in res["notes"])
    assert "storey unknown" in check.markdown(res)
    assert not any("storey unknown" in w for w in build_scene(specs).warnings)  # a known storey is not noted


def test_a_ground_level_home_keeps_the_ground_below_its_floors(specs):
    s = copy.deepcopy(specs)
    s["plan"]["storey"]["floor_level"] = 0
    assert build_scene(s).world["ground"] < -OUTDOOR_STEP


def test_the_build_check_reports_a_ground_level_with_a_floor(specs):
    sc = copy.copy(build_scene(specs))
    sc.world = {"ground": 0.0}
    assert any(m.startswith("ground:") for m in checked(specs, sc)["mismatches"])


# ---- 2. indoor voids ------------------------------------------------------------------------------------------------
def test_an_indoor_area_in_no_room_gets_a_bare_floor_and_ceiling(specs, scene):
    floors, ceilings = find(scene, ref="unassigned0", kind="floor"), find(scene, ref="unassigned0", kind="ceiling")
    assert len(floors) == len(ceilings) == 1
    area = Polygon([(v[0], v[1]) for v in floors[0].meshes()[0][0] if v[2] > -0.005]).convex_hull.area
    assert area == pytest.approx(0.9 * 2.8, abs=0.05)
    assert zrange(floors[0])[1] == pytest.approx(0.0) and zrange(ceilings[0])[0] == pytest.approx(2.6)
    assert not find(scene, ref="unassigned1")  # one void, not a scatter of slivers


def test_the_build_check_flags_the_void_with_its_area(specs):
    res = checked(specs)
    assert len(res["voids"]) == 1 and res["voids"][0]["m2"] == pytest.approx(2.52, abs=0.05)
    msg = next(m for m in res["mismatches"] if m.startswith("unassigned area"))
    assert "2.5" in msg and "no room" in msg
    assert "Unassigned indoor area" in check.markdown(res)


def test_a_room_that_covers_the_void_removes_it(specs):
    s = copy.deepcopy(specs)
    store = next(r for r in s["plan"]["rooms"] if r["id"] == "store")
    store["polygon"] = [[5.05, 3.1], [7.9, 3.1], [7.9, 5.9], [5.05, 5.9]]
    res = checked(s)
    assert res["voids"] == [] and not any("unassigned" in m for m in res["mismatches"])


def test_a_column_or_shaft_in_the_gap_is_not_a_void(specs):
    s = copy.deepcopy(specs)
    s["plan"]["x_structure"] = [
        {
            "id": "sh",
            "kind": "shaft",
            "room": "outside",
            "box": {"at": [7.45, 4.5], "size": [2.8, 0.9, 2.6], "facing": 0},
        }
    ]
    assert checked(s)["voids"] == []


# ---- 7. build check additions ---------------------------------------------------------------------------------------
def test_a_room_with_no_door_is_reported(specs):
    s = copy.deepcopy(specs)
    s["plan"]["openings"] = [o for o in s["plan"]["openings"] if o["id"] != "d_bath"]
    msgs = checked(s)["mismatches"]
    assert any(m.startswith("room bath") and "no door" in m for m in msgs)
    assert not any(m.startswith("room hall") for m in msgs)
    assert not any(m.startswith("room balcony") for m in msgs)  # reached by the glass door


def test_a_door_with_both_sides_outdoors_is_reported(specs):
    s = copy.deepcopy(specs)
    s["plan"]["walls"].append(
        {"id": "w_void", "a": [7.45, 3.1], "b": [7.45, 5.9], "thickness": 0.1, "kind": "interior"}
    )  # a wall across the void, with a door in it: both its sides are in no room
    s["plan"]["openings"].append(
        {"id": "d_nowhere", "wall": "w_void", "kind": "door", "at": 1.4, "width": 0.8, "height": 2.1, "sill": 0,
         "door": {"hinge": "a", "swing": "outside"}}
    )  # fmt: skip
    msgs = "\n".join(checked(s)["mismatches"])
    assert "door d_nowhere: both sides are outdoors" in msgs and "unassigned indoor area" in msgs


def test_unbuilt_plan_items_are_listed(specs, scene):
    res = checked(specs)
    assert res["unbuilt"] == [] and res["not_modelled"] == {"socket": 1}
    broken = copy.copy(scene)
    broken.objects = [o for o in scene.objects if o.ref not in ("basin", "cl_hall")]
    res = checked(specs, broken)
    assert {(u["kind"], u["id"]) for u in res["unbuilt"]} == {("basin", "basin"), ("ceiling_light", "cl_hall")}
    md = check.markdown(res)
    assert "Plan items not built" in md and "basin basin" in md and "Not modelled by design: 1 socket" in md


def test_questions_that_hold_an_entry_back_are_reported(specs):
    s = copy.deepcopy(specs)
    s["plan"]["questions"] = [
        {"id": "q1", "text": "Is there a door to the store?", "impact": 0.5, "source": "reader",
         "proposal": {"list": "openings", "item": {"id": "o_x", "kind": "door"}}}
    ]  # fmt: skip
    res = checked(s)
    assert res["held_back"] and "q1" in res["held_back"][0]
    assert "Held back until confirmed" in check.markdown(res)
