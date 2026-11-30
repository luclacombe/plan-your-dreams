"""Builder fixes found by an independent audit of a built model, on a generic feature plan (no Blender needed).

The plan is `tests/fixtures/build-features`: a small flat with a glazed facade, a balcony with a glass railing and a
privacy screen, a bathroom, a storage room and one indoor area that no room covers.
"""

from __future__ import annotations

import copy
import json

import pytest
from shapely.geometry import Polygon

from plan_your_dreams.build import check, colors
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
    assert area == pytest.approx(0.85 * 2.5, abs=0.05)
    assert zrange(floors[0])[1] == pytest.approx(0.0) and zrange(ceilings[0])[0] == pytest.approx(2.6)
    assert not find(scene, ref="unassigned1")  # one void, not a scatter of slivers


def test_the_build_check_flags_the_void_with_its_area(specs):
    res = checked(specs)
    assert len(res["voids"]) == 1 and res["voids"][0]["m2"] == pytest.approx(2.125, abs=0.05)
    msg = next(m for m in res["mismatches"] if m.startswith("unassigned area"))
    assert "2.1" in msg and "no room" in msg
    assert "Unassigned indoor area" in check.markdown(res)


def test_a_room_that_covers_the_void_removes_it(specs):
    s = copy.deepcopy(specs)
    store = next(r for r in s["plan"]["rooms"] if r["id"] == "store")
    store["polygon"] = [[5.05, 3.4], [7.9, 3.4], [7.9, 5.9], [5.05, 5.9]]
    res = checked(s)
    assert res["voids"] == [] and not any("unassigned" in m for m in res["mismatches"])


def test_a_column_or_shaft_in_the_gap_is_not_a_void(specs):
    s = copy.deepcopy(specs)
    s["plan"]["x_structure"] = [
        {
            "id": "sh",
            "kind": "shaft",
            "room": "outside",
            "box": {"at": [7.475, 4.65], "size": [2.5, 0.85, 2.6], "facing": 0},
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
        {"id": "w_void", "a": [7.475, 3.4], "b": [7.475, 5.9], "thickness": 0.1, "kind": "interior"}
    )  # a wall across the void, with a door in it: both its sides are in no room
    s["plan"]["openings"].append(
        {"id": "d_nowhere", "wall": "w_void", "kind": "door", "at": 1.25, "width": 0.8, "height": 2.1, "sill": 0,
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


# ---- 3. fixtures as they really are ---------------------------------------------------------------------------------
def fixture_z(scene, ref: str, part: str | None = None) -> tuple[float, float]:
    objs = [o for o in find(scene, ref=ref) if part is None or o.part == part]
    assert objs, f"{ref} {part}"
    return min(zrange(o)[0] for o in objs), max(zrange(o)[1] for o in objs)


def with_fixture(specs: dict, ref: str, **changes) -> dict:
    s = copy.deepcopy(specs)
    f = next(f for f in s["plan"]["fixtures"] if f["id"] == ref)
    box = changes.pop("box", {})
    f["box"].update(box)
    f.update(changes)
    return s


def test_a_basin_with_no_hint_is_wall_hung_with_a_mirror_where_a_mirror_light_serves_it(specs, scene):
    body = next(o for o in find(scene, ref="basin") if o.part is None)
    assert zrange(body)[0] == pytest.approx(0.85 - 0.2) and zrange(body)[1] == pytest.approx(0.85)  # floor clear below
    mirror = find(scene, ref="basin", part="mirror")
    assert len(mirror) == 1 and zrange(mirror[0])[0] > 0.85 + 0.15  # above the worktop, on the wall
    assert any(w.startswith("basin basin: built wall-hung") for w in scene.warnings)  # the default is in the report


def test_a_basin_gets_no_mirror_without_a_mirror_light(specs):
    s = copy.deepcopy(specs)
    s["plan"]["points"] = [p for p in s["plan"]["points"] if p["id"] != "ml_bath"]
    assert not find(build_scene(s), ref="basin", part="mirror")


def test_a_basin_the_plan_calls_a_pedestal_or_raises_keeps_the_plan(specs):
    s = with_fixture(specs, "basin", desc="a pedestal basin")
    assert fixture_z(build_scene(s), "basin")[0] == pytest.approx(0.0)
    s = with_fixture(specs, "basin", box={"z": 0.65, "size": [0.6, 0.45, 0.2]})
    sc = build_scene(s)
    assert fixture_z(sc, "basin")[0] == pytest.approx(0.65) and not any("basin basin" in w for w in sc.warnings)


def test_a_toilet_is_wall_hung_by_default_and_the_report_says_so(specs, scene):
    bowl = fixture_z(scene, "toilet", "bowl")
    assert bowl[0] >= 0.15 and bowl[1] == pytest.approx(0.36)  # hangs clear of the floor
    assert fixture_z(scene, "toilet", "cistern")[1] == pytest.approx(1.15)  # concealed cistern in a pre-wall
    assert any(w.startswith("toilet toilet: built wall-hung") and "no hint" in w for w in scene.warnings)
    assert "wall-hung" in check.markdown(checked(specs, scene))


def test_a_toilet_follows_the_plan_when_it_says_how_it_stands(specs):
    s = with_fixture(specs, "toilet", desc="a close-coupled floor-standing toilet")
    sc = build_scene(s)
    assert fixture_z(sc, "toilet", "bowl")[0] == pytest.approx(0.02) and not any(
        "toilet toilet" in w for w in sc.warnings
    )
    s = with_fixture(specs, "toilet", desc="a wall-hung toilet")
    sc = build_scene(s)
    assert fixture_z(sc, "toilet", "bowl")[0] >= 0.15 and not any("toilet toilet" in w for w in sc.warnings)
    s = copy.deepcopy(specs)
    s["site"]["dwelling"] = "house"  # no hint and not an apartment: no default to wall-hung
    assert fixture_z(build_scene(s), "toilet", "bowl")[0] == pytest.approx(0.02)


def test_a_ventilation_unit_hangs_on_the_wall_at_its_height(specs, scene):
    lo, hi = fixture_z(scene, "vent")
    assert lo == pytest.approx(1.2) and hi >= 1.2 + 0.8  # the default height; the box height and duct stubs above it
    assert any(w.startswith("vent vent: built wall-mounted at 1.2") for w in scene.warnings)
    s = with_fixture(specs, "vent", box={"z": 1.5})
    sc = build_scene(s)
    assert fixture_z(sc, "vent")[0] == pytest.approx(1.5) and not any(w.startswith("vent vent") for w in sc.warnings)


def test_a_boiler_with_no_ventilation_words_stays_on_the_floor(specs):
    s = with_fixture(specs, "vent", desc="a gas boiler")
    assert fixture_z(build_scene(s), "vent")[0] == pytest.approx(0.0)


def test_a_washer_with_a_dryer_on_top_is_two_units(specs, scene):
    (washer,) = [o for o in find(scene, ref="washer")]
    assert len(washer.pieces) == 4  # two bodies, two drum doors
    assert fixture_z(scene, "washer")[1] == pytest.approx(0.85 * 2 + 0.01)
    # a tall box is the pair: two units that together fill it
    s = with_fixture(specs, "washer", desc="a washer and dryer tower", box={"size": [0.6, 0.6, 1.7]})
    assert fixture_z(build_scene(s), "washer") == (0.0, pytest.approx(1.7 + 0.01))
    # a plain washer is one unit
    s = with_fixture(specs, "washer", desc="a washing machine")
    assert len(find(build_scene(s), ref="washer")[0].pieces) == 2


def test_a_shower_has_a_tray_and_a_glass_screen(scene):
    tray, glass = fixture_z(scene, "shower", "tray"), find(scene, ref="shower", part="glass")
    assert tray[1] == pytest.approx(0.05) and len(glass) == 1 and glass[0].glass
    assert zrange(glass[0])[1] == pytest.approx(2.0)


# ---- 4. glazing -----------------------------------------------------------------------------------------------------
def xr(o: Obj) -> tuple[float, float]:
    xs = [v[0] for m in o.meshes() for v in m[0]]
    return min(xs), max(xs)


def test_floor_to_ceiling_glazing_has_thin_frames_and_no_wall_under_it(scene):
    (frame,) = find(scene, ref="win_a", kind="window_frame")
    (glass,) = find(scene, ref="win_a", kind="glass")
    assert zrange(frame) == (pytest.approx(0.0), pytest.approx(2.6))  # sill 0, head at the ceiling
    assert zrange(glass) == (pytest.approx(0.0), pytest.approx(2.56))  # glass from the floor to the head bar
    assert xr(frame) == (pytest.approx(0.3), pytest.approx(2.5))
    jamb = min(
        xr(Obj("x", None, "x", "x", pieces=[p]))[1] - xr(Obj("x", None, "x", "x", pieces=[p]))[0] for p in frame.pieces
    )
    assert jamb == pytest.approx(0.03)  # the thinnest piece is a mullion (3 cm); jambs and head are 4 cm
    assert len(frame.pieces) == 4  # two jambs, the head, one mullion: 2.2 m of glass is two panes
    skins = [o for o in find(scene, kind="wall") if o.opening == "win_a"]
    assert not [o for o in skins if o.part == "lintel"]  # the head is the top of the wall
    below = [o for o in skins if o.part == "sill"]  # only the step down to the balcony floor, outside
    assert below and all(o.room == "balcony" and zrange(o) == (pytest.approx(-0.1), pytest.approx(0.0)) for o in below)


def test_a_window_with_a_sill_keeps_wall_below_and_above_and_a_bottom_bar(scene):
    (frame,) = find(scene, ref="win_bed", kind="window_frame")
    (glass,) = find(scene, ref="win_bed", kind="glass")
    assert zrange(frame) == (pytest.approx(0.9), pytest.approx(2.1))
    assert zrange(glass) == (pytest.approx(0.94), pytest.approx(2.06))  # inside the bottom and top bars
    assert len(frame.pieces) == 4  # two jambs, head, bottom bar: 1.4 m is one pane
    parts = {o.part: zrange(o) for o in find(scene, kind="wall") if o.opening == "win_bed" and o.room == "bedroom"}
    assert parts["sill"] == (pytest.approx(0.0), pytest.approx(0.9)) and parts["lintel"][0] == pytest.approx(2.1)


def test_a_glass_door_in_the_glazing_is_a_door_panel_with_a_sash_and_a_handle(scene):
    (frame,) = find(scene, ref="gd", kind="window_frame")
    (glass,) = find(scene, ref="gd", kind="glass")
    assert glass.glass and find(scene, ref="win_a", kind="glass")[0].glass
    assert zrange(frame) == (pytest.approx(0.0), pytest.approx(2.3))
    # glass inside the sash: 4 cm frame + 5 cm stiles at the sides, 10 cm bottom rail, 4 + 5 cm at the top
    assert xr(glass) == (pytest.approx(2.5 + 0.09), pytest.approx(3.4 - 0.09))
    assert zrange(glass) == (pytest.approx(0.1), pytest.approx(2.3 - 0.09))
    handles = [p for p in frame.pieces if p.color == (0.07, 0.07, 0.08)]
    assert len(handles) == 2  # one each side of the leaf
    assert all(min(v[2] for v in p.mesh[0]) > 0.85 and max(v[2] for v in p.mesh[0]) < 1.2 for p in handles)
    # it sits flush in the facade next to the window: the frames meet at x 2.5 and 3.4
    assert xr(find(scene, ref="win_a", kind="window_frame")[0])[1] == pytest.approx(2.5)
    assert xr(find(scene, ref="win_b", kind="window_frame")[0])[0] == pytest.approx(3.4)


def test_an_opening_taller_than_its_wall_stops_at_the_wall_top(specs):
    s = copy.deepcopy(specs)
    next(o for o in s["plan"]["openings"] if o["id"] == "win_a")["height"] = 4.0
    sc = build_scene(s)
    assert zrange(find(sc, ref="win_a", kind="window_frame")[0])[1] == pytest.approx(2.6)


# ---- 6. heights -----------------------------------------------------------------------------------------------------
def test_door_frames_and_leaves_use_the_openings_height(specs, scene):
    assert zrange(find(scene, ref="d_front", kind="door_frame")[0])[1] == pytest.approx(2.2)
    assert zrange(find(scene, ref="d_living", kind="door_frame")[0])[1] == pytest.approx(2.1)
    leaf_top = lambda sc, oid: max(v[2] for p in sc.shots["hall"]["leaf_pieces"][oid] for v in p.mesh[0])
    assert leaf_top(scene, "d_front") == pytest.approx(2.2 - 0.05)
    assert leaf_top(scene, "d_living") == pytest.approx(2.1 - 0.05)
    s = copy.deepcopy(specs)
    next(o for o in s["plan"]["openings"] if o["id"] == "d_living")["height"] = 2.4
    assert zrange(find(build_scene(s), ref="d_living", kind="door_frame")[0])[1] == pytest.approx(2.4)


def test_an_opening_without_a_height_gets_a_default_from_its_kind_and_the_storey():
    plan = {
        "storey": {"ceiling_height": 2.5},
        "walls": [],
        "rooms": [],
        "openings": [
            {"id": "d", "kind": "door"},
            {"id": "w", "kind": "window", "sill": 0.9},
            {"id": "t", "kind": "door", "sill": 2.0},
        ],
    }
    heights = {o["id"]: o["height"] for o in geom.normalize(plan)["plan"]["openings"]}
    assert heights == {"d": geom.DOOR_HEIGHT, "w": 1.2, "t": pytest.approx(0.5)}  # never above the ceiling


def test_a_lowered_ceiling_uses_its_given_height(specs):
    s = copy.deepcopy(specs)
    next(r for r in s["plan"]["rooms"] if r["id"] == "bath")["ceiling_height"] = 2.3
    sc = build_scene(s)
    assert zrange(find(sc, ref="bath", kind="ceiling")[0])[0] == pytest.approx(2.3)
    assert zrange(find(sc, ref="hall", kind="ceiling")[0])[0] == pytest.approx(2.6)
    assert checked(s, sc)["mismatches"] == checked(specs)["mismatches"]


# ---- 5. railings and privacy screens --------------------------------------------------------------------------------
def test_a_railing_is_glass_between_posts_with_a_handrail_not_a_wall(scene):
    assert not find(scene, ref="r_s", kind="wall")
    posts_etc = next(o for o in find(scene, ref="r_s", kind="railing") if o.part is None)
    (glass,) = [o for o in find(scene, ref="r_s", kind="railing") if o.part == "glass"]
    assert glass.glass and len(glass.pieces) == 3  # 4.1 m: three panes between four posts
    assert zrange(posts_etc)[1] == pytest.approx(-0.1 + 1.1)  # the plan's height above the balcony floor
    top = max(v[2] for p in posts_etc.pieces for v in p.mesh[0])
    assert zrange(glass)[1] < top - 0.04 and zrange(glass)[0] > -0.1  # glass between the foot and the handrail
    assert max(xr(o)[1] - xr(o)[0] for o in [glass]) > 4.0  # it runs the whole length


def test_a_tall_railing_is_a_frosted_privacy_screen(scene):
    parts = {o.part: o for o in find(scene, ref="scr_w", kind="railing")}
    assert set(parts) == {None, "screen"} and not parts["screen"].glass
    assert zrange(parts["screen"])[1] == pytest.approx(-0.1 + 1.6 - 0.05)
    assert all(p.color[2] > 0.85 for p in parts["screen"].pieces)  # pale and opaque in the clay
    assert not find(scene, ref="scr_w", kind="wall")


def test_a_style_that_says_metal_gives_bars_not_glass(specs):
    s = copy.deepcopy(specs)
    s["style"]["materials"]["railing"] = "black powder-coated steel balusters"
    sc = build_scene(s)
    assert not [o for o in find(sc, ref="r_e", kind="railing") if o.part == "glass"]
    bars = next(o for o in find(sc, ref="r_e", kind="railing") if o.part is None)
    assert len(bars.pieces) > 15  # posts, rails and many balusters


def test_a_parapet_is_a_wall_with_a_coping_cap(specs):
    s = copy.deepcopy(specs)
    next(w for w in s["plan"]["walls"] if w["id"] == "r_e")["kind"] = "parapet"
    sc = build_scene(s)
    assert find(sc, ref="r_e", kind="wall")
    (cap,) = [o for o in find(sc, ref="r_e", kind="railing") if o.part == "coping"]
    assert zrange(cap) == (pytest.approx(1.1), pytest.approx(1.1 + 0.03))
    assert not any("r_e" in m for m in checked(s, sc)["mismatches"])


def test_the_feature_plan_has_no_problem_but_its_void(specs):
    msgs = checked(specs)["mismatches"]
    assert len(msgs) == 1 and msgs[0].startswith("unassigned area")


# ---- 8. structure the plan lists twice ------------------------------------------------------------------------------
def shaft(id: str, at: list[float], size: list[float], kind: str = "shaft") -> dict:
    return {"id": id, "kind": kind, "room": "outside", "box": {"at": at, "size": size, "facing": 0}}


def with_structure(specs: dict, *items: dict) -> dict:
    s = copy.deepcopy(specs)
    s["plan"]["x_structure"] = list(items)
    return s


def test_a_shaft_inside_another_shaft_is_built_once_and_the_check_says_so(specs):
    s = with_structure(
        specs, shaft("sh", [7.475, 4.65], [2.5, 0.85, 2.6]), shaft("sh_again", [7.475, 5.0], [0.4, 0.5, 2.6])
    )
    sc = build_scene(s)
    assert find(sc, ref="sh") and not find(sc, ref="sh_again")
    assert sc.merged == {"sh_again": "sh"}
    assert any("sh_again" in w and "built once" in w for w in sc.warnings)
    res = checked(s, sc)
    assert res["built_once"] == [{"id": "sh_again", "inside": "sh"}]
    assert not any("sh_again" in m for m in res["mismatches"]) and res["unbuilt"] == []
    assert "built once" in check.markdown(res) and "sh_again inside sh" in check.markdown(res)


def test_identical_structure_is_built_once_the_earlier_entry_kept(specs):
    s = with_structure(specs, shaft("a", [7.45, 4.5], [1.0, 1.0, 2.6]), shaft("b", [7.45, 4.5], [1.0, 1.0, 2.6]))
    sc = build_scene(s)
    assert sc.merged == {"b": "a"} and find(sc, ref="a") and not find(sc, ref="b")


def test_structure_that_only_overlaps_or_differs_is_all_built(specs):
    s = with_structure(
        specs,
        shaft("big", [7.475, 4.65], [2.5, 0.85, 2.6]),
        shaft("poking_out", [7.475, 5.9], [0.8, 0.5, 2.6]),  # half of it lies outside the big one
        shaft("a_column", [7.475, 4.4], [0.4, 0.5, 2.6], kind="column"),  # another kind of structure
    )
    sc = build_scene(s)
    assert sc.merged == {} and all(find(sc, ref=r) for r in ("big", "poking_out", "a_column"))
    assert checked(s, sc)["built_once"] == []


# ---- 9. outdoor floors ----------------------------------------------------------------------------------------------
def floor_colour(scene, room: str) -> tuple:
    (o,) = [o for o in scene.objects if o.kind == "floor" and o.ref == room]
    return o.pieces[0].color


def test_a_green_roof_is_floored_green_not_with_the_interior_oak(specs):
    s = copy.deepcopy(specs)
    next(r for r in s["plan"]["rooms"] if r["id"] == "balcony").update(kind="garden", name="Green roof")
    sc = build_scene(s)
    r, g, b = floor_colour(sc, "balcony")
    assert g > r and g > b, (r, g, b)  # green
    assert floor_colour(sc, "bedroom") != floor_colour(sc, "balcony")


def test_an_outdoor_room_of_an_unknown_kind_gets_an_outdoor_floor(specs):
    s = copy.deepcopy(specs)
    s["style"]["by_kind"] = {}
    next(r for r in s["plan"]["rooms"] if r["id"] == "balcony").update(kind="other", outdoor=True, name="Yard")
    sc = build_scene(s)
    assert floor_colour(sc, "balcony") != floor_colour(sc, "bedroom")  # the oak of the rooms inside
    assert floor_colour(sc, "balcony") == pytest.approx(colors.parse(geom.HARD_FLOOR)[0])  # light grey concrete tiles
