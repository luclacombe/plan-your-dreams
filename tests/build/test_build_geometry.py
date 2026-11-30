"""Geometry layer: no Blender needed. The sample's own plan is the fixture."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from plan_your_dreams.build import colors, post
from plan_your_dreams.build.scene import Obj, build_scene, skin_runs
from plan_your_dreams.core import geom
from plan_your_dreams.spec import checks


@pytest.fixture(scope="module")
def specs():
    from tests.conftest import SAMPLE

    return {
        n: json.loads((SAMPLE / f"{n}.json").read_text(encoding="utf-8"))
        for n in ("plan", "site", "style", "furnish", "shots")
    }


@pytest.fixture(scope="module")
def scene(specs):
    return build_scene(specs)


def find(scene, **want) -> list[Obj]:
    return [o for o in scene.objects if all(getattr(o, k) == v for k, v in want.items())]


def xs(o: Obj) -> tuple[float, float]:
    v = [p[0] for m in o.meshes() for p in m[0]]
    return min(v), max(v)


def test_skins_are_split_at_openings_and_numbered_from_a(scene):
    skins = [o for o in find(scene, ref="w_south", side="left") if o.kind == "wall"]
    skins.sort(key=lambda o: xs(o)[0])
    order = [(o.part, o.opening) for o in skins if o.part != "sill"]
    assert order[:5] == [
        ("seg", None),
        ("lintel", "win_living_w"),
        ("seg", None),
        ("lintel", "gd_balcony"),
        ("seg", None),
    ]
    segs = [o for o in skins if o.part == "seg"]
    assert [o.seg for o in segs] == list(range(len(segs)))
    sills = {o.opening for o in skins if o.part == "sill"}
    assert sills == {"win_living_w", "win_living_e", "win_bed2"}  # windows have sills, the glass door does not
    lintels = {o.opening for o in skins if o.part == "lintel"}
    assert lintels == {"win_living_w", "gd_balcony", "win_living_e", "win_bed2"}


def test_a_pier_between_two_windows_is_its_own_object(scene):
    segs = sorted((o for o in find(scene, ref="w_south", side="left", part="seg")), key=lambda o: xs(o)[0])
    between = [o for o in segs if 2.6 < sum(xs(o)) / 2 < 3.5]  # between win_living_w (to 2.6) and gd_balcony (from 3.5)
    assert len(between) == 1 and between[0].room == "living"


def test_skins_split_at_room_boundaries(scene):
    rooms = {o.room for o in find(scene, ref="w_north", side="left", part="seg")}
    assert rooms == {"bedroom", "hall", "bath"}
    outside = {o.room for o in find(scene, ref="w_north", side="right")}
    assert outside == {"outside"}


def test_no_skin_where_another_wall_meets_the_face(scene):
    for side in ("left", "right"):
        for o in find(scene, ref="w_living_n", side=side, part="seg"):
            lo, hi = xs(o)
            assert not (lo + 0.01 < 3.6 < hi - 0.01) or side == "right", (
                f"{o.name} runs across the junction with w_bath_e"
            )
    left = skin_runs_for(scene, "w_living_n", "left")
    assert all(not (a < 3.6 < b) for _, a, b in left)  # the bathroom wall meets the north face at x = 3.6


def skin_runs_for(scene, wall, side):
    from tests.conftest import SAMPLE

    plan = json.loads((SAMPLE / "plan.json").read_text(encoding="utf-8"))
    n = geom.normalize(plan)["plan"]
    return skin_runs(n, geom.walls_by_id(n)[wall], side)


def test_an_outside_corner_has_no_notch(scene):
    """w_south and w_east meet at (10.8, 0): one of them (the first by id) fills the square outside the corner."""
    east = find(scene, ref="w_east", side="right", part="seg")
    south = find(scene, ref="w_south", side="right", part="seg")
    lo_y = min(p[1] for o in east for m in o.meshes() for p in m[0])
    hi_x = max(p[0] for o in south for m in o.meshes() for p in m[0])
    assert lo_y == pytest.approx(-0.15)  # w_east's outside skin runs down over the corner
    assert hi_x == pytest.approx(10.8)  # and w_south's stops at the centreline: no double skin


def test_every_opening_has_its_parts(scene, specs):
    for o in specs["plan"]["openings"]:
        if o["kind"] in geom.DOOR_KINDS:
            assert find(scene, ref=o["id"], kind="door_frame") and o["id"] in scene.leaves
        elif o["kind"] != "opening":
            frame, glass = find(scene, ref=o["id"], kind="window_frame"), find(scene, ref=o["id"], kind="glass")
            assert frame and glass and glass[0].glass and not frame[0].glass


def test_door_leaves_are_posed_per_shot(scene, specs):
    def tip_distance(shot: str, door: str) -> float:
        pieces = scene.shots[shot]["leaf_pieces"][door]
        xs_ = [p[0] for pc in pieces[:1] for p in pc.mesh[0]]  # the leaf itself, not the handle
        return max(abs(x - 3.6) for x in xs_)  # d_bath sits in the wall at x = 3.6

    assert tip_distance("bath", "d_bath") < 0.05  # closed for the bath shot (its own door state)
    assert tip_distance("hall", "d_bath") > 0.6  # open 90 degrees in the others
    assert set(scene.shots["bath"]["leaf_pieces"]) == {"d_front", "d_living", "d_bath", "d_bed", "d_bed2"}
    closed_front = scene.shots["hall"]["leaf_pieces"]["d_front"]
    ys = [p[1] for p in closed_front[0].mesh[0]]
    assert max(ys) - min(ys) < 0.1  # front doors are closed by default: the leaf lies along the wall


def test_parts_are_separate_objects_with_that_part(scene):
    parts = {o.part for o in find(scene, ref="kitchen_tall")}
    assert parts == {None, "fridge", "oven"}
    assert {o.part for o in find(scene, ref="shower")} >= {None, "tray", "glass", "head"}
    assert find(scene, ref="shower", part="glass")[0].glass
    assert {"basin", "tap"} <= {o.part for o in find(scene, ref="sink")}
    assert {o.part for o in find(scene, ref="sofa")} == {None, "cushions"}


def test_every_item_room_and_wall_is_built(scene, specs):
    refs = {o.ref for o in scene.objects}
    for key in ("fixtures",):
        assert {f["id"] for f in specs["plan"][key]} <= refs
    assert {i["id"] for i in specs["furnish"]["items"]} <= refs
    assert {w["id"] for w in specs["plan"]["walls"]} <= refs
    for r in specs["plan"]["rooms"]:
        assert find(scene, ref=r["id"], kind="floor")
        assert bool(find(scene, ref=r["id"], kind="ceiling")) != r.get("outdoor", False) or r["kind"] != "balcony"


def test_outdoor_rooms_get_a_slab_and_no_ceiling(scene):
    assert not find(scene, ref="balcony", kind="ceiling")
    floor = find(scene, ref="balcony", kind="floor")[0]
    zs = [p[2] for p in floor.pieces[0].mesh[0]]
    assert min(zs) == pytest.approx(-0.3) and max(zs) == pytest.approx(-0.1)  # a step below the floor inside
    # the wall skins and railings on the balcony reach down to its floor, so there is no gap under them
    rail = find(scene, kind="railing")[0]
    assert min(p[2] for m in rail.meshes() for p in m[0]) == pytest.approx(-0.1)
    outer = [o for o in find(scene, kind="wall", room="balcony") if o.part == "seg"]
    assert outer and all(min(p[2] for m in o.meshes() for p in m[0]) == pytest.approx(-0.1) for o in outer)


def _zs(o: Obj) -> tuple[float, float]:
    v = [p[2] for m in o.meshes() for p in m[0]]
    return min(v), max(v)


def test_structure_runs_floor_to_ceiling_and_beams_hang_from_it(specs):
    s = copy.deepcopy(specs)
    bed = next(r for r in s["plan"]["rooms"] if r["id"] == "bedroom")
    cx = sum(p[0] for p in bed["polygon"]) / len(bed["polygon"])
    cy = sum(p[1] for p in bed["polygon"]) / len(bed["polygon"])
    s["plan"]["fixtures"].append(
        {
            "id": "c1_column",
            "kind": "column",
            "room": "bedroom",
            "box": {"at": [cx, cy], "size": [0.3, 0.3, 1.0], "facing": 90},
        }
    )
    # a beam with no z (a plan that left it out used to put it on the floor), and structure outside any room
    s["plan"]["fixtures"].append(
        {
            "id": "b1_beam",
            "kind": "beam",
            "room": "bedroom",
            "box": {"at": [cx, cy], "size": [2.0, 0.3, 0.4], "facing": 90},
        }
    )
    s["plan"]["x_structure"] = [
        {
            "id": "s9_shaft",
            "kind": "shaft",
            "room": "outside",
            "box": {"at": [-3.0, -3.0], "size": [0.5, 0.6, 2.6], "facing": 90},
        }
    ]
    sc = build_scene(s)
    ch = s["plan"]["storey"]["ceiling_height"]
    assert _zs(find(sc, ref="c1_column")[0]) == pytest.approx((0.0, ch))
    assert _zs(find(sc, ref="b1_beam")[0]) == pytest.approx((ch - 0.4, ch))
    assert _zs(find(sc, ref="s9_shaft")[0]) == pytest.approx((0.0, ch))


def test_no_furnished_radiator_under_underfloor_heating(specs):
    s = copy.deepcopy(specs)
    s["plan"]["storey"]["heating"] = "underfloor"
    item = copy.deepcopy(s["furnish"]["items"][0])
    item.update(id="rad1", kind="radiator", parts={})
    item["box"] = {**item["box"], "size": [1.0, 0.1, 0.6]}
    s["furnish"]["items"].append(item)
    sc = build_scene(s)
    assert not find(sc, ref="rad1") and any("rad1" in w for w in sc.warnings)
    s["plan"]["storey"]["heating"] = "radiators"
    assert find(build_scene(s), ref="rad1")


def test_railings_and_context(scene):
    rails = find(scene, kind="railing")
    assert {o.ref for o in rails} == {"w_rail_w", "w_rail_s", "w_rail_e"} and all(o.room == "balcony" for o in rails)
    nb = find(scene, ref="neighbour_0")[0]
    assert nb.spec == "site" and nb.kind == "context" and nb.room == "outside"
    zs = [p[2] for p in nb.pieces[0].mesh[0]]
    assert min(zs) == pytest.approx(-3 * 2.9)  # stands on the street, three storeys below the floor
    assert max(zs) == pytest.approx(-3 * 2.9 + 14)
    assert find(scene, ref="ground")


def test_identities_are_unique_and_keys_follow_the_identity_order(scene):
    ids = [o.identity() for o in scene.objects] + [o.identity() for o in scene.leaves.values()]
    assert len(set(ids)) == len(ids)
    allo = sorted([*scene.objects, *scene.leaves.values()], key=lambda o: o.key)
    assert [o.key for o in allo] == list(range(1, len(allo) + 1))
    assert [o.sort_key() for o in allo] == sorted(o.sort_key() for o in allo)


def test_objects_json_passes_the_contract_checks_for_every_shot(scene):
    from plan_your_dreams import spec

    for sid, shot in scene.shots.items():
        doc = post.objects_doc(sid, shot, scene.shot_objects(sid))
        assert spec.errors(doc, "objects") == []
        assert checks.objects_errors(doc) == []
        assert all(o["dist"] > 0 for o in doc["objects"])


def test_deterministic(specs):
    a, b = build_scene(copy.deepcopy(specs)), build_scene(copy.deepcopy(specs))
    assert json.dumps(a.to_json(), sort_keys=True) == json.dumps(b.to_json(), sort_keys=True)


def test_unknown_kind_becomes_a_box_with_a_warning(specs):
    s = copy.deepcopy(specs)
    s["furnish"]["items"][0]["kind"] = "hovercraft"
    sc = build_scene(s)
    assert any("hovercraft" in w for w in sc.warnings)
    assert find(sc, ref=s["furnish"]["items"][0]["id"], part=None)


def test_a_lintel_cut_in_two_by_a_room_boundary_keeps_unique_identities(specs):
    """a window straddling the boundary between two rooms on one wall side must not repeat an identity."""
    s = copy.deepcopy(specs)
    # make the two bedrooms share one wall side by dropping the wall between them and joining their polygons' edge
    s["plan"]["rooms"][4]["polygon"] = [[7.25, 0.15], [10.65, 0.15], [10.65, 3.55], [7.25, 3.55]]
    sc = build_scene(s)
    ids = [o.identity() for o in sc.objects]
    assert len(set(ids)) == len(ids)


def test_colours_follow_the_words_of_the_style():
    assert colors.parse("wide-plank light oak floor")[0][0] > colors.WORDS["oak"][0]  # lighter than plain oak
    dark = colors.parse("dark grey matte floor tiles")[0]
    pale = colors.parse("large pale grey matte wall tiles")[0]
    assert dark[0] < 0.3 < 0.6 < pale[0]
    main, accent = colors.main_and_accent("flat light-oak fronts and a white quartz worktop")
    assert accent is not None and accent[0] > main[0]
    assert colors.main_and_accent("something unnamed", kind="sofa")[0] == colors.DEFAULT_BY_KIND["sofa"]


def test_walls_take_the_colour_of_their_room(scene):
    bath = find(scene, ref="w_bath_e", side="left", part="seg")[0]  # faces the bathroom: pale grey tiles
    hall = find(scene, ref="w_bath_e", side="right", part="seg")[0]  # faces the hall: warm white
    assert bath.room == "bath" and hall.room == "hall"
    b, h = bath.pieces[0].color, hall.pieces[0].color
    assert abs(b[0] - b[2]) < 0.05 and h[0] > b[0] and h[0] > h[2]  # grey vs warm white


def test_camera_conventions():
    right, up, fwd = post.camera_basis({"heading": 90.0, "pitch": 0.0})
    assert fwd == pytest.approx([0, 1, 0]) and right == pytest.approx([1, 0, 0]) and up == pytest.approx([0, 0, 1])
    right, up, fwd = post.camera_basis({"heading": 0.0, "pitch": 30.0})
    assert fwd[2] == pytest.approx(0.5) and up[2] == pytest.approx(math.cos(math.radians(30)))


def test_the_build_check_passes_on_the_sample_and_catches_what_is_missing(specs, tmp_path):
    from plan_your_dreams.build import check

    plan = geom.normalize(specs["plan"])["plan"]
    sc = build_scene(specs)
    res = check.check(plan, sc)
    assert res["ok"], res["mismatches"]
    check.topview(plan, sc, tmp_path / "top.png")
    assert (tmp_path / "top.png").exists()
    # a scene that lost a fixture, a wall and a window's glass, and grew a stray wall, is caught
    broken = copy.copy(sc)
    wall = next(o.ref for o in sc.objects if o.kind == "wall")
    windows = {o["id"] for o in plan["openings"] if o["kind"] == "window"}
    glass = next(o for o in sc.objects if o.kind == "glass" and o.opening in windows)
    fixture = specs["plan"]["fixtures"][0]["id"]
    broken.objects = [o for o in sc.objects if o.ref not in (wall, fixture) and o is not glass]
    from plan_your_dreams.build.mesh import prism

    stray = Obj(
        "plan",
        "w_stray",
        "wall",
        "stray",
        "seg",
        pieces=[sc.objects[0].pieces[0].__class__(prism([(2, 2), (3.5, 2), (3.5, 2.1), (2, 2.1)], 0, 2.6), (1, 1, 1))],
    )
    broken.objects.append(stray)
    msgs = "\n".join(check.check(plan, broken)["mismatches"])
    assert f"wall {wall}: not built" in msgs and f"{fixture}: not built" in msgs
    assert f"window {glass.opening}: no glass" in msgs and "where the plan has none" in msgs and "w_stray" in msgs


def test_a_camera_edit_re_renders_only_that_shot(tmp_path, monkeypatch) -> None:
    """finding 26: the build keys each shot on its scene entry and the shared scene; unchanged shots keep passes."""
    from PIL import Image

    from plan_your_dreams.build import post as bpost
    from plan_your_dreams.build import stage as bstage
    from plan_your_dreams.core import stages
    from plan_your_dreams.core.runfolder import new_run
    from tests.conftest import SAMPLE

    rendered: list[list[str]] = []

    def fake_blender(script, args, log=None):  # writes the pass files Blender would
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        Path(job["blend"]).write_bytes(b"blend")
        rendered.append(list(job["shots"]))
        for sid in job["shots"]:
            d = Path(job["out"]) / sid
            d.mkdir(parents=True, exist_ok=True)
            for f in ("clay", "id", "id_glass", "depth", "normal"):
                Image.new("RGB", (4, 4), "white").save(d / f"{f}.png")

    monkeypatch.setattr(bstage.tools, "run_blender", fake_blender)
    monkeypatch.setattr(bpost, "lines_for_shot", lambda d, near, far: np.full((4, 4), 255, np.uint8))
    monkeypatch.setattr(bpost, "contact_sheet", lambda *a, **k: None)
    run = new_run(tmp_path / "run", from_dir=str(SAMPLE))
    stages.run_stage(run, "build", samples=8)
    all_shots = rendered[-1]
    assert len(all_shots) > 2
    shots = run.load("shots")
    shots["shots"][1]["heading"] += 5
    run.path("shots.json").write_text(json.dumps(shots), encoding="utf-8")
    stages.run_stage(run, "build", samples=8)
    assert rendered[-1] == [shots["shots"][1]["id"]]
    stages.run_stage(run, "build", force=True, samples=8, fresh=True)  # --force re-renders every shot
    assert rendered[-1] == all_shots
