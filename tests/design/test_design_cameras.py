"""Camera planner: every plan gets a valid camera plan; door states, leaf clearance, slivers and user cameras on
hand-checked cases."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from design_helpers import PLAN_NAMES, load_plan
from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.core import geom, stages
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.design import cameras as C
from plan_your_dreams.design import layout
from plan_your_dreams.spec import checks


def scene_for(name: str) -> tuple[dict[str, Any], dict[str, Any], C.Scene]:
    plan = load_plan(name)
    items, _ = layout.layout(plan)
    furnish = {"schema": spec.tag("furnish"), "items": items}
    return plan, furnish, C.Scene(plan, furnish)


@pytest.fixture(scope="module")
def planned() -> dict[str, tuple[dict, dict, list[dict], list[dict]]]:
    out = {}
    for name in ("sample", *PLAN_NAMES):
        plan, furnish, _ = scene_for(name)
        shots, skipped = C.plan_shots(plan, furnish)
        out[name] = (plan, furnish, shots, skipped)
    return out


@pytest.mark.parametrize("name", ["sample", *PLAN_NAMES])
def test_every_plan_gets_valid_shots(planned: dict, name: str) -> None:
    plan, furnish, shots, skipped = planned[name]
    doc = {"schema": spec.tag("shots"), "resolution": [1280, 720], "sensor_mm": 36, "shots": shots}
    assert spec.errors(doc) == []
    assert checks.shots_errors(plan, doc, furnish) == []
    covered = {s["room"] for s in shots} | {s["room"] for s in skipped}
    assert covered == {r["id"] for r in plan["rooms"]}, "every room has a shot or a reason"
    assert all(s["reason"] for s in skipped)


@pytest.mark.parametrize("name", ["sample", *PLAN_NAMES])
def test_shots_state_every_door_and_keep_clear_of_open_leaves(planned: dict, name: str) -> None:
    plan, _, shots, _ = planned[name]
    doors = [o for o in plan["openings"] if o["kind"] in geom.DOOR_KINDS]
    for s in shots:
        assert set(s["doors"]) >= {o["id"] for o in doors}, s["id"]
        for o in doors:
            leaf = (
                geom.door_leaf(geom.normalize(plan=plan)["plan"], o, s["doors"][o["id"]])
                if s["doors"][o["id"]]
                else None
            )
            if leaf:
                d = C.LineString([leaf.hinge, leaf.tip]).distance(C.Point(s["at"]))
                assert d >= checks.MIN_LEAF_CLEARANCE, f"{s['id']} is {d:.2f} m from the leaf of {o['id']}"


@pytest.mark.parametrize("name", ["sample", *PLAN_NAMES])
def test_shot_defaults_follow_the_contract(planned: dict, name: str) -> None:
    plan, _, shots, _ = planned[name]
    outdoor = {r["id"] for r in plan["rooms"] if r.get("outdoor") or r["kind"] in ("balcony", "terrace")}
    small = {r["id"] for r in C.Scene(plan, None).plan["rooms"] if C.RoomPlanner(C.Scene(plan, None), r["id"]).small}
    for s in shots:
        assert (14 <= s["lens"] <= 16) if s["room"] in small else (16 <= s["lens"] <= 24)
        assert s["user_directed"] is False
        floor = -30 if s["room"] in outdoor else C.PITCHES_SMALL[-1] if s["room"] in small else -12
        assert floor <= s["pitch"] <= 0, "tilt down only, a little indoors (more in a small room with fixtures)"
        assert (s["pitch"] != 0) == ("pitch_why" in s["score"])
        assert (s["kind"] == "outdoor") == (s["room"] in outdoor)
        assert s["eye"] == (1.5 if s["room"] in outdoor else 1.6)
        sc, lens = s["score"], s["lens"]
        lens_cost = 0.06 * (20 - lens) if lens < 20 else 0.01 * (lens - 20)
        lens_cost = 0.0 if s["room"] in small else lens_cost
        parts = (  # the weights of the camera planner's score; the breakdown terms are rounded to 3 decimals
            3.0 * sc["coverage"] + 2.5 * sc["key_items"] + 0.4 * sc["windows"] + 0.3 * sc["glimpse"]
            - 3.0 * sc["alignment_penalty"] - 1.5 * sc["near_penalty"] - 1.5 * sc["sliver_penalty"]
            - 0.4 * sc["cut_off"] - lens_cost
        )  # fmt: skip
        assert sc["total"] == pytest.approx(parts, abs=0.02)


def test_most_headings_are_close_to_a_wall_axis(planned: dict) -> None:
    devs = [s["score"]["heading_off_axis_deg"] for _, _, shots, _ in planned.values() for s in shots]
    assert sum(d <= 15 for d in devs) / len(devs) >= 0.7, devs


def test_large_rooms_get_more_than_one_shot(planned: dict) -> None:
    _, _, shots, _ = planned["sample"]
    assert [s["id"] for s in shots if s["room"] == "living"] == ["living", "living_2"]
    assert len([s for s in shots if s["room"] == "bath"]) == 1
    a, b = (s for s in shots if s["room"] == "living")
    assert geom.math.dist(a["at"], b["at"]) > 1.5 or abs(a["heading"] - b["heading"]) > 45


def test_a_camera_next_to_an_open_leaf_gets_that_door_closed() -> None:
    _, _, scene = scene_for("studio")
    door = next(o for o in scene.doors if o["id"] == "d_hall")  # swings into main
    leaf = geom.door_leaf(scene.plan, door, 90)
    mid = geom.mul(geom.add(leaf.hinge, leaf.tip), 0.5)
    planner = C.RoomPlanner(scene, "main")
    near = C.Spot((mid[0] + 0.2, mid[1]), "grid")
    for v in planner.variants(near):
        assert v.doors["d_hall"] == 0 and "d_hall" in v.forced_closed
    far = C.Spot((1.0, 1.0), "grid")
    assert planner.variants(far)[0].doors["d_hall"] == 90 and planner.variants(far)[0].forced_closed == []


def test_closing_a_door_removes_a_sliver_of_the_next_room() -> None:
    _, _, scene = scene_for("studio")
    planner = C.RoomPlanner(scene, "main")
    spot = C.Spot((4.2, 0.6), "grid")  # looking at the open door to the hall from across the room
    open_v, closed_v = planner.variants(spot)[0], planner.variants(spot)[1]
    assert open_v.doors["d_hall"] == 90 and closed_v.doors["d_hall"] == 0
    s_open = planner.score(planner.view(spot, open_v), 110, 16)
    s_closed = planner.score(planner.view(spot, closed_v), 110, 16)
    assert s_open.score["other_room_runs"] and s_open.score["sliver_penalty"] > 0
    assert s_closed.score["other_room_runs"] == [] and s_closed.score["sliver_penalty"] == 0
    best = max((c for c in planner.spot_shots(spot, [110]) if c.lens == 16), key=lambda c: c.total)
    assert best.doors["d_hall"] == 0


def test_a_wide_view_through_an_open_door_is_kept_as_a_glimpse() -> None:
    _, _, scene = scene_for("studio")
    planner = C.RoomPlanner(scene, "main")
    spot = C.Spot((4.2, 1.8), "grid")  # close to the door: the opening fills a good part of the frame
    v = planner.variants(spot)[0]
    s = planner.score(planner.view(spot, v), 90, 20)
    assert s.score["glimpse"] == 1.0 and s.score["sliver_penalty"] == 0


def test_the_camera_never_stands_in_a_solid_item_or_close_to_walls(planned: dict) -> None:
    for plan, furnish, shots, _ in planned.values():
        scene = C.Scene(plan, furnish)
        for s in shots:
            for it in scene.solid:
                assert not C.footprint(it).buffer(0.2).contains(C.Point(s["at"])), (s["id"], it["id"])
            assert scene.space.polys[s["room"]].exterior.distance(C.Point(s["at"])) >= 0.25 - 1e-6


def test_only_cupboards_leftovers_and_slivers_are_skipped_with_a_reason() -> None:
    assert C.skip_reason({"kind": "storage"}, 1.8) and C.skip_reason({"kind": "storage"}, 3.5)
    assert C.skip_reason({"kind": "other"}, 3.0) and C.skip_reason({"kind": "bedroom"}, 0.8)
    assert C.skip_reason({"kind": "storage"}, 4.5) is None and C.skip_reason({"kind": "bedroom"}, 3.5) is None
    for kind, area in (("bathroom", 2.0), ("toilet", 1.3), ("corridor", 2.2), ("hall", 1.5)):
        assert C.skip_reason({"kind": kind}, area) is None, kind  # one image per room


# ---- small rooms ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def compact() -> tuple[dict, dict, list[dict], list[dict]]:
    """a flat with a 3.4 m2 bathroom, a 1.8 m2 toilet, a 2.2 m2 corridor and a 2 m2 cupboard off one room."""
    plan, furnish, _ = scene_for("compact")
    shots, skipped = C.plan_shots(plan, furnish)
    return plan, furnish, shots, skipped


def test_small_rooms_each_get_a_camera_and_only_the_cupboard_is_skipped(compact: tuple) -> None:
    plan, furnish, shots, skipped = compact
    assert [s["room"] for s in skipped] == ["store"]
    assert {s["room"] for s in shots} == {"main", "bath", "wc", "corridor"}
    doc = {"schema": spec.tag("shots"), "resolution": [1280, 720], "sensor_mm": 36, "shots": shots}
    assert spec.errors(doc) == [] and checks.shots_errors(plan, doc, furnish) == []


def test_a_small_room_camera_is_wide_in_a_corner_or_doorway_looking_across_the_room(compact: tuple) -> None:
    plan, furnish, shots, _ = compact
    scene = C.Scene(plan, furnish)
    for s in (s for s in shots if s["room"] != "main"):
        assert s["lens"] in C.WIDE_LENSES and s["score"]["spot"] in ("corner", "doorway"), s["id"]
        poly = scene.space.polys[s["room"]]
        assert poly.exterior.distance(C.Point(s["at"])) >= 0.25 - 1e-6, "clear of the walls"
        a = math.radians(s["heading"])  # the view runs across the room: at least a metre to the wall in front
        ray = C.LineString([s["at"], (s["at"][0] + 5 * math.cos(a), s["at"][1] + 5 * math.sin(a))])
        assert poly.exterior.intersection(ray).distance(C.Point(s["at"])) >= 1.0, s["id"]
        assert not any("mostly wall" in w for w in s["warnings"]), s["warnings"]
    bath = next(s for s in shots if s["room"] == "bath")
    assert bath["lens"] == min(C.WIDE_LENSES) and bath["score"]["spot"] == "corner"


def small_wc() -> tuple[dict, dict, list[dict]]:
    """a 1.1 x 1.5 m toilet off a hall: toilet on the west wall, basin on the east wall, the door in the south."""
    plan = load_plan("wc_small")
    items, _ = layout.layout(plan)
    furnish = {"schema": spec.tag("furnish"), "items": items}
    return plan, furnish, C.plan_shots(plan, furnish)[0]


def test_a_tiny_toilet_is_shot_to_show_its_fixtures_not_a_wall() -> None:
    plan, furnish, shots = small_wc()
    wc = next(s for s in shots if s["room"] == "wc")
    # a level lens at eye height only sees the walls of a 1.1 m room: the tilt that shows the fixtures is chosen
    assert wc["pitch"] < 0 and wc["pitch"] >= C.PITCHES_SMALL[-1] and "pitch_why" in wc["score"]
    assert "toilet" in wc["intent"] and "basin" in wc["intent"], wc["intent"]
    assert wc["score"]["key_items"] >= C.KEYS_SHOWN
    assert not any("mostly wall" in w for w in wc["warnings"]), wc["warnings"]
    assert wc["lens"] in C.WIDE_LENSES
    scene = C.Scene(plan, furnish)
    p = C.RoomPlanner(scene, "wc")
    view = p.view(C.Spot(tuple(wc["at"]), "user"), scene.variant({**scene.default_doors, **wc["doors"]}))
    _, _, kinds = p.framing(view, wc["heading"], wc["lens"], wc["pitch"])
    assert {"toilet", "basin"} <= set(kinds)
    level = p.score(view, wc["heading"], wc["lens"], 0.0)  # the same camera level shows less of them
    assert level.score["key_items"] < wc["score"]["key_items"]


def test_a_small_room_considers_the_view_from_its_door_even_when_a_fixture_stands_beside_it() -> None:
    _, furnish, _ = small_wc()
    scene = C.Scene(load_plan("wc_small"), furnish)
    spots = C.RoomPlanner(scene, "wc").spots()
    assert any(s.kind == "doorway" for s in spots), [(s.kind, s.at) for s in spots]
    doorway = next(s for s in spots if s.kind == "doorway")
    assert abs(doorway.at[0] - 0.75) < 1e-6 and doorway.toward == pytest.approx(
        90.0
    )  # in line with the door, looking in


def test_a_hand_placed_camera_facing_a_near_wall_in_a_small_room_is_warned() -> None:
    scene = scene_for("compact")[2]
    shot = {"room": "bath", "at": [0.95, 5.3], "heading": 180, "lens": 16, "pitch": 0.0, "eye": 1.6, "doors": {}}
    w = C.warnings_for(scene, shot)
    assert any(x.startswith("mostly wall") for x in w), w
    across = {**shot, "at": [0.55, 5.85], "heading": -60.0, "lens": 14}
    assert not any("mostly wall" in x for x in C.warnings_for(scene, across))


# ---- the stage ---------------------------------------------------------------------------------------------------
def design_and_cameras(run: Run) -> None:
    assert stages.run_stage(run, "design") == "ran"
    assert stages.run_stage(run, "cameras") == "ran"


def test_stage_writes_shots_and_a_review_image(make_run: Any) -> None:
    run = make_run("railway")
    design_and_cameras(run)
    shots = run.load("shots")
    assert {s["room"] for s in shots["shots"]} == {r["id"] for r in load_plan("railway")["rooms"]}
    img = Image.open(run.path(C.PICTURE))  # the plan with the numbered cameras, for the guided checkpoint
    assert img.width > 300 and img.height > 300
    assert run.path("work", "design", "topdown.png").exists()  # the design stage's own picture, furniture only
    assert stages.run_stage(run, "cameras") == "up to date"


def test_the_camera_picture_is_redrawn_when_shots_json_is_edited(make_run: Any, capsys: Any) -> None:
    run = make_run("studio")
    design_and_cameras(run)
    assert "shots.json at the run root" in capsys.readouterr().out
    before = run.path(C.PICTURE).read_bytes()
    assert stages.run_stage(run, "cameras") == "up to date" and run.path(C.PICTURE).read_bytes() == before
    shots = run.load("shots")
    shots["shots"][0]["heading"] += 40
    shots["shots"][0]["at"] = [shots["shots"][0]["at"][0] + 0.3, shots["shots"][0]["at"][1]]
    shots["shots"].append({**shots["shots"][0], "id": "extra"})
    run.path("shots.json").write_text(json.dumps(shots), encoding="utf-8")  # a hand edit
    assert stages.run_stage(run, "cameras") == "provided"  # kept as the person's
    assert run.path(C.PICTURE).read_bytes() != before


def test_guided_checkpoint_after_cameras_says_where_the_cameras_and_their_picture_are(make_run: Any) -> None:
    run = make_run("studio")
    info = run.info
    info["mode"] = "guided"
    run.save("run.json", info)
    with pytest.raises(stages.Paused) as e:
        stages.run_all(run, until="cameras", report=lambda _: None)
    msg = str(e.value)
    assert e.value.stage == "cameras" and "paused after 'cameras'" in msg
    assert str(run.path("shots.json")) in msg and str(run.path(C.PICTURE)) in msg and "dreams cameras" in msg
    assert run.path(C.PICTURE).exists()


def test_user_directed_shots_are_kept_as_given_with_warnings(make_run: Any) -> None:
    run = make_run("studio")
    given = {
        "schema": spec.tag("shots"),
        "resolution": [1280, 720],
        "sensor_mm": 36,
        "shots": [
            {
                "id": "mine",
                "room": "main",
                "at": [3.9, 1.0],
                "heading": 55,
                "lens": 28,
                "pitch": 5,
                "doors": {"d_hall": 90},
            },
            {"id": "mine2", "room": "hall", "at": [3.0, 5.5], "heading": 0, "lens": 20},
        ],
    }
    (run.dir / "input").mkdir(exist_ok=True)
    (run.dir / "input" / "shots.json").write_text(json.dumps(given))
    design_and_cameras(run)
    out = {s["id"]: s for s in run.load("shots")["shots"]}
    mine = out["mine"]
    assert mine["user_directed"] is True and mine["at"] == [3.9, 1.0] and mine["heading"] == 55 and mine["lens"] == 28
    assert mine["pitch"] == 5 and mine["doors"]["d_hall"] == 90  # an explicit door state is never changed
    assert any("steep angle" in w for w in mine["warnings"]), mine["warnings"]
    assert out["mine2"]["user_directed"] is True
    rooms = [s["room"] for s in out.values()]
    assert rooms.count("main") == 1 and rooms.count("hall") == 1, "rooms with a user camera are not planned again"
    assert "bath" in rooms


def test_a_user_shot_next_to_a_leaf_gets_the_door_closed_unless_the_user_chose(make_run: Any) -> None:
    run = make_run("studio")
    plan = load_plan("studio")
    scene = C.Scene(plan, None)
    door = next(o for o in scene.doors if o["id"] == "d_hall")
    leaf = geom.door_leaf(scene.plan, door, 90)
    near = geom.add(geom.mul(geom.add(leaf.hinge, leaf.tip), 0.5), (0.2, 0))
    given = {
        "schema": spec.tag("shots"),
        "resolution": [1280, 720],
        "sensor_mm": 36,
        "shots": [
            {"id": "near", "room": "main", "at": [round(near[0], 3), round(near[1], 3)], "heading": 90, "lens": 20}
        ],
    }
    (run.dir / "input").mkdir(exist_ok=True)
    (run.dir / "input" / "shots.json").write_text(json.dumps(given))
    design_and_cameras(run)
    shot = next(s for s in run.load("shots")["shots"] if s["id"] == "near")
    assert shot["doors"]["d_hall"] == 0
    assert checks.shots_errors(plan, run.load("shots"), run.load("furnish")) == []


# ---- framing: clearance of the lens and tilt for shallow rooms -----------------------------------------------------
def wall_faces(plan: dict[str, Any]) -> Any:
    """every wall (railings included) as a polygon, built independently of the planner."""
    from shapely.ops import unary_union

    return unary_union(
        [C.LineString([w["a"], w["b"]]).buffer(w.get("thickness", 0.1) / 2, cap_style="flat") for w in plan["walls"]]
    )


@pytest.mark.parametrize("name", ["sample", *PLAN_NAMES])
def test_nothing_stands_within_half_a_metre_of_the_lens_inside_the_view(planned: dict, name: str) -> None:
    plan, _, shots, _ = planned[name]
    walls = wall_faces(geom.normalize(plan=plan)["plan"])
    for s in shots:
        if any("lens inside the view" in w for w in s["warnings"]):
            continue  # a room where nothing keeps clear says so
        half = math.degrees(math.atan(36 / 2 / s["lens"]))
        for k in range(-int(half), int(half) + 1):  # a ray per degree across the horizontal field of view
            a = math.radians(s["heading"] + k)
            ray = C.LineString([s["at"], (s["at"][0] + 0.5 * math.cos(a), s["at"][1] + 0.5 * math.sin(a))])
            hit = ray.intersection(walls)
            # a doorway shot looks through its own opening: a ray ending in a wall is only a violation inside the room
            assert hit.is_empty or (hit.length == 0 and ray.distance(walls) >= 0.5 - 1e-6), (s["id"], k)
        assert s["score"]["clearance_m"] >= C.CLEAR - 1e-6


def test_a_wall_behind_or_beside_the_camera_is_fine_so_corner_shots_survive() -> None:
    _, _, scene = scene_for("studio")
    p = C.RoomPlanner(scene, "main")
    corners = [c for c in p.candidates() if c.spot.kind == "corner" and c.clear >= C.CLEAR]
    assert corners, "a corner spot keeps 0.55 m from both walls and looks into the room"
    c = max(corners, key=lambda c: c.total)
    wall_d = scene.space.polys["main"].exterior.distance(C.Point(c.spot.at))
    assert wall_d < 0.7 and c.clear >= C.CLEAR  # close to two walls, clear in the direction it looks


def test_a_wall_in_the_view_is_rejected_a_wall_behind_is_not() -> None:
    _, _, scene = scene_for("studio")
    p = C.RoomPlanner(scene, "main")
    x0, y0, _, _ = scene.space.polys["main"].bounds
    spot = C.Spot((x0 + 2.0, y0 + 0.4), "grid")  # 0.4 m from the south wall
    view = p.view(spot, scene.variant(dict(scene.default_doors)))
    facing_wall = p.score(view, -90, 20)  # looks at the wall
    facing_away = p.score(view, 90, 20)  # the wall is behind
    assert facing_wall.clear < C.CLEAR
    assert facing_away.clear >= C.CLEAR


def test_a_shallow_outdoor_room_is_shot_tilted_down_with_the_floor_in_frame() -> None:
    plan, furnish, scene = scene_for("sample")
    (shot,) = [s for s in C.plan_shots(plan, furnish)[0] if s["room"] == "balcony"]
    assert -30 <= shot["pitch"] <= -8 and "pitch_why" in shot["score"] and shot["score"]["clearance_m"] >= C.CLEAR
    p = C.RoomPlanner(scene, "balcony")
    view = p.view(C.Spot(tuple(shot["at"]), "grid"), scene.variant(dict(shot["doors"])))
    level, _, _ = p.framing(view, shot["heading"], shot["lens"], 0.0)
    tilted, _, _ = p.framing(view, shot["heading"], shot["lens"], shot["pitch"])
    assert level < 0.2 and tilted >= C.FLOOR_TARGET - 0.05, (level, tilted)


def test_a_roomy_view_stays_level(planned: dict) -> None:
    shots = {s["id"]: s for s in planned["lshape"][2]}
    assert shots["lk"]["pitch"] == 0 and "pitch_why" not in shots["lk"]["score"]


def test_the_floor_is_only_reached_beyond_eye_over_tan_of_the_vertical_half_angle() -> None:
    _, _, scene = scene_for("studio")
    p = C.RoomPlanner(scene, "main")
    half = p._vhalf(20)  # 27 degrees: a level camera at 1.6 m sees the floor from about 3.1 m on
    assert 1.6 / math.tan(math.radians(half)) == pytest.approx(3.14, abs=0.05)
    near = C.in_frame_vertically(0.0, 0.01, __import__("numpy").array([2.0, 4.0]), 1.6, 0.0, 2 * half)
    assert list(near) == [False, True]


def test_user_directed_shots_are_never_moved_or_tilted_only_warned(make_run: Any) -> None:
    run = make_run("sample")
    _, _, scene = scene_for("sample")
    old = {
        "id": "balcony_mine", "room": "balcony", "at": [5.3, -1.35], "heading": -90, "lens": 20, "pitch": 0,
        "eye": 1.5,
    }  # fmt: skip
    level = {**old, "id": "balcony_level", "room": "balcony", "at": [5.3, -0.4], "heading": -170}
    given = {"schema": spec.tag("shots"), "resolution": [1280, 720], "sensor_mm": 36, "shots": [old, level]}
    (run.dir / "input").mkdir(exist_ok=True)
    (run.dir / "input" / "shots.json").write_text(json.dumps(given))
    shots = C.user_shots(run, scene)
    mine, flat = shots
    assert mine["at"] == [5.3, -1.35] and mine["pitch"] == 0 and mine["heading"] == -90 and mine["user_directed"]
    text = " ".join(mine["warnings"])
    assert "below the frame" in text and "lens inside the view" in text, mine["warnings"]  # a railing 0.2 m ahead
    assert flat["pitch"] == 0 and flat["at"] == [5.3, -0.4]
    assert any("pitching down about" in w for w in flat["warnings"]), flat["warnings"]
