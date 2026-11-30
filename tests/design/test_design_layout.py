"""Rule-based layout and furniture validators: hand-checked rules on the small plans, and every plan passes them all."""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
from design_helpers import load_plan

from plan_your_dreams import spec
from plan_your_dreams.core import geom
from plan_your_dreams.design import layout
from plan_your_dreams.design.space import Space, footprint
from plan_your_dreams.design.validate import furniture_errors, wanted_errors
from plan_your_dreams.spec import checks


def furnish_of(plan: dict[str, Any]) -> tuple[Space, dict[str, Any], list[str]]:
    space = Space(plan)
    items, notes = layout.layout(plan, space)
    return space, {"schema": spec.tag("furnish"), "items": items}, notes


def by_kind(furnish: dict[str, Any], kind: str, room: str | None = None) -> list[dict]:
    return [i for i in furnish["items"] if i["kind"] == kind and (room is None or i["room"] == room)]


def item(
    kind: str, room: str, at: tuple[float, float], facing: float = 0.0, size: list[float] | None = None, **kw: Any
) -> dict:
    box = {"at": list(at), "size": size or geom.kind_info(kind)["size"], "facing": facing, **kw}
    return {"id": f"{kind}_x", "kind": kind, "room": room, "box": box, "layer": "style"}


# ---- every plan -------------------------------------------------------------------------------------------------
def test_layout_passes_schema_and_every_validator(any_plan: tuple[str, dict[str, Any]]) -> None:
    name, plan = any_plan
    space, furnish, _ = furnish_of(plan)
    assert spec.errors(furnish) == []
    assert checks.furnish_errors(plan, furnish) == []
    assert furniture_errors(plan, furnish, space) == [], name
    ids = [i["id"] for i in furnish["items"]]
    assert len(ids) == len(set(ids)), "ids are unique across rooms"
    assert all(i["layer"] == "style" for i in furnish["items"])


def test_every_living_and_bedroom_gets_its_core_set(any_plan: tuple[str, dict[str, Any]]) -> None:
    _, plan = any_plan
    _, furnish, notes = furnish_of(plan)
    for r in plan["rooms"]:
        if r["kind"] in ("living", "living_kitchen"):
            assert by_kind(furnish, "sofa", r["id"]), f"{r['id']}: sofa ({notes})"
            assert by_kind(furnish, "tv_unit", r["id"]), f"{r['id']}: tv unit"
        if r["kind"] == "bedroom":
            assert by_kind(furnish, "bed", r["id"]), f"{r['id']}: bed ({notes})"


# ---- rules, hand-checked -----------------------------------------------------------------------------------------
def test_bed_head_stands_against_a_wall_that_has_no_door() -> None:
    plan = load_plan("railway")
    space, furnish, _ = furnish_of(plan)
    bed = by_kind(furnish, "bed", "bedroom")[0]["box"]
    back = geom.sub(bed["at"], geom.mul(geom.heading_vec(bed["facing"]), bed["size"][1] / 2))
    edge = min(
        space.edges("bedroom"), key=lambda e: abs((back[0] - e.a[0]) * e.normal[0] + (back[1] - e.a[1]) * e.normal[1])
    )
    assert abs((back[0] - edge.a[0]) * edge.normal[0] + (back[1] - edge.a[1]) * edge.normal[1]) < 0.1  # head on a wall
    assert not any(o.passage for o in edge.openings)  # not the door wall
    assert len(by_kind(furnish, "bedside_table", "bedroom")) == 2  # one each side


def test_sofa_faces_the_tv_unit_and_the_coffee_table_sits_between() -> None:
    plan = load_plan("lshape")
    _, furnish, _ = furnish_of(plan)
    sofa, tv = by_kind(furnish, "sofa")[0]["box"], by_kind(furnish, "tv_unit")[0]["box"]
    toward_tv = layout.bearing(tuple(sofa["at"]), tuple(tv["at"]))
    assert layout.angle_diff(sofa["facing"], toward_tv) < 20
    table = by_kind(furnish, "coffee_table")[0]["box"]["at"]
    assert math.dist(table, sofa["at"]) < math.dist(tv["at"], sofa["at"])


def test_tv_unit_stands_at_the_plans_tv_point() -> None:
    plan = load_plan("lshape")
    _, furnish, _ = furnish_of(plan)
    tv_point = next(p["at"] for p in plan["points"] if p["kind"] == "tv")
    assert math.dist(by_kind(furnish, "tv_unit")[0]["box"]["at"], tv_point) < 0.8


def test_dining_table_goes_under_the_ceiling_light_near_the_kitchen_with_a_pendant() -> None:
    plan = load_plan("lshape")
    _, furnish, _ = furnish_of(plan)
    light = next(p["at"] for p in plan["points"] if p["id"] == "cl_dine")
    table = by_kind(furnish, "dining_table")[0]
    assert math.dist(table["box"]["at"], light) < 1.0
    assert len(by_kind(furnish, "dining_chair")) == 4
    pendant = by_kind(furnish, "pendant_lamp")
    assert not pendant or math.dist(pendant[0]["box"]["at"], light) < 0.01  # hangs from the plan's light point


def test_desk_is_by_a_window_with_a_chair() -> None:
    plan = load_plan("railway")
    space, furnish, _ = furnish_of(plan)
    desk = by_kind(furnish, "desk", "study")[0]
    assert by_kind(furnish, "desk_chair", "study")
    assert any(footprint(desk).distance(zone) < 0.3 for _, zone in space.window_zones("study"))


def test_balcony_gets_a_table_and_chairs() -> None:
    _, furnish, _ = furnish_of(load_plan("railway"))
    assert by_kind(furnish, "outdoor_table", "balcony") and len(by_kind(furnish, "outdoor_chair", "balcony")) == 2


def test_a_green_roof_is_planted_not_furnished() -> None:
    plan = load_plan("railway")
    next(r for r in plan["rooms"] if r["id"] == "balcony")["name"] = "Green roof"
    space, furnish, _ = furnish_of(plan)
    assert not [i for i in furnish["items"] if i["room"] == "balcony"]
    chair = item("outdoor_chair", "balcony", (1.0, 0.8))
    chair["id"] = "c"
    assert any("planted" in e for e in furniture_errors(plan, {"items": [chair]}, space))
    plan = load_plan("railway")  # the same room as a balcony takes its bistro set again
    assert by_kind(furnish_of(plan)[1], "outdoor_table", "balcony")


def test_bathrooms_are_left_to_the_plans_fixtures() -> None:
    _, furnish, _ = furnish_of(load_plan("railway"))
    assert not [i for i in furnish["items"] if i["room"] == "bath"]


def test_a_set_that_cannot_be_placed_is_skipped_with_a_note() -> None:
    plan = load_plan("studio")
    plan = copy.deepcopy(plan)
    plan["rooms"][0]["kind"] = "bedroom"  # a bedroom full of kitchen: the wardrobe has no wall left
    for r in plan["rooms"]:
        if r["id"] == "main":
            r["polygon"] = [[0.15, 0.15], [1.65, 0.15], [1.65, 1.35], [0.15, 1.35]]  # too small for a bed
    plan["fixtures"] = [f for f in plan["fixtures"] if f["room"] != "main"]
    plan["openings"] = [o for o in plan["openings"] if o["wall"] not in ("w_s", "w_w", "w_mid") or o["id"] == "d_hall"]
    _, furnish, notes = furnish_of(plan)
    assert not by_kind(furnish, "bed")
    assert any("no bed" in n for n in notes)


def test_style_descriptions_use_the_styles_materials() -> None:
    it = item("sofa", "main", (1, 1), size=[2.2, 0.95, 0.8])
    assert layout.describe(it, {"sofa": "green velvet"}) == "a three-seat sofa, green velvet"
    assert layout.describe(it, {}) == "a three-seat sofa"


# ---- validators --------------------------------------------------------------------------------------------------
@pytest.fixture
def studio() -> tuple[Space, dict[str, Any]]:
    plan = load_plan("studio")
    return Space(plan), plan


def test_validator_flags_a_tall_item_in_front_of_a_window(studio: tuple[Space, dict[str, Any]]) -> None:
    space, plan = studio
    wardrobe = item("wardrobe", "main", (1.4, 0.45), facing=90)  # window win_s on the south wall, sill 0.8
    errs = furniture_errors(plan, {"items": [wardrobe]}, space)
    assert any("window win_s" in e for e in errs)
    low = item("bedside_table", "main", (1.4, 0.3), facing=90)
    assert furniture_errors(plan, {"items": [low]}, space) == []


def test_validator_flags_a_blocked_door_swing_and_doorway(studio: tuple[Space, dict[str, Any]]) -> None:
    space, plan = studio
    in_swing = item("wardrobe", "main", (3.7, 3.5), facing=-90)  # d_hall swings into main near x 3.7..4.5
    errs = furniture_errors(plan, {"items": [in_swing]}, space)
    assert any("d_hall" in e for e in errs)


def test_validator_flags_collisions_and_leaving_the_room(studio: tuple[Space, dict[str, Any]]) -> None:
    space, plan = studio
    a, b = item("sofa", "main", (2.5, 1.5)), item("armchair", "main", (2.8, 1.5))
    a["id"], b["id"] = "a", "b"
    assert any("collides" in e for e in furniture_errors(plan, {"items": [a, b]}, space))
    outside = item("sofa", "main", (0.2, 1.5))
    assert any("leaves room" in e for e in furniture_errors(plan, {"items": [outside]}, space))


def test_things_that_stand_on_each_other_do_not_collide(studio: tuple[Space, dict[str, Any]]) -> None:
    space, plan = studio
    table = item("coffee_table", "main", (2.5, 1.5))
    lamp = item("table_lamp", "main", (2.5, 1.5), z=0.4)
    lamp["id"] = "lamp"
    rug = item("rug", "main", (2.5, 1.5))
    rug["id"] = "rug"
    assert furniture_errors(plan, {"items": [table, lamp, rug]}, space) == []


def test_validator_keeps_a_walkway_open() -> None:
    plan = load_plan("railway")  # the corridor is 1.1 m wide and links the front door with the doors on both sides
    space = Space(plan)
    along_the_wall = {"items": [item("sideboard", "corridor", (3.1, 4.7), facing=-90, size=[1.6, 0.3, 0.8])]}
    assert furniture_errors(plan, along_the_wall, space) == []  # leaves 0.8 m
    across = {"items": [item("sideboard", "corridor", (3.1, 4.3), facing=0, size=[1.0, 1.05, 0.8])]}
    assert any("walkway" in e for e in furniture_errors(plan, across, space))


def test_validator_keeps_the_free_space_in_front_of_a_wardrobe(studio: tuple[Space, dict[str, Any]]) -> None:
    space, plan = studio
    wardrobe = {**item("wardrobe", "main", (3.0, 0.45), facing=90), "id": "w"}  # needs 0.8 m in front
    sofa = {**item("sofa", "main", (3.0, 1.2), facing=-90), "id": "s"}
    errs = furniture_errors(plan, {"items": [wardrobe, sofa]}, space)
    assert any("in front of w" in e for e in errs)


def test_wanted_and_unwanted_kinds_are_checked() -> None:
    items = [item("rug", "main", (1, 1)), item("piano", "main", (1, 1)) | {"kind": "other"}]
    assert wanted_errors(items, [{"kind": "rug"}], [{"kind": "armchair"}]) == []
    assert "asks for a bed in bedroom" in wanted_errors(items, [{"kind": "bed", "room": "bedroom"}], [])[0]
    assert "rules out a rug" in wanted_errors(items, [], [{"kind": "rug"}])[0]
