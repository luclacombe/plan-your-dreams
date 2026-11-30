"""Shared geometry on the sample apartment: the answers every component relies on."""

from __future__ import annotations

import math

import pytest

from plan_your_dreams.core import geom


def _opening(plan: dict, oid: str) -> dict:
    return next(o for o in plan["openings"] if o["id"] == oid)


def test_rooms_along_facade_inside_and_out(sample: dict) -> None:
    plan = sample["plan"]
    w = geom.walls_by_id(plan)["w_south"]
    inside = [r for r, *_ in geom.rooms_along(plan, w, "left")]
    outside = [r for r, *_ in geom.rooms_along(plan, w, "right")]
    assert inside == ["junction", "living", "junction", "bedroom2", "junction"]
    assert outside == ["outside", "junction", "balcony", "junction", "outside"]  # railings meet the facade
    living = next(iv for iv in geom.rooms_along(plan, w, "left") if iv[0] == "living")
    assert living[1] == pytest.approx(0.2, abs=0.06) and living[2] == pytest.approx(7.1, abs=0.06)


def test_rooms_joined_and_door_leaf(sample: dict) -> None:
    plan = sample["plan"]
    d = _opening(plan, "d_living")
    assert geom.rooms_joined(plan, d) == {"left": "hall", "right": "living"}
    leaf = geom.door_leaf(plan, d, 90)
    assert leaf.side == "left" and leaf.width == pytest.approx(0.93)
    assert leaf.hinge == pytest.approx((3.835, 4.4)) and leaf.tip == pytest.approx((3.835, 5.33))
    closed = geom.door_leaf(plan, d, 0)
    assert math.dist(closed.hinge, closed.tip) == pytest.approx(0.93)
    assert closed.tip[1] == pytest.approx(4.4)  # lies in the wall
    assert geom.door_leaf(plan, _opening(plan, "win_living_w"), 90) is None


def test_door_angle_defaults_and_shot_override(sample: dict) -> None:
    plan = sample["plan"]
    assert geom.door_angle(_opening(plan, "d_front")) == 0
    assert geom.door_angle(_opening(plan, "d_bath")) == 90
    assert geom.door_angle(_opening(plan, "d_bath"), {"doors": {"d_bath": 0}}) == 0


def test_normalize_fills_defaults_without_touching_input(sample: dict) -> None:
    plan, shots = sample["plan"], sample["shots"]
    next(w for w in plan["walls"] if w["kind"] == "railing").pop("height", None)
    next(w for w in plan["walls"] if w["kind"] == "facade").pop("height", None)
    for oid in ("win_living_w", "d_living"):
        _opening(plan, oid).pop("sill", None)
    n = geom.normalize(plan=plan, shots=shots)
    assert next(w for w in n["plan"]["walls"] if w["kind"] == "railing")["height"] == 1.0
    assert next(w for w in n["plan"]["walls"] if w["kind"] == "facade")["height"] == plan["storey"]["ceiling_height"]
    assert _opening(n["plan"], "win_living_w")["sill"] == 0.9
    assert _opening(n["plan"], "d_living")["sill"] == 0.0
    balcony = next(r for r in n["plan"]["rooms"] if r["id"] == "balcony")
    assert balcony["outdoor"] and "ceiling_height" not in balcony
    bath = next(s for s in n["shots"]["shots"] if s["id"] == "bath")
    assert bath["doors"]["d_bath"] == 0 and bath["doors"]["d_front"] == 0 and bath["doors"]["d_bed"] == 90
    outdoor = next(s for s in n["shots"]["shots"] if s["id"] == "balcony")
    assert outdoor["eye"] == geom.DEFAULT_EYE_OUTDOOR
    assert "doors" not in shots["shots"][0]  # the input is not modified


def test_box_corners_face_the_heading() -> None:
    box = {"at": [0, 0], "size": [2.0, 1.0, 0.8], "facing": 90}
    poly = geom.box_polygon(box)
    assert poly.area == pytest.approx(2.0)
    minx, miny, maxx, maxy = poly.bounds
    assert (maxx - minx, maxy - miny) == pytest.approx((2.0, 1.0))  # width across the facing direction


def test_surface_lookup_order(sample: dict) -> None:
    style = {
        "surfaces": {"wall": "white"},
        "by_kind": {"bathroom": {"wall": "tile"}},
        "by_room": {"bath": {"wall": "green tile"}},
    }
    assert geom.surface(style, {"id": "bath", "kind": "bathroom"}, "wall") == "green tile"
    assert geom.surface(style, {"id": "bath2", "kind": "bathroom"}, "wall") == "tile"
    assert geom.surface(style, {"id": "living", "kind": "living"}, "wall") == "white"
    assert geom.surface(style, {"id": "living", "kind": "living"}, "floor") is None


# ---- outdoor floors ------------------------------------------------------------------------------------------------
STYLE = {
    "surfaces": {"wall": "white", "floor": "light oak boards", "ceiling": "plaster"},
    "by_kind": {"balcony": {"floor": "grey concrete tiles"}, "bathroom": {"floor": "dark tiles"}},
}


def floor_of(kind: str, name: str, style: dict | None = None, **extra: object) -> str | None:
    room = {"id": name.lower().replace(" ", "_"), "kind": kind, "name": name, **extra}
    return geom.surface(style or STYLE, room, "floor")


def test_an_outdoor_room_never_gets_the_interior_floor() -> None:
    for kind in ("balcony", "terrace", "loggia", "garden"):
        assert "oak" not in floor_of(kind, kind.title())
    assert "oak" not in floor_of("other", "Yard", outdoor=True)  # any outdoor room, whatever the reader called it
    assert floor_of("bedroom", "Bedroom") == "light oak boards"  # indoors nothing changed
    assert floor_of("bathroom", "Bathroom") == "dark tiles"


def test_a_green_roof_gets_a_planted_surface_whatever_kind_it_was_read_as() -> None:
    for kind, name in (("garden", "Roof"), ("terrace", "Green roof"), ("other", "roof garden")):
        assert floor_of(kind, name, outdoor=True) == geom.PLANTED_FLOOR, name
    assert "green roof" in geom.PLANTED_FLOOR and "low" in geom.PLANTED_FLOOR
    assert floor_of("terrace", "Gravel strip") == geom.GRAVEL_FLOOR
    assert floor_of("garden", "Garden") == geom.LAWN_FLOOR
    assert floor_of("terrace", "Back terrace") == geom.HARD_FLOOR  # no style text for the kind: a hard outdoor floor


def test_the_styles_outdoor_text_wins_over_the_default_and_the_room_wins_over_the_style() -> None:
    assert floor_of("balcony", "Balcony") == "grey concrete tiles"
    assert floor_of("balcony", "Gravel balcony") == geom.GRAVEL_FLOOR  # the room's own name says what it is
    by_room = {**STYLE, "by_room": {"roof_2": {"floor": "thick moss and succulents"}}}
    assert floor_of("garden", "Roof 2", by_room) == "thick moss and succulents"
    assert geom.surface(STYLE, {"id": "g", "kind": "garden", "name": "Garden"}, "wall") == "white"  # only floors change


def test_only_a_planted_outdoor_room_is_planted() -> None:
    assert geom.is_planted({"id": "roof_2", "kind": "garden", "name": "Roof 2"})
    assert not geom.is_planted({"id": "balcony", "kind": "balcony", "name": "Balcony"})
    assert not geom.is_planted({"id": "green_room", "kind": "bedroom", "name": "Green room"})
    assert geom.is_outdoor({"id": "x", "kind": "other", "outdoor": True}) and not geom.is_outdoor(
        {"id": "x", "kind": "hall"}
    )
