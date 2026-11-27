"""Inventory, faint rules, structure strip, prompt compiler and prompt checks on tests/fixtures/passes-minimal."""

from __future__ import annotations

import dataclasses

import pytest

from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.render import checks, inventory, loop
from plan_your_dreams.render import compile as C
from plan_your_dreams.render import stage as render_stage
from plan_your_dreams.render.inventory import Item, Stats


@pytest.fixture
def ctx(frun: Run) -> loop.ShotCtx:
    sc = render_stage.scene(frun)
    return loop.prepare(frun, sc, render_stage.shots(frun)[0])


def test_glass_is_counted_in_id_glass_and_what_is_behind_it_is_seen_through_it(ctx: loop.ShotCtx) -> None:
    by = ctx.inv.by_label()
    win = by["win_living_w"]
    assert win.category == "opening" and win.parts["glass"].px > 0  # glass has no pixels in id.png
    assert by["neighbour_0"].stats.through_glass > 0.9
    assert by["sofa"].stats.through_glass == 0


def test_bbox_is_not_clipped_so_the_door_leaf_next_to_the_camera_is_cut_off(ctx: loop.ShotCtx) -> None:
    leaf = ctx.inv.by_label()["d_living"].parts["leaf"]
    assert leaf.in_frame == pytest.approx(0.545, abs=0.01)
    assert leaf.cut_off and "left" in leaf.edges


def test_a_part_with_no_pixels_is_never_described(ctx: loop.ShotCtx) -> None:
    tall = ctx.inv.by_label()["kitchen_tall"]
    assert tall.parts["oven"].px == 0 and tall.parts["fridge"].px > 0
    assert tall.hidden_parts == ["oven"]
    c = ctx.prompts[1]
    assert "oven" not in c.text.lower() and "fridge" in c.text.lower()
    assert "oven" not in ctx.prompts[1].checklist.lower()
    assert not checks.no_hidden_parts(ctx.inv, c, ctx.scene)
    broken = dataclasses.replace(
        c, lines=[*c.lines, ("kitchen_tall", "- a tall unit with a built-in oven at eye height.")]
    )
    assert checks.no_hidden_parts(ctx.inv, broken, ctx.scene)


def test_one_structure_row_per_pier_window_and_door(ctx: loop.ShotCtx) -> None:
    rows = ctx.prompts[1].rows
    assert [r.kind for r in rows] == ["leaf", "window", "wall", "window", "wall"]
    assert rows[2].x0 == pytest.approx(0.40, abs=0.01) and rows[2].x1 == pytest.approx(0.50, abs=0.01)
    assert "flat plain white surface" in rows[0].text  # too close to show its edges: never called a door
    assert "glass door" in rows[3].text and "window" in rows[1].text
    assert not checks.one_row_per_piece(ctx.prompts[1])
    split = dataclasses.replace(ctx.prompts[1], rows=[rows[0], rows[1], rows[1], *rows[2:]])
    assert checks.one_row_per_piece(split)


def test_prompt_checks_pass_on_the_fixture(ctx: loop.ShotCtx) -> None:
    assert checks.failures(checks.run_all(ctx.inv, ctx.prompts[1], ctx.scene)) == []


def test_checks_catch_a_size_word_against_the_measurement_and_a_false_cut_off(ctx: loop.ShotCtx) -> None:
    c = ctx.prompts[1]
    sofa = "- in the centre: a small sofa; it is cut off by the left edge."
    bad = dataclasses.replace(c, lines=[(lab, line) for lab, line in c.lines if lab != "sofa"] + [("sofa", sofa)])
    assert checks.size_words_match(ctx.inv, bad)
    assert checks.no_false_cut_off(ctx.inv, bad)


def test_checks_catch_an_undescribed_object(ctx: loop.ShotCtx) -> None:
    c = ctx.prompts[1]
    bad = dataclasses.replace(c, lines=[(lab, line) for lab, line in c.lines if lab != "plant"])
    assert checks.everything_covered(ctx.inv, bad) and not checks.everything_covered(ctx.inv, c)


def test_size_words_come_from_the_measurement_not_the_spec() -> None:
    assert C.strip_size_words("a large framed photo and a small vase") == "a framed photo and a vase"
    assert C.strip_size_words("a big, oak table") == "an oak table"


def test_checklist_names_labels_and_the_prompt_is_compiled_from_the_specs(ctx: loop.ShotCtx) -> None:
    cl = ctx.prompts[1].checklist
    for label in ("[sofa]", "[plant]", "[kitchen_tall]", "[w_rail_s]", "[neighbour_0]"):
        assert label in cl
    text = ctx.prompts[1].text
    assert "oatmeal linen" in text  # furnish.json desc
    assert "wide-plank light oak floor" in text  # style surfaces via geom.surface
    assert ctx.scene.style["look"] in text and "Framing is locked" in text
    assert ctx.labels == {"sofa", "plant", "kitchen_tall", "w_rail_s", "neighbour_0"}


def _item(label: str, room: str, share: float, dist: float = 3.0, in_frame: float = 1.0, hidden: float = 0.0) -> Item:
    return Item(
        label,
        "furnish",
        label,
        "furniture",
        room,
        [1],
        Stats(px=1, share=share, dist=dist, in_frame=in_frame, hidden=hidden),
    )


def _faint(items: list[Item], cam_room: str = "living", room_share: dict | None = None) -> dict[str, list[str]]:
    inv = inventory.Inventory("s", cam_room, False, items, room_share or {"living": 0.9, "hall": 0.02}, 0.0, None)  # type: ignore[arg-type]
    inventory.mark_faint(inv)
    return {i.label: i.faint for i in items}


def test_faint_rules() -> None:
    f = _faint(
        [
            _item("sofa", "living", 0.2),
            _item("vase", "living", 0.004, hidden=0.7),  # mostly hidden
            _item("chair", "living", 0.004, in_frame=0.2),  # mostly outside the frame
            _item("photo", "living", 0.004, dist=7.0),  # far but fully visible and unhidden: not faint
            _item("cup", "living", 0.004, dist=7.0, hidden=0.3),  # far and small and partly hidden: faint
            _item("rug", "living", 0.012, hidden=0.9),  # 1% of the frame or more: never faint
            _item("umbrella_stand", "hall", 0.0009, dist=10.0),  # top object of a minor room: not protected
        ]
    )
    assert f["sofa"] == [] and f["photo"] == [] and f["rug"] == []
    assert f["vase"] and f["chair"] and f["cup"] and f["umbrella_stand"]


def test_the_top_object_of_a_main_room_is_protected() -> None:
    f = _faint([_item("sofa", "living", 0.0009, dist=9.0, in_frame=0.2)])
    assert f["sofa"] == []
    f = _faint([_item("bed", "bedroom", 0.0009, dist=9.0)], room_share={"living": 0.6, "bedroom": 0.3})
    assert f["bed"] == []  # its room is a main part of the frame


def test_edge_words_name_every_edge_once() -> None:
    assert C.edge_words(["left"]) == "left edge"
    assert C.edge_words(["right", "top", "bottom"]) == "right, top and bottom edges"


def test_a_structural_fixture_gets_its_own_row_in_the_strip(ctx: loop.ShotCtx) -> None:
    from plan_your_dreams.render.structure import strip

    wall = next(r for r in ctx.prompts[1].rows if r.kind == "wall")
    ref = wall.piece.split(":")[1]
    rows = strip(ctx.inv, {ref})
    col = [r for r in rows if r.kind == "column"]
    assert col and C.row_text(ctx.scene, ctx.inv, col[0]).startswith("a column, floor to ceiling")


def test_the_lamp_rule_is_added_only_when_a_lamp_clearly_shows(ctx: loop.ShotCtx) -> None:
    assert C.RULES_LAMPS not in ctx.prompts[1].text  # no lamp in the fixture shot
    plant = ctx.inv.by_label()["plant"]
    lamp_scene = dataclasses.replace(
        ctx.scene,
        furnish={
            **ctx.scene.furnish,
            "items": [{**i, "kind": "floor_lamp"} if i["id"] == plant.ref else i for i in ctx.scene.furnish["items"]],
        },
    )
    assert C.RULES_LAMPS in C.compile_prompt(lamp_scene, ctx.inv).text
