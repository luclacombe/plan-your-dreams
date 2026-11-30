"""Stage `design`: the free default run, the designer cards (OpenRouter and host), rejected answers, protection of
hand edits, and the CLI."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from design_helpers import load_plan

from plan_your_dreams import spec
from plan_your_dreams.core import cli, stages, tasks
from plan_your_dreams.core.runfolder import HandEdited, Run, read_json, write_json
from plan_your_dreams.design import presets
from plan_your_dreams.design.space import Space
from plan_your_dreams.design.validate import furniture_errors
from plan_your_dreams.spec import checks

FakeOpenRouter = Any  # the `fake` fixture of tests/conftest.py

BRIEF = "A calm home for two. Light oak, soft whites, plants. A piano in the living room, and no rug."


def look(**style: Any) -> dict[str, Any]:
    st = {k: v for k, v in presets.preset("warm-modern").items()}
    st.update(name="oak-and-sage", **style)
    return {
        "style": st,
        "site": {
            "dwelling": "apartment",
            "storeys_above": 1,
            "north_deg": 90,
            "context": {"kind": "city", "view": "a street"},
        },
    }


def piano(room: str = "main", at: tuple[float, float] = (3.95, 0.55), **kw: Any) -> dict[str, Any]:
    add = {
        "op": "add",
        "id": "piano_1",
        "kind": "other",
        "room": room,
        "at": list(at),
        "facing": 90,
        "size": [1.2, 0.6, 1.1],
    }
    return {**add, "desc": "an upright piano in dark wood", "reason": "the brief asks for a piano", **kw}


def edits(*es: dict, wanted: list | None = None, unwanted: list | None = None) -> dict[str, Any]:
    return {"edits": list(es), "wanted": wanted or [], "unwanted": unwanted or []}


def rug_ids(run: Run) -> list[str]:
    return [i["id"] for i in run.load("furnish")["items"] if i["kind"] == "rug"]


def validate_all(run: Run) -> None:
    rep = cli.spec_report(run)
    assert {f: e for f, e in rep.items() if e} == {}
    plan, furnish = run.load("plan"), run.load("furnish")
    assert furniture_errors(plan, furnish, Space(plan)) == []


# ---- the free default run ----------------------------------------------------------------------------------------
def test_no_brief_means_no_model_call(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio")
    assert stages.run_stage(run, "design") == "ran"
    assert fake.requests == [] and run.spent() == 0
    validate_all(run)
    style, site = run.load("style"), run.load("site")
    assert style["name"] == "warm-modern" and style["x_source"] == {"preset": "warm-modern", "brief": False}
    assert site["dwelling"] == "apartment" and site["neighbours"] == []
    assert all(i["layer"] == "style" and i["desc"] for i in run.load("furnish")["items"])
    assert run.path("work", "design", "topdown.png").exists()


@pytest.mark.parametrize("plan", ["sample", "studio", "railway", "lshape"])
def test_default_run_is_valid_on_every_plan(make_run: Any, sample_run: Run, fake: FakeOpenRouter, plan: str) -> None:
    run = sample_run if plan == "sample" else make_run(plan)
    assert stages.run_stage(run, "design") == "ran"
    assert stages.run_stage(run, "cameras") == "ran"
    validate_all(run)
    assert fake.requests == []
    furnish = run.load("furnish")
    assert checks.shots_errors(run.load("plan"), run.load("shots"), furnish) == []


def test_descriptions_follow_the_style_materials(make_run: Any) -> None:
    run = make_run("studio", brief="style: industrial\n")
    stages.run_stage(run, "design")
    sofa = next(i for i in run.load("furnish")["items"] if i["kind"] == "sofa")
    assert "cognac leather" in sofa["desc"]
    assert run.load("style")["name"] == "industrial"


def test_unknown_style_is_refused_with_the_choices(make_run: Any) -> None:
    run = make_run("studio", brief="style: baroque\n")
    with pytest.raises(spec.SpecError, match="warm-modern"):
        stages.run_stage(run, "design")
    assert not run.exists("furnish")


def test_the_style_line_is_not_part_of_the_brief() -> None:
    assert presets.style_name("hello\nStyle: Warm Modern\nmore") == "warm-modern"
    assert presets.brief_text("style: industrial\n\nBig windows.") == "Big windows."
    assert presets.set_style_line("A brief.", "scandinavian") == "style: scandinavian\n\nA brief."
    assert presets.set_style_line("style: industrial\nA brief.", "scandinavian").startswith("style: scandinavian")


# ---- designer cards through OpenRouter -------------------------------------------------------------------------
def test_brief_is_answered_by_two_cards_and_applied(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief=BRIEF)
    fake.replies += [json.dumps(look()), json.dumps(edits(piano(), wanted=[{"kind": "other", "room": "main"}]))]
    assert stages.run_stage(run, "design") == "ran"
    assert len(fake.requests) == 2
    assert {r["model"] for r in fake.requests} == {"anthropic/claude-sonnet-5.5"}
    style, furnish = run.load("style"), run.load("furnish")
    assert style["name"] == "oak-and-sage" and style["x_source"]["brief"] and style["x_source"]["call"]
    assert run.load("site")["context"]["view"] == "a street"
    p = next(i for i in furnish["items"] if i["id"] == "piano_1")
    assert p["layer"] == "brief" and p["desc"] == "an upright piano in dark wood" and p["prov"]["call"]
    assert all(i["layer"] == "style" for i in furnish["items"] if i["id"] != "piano_1")
    assert run.spent() == pytest.approx(0.002)
    validate_all(run)


def test_the_furniture_card_sees_the_layout_and_the_brief(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief=BRIEF)
    fake.replies += [json.dumps(look()), json.dumps(edits())]
    stages.run_stage(run, "design")
    text = json.dumps(fake.requests[1])
    assert "A piano in the living room" in text and "main_sofa" in text and "swings_into" in text
    assert run.path("tasks", "design-furniture.json").exists()


def test_a_rejected_answer_goes_back_with_the_reasons(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief=BRIEF)
    on_window = piano(at=(2.65, 1.2), facing=0, size=[4.0, 2.0, 1.5])  # too big to stand anywhere, over the windows
    fake.replies += [json.dumps(look()), json.dumps(edits(on_window)), json.dumps(edits(piano()))]
    stages.run_stage(run, "design")
    assert len(fake.requests) == 3
    retry = fake.last_text()
    assert "rejected" in retry and "window win_s2" in retry
    assert any(i["id"] == "piano_1" for i in run.load("furnish")["items"])
    validate_all(run)


def test_an_item_the_model_puts_on_a_window_is_moved_to_a_valid_spot(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief=BRIEF)
    on_window = piano(at=(3.95, 0.4), size=[1.2, 0.6, 1.5])  # 1.5 m tall against the south window, sill 0.8
    fake.replies += [json.dumps(look()), json.dumps(edits(on_window, wanted=[{"kind": "other"}]))]
    stages.run_stage(run, "design")
    assert len(fake.requests) == 2  # accepted at once: no retry needed
    furnish = run.load("furnish")
    p = next(i for i in furnish["items"] if i["id"] == "piano_1")
    assert p["box"]["at"] != [3.95, 0.4]
    assert any("edit 1 (add piano_1): moved" in n for n in furnish["x_notes"])
    validate_all(run)


def test_a_chair_follows_the_desk_it_was_placed_at(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("railway", brief="A desk with a chair in the living room.")
    desk = piano(room="living", at=(2.4, 0.3), size=[1.2, 0.6, 0.75], kind="desk", id="desk_1", facing=90)
    chair = piano(room="living", at=(2.4, 0.85), size=[0.45, 0.5, 0.85], kind="desk_chair", id="chair_1", facing=-90)
    fake.replies += [json.dumps(look()), json.dumps(edits(desk, chair, wanted=[{"kind": "desk"}]))]
    stages.run_stage(run, "design")
    items = {i["id"]: i for i in run.load("furnish")["items"]}
    assert items["desk_1"]["box"]["at"] != [2.4, 0.3]  # the desk had to move
    dx, dy = (a - b for a, b in zip(items["chair_1"]["box"]["at"], items["desk_1"]["box"]["at"], strict=True))
    assert dx * dx + dy * dy < 1.0  # and the chair came along
    validate_all(run)


def test_when_the_card_fails_the_edits_that_can_stand_are_kept(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief=BRIEF)
    impossible = piano(id="piano_2", at=(2.65, 1.2), facing=0, size=[4.0, 2.0, 1.5])
    plant = {**piano(id="plant_1", kind="plant", at=(4.9, 3.9), size=[0.4, 0.4, 1.0]), "desc": "a leafy plant"}
    bad = json.dumps(edits(plant, impossible))
    fake.replies += [json.dumps(look()), bad, bad]
    stages.run_stage(run, "design")
    furnish = run.load("furnish")
    ids = {i["id"] for i in furnish["items"]}
    assert "plant_1" in ids and "piano_2" not in ids
    assert any("salvaged" in n and "piano_2" in n and "dropped" in n for n in furnish["x_notes"])
    assert next(i for i in furnish["items"] if i["id"] == "plant_1")["prov"]["note"] == "from the brief"
    validate_all(run)


def test_a_wanted_kind_lost_in_salvage_is_placed_by_the_layout_engine(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("sample", brief="A desk in the living room.")
    impossible = piano(room="living", id="piano_2", at=(3.6, 2.2), facing=0, size=[6.0, 3.5, 1.5])
    bad = json.dumps(edits(impossible, wanted=[{"kind": "desk", "room": "living"}]))
    fake.replies += [json.dumps(look()), bad, bad]
    stages.run_stage(run, "design")
    furnish = run.load("furnish")
    kinds = {i["kind"] for i in furnish["items"] if i["room"] == "living" and i["layer"] == "brief"}
    assert kinds == {"desk", "desk_chair"}
    assert any("placed the desk for living" in n for n in furnish["x_notes"])
    validate_all(run)


def test_an_unwanted_kind_must_really_be_gone(make_run: Any, fake: FakeOpenRouter) -> None:
    probe = make_run("studio")
    stages.run_stage(probe, "design")
    removes = [{"op": "remove", "id": i, "reason": "the brief rules out rugs"} for i in rug_ids(probe)]
    assert removes
    run = make_run("studio", brief="No rug anywhere.")
    forgot = edits(unwanted=[{"kind": "rug"}])  # says "no rug" but removes nothing
    fake.replies += [json.dumps(look()), json.dumps(forgot), json.dumps(edits(*removes, unwanted=[{"kind": "rug"}]))]
    stages.run_stage(run, "design")
    assert "rules out a rug" in fake.last_text() or "rules out a rug" in json.dumps(fake.requests[2])
    assert rug_ids(run) == []
    validate_all(run)


def test_edits_that_keep_failing_are_reported_not_dropped_silently(
    make_run: Any, fake: FakeOpenRouter, capsys: pytest.CaptureFixture
) -> None:
    run = make_run("studio", brief=BRIEF)
    bad = json.dumps(edits(piano(room="nowhere")))
    fake.replies += [json.dumps(look()), bad, bad]
    assert stages.run_stage(run, "design") == "ran"
    furnish = run.load("furnish")
    assert not any(i["id"] == "piano_1" for i in furnish["items"])
    assert any("furniture edits were not accepted" in n and "unknown room" in n for n in furnish["x_notes"])
    assert "were not accepted" in capsys.readouterr().err
    assert read_json(run.path("tasks", "design-furniture.json"))["status"] == "failed"
    assert run.load("style")["name"] == "oak-and-sage"  # the other card's answer still counts


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        ({"by_room": {"attic": {"wall": "bare brick"}}}, "unknown room id"),
        ({"refs": [{"id": "r1", "file": "input/refs/none.png", "about": "x"}]}, "not a reference image"),
        ({"look": "short"}, "paragraph"),
    ],
)
def test_style_answers_are_checked(make_run: Any, fake: FakeOpenRouter, patch: dict, reason: str) -> None:
    run = make_run("studio", brief="Warm and calm, please.")
    fake.replies += [json.dumps(look(**patch)), json.dumps(look()), json.dumps(edits())]
    stages.run_stage(run, "design")
    assert reason in fake.requests[1]["messages"][-1]["content"][-1]["text"]  # the retry carries the reason
    validate_all(run)


def test_an_outdoor_room_cannot_be_given_the_interior_floor_by_the_designer(
    make_run: Any, fake: FakeOpenRouter
) -> None:
    run = make_run("railway", brief="Warm and calm, please.")
    indoor = presets.preset("warm-modern")["surfaces"]["floor"]
    fake.replies += [
        json.dumps(look(by_room={"balcony": {"floor": indoor}})),
        json.dumps(look(by_room={"balcony": {"floor": "pale grey gravel"}})),
        json.dumps(edits()),
    ]
    stages.run_stage(run, "design")
    assert "cannot have the interior floor" in fake.requests[1]["messages"][-1]["content"][-1]["text"]
    assert run.load("style")["by_room"]["balcony"]["floor"] == "pale grey gravel"
    validate_all(run)


def test_site_neighbours_must_stand_outside_the_plan(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief="Next to a tall building.")
    bad = look()
    bad["site"]["neighbours"] = [{"box": {"at": [2.0, 2.0], "size": [10, 10, 12], "facing": 0}}]
    good = look()
    good["site"]["neighbours"] = [{"box": {"at": [2.0, -9.0], "size": [20, 10, 12], "facing": 90}}]
    fake.replies += [json.dumps(bad), json.dumps(good), json.dumps(edits())]
    stages.run_stage(run, "design")
    assert "overlaps the home" in fake.requests[1]["messages"][-1]["content"][-1]["text"]
    assert len(run.load("site")["neighbours"]) == 1


def test_reference_images_are_attached_to_the_look_card(make_run: Any, fake: FakeOpenRouter, tmp_path: Path) -> None:
    from PIL import Image

    run = make_run("studio")
    ref = run.path("input", "refs", "mood.png")
    ref.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (200, 180, 150)).save(ref)
    ans = look(refs=[{"id": "mood", "file": "input/refs/mood.png", "about": "warm oak and linen", "kinds": ["sofa"]}])
    fake.replies += [json.dumps(ans)]
    stages.run_stage(run, "design")  # no brief text: only the look card, with the image
    assert len(fake.requests) == 1
    parts = fake.requests[0]["messages"][-1]["content"]
    assert any(p["type"] == "image_url" for p in parts)
    assert run.load("style")["refs"][0]["id"] == "mood"


def test_a_budget_stop_leaves_no_half_written_design(make_run: Any, fake: FakeOpenRouter) -> None:
    from plan_your_dreams.core.runfolder import BudgetExceeded

    run = make_run("studio", brief=BRIEF, budget=0.001)
    with pytest.raises(BudgetExceeded):
        stages.run_stage(run, "design")
    assert not any(run.exists(f) for f in ("site", "style", "furnish"))
    assert run.info["stages"]["design"]["status"] == "failed"


# ---- the host path -----------------------------------------------------------------------------------------------
def answer(run: Run, card_id: str, obj: Any) -> list[str]:
    card = read_json(run.path("tasks", f"{card_id}.json"))
    write_json(run.path(card["output"]), obj)
    return tasks.done(run, card_id)


def test_host_answers_the_designer_cards(make_run: Any, fake: FakeOpenRouter) -> None:
    run = make_run("studio", brief=BRIEF, executor="host")
    with pytest.raises(tasks.TaskPending) as e:
        stages.run_stage(run, "design")
    assert sorted(e.value.cards) == ["design-furniture", "design-look"]
    assert run.info["stages"]["design"]["status"] == "pending"
    assert not any(run.exists(f) for f in ("site", "style", "furnish"))
    assert answer(run, "design-look", look()) == []
    assert answer(run, "design-furniture", edits(piano())) == []
    assert stages.run_stage(run, "design") == "ran"
    assert fake.requests == [] and run.spent() == 0  # the host's model, at no cost
    assert any(i["id"] == "piano_1" for i in run.load("furnish")["items"])
    validate_all(run)


def test_a_host_answer_that_breaks_a_rule_is_caught_on_the_rerun(make_run: Any) -> None:
    run = make_run("studio", brief=BRIEF, executor="host")
    with pytest.raises(tasks.TaskPending):
        stages.run_stage(run, "design")
    answer(run, "design-look", look())
    answer(run, "design-furniture", edits(piano(at=(2.65, 1.2), facing=0, size=[4.0, 2.0, 1.5])))  # fits nowhere
    with pytest.raises(tasks.TaskPending) as e:
        stages.run_stage(run, "design")
    assert e.value.cards == ["design-furniture"]
    card = read_json(run.path("tasks", "design-furniture.json"))
    assert card["status"] == "pending" and any("piano_1" in x for x in card["errors"])
    assert run.path("work", "design", "furniture_edits.rejected1.json").exists()
    answer(run, "design-furniture", edits(piano()))
    assert stages.run_stage(run, "design") == "ran"


def test_an_invented_furniture_id_goes_back_to_the_designer_instead_of_failing_every_rerun(make_run: Any) -> None:
    run = make_run("studio", brief=BRIEF, executor="host")
    with pytest.raises(tasks.TaskPending):
        stages.run_stage(run, "design")
    answer(run, "design-look", look())
    answer(run, "design-furniture", edits(piano(id="Extra 9")))  # not a valid id: furnish.json would be refused
    with pytest.raises(tasks.TaskPending) as e:  # the card check rejects it, so the card is asked again
        stages.run_stage(run, "design")
    assert e.value.cards == ["design-furniture"]
    card = read_json(run.path("tasks", "design-furniture.json"))
    assert any("'Extra 9' is not a valid id" in x for x in card["errors"])
    answer(run, "design-furniture", edits(piano()))
    assert stages.run_stage(run, "design") == "ran"
    validate_all(run)


def piano_at(run: Run) -> list[float]:
    return next(i for i in run.load("furnish")["items"] if i["id"] == "piano_1")["box"]["at"]


def test_a_design_answer_edited_after_it_was_accepted_takes_effect_and_only_what_depends_on_it_reruns(
    make_run: Any,
) -> None:
    run = make_run("studio", brief=BRIEF, executor="host")
    with pytest.raises(tasks.TaskPending):
        stages.run_stage(run, "design")
    answer(run, "design-look", look())
    answer(run, "design-furniture", edits(piano()))
    assert stages.run_stage(run, "design") == "ran"
    assert stages.run_stage(run, "design") == "up to date"  # the answers the stage just read are part of its record
    assert stages.run_stage(run, "cameras") == "ran" and stages.run_stage(run, "cameras") == "up to date"
    before = piano_at(run)
    spent = run.spent()

    write_json(run.path("work", "design", "furniture_edits.json"), edits(piano(at=(2.2, 0.55))))  # revise the answer
    assert stages.run_stage(run, "design") == "ran"
    assert piano_at(run) != before  # the edited answer is the one applied (nudged to a valid spot)
    assert stages.run_stage(run, "cameras") == "ran"  # furnish.json changed: what reads it follows
    assert run.spent() == spent and run.info["stages"]["design"]["status"] == "done"
    assert stages.run_stage(run, "design") == "up to date" and stages.run_stage(run, "cameras") == "up to date"

    write_json(run.path("work", "design", "furniture_edits.json"), edits(piano(at=(2.2, 0.55))))  # same text again
    assert stages.run_stage(run, "design") == "up to date"


def test_revising_the_look_answer_leaves_furniture_answer_alone(make_run: Any) -> None:
    run = make_run("studio", brief=BRIEF, executor="host")
    with pytest.raises(tasks.TaskPending):
        stages.run_stage(run, "design")
    answer(run, "design-look", look())
    answer(run, "design-furniture", edits(piano()))
    stages.run_stage(run, "design")
    items = run.load("furnish")["items"]
    revised = look()
    revised["style"]["name"] = "a-new-name"
    write_json(run.path("work", "design", "look.json"), revised)
    assert stages.run_stage(run, "design") == "ran" and run.load("style")["name"] == "a-new-name"
    assert [i["id"] for i in run.load("furnish")["items"]] == [i["id"] for i in items]


# ---- protection and the CLI --------------------------------------------------------------------------------------
def test_hand_edited_outputs_are_kept_and_protected(make_run: Any) -> None:
    run = make_run("studio")
    stages.run_stage(run, "design")
    furnish = run.load("furnish")
    furnish["items"] = [i for i in furnish["items"] if i["kind"] != "plant"]
    write_json(run.path("furnish.json"), furnish)
    assert stages.run_stage(run, "design") == "provided"
    assert not any(i["kind"] == "plant" for i in run.load("furnish")["items"])
    (run.path("input")).mkdir(exist_ok=True)
    run.path("input", "brief.md").write_text("style: industrial\n")  # inputs changed: the rerun would replace the edit
    with pytest.raises(HandEdited):
        stages.run_stage(run, "design")
    assert stages.run_stage(run, "design", force=True) == "ran"


def test_the_design_stage_is_make_like(make_run: Any) -> None:
    run = make_run("studio")
    assert stages.run_stage(run, "design") == "ran"
    assert stages.run_stage(run, "design") == "up to date"
    plan = read_json(run.path("plan.json"))
    plan2 = copy.deepcopy(plan)
    plan2["x_note"] = "touched"
    write_json(run.path("plan.json"), plan2)
    assert run.stale() == {"design": ["plan.json"]}


def test_cli_design_writes_the_style_line_and_runs(make_run: Any, capsys: pytest.CaptureFixture) -> None:
    run = make_run("studio")
    with pytest.raises(SystemExit) as e:
        cli.main(["design", str(run.dir), "--style", "scandinavian"])
    assert e.value.code == 0
    assert run.path("input", "brief.md").read_text().startswith("style: scandinavian")
    assert run.load("style")["name"] == "scandinavian"
    with pytest.raises(SystemExit) as e:
        cli.main(["design", str(run.dir), "--style", "industrial"])
    assert e.value.code == 0  # the stage's own outputs were not edited, so the changed brief just reruns it
    assert run.load("style")["name"] == "industrial"
    assert "design   ran" in capsys.readouterr().out


def test_cli_cameras_takes_user_shots(make_run: Any, tmp_path: Path) -> None:
    run = make_run("studio")
    stages.run_stage(run, "design")
    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps({
        "schema": spec.tag("shots"), "resolution": [1280, 720], "sensor_mm": 36,
        "shots": [{"id": "mine", "room": "main", "at": [3.0, 1.0], "heading": 90, "lens": 20}],
    }))  # fmt: skip
    with pytest.raises(SystemExit) as e:
        cli.main(["cameras", str(run.dir), "--shots", str(mine)])
    assert e.value.code == 0
    assert any(s["id"] == "mine" and s["user_directed"] for s in run.load("shots")["shots"])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": spec.tag("shots"), "shots": []}))
    with pytest.raises(SystemExit) as e:
        cli.main(["cameras", str(run.dir), "--shots", str(bad)])
    assert e.value.code == 5  # not a shots.json


def test_plan_view_is_complete_for_a_model() -> None:
    from plan_your_dreams.design.stage import plan_view

    v = plan_view(Space(load_plan("studio")))
    assert {r["id"] for r in v["rooms"]} == {"main", "bath", "hall"}
    assert next(o for o in v["openings"] if o["id"] == "d_front")["swings_into"] == "hall"
