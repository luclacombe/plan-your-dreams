"""The confirm loop on synthetic readings (no model): answers applied by code, questions with options and defaults,
checks from geometry, the defaults register as questions, and free text turned into edits (the card replaced)."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from plan_your_dreams import spec
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.plan.v2 import answers as A
from plan_your_dreams.plan.v2 import checks as K
from plan_your_dreams.plan.v2 import confirm
from plan_your_dreams.plan.v2 import interpret as IN
from plan_your_dreams.plan.v2 import pipeline as P
from plan_your_dreams.plan.v2 import questions as Q
from plan_your_dreams.plan.v2 import read as RD
from plan_your_dreams.spec import checks

PPM = 100.0


def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def home() -> dict[str, Any]:
    """a 6 x 4 m home, 100 px per m (page px): a hall on the left, a bedroom above, a bathroom and a store below, each
    room with a door except the bathroom (it has none, and no shower)."""
    wall = lambda a, b, t=20, k="interior": {"a": a, "b": b, "thickness_px": t, "type": k}
    return {
        "scale": {"px_per_m": PPM},
        "walls": [
            wall([100, 100], [700, 100], k="exterior"),
            wall([700, 100], [700, 500], k="exterior"),
            wall([700, 500], [100, 500], k="exterior"),
            wall([100, 500], [100, 100], k="exterior"),
            wall([300, 100], [300, 500]),
            wall([300, 300], [700, 300]),
            wall([500, 300], [500, 500]),
        ],
        "doors": [
            {"id": "d1", "at": [200, 500], "width_px": 90, "between": ["hall", "outside"], "kind": "front door"},
            {"id": "d2", "at": [300, 245], "width_px": 90, "between": ["hall", "bedroom"], "kind": "hinged"},
            {"id": "d3", "at": [620, 300], "width_px": 80, "between": ["bedroom", "store"], "kind": "hinged"},
        ],
        "windows": [],
        "rooms": [
            {"id": "hall", "type": "corridor", "polygon": rect(110, 110, 290, 490)},
            {"id": "bedroom", "type": "bedroom", "polygon": rect(310, 110, 690, 290)},
            {"id": "bathroom", "type": "bathroom", "polygon": rect(310, 310, 490, 490)},
            {"id": "store", "type": "storage", "polygon": rect(510, 310, 690, 490)},
        ],
        "fixtures": [{"id": "f1", "kind": "basin", "room": "bathroom", "box": [320, 320, 380, 360]}],
        "storey": {"heating": "underfloor"},
        "questions": [],
    }


def finish(rd: dict, answers: dict | None = None, **kw: Any) -> dict:
    plan, *_ = P.finish(rd, PPM, scale={"method": "dimensions"}, answers=answers, **kw)
    return plan


def q_by(plan: dict, text: str) -> dict:
    return next(q for q in plan["questions"] if text in q["text"])


def rec(plan: dict, qid: str) -> dict:
    return next(r for r in plan["x_answers"] if r["id"] == qid)


# ---- numbers, options, effects -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, lo, hi, want",
    [("2.7", 2.0, 4.5, 2.7), ("2.7 m", 2.0, 4.5, 2.7), ("2700 mm", 2.0, 4.5, 2.7), ("270 cm", 2.0, 4.5, 2.7),
     ("2700", 2.0, 4.5, 2.7), (2.7, 2.0, 4.5, 2.7), ("about 2,7 metres", 2.0, 4.5, 2.7), ("900", 0.3, 3.5, 0.9),
     ("27 m", 2.0, 4.5, None), ("tall", 2.0, 4.5, None), (True, None, None, None), (float("nan"), None, None, None)],
)  # fmt: skip
def test_numbers_come_in_metres_whatever_the_unit(text, lo, hi, want) -> None:
    got = A.parse_number(text, lo, hi)
    assert got == pytest.approx(want) if want is not None else got is None


def test_options_match_by_words_yes_no_and_prefix() -> None:
    assert A.match_option(["on a sill", "to the floor"], "To the floor.") == "to the floor"
    assert A.match_option(["yes", "no"], "Yes") == "yes"
    assert A.match_option(["a wall", "no wall here"], "yes", "yes_no") == "a wall"  # first option = yes
    assert A.match_option(["a wall", "no wall here"], "no", "yes_no") == "no wall here"
    assert A.match_option(["a door to the hall", "a door to the bedroom", "no door"], "a door to the h") is not None
    assert A.match_option(["one", "two"], "something else") is None


def test_effects_are_checked_one_by_one() -> None:
    rd = A.ensure_ids(copy.deepcopy(home()))
    effects = [
        {"op": "set", "id": "d2", "field": "width_px", "value": 100},  # fine
        {"op": "set", "id": "nope", "field": "width_px", "value": 100},  # no such element
        {"op": "set", "id": "d2", "field": "colour", "value": "red"},  # not a field
        {"op": "set", "id": "d2", "field": "width_px", "value": 9000},  # 90 m wide
        {"op": "add", "list": "doors", "item": {"at": [99999, 20], "kind": "hinged"}},  # far outside the plan
        {"op": "storey", "field": "ceiling_height_m", "value": 12},  # not a ceiling
        {"op": "room", "id": "hall", "field": "type", "value": "study"},  # fine
    ]
    applied, rejected = A.apply_effects(rd, effects, None, PPM)
    assert [e["op"] for e in applied] == ["set", "room"] and len(rejected) == 5
    assert rd["doors"][1]["width_px"] == 100 and rd["rooms"][0]["type"] == "study"
    assert all(r["reason"] for r in rejected)
    assert A.apply_effects(rd, [{"op": "storey", "field": "floor_level", "value": 2.5}], None, PPM)[1]  # whole storeys
    assert rd["storey"].get("floor_level") is None
    assert not A.apply_effects(rd, [{"op": "storey", "field": "floor_level", "value": 2}], None, PPM)[1]
    # "$answer" is metres, a px field takes it converted
    A.apply_effects(rd, [{"op": "set", "id": "d2", "field": "width_px", "value": "$answer"}], 0.8, PPM)
    assert rd["doors"][1]["width_px"] == pytest.approx(80)


# ---- the reader's questions --------------------------------------------------------------------------------------
def reader_questions() -> list[dict]:
    wide = {"op": "set", "id": "d2", "field": "width_px", "value": 140}
    ceiling = {"op": "storey", "field": "ceiling_height_m", "value": "$answer"}
    same = [{"answer": "yes", "effect": []}, {"answer": "no", "effect": []}]  # every answer builds the same thing
    return [
        {"id": "q1", "q": "Is the door between x 300 and 320 near the hall one door or a double door?",
         "about": ["d2"], "at": [300, 245], "kind": "choice", "default": "one door", "why": "the door's width",
         "options": [{"answer": "one door", "effect": []}, {"answer": "double door", "effect": [wide]}]},
        {"id": "q2", "q": "Is the hatched strip in the bedroom a beam?", "about": [], "at": [400, 200],
         "kind": "yes_no", "options": same},
        {"id": "q3", "q": "How high is the ceiling?", "about": [], "at": [400, 200], "kind": "number",
         "options": [{"answer": "$answer", "effect": [ceiling]}]},
        {"id": "q4", "q": "Is this wall a cupboard?", "about": ["w99"], "at": [400, 200], "kind": "yes_no",
         "options": []},  # about something that is not in the reading
    ]  # fmt: skip


def test_reader_questions_are_structured_and_noise_is_dropped_and_listed() -> None:
    rd = home()
    rd["questions"] = reader_questions()
    plan = finish(rd)
    spec.validate(plan, "plan")
    q1 = q_by(plan, "one door or a double door")
    assert q1["source"] == "reader" and q1["kind"] == "choice" and q1["options"] == ["one door", "double door"]
    assert q1["default"] == "one door" and q1["about"] and "x 300" not in q1["text"]
    assert Q.MARKED in q1["text"]  # the reader's pixel frame is not shown
    assert q1["at"] and all(isinstance(v, float) for v in q1["at"])  # metres
    # the reader asked the ceiling height too: one fact, one question, the register's (it shows the value used)
    q3 = q_by(plan, "How high are the ceilings")
    assert q3["kind"] == "number" and q3["unit"] == "m" and q3["source"] == "default"
    assert not [q for q in plan["questions"] if "How high is the ceiling" in q["text"]]
    left = {q["text"] for q in plan["questions"]}
    assert not any("hatched strip" in t or "cupboard" in t for t in left)  # nothing is built differently: noise
    why = {d["text"]: d["reason"] for d in plan["x_dropped"]}
    assert any("hatched strip" in t for t in why) and any("cupboard" in t for t in why)
    assert "same fact" in why["How high is the ceiling?"]


def test_the_same_fact_asked_twice_is_shown_once_and_both_answers_are_applied() -> None:
    rd = home()
    rd["questions"] = reader_questions()
    rq, _ = Q.reader_questions(rd, set())
    reader = next(q for q in rq if "ceiling" in q["text"])
    register = q_by(finish(rd), "How high are the ceilings")
    plan = finish(rd, {reader["id"]: "2.7", register["id"]: "2.7"})  # an older page showed both
    assert plan["storey"]["ceiling_height"] == pytest.approx(2.7)
    for qid in (reader["id"], register["id"]):
        assert rec(plan, qid)["applied"] and "no question" not in rec(plan, qid).get("note", "")
    assert not [q for q in plan["questions"] if "ceiling" in q["text"].lower() and "lowered" not in q["text"]]
    only_reader = finish(rd, {reader["id"]: "2.7"})  # the reader's answered: the register's is not asked again
    assert not [q for q in only_reader["questions"] if "How high are the ceilings" in q["text"]]


def test_a_choice_a_number_and_a_structured_answer_are_applied_and_recorded() -> None:
    rd = home()
    rd["questions"] = reader_questions()
    base = finish(rd)
    q1 = q_by(base, "one door or a double door")
    q3 = next(q for q in Q.reader_questions(rd, set())[0] if "ceiling" in q["text"])  # an answer to it still counts
    plan = finish(rd, {q1["id"]: "double door", q3["id"]: "2700 mm"})
    assert plan["storey"]["ceiling_height"] == pytest.approx(2.7)
    widths = sorted(o["width"] for o in plan["openings"])
    assert widths[-1] == pytest.approx(1.4, abs=0.05)
    assert rec(plan, q1["id"])["applied"] and rec(plan, q3["id"])["applied"]
    assert rec(plan, q3["id"])["effects"][0]["value"] == pytest.approx(2.7)
    assert not {q1["id"], q3["id"]} & {q["id"] for q in plan["questions"]}  # not asked again
    # the host agent's own edits
    own = {"effect": [{"op": "set", "id": "d3", "field": "kind", "value": "sliding"}]}
    plan2 = finish(rd, {q1["id"]: own})
    assert rec(plan2, q1["id"])["applied"] and "sliding_door" in {o["kind"] for o in plan2["openings"]}


def test_answers_nobody_asked_about_and_free_text_are_recorded_not_dropped() -> None:
    rd = home()
    rd["questions"] = [{"q": "Is the arc a door swing or a wardrobe?", "at": [200, 300]}]  # an old reading's question
    base = finish(rd)
    old = q_by(base, "door swing or a wardrobe")
    assert old["kind"] == "text" and "options" not in old
    plan = finish(rd, {old["id"]: "a door swing", "zzzz": "yes"})
    assert rec(plan, old["id"])["applied"] is False and "free text" in rec(plan, old["id"])["note"]
    assert rec(plan, "zzzz")["applied"] is False and "no question" in rec(plan, "zzzz")["note"]
    assert old["id"] not in {q["id"] for q in plan["questions"]}  # answered, so not asked again


def test_pixel_coordinates_are_not_shown() -> None:
    assert Q.plain("Is the strip between x 660 and 680 in the living room a beam?").count(Q.MARKED) == 1
    assert "660" not in Q.plain("Is the strip between x 660 and 680 in the living room a beam?")
    assert Q.plain("What is at (412, 380)?") == f"What is {Q.MARKED}?"
    assert Q.plain("a 120 px gap at y 300") == f"a {Q.MARKED} gap {Q.MARKED}"
    assert Q.plain("a door 0.9 m wide in the 2nd room") == "a door 0.9 m wide in the 2nd room"


# ---- checks from geometry -----------------------------------------------------------------------------------------
def test_a_room_with_no_door_asks_where_it_is_and_the_answer_adds_it() -> None:
    from plan_your_dreams.core import geom

    plan = finish(home())
    q = q_by(plan, "Where is the door of the bathroom")
    assert q["kind"] == "choice" and q["default"] == "no door: no access (as read)" and q["impact"] >= 0.75
    assert "a door to the hall" in q["options"] and "a door to the bedroom" in q["options"]
    n = len(plan["openings"])
    plan2 = finish(home(), {q["id"]: "a door to the hall"})
    assert len(plan2["openings"]) == n + 1 and checks.plan_errors(plan2) == []
    joined = {tuple(sorted(geom.rooms_joined(plan2, o).values())) for o in plan2["openings"]}
    assert ("bathroom", "hall") in joined
    assert rec(plan2, q["id"])["applied"] and q["id"] not in {x["id"] for x in plan2["questions"]}
    assert not [x for x in plan2["questions"] if "Where is the door of the bathroom" in x["text"]]


def test_a_door_default_never_adds_a_door_unasked() -> None:
    plan = finish(home())
    assert len(plan["openings"]) == 3  # the three read doors; the missing one is a question


def test_door_sides_come_from_the_rooms_not_from_the_readers_labels() -> None:
    rd = home()
    rd["doors"][1]["between"] = [
        "store",
        "bathroom",
    ]  # the reader's labels are wrong: it stands between hall and bedroom
    found = K.check(rd, PPM)
    assert any(f.rule == "door_sides" and f.action == "fixed" for f in found)
    assert sorted(rd["doors"][1]["between"]) == ["bedroom", "hall"]
    # a room reached only through labels: the bathroom is unreachable by geometry although the reader said d3 joins it
    rd2 = home()
    rd2["doors"][2]["between"] = ["bedroom", "bathroom"]  # it really opens into the store
    found2 = K.check(rd2, PPM)
    assert not any(f.rule == "no_door" and f.about == ["store"] for f in found2)  # the store has its door
    assert any(f.rule in ("no_door", "reachable") and f.about == ["bathroom"] for f in found2)


def test_a_room_whose_doors_do_not_lead_to_the_front_door_is_unreachable() -> None:
    rd = home()
    rd["doors"][1]["between"] = ["hall", "bedroom"]
    rd["doors"].append(
        {"id": "d4", "at": [500, 400], "width_px": 80, "between": ["bathroom", "store"], "kind": "hinged"}
    )
    del rd["doors"][2]  # the store is reached only through the bathroom, and the bathroom only through the store
    found = {(f.rule, tuple(f.about)) for f in K.check(rd, PPM)}
    assert ("reachable", ("bathroom",)) in found and ("reachable", ("store",)) in found


def test_an_indoor_void_gets_a_floor_by_default_unless_answered() -> None:
    from shapely.geometry import Polygon

    rd = home()
    rd["rooms"][1]["polygon"] = rect(310, 110, 590, 290)  # the bedroom stops short: 1 x 1.8 m of floor has no room
    plan = finish(rd)
    q = q_by(plan, "belongs to no room")
    assert q["kind"] == "choice" and q["default"] == "part of the bedroom" and "leave it empty" in q["options"]
    assert q["id"] in {x["id"] for x in plan["questions"]}  # still shown: its default was applied, not answered
    bedroom = next(r for r in plan["rooms"] if r["id"] == "bedroom")
    assert Polygon(bedroom["polygon"]).area > 6.5  # it took the strip over: 3.7 x 1.7 m before, 4.5 m longer now
    cupboard = finish(rd, {q["id"]: "a cupboard"})
    assert "storage" in {r["kind"] for r in cupboard["rooms"]} and rec(cupboard, q["id"])["applied"]
    empty = finish(rd, {q["id"]: "leave it empty"})
    bedroom2 = next(r for r in empty["rooms"] if r["id"] == "bedroom")
    assert Polygon(bedroom2["polygon"]).area < Polygon(bedroom["polygon"]).area - 1.5
    # a pocket enclosed by walls (no room touches it) becomes a cupboard rather than a hole in the floor
    rd2 = home()
    rd2["rooms"] = [r for r in rd2["rooms"] if r["id"] != "store"]
    del rd2["doors"][2]
    q2 = q_by(finish(rd2), "belongs to no room")
    assert q2["default"] == "a cupboard" and "storage" in {r["kind"] for r in finish(rd2)["rooms"]}


def test_a_door_with_no_room_on_either_side_inside_the_home_is_a_question() -> None:
    rd = home()
    rd["rooms"] = [r for r in rd["rooms"] if r["id"] not in ("bathroom", "store")]
    rd["doors"] = [rd["doors"][0], rd["doors"][1]]
    rd["doors"].append(
        {"id": "d9", "at": [500, 400], "width_px": 80, "between": ["bathroom", "store"], "kind": "hinged"}
    )
    plan = finish(rd)
    q = q_by(plan, "no room lies on either side")
    assert q["options"] == ["keep the door", "remove the door"] and q["default"] == "keep the door"
    n = len(plan["openings"])
    assert len(finish(rd, {q["id"]: "remove the door"})["openings"]) == n - 1


def test_a_bathroom_needs_a_shower_or_a_bath_and_a_basin_does_not_count() -> None:
    rd = home()
    rd["doors"].append(
        {"id": "d4", "at": [300, 400], "width_px": 80, "between": ["hall", "bathroom"], "kind": "hinged"}
    )
    plan = finish(rd)
    q = q_by(plan, "no shower or bath was read")
    assert q["options"][-1] == "neither" and q["default"] == "neither" and "a shower" in q["options"]
    plan2 = finish(rd, {q["id"]: "a shower"})
    assert "shower" in {f["kind"] for f in plan2["fixtures"]}
    rd["fixtures"].append({"id": "f2", "kind": "shower", "room": "bathroom", "box": [410, 410, 480, 480]})
    assert not [q for q in finish(rd)["questions"] if "a shower or a bath" in q["text"]]
    rd["fixtures"] = []
    rd["rooms"][3]["type"] = "toilet"
    rd["rooms"][2]["type"] = "toilet"
    assert any("no toilet was read" in q["text"] for q in finish(rd)["questions"])


def test_a_front_door_under_80_cm_is_a_number_question_and_other_doors_keep_the_50_cm_rule() -> None:
    rd = home()
    rd["doors"][0]["width_px"] = 54
    plan = finish(rd)
    q = q_by(plan, "front door reads 0.54 m")
    assert q["kind"] == "number" and q["unit"] == "m" and q["default"] == pytest.approx(0.54)
    assert any(o["width"] == pytest.approx(0.54, abs=0.02) for o in plan["openings"])
    for answer in ("0.9", "900 mm", 0.9):
        wide = finish(rd, {q["id"]: answer})
        assert any(o["kind"] == "front_door" and o["width"] == pytest.approx(0.9, abs=0.02) for o in wide["openings"])
    rd["doors"][1]["width_px"] = 54  # another door: built as read (only under 0.5 m is held)
    assert len(finish(rd)["openings"]) == 3
    rd["doors"][1]["width_px"] = 45
    assert len(finish(rd)["openings"]) == 2


def test_a_wall_added_only_to_hold_a_door_is_held_with_its_door_until_confirmed() -> None:
    rd = home()
    # a wall nobody drew across the middle of the hall, hosting a door
    rd["walls"].append({"id": "wh", "a": [110, 300], "b": [290, 300], "thickness_px": 10, "type": "interior",
                        "sure": False, "added_for_door": True})  # fmt: skip
    rd["doors"].append({"id": "d5", "at": [200, 300], "width_px": 80, "between": ["hall", "hall"], "kind": "hinged"})
    plan = finish(rd)
    q = q_by(plan, "Is there a wall here")
    assert q["kind"] == "yes_no" and q["default"] == "no"
    base_walls, base_open = len(plan["walls"]), len(plan["openings"])
    yes = finish(rd, {q["id"]: "yes"})
    assert len(yes["walls"]) == base_walls + 1 and len(yes["openings"]) == base_open + 1
    assert checks.plan_errors(yes) == []


def test_a_beam_with_nothing_under_an_end_asks_for_columns_and_the_answer_adds_them() -> None:
    rd = home()
    rd["beams"] = [[400, 180, 600, 220]]  # floating in the middle of the bedroom
    rd["struct_ids"] = {"beams": ["b1"]}
    plan = finish(rd)
    q = q_by(plan, "no column or wall")
    assert q["options"] == ["columns at both ends", "no columns"] and q["default"] == "no columns"
    assert not [f for f in plan["fixtures"] if f["kind"] == "column"]
    plan2 = finish(rd, {q["id"]: "columns at both ends"})
    cols = [f for f in [*plan2["fixtures"], *plan2.get("x_structure", [])] if f["kind"] == "column"]
    assert len(cols) == 2
    rd["beams"] = [[110, 190, 690, 230]]  # from wall to wall: rests on them
    assert not [q for q in finish(rd)["questions"] if "no column or wall" in q["text"]]


# ---- the defaults register ---------------------------------------------------------------------------------------
def with_glass() -> dict:
    rd = home()
    rd["windows"] = [{"id": "g1", "a": [200, 100], "b": [260, 100], "room": "hall", "glazing": "window"}]
    rd["railings"] = [{"id": "rl1", "a": [700, 120], "b": [700, 280], "kind": "railing"}]
    return rd


def test_each_assumed_value_is_a_question_with_its_default_shown() -> None:
    plan = finish(with_glass())
    by_src = {q["id"]: q for q in plan["questions"] if q["source"] == "default"}
    texts = " | ".join(q["text"] for q in by_src.values())
    for word in ("ceilings", "storey", "doors", "glass", "railing"):
        assert word in texts
    ceiling = next(q for q in by_src.values() if "ceilings" in q["text"])
    assert ceiling["kind"] == "number" and ceiling["unit"] == "m" and ceiling["default"] == 2.6
    floor = next(q for q in by_src.values() if "storey" in q["text"])
    assert floor["kind"] == "number" and floor["default"] is None  # null: unknown
    glass = next(q for q in by_src.values() if "glass" in q["text"])
    assert glass["options"] == ["on a sill", "to the floor"] and glass["default"] == "on a sill" and glass["about"]
    assert all(q["impact"] >= 0.5 for q in by_src.values())


def test_answers_to_the_defaults_change_plan_json_and_the_register_says_user() -> None:
    rd = with_glass()
    plan = finish(rd)
    ask = {q["text"].split(" ")[1] + q["id"]: q for q in plan["questions"] if q["source"] == "default"}
    pick = lambda w: next(q for q in plan["questions"] if q["source"] == "default" and w in q["text"])
    answers = {pick("ceilings")["id"]: "2.7 m", pick("storey")["id"]: 3, pick("doors")["id"]: "2200 mm",
               pick("glass")["id"]: "to the floor", pick("railing")["id"]: "1.1"}  # fmt: skip
    assert ask
    plan2 = finish(rd, answers)
    spec.validate(plan2, "plan")
    assert plan2["storey"]["ceiling_height"] == pytest.approx(2.7) and plan2["storey"]["floor_level"] == 3
    door = next(o for o in plan2["openings"] if o["kind"] == "door")
    assert door["height"] == pytest.approx(2.2)
    win = next(o for o in plan2["openings"] if o["kind"] == "window")
    assert win["sill"] == 0.1 and win["height"] == pytest.approx(2.35)  # glass to the floor: framed, head 2.45
    rail = next(w for w in plan2["walls"] if w["kind"] == "railing")
    assert rail["height"] == pytest.approx(1.1)
    reg = {d["field"]: d for d in plan2["x_defaults"]}
    for field in ("storey.ceiling_height", "storey.floor_level", "openings.door.height", f"openings.{win['id']}.sill",
                  f"walls.{rail['id']}.height"):  # fmt: skip
        assert reg[field]["source"] == "user", field
    assert not [q for q in plan2["questions"] if q["source"] == "default"]
    assert all(rec(plan2, k)["applied"] for k in answers)
    # a sill height in metres, and "on a sill", are answers too
    sill = finish(rd, {pick("glass")["id"]: "0.6"})
    assert next(o for o in sill["openings"] if o["kind"] == "window")["sill"] == pytest.approx(0.6)
    assert (
        next(o for o in finish(rd, {pick("glass")["id"]: "on a sill"})["openings"] if o["kind"] == "window")["sill"]
        == 0.9
    )


def with_full_glass() -> dict:
    """a wall of full-height glass (no heights read) on the 6 m south facade, with a glass door among it."""
    rd = home()
    rd["windows"] = [
        {"id": "g1", "a": [320, 500], "b": [480, 500], "room": "bathroom", "glazing": "full_height"},
        {"id": "g2", "a": [520, 500], "b": [680, 500], "room": "store", "glazing": "full_height"},
    ]
    rd["doors"].append(
        {"id": "d4", "at": [400, 500], "width_px": 80, "between": ["bathroom", "outside"], "kind": "glass door"}
    )
    return rd


def bands(plan: dict) -> list[tuple[float, float]]:
    """(sill, head) of every window."""
    return [(o["sill"], round(o["sill"] + o["height"], 3)) for o in plan["openings"] if o["kind"] == "window"]


def test_full_height_glass_has_a_frame_at_both_ends_by_default_and_the_register_says_so() -> None:
    plan = finish(with_full_glass())
    spec.validate(plan, "plan")
    assert bands(plan) and all(b == (0.1, 2.35) for b in bands(plan))  # ceiling 2.6: head 0.25 m under it
    reg = {d["field"]: d for d in plan["x_defaults"]}
    for o in (o for o in plan["openings"] if o["kind"] == "window"):
        assert (
            reg[f"openings.{o['id']}.sill"]["source"] == "default" and reg[f"openings.{o['id']}.sill"]["value"] == 0.1
        )
        assert (
            reg[f"openings.{o['id']}.head"]["source"] == "default" and reg[f"openings.{o['id']}.head"]["value"] == 2.35
        )
    glass_door = next(o for o in plan["openings"] if o["kind"] == "glass_door")
    assert glass_door["sill"] == 0.0 and glass_door["height"] == pytest.approx(2.35)  # as high as the glass beside it
    qs = [q for q in plan["questions"] if q["source"] == "default" and "full-height glass" in q["text"]]
    assert (
        len(qs) == 1 and qs[0]["options"] == ["with a frame", "to the ceiling"] and qs[0]["default"] == "with a frame"
    )
    assert not [q for q in plan["questions"] if "run to the floor" in q["text"]]  # it already does


def test_the_glass_head_is_never_lower_than_the_doors() -> None:
    rd = with_full_glass()
    rd["storey"].update(ceiling_height_m=2.6, door_height_m=2.5)
    assert all(b == (0.1, 2.5) for b in bands(finish(rd)))


def test_full_height_glass_answers_are_a_head_height_or_to_the_ceiling() -> None:
    rd = with_full_glass()
    q = next(q for q in finish(rd)["questions"] if "full-height glass" in q["text"])
    ceiling = next(q for q in finish(rd)["questions"] if "ceilings" in q["text"])
    up = finish(rd, {q["id"]: "to the ceiling"})
    assert all(b == (0.0, 2.6) for b in bands(up))
    assert up["x_defaults"] and {d["source"] for d in up["x_defaults"] if d["field"].endswith((".sill", ".head"))} == {
        "user"
    }
    both = finish(rd, {q["id"]: "to the ceiling", ceiling["id"]: "2.8"})  # the ceiling answer moves it too
    assert all(b == (0.0, 2.8) for b in bands(both))
    assert all(b == (0.1, 2.3) for b in bands(finish(rd, {q["id"]: "2.3"})))
    assert all(b == (0.1, 2.35) for b in bands(finish(rd, {q["id"]: "with a frame"})))
    assert not [q for q in finish(rd, {q["id"]: "2.3"})["questions"] if "full-height glass" in q["text"]]


def test_printed_glass_heights_are_not_asked_about() -> None:
    rd = with_full_glass()
    for w in rd["windows"]:
        w.update(sill_m=0.0, head_m=2.4)
    plan = finish(rd)
    assert all(b == (0.0, 2.4) for b in bands(plan))
    assert not [q for q in plan["questions"] if "glass" in q["text"] and q["source"] == "default"]


def test_door_height_is_asked_once_with_options_and_one_answer_corrects_every_door() -> None:
    rd = with_full_glass()
    plan = finish(rd)
    q = q_by(plan, "How high are the doors")
    assert q["kind"] == "choice" and q["options"] == ["2.1 m", "2.3 m", "2.4 m"] and q["default"] == "2.1 m"
    assert len([x for x in plan["questions"] if "How high are the doors" in x["text"]]) == 1
    doors = lambda p: {o["id"]: o["height"] for o in p["openings"] if o["kind"] in ("door", "front_door")}
    assert set(doors(plan).values()) == {2.1} and any(o["kind"] == "front_door" for o in plan["openings"])
    for answer in ("2.3 m", "2.3", "2300 mm", "2.3m"):
        p2 = finish(rd, {q["id"]: answer})
        assert set(doors(p2).values()) == {2.3}, answer  # the front door too
        assert rec(p2, q["id"])["applied"]
        assert {d["field"]: d["source"] for d in p2["x_defaults"]}["openings.door.height"] == "user"
    assert set(doors(finish(rd, {q["id"]: "2.45"})).values()) == {2.45}  # a free number
    assert set(doors(finish(rd, {q["id"]: "2.4 m"})).values()) == {2.4}
    keep = finish(rd, {q["id"]: "2.1 m"})  # the default option: nothing measured, it still follows the ceiling
    assert set(doors(keep).values()) == {2.1}
    rd["storey"]["ceiling_height_m"] = 2.0
    assert q_by(finish(rd), "How high are the doors")["options"] == ["2 m"]  # nothing taller fits


def test_a_door_height_the_reader_gave_one_door_gives_way_to_the_answer() -> None:
    rd = home()
    rd["doors"][1]["height_m"] = 2.0
    plan = finish(rd)
    q = q_by(plan, "How high are the doors")
    assert next(o for o in plan["openings"] if o["wall"] and o["height"] == 2.0)
    assert {o["height"] for o in finish(rd, {q["id"]: "2.3"})["openings"]} == {2.3}


def test_a_printed_value_is_not_asked_about() -> None:
    rd = with_glass()
    rd["storey"].update(ceiling_height_m=2.7, floor_level=2, door_height_m=2.2)
    rd["windows"][0].update(sill_m=0.8, head_m=2.0)
    rd["railings"][0]["height_m"] = 1.2
    assert not [q for q in finish(rd)["questions"] if q["source"] == "default"]


# ---- free text -> edits (one card; here replaced by a fake) --------------------------------------------------------
def test_free_text_is_turned_into_edits_by_one_card_and_validated_by_code(tmp_path, monkeypatch) -> None:
    rd = home()
    rd["questions"] = [{"q": "Where exactly does the second door sit?", "at": [300, 245]}]
    base = finish(rd)
    free = q_by(base, "second door")
    ceiling = next(q for q in base["questions"] if "ceilings" in q["text"])
    run = Run(tmp_path)
    (tmp_path / "work" / "plan").mkdir(parents=True)
    view = RD.View((0, 0, 800, 600), 0.5)  # the reader saw the page at half size
    seen: list[dict] = []

    def fake(run_, cards, **kw):  # one card, whatever the number of answers
        seen.extend(cards)
        return [
            {
                "answers": [
                    {
                        "id": free["id"],
                        "note": "moved",
                        "effect": [
                            {"op": "set", "id": "d2", "field": "at", "value": [150, 130]},  # view px: page (300, 260)
                            {"op": "set", "id": "d2", "field": "width_px", "value": 40},  # view px: 80 page px
                            {"op": "set", "id": "ghost", "field": "at", "value": [1, 1]},  # no such element
                            {"op": "set", "id": "d2", "field": "kind", "value": "x" * 90},  # not a sane value
                        ],
                    }
                ]
            }
        ]

    monkeypatch.setattr(IN, "run_tasks", fake)
    answers = {free["id"]: "It sits a bit lower on the wall, 0.8 m wide.", ceiling["id"]: "2.7"}
    out = IN.interpret(run, "work/plan", home_with(rd), answers, view, ppm=PPM)
    assert len(seen) == 1 and seen[0]["role"] == "plan_reader"
    assert "second door" in seen[0]["prompt"] and "0.8 m wide" in seen[0]["prompt"] and "d2" in seen[0]["prompt"]
    assert "2.7" not in seen[0]["prompt"].split("The answers to turn into edits:")[1]  # a number is not free text
    assert out[ceiling["id"]] == "2.7"
    got = out[free["id"]]
    assert got["text"].startswith("It sits") and got["effect"][0]["value"] == [300.0, 260.0]  # mapped to page px
    assert got["effect"][1]["value"] == pytest.approx(80)
    plan = finish(rd, out)
    r = rec(plan, free["id"])
    assert r["applied"] and len(r["effects"]) == 2 and len(r["rejected"]) == 2
    assert {x["reason"] for x in r["rejected"]} >= {"no element 'ghost' in the reading"}
    assert r["answer"].startswith("It sits")
    assert free["id"] not in {q["id"] for q in plan["questions"]}
    # nothing to interpret: no card
    seen.clear()
    assert IN.interpret(run, "work/plan", home_with(rd), {ceiling["id"]: "2.7"}, view, ppm=PPM) == {
        ceiling["id"]: "2.7"
    }
    assert not seen


def home_with(rd: dict) -> dict:
    """the reading as `interpret` gets it (it carries its own scale)."""
    return copy.deepcopy(rd)


# ---- the check page ------------------------------------------------------------------------------------------------
def test_the_check_page_lists_options_defaults_and_the_register(tmp_path) -> None:
    rd = with_glass()
    rd["questions"] = reader_questions()
    plan = finish(rd)
    gray = np.full((600, 800), 255, np.uint8)
    _, page = confirm.write(plan, gray, tmp_path, "test")
    text = page.read_text()
    assert "<b>on a sill</b>" in text  # the default option marked
    assert "What the model assumed" in text and "ceiling height" in text and "default" in text
    assert "storey (0 = ground floor)" in text and "unknown" in text
    assert "Left out as noise" in text and "hatched strip" in text
    summary = confirm.summary(plan)
    assert "(default:" in summary
    answered = finish(rd, {plan["questions"][0]["id"]: "free words nobody can apply"})
    assert "not applied by code" in confirm.page_html(answered, "t")
    assert json.loads(json.dumps(plan)) == plan


def test_printed_areas_that_disagree_with_the_scale_are_a_choice_that_code_applies() -> None:
    scale = {"method": "model", "areas_disagree_pct": 8.0, "areas_px_per_m": 108.0}
    plan, *_ = P.finish(home(), PPM, scale=scale)
    q = q_by(plan, "Printed room areas put the scale")
    assert q["kind"] == "choice" and q["default"] == "keep the measured scale"
    plan2, *_ = P.finish(home(), PPM, scale=scale, answers={q["id"]: "use the scale the printed areas give"})
    assert plan2["source"]["px_per_m"] == pytest.approx(108.0) and rec(plan2, q["id"])["applied"]
    assert q["id"] not in {x["id"] for x in plan2["questions"]}
    plan3, *_ = P.finish(home(), PPM, scale=scale, answers={q["id"]: "keep the measured scale"})
    assert plan3["source"]["px_per_m"] == pytest.approx(100.0)


# ---- pockets and shafts, lowered ceilings, door widths, doubtful items, notes ---------------------------------------
def test_a_small_closed_pocket_with_no_door_is_a_shaft_and_a_shaft_read_there_fills_it() -> None:
    rd = home()
    rd["walls"].append({"a": [600, 300], "b": [600, 500], "thickness_px": 20, "type": "interior"})
    rd["doors"][2]["at"] = [550, 300]
    rd["rooms"][3]["polygon"] = rect(
        510, 310, 590, 490
    )  # the store stops at the new wall: 0.8 x 1.8 m beyond is closed
    q = q_by(finish(rd), "belongs to no room")
    assert q["default"] == "a shaft"
    rd["shafts"] = [[600, 300, 700, 500]]  # the reader saw the shaft: the pocket is not a hole in the floor
    assert not [x for x in finish(rd)["questions"] if "belongs to no room" in x["text"]]


def test_a_lowered_ceiling_with_no_height_is_one_question_and_follows_the_ceiling() -> None:
    rd = home()
    rd["lowered_ceilings"] = [{"room": "hall"}, {"room": "bathroom"}]
    plan = finish(rd)
    q = q_by(plan, "lowered ceiling")
    assert q["kind"] == "number" and q["source"] == "default" and "hall and bathroom" in q["text"]
    low = {r["id"]: r.get("ceiling_height") for r in plan["rooms"]}
    assert low["hall"] == pytest.approx(plan["storey"]["ceiling_height"] - 0.3)
    qc = q_by(plan, "How high are the ceilings")
    taller = finish(rd, {qc["id"]: "2.7"})  # the lowered ceilings stay 0.3 m under the answered ceiling
    assert {r["id"]: r.get("ceiling_height") for r in taller["rooms"]}["bathroom"] == pytest.approx(2.4)
    both = finish(rd, {qc["id"]: "2.7", q["id"]: str(q["default"])})  # the shown default kept: still follows
    assert {r["id"]: r.get("ceiling_height") for r in both["rooms"]}["hall"] == pytest.approx(2.4)
    answered = finish(rd, {q["id"]: "2.35"})
    assert {r["id"]: r.get("ceiling_height") for r in answered["rooms"]}["hall"] == pytest.approx(2.35)
    assert not [x for x in answered["questions"] if "lowered ceiling" in x["text"]]


def test_a_door_keeps_the_width_a_close_up_saw_when_the_gap_found_is_far_narrower() -> None:
    from plan_your_dreams.plan.v2 import register as G

    ink = np.zeros((300, 800), bool)
    ink[95:106, 50:750] = True
    ink[95:106, 300:360] = False  # a 0.6 m gap: a post splits a 1 m opening, the rest drawn over by the leaf
    rd = {"walls": [{"a": [50, 100], "b": [750, 100], "thickness_px": 10}],
          "doors": [{"id": "d1", "at": [350, 100], "width_px": 100, "width_seen": True}]}  # fmt: skip
    out = G.snap_doors(rd, ink, PPM)
    assert out["doors"][0]["width_px"] == 100 and not out["doors"][0]["snapped"]
    rd["doors"][0]["width_px"] = 62  # read about as wide as the gap: snapped to it
    assert G.snap_doors(rd, ink, PPM)["doors"][0]["snapped"]


def test_an_unsure_item_a_close_up_does_not_see_is_held_without_a_question() -> None:
    rd = home()
    rd["storey"]["heating"] = "underfloor"
    rd["fixtures"].append(
        {"id": "f2", "kind": "radiator", "room": "bathroom", "box": [400, 320, 480, 340], "sure": False}
    )
    q = q_by(finish(rd), "radiator")
    assert "in the bathroom" in q["text"]
    rd["fixtures"][-1]["absent_in_closeup"] = True
    plan = finish(rd)
    assert not [x for x in plan["questions"] if "radiator" in x["text"]]
    assert "radiator" not in {f["kind"] for f in plan["fixtures"]}


def test_a_reader_option_that_moves_a_door_is_mapped_to_page_px_with_the_reading() -> None:
    from plan_your_dreams.plan.v2 import register as G

    rd = {"doors": [{"id": "d1", "at": [10, 10], "width_px": 20}],
          "questions": [{"q": "which?", "options": [{"label": "there", "effect": [
              {"op": "set", "id": "d1", "field": "at", "value": [50, 60]},
              {"op": "set", "id": "d1", "field": "width_px", "value": 30}]}]}]}  # fmt: skip
    out = G.apply(rd, lambda p: (2 * p[0] + 100, 2 * p[1] + 200))  # the drawing at half size, cut from the page
    eff = out["questions"][0]["options"][0]["effect"]
    assert eff[0]["value"] == [200, 320] and eff[1]["value"] == 60


def test_an_owner_note_is_applied_once_turned_into_edits_and_can_add_a_mirror_light() -> None:
    rd = home()
    note = {"effect": [{"op": "storey", "field": "heating", "value": "radiators"},
                       {"op": "add", "list": "light_points", "item": {"at": [350, 330], "kind": "wall_light",
                                                                       "room": "bathroom", "serves": "mirror"}}],
            "text": "radiators everywhere; a light over the bathroom mirror"}  # fmt: skip
    plan = finish(rd, {"notes": note})
    r = rec(plan, "notes")
    assert r["applied"] and plan["storey"]["heating"] == "radiators"
    assert any(p["kind"] == "wall_light" for p in plan["points"])
    free = finish(rd, {"note_x": "something the code cannot read"})  # free text until interpret turns it into edits
    assert not rec(free, "note_x")["applied"] and "no question" not in rec(free, "note_x").get("note", "")


# ---- glass heights printed at one end, facade panels, free text and structure ---------------------------------------
def test_a_printed_glass_foot_leaves_the_top_a_default_that_is_asked() -> None:
    rd = with_full_glass()
    for w in rd["windows"]:
        w["sill_m"] = 0.06  # the sheet prints the step under the glass, not the top
    plan = finish(rd)
    reg = {d["field"]: d for d in plan["x_defaults"]}
    win = [o for o in plan["openings"] if o["kind"] == "window"]
    for o in win:
        assert reg[f"openings.{o['id']}.sill"]["source"] == "printed"
        assert reg[f"openings.{o['id']}.head"]["source"] == "default"
    q = q_by(plan, "full-height glass")
    assert "prints where it starts" in q["text"] and q["default"] == "with a frame"
    assert all(b == (0.06, 2.35) for b in bands(plan))
    up = finish(rd, {q["id"]: "to the ceiling"})  # the printed foot stays
    assert all(b == (0.06, 2.6) for b in bands(up))
    assert all(b == (0.06, 2.4) for b in bands(finish(rd, {q["id"]: "2.4"})))
    reg2 = {d["field"]: d for d in finish(rd, {q["id"]: "2.4"})["x_defaults"]}
    assert {reg2[f"openings.{o['id']}.head"]["source"] for o in win} <= {"user", "printed"}


def test_a_window_with_a_printed_sill_and_no_top_asks_the_top() -> None:
    rd = with_glass()
    rd["windows"][0]["sill_m"] = 0.8
    q = q_by(finish(rd), "How high is the top of the window")
    assert q["kind"] == "number" and q["default"] == pytest.approx(2.0)
    win = next(o for o in finish(rd, {q["id"]: "2.2"})["openings"] if o["kind"] == "window")
    assert win["sill"] == 0.8 and win["sill"] + win["height"] == pytest.approx(2.2)


def with_facade_panels() -> dict:
    """three glass panels on the south facade: two the reader thinks may be doors, and an unsure glass door."""
    rd = home()
    rd["windows"] = [
        {"id": "g1", "a": [120, 500], "b": [230, 500], "room": "hall", "glazing": "full_height", "may_be_door": True},
        {"id": "g2", "a": [320, 500], "b": [430, 500], "room": "bathroom", "glazing": "full_height",
         "may_be_door": True},
    ]  # fmt: skip
    rd["doors"][0]["at"] = [150, 100]  # the front door moves to the north wall
    rd["doors"].append(
        {"id": "d4", "at": [600, 500], "width_px": 90, "between": ["store", "outside"], "kind": "glass door",
         "sure": False}
    )  # fmt: skip
    rd["questions"] = [
        {"id": "q9", "q": "Which panel is the door: the hall one or the bathroom one?", "about": ["g1", "g2"],
         "at": [300, 500], "kind": "choice", "default": "hall",
         "options": [{"answer": "hall", "effect": []},
                     {"answer": "bathroom", "effect": [{"op": "remove", "id": "g2"}, {"op": "add", "list": "doors",
                      "item": {"at": [375, 500], "width_px": 100, "kind": "glass door"}}]}]},
    ]  # fmt: skip
    return rd


def test_facade_panels_are_asked_one_at_a_time_so_several_can_be_doors() -> None:
    rd = with_facade_panels()
    plan = finish(rd)
    qs = [q for q in plan["questions"] if "walk out through" in q["text"]]
    assert len(qs) == 3 and all(q["options"] == ["a door", "a window"] for q in qs)
    by_default = sorted(q["default"] for q in qs)
    assert by_default == ["a door", "a window", "a window"]  # each as read
    assert not [q for q in plan["questions"] if "Which panel is the door" in q["text"]]  # a choice cannot say both
    assert any("one panel at a time" in d["reason"] for d in plan["x_dropped"])
    both = finish(rd, {q["id"]: "a door" for q in qs})
    glass = [o for o in both["openings"] if o["kind"] == "glass_door"]
    assert len(glass) == 3 and not [o for o in both["openings"] if o["kind"] == "window"]
    spec.validate(both, "plan")
    unsure = next(q for q in qs if q["default"] == "a door")
    as_window = finish(rd, {unsure["id"]: "a window"})
    assert len([o for o in as_window["openings"] if o["kind"] == "glass_door"]) == 0
    assert len([o for o in as_window["openings"] if o["kind"] == "window"]) == 3


def with_beam() -> dict:
    rd = home()
    rd["beams"] = [[310, 190, 690, 230]]
    rd["struct_ids"] = {"beams": ["b1"]}
    rd["not_building"] = [{"what": "a hatched strip: a floor finish line from the legend", "where": [400, 420]}]
    return rd


def test_an_owner_note_never_removes_structure_on_its_own_word() -> None:
    rd = with_beam()
    note = {"text": "the hatched strip is a floor finish line, not a beam", "effect": [{"op": "remove", "id": "b1"}]}
    plan = finish(rd, {"notes": note})
    beams = lambda p: [f for f in [*p["fixtures"], *p.get("x_structure", [])] if f["kind"] == "beam"]
    assert len(beams(plan)) == 1  # still there
    r = rec(plan, "notes")
    assert r["held"] and not r.get("effects")
    q = q_by(plan, "was read as removing the beam b1")
    assert q["options"] == ["remove it", "keep it"] and q["default"] == "keep it" and q["at"] and q["about"]
    assert len(beams(finish(rd, {"notes": note, q["id"]: "keep it"}))) == 1
    assert len(beams(finish(rd, {"notes": note, q["id"]: "remove it"}))) == 0  # a yes removes it
    # the note points elsewhere (at the floor line): refused, nothing asked
    far = {**note, "effect": [{"op": "remove", "id": "b1", "where": [400, 420]}]}
    plan2 = finish(rd, {"notes": far})
    assert len(beams(plan2)) == 1 and "not that element" in rec(plan2, "notes")["rejected"][0]["reason"]
    assert not [x for x in plan2["questions"] if "removing the beam" in x["text"]]
    # a wall and a door too; a small change goes through
    walls = {"text": "no wall here", "effect": [{"op": "remove", "id": "w6"}]}
    assert len(finish(rd, {"notes": walls})["walls"]) == len(plan["walls"])
    nudge = {"text": "the door is a bit wider", "effect": [{"op": "set", "id": "d2", "field": "width_px", "value": 95}]}
    assert rec(finish(rd, {"notes": nudge}), "notes")["applied"]


def test_the_interpreter_sees_what_the_reader_called_not_a_building_element(tmp_path, monkeypatch) -> None:
    rd = with_beam()
    seen: list[dict] = []

    def fake(run_, cards, **kw):
        seen.extend(cards)
        return [{"answers": [{"id": "notes", "effect": [{"op": "remove", "id": "b1", "where": [200, 210]}]}]}]

    monkeypatch.setattr(IN, "run_tasks", fake)
    run = Run(tmp_path)
    (tmp_path / "work" / "plan").mkdir(parents=True)
    out = IN.interpret(
        run, "work/plan", rd, {"notes": "the strip is a floor finish line"}, RD.View((0, 0, 800, 600), 0.5)
    )
    prompt = seen[0]["prompt"]
    assert "Not building elements" in prompt and "floor finish line from the legend" in prompt and '"where"' in prompt
    assert out["notes"]["effect"][0]["where"] == [400.0, 420.0]  # mapped to page px with the edit


def test_a_door_turns_on_the_post_the_reader_saw() -> None:
    rd = home()
    rd["doors"][1]["hinge_at"] = [300, 290]  # d2 in the wall x 300 (a at y 100, b at y 500): the post nearer b
    plan = finish(rd)
    door = next(o for o in plan["openings"] if o["id"] == "d2")
    reg = {d["field"]: d for d in plan["x_defaults"]}
    assert door["door"]["hinge"] == "b" and reg["openings.d2.hinge"]["source"] == "reader"
    rd["doors"][1]["hinge_at"] = [300, 200]
    assert next(o for o in finish(rd)["openings"] if o["id"] == "d2")["door"]["hinge"] == "a"
    del rd["doors"][1]["hinge_at"]
    plan = finish(rd)
    assert {d["field"]: d for d in plan["x_defaults"]}["openings.d2.hinge"]["source"] == "default"


def test_ids_stay_the_same_when_another_element_is_removed() -> None:
    rd = with_beam()
    rd["shafts"] = [[600, 320, 690, 420], [610, 330, 650, 380]]  # the second lies inside the first
    rd["struct_ids"]["shafts"] = ["s1", "s2"]
    plan = finish(rd)
    ids = lambda p, k: sorted(x["id"] for x in p[k])
    struct = lambda p: sorted(f["id"] for f in [*p["fixtures"], *p.get("x_structure", [])])
    assert "s2_shaft" not in struct(plan) and "s1_shaft" in struct(plan)  # one shaft, not two
    note = {"effect": [{"op": "remove", "id": "d3"}]}  # a note's removal: asked, then made on a yes
    held = q_by(finish(rd, {"notes": note}), "removing the door d3")
    plan2 = finish(rd, {"notes": note, held["id"]: "remove it"})
    assert set(ids(plan2, "openings")) == set(ids(plan, "openings")) - {"d3"}
    assert ids(plan2, "walls") == ids(plan, "walls") and struct(plan2) == struct(plan)


def test_an_enclosed_room_of_any_size_needs_a_door_but_a_green_roof_does_not() -> None:
    rd = home()
    rd["walls"].append({"a": [300, 380], "b": [380, 380], "thickness_px": 10, "type": "interior"})
    rd["walls"].append({"a": [380, 300], "b": [380, 380], "thickness_px": 10, "type": "interior"})
    rd["rooms"].append({"id": "utility_cupboard", "type": "storage", "polygon": rect(310, 310, 375, 375)})
    rd["rooms"][2]["polygon"] = [[385, 310], [490, 310], [490, 490], [310, 490], [310, 385], [385, 385]]
    q = q_by(finish(rd), "Where is the door of the utility cupboard")
    assert "no door: no access (as read)" in q["options"] and len(q["options"]) >= 2
    rd["rooms"].append({"id": "green_roof", "type": "garden", "polygon": rect(110, 510, 690, 700)})
    assert not [x for x in finish(rd)["questions"] if "green roof" in x["text"]]


def test_light_points_keep_their_place_outdoor_ones_stay_and_unsure_ones_are_asked() -> None:
    rd = home()
    rd["rooms"].append({"id": "balcony", "type": "balcony", "outdoor": True, "polygon": rect(110, 510, 690, 700)})
    rd["fixtures"].append({"id": "f2", "kind": "kitchen run", "room": "bedroom", "box": [600, 120, 680, 280]})
    rd["light_points"] = [
        {"kind": "ceiling", "room": "bedroom", "at": [450, 200], "serves": "kitchen"},  # lights it, not over it
        {"kind": "wall", "room": "balcony", "at": [400, 500], "serves": "balcony", "height_m": 2.0},  # on the facade
        {"kind": "wall", "room": "bathroom", "at": [330, 330], "serves": "basin", "sure": False},
    ]
    plan = finish(rd)
    pts = {p["room"]: p for p in plan["points"]}
    assert pts["bedroom"]["at"] == pytest.approx([4.0, 3.5], abs=0.01)  # as drawn
    assert pts["balcony"]["kind"] == "wall_light" and pts["balcony"]["height"] == 2.0
    assert "bathroom" not in pts  # unsure: a question, not a fact
    q = q_by(plan, "Is there a wall light")
    assert q["default"] == "no"
    assert "bathroom" in {p["room"] for p in finish(rd, {q["id"]: "yes"})["points"]}


def test_a_close_up_reads_the_hinge_post_of_a_door_the_first_read_did_not() -> None:
    from plan_your_dreams.plan.v2 import detail as DT
    from plan_your_dreams.plan.v2 import register as G

    rd = {"doors": [{"id": "d1", "at": [100, 100], "width_px": 90, "kind": "hinged"}]}
    assert any("hinge" in why for why, _ in DT.targets(rd, PPM))
    view = RD.View((50, 50, 150, 150), 2.0)
    crop = {"crop": 1, "doors": [{"at": [100, 100], "width_px": 180, "hinge_at": [20, 100]}]}
    out, info = DT.merge(rd, [crop], [view], PPM)
    assert out["doors"][0]["hinge_at"] == [60.0, 100.0] and out["doors"][0]["hinge_sure"] and info["hinges"] == 1
    moved = G.apply(out, lambda p: (p[0] + 10, p[1] + 5))  # the frame fit moves the hinge with the door
    assert moved["doors"][0]["hinge_at"] == [70.0, 105.0]
