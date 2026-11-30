"""The honest plan-reading metrics (`realscore`): heights, sizes, kinds, voids and doors, on a tiny synthetic plan.

Scale 100 px per metre. A 6 x 4 m dwelling: two rooms side by side (a at the west, b at the east), a balcony along the
south side, and the facts a render would show (sill and head of the glazing, a beam, columns, a railing, fixtures).
"""

from __future__ import annotations

import copy
from typing import Any

from plan_your_dreams.plan import realscore as RS

PPM = 100.0


def rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def truth_plan() -> dict[str, Any]:
    t = RS.empty(PPM, (800, 700))
    t["walls"] = [
        {"a": (0, 0), "b": (600, 0), "t": 20.0, "kind": "exterior"},
        {"a": (600, 0), "b": (600, 400), "t": 20.0, "kind": "exterior"},
        {"a": (600, 400), "b": (0, 400), "t": 20.0, "kind": "facade"},
        {"a": (0, 400), "b": (0, 0), "t": 20.0, "kind": "exterior"},
        {"a": (300, 0), "b": (300, 400), "t": 10.0, "kind": "interior"},
    ]
    t["rooms"] = [
        {"id": "a", "kind": "living", "polygon": rect(0, 0, 300, 400), "outdoor": False},
        {"id": "b", "kind": "bedroom", "polygon": rect(300, 0, 600, 400), "outdoor": False},
        {"id": "deck", "kind": "balcony", "polygon": rect(0, 400, 600, 500), "outdoor": True},
    ]
    # glass from the floor nearly to the ceiling: a window and a glass door on the south wall
    t["windows"] = [{"a": (50, 400), "b": (250, 400), "sill": 0.12, "head": 2.4}]
    t["doors"] = [
        {"at": (300, 200), "w": 90.0, "between": ["a", "b"], "kind": "door", "height": 2.1, "width_m": 0.9},
        {"at": (540, 0), "w": 105.0, "between": ["b", "outside"], "kind": "front_door", "height": 2.2, "width_m": 1.05},
        {
            "at": (400, 400), "w": 100.0, "between": ["b", "deck"], "kind": "glass_door", "a": (350, 400),
            "b": (450, 400), "height": 2.28, "sill": 0.12, "head": 2.4, "width_m": 1.0,
        },
    ]  # fmt: skip
    t["columns"] = [[100, 100, 140, 140], [500, 100, 540, 140]]
    t["beams"], t["beam_z"] = [[50, 90, 350, 125]], [(2.25, 2.6)]
    t["shafts"] = [[200, 300, 280, 380]]
    t["lowered"], t["room_ceiling"] = ["b"], {"b": 2.3}
    t["floor_level"], t["ceiling"] = 3, 2.6
    t["railings"] = [
        {"a": (0, 500), "b": (600, 500), "kind": "railing", "height": 1.1},
        {"a": (0, 400), "b": (0, 500), "kind": "screen", "height": 1.6},
    ]
    t["fixtures"] = [
        {"kind": "basin", "group": "sink", "box": [10, 10, 50, 40], "room": "a", "mount": "wall_hung"},
        {"kind": "shower", "group": "shower", "box": [100, 300, 190, 390], "room": "a", "mount": "floor"},
        {"kind": "toilet", "group": "toilet", "box": [400, 10, 440, 60], "room": "b", "mount": "floor"},
    ]
    return t


def score(pred: dict, ann: list[str] | None = None, **kw: Any) -> dict:
    return RS.score(pred, truth_plan(), ann or RS.ALL, groups=["sink", "shower", "toilet"], **kw)


def test_the_truth_scores_perfectly_on_every_new_metric() -> None:
    s = score(truth_plan())
    assert s["glazing_band_recall"] == 1.0 and s["glazing_area_ratio"] == 1.0 and s["glazing_over_solid_m"] == 0
    assert s["glass_door_recall"] == 1.0
    assert s["beam_length_ratio"] == 1.0 and s["beam_found_80"] == 1 and s["beam_depth_err_m"] == 0
    assert s["columns_size_ok"] == "2/2" and s["shaft_iou_mean"] == 1.0
    assert s["ceiling_err_m"] == 0 and s["lowered_height_right"] == "1/1" and s["floor_level_right"] is True
    assert s["door_width_mae_m"] == 0 and s["door_height_err_m"] == 0 and s["front_door_width_err_m"] == 0
    assert s["railing_recall"] == 1.0 and s["railing_height_right"] == 1.0
    assert s["screen_recall"] == 1.0 and s["screen_height_right"] == 1.0
    assert s["fixtures_by_kind"] == {"shower": "1/1", "toilet": "1/1", "basin": "1/1"}
    assert s["wet_fixture_recall"] == 1.0 and s["basin_mount_right"] == "1/1"
    assert s["void_m2"] == 0 and s["void_pieces"] == 0 and s["void_m2_true"] == 0
    assert s["rooms_no_door"] == 0 and s["rooms_no_door_true"] == 0 and s["doors_outside_outside"] == 0
    assert s["not_in_truth"] == []


def test_a_strip_window_is_found_by_glazing_recall_but_not_by_the_band() -> None:
    p = truth_plan()
    p["windows"] = [{"a": (50, 400), "b": (250, 400), "sill": 0.9, "head": 2.06}]
    s = score(p)
    assert s["glazing_recall"] == 1.0  # the old metric cannot tell
    assert s["glazing_band_recall"] < 1.0
    # the window's share of the true glass length is lost; the glass door still matches
    assert abs(s["glazing_band_recall"] - 100 / 300) < 0.02
    assert 0.4 < s["glazing_area_ratio"] < 0.8  # about half of the glass area
    p["windows"] = [{"a": (50, 400), "b": (250, 400), "sill": None, "head": None}]  # unknown: the build default 0.9
    assert score(p)["glazing_band_recall"] < 1.0
    p["windows"] = [{"a": (50, 400), "b": (250, 400), "sill": 0.0, "head": None}]  # "full height": head 0.1 under
    assert score(p)["glazing_band_recall"] == 1.0  # the ceiling 2.6 -> 2.5; within 0.15 of 2.4 and sill 0.12


def test_glazing_over_a_solid_wall_and_missing_glass_doors() -> None:
    p = truth_plan()
    p["windows"].append({"a": (480, 400), "b": (580, 400), "sill": 0.9, "head": 2.0})  # on a closed panel
    assert score(p)["glazing_over_solid_m"] == 1.0
    p["doors"] = [d for d in p["doors"] if d["kind"] != "glass_door"]
    s = score(p)
    assert s["glass_door_recall"] == 0.0
    assert s["glazing_band_recall"] < 0.7  # the glass door's length is no longer glazed


def test_a_beam_stub_is_not_a_beam() -> None:
    p = truth_plan()
    p["beams"], p["beam_z"] = [[50, 90, 152, 125]], [(2.35, 2.6)]  # 34% of the length, 0.25 deep
    s = score(p)
    assert s["beams_found"] == 1  # the old count: box IoU 0.34
    assert abs(s["beam_length_ratio"] - 0.34) < 0.01
    assert s["beam_found_80"] == 0
    assert abs(s["beam_depth_err_m"] - 0.1) < 1e-6
    p["beams"] = [[50, 90, 200, 125], [200, 90, 350, 125]]  # two pieces together cover it
    p["beam_z"] = [None, None]
    s = score(p)
    assert s["beam_length_ratio"] == 1.0 and s["beam_found_80"] == 1 and s["beam_depth_err_m"] is None
    p["beams"], p["beam_z"] = [[50, 90, 350, 190]], [None]  # as long, but far too wide
    assert score(p)["beam_found_80"] == 0


def test_columns_by_size_and_shaft_iou() -> None:
    p = truth_plan()
    p["columns"] = [[100, 100, 120, 120], [500, 100, 540, 140]]
    p["shafts"] = [[200, 300, 280, 340]]
    s = score(p)
    assert s["columns_size_ok"] == "1/2" and s["column_recall"] == 1.0
    assert abs(s["shaft_iou_mean"] - 0.5) < 1e-6
    p["columns"] = []
    assert score(p)["columns_size_ok"] is None  # nothing matched, nothing to say about size


def test_heights_and_storey() -> None:
    p = truth_plan()
    p.update(ceiling=2.5, floor_level=None, room_ceiling={"b": 2.2})
    s = score(p)
    assert s["ceiling_err_m"] == -0.1 and s["floor_level_right"] is False
    assert s["lowered_height_right"] == "0/1" and s["lowered_found"] == 1  # found, at the wrong height
    p["room_ceiling"] = {"b": 2.32}
    assert score(p)["lowered_height_right"] == "1/1"
    p["ceiling"] = None
    assert score(p)["ceiling_err_m"] is None


def test_door_sizes() -> None:
    p = truth_plan()
    p["doors"][1].update(w=65.0, height=2.0)
    s = score(p)
    assert abs(s["front_door_width_err_m"] + 0.4) < 1e-6
    assert abs(s["door_width_mae_m"] - 0.4 / 3) < 1e-3
    assert abs(s["door_height_err_m"] - 0.2 / 3) < 1e-3


def test_railings_and_screens() -> None:
    p = truth_plan()
    p["railings"] = [{"a": (0, 502), "b": (600, 502), "kind": "parapet", "height": 0.8}]
    s = score(p)
    assert s["railing_recall"] == 1.0 and s["railing_height_right"] == 0.0
    assert s["screen_recall"] == 0.0 and s["screen_height_right"] is None  # a parapet is not a privacy screen
    p["railings"] = []
    s = score(p)
    assert s["railing_recall"] == 0.0 and s["railing_height_right"] is None and s["screen_recall"] == 0.0
    p["railings"] = [{"a": (0, 400), "b": (0, 500), "kind": "screen", "height": 1.6}]
    assert score(p)["screen_recall"] == 1.0 and score(p)["screen_height_right"] == 1.0


def test_fixtures_by_kind_and_mount() -> None:
    p = truth_plan()
    p["fixtures"] = [
        {"kind": "basin", "group": "sink", "box": [10, 10, 50, 40], "room": "a", "mount": "floor"},
        {"kind": "toilet", "group": "toilet", "box": [400, 10, 440, 60], "room": "b", "mount": "floor"},
    ]
    s = score(p)
    assert s["fixtures_by_kind"] == {"shower": "0/1", "toilet": "1/1", "basin": "1/1"}
    assert abs(s["wet_fixture_recall"] - 2 / 3) < 1e-3
    assert s["basin_mount_right"] == "0/1"


def test_a_void_inside_the_dwelling() -> None:
    p = truth_plan()
    p["rooms"][1]["polygon"] = rect(300, 0, 600, 250)  # the south part of the east room has no room
    s = score(p)
    assert 3.5 < s["void_m2"] < 4.5 and s["void_pieces"] == 1
    assert s["void_m2_true"] == 0
    p["rooms"][1]["polygon"] = rect(300, 0, 600, 395)  # a 5 cm strip is a sliver, not a void
    assert score(p)["void_m2"] == 0
    p["walls"].append({"a": (300, 250), "b": (600, 250), "t": 10.0, "kind": "interior"})
    p["rooms"][1]["polygon"] = rect(300, 0, 600, 250)
    assert score(p)["void_m2"] > 3  # a wall across it does not fill the floor behind it


def test_doors_from_outside_to_outside() -> None:
    p = truth_plan()
    p["doors"].append({"at": (300, 100), "w": 90.0, "between": ["outside", "outside"], "kind": "door"})
    p["doors"].append({"at": (300, 300), "w": 90.0, "between": ["deck", "outside"], "kind": "door"})  # outdoor room
    p["doors"].append({"at": (300, 350), "w": 90.0, "between": ["a", "outside"], "kind": "door"})  # a front door
    assert score(p)["doors_outside_outside"] == 2
    # no sides read: probe across the nearest wall; the north wall has the room b on one side and nothing beyond
    p["doors"] = [{"at": (150, 0), "w": 90.0, "between": [], "kind": "door"}]
    assert score(p)["doors_outside_outside"] == 0
    p["rooms"] = [r for r in p["rooms"] if r["id"] != "a"]
    p["doors"] = [{"at": (150, 0), "w": 90.0, "between": [], "kind": "door"}]
    assert score(p)["doors_outside_outside"] == 1  # room a is gone: both sides of the door have no room


def test_a_room_no_door_reaches() -> None:
    p = truth_plan()
    p["doors"] = [d for d in p["doors"] if d["at"] != (300, 200)]  # the door between a and b
    assert score(p)["rooms_no_door"] == 1  # room a
    p["walls"] = [w for w in p["walls"] if w["kind"] != "interior"]  # a and b now open onto each other
    assert score(p)["rooms_no_door"] == 0
    p["doors"] = []
    p["walls"].append({"a": (300, 0), "b": (300, 400), "t": 10.0, "kind": "interior"})
    p["rooms"].append({"id": "closet", "kind": "storage", "polygon": rect(650, 10, 700, 60), "outdoor": False})
    assert score(p)["rooms_no_door"] == 2  # a and b; a 0.25 m2 room is too small to count
    p["rooms"][-1]["polygon"] = rect(650, 10, 750, 110)
    assert score(p)["rooms_no_door"] == 3


def test_what_the_truth_does_not_annotate_is_none_and_listed() -> None:
    p = truth_plan()
    p["windows"][0]["sill"] = 0.9
    s = score(p, ["walls", "doors", "windows", "rooms", "columns", "fixtures"])  # a CubiCasa truth file's list
    assert s["glazing_band_recall"] is None and s["door_height_err_m"] is None and s["railing_recall"] is None
    assert {"glazing_band_recall", "glazing_area_ratio", "door_height_err_m", "railing_recall"} <= set(
        s["not_in_truth"]
    )
    assert "beam_length_ratio" in s["not_in_truth"] and "ceiling_err_m" in s["not_in_truth"]
    # door widths follow from doors, fixture kinds from fixtures: old truth files need no edit
    assert s["door_width_mae_m"] == 0 and "door_width_mae_m" not in s["not_in_truth"]
    assert s["fixtures_by_kind"] and "fixtures_by_kind" not in s["not_in_truth"]
    assert s["basin_mount_right"] is None and "basin_mount_right" in s["not_in_truth"]
    assert s["void_m2"] == 0 and s["rooms_no_door"] == 0  # the plan's own checks are always scored


def test_reading_fields_become_the_same_px_plan() -> None:
    rd = {
        "scale": {"px_per_m": 100},
        "storey": {"floor_level": 3, "ceiling_height_m": 2.6},
        "walls": [{"a": [0, 0], "b": [600, 0], "thickness_px": 20, "type": "exterior"}],
        "doors": [{"at": [10, 10], "width_px": 90, "kind": "front door", "height_m": 2.2, "between": ["a", "outside"]}],
        "windows": [
            {"a": [0, 0], "b": [10, 0], "sill_m": 0.12, "head_m": 2.4},
            {"a": [0, 0], "b": [10, 0], "glazing": "full_height"},
            {"a": [0, 0], "b": [10, 0]},
        ],
        "rooms": [{"id": "a", "type": "living", "polygon": [[0, 0], [10, 0], [10, 10]]}],
        "beams": [{"box": [0, 0, 300, 40], "depth_m": 0.35}, [0, 100, 300, 140], [0, 200, 300, 240]],
        "beam_info": [{}, {"depth_m": 0.3}],
        "columns": [{"box": [1, 1, 41, 41]}, [100, 100, 140, 140]],
        "shafts": [{"box": [5, 5, 50, 50]}],
        "lowered_ceilings": [{"room": "a", "height_m": 2.3}],
        "railings": [
            {"a": [0, 0], "b": [10, 0], "kind": "privacy_screen", "height_m": 1.6},
            {"a": [0, 0], "b": [10, 0], "kind": "low_wall", "height_m": 0.5},
            {"a": [0, 0], "b": [10, 0], "kind": "railing"},
        ],
        "fixtures": [
            {"kind": "basin", "box": [0, 0, 10, 10], "mount": "wall_hung"},
            {"kind": "shower", "box": [0, 0, 10, 10]},
            {"kind": "column", "box": [0, 0, 10, 10]},
            {"kind": "beam", "box": [0, 0, 100, 10], "depth_m": 0.2},
        ],
    }
    px = RS.from_reading(rd)
    assert px["floor_level"] == 3 and px["ceiling"] == 2.6 and px["room_ceiling"] == {"a": 2.3}
    assert px["doors"][0]["height"] == 2.2 and abs(px["doors"][0]["width_m"] - 0.9) < 1e-9
    assert [(w["sill"], w["head"]) for w in px["windows"]] == [(0.12, 2.4), (0.1, None), (None, None)]
    glass = RS._glaz(px)  # unknown heights as the build fills them: full-height glass has a frame at both ends
    assert [(g["sill"], round(g["head"], 3)) for g in glass[:3]] == [(0.12, 2.4), (0.1, 2.35), (0.9, 2.5)]
    assert len(px["beams"]) == 4 and len(px["beam_z"]) == 4
    assert px["beam_z"][0] == (2.6 - 0.35, 2.6) and px["beam_z"][1] == (2.6 - 0.3, 2.6)
    assert px["beam_z"][2] is None and px["beam_z"][3] == (2.6 - 0.2, 2.6)
    assert len(px["columns"]) == 3 and len(px["shafts"]) == 1  # a column read as a fixture still counts
    assert [r["kind"] for r in px["railings"]] == ["screen", "parapet", "railing"]
    assert [f["mount"] for f in px["fixtures"]] == ["wall_hung", "floor"]
    assert RS.from_reading({})["beam_z"] == [] and RS.from_reading({})["railings"] == []


BASIN = {"at": [1, 1], "size": [0.5, 0.4, 0.2], "facing": 90, "z": 0.8}
BEAM = {"at": [3, 2], "size": [3.8, 0.35, 0.35], "facing": 90, "z": 2.25}


def test_plan_json_fields_become_the_same_px_plan() -> None:
    plan = {
        "storey": {"ceiling_height": 2.6, "floor_level": 3},
        "walls": [
            {"id": "w1", "a": [0, 0], "b": [6, 0], "thickness": 0.2, "kind": "exterior"},
            {"id": "w2", "a": [0, 4], "b": [6, 4], "thickness": 0.02, "kind": "railing", "height": 1.1},
            {"id": "w3", "a": [0, 0], "b": [0, 4], "thickness": 0.02, "kind": "low", "height": 1.6},
            {"id": "w4", "a": [6, 0], "b": [6, 4], "thickness": 0.1, "kind": "low", "height": 0.5},
        ],
        "openings": [
            {"id": "o1", "wall": "w1", "kind": "window", "at": 2.0, "width": 1.0, "height": 1.2, "sill": 0.9},
            {"id": "o2", "wall": "w1", "kind": "front_door", "at": 4.0, "width": 1.0, "height": 2.2},
        ],
        "rooms": [
            {"id": "r1", "kind": "living", "polygon": [[0, 0], [6, 0], [6, 4], [0, 4]], "ceiling_height": 2.3}
        ],
        "fixtures": [
            {"id": "f1", "kind": "basin", "room": "r1", "box": BASIN},
            {"id": "f2", "kind": "beam", "room": "r1", "box": BEAM},
        ],
    }  # fmt: skip
    px = RS.from_truth({"plan": plan, "affine": [[100, 0, 0], [0, 100, 0]], "px_per_m": 100, "size": [700, 500]})
    assert px["floor_level"] == 3 and px["ceiling"] == 2.6 and px["room_ceiling"] == {"r1": 2.3}
    assert px["lowered"] == ["r1"]
    assert px["windows"][0]["sill"] == 0.9 and abs(px["windows"][0]["head"] - 2.1) < 1e-9
    assert px["doors"][0]["height"] == 2.2 and px["doors"][0]["width_m"] == 1.0
    assert [(r["kind"], r["height"]) for r in px["railings"]] == [("railing", 1.1), ("screen", 1.6), ("parapet", 0.5)]
    assert px["fixtures"][0]["mount"] == "wall_hung"
    assert px["beams"] and px["beam_z"] == [(2.25, 2.25 + 0.35)]


def test_summary_pools_and_gates() -> None:
    a = score(truth_plan())
    p = truth_plan()
    p["windows"] = [{"a": (50, 400), "b": (250, 400), "sill": 0.9, "head": 2.06}]
    p["rooms"][1]["polygon"] = rect(300, 0, 600, 250)
    b = score(p)
    out = RS.summarize({"a": a, "b": b})
    assert out["glazing_band_recall"] == round((a["glazing_band_recall"] + b["glazing_band_recall"]) / 2, 3)
    assert out["void_m2"] == round(b["void_m2"], 2) and out["rooms_no_door"] == 0
    assert out["beam_found_80"] == "2/2" and out["columns_size_ok"] == "4/4" and out["floor_level_right"] == "2/2"
    assert out["fixtures_by_kind"]["shower"] == "2/2" and out["basin_mount_right"] == "2/2"
    assert out["not_in_truth"] == []
    g = out["gate"]
    assert g["glazing_band_recall"]["pass"] is False and g["void_m2"]["pass"] is False  # an "at most" bar
    assert g["rooms_no_door"]["pass"] is True and g["doors_outside_outside"]["pass"] is True
    assert g["invented_windows"]["pass"] is True
    # a set whose truth never annotates the band: None, and listed
    c = score(truth_plan(), ["walls", "doors", "windows", "rooms"])
    out = RS.summarize({"c": c})
    assert out["glazing_band_recall"] is None and "glazing_band_recall" in out["not_in_truth"]
    assert out["gate"]["glazing_band_recall"]["pass"] is None


def test_shifted_moves_a_px_plan_to_another_frame() -> None:
    t = truth_plan()
    half = RS.shifted(t, dx=-10, dy=-20, k=0.5)
    assert half["px_per_m"] == 50.0 and half["walls"][0]["t"] == 10.0 and half["walls"][0]["b"] == (290.0, -20.0)
    assert half["doors"][2]["a"] == (165.0, 180.0) and half["beam_z"] == t["beam_z"]
    assert copy.deepcopy(t) == t  # the source is untouched
    s = RS.score(half, RS.shifted(t, dx=-10, dy=-20, k=0.5), RS.ALL, groups=["sink", "shower", "toilet"])
    assert s["glazing_band_recall"] == 1.0 and s["void_m2"] == 0


def test_screens_and_mounting_are_read_as_the_builder_reads_them() -> None:
    plan = {
        "storey": {"ceiling_height": 2.6},
        "walls": [
            {
                "id": "w1",
                "a": [0, 0],
                "b": [4, 0],
                "thickness": 0.05,
                "kind": "railing",
                "height": 1.6,
                "x_screen": True,
            },
            {"id": "w2", "a": [0, 0], "b": [0, 3], "thickness": 0.05, "kind": "railing", "height": 1.0},
        ],
        "openings": [],
        "rooms": [],
        "fixtures": [
            {
                "id": "f1",
                "kind": "basin",
                "desc": "wall-hung",
                "box": {"at": [1, 1], "size": [0.5, 0.4, 0.85], "facing": 0},
            },
            {
                "id": "f2",
                "kind": "toilet",
                "desc": "floor-standing",
                "box": {"at": [2, 1], "size": [0.4, 0.6, 0.4], "facing": 0},
            },
        ],
        "points": [],
        "source": {"px_per_m": 100, "origin_px": [0, 400]},
    }
    px = RS.from_plan(plan, (800, 600))
    assert sorted(r["kind"] for r in px["railings"]) == ["railing", "screen"]
    assert [f["mount"] for f in px["fixtures"]] == ["wall_hung", "floor"]


def test_the_hinge_side_of_a_door_is_scored_where_the_truth_knows_it() -> None:
    t = truth_plan()
    t["doors"][0]["hinge"] = (300, 155)  # the inner door turns on its north post
    p = copy.deepcopy(t)
    p["doors"][0]["hinge"] = (300, 250)  # read on the south post: wrong
    hinge = lambda p: RS.score(p, t, RS.ALL)["door_hinge_right"]
    assert hinge(p) == 0.0
    p["doors"][0]["hinge"] = (302, 160)
    assert hinge(p) == 1.0
    assert score(truth_plan())["door_hinge_right"] is None  # the truth does not know any hinge
    plan = {
        "walls": [{"id": "w1", "a": [0, 0], "b": [6, 0], "thickness": 0.2, "kind": "exterior"}],
        "openings": [{"id": "d1", "wall": "w1", "kind": "door", "at": 2.0, "width": 1.0, "height": 2.1,
                      "door": {"hinge": "b", "swing": "outside"}}],
        "rooms": [],
    }  # fmt: skip
    px = RS.from_truth({"plan": plan, "affine": [[100, 0, 0], [0, 100, 0]], "px_per_m": 100, "size": [700, 500]})
    assert px["doors"][0]["hinge"] == (250, 0)  # the end nearer wall b
    reading = RS.from_reading({"scale": {"px_per_m": 100}, "doors": [{"at": [1, 1], "hinge_at": [5, 6]}]})
    assert reading["doors"][0]["hinge"] == (5.0, 6.0)
