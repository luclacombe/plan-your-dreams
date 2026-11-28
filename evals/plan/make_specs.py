"""Writes the plan-reading dev set's PlanSpecs to evals/plan/specs/: a dozen hand-made layouts.

Each layout declares walls (centrelines), openings (by the centre's coordinate) and a seed point per room; room
polygons and printed areas are derived from the walls (synth/layout.py). sample01 is examples/sample-01/plan.json.

    uv run python evals/plan/make_specs.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from plan_your_dreams.synth.layout import fixture, make_plan, opening, outline, wall

HERE = Path(__file__).resolve().parent
OUT = HERE / "specs"
ROOT = HERE.parent.parent

F, P, X = "facade", "party", "exterior"


def room(rid: str, name: str, kind: str, x: float, y: float) -> dict:
    return {"id": rid, "name": name, "kind": kind, "seed": (x, y)}


def studio() -> dict:
    w = outline("e", [(0, 0), (6, 0), (6, 5), (0, 5)], [F, P, X, P])
    w += [wall("w_bath_e", (2.2, 5), (2.2, 2.8)), wall("w_bath_s", (0, 2.8), (2.2, 2.8))]
    o = [
        opening(w, "d_front", "e2", "front_door", 3.5, 0.93, hinge="b", swing="main"),
        opening(w, "d_bath", "w_bath_e", "door", 3.5, 0.8, hinge="b", swing="bath"),
        opening(w, "win_1", "e0", "window", 1.5, 1.6),
        opening(w, "win_2", "e0", "window", 4.5, 1.6),
    ]
    r = [room("main", "Living room", "living", 4, 2), room("bath", "Bathroom", "bathroom", 1, 4)]
    fx = [
        fixture("kitchen", "kitchen_run", "main", (5.54, 2.5), 180),
        fixture("shower", "shower", "bath", (0.6, 4.4), 0),
        fixture("toilet", "toilet", "bath", (1.6, 4.575), -90),
        fixture("basin", "basin", "bath", (1.5, 3.08), 90),
    ]
    return make_plan(w, o, r, fx)


def onebed() -> dict:
    w = outline("e", [(0, 0), (8.4, 0), (8.4, 6), (0, 6)], [F, F, X, P])
    w += [
        wall("w_a", (5, 0), (5, 6)),
        wall("w_b", (5, 3.4), (8.4, 3.4)),
        wall("w_c", (0, 4.2), (2.6, 4.2)),
        wall("w_d", (2.6, 4.2), (2.6, 6)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 1.3, 0.93, hinge="b", swing="hall"),
        opening(w, "d_hall", "w_c", "door", 1.8, 0.83, hinge="a", swing="living"),
        opening(w, "d_bed", "w_a", "door", 2.6, 0.83, hinge="b", swing="bedroom"),
        opening(w, "d_bath", "w_a", "door", 4.8, 0.8, hinge="a", swing="bath"),
        opening(w, "win_living", "e0", "window", 2.5, 2.4),
        opening(w, "win_bed", "e1", "window", 1.7, 1.4),
        opening(w, "win_bath", "e1", "window", 4.7, 0.6, sill=1.4),
    ]
    r = [
        room("hall", "Hall", "hall", 1.3, 5.1),
        room("living", "Living / kitchen", "living_kitchen", 2.5, 2),
        room("bedroom", "Bedroom", "bedroom", 6.7, 1.7),
        room("bath", "Bathroom", "bathroom", 6.7, 4.7),
    ]
    fx = [
        fixture("kitchen", "kitchen_run", "living", (4.64, 2.0), 180),
        fixture("bathtub", "bathtub", "bath", (7.4, 5.45), -90),
        fixture("toilet", "toilet", "bath", (5.33, 4.4), 0),
        fixture("basin", "basin", "bath", (6.4, 3.68), 90),
    ]
    return make_plan(w, o, r, fx)


def corridor() -> dict:
    w = outline("e", [(0, 0), (10, 0), (10, 5.4), (0, 5.4)], [F, P, X, P])
    w += [
        wall("w_c", (0, 4.0), (10, 4.0)),
        wall("w_e", (2.0, 4.0), (2.0, 5.4)),
        wall("w_1", (4.5, 0), (4.5, 4.0)),
        wall("w_2", (7.2, 0), (7.2, 4.0)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 4.0, 0.93, hinge="a", swing="corridor"),
        opening(w, "d_living", "w_c", "door", 3.2, 0.83, hinge="a", swing="living"),
        opening(w, "d_bed", "w_c", "door", 5.8, 0.83, hinge="b", swing="bedroom"),
        opening(w, "d_bed2", "w_c", "door", 8.6, 0.83, hinge="a", swing="bedroom2"),
        opening(w, "d_wc", "w_e", "door", 4.7, 0.7, hinge="a", swing="wc"),
        opening(w, "win_living", "e0", "window", 2.2, 2.0),
        opening(w, "win_bed", "e0", "window", 5.85, 1.2),
        opening(w, "win_bed2", "e0", "window", 8.6, 1.2),
    ]
    r = [
        room("wc", "Toilet", "toilet", 1, 4.7),
        room("corridor", "Corridor", "corridor", 6, 4.7),
        room("living", "Living room", "living", 2, 2),
        room("bedroom", "Bedroom", "bedroom", 5.8, 2),
        room("bedroom2", "Bedroom 2", "bedroom", 8.6, 2),
    ]
    fx = [fixture("toilet", "toilet", "wc", (0.43, 4.7), 0)]
    return make_plan(w, o, r, fx)


def twobed() -> dict:
    w = outline("e", [(0, 0), (11.4, 0), (11.4, 8), (0, 8)], [F, F, F, P])
    w += [
        wall("w_mid", (0, 4.6), (11.4, 4.6)),
        wall("w_s", (6.6, 0), (6.6, 4.6)),
        wall("w_n1", (3.4, 4.6), (3.4, 8)),
        wall("w_n2", (7.8, 4.6), (7.8, 8)),
        wall("w_bath_s", (3.4, 6.6), (5.4, 6.6)),
        wall("w_bath_e", (5.4, 6.6), (5.4, 8)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 6.3, 0.93, hinge="a", swing="hall"),
        opening(w, "d_living", "w_mid", "door", 5.0, 0.83, hinge="a", swing="living"),
        opening(w, "d_bed", "w_mid", "door", 7.2, 0.8, hinge="b", swing="bedroom"),
        opening(w, "d_bed2", "w_n1", "door", 5.4, 0.8, hinge="a", swing="bedroom2"),
        opening(w, "o_kitchen", "w_n2", "opening", 5.5, 1.0),
        opening(w, "d_bath", "w_bath_s", "door", 4.4, 0.8, hinge="b", swing="bath"),
        opening(w, "win_l1", "e0", "window", 1.8, 2.0),
        opening(w, "win_l2", "e0", "window", 4.6, 1.6),
        opening(w, "win_bed", "e0", "window", 9.0, 1.8),
        opening(w, "win_kitchen", "e1", "window", 6.3, 1.6),
        opening(w, "win_bed2", "e2", "window", 1.7, 1.4),
        opening(w, "win_bath", "e2", "window", 4.4, 0.6, sill=1.4),
    ]
    r = [
        room("living", "Living room", "living", 3, 2),
        room("bedroom", "Bedroom 1", "bedroom", 9, 2),
        room("bedroom2", "Bedroom 2", "bedroom", 1.7, 6.3),
        room("hall", "Hall", "hall", 6.5, 5.5),
        room("bath", "Bathroom", "bathroom", 4.4, 7.3),
        room("kitchen", "Kitchen", "kitchen", 9.6, 6.3),
    ]
    fx = [
        fixture("kitchen", "kitchen_run", "kitchen", (9.6, 7.54), -90),
        fixture("shower", "shower", "bath", (3.9, 7.4), 0),
        fixture("toilet", "toilet", "bath", (5.07, 7.4), 180),
    ]
    return make_plan(w, o, r, fx)


def lshape() -> dict:
    w = outline("e", [(0, 0), (9, 0), (9, 4), (5, 4), (5, 8), (0, 8)], [F, F, F, F, X, P])
    w += [
        wall("w_wing", (5, 0), (5, 4)),
        wall("w_mid", (0, 4.4), (5, 4.4)),
        wall("w_bath", (2.6, 4.4), (2.6, 8)),
    ]
    o = [
        opening(w, "d_front", "e4", "front_door", 3.8, 0.93, hinge="b", swing="hall"),
        opening(w, "d_living", "w_mid", "door", 3.8, 0.83, hinge="a", swing="living"),
        opening(w, "d_bath", "w_bath", "door", 5.5, 0.8, hinge="a", swing="bath"),
        opening(w, "d_bed", "w_wing", "door", 3.0, 0.83, hinge="b", swing="bedroom"),
        opening(w, "win_living", "e0", "window", 2.5, 2.4),
        opening(w, "win_bed", "e0", "window", 7.0, 1.6),
        opening(w, "win_bed_e", "e1", "window", 2.0, 1.2),
        opening(w, "win_bed_n", "e2", "window", 7.0, 1.2),
        opening(w, "win_bath", "e4", "window", 1.3, 0.6, sill=1.4),
    ]
    r = [
        room("living", "Living room", "living", 2.5, 2),
        room("bedroom", "Bedroom", "bedroom", 7, 2),
        room("bath", "Bathroom", "bathroom", 1.3, 6),
        room("hall", "Hall", "hall", 3.8, 6),
    ]
    fx = [fixture("bathtub", "bathtub", "bath", (0.55, 5.4), 0, [1.7, 0.75, 0.55])]
    return make_plan(w, o, r, fx)


def balcony() -> dict:
    w = outline("e", [(0, 0), (7.8, 0), (7.8, 6), (0, 6)], [F, P, X, P])
    w += [
        wall("w_a", (4.6, 0), (4.6, 6)),
        wall("w_b", (4.6, 3.6), (7.8, 3.6)),
        wall("r_w", (1.0, -0.15), (1.0, -1.5), "railing"),
        wall("r_s", (1.0, -1.5), (4.0, -1.5), "railing"),
        wall("r_e", (4.0, -1.5), (4.0, -0.15), "railing"),
    ]
    o = [
        opening(w, "d_front", "e3", "front_door", 1.0, 0.93, hinge="b", swing="living"),
        opening(w, "gd_balcony", "e0", "glass_door", 2.5, 1.6),
        opening(w, "d_bed", "w_a", "door", 2.6, 0.83, hinge="b", swing="bedroom"),
        opening(w, "d_bath", "w_a", "door", 4.6, 0.8, hinge="a", swing="bath"),
        opening(w, "win_bed", "e0", "window", 6.2, 1.4),
    ]
    r = [
        room("living", "Living / kitchen", "living_kitchen", 2.3, 3),
        room("bedroom", "Bedroom", "bedroom", 6.2, 1.8),
        room("bath", "Bathroom", "bathroom", 6.2, 4.8),
        room("balcony", "Balcony", "balcony", 2.5, -0.8),
    ]
    fx = [
        fixture("kitchen", "kitchen_run", "living", (2.6, 5.54), -90),
        fixture("shower", "shower", "bath", (7.2, 5.4), 0),
    ]
    return make_plan(w, o, r, fx)


def angled() -> dict:
    w = outline("e", [(0, 0), (9, 0), (9, 4.5), (7, 7), (0, 7)], [F, F, F, X, P])
    w += [
        wall("w_a", (5.4, 0), (5.4, 7)),
        wall("w_b", (5.4, 3.4), (9, 3.4)),
        wall("w_c", (0, 5.0), (3.0, 5.0)),
        wall("w_d", (3.0, 5.0), (3.0, 7)),
    ]
    o = [
        opening(w, "d_front", "e3", "front_door", 4.2, 0.93, hinge="a", swing="living"),
        opening(w, "d_bath", "w_d", "door", 5.9, 0.8, hinge="b", swing="bath"),
        opening(w, "d_bed", "w_a", "door", 2.0, 0.83, hinge="a", swing="bedroom"),
        opening(w, "d_study", "w_a", "door", 5.2, 0.83, hinge="b", swing="study"),
        opening(w, "win_living", "e0", "window", 2.7, 2.4),
        opening(w, "win_bed", "e0", "window", 7.2, 1.6),
        opening(w, "win_bed_e", "e1", "window", 2.0, 1.2),
        opening(w, "win_study", "e2", "window", 1.6, 1.4, along=True),
    ]
    r = [
        room("living", "Living room", "living", 2, 2),
        room("bath", "Bathroom", "bathroom", 1.5, 6),
        room("bedroom", "Bedroom", "bedroom", 7.2, 1.7),
        room("study", "Study", "study", 6.5, 5),
    ]
    return make_plan(w, o, r)


def threebed() -> dict:
    w = outline("e", [(0, 0), (12, 0), (12, 9), (0, 9)], [F, F, F, P])
    w += [
        wall("w_mid", (0, 5.2), (12, 5.2)),
        wall("w_s", (7.2, 0), (7.2, 5.2)),
        wall("w_n1", (3.4, 5.2), (3.4, 9)),
        wall("w_n2", (6.0, 5.2), (6.0, 9)),
        wall("w_n3", (8.6, 5.2), (8.6, 9)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 7.3, 0.93, hinge="b", swing="hall"),
        opening(w, "d_living", "w_mid", "door", 6.6, 0.83, hinge="a", swing="living"),
        opening(w, "d_bed1", "w_mid", "door", 7.9, 0.83, hinge="b", swing="bedroom1"),
        opening(w, "d_bed2", "w_mid", "door", 1.7, 0.83, hinge="a", swing="bedroom2"),
        opening(w, "d_bath", "w_n2", "door", 7.6, 0.8, hinge="b", swing="bath"),
        opening(w, "d_bed3", "w_n3", "door", 7.6, 0.83, hinge="a", swing="bedroom3"),
        opening(w, "win_l1", "e0", "window", 2.0, 2.0),
        opening(w, "win_l2", "e0", "window", 5.0, 2.0),
        opening(w, "win_bed1", "e0", "window", 9.6, 2.0),
        opening(w, "win_bed3_e", "e1", "window", 7.1, 1.4),
        opening(w, "win_bed2", "e2", "window", 1.7, 1.4),
        opening(w, "win_bath", "e2", "window", 4.7, 0.8, sill=1.4),
        opening(w, "win_bed3", "e2", "window", 10.3, 1.4),
    ]
    r = [
        room("living", "Living room", "living", 3, 2.5),
        room("bedroom1", "Master bedroom", "bedroom", 9.6, 2.5),
        room("bedroom2", "Bedroom 2", "bedroom", 1.7, 7),
        room("bath", "Bathroom", "bathroom", 4.7, 7),
        room("hall", "Hall", "hall", 7.3, 7),
        room("bedroom3", "Bedroom 3", "bedroom", 10.3, 7),
    ]
    fx = [
        fixture("bathtub", "bathtub", "bath", (4.7, 8.45), -90, [1.7, 0.75, 0.55]),
        fixture("basin", "basin", "bath", (3.78, 6.6), 0),
    ]
    return make_plan(w, o, r, fx)


def loft() -> dict:
    w = outline("e", [(0, 0), (9.6, 0), (9.6, 7.2), (0, 7.2)], [F, P, F, P])
    w += [
        wall("w_a", (6.0, 0), (6.0, 7.2)),
        wall("w_b", (6.0, 4.0), (9.6, 4.0)),
        wall("w_k1", (0, 4.6), (3.0, 4.6)),
        wall("w_k2", (3.0, 4.6), (3.0, 7.2)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 4.5, 0.93, hinge="a", swing="living"),
        opening(w, "o_kitchen", "w_k1", "opening", 1.5, 1.2),
        opening(w, "dd_bed", "w_a", "double_door", 2.0, 1.4, hinge="a", swing="bedroom"),
        opening(w, "sd_bath", "w_a", "sliding_door", 5.6, 0.9),
        opening(w, "win_living", "e0", "window", 3.0, 3.0),
        opening(w, "win_bed", "e0", "window", 7.8, 1.6),
        opening(w, "win_kitchen", "e2", "window", 1.5, 1.2),
        opening(w, "win_bath", "e2", "window", 7.8, 0.6, sill=1.4),
    ]
    r = [
        room("living", "Living room", "living", 3, 2),
        room("kitchen", "Kitchen", "kitchen", 1.5, 6),
        room("bedroom", "Bedroom", "bedroom", 7.8, 2),
        room("bath", "Bathroom", "bathroom", 7.8, 5.6),
    ]
    fx = [fixture("kitchen", "kitchen_run", "kitchen", (1.5, 6.74), -90, [2.4, 0.62, 0.9])]
    return make_plan(w, o, r, fx)


def terrace() -> dict:
    w = outline("e", [(0, 0), (5.4, 0), (5.4, 10), (0, 10)], [F, P, F, P])
    w += [
        wall("w_s", (0, 4.0), (5.4, 4.0)),
        wall("w_n", (0, 6.6), (5.4, 6.6)),
        wall("w_wc", (1.3, 4.0), (1.3, 6.6)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 4.6, 0.93, hinge="b", swing="living"),
        opening(w, "d_kitchen", "w_s", "door", 3.0, 0.83, hinge="a", swing="kitchen"),
        opening(w, "d_living", "w_n", "door", 3.0, 0.83, hinge="b", swing="living"),
        opening(w, "d_wc", "w_wc", "door", 5.3, 0.7, hinge="a", swing="wc"),
        opening(w, "gd_garden", "e0", "glass_door", 3.8, 1.8),
        opening(w, "win_kitchen", "e0", "window", 1.4, 1.2),
        opening(w, "win_living", "e2", "window", 2.2, 2.4),
    ]
    r = [
        room("kitchen", "Kitchen / dining", "kitchen", 2.7, 2),
        room("wc", "WC", "toilet", 0.6, 5.3),
        room("hall", "Hall", "hall", 2.5, 5.3),
        room("living", "Living room", "living", 2.7, 8.3),
    ]
    fx = [fixture("stair", "stair", "hall", (4.7, 5.3), 90, [1.0, 2.4, 2.6])]
    return make_plan(w, o, r, fx)


def threebay() -> dict:
    """three bays side by side: bedrooms open off the living room, a wide doorway to the hall, windows on two
    facades (a corner window in the east bedroom) and a high bathroom window."""
    w = outline("e", [(0, 0), (11.4, 0), (11.4, 7.2), (0, 7.2)], [F, F, X, P])
    w += [
        wall("w_mid", (0, 4.4), (11.4, 4.4)),
        wall("w_w", (3.6, 0), (3.6, 7.2)),
        wall("w_e", (8.4, 0), (8.4, 7.2)),
    ]
    o = [
        opening(w, "d_front", "e2", "front_door", 6.0, 0.93, hinge="b", swing="hall"),
        opening(w, "o_living", "w_mid", "opening", 6.0, 1.6),
        opening(w, "d_study", "w_w", "door", 5.8, 0.8, hinge="a", swing="study"),
        opening(w, "d_bath", "w_e", "door", 5.6, 0.8, hinge="a", swing="bath"),
        opening(w, "d_bed1", "w_w", "door", 3.4, 0.83, hinge="b", swing="bedroom1"),
        opening(w, "d_bed2", "w_e", "door", 3.4, 0.83, hinge="b", swing="bedroom2"),
        opening(w, "win_bed1", "e0", "window", 1.8, 1.6),
        opening(w, "win_l1", "e0", "window", 4.8, 1.6),
        opening(w, "win_l2", "e0", "window", 7.2, 1.6),
        opening(w, "win_bed2", "e0", "window", 9.9, 1.6),
        opening(w, "win_bed2_e", "e1", "window", 2.2, 1.2),
        opening(w, "win_bath", "e1", "window", 5.8, 0.8, sill=1.4),
        opening(w, "win_study", "e2", "window", 1.8, 1.2),
    ]
    r = [
        room("living", "Living / kitchen", "living_kitchen", 6, 2.2),
        room("hall", "Hall", "hall", 6, 5.8),
        room("bedroom1", "Bedroom", "bedroom", 1.8, 2.2),
        room("study", "Study", "study", 1.8, 5.8),
        room("bedroom2", "Bedroom 2", "bedroom", 9.9, 2.2),
        room("bath", "Bathroom", "bathroom", 9.9, 5.8),
    ]
    fx = [
        fixture("shower", "shower", "bath", (10.8, 6.6), 0),
        fixture("toilet", "toilet", "bath", (9.4, 6.775), -90),
    ]
    return make_plan(w, o, r, fx)


LAYOUTS = {
    f.__name__: f
    for f in (studio, onebed, corridor, twobed, lshape, balcony, angled, threebed, loft, terrace, threebay)
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in LAYOUTS.items():
        (OUT / f"{name}.json").write_text(json.dumps(make(), indent=1) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "examples" / "sample-01" / "plan.json", OUT / "sample01.json")
    print(f"{len(LAYOUTS) + 1} specs -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
