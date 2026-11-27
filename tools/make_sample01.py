"""Writes examples/sample-01: a synthetic two-bedroom corner apartment (10.8 x 7.2 m), designed by hand.

uv run python tools/make_sample01.py
"""

import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "examples" / "sample-01"
EXT, INT = 0.3, 0.1
H = 2.6


def rect(x0, y0, x1, y1, t0=INT, t1=INT, t2=INT, t3=INT):
    # clear interior of a grid rectangle; t = thickness of the wall on the (south, east, north, west) side
    a, b, c, d = x0 + t3 / 2, y0 + t0 / 2, x1 - t1 / 2, y1 - t2 / 2
    return [
        [round(a, 3), round(b, 3)],
        [round(c, 3), round(b, 3)],
        [round(c, 3), round(d, 3)],
        [round(a, 3), round(d, 3)],
    ]


P = {"src": "hand"}
walls = [
    {"id": "w_south", "a": [0, 0], "b": [10.8, 0], "thickness": EXT, "kind": "facade"},
    {"id": "w_east", "a": [10.8, 0], "b": [10.8, 7.2], "thickness": EXT, "kind": "facade"},
    {"id": "w_north", "a": [10.8, 7.2], "b": [0, 7.2], "thickness": EXT, "kind": "exterior"},
    {"id": "w_west", "a": [0, 7.2], "b": [0, 0], "thickness": EXT, "kind": "party"},
    {"id": "w_living_n", "a": [0, 4.4], "b": [7.2, 4.4], "thickness": INT, "kind": "interior"},
    {"id": "w_bath_e", "a": [3.6, 4.4], "b": [3.6, 7.2], "thickness": INT, "kind": "interior"},
    {"id": "w_mid", "a": [7.2, 0], "b": [7.2, 7.2], "thickness": INT, "kind": "interior"},
    {"id": "w_beds", "a": [7.2, 3.6], "b": [10.8, 3.6], "thickness": INT, "kind": "interior"},
    {"id": "w_rail_w", "a": [2.8, -0.15], "b": [2.8, -1.6], "thickness": 0.05, "kind": "railing", "height": 1.1},
    {"id": "w_rail_s", "a": [2.8, -1.6], "b": [5.6, -1.6], "thickness": 0.05, "kind": "railing", "height": 1.1},
    {"id": "w_rail_e", "a": [5.6, -1.6], "b": [5.6, -0.15], "thickness": 0.05, "kind": "railing", "height": 1.1},
]
door = lambda hinge, swing: {"hinge": hinge, "swing": swing}
openings = [
    {
        "id": "d_front",
        "wall": "w_north",
        "kind": "front_door",
        "at": 5.4,
        "width": 0.93,
        "height": 2.3,
        "sill": 0,
        "door": door("a", "hall"),
    },
    {
        "id": "d_living",
        "wall": "w_living_n",
        "kind": "door",
        "at": 4.3,
        "width": 0.93,
        "height": 2.3,
        "sill": 0,
        "door": door("a", "hall"),
    },
    {
        "id": "d_bath",
        "wall": "w_bath_e",
        "kind": "door",
        "at": 1.4,
        "width": 0.83,
        "height": 2.3,
        "sill": 0,
        "door": door("a", "bath"),
    },
    {
        "id": "d_bed",
        "wall": "w_mid",
        "kind": "door",
        "at": 5.8,
        "width": 0.83,
        "height": 2.3,
        "sill": 0,
        "door": door("a", "bedroom"),
    },
    {
        "id": "d_bed2",
        "wall": "w_mid",
        "kind": "door",
        "at": 3.0,
        "width": 0.83,
        "height": 2.3,
        "sill": 0,
        "door": door("b", "bedroom2"),
    },
    {"id": "win_living_w", "wall": "w_south", "kind": "window", "at": 1.6, "width": 2.0, "height": 1.6, "sill": 0.6},
    {"id": "gd_balcony", "wall": "w_south", "kind": "glass_door", "at": 4.4, "width": 1.8, "height": 2.35, "sill": 0},
    {"id": "win_living_e", "wall": "w_south", "kind": "window", "at": 6.3, "width": 1.2, "height": 1.6, "sill": 0.6},
    {"id": "win_bed2", "wall": "w_south", "kind": "window", "at": 9.0, "width": 1.8, "height": 1.6, "sill": 0.7},
    {"id": "win_bed", "wall": "w_east", "kind": "window", "at": 5.4, "width": 1.6, "height": 1.6, "sill": 0.7},
]
rooms = [
    {
        "id": "living",
        "name": "Living room and kitchen",
        "kind": "living_kitchen",
        "polygon": rect(0, 0, 7.2, 4.4, EXT, INT, INT, EXT),
    },
    {"id": "bath", "name": "Bathroom", "kind": "bathroom", "polygon": rect(0, 4.4, 3.6, 7.2, INT, INT, EXT, EXT)},
    {"id": "hall", "name": "Hall", "kind": "hall", "polygon": rect(3.6, 4.4, 7.2, 7.2, INT, INT, EXT, INT)},
    {"id": "bedroom", "name": "Bedroom", "kind": "bedroom", "polygon": rect(7.2, 3.6, 10.8, 7.2, INT, EXT, EXT, INT)},
    {
        "id": "bedroom2",
        "name": "Second bedroom",
        "kind": "bedroom",
        "polygon": rect(7.2, 0, 10.8, 3.6, EXT, EXT, INT, INT),
    },
    {
        "id": "balcony",
        "name": "Balcony",
        "kind": "balcony",
        "outdoor": True,
        "polygon": [[2.825, -1.575], [5.575, -1.575], [5.575, -0.15], [2.825, -0.15]],
    },
]
for r in rooms:
    xs, ys = [p[0] for p in r["polygon"]], [p[1] for p in r["polygon"]]
    r["printed_area"] = round((max(xs) - min(xs)) * (max(ys) - min(ys)), 1)
    if not r.get("outdoor"):
        r["ceiling_height"] = H
S = -90  # facing south
fixtures = [
    {
        "id": "kitchen",
        "kind": "kitchen_run",
        "room": "living",
        "box": {"at": [5.875, 4.04], "size": [2.55, 0.62, 0.9], "facing": S},
    },
    {
        "id": "sink",
        "kind": "sink",
        "room": "living",
        "box": {"at": [6.4, 4.06], "size": [0.8, 0.45, 0.2], "facing": S, "z": 0.7},
        "desc": "an undermount sink with a black tap",
    },
    {
        "id": "hob",
        "kind": "hob",
        "room": "living",
        "box": {"at": [5.2, 4.06], "size": [0.6, 0.5, 0.02], "facing": S, "z": 0.9},
        "desc": "a flush black induction hob",
    },
    {
        "id": "kitchen_tall",
        "kind": "tall_unit",
        "room": "living",
        "box": {"at": [6.85, 3.44], "size": [0.6, 0.62, 2.3], "facing": 180},
        "parts": {"fridge": "an integrated fridge behind a full-height front", "oven": "a built-in oven at eye height"},
    },
    {
        "id": "shower",
        "kind": "shower",
        "room": "bath",
        "box": {"at": [0.6, 6.6], "size": [0.9, 0.9, 2.1], "facing": 0},
        "parts": {"tray": "a flush shower tray", "glass": "a clear glass screen", "head": "a ceiling rain shower"},
    },
    {
        "id": "toilet",
        "kind": "toilet",
        "room": "bath",
        "box": {"at": [1.6, 6.775], "size": [0.38, 0.55, 0.4], "facing": S, "z": 0.0},
    },
    {
        "id": "basin",
        "kind": "basin",
        "room": "bath",
        "box": {"at": [2.5, 6.825], "size": [0.6, 0.45, 0.2], "facing": S, "z": 0.65},
    },
    {
        "id": "bathtub",
        "kind": "bathtub",
        "room": "bath",
        "box": {"at": [1.05, 4.8], "size": [1.7, 0.7, 0.55], "facing": 90},
    },
    {
        "id": "washer",
        "kind": "washer",
        "room": "bath",
        "box": {"at": [3.15, 6.75], "size": [0.6, 0.6, 0.85], "facing": S},
    },
    {
        "id": "hall_wardrobe",
        "kind": "built_in",
        "room": "hall",
        "box": {"at": [6.075, 4.75], "size": [2.15, 0.6, 2.4], "facing": 90},
        "desc": "a full-height built-in wardrobe with flat handleless fronts",
    },
]
for f in fixtures:
    f["prov"] = P
points = [
    {"id": "cl_living_sit", "kind": "ceiling_light", "at": [2.2, 2.4], "room": "living"},
    {"id": "cl_living_dine", "kind": "ceiling_light", "at": [5.4, 2.5], "room": "living"},
    {"id": "cl_hall", "kind": "ceiling_light", "at": [5.0, 5.9], "room": "hall"},
    {"id": "cl_bath", "kind": "ceiling_light", "at": [1.85, 5.75], "room": "bath"},
    {"id": "cl_bed", "kind": "ceiling_light", "at": [8.95, 5.35], "room": "bedroom"},
    {"id": "cl_bed2", "kind": "ceiling_light", "at": [8.95, 1.85], "room": "bedroom2"},
    {"id": "wl_balcony", "kind": "wall_light", "at": [4.4, -0.17], "height": 2.0, "room": "balcony"},
    {"id": "tv_living", "kind": "tv", "at": [0.17, 2.4], "height": 0.3, "room": "living"},
    {"id": "s_bed_l", "kind": "socket", "at": [7.9, 7.03], "height": 0.3, "room": "bedroom"},
    {"id": "s_bed_r", "kind": "socket", "at": [10.0, 7.03], "height": 0.3, "room": "bedroom"},
]
plan = {
    "schema": "dreams.plan/0.1",
    "storey": {"ceiling_height": H, "floor_level": 3, "slab": 0.3},
    "walls": walls,
    "openings": openings,
    "rooms": rooms,
    "fixtures": fixtures,
    "points": points,
    "unknowns": [{"field": "storey.ceiling_height", "value": H, "reason": "not on the plan; default"}],
}
site = {
    "schema": "dreams.site/0.1",
    "dwelling": "apartment",
    "storeys_above": 2,
    "north_deg": 90,
    "context": {
        "kind": "city",
        "view": "a quiet residential street with trees and four-storey brick apartment buildings across the street",
    },
    "neighbours": [{"box": {"at": [5.4, -24.0], "size": [40.0, 12.0, 14.0], "facing": 90}}],
}
style = {
    "schema": "dreams.style/0.1",
    "name": "warm-modern",
    "look": "Look: warm, calm modern interior: light oak, soft white walls, linen and wool textiles, a few black "
    "metal accents and some plants; lived-in, not a show home. Photorealistic interior photography, "
    "natural, no people, no text.",
    "daylight": "It is daytime: soft natural daylight through the windows; ceiling lights are off; floor and table "
    "lamps in view glow softly warm.",
    "palette": ["warm white", "light oak", "sand", "stone grey", "soft black", "sage green"],
    "surfaces": {
        "wall": "smooth warm-white painted walls",
        "floor": "wide-plank light oak floor, matte",
        "ceiling": "flat white plaster ceiling",
    },
    "by_kind": {
        "bathroom": {"wall": "large pale grey matte wall tiles", "floor": "dark grey matte floor tiles"},
        "balcony": {"floor": "light grey concrete tiles"},
    },
    "materials": {
        "kitchen_run": "flat light-oak fronts and a white quartz worktop",
        "tall_unit": "flat light-oak fronts",
        "door": "plain white flush doors with black handles",
        "window_frame": "slim dark grey aluminium frames",
    },
    "refs": [],
}
F = lambda id, kind, room, at, size, facing, desc, **k: {
    "id": id,
    "kind": kind,
    "room": room,
    "box": {"at": at, "size": size, "facing": facing, **({"z": k.pop("z")} if "z" in k else {})},
    "desc": desc,
    "layer": "style",
    "prov": P,
    **k,
}
items = [
    F(
        "tv_unit",
        "tv_unit",
        "living",
        [0.375, 2.4],
        [1.8, 0.45, 0.5],
        0,
        "a low light-oak media unit with a black TV on it",
    ),
    F("sofa", "sofa", "living", [3.0, 2.4], [2.2, 0.95, 0.8], 180, "a three-seat sofa in oatmeal linen with low arms"),
    F("coffee_table", "coffee_table", "living", [1.9, 2.4], [1.0, 0.6, 0.4], 0, "a low oval oak coffee table"),
    F("rug", "rug", "living", [2.0, 2.4], [2.6, 2.0, 0.01], 0, "a flat-woven wool rug in sand"),
    F(
        "floor_lamp",
        "floor_lamp",
        "living",
        [3.3, 3.75],
        [0.4, 0.4, 1.6],
        180,
        "a slim black floor lamp with a linen shade",
    ),
    F("plant", "plant", "living", [0.5, 0.55], [0.5, 0.5, 1.3], 45, "a tall leafy plant in a stone pot"),
    F("dining_table", "dining_table", "living", [5.4, 2.4], [1.6, 0.9, 0.75], 90, "a solid oak dining table"),
    F("chair_1", "dining_chair", "living", [5.0, 1.75], [0.45, 0.5, 0.8], 90, "an oak dining chair with a woven seat"),
    F("chair_2", "dining_chair", "living", [5.8, 1.75], [0.45, 0.5, 0.8], 90, "an oak dining chair with a woven seat"),
    F("chair_3", "dining_chair", "living", [4.35, 2.4], [0.45, 0.5, 0.8], 0, "an oak dining chair with a woven seat"),
    F("pendant", "pendant_lamp", "living", [5.4, 2.4], [0.45, 0.45, 0.3], 0, "a pale paper pendant lamp", z=1.75),
    F("bed", "bed", "bedroom", [8.9, 6.0], [1.6, 2.1, 0.5], -90, "a low double bed with white linen and a sand throw"),
    F(
        "bedside_l",
        "bedside_table",
        "bedroom",
        [7.8, 6.8],
        [0.45, 0.4, 0.5],
        -90,
        "a small oak bedside table with a ceramic lamp",
    ),
    F(
        "bedside_r",
        "bedside_table",
        "bedroom",
        [10.0, 6.8],
        [0.45, 0.4, 0.5],
        -90,
        "a small oak bedside table with a ceramic lamp",
    ),
    F("wardrobe", "wardrobe", "bedroom", [8.6, 3.95], [2.0, 0.6, 2.2], 90, "a white wardrobe with flat fronts"),
    F("desk", "desk", "bedroom2", [10.3, 1.8], [1.4, 0.7, 0.75], 180, "a simple oak desk"),
    F("desk_chair", "desk_chair", "bedroom2", [9.65, 1.8], [0.55, 0.55, 0.9], 0, "a black office chair"),
    F("single_bed", "bed", "bedroom2", [8.2, 1.3], [0.9, 2.0, 0.5], 90, "a single bed with a grey cover"),
    F("balcony_chair_1", "outdoor_chair", "balcony", [3.6, -0.9], [0.55, 0.55, 0.8], 0, "a black metal balcony chair"),
    F(
        "balcony_chair_2",
        "outdoor_chair",
        "balcony",
        [4.8, -0.9],
        [0.55, 0.55, 0.8],
        180,
        "a black metal balcony chair",
    ),
    F("balcony_table", "outdoor_table", "balcony", [4.2, -0.9], [0.5, 0.5, 0.45], 0, "a small round black metal table"),
]
furnish = {"schema": "dreams.furnish/0.1", "items": items}
SH = lambda id, room, at, heading, lens=20, eye=1.6, kind="interior", intent="", doors=None, pitch=0: {
    "id": id,
    "room": room,
    "at": at,
    "eye": eye,
    "heading": heading,
    "pitch": pitch,
    "lens": lens,
    "kind": kind,
    "intent": intent,
    "user_directed": False,
    **({"doors": doors} if doors else {}),
}
shots = {
    "schema": "dreams.shots/0.1",
    "resolution": [1280, 720],
    "sensor_mm": 36,
    "shots": [
        SH(
            "living_from_kitchen",
            "living",
            [6.6, 2.4],
            180,
            intent="sitting area, TV wall and windows from the dining end",
        ),
        SH("living_to_kitchen", "living", [0.9, 1.0], 20, intent="dining and kitchen from the window corner"),
        SH("hall", "hall", [6.7, 6.6], 200, 18, intent="hall from the front door: bathroom and living doors"),
        SH(
            "bath",
            "bath",
            [3.2, 5.0],
            150,
            18,
            intent="bathroom from the door: shower, toilet, basin",
            doors={"d_bath": 0},
        ),
        SH("bedroom", "bedroom", [7.6, 4.6], 40, intent="bed and window", doors={"d_bed": 0}),
        SH("bedroom2", "bedroom2", [8.6, 3.2], -50, intent="desk, single bed and window"),
        SH(
            "balcony",
            "balcony",
            [5.35, -0.85],
            170,
            eye=1.5,
            kind="outdoor",
            pitch=-18,
            intent="balcony along the facade",
        ),
    ],
}
OUT.mkdir(parents=True, exist_ok=True)
for name, obj in [("plan", plan), ("site", site), ("style", style), ("furnish", furnish), ("shots", shots)]:
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
(OUT / "brief.md").write_text(
    "A calm, warm home for a couple who both work from home sometimes. Light oak and soft whites, lots of plants, "
    "nothing flashy. The second bedroom doubles as a study with a guest bed.\n",
    encoding="utf-8",
)
print("ok")
