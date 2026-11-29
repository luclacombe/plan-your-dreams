"""The words a model uses for plan elements -> the contract's kinds (plan.schema.json, kinds.json).

A reading is free text ("glass door in the facade", "WC", "washing machine"); the contract has enums. One mapping,
shared by reader v2 and the real-drawing eval, so both read a model's words the same way.
"""

from __future__ import annotations

import re

ROOM_WORDS = [  # first match wins; order matters ("bathroom" before "room", "living_kitchen" before both)
    (("balcony", "loggia_outdoor"), "balcony"),
    (("terrace", "roof_terrace", "patio", "deck"), "terrace"),
    (("loggia",), "loggia"),
    (("garden", "yard", "green_roof", "roof", "lawn"), "garden"),
    (("living_kitchen", "kitchen_living", "living_room_kitchen", "living_dining", "open_plan"), "living_kitchen"),
    (("bath", "shower", "sauna", "wet", "washroom", "ph", "kph", "kh"), "bathroom"),
    (("toilet", "wc", "lavatory", "powder"), "toilet"),
    (("kitchen", "keuken", "keittio", "kitchenette"), "kitchen"),
    (("dining",), "dining"),
    (("living", "lounge", "sitting", "family", "olohuone", "oh"), "living"),
    (("bed", "sleep", "master", "mh", "slaap"), "bedroom"),
    (("study", "office", "work", "tyoh", "library", "den"), "study"),
    (("corridor", "hallway", "passage", "landing", "et", "kaytava"), "corridor"),
    (("hall", "entry", "entrance", "vestibule", "lobby", "foyer", "tk", "tuulikaappi"), "hall"),
    (("storage", "store", "closet", "cupboard", "wardrobe", "pantry", "walk_in", "vh", "meter", "berging"), "storage"),
    (("utility", "laundry", "technical", "plant", "boiler", "scullery", "kodinhoito", "khh"), "utility"),
]

FIXTURE_WORDS = [  # (words, kind); None = not a fixture the contract builds
    (("column", "pillar", "post"), "column"),
    (("beam",), "beam"),
    (("shaft", "duct", "riser"), "shaft"),
    (("toilet", "wc", "lavatory"), "toilet"),
    (("shower",), "shower"),
    (("basin", "washbasin", "vanity", "lavabo"), "basin"),
    (("sink",), "sink"),
    (("bath",), "bathtub"),
    (("dishwasher", "dish_washer", "vaatwasser"), "dishwasher"),
    (("washing", "washer", "washing_machine", "laundry_machine"), "washer"),
    (("dryer", "drier", "tumble"), "dryer"),
    (("fridge", "refrigerator", "freezer"), "fridge"),
    (("hob", "stove", "cooktop", "cooker", "range"), "hob"),
    (("oven",), "oven"),
    (("extractor", "hood"), "extractor"),
    (("island",), "kitchen_island"),
    (("kitchen", "worktop", "counter", "cabinet_run", "base_cabinet"), "kitchen_run"),
    (("tall_unit", "tall_cabinet", "larder"), "tall_unit"),
    (("radiator", "convector", "heater"), "radiator"),
    (("boiler", "heat_pump", "water_heater", "ventilation", "mvhr", "hrv", "heat_recovery"), "boiler"),
    (("fireplace", "stove_wood", "chimney"), "fireplace"),
    (("stair",), "stair"),
    (("built_in", "builtin", "wardrobe", "closet", "cupboard"), "built_in"),
]

# what a fixture kind counts as when an eval matches fixtures (a basin and a sink are both "sink", a dryer and a
# washer both "laundry": drawings and models name them loosely)
FIXTURE_GROUP = {
    "toilet": "toilet",
    "basin": "sink",
    "sink": "sink",
    "shower": "shower",
    "bathtub": "bathtub",
    "kitchen_run": "kitchen",
    "kitchen_island": "kitchen",
    "tall_unit": "kitchen",
    "hob": "hob",
    "oven": "hob",
    "fridge": "fridge",
    "washer": "laundry",
    "dryer": "laundry",
    "dishwasher": "dishwasher",
    "fireplace": "fireplace",
    "boiler": "technical",
    "radiator": "radiator",
}
STRUCTURE = {"column", "beam", "shaft"}


def words(text: str) -> str:
    """lower case, runs of non-letters as one underscore: 'Glass door (facade)' -> 'glass_door_facade'."""
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def _has(w: str, keys: tuple[str, ...]) -> bool:
    """a key matches a whole word, the start of a word (3+ letters: 'bed' in 'bedroom'), or anywhere when long."""
    parts = [re.sub(r"(?<=[a-z])\d+$", "", p) for p in w.split("_")]  # 'mh1' -> 'mh'
    return any(
        k in parts or (len(k) >= 3 and any(p.startswith(k) for p in parts)) or (len(k) > 4 and k in w) for k in keys
    )


def room_kind(*texts: str) -> str:
    for t in texts:
        w = words(t)
        for keys, kind in ROOM_WORDS:
            if _has(w, keys):
                return kind
    return "other"


def fixture_kind(text: str) -> str | None:
    w = words(text)
    for keys, kind in FIXTURE_WORDS:
        if _has(w, keys):
            return kind
    return None


def door_kind(text: str) -> str:
    w = words(text)
    if _has(w, ("front", "entrance", "entry", "main", "apartment")):
        return "front_door"
    if _has(w, ("glass", "glazed", "facade", "balcony", "terrace", "patio", "french")):
        return "glass_door"
    if _has(w, ("sliding", "pocket")):
        return "sliding_door"
    if _has(w, ("double", "pair")):
        return "double_door"
    if _has(w, ("opening", "passage", "archway", "doorless")):
        return "opening"
    return "door"


def wall_kind(text: str) -> str:
    w = words(text)
    if _has(w, ("railing", "balustrade", "fence")):
        return "railing"
    if _has(w, ("parapet",)):
        return "parapet"
    if _has(w, ("low", "half", "dwarf")):
        return "low"
    if _has(w, ("party", "separating", "neighbour")):
        return "party"
    if _has(w, ("facade", "curtain")):
        return "facade"
    if _has(w, ("exterior", "external", "outer", "outside")):
        return "exterior"
    return "interior"


def light_kind(text: str) -> str:
    w = words(text)
    return "wall_light" if _has(w, ("wall", "sconce", "mirror")) else "ceiling_light"
