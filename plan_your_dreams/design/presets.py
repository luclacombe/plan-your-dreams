"""Named style presets, written for this project. A preset is a complete style.json (minus the schema tag): a plan
with no brief still gets finished, consistent rooms. A brief adjusts the preset through one `designer` task card.

`materials` is keyed by object kind (kinds.json) plus door, window_frame and railing; the layout uses it to write
each furniture item's `desc`, and the builder and render stages use it for fixtures and openings.
"""

from __future__ import annotations

import copy
import re
from typing import Any

DEFAULT = "warm-modern"

_DAYLIGHT = (
    "It is daytime: soft natural daylight through the windows; ceiling lights are off; floor and table lamps in view "
    "glow softly warm."
)

PRESETS: dict[str, dict[str, Any]] = {
    "warm-modern": {
        "name": "warm-modern",
        "look": (
            "Look: warm, calm modern interior: light oak, soft white walls, linen and wool textiles, a few black metal "
            "accents and some plants; lived-in, not a show home. Photorealistic interior photography, natural, no "
            "people, no text."
        ),
        "daylight": _DAYLIGHT,
        "palette": ["warm white", "light oak", "sand", "stone grey", "soft black", "sage green"],
        "surfaces": {
            "wall": "smooth warm-white painted walls",
            "floor": "wide-plank light oak floor, matte",
            "ceiling": "flat white plaster ceiling",
        },
        "by_kind": {
            "bathroom": {"wall": "large pale grey matte wall tiles", "floor": "dark grey matte floor tiles"},
            "toilet": {"wall": "large pale grey matte wall tiles", "floor": "dark grey matte floor tiles"},
            "balcony": {"floor": "light grey concrete tiles"},
            "terrace": {"floor": "light grey concrete tiles"},
            "loggia": {"floor": "light grey concrete tiles"},
            "garden": {"floor": "short green lawn with low planting"},
        },
        "materials": {
            "kitchen_run": "flat light-oak fronts and a white quartz worktop",
            "kitchen_island": "flat light-oak fronts and a white quartz worktop",
            "tall_unit": "flat light-oak fronts",
            "sofa": "oatmeal linen upholstery with low arms",
            "armchair": "boucle in warm cream with slim oak legs",
            "bed": "white linen bedding and a sand throw, oak frame",
            "bedside_table": "light oak with one drawer",
            "wardrobe": "flat white fronts, handleless",
            "tv_unit": "low light-oak media unit",
            "coffee_table": "low oval light oak",
            "dining_table": "solid light oak",
            "dining_chair": "light oak with a woven seat",
            "desk": "light oak top on slim black legs",
            "desk_chair": "black fabric task chair",
            "bookshelf": "light oak open shelves",
            "sideboard": "light oak with flat fronts",
            "rug": "flat-woven wool in sand",
            "plant": "leafy plant in a stone pot",
            "floor_lamp": "slim black stem with a linen shade",
            "pendant_lamp": "pale paper shade",
            "outdoor_chair": "black powder-coated metal",
            "outdoor_table": "small round black metal",
            "planter": "grey stone pot with green plants",
            "bench": "light oak with a linen cushion",
            "mirror": "round mirror in a thin black frame",
            "door": "plain white flush doors with black handles",
            "window_frame": "slim dark grey aluminium frames",
        },
        "refs": [],
    },
    "scandinavian": {
        "name": "scandinavian",
        "look": (
            "Look: bright Scandinavian interior: white walls, pale birch and ash, wool and cotton in soft greys and "
            "muted blue, simple shapes, a few green plants; airy and uncluttered. Photorealistic interior "
            "photography, natural, no people, no text."
        ),
        "daylight": _DAYLIGHT,
        "palette": ["white", "pale birch", "light grey", "muted blue", "charcoal", "pine green"],
        "surfaces": {
            "wall": "smooth white painted walls",
            "floor": "pale whitewashed oak herringbone floor, matte",
            "ceiling": "flat white ceiling",
        },
        "by_kind": {
            "bathroom": {"wall": "white glossy metro tiles", "floor": "light grey small hexagon floor tiles"},
            "toilet": {"wall": "white glossy metro tiles", "floor": "light grey small hexagon floor tiles"},
            "balcony": {"floor": "pale wooden decking"},
            "terrace": {"floor": "pale wooden decking"},
            "loggia": {"floor": "pale wooden decking"},
            "garden": {"floor": "short green lawn with low planting"},
        },
        "materials": {
            "kitchen_run": "white flat fronts and a pale birch worktop",
            "kitchen_island": "white flat fronts and a pale birch worktop",
            "tall_unit": "white flat fronts",
            "sofa": "light grey wool upholstery on slim birch legs",
            "armchair": "pale grey wool with birch legs",
            "bed": "white cotton bedding with a muted blue blanket, birch frame",
            "bedside_table": "pale birch with one drawer",
            "wardrobe": "white flat fronts, handleless",
            "tv_unit": "low white media unit on birch legs",
            "coffee_table": "round pale birch",
            "dining_table": "pale birch",
            "dining_chair": "pale birch with a curved back",
            "desk": "white top on birch legs",
            "desk_chair": "light grey fabric chair",
            "bookshelf": "white open shelving",
            "sideboard": "white with birch legs",
            "rug": "flat-woven wool in light grey",
            "plant": "green plant in a white ceramic pot",
            "floor_lamp": "white metal with an opal shade",
            "pendant_lamp": "white globe shade",
            "outdoor_chair": "pale grey painted metal",
            "outdoor_table": "small round pale grey metal",
            "planter": "white ceramic pot with herbs",
            "bench": "pale birch with a grey cushion",
            "mirror": "round mirror with a thin birch frame",
            "door": "plain white flush doors with brushed steel handles",
            "window_frame": "slim white frames",
        },
        "refs": [],
    },
    "industrial": {
        "name": "industrial",
        "look": (
            "Look: urban industrial loft interior: raw concrete and brick, black steel, worn leather, dark timber and "
            "warm filament lighting; a few plants; lived-in and moody but readable. Photorealistic interior "
            "photography, natural, no people, no text."
        ),
        "daylight": (
            "It is daytime: cool natural daylight through the windows; ceiling lights are off; floor and table lamps "
            "in view glow warm."
        ),
        "palette": ["concrete grey", "brick red", "black steel", "cognac leather", "dark walnut", "warm bulb"],
        "surfaces": {
            "wall": "exposed pale-grey concrete walls with a few painted brick sections",
            "floor": "polished concrete floor",
            "ceiling": "raw concrete ceiling",
        },
        "by_kind": {
            "bedroom": {"wall": "smooth charcoal painted walls", "floor": "dark walnut plank floor"},
            "bathroom": {"wall": "dark grey zellige-style wall tiles", "floor": "black matte floor tiles"},
            "toilet": {"wall": "dark grey zellige-style wall tiles", "floor": "black matte floor tiles"},
            "balcony": {"floor": "dark grey concrete tiles"},
            "terrace": {"floor": "dark grey concrete tiles"},
            "loggia": {"floor": "dark grey concrete tiles"},
            "garden": {"floor": "short green lawn with low planting"},
        },
        "materials": {
            "kitchen_run": "matte black fronts and a stainless steel worktop",
            "kitchen_island": "matte black fronts and a dark timber top",
            "tall_unit": "matte black fronts",
            "sofa": "cognac leather with a worn finish",
            "armchair": "dark grey fabric on black steel legs",
            "bed": "dark grey linen bedding, black steel frame",
            "bedside_table": "black steel with a dark timber top",
            "wardrobe": "black steel frame with reeded glass",
            "tv_unit": "low black steel and dark timber unit",
            "coffee_table": "dark timber top on black steel legs",
            "dining_table": "thick dark walnut on black steel legs",
            "dining_chair": "black steel with a leather seat",
            "desk": "dark timber top on black steel legs",
            "desk_chair": "black leather chair",
            "bookshelf": "black steel and dark timber shelving",
            "sideboard": "dark timber with black steel legs",
            "rug": "worn kilim in faded reds and greys",
            "plant": "large leafy plant in a black metal pot",
            "floor_lamp": "black steel tripod with an exposed filament bulb",
            "pendant_lamp": "black steel dome shade",
            "outdoor_chair": "black steel mesh",
            "outdoor_table": "small round black steel",
            "planter": "black steel trough with grasses",
            "bench": "dark timber on black steel legs",
            "mirror": "large mirror in a thin black steel frame",
            "door": "black steel-framed doors with reeded glass panels",
            "window_frame": "thin black steel frames",
        },
        "refs": [],
    },
}


def names() -> list[str]:
    return sorted(PRESETS)


def preset(name: str) -> dict[str, Any]:
    return copy.deepcopy(PRESETS[name])


STYLE_LINE = re.compile(r"^\s*style\s*:\s*([\w -]+?)\s*$", re.IGNORECASE | re.MULTILINE)


def style_name(brief: str) -> str | None:
    """the `style: NAME` line `dreams design --style` writes into the brief, normalised, or None."""
    m = STYLE_LINE.search(brief)
    return m.group(1).strip().lower().replace(" ", "-").replace("_", "-") if m else None


def brief_text(brief: str) -> str:
    """the brief without its `style:` line: what a person actually asked for."""
    return STYLE_LINE.sub("", brief).strip()


def set_style_line(brief: str, name: str) -> str:
    """the brief with its `style:` line set to `name` (added at the top when there is none)."""
    line = f"style: {name}"
    if STYLE_LINE.search(brief):
        return STYLE_LINE.sub(line, brief, count=1)
    return f"{line}\n\n{brief}" if brief.strip() else f"{line}\n"
