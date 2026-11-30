"""Approximate clay colours from the words of the style: the prototype found that the blockout colour steers the
painted material, so 'light oak' must look like oak and a stone floor like stone. A small word table, not a
colour model: the first colour word is the main colour, the second (if any) the accent, and 'light' / 'dark' /
'pale' / 'warm' just before a colour word adjust it."""

from __future__ import annotations

import re

RGB = tuple[float, float, float]

WORDS: dict[str, RGB] = {
    "oak": (0.62, 0.46, 0.29),
    "wood": (0.55, 0.40, 0.26),
    "wooden": (0.55, 0.40, 0.26),
    "timber": (0.55, 0.40, 0.26),
    "parquet": (0.55, 0.40, 0.26),
    "pine": (0.72, 0.58, 0.38),
    "ash": (0.72, 0.62, 0.48),
    "walnut": (0.33, 0.21, 0.13),
    "teak": (0.50, 0.33, 0.18),
    "mahogany": (0.30, 0.13, 0.09),
    "bamboo": (0.70, 0.60, 0.35),
    "white": (0.90, 0.89, 0.86),
    "plaster": (0.88, 0.86, 0.82),
    "ivory": (0.90, 0.87, 0.78),
    "cream": (0.88, 0.83, 0.70),
    "beige": (0.78, 0.71, 0.58),
    "greige": (0.68, 0.64, 0.58),
    "oatmeal": (0.78, 0.72, 0.60),
    "linen": (0.78, 0.73, 0.63),
    "sand": (0.76, 0.68, 0.52),
    "taupe": (0.55, 0.49, 0.43),
    "grey": (0.50, 0.50, 0.50),
    "gray": (0.50, 0.50, 0.50),
    "concrete": (0.56, 0.56, 0.54),
    "stone": (0.64, 0.62, 0.58),
    "limestone": (0.74, 0.70, 0.62),
    "marble": (0.86, 0.85, 0.83),
    "quartz": (0.88, 0.88, 0.86),
    "terrazzo": (0.72, 0.70, 0.66),
    "slate": (0.32, 0.34, 0.36),
    "black": (0.06, 0.06, 0.07),
    "charcoal": (0.16, 0.16, 0.17),
    "anthracite": (0.18, 0.19, 0.20),
    "steel": (0.45, 0.46, 0.48),
    "aluminium": (0.55, 0.56, 0.58),
    "aluminum": (0.55, 0.56, 0.58),
    "chrome": (0.70, 0.71, 0.73),
    "brass": (0.72, 0.58, 0.28),
    "gold": (0.78, 0.62, 0.25),
    "copper": (0.70, 0.40, 0.27),
    "sage": (0.55, 0.62, 0.50),
    "green": (0.30, 0.48, 0.28),
    "olive": (0.45, 0.46, 0.25),
    "succulent": (0.46, 0.52, 0.32),  # a green roof: muted green with a hint of red-brown
    "lawn": (0.34, 0.50, 0.26),
    "grass": (0.34, 0.50, 0.26),
    "blue": (0.28, 0.42, 0.62),
    "navy": (0.10, 0.15, 0.32),
    "teal": (0.15, 0.45, 0.46),
    "red": (0.62, 0.15, 0.13),
    "terracotta": (0.74, 0.40, 0.28),
    "rust": (0.60, 0.30, 0.15),
    "pink": (0.84, 0.62, 0.62),
    "yellow": (0.85, 0.72, 0.28),
    "brown": (0.38, 0.26, 0.17),
    "tan": (0.65, 0.50, 0.35),
    "leather": (0.42, 0.27, 0.17),
    "brick": (0.58, 0.34, 0.27),
    "ceramic": (0.88, 0.88, 0.86),
    "paper": (0.90, 0.88, 0.80),
    "wool": (0.80, 0.76, 0.68),
}
LIGHTER = {"light", "pale", "soft", "bright", "pastel"}
DARKER = {"dark", "deep", "dusky"}

# when the style and the item's own description say nothing: a plausible colour for the kind
DEFAULT_BY_KIND: dict[str, RGB] = {
    "wall": WORDS["plaster"],
    "floor": WORDS["oak"],
    "ceiling": (0.93, 0.93, 0.91),
    "door": WORDS["white"],
    "door_frame": WORDS["white"],
    "window_frame": (0.22, 0.23, 0.25),
    "railing": WORDS["charcoal"],
    "ground": (0.36, 0.36, 0.38),
    "slab": (0.58, 0.58, 0.56),
    "building": (0.72, 0.68, 0.62),
    "neighbour": WORDS["brick"],
    "sofa": WORDS["oatmeal"],
    "armchair": WORDS["oatmeal"],
    "bed": WORDS["white"],
    "rug": WORDS["sand"],
    "plant": WORDS["green"],
    "tv_unit": WORDS["oak"],
    "kitchen_run": WORDS["oak"],
    "kitchen_island": WORDS["oak"],
    "tall_unit": WORDS["oak"],
    "built_in": WORDS["white"],
    "wardrobe": WORDS["white"],
    "shower": WORDS["white"],
    "bathtub": WORDS["white"],
    "toilet": WORDS["white"],
    "basin": WORDS["white"],
    "sink": WORDS["steel"],
    "hob": WORDS["black"],
    "oven": WORDS["steel"],
    "fridge": WORDS["steel"],
    "dishwasher": WORDS["white"],
    "washer": WORDS["white"],
    "dryer": WORDS["white"],
    "boiler": WORDS["white"],
    "radiator": WORDS["white"],
    "extractor": WORDS["steel"],
    "column": WORDS["concrete"],
    "beam": WORDS["concrete"],
    "shaft": WORDS["white"],
    "stair": WORDS["concrete"],
    "fireplace": WORDS["stone"],
}
FALLBACK: RGB = (0.66, 0.62, 0.56)


def _mix(a: RGB, b: RGB, t: float) -> RGB:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def parse(text: str | None) -> list[RGB]:
    """the colours a text names, in order of appearance (modifiers applied)."""
    if not text:
        return []
    toks = re.findall(r"[a-z]+", text.lower())
    out: list[RGB] = []
    for i, t in enumerate(toks):
        if t not in WORDS:
            continue
        c = WORDS[t]
        for m in toks[max(0, i - 2) : i]:
            if m in LIGHTER:
                c = _mix(c, (1, 1, 1), 0.35)
            elif m in DARKER:
                c = _mix(c, (0, 0, 0), 0.45)
            elif m == "warm":
                c = (min(1.0, c[0] * 1.04), c[1], c[2] * 0.93)
        out.append(c)
    return out


def main_and_accent(*texts: str | None, kind: str | None = None) -> tuple[RGB, RGB | None]:
    """the first text that names a colour gives main (and accent when it names two); else the kind's default."""
    for t in texts:
        found = parse(t)
        if found:
            return found[0], (found[1] if len(found) > 1 else None)
    return DEFAULT_BY_KIND.get(kind or "", FALLBACK), None


def shade(c: RGB, k: float) -> RGB:
    """k < 1 darker, k > 1 lighter."""
    return _mix(c, (0, 0, 0), 1 - k) if k <= 1 else _mix(c, (1, 1, 1), min(1.0, k - 1))
