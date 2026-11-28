"""The model's part of plan reading: three task cards, each with a check written in code.

- triage (role plan_triage): where on the sheet the drawing, legend, title block, scale bar and north arrow are;
  units, language, level. Checked: boxes inside the page, and the drawing box must hold the sheet's thick strokes
  (code measures where the walls are, so a box that cuts the plan is sent back with where it cut).
- text (role plan_reader): room labels and dimension values with their positions. Checked: every position is on
  ink (a label where nothing is printed was invented), and each dimension's metres agree with its printed text.
- symbols (role plan_reader): fixtures and points (lights, sockets) with boxes. Checked: boxes inside the image
  and on ink.

Positions are in a 0-1000 frame of the image the model saw (resolution independent); code turns them into page
pixels and then metres. The model never places geometry the raster cannot confirm.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from plan_your_dreams import spec
from plan_your_dreams.core.runfolder import Run, sha256_bytes

ROOM_KINDS = spec.schema("plan")["properties"]["rooms"]["items"]["properties"]["kind"]["enum"]
FIXTURE_KINDS = spec.schema("plan")["properties"]["fixtures"]["items"]["properties"]["kind"]["enum"]
POINT_KINDS = spec.schema("plan")["properties"]["points"]["items"]["properties"]["kind"]["enum"]
MAX_SIDE = {"triage": 1400, "text": 2000, "symbols": 2000}

BOX = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
NBOX = {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 4, "maxItems": 4}


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TRIAGE_SCHEMA = _obj(
    {
        "drawing": BOX,
        "legend": NBOX,
        "title_block": NBOX,
        "scale_bar": NBOX,
        "north_arrow": NBOX,
        "units": {"enum": ["mm", "cm", "m", "unknown"]},
        "language": {"type": "string"},
        "scale_text": {"type": ["string", "null"]},
        "floor_level": {"type": ["integer", "null"]},
        "ceiling_height_m": {"type": ["number", "null"]},
        "plans_on_sheet": {"type": "integer"},
    }
)
TEXT_SCHEMA = _obj(
    {
        "rooms": {
            "type": "array",
            "items": _obj(
                {
                    "name": {"type": "string"},
                    "kind": {"enum": ROOM_KINDS},
                    "area_m2": {"type": ["number", "null"]},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                }
            ),
        },
        "dimensions": {
            "type": "array",
            "items": _obj(
                {
                    "text": {"type": "string"},
                    "metres": {"type": "number"},
                    "orientation": {"enum": ["horizontal", "vertical"]},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                }
            ),
        },
    }
)
SYMBOLS_SCHEMA = _obj(
    {
        "fixtures": {
            "type": "array",
            "items": _obj({"kind": {"enum": FIXTURE_KINDS}, "box": BOX, "note": {"type": "string"}}),
        },
        "points": {
            "type": "array",
            "items": _obj({"kind": {"enum": POINT_KINDS}, "x": {"type": "number"}, "y": {"type": "number"}}),
        },
    }
)

FRAME = (
    "Coordinates: the image is a 1000 x 1000 frame whatever its pixel size; x from 0 (left edge) to 1000 (right "
    "edge), y from 0 (top edge) to 1000 (bottom edge). Boxes are [x0, y0, x1, y1]."
)
PROMPTS = {
    "triage": (
        "This is one sheet of an architectural drawing set. Find where things are on it.\n"
        "- drawing: the box around the floor plan itself (all its walls, the rooms' labels and its dimension "
        "chains), not the legend, notes or title block. If there are several plans, the largest floor plan.\n"
        "- legend, title_block, scale_bar, north_arrow: their boxes, or null when the sheet has none.\n"
        "- units: the unit of the dimension numbers (mm when they read like 3600, cm like 360, m like 3.60), or "
        "unknown when there are none.\n"
        "- language: the language of the room names (an ISO code such as en or nl).\n"
        "- scale_text: the drawing scale as printed (such as 1:100), or null.\n"
        "- floor_level: the storey number if the title block states it (ground floor = 0), else null.\n"
        "- ceiling_height_m: a ceiling or storey height printed on the sheet, in metres, else null.\n"
        "- plans_on_sheet: how many separate floor plans the sheet shows.\n" + FRAME
    ),
    "text": (
        "This is a floor plan (or part of one). Read its printed text; do not guess anything that is not printed.\n"
        "- rooms: every room or space label. name as printed; kind: the closest room kind (living_kitchen for a "
        "combined living room and kitchen; hall for an entrance hall; toilet for a separate WC); area_m2: the "
        "floor area printed with it (decimal comma means a decimal point), or null; x, y: the centre of the room "
        "name's text.\n"
        "- dimensions: every dimension value along the dimension chains and inside the plan. text exactly as "
        "printed; metres: its value in metres (3600 in mm = 3.6, 360 in cm = 3.6); orientation: horizontal if "
        "the dimension measures a length along x (left-right), vertical if along y; x, y: the centre of the "
        "number.\n"
        "Leave out the legend, title block, notes, door and window codes, levels and heights.\n" + FRAME
    ),
    "symbols": (
        "This is a floor plan. List the built-in fixtures and the electrical points drawn as symbols.\n"
        "- fixtures: kitchen runs (worktop with base units), sinks, hobs, ovens, fridges, tall units, "
        "dishwashers, toilets, basins, showers, bathtubs, washing machines, dryers, boilers, radiators, "
        "built-in wardrobes, shafts, columns and stairs. box: the symbol's outline; note: anything printed "
        "with it.\n"
        "- points: ceiling lights, wall lights, sockets, switches, data and TV points, thermostats, at the "
        "centre of their symbol.\n"
        "Only symbols that are drawn; skip furniture that is not built in (beds, sofas, tables). If the sheet has a "
        "legend, use it to tell symbols apart. List at most 40 fixtures and 60 points: if there are more, the "
        "clearest ones. Round x and y to whole numbers.\n" + FRAME
    ),
}


def prompt_hashes() -> dict[str, str]:
    return {f"plan_{k}": sha256_bytes(v.encode()) for k, v in PROMPTS.items()}


@dataclass
class View:
    """an image a card was asked about: where it sits on the page and how 0-1000 maps back to page px."""

    path: str  # run-relative
    box: tuple[int, int, int, int]  # page px the image covers

    def to_page(self, x: float, y: float) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x / 1000 * (x1 - x0), y0 + y / 1000 * (y1 - y0))

    def to_frame(self, px: float, py: float) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return ((px - x0) / (x1 - x0) * 1000, (py - y0) / (y1 - y0) * 1000)


def write_view(run: Run, gray: np.ndarray, box: tuple[int, int, int, int], rel: str, max_side: int) -> View:
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    k = min(1.0, max_side / max(crop.shape))
    if k < 1:
        crop = cv2.resize(crop, (round(crop.shape[1] * k), round(crop.shape[0] * k)), interpolation=cv2.INTER_AREA)
    p = run.path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), crop)
    return View(rel, box)


# longest reply per card kind, in tokens: about twice the largest normal reply measured on the dev and held-out
# sets (triage 1056, text 1532, symbols about 1850); one symbols reply ran away to 8000 before this cap.
MAX_TOKENS = {"triage": 2000, "text": 3000, "symbols": 4000}


def card(cid: str, kind: str, role: str, view: View, out: str, schema: dict) -> dict:
    return {
        "id": cid,
        "role": role,
        "stage": "plan",
        "prompt": PROMPTS[kind],
        "inputs": [{"path": view.path, "about": "the image to read"}],
        "output_schema": schema,
        "output": out,
        "max_tokens": MAX_TOKENS[kind],
    }


# ---- checks --------------------------------------------------------------------------------------------------------
def _box_errors(name: str, b: list[float] | None) -> list[str]:
    if b is None:
        return []
    x0, y0, x1, y1 = b
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        return [f"{name}: box {b} must satisfy 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000"]
    return []


def triage_check(walls_frame: np.ndarray) -> Any:
    """walls_frame: bool image of the thick strokes, resized to 1000 x 1000 frame coordinates. A real sheet has
    thick strokes outside the plan too (the sheet frame, a legend's filled swatches, logos), so the check is that
    the boxes together explain the thick strokes: what lies in no box and off the sheet's border must be little."""

    def check(_card: dict, a: dict) -> list[str]:
        errs = []
        for k in ("drawing", "legend", "title_block", "scale_bar", "north_arrow"):
            errs += _box_errors(k, a[k])
        if errs:
            return errs
        x0, y0, x1, y1 = (round(v) for v in a["drawing"])
        if (x1 - x0) * (y1 - y0) < 0.03 * 1000 * 1000:
            return ["drawing: the box is too small to hold a floor plan"]
        free = walls_frame.copy()
        free[:25, :] = free[-25:, :] = False  # the sheet's border frame
        free[:, :25] = free[:, -25:] = False
        total = int(free.sum())
        for k in ("drawing", "legend", "title_block", "scale_bar", "north_arrow"):
            if a[k]:
                bx0, by0, bx1, by1 = (round(v) for v in a[k])
                free[by0:by1, bx0:bx1] = False
        if total and free.sum() > 0.2 * total:
            ys, xs = np.nonzero(free)
            errs.append(
                f"drawing: {free.sum() / total:.0%} of the sheet's thick wall strokes are in none of your boxes "
                f"(they lie within x {int(xs.min())}-{int(xs.max())}, y {int(ys.min())}-{int(ys.max())}); the "
                "drawing box must hold the whole floor plan"
            )
        return errs

    return check


def _on_ink(ink: np.ndarray, x: float, y: float, r: int) -> bool:
    """is there ink within r frame units of (x, y)? ink is in frame coordinates (1000 x 1000)."""
    xi, yi = round(x), round(y)
    return bool(ink[max(0, yi - r) : yi + r + 1, max(0, xi - r) : xi + r + 1].any())


def _number(text: str) -> float | None:
    m = re.search(r"\d+(?:[.,]\d+)?", text.replace(" ", ""))
    return float(m.group(0).replace(",", ".")) if m else None


def text_check(ink_frames: dict[str, np.ndarray]) -> Any:
    """ink_frames: card id -> bool ink of the card's image in frame coordinates."""

    def check(c: dict, a: dict) -> list[str]:
        ink = ink_frames[c["id"]]
        errs = []
        for r in a["rooms"]:
            if not (0 <= r["x"] <= 1000 and 0 <= r["y"] <= 1000):
                errs.append(f"room label '{r['name']}': position ({r['x']}, {r['y']}) is outside the image")
            elif not _on_ink(ink, r["x"], r["y"], 14):
                errs.append(f"room label '{r['name']}': nothing is printed at ({r['x']:.0f}, {r['y']:.0f})")
            if r["area_m2"] is not None and not 0.3 <= r["area_m2"] <= 500:
                errs.append(f"room label '{r['name']}': area {r['area_m2']} m2 is not a room's area")
        for d in a["dimensions"]:
            if not (0 <= d["x"] <= 1000 and 0 <= d["y"] <= 1000):
                errs.append(f"dimension '{d['text']}': position is outside the image")
            elif not _on_ink(ink, d["x"], d["y"], 12):
                errs.append(f"dimension '{d['text']}': nothing is printed at ({d['x']:.0f}, {d['y']:.0f})")
            n = _number(d["text"])
            if n is None:
                errs.append(f"dimension '{d['text']}': has no number in it")
            elif not any(abs(d["metres"] - n * f) <= 0.01 * max(n * f, 0.01) for f in (0.001, 0.01, 1.0)):
                errs.append(f"dimension '{d['text']}': {d['metres']} m does not match the printed number")
        return errs

    return check


def symbols_check(ink_frames: dict[str, np.ndarray]) -> Any:
    def check(c: dict, a: dict) -> list[str]:
        ink = ink_frames[c["id"]]
        errs = []
        for f in a["fixtures"]:
            errs += _box_errors(f"fixture {f['kind']}", f["box"])
            if not errs:
                x0, y0, x1, y1 = (round(v) for v in f["box"])
                if not ink[y0 : y1 + 1, x0 : x1 + 1].any():
                    errs.append(f"fixture {f['kind']} at {f['box']}: nothing is drawn there")
        for p in a["points"]:
            if not (0 <= p["x"] <= 1000 and 0 <= p["y"] <= 1000):
                errs.append(f"point {p['kind']}: position is outside the image")
        return errs[:12]

    return check


def frame_of(mask: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """a page-px bool mask cut to box and resized to the 1000 x 1000 frame (any pixel set stays set)."""
    x0, y0, x1, y1 = box
    crop = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    k = max(1, round(max(crop.shape) / 1000))
    if k > 1:
        crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
    return cv2.resize(crop, (1001, 1001), interpolation=cv2.INTER_AREA) > 0
