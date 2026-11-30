"""Read: one task card (role `plan_reader`) asks a strong vision model for the whole plan as structure.

The prompt is the one the 29 Nov 2026 probe measured (generic: any architect's sale plan, not tuned to one), with a
few fields appended that later steps use (heating, ceiling height, printed dimensions with their ends, what a light
serves, which elements the model is unsure of). Inputs: the drawing, the same with a labelled coordinate grid, the
sheet's legend when there is one, and the PDF text layer when there is one (exact positions of every text item).

Positions come back in the pixels of the image the model was shown; `View.to_page` maps them to page pixels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plan_your_dreams.core.runfolder import Run, sha256_bytes

MAX_SIDE = 2000  # the model sees at most this many px on the long side (it downscales further itself)
MAX_TOKENS = 48000  # a full reading of a large flat ran to about 16k tokens in the probe

INTRO = (
    "You are reading an architect's floor plan so that an exact 3D model of the home can be built from it. A wrong "
    "wall, door or window here becomes a wrong 3D model, so report only what the drawing shows, and say what you are "
    "unsure of."
)
INPUTS_FULL = """Inputs:
- Image 1: the drawing, {W} x {H} pixels.
- Image 2: the same drawing with a light blue coordinate grid every 100 px, labelled, to help you give coordinates.
- Image 3: the sheet's legend (symbols, hatches and their meaning).
- The sheet's text layer: every text item with its centre in image-1 pixels (exact positions):
{TEXT}"""
INPUTS_IMAGE = """Inputs:
- Image 1: the drawing, {W} x {H} pixels.
- Image 2: the same drawing with a light blue coordinate grid every 100 px, labelled, to help you give coordinates.
- There is no legend and no text layer: read any printed text and dimensions from the image yourself."""
BODY = """Give every position in image-1 pixels, x to the right, y down. Report:
- scale: pixels per metre, and the printed dimensions you used to get it.
- walls: every wall as a centreline segment a -> b with its thickness in px and a type (exterior, interior, \
structural, shaft). Include the facade line even where it is glass. Walls meet at corners and junctions; a door sits \
in a gap in a wall.
- doors: centre point, clear width in px, the two spaces it joins (room ids, or "outside"), the space it swings into, \
and kind (hinged, sliding, front door, glass door in the facade).
- windows: fixed or opening glazing as a segment a -> b along its wall, and the room it belongs to.
- rooms: id (from the label, snake_case), type, polygon (corner points in order), printed area in m2 if shown, and \
outdoor true for balconies, terraces and roofs. Include cupboards, storage and outdoor spaces.
- columns, beams, shafts: each as a box [x0, y0, x1, y1]. Beams are drawn dashed (see the legend).
- lowered_ceilings: the rooms marked with a lowered ceiling, with the height if printed.
- fixtures: built-in items (toilet, basin, shower, bath, kitchen run, sink, hob, fridge, washing machine or dryer \
location, ventilation unit, radiator) as {kind, room, box}.
- light_points: ceiling or wall light points from the electrical symbols, as {kind, room, at}.
- not_building: things drawn on the sheet that are not building elements (annotation hatches, dimension lines, \
electrical wiring, furniture suggestions, labels), each as {what, where}, so it is clear you considered them.
- questions: what you are unsure of, each as one short question a person could answer by looking at the plan, with \
the position it is about."""
EXTRA = """Also report, when the drawing shows it:
- storey: {ceiling_height_m, heating, heating_evidence}: the ceiling height if printed; heating is underfloor, \
radiators, convector_pits, mixed or unknown, from the legend, notes and symbols; heating_evidence says what showed it.
- dimensions: the printed dimension numbers you can read, each {text, value_mm, a, b} with a and b the two points \
it measures between.
- for a light point, serves (what it lights: mirror, basin, table, ...) and height_m when the legend gives one.
- for any wall, door, window, fixture, column, beam or shaft you are not sure exists, "sure": false."""
SHAPE = """Return only JSON, no prose, in this shape:
{"scale": {"px_per_m": 0, "from": ""},
 "walls": [{"a": [x, y], "b": [x, y], "thickness_px": 0, "type": ""}],
 "doors": [{"at": [x, y], "width_px": 0, "between": ["", ""], "swings_into": "", "kind": ""}],
 "windows": [{"a": [x, y], "b": [x, y], "room": ""}],
 "rooms": [{"id": "", "type": "", "polygon": [[x, y]], "printed_area_m2": null, "outdoor": false}],
 "columns": [[x0, y0, x1, y1]], "beams": [[x0, y0, x1, y1]], "shafts": [[x0, y0, x1, y1]],
 "lowered_ceilings": [{"room": "", "height_m": null}],
 "fixtures": [{"kind": "", "room": "", "box": [x0, y0, x1, y1]}],
 "light_points": [{"kind": "", "room": "", "at": [x, y], "serves": "", "height_m": null}],
 "not_building": [{"what": "", "where": [x, y]}],
 "questions": [{"q": "", "at": [x, y]}],
 "storey": {"ceiling_height_m": null, "heating": "unknown", "heating_evidence": ""},
 "dimensions": [{"text": "", "value_mm": 0, "a": [x, y], "b": [x, y]}]}"""

_ARR = {"type": "array", "items": {"type": "object"}}
SCHEMA = {  # loose on purpose: the checks below and the later steps judge the content
    "type": "object",
    "properties": {
        "scale": {"type": "object"},
        "walls": _ARR,
        "doors": _ARR,
        "windows": _ARR,
        "rooms": _ARR,
        "columns": {"type": "array"},
        "beams": {"type": "array"},
        "shafts": {"type": "array"},
        "lowered_ceilings": {"type": "array"},
        "fixtures": {"type": "array"},
        "light_points": {"type": "array"},
        "not_building": {"type": "array"},
        "questions": {"type": "array"},
        "storey": {"type": "object"},
        "dimensions": {"type": "array"},
    },
    "required": ["scale", "walls", "doors", "windows", "rooms"],
}


def prompt(w: int, h: int, text_items: list[dict] | None, legend: bool) -> str:
    if text_items is not None and legend:
        text = "\n".join(f"  {t['text']!r} at ({round(t['x'])}, {round(t['y'])})" for t in text_items)
        inputs = INPUTS_FULL.format(W=w, H=h, TEXT=text)
    else:
        inputs = INPUTS_IMAGE.format(W=w, H=h)
        if text_items:
            text = "\n".join(f"  {t['text']!r} at ({round(t['x'])}, {round(t['y'])})" for t in text_items)
            inputs += f"\n- The sheet's text layer: every text item with its centre in image-1 pixels:\n{text}"
    return "\n\n".join([INTRO, inputs, BODY, EXTRA, SHAPE])


def prompt_sha256() -> str:
    return sha256_bytes("\n".join([INTRO, INPUTS_FULL, INPUTS_IMAGE, BODY, EXTRA, SHAPE]).encode())


@dataclass
class View:
    """the image the model was shown: which page px it covers and at what scale."""

    box: tuple[int, int, int, int]
    k: float  # shown px per page px

    def to_page(self, p: Any) -> tuple[float, float]:
        return (self.box[0] + float(p[0]) / self.k, self.box[1] + float(p[1]) / self.k)

    def to_view(self, p: Any) -> tuple[float, float]:
        return ((float(p[0]) - self.box[0]) * self.k, (float(p[1]) - self.box[1]) * self.k)


def grid(src: Path, dst: Path, step: int = 100) -> None:
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except OSError:
        f = ImageFont.load_default()
    for x in range(0, im.width, step):
        d.line([(x, 0), (x, im.height)], fill=(0, 170, 255, 110), width=1)
        d.text((x + 3, 2), str(x), fill=(0, 120, 220, 255), font=f)
    for y in range(0, im.height, step):
        d.line([(0, y), (im.width, y)], fill=(0, 170, 255, 110), width=1)
        d.text((2, y + 2), str(y), fill=(0, 120, 220, 255), font=f)
    im.save(dst)


def write_inputs(run: Run, gray: np.ndarray, region: tuple[int, int, int, int], work: str) -> tuple[View, list[str]]:
    """the drawing and its grid as the model sees them (run-relative paths), and the view that maps back."""
    x0, y0, x1, y1 = region
    crop = gray[y0:y1, x0:x1]
    k = min(1.0, MAX_SIDE / max(crop.shape))
    if k < 1:
        crop = cv2.resize(crop, (round(crop.shape[1] * k), round(crop.shape[0] * k)), interpolation=cv2.INTER_AREA)
    d = run.path(work, "drawing.png")
    d.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d), crop)
    grid(d, run.path(work, "drawing_grid.png"))
    return View(region, k), [f"{work}/drawing.png", f"{work}/drawing_grid.png"]


def check(size: tuple[int, int]) -> Any:
    """a reading is usable: walls and rooms present, positions on the image (a 0-1000 frame is fixed later)."""
    w, h = size

    def f(card: dict, ans: Any) -> list[str]:
        errs = []
        walls = [x for x in ans.get("walls", []) if isinstance(x, dict) and x.get("a") and x.get("b")]
        if len(walls) < 3:
            errs.append(f"only {len(walls)} walls: report every wall as a centreline a -> b")
        if not ans.get("rooms"):
            errs.append("no rooms: report every room with its polygon")
        pts = [p for x in walls for p in (x["a"], x["b"]) if isinstance(p, list) and len(p) >= 2]
        off = [p for p in pts if not (-0.05 * w <= p[0] <= 1.05 * w and -0.05 * h <= p[1] <= 1.05 * h)]
        if pts and len(off) > 0.2 * len(pts):
            errs.append(f"{len(off)} wall ends lie outside the {w} x {h} image: give positions in image-1 pixels")
        return errs

    return f


def card(cid: str, work: str, images: list[str], text: str) -> dict:
    return {
        "id": cid,
        "role": "plan_reader",
        "stage": "plan",
        "prompt": text,
        "inputs": [{"path": p, "about": "image"} for p in images],
        "output_schema": SCHEMA,
        "output": f"{work}/{cid}.json",
        "max_tokens": MAX_TOKENS,
    }


def to_page(rd: dict, view: View) -> dict:
    """a reading in the shown image's px -> page px (the register step's apply, with the view's map)."""
    from plan_your_dreams.plan.v2.register import apply

    return apply(rd, view.to_page)


def text_layer(path: Path | str, page: int = 1) -> list[dict] | None:
    """a PDF page's text runs as [{text, x, y}] (centre, in the px of `vision.load_page` for that page); None for an
    image or a PDF page without text."""
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        return None
    import pypdfium2 as pdfium

    from plan_your_dreams.plan.vision import MAX_PAGE_SIDE

    pdf = pdfium.PdfDocument(str(path))
    pg = pdf[page - 1]
    w_pt, h_pt = pg.get_size()
    k = min(300 / 72, MAX_PAGE_SIDE / max(w_pt, h_pt, 1.0))  # the same scale load_page rasterises at
    tp = pg.get_textpage()
    out = []
    for i in range(tp.count_rects()):
        left, bottom, right, top = tp.get_rect(i)
        text = tp.get_text_bounded(left, bottom, right, top).strip()
        if text:
            out.append(
                {"text": text, "x": round((left + right) / 2 * k, 1), "y": round((h_pt - (top + bottom) / 2) * k, 1)}
            )
    return out or None


def load_text_layer(path: Path | None) -> list[dict] | None:
    if path is None or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))
