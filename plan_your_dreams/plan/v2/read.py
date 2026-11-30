"""Read: one task card (role `plan_reader`) asks a strong vision model for the whole plan as structure.

The prompt is the one the first model probe measured (generic: any architect's sale plan, not tuned to one), with a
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

# What the model sees at full detail (measured through the claude executor, 30 Nov 2026: image tokens = w*h/784 up to
# about 4800 tokens, i.e. about 3.75 MP, and at most 2576 px on the long side; anything larger is shrunk on the way).
# A drawing is cut out of its sheet and shown at the largest size that stays inside both limits, never enlarged.
MAX_SIDE = 2576
MAX_PIXELS = 3_600_000
MAX_TOKENS = 48000  # a full reading of a large flat ran to about 16k tokens in the probe

INTRO = (
    "You are reading an architect's floor plan so that an exact 3D model of the home can be built from it. A wrong "
    "wall, door or window here becomes a wrong 3D model, so report only what the drawing shows, and say what you are "
    "unsure of."
)
INPUTS_FULL = """Inputs:
- Image 1: the drawing, {W} x {H} pixels, cut from the sheet at full detail.
- Image 2: the same drawing with a light blue coordinate grid every 100 px, labelled, to help you give coordinates.
- Image 3: the sheet's legend (symbols, hatches and their meaning).
- The sheet's text layer: every text item inside the drawing with its centre in image-1 pixels (exact positions):
{TEXT}"""
INPUTS_IMAGE = """Inputs:
- Image 1: the drawing, {W} x {H} pixels.
- Image 2: the same drawing with a light blue coordinate grid every 100 px, labelled, to help you give coordinates.
- There is no legend and no text layer: read any printed text and dimensions from the image yourself."""
BODY = """Give every position in image-1 pixels, x to the right, y down. Give every element an id (w1, w2 for walls; \
d1 for doors; g1 for glazing; rl1 for railings; c1, b1, s1 for columns, beams, shafts; f1 for fixtures; rooms by \
their id). Report:
- scale: pixels per metre, and the printed dimensions you used to get it.
- walls: every wall as a centreline segment a -> b with its thickness in px and a type (exterior, interior, \
structural, shaft). Include the facade line even where it is glass. Walls meet at corners and junctions; a door sits \
in a gap in a wall. Railings, balustrades and privacy screens are not walls: list them under railings.
- doors: centre point, clear width in px (between the frame posts), the two spaces it joins (room ids, or \
"outside"), the space it swings into, kind (hinged, sliding, front door, glass door in the facade), height_m if \
printed, and hinge_at: the frame post the leaf turns on (the centre of its swing arc), with hinge_sure false when the \
arc is not clear.
- windows: every stretch of glazing (fixed or opening) as a segment a -> b along its wall, the room it belongs to, \
glazing "full_height" (glass down to the floor or a low step, as in a glass facade or a French window) or "window" \
(glass above a wall: a sill), and sill_m and head_m (heights above the floor of the bottom and top of the glass) \
when the drawing, its notes or legend give them (give only what is printed: a printed sill says nothing about the \
head). Split a facade into its panels: closed panels are not glazing; glass doors in it are doors (kind glass door), \
not windows. Several panels of one facade can be doors: judge each panel on its own. A glazed panel you list as a \
window but that shows an opening leaf, a swing or a step mark, and so could be a door to the outside, gets \
may_be_door true; a glass door you are not sure of gets "sure": false.
- rooms: id (from the label, snake_case), type, polygon (corner points in order), printed area in m2 if shown, and \
outdoor true for balconies, terraces and roofs. Include cupboards, storage and outdoor spaces. Together the indoor \
rooms should cover the whole floor inside the outer walls.
- columns, beams, shafts: each as {id, box [x0, y0, x1, y1]}; a beam also with depth_m if printed. Beams are drawn \
dashed (see the legend). A beam rests on columns or walls at both ends: look for its supports.
- lowered_ceilings: the rooms marked with a lowered ceiling, with the height if printed.
- fixtures: built-in items (toilet, basin, shower, bath, kitchen run, sink, hob, fridge, washing machine or dryer \
location, ventilation unit, radiator) as {id, kind, room, box, mount, height_m, note}: mount is "wall_hung" or \
"floor" when the drawing or legend shows it (a wall-hung toilet or basin, a unit mounted on the wall), height_m its \
mounting height from the legend, note anything printed with it (a washer with a dryer stacked on it, a heat-recovery \
unit).
- railings: balcony and terrace railings, balustrades, parapets and privacy screens as {id, a, b, kind (railing, \
privacy_screen, parapet), height_m, evidence}: the height from the text layer or notes (a note such as "railing \
1200+" means 1.2 m), evidence the text you read it from.
- light_points: ceiling or wall light points from the electrical symbols, as {kind, room, at}.
- not_building: things drawn on the sheet that are not building elements (annotation hatches, dimension lines, \
electrical wiring, furniture suggestions, labels), each as {what, where}, so it is clear you considered them.
- questions: see below."""
EXTRA = """Also report:
- storey: {floor_level, floor_level_evidence, ceiling_height_m, ceiling_evidence, door_height_m, heating, \
heating_evidence}: floor_level the storey number (ground floor 0) from the title block, sheet notes or unit number; \
ceiling_height_m and door_height_m if printed; heating is underfloor, radiators, convector_pits, mixed or unknown, \
from the legend, notes and symbols. Each *_evidence says what showed it; null when the sheet does not say.
- dimensions: the printed dimension numbers you can read, each {text, value_mm, a, b} with a and b the two points \
it measures between.
- for a light point, serves (what it lights: mirror, basin, table, ...) and height_m when the legend gives one.
- for any wall, door, window, fixture, column, beam, shaft or light point you are not sure exists, "sure": false.
- questions: only what you are unsure of AND what changes the 3D model (a question whose every answer builds the \
same thing is noise: leave it out). Never ask which one of several facade panels is the door (more than one can be): \
mark each candidate panel with may_be_door or "sure": false instead; it is asked panel by panel. Each {id, q, \
about, at, kind, options, default, why}: q in plain words a home owner understands, naming rooms and metres, \
never pixel coordinates; about the element ids it concerns; at a \
position; kind "choice" or "yes_no" (with options) or "number" (unit m); options each {answer, effect}; default the \
answer you would build if nobody answers (one of the options); why what changes in the 3D model. An effect is a \
list of edits on your reading, from these: {"op": "set", "id": <element id>, "field": <field>, "value": <value>}, \
{"op": "remove", "id": <element id>}, {"op": "add", "list": <walls|doors|windows|railings|columns|beams|shafts|\
fixtures>, "item": <element as above>}, {"op": "storey", "field": <floor_level|ceiling_height_m|door_height_m|\
heating>, "value": <value>}, {"op": "room", "id": <room id>, "field": <type|outdoor|ceiling_height_m>, "value": \
<value>}. For a number question, write "$answer" where the answer goes. An empty effect means "build as read"."""
SHAPE = """Return only JSON, no prose, in this shape:
{"scale": {"px_per_m": 0, "from": ""},
 "walls": [{"id": "w1", "a": [x, y], "b": [x, y], "thickness_px": 0, "type": ""}],
 "doors": [{"id": "d1", "at": [x, y], "width_px": 0, "between": ["", ""], "swings_into": "", "kind": "", \
"height_m": null, "hinge_at": [x, y], "hinge_sure": true}],
 "windows": [{"id": "g1", "a": [x, y], "b": [x, y], "room": "", "glazing": "window", "sill_m": null, \
"head_m": null, "may_be_door": false}],
 "rooms": [{"id": "", "type": "", "polygon": [[x, y]], "printed_area_m2": null, "outdoor": false}],
 "columns": [{"id": "c1", "box": [x0, y0, x1, y1]}], "beams": [{"id": "b1", "box": [x0, y0, x1, y1], \
"depth_m": null}], "shafts": [{"id": "s1", "box": [x0, y0, x1, y1]}],
 "lowered_ceilings": [{"room": "", "height_m": null}],
 "fixtures": [{"id": "f1", "kind": "", "room": "", "box": [x0, y0, x1, y1], "mount": null, "height_m": null, \
"note": ""}],
 "railings": [{"id": "rl1", "a": [x, y], "b": [x, y], "kind": "railing", "height_m": null, "evidence": ""}],
 "light_points": [{"kind": "", "room": "", "at": [x, y], "serves": "", "height_m": null, "sure": true}],
 "not_building": [{"what": "", "where": [x, y]}],
 "questions": [{"id": "q1", "q": "", "about": [""], "at": [x, y], "kind": "choice", "options": [{"answer": "", \
"effect": []}], "default": "", "why": ""}],
 "storey": {"floor_level": null, "floor_level_evidence": "", "ceiling_height_m": null, "ceiling_evidence": "", \
"door_height_m": null, "heating": "unknown", "heating_evidence": ""},
 "dimensions": [{"text": "", "value_mm": 0, "a": [x, y], "b": [x, y]}]}"""
NOTES = """- Other text on the sheet (title block, notes; no positions, as printed):
{NOTES}"""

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
        "railings": {"type": "array"},
    },
    "required": ["scale", "walls", "doors", "windows", "rooms"],
}


def prompt(w: int, h: int, text_items: list[dict] | None, legend: bool, notes: list[str] | None = None) -> str:
    """the read prompt; `notes` = the sheet's other text (title block, notes) as printed, without positions: the
    storey and heights are often only there."""
    if text_items is not None and legend:
        text = "\n".join(f"  {t['text']!r} at ({round(t['x'])}, {round(t['y'])})" for t in text_items)
        inputs = INPUTS_FULL.format(W=w, H=h, TEXT=text)
    else:
        inputs = INPUTS_IMAGE.format(W=w, H=h)
        if text_items:
            text = "\n".join(f"  {t['text']!r} at ({round(t['x'])}, {round(t['y'])})" for t in text_items)
            inputs += f"\n- The sheet's text layer: every text item with its centre in image-1 pixels:\n{text}"
    if notes:
        inputs += "\n" + NOTES.format(NOTES="\n".join(f"  {t!r}" for t in notes))
    return "\n\n".join([INTRO, inputs, BODY, EXTRA, SHAPE])


def prompt_sha256() -> str:
    return sha256_bytes("\n".join([INTRO, INPUTS_FULL, INPUTS_IMAGE, BODY, EXTRA, SHAPE, NOTES]).encode())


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


def native_k(shape: tuple[int, ...], max_side: int = MAX_SIDE, max_pixels: int = MAX_PIXELS) -> float:
    """the scale (<= 1) that fits an image of this (h, w) inside what the model sees without shrinking it again."""
    h, w = int(shape[0]), int(shape[1])
    return min(1.0, max_side / max(h, w, 1), (max_pixels / max(h * w, 1)) ** 0.5)


def write_inputs(run: Run, gray: np.ndarray, region: tuple[int, int, int, int], work: str) -> tuple[View, list[str]]:
    """the drawing and its grid as the model sees them (run-relative paths), and the view that maps back."""
    x0, y0, x1, y1 = region
    crop = gray[y0:y1, x0:x1]
    k = native_k(crop.shape)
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


IDS = {"walls": "w", "doors": "d", "windows": "g", "railings": "rl", "fixtures": "f", "light_points": "lp"}
STRUCT = {"columns": "c", "beams": "b", "shafts": "s"}


def normalize(ans: dict) -> dict:
    """a reading in the shape the later steps use: every element a dict with an id (the reader's, or one given here),
    columns, beams and shafts as bare boxes (their ids in `struct_ids`, a beam's depth in `beam_info`, by index)."""
    import copy

    rd = copy.deepcopy(ans)
    for key, pre in IDS.items():
        items = [x for x in rd.get(key) or [] if isinstance(x, dict)]
        used = {str(x["id"]) for x in items if x.get("id")}
        n = 0
        for x in items:
            if not x.get("id") or str(x["id"]) in ("", "None"):
                n += 1
                while f"{pre}{n}" in used:
                    n += 1
                x["id"] = f"{pre}{n}"
                used.add(x["id"])
            x["id"] = str(x["id"])
        rd[key] = items
    ids: dict[str, list[str]] = {}
    for key, pre in STRUCT.items():
        boxes, names, info = [], [], []
        for i, x in enumerate(rd.get(key) or []):
            b = x.get("box") if isinstance(x, dict) else x
            try:
                b = [float(v) for v in b[:4]]
            except (TypeError, ValueError, IndexError):
                continue
            if len(b) < 4:
                continue
            boxes.append(b)
            names.append(str(x.get("id") or f"{pre}{i + 1}") if isinstance(x, dict) else f"{pre}{i + 1}")
            info.append({"id": names[-1], "depth_m": x.get("depth_m") if isinstance(x, dict) else None})
        rd[key] = boxes
        ids[key] = names
        if key == "beams":
            rd["beam_info"] = info
    rd["struct_ids"] = ids
    return rd


def storey_fallback(rd: dict, triage: dict | None) -> dict:
    """the storey and a printed ceiling height from the triage card when the reader gave none (the title block)."""
    if not triage:
        return rd
    st = rd.setdefault("storey", {})
    if st.get("floor_level") is None and isinstance(triage.get("floor_level"), int):
        st["floor_level"] = triage["floor_level"]
        st["floor_level_evidence"] = "title block (sheet triage)"
    ch = triage.get("ceiling_height_m")
    if st.get("ceiling_height_m") is None and isinstance(ch, int | float) and 2.0 <= ch <= 4.5:
        st["ceiling_height_m"] = float(ch)
        st["ceiling_evidence"] = "printed on the sheet (sheet triage)"
    return rd
