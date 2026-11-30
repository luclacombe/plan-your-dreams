"""Ingest: find the drawing and the legend on a sheet, so the reader sees the plan at full detail.

A sale plan is usually one sheet: the floor plan, a legend, notes, a key plan and a title block. Read whole, the plan
is a small part of the image (on a typical A2 sheet about 15% of it) and the model sees it at a fraction of the
detail it can take; columns, door leaves and fixtures get lost. So the sheet is split first:

- code: the drawing is the largest cluster of thick strokes (walls) on the sheet, away from the sheet's border frame.
  Free and deterministic; it cannot tell a legend from a key plan.
- triage (role `plan_triage`, a small model, on the Claude subscription when logged in): boxes for the drawing,
  legend and title block, checked against the thick strokes (`cards.triage_check`); also the storey and a printed
  ceiling height when the title block says.

The drawing box is the code box, grown to the triage box when the triage box holds it (labels and dimension chains
around the walls); the legend and the title block come from triage. An image that is all drawing (a scan of one plan)
stays whole. The text layer is split the same way: items in the drawing go to the reader with their positions,
the rest (title block, notes, legend words) as plain text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.core.tasks import TaskFailed, run_tasks
from plan_your_dreams.plan import cards as C
from plan_your_dreams.plan import vision as V
from plan_your_dreams.plan.v2 import read as RD

Box = tuple[int, int, int, int]
SECOND = 0.3  # a cluster of thick strokes at least this share of the largest one's is another plan on the sheet
WHOLE = 0.6  # a drawing cluster covering this share of the sheet: the image is the drawing
MAX_NOTES = 200


@dataclass
class Sheet:
    drawing: Box  # page px
    method: str  # code | triage | code+triage | whole
    legend: Box | None = None
    title_block: Box | None = None
    code_box: Box | None = None
    triage: dict | None = None
    notes: list[str] = field(default_factory=list)  # text outside the drawing and the legend, title block first
    legend_text: list[str] = field(default_factory=list)

    def info(self) -> dict[str, Any]:
        return {
            "drawing": list(self.drawing),
            "method": self.method,
            "legend": list(self.legend) if self.legend else None,
            "title_block": list(self.title_block) if self.title_block else None,
            "code_box": list(self.code_box) if self.code_box else None,
            "triage_floor_level": (self.triage or {}).get("floor_level"),
            "triage_ceiling_m": (self.triage or {}).get("ceiling_height_m"),
        }


def _clip(b: Any, w: int, h: int) -> Box:
    x0, y0, x1, y1 = (round(float(v)) for v in b)
    return (max(0, min(x0, x1)), max(0, min(y0, y1)), min(w, max(x0, x1)), min(h, max(y0, y1)))


def _area(b: Box) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a: Box, b: Box) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def code_box(gray: np.ndarray) -> tuple[Box, float]:
    """(the box around the largest cluster of thick strokes, the share of the sheet it covers). Strokes that span
    most of the sheet (its border frame, title-block rules) are left out first."""
    h, w = gray.shape
    walls = V.wall_mask(V.ink_of(gray)).walls.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
    for i in range(1, n):
        _, _, bw, bh, area = stats[i]
        if (bw > 0.5 * w or bh > 0.5 * h) and area < 0.05 * bw * bh:  # a long thin rule, not a wall network
            walls[lab == i] = 0
    if not walls.any():
        return (0, 0, w, h), 1.0
    r = max(3, round(0.012 * max(h, w)))
    grown = cv2.dilate(walls, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    if n <= 1:
        return (0, 0, w, h), 1.0
    weight = np.bincount(lab[walls > 0].ravel(), minlength=n)
    weight[0] = 0
    top = int(weight.max())
    # every cluster nearly as heavy as the largest is a plan too (a house drawn floor by floor on one sheet); a key
    # plan, a legend's swatches or a logo weigh far less
    keep = [i for i in range(1, n) if weight[i] >= SECOND * top]
    x0 = min(stats[i][0] for i in keep)
    y0 = min(stats[i][1] for i in keep)
    x1 = max(stats[i][0] + stats[i][2] for i in keep)
    y1 = max(stats[i][1] + stats[i][3] for i in keep)
    pad = round(0.06 * max(x1 - x0, y1 - y0))  # labels, dimension chains and a balcony edge drawn thin around walls
    b = _clip((x0 + r - pad, y0 + r - pad, x1 - r + pad, y1 - r + pad), w, h)
    return b, _area(b) / float(w * h)


def triage(run: Run, gray: np.ndarray, work: str, prefix: str) -> dict | None:
    """the triage card's boxes in page px (drawing, legend, title_block) and its storey facts; None when it fails."""
    h, w = gray.shape
    view = C.write_view(run, gray, (0, 0, w, h), f"{work}/{prefix}sheet.png", C.MAX_SIDE["triage"])
    walls = V.wall_mask(V.ink_of(gray)).walls
    card = C.card(f"{prefix}triage", "triage", "plan_triage", view, f"{work}/{prefix}triage.json", C.TRIAGE_SCHEMA)
    try:
        [ans] = run_tasks(run, [card], check=C.triage_check(C.frame_of(walls, (0, 0, w, h))))
    except TaskFailed:
        return None
    out = dict(ans)
    for k in ("drawing", "legend", "title_block"):
        b = ans.get(k)
        if b:
            p0, p1 = view.to_page(b[0], b[1]), view.to_page(b[2], b[3])
            out[k] = _clip((*p0, *p1), w, h)
    return out


def find(
    run: Run | None, gray: np.ndarray, work: str, text_items: list[dict] | None = None, prefix: str = "",
    use_triage: bool = True,
) -> Sheet:  # fmt: skip
    """where the drawing, legend and title block are, and the text layer split between them."""
    h, w = gray.shape
    cb, share = code_box(gray)
    if share >= WHOLE:
        sheet = Sheet((0, 0, w, h), "whole", code_box=cb)
    else:
        t = triage(run, gray, work, prefix) if (use_triage and run is not None) else None
        sheet = Sheet(cb, "code", code_box=cb, triage=t)
        if t and t.get("drawing"):
            tb = t["drawing"]
            if _inter(tb, cb) >= 0.85 * _area(cb) and _area(tb) <= 3.0 * _area(cb):
                # the triage box holds the walls: take the two together (labels and dimension chains it saw)
                sheet.drawing = (min(tb[0], cb[0]), min(tb[1], cb[1]), max(tb[2], cb[2]), max(tb[3], cb[3]))
                sheet.method = "code+triage"
            sheet.legend = t.get("legend") if t.get("legend") and _inter(t["legend"], sheet.drawing) < 0.2 * _area(
                t["legend"]) else None  # fmt: skip
            sheet.title_block = t.get("title_block")
    if text_items:
        inside = lambda b, it: b is not None and b[0] <= it["x"] <= b[2] and b[1] <= it["y"] <= b[3]
        title, other = [], []
        for it in text_items:
            if inside(sheet.drawing, it):
                continue
            if inside(sheet.legend, it):
                sheet.legend_text.append(it["text"])
            elif inside(sheet.title_block, it):
                title.append(it["text"])
            else:
                other.append(it["text"])
        seen: set[str] = set()
        for t in title + other:
            if t not in seen:
                seen.add(t)
                sheet.notes.append(t)
        sheet.notes = sheet.notes[:MAX_NOTES]
    return sheet


def drawing_text(text_items: list[dict] | None, box: Box) -> list[dict] | None:
    """the text layer items inside the drawing box (page px)."""
    if not text_items:
        return text_items
    return [t for t in text_items if box[0] <= t["x"] <= box[2] and box[1] <= t["y"] <= box[3]]


def write_legend(run: Run, gray: np.ndarray, box: Box, work: str) -> str:
    """the legend cut from the sheet at full detail (run-relative path)."""
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    k = RD.native_k(crop.shape)
    if k < 1:
        crop = cv2.resize(crop, (round(crop.shape[1] * k), round(crop.shape[0] * k)), interpolation=cv2.INTER_AREA)
    rel = f"{work}/legend.png"
    p = run.path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), crop)
    return rel
