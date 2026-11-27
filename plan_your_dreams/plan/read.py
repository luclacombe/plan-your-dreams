"""Read one page: deskew, then geometry from the raster with the text placed on it.

The text (room labels, dimensions, regions) comes from the model cards in the stage, or from a truth file in the
`plan-geometry` eval, so the geometry code can be measured on its own.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from plan_your_dreams.plan import assemble as A
from plan_your_dreams.plan import vision as V

Region = tuple[int, int, int, int]


def _move(m: np.ndarray, p: tuple[float, float]) -> tuple[float, float]:
    q = m[:, :2] @ np.array(p, float) + m[:, 2]
    return (float(q[0]), float(q[1]))


def read_page(gray: np.ndarray, region: Region, text: A.Text) -> tuple[A.Reading, np.ndarray, np.ndarray]:
    """returns the reading, the (deskewed) page it was made on and the 2x3 matrix page px -> deskewed px."""
    h, w = gray.shape
    x0, y0, x1, y1 = max(0, region[0]), max(0, region[1]), min(w, region[2]), min(h, region[3])
    ink = V.ink_of(gray)
    mask = V.wall_mask(ink, (x0, y0, x1, y1))
    walls = V.drop_small(mask.walls, 3 * mask.kernel)
    ang = A.skew_deg(walls, 2 * mask.kernel)
    m = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    if abs(ang) > 0.15:
        gray, m = V.rotate(gray, -ang)
        corners = [_move(m, p) for p in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
        x1, y1 = min(w, math.ceil(max(xs))), min(h, math.ceil(max(ys)))
        text = replace(
            text,
            rooms=[{**r, "at": _move(m, r["at"])} for r in text.rooms],
            dims=[{**d, "at": _move(m, d["at"])} for d in text.dims],
        )
    else:
        ang = 0.0
    rd = A.read_geometry(gray, (x0, y0, x1, y1), text)
    rd.deskew_deg = ang
    if ang:
        rd.plan["source"]["x_deskew_deg"] = round(ang, 3)
    return rd, gray, m


def text_from_truth(truth: dict) -> A.Text:
    """the text exactly as drawn: what a perfect reader would return."""
    t = truth["text"]
    return A.Text(
        rooms=[
            {"name": r["name"], "kind": r["kind"], "area": r.get("area"), "at": tuple(r["at_px"]), "src": "truth"}
            for r in t["rooms"]
        ],
        dims=[
            {"value_m": d["value_m"], "text": d["text"], "at": tuple(d["at_px"]), "orientation": d["orientation"]}
            for d in t["dims"]
        ],
        units=truth.get("units"),
    )


def region_from_truth(truth: dict) -> Region:
    x0, y0, x1, y1 = truth["regions"]["drawing"]
    return (round(x0), round(y0), round(x1), round(y1))
