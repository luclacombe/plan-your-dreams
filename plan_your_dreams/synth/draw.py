"""Draw a plan sheet from a PlanSpec, with the ground truth needed to score a reading of it.

A sheet is drawn the way architects draw: walls as solid, grey or hatched poché cut by openings, door leaves with
their swing arcs, windows as thin lines across the gap, room names with printed areas, dimension chains, fixture
symbols, and around the drawing a title block, a legend, a north arrow and a scale bar. Styles change those
conventions; perturbations (rotation, scan noise, JPEG, low resolution, clutter text) damage the result.

The truth file records the exact metre -> pixel transform of the final image and the text as drawn (room labels,
dimension values, where they are), so the geometry code can be measured without a model (`plan-geometry` eval) and
the whole reading with one (`plan-reading`).
"""

from __future__ import annotations

import io
import itertools
import math
import random
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polylabel, unary_union

from plan_your_dreams.core import geom
from plan_your_dreams.synth.layout import wall_shapes

TRUTH_SCHEMA = "dreams-synth.truth/0.1"  # not a pipeline contract: an eval dataset file


@dataclass(frozen=True)
class Style:
    name: str
    px_per_m: float = 80.0  # a 300 dpi scan of a 1:100 drawing is about 118 px/m; office scans are coarser
    walls: str = "solid"  # solid | grey | hatched
    line: int = 1  # thin line weight (px)
    font: str = "simplex"  # simplex | complex | triplex | sans (Pillow's built-in)
    text_m: float = 0.22  # room label height (m)
    lang: str = "en"  # en | nl
    dims: str = "mm"  # mm | m | cm | none
    legend: bool = True
    title: bool = True
    scale_bar: bool = True
    north: bool = True
    symbols: bool = True
    areas: bool = True


STYLES = {
    s.name: s
    for s in (
        Style("solid"),
        Style("hatched", px_per_m=90, walls="hatched", font="complex", dims="m", legend=False, symbols=True),
        Style("grey", px_per_m=75, walls="grey", font="sans", lang="nl", dims="none", north=False, line=2),
        Style("bold", px_per_m=85, walls="solid", line=2, font="triplex", dims="cm", title=True, scale_bar=False),
    )
}


@dataclass(frozen=True)
class Perturb:
    name: str
    rotate_deg: float = 0.0
    noise: float = 0.0  # gaussian sigma in grey levels
    specks: int = 0
    blur: float = 0.0
    jpeg: int = 0  # quality; 0 = PNG
    scale: float = 1.0  # resample the finished sheet (low resolution)
    clutter: int = 0  # extra stray text items


PERTURBS = {
    p.name: p
    for p in (
        Perturb("none"),
        Perturb("rotate", rotate_deg=1.2),
        Perturb("scan", noise=10, specks=400, blur=0.6, jpeg=45),
        Perturb("lowres", scale=0.55, jpeg=70),
        Perturb("clutter", clutter=14),
    )
}

NL = {
    "living": "Woonkamer",
    "kitchen": "Keuken",
    "living_kitchen": "Woonkamer/keuken",
    "dining": "Eetkamer",
    "bedroom": "Slaapkamer",
    "bathroom": "Badkamer",
    "toilet": "Toilet",
    "hall": "Hal",
    "corridor": "Gang",
    "storage": "Berging",
    "utility": "Bijkeuken",
    "study": "Werkkamer",
    "balcony": "Balkon",
    "terrace": "Terras",
    "loggia": "Loggia",
    "garden": "Tuin",
    "other": "Ruimte",
}
CLUTTER = [
    "see detail 3",
    "+P 2",
    "verify on site",
    "MV",
    "Ø125",
    "existing",
    "rev B",
    "PB",
    "h=1050",
    "CO2",
    "~",
    "TBC",
]
HERSHEY = {
    "simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "complex": cv2.FONT_HERSHEY_COMPLEX,
    "triplex": cv2.FONT_HERSHEY_TRIPLEX,
}


@dataclass
class Canvas:
    img: np.ndarray
    s: float  # px per metre
    ox: float
    oy: float
    style: Style
    text: dict[str, list[dict]] = field(default_factory=lambda: {"rooms": [], "dims": [], "other": []})
    regions: dict[str, list[float]] = field(default_factory=dict)

    def px(self, p: Any) -> tuple[float, float]:
        return (self.ox + p[0] * self.s, self.oy - p[1] * self.s)

    def ipx(self, p: Any) -> tuple[int, int]:
        x, y = self.px(p)
        return (round(x), round(y))

    def line(self, a: Any, b: Any, w: int | None = None, shade: int = 0) -> None:
        cv2.line(self.img, self.ipx(a), self.ipx(b), shade, w or self.style.line, cv2.LINE_AA)

    def poly(self, pts: list[Any], w: int | None = None, closed: bool = True, shade: int = 0) -> None:
        arr = np.array([self.ipx(p) for p in pts], np.int32)
        cv2.polylines(self.img, [arr], closed, shade, w or self.style.line, cv2.LINE_AA)


# ---- text ----------------------------------------------------------------------------------------------------------
def _text_patch(text: str, height: int, font: str, thick: int) -> np.ndarray:
    """black text on white, cropped to the ink."""
    if font in HERSHEY:
        f = HERSHEY[font]
        scale = cv2.getFontScaleFromHeight(f, height, thick)
        (tw, th), base = cv2.getTextSize(text, f, scale, thick)
        patch = np.full((th + base + 6, tw + 6), 255, np.uint8)
        cv2.putText(patch, text, (3, th + 3), f, scale, 0, thick, cv2.LINE_AA)
    else:
        pf = ImageFont.load_default(size=max(6, round(height * 1.35)))
        left, top, right, bottom = pf.getbbox(text)
        im = Image.new("L", (right - left + 6, bottom - top + 6), 255)
        ImageDraw.Draw(im).text((3 - left, 3 - top), text, fill=0, font=pf)
        patch = np.asarray(im).copy()
    ys, xs = np.where(patch < 200)
    if len(xs) == 0:
        return patch
    return patch[max(0, ys.min() - 1) : ys.max() + 2, max(0, xs.min() - 1) : xs.max() + 2]


def put_text(cv: Canvas, text: str, centre: tuple[float, float], height: int, vertical: bool = False) -> list[float]:
    """text centred on a pixel position; returns its box [x0, y0, x1, y1] in px."""
    thick = 2 if cv.style.line > 1 and cv.style.font in HERSHEY else 1
    patch = _text_patch(text, height, cv.style.font, thick)
    if vertical:
        patch = np.rot90(patch)
    h, w = patch.shape
    x0, y0 = round(centre[0] - w / 2), round(centre[1] - h / 2)
    H, W = cv.img.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb > xa and yb > ya:
        region = cv.img[ya:yb, xa:xb]
        np.minimum(region, patch[ya - y0 : yb - y0, xa - x0 : xb - x0], out=region)
    return [float(x0), float(y0), float(x0 + w), float(y0 + h)]


def fmt_dim(d: float, unit: str) -> str:
    if unit == "mm":
        return str(round(d * 1000))
    if unit == "cm":
        return str(round(d * 100))
    return f"{d:.2f}"


def fmt_area(a: float, style: Style) -> str:
    num = f"{a:.1f}".replace(".", ",") if style.lang == "nl" else f"{a:.1f}"
    return f"{num} m2"


# ---- walls and openings --------------------------------------------------------------------------------------------
def _cut(o: dict, w: dict) -> Polygon:
    t0, t1 = geom.opening_span(o)
    return geom.wall_footprint(
        {**w, "a": geom.along(w, t0), "b": geom.along(w, t1), "thickness": w["thickness"] + 0.04}
    )


def _fill(cv: Canvas, shape: Any, shade: int) -> None:
    polys = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
    for p in polys:
        if p.is_empty:
            continue
        rings = [np.array([cv.ipx(c) for c in p.exterior.coords], np.int32)]
        rings += [np.array([cv.ipx(c) for c in r.coords], np.int32) for r in p.interiors]
        cv2.fillPoly(cv.img, rings, shade, cv2.LINE_AA)


def _outline(cv: Canvas, shape: Any, w: int) -> None:
    polys = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
    for p in polys:
        for r in [p.exterior, *p.interiors]:
            cv.poly(list(r.coords), w=w)


def draw_walls(cv: Canvas, plan: dict) -> None:
    walls = geom.walls_by_id(plan)
    solid_walls = [w for w in plan["walls"] if w["kind"] != "railing"]
    shapes = wall_shapes({"walls": solid_walls})
    cuts = [_cut(o, walls[o["wall"]]) for o in plan["openings"] if walls[o["wall"]]["kind"] != "railing"]
    body = unary_union(shapes).difference(unary_union(cuts)) if cuts else unary_union(shapes)
    st = cv.style
    if st.walls == "solid":
        _fill(cv, body, 0)
    elif st.walls == "grey":
        _fill(cv, body, 120)
        _outline(cv, body, max(1, st.line))
    else:  # hatched: diagonal lines clipped to the wall body, with the outline
        mask = np.zeros_like(cv.img)
        _fill(Canvas(mask, cv.s, cv.ox, cv.oy, st), body, 255)
        hatch = np.zeros_like(cv.img)
        H, W = hatch.shape
        step = max(4, round(0.06 * cv.s))
        for k in range(-H, W, step):
            cv2.line(hatch, (k, H), (k + H, 0), 255, 1, cv2.LINE_AA)
        ink = np.minimum(mask, hatch)
        cv.img[:] = np.minimum(cv.img, 255 - ink)
        _outline(cv, body, max(1, st.line))
    for w in plan["walls"]:
        if w["kind"] == "railing":
            cv.line(w["a"], w["b"], w=max(2, round(w["thickness"] * cv.s * 0.6)))


def draw_openings(cv: Canvas, plan: dict) -> None:
    walls = geom.walls_by_id(plan)
    lw = cv.style.line
    for o in plan["openings"]:
        w = walls[o["wall"]]
        t0, t1 = geom.opening_span(o)
        n = geom.wall_left(w)
        half = w["thickness"] / 2

        def at(t: float, off: float, w: dict = w, n: tuple = n) -> tuple[float, float]:
            return geom.add(geom.along(w, t), geom.mul(n, off))

        if o["kind"] in ("window", "glass_door"):
            for off in (-half, half):
                cv.line(at(t0, off), at(t1, off), w=lw)
            for t in (t0, t1):
                cv.line(at(t, -half), at(t, half), w=lw)
            glass = (-half / 4, half / 4) if o["kind"] == "window" else (0.0,)
            for off in glass:
                cv.line(at(t0, off), at(t1, off), w=lw)
        elif o["kind"] in ("door", "front_door", "double_door"):
            hinges = ("a", "b") if o["kind"] == "double_door" else (o["door"]["hinge"],)
            leaves = []
            for hinge in hinges:
                oo = {**o, "door": {**o["door"], "hinge": hinge}}
                leaf, shut = geom.door_leaf(plan, oo, 90), geom.door_leaf(plan, oo, 0)
                if leaf is None or shut is None:
                    continue
                leaves.append(leaf)
                cv.line(leaf.hinge, leaf.tip, w=lw + 1)
                uc = geom.mul(geom.sub(shut.tip, leaf.hinge), 1 / leaf.width)
                ut = geom.mul(geom.sub(leaf.tip, leaf.hinge), 1 / leaf.width)
                arc = [
                    geom.add(
                        leaf.hinge, geom.mul(geom.add(geom.mul(uc, math.cos(r)), geom.mul(ut, math.sin(r))), leaf.width)
                    )
                    for r in np.radians(np.arange(0, 91, 3))
                ]
                cv.poly(arc, w=lw, closed=False)
            if o["kind"] == "front_door":
                out_side = "right" if leaves[0] and leaves[0].side == "left" else "left"
                c = geom.add(geom.along(w, o["at"]), geom.mul(geom.side_vec(w, out_side), half + 0.35))
                tip = geom.add(geom.along(w, o["at"]), geom.mul(geom.side_vec(w, out_side), half + 0.12))
                d = geom.wall_dir(w)
                tri = [tip, geom.add(c, geom.mul(d, 0.15)), geom.add(c, geom.mul(d, -0.15))]
                cv2.fillPoly(cv.img, [np.array([cv.ipx(p) for p in tri], np.int32)], 0, cv2.LINE_AA)
        elif o["kind"] == "sliding_door":
            for off, (a, b) in ((half / 3, (t0, t0 + o["width"] * 0.55)), (-half / 3, (t1 - o["width"] * 0.55, t1))):
                cv.poly([at(a, off - 0.02), at(b, off - 0.02), at(b, off + 0.02), at(a, off + 0.02)], w=lw)
        else:  # plain opening: dashed head line on both faces
            for off in (-half, half):
                k, n_dash = t0, max(2, int((t1 - t0) / 0.12))
                step = (t1 - t0) / n_dash
                for i in range(0, n_dash, 2):
                    cv.line(at(k + i * step, off), at(k + (i + 1) * step, off), w=1)


# ---- fixtures, points, labels, dimensions --------------------------------------------------------------------------
def draw_fixture(cv: Canvas, f: dict) -> None:
    b = f["box"]
    corners = geom.box_corners(b)
    lw = cv.style.line
    cv.poly(corners, w=lw)
    (cx, cy), (wd, dp) = b["at"], b["size"][:2]
    fx, fy = geom.heading_vec(b["facing"])
    sx, sy = -fy, fx

    def loc(i: float, j: float) -> tuple[float, float]:  # i across the front, j front-to-back (-0.5 back .. 0.5 front)
        return (cx + sx * wd * i + fx * dp * j, cy + sy * wd * i + fy * dp * j)

    k = f["kind"]
    if k in ("toilet", "basin", "sink"):
        c = cv.ipx(loc(0, 0.1))
        ax = (max(2, round(wd * cv.s * 0.36)), max(2, round(dp * cv.s * 0.3)))
        ang = -b["facing"] + 90
        cv2.ellipse(cv.img, c, (ax[1], ax[0]), ang - 90, 0, 360, 0, lw, cv2.LINE_AA)
    elif k == "bathtub":
        inner = [loc(i * 0.42, j * 0.38) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv.poly(inner, w=lw)
    elif k == "shower":
        cv.line(corners[0], corners[2], w=1)
        cv.line(corners[1], corners[3], w=1)
    elif k == "hob":
        for i, j in ((-0.22, -0.2), (0.22, -0.2), (-0.22, 0.2), (0.22, 0.2)):
            cv2.circle(cv.img, cv.ipx(loc(i, j)), max(2, round(0.08 * cv.s)), 0, 1, cv2.LINE_AA)
    elif k in ("tall_unit", "built_in", "stair", "shaft"):
        cv.line(corners[0], corners[2], w=1)
        if k != "stair":
            cv.line(corners[1], corners[3], w=1)
        else:
            for j in range(1, 10):
                cv.line(loc(-0.5, -0.5 + j / 10), loc(0.5, -0.5 + j / 10), w=1)
    elif k in ("washer", "dryer"):
        cv2.circle(cv.img, cv.ipx(loc(0, 0)), max(2, round(min(wd, dp) * 0.35 * cv.s)), 0, 1, cv2.LINE_AA)
    elif k == "kitchen_run":
        cv.line(loc(-0.5, 0.35), loc(0.5, 0.35), w=1)


def draw_point(cv: Canvas, p: dict) -> None:
    c = cv.ipx(p["at"])
    r = max(3, round(0.1 * cv.s))
    if p["kind"] in ("ceiling_light", "wall_light"):
        cv2.circle(cv.img, c, r, 0, 1, cv2.LINE_AA)
        d = round(r * 0.7)
        cv2.line(cv.img, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), 0, 1, cv2.LINE_AA)
        cv2.line(cv.img, (c[0] - d, c[1] + d), (c[0] + d, c[1] - d), 0, 1, cv2.LINE_AA)
    else:
        cv2.circle(cv.img, c, max(2, r // 2), 0, 1, cv2.LINE_AA)


def label_point(r: dict) -> tuple[float, float]:
    poly = Polygon(r["polygon"])
    p = polylabel(poly, tolerance=0.05)
    return (p.x, p.y)


def draw_labels(cv: Canvas, plan: dict, rng: random.Random) -> None:
    h = max(9, round(cv.style.text_m * cv.s))
    fixtures = [geom.box_polygon(f["box"]) for f in plan.get("fixtures", [])]
    for r in plan["rooms"]:
        poly = Polygon(r["polygon"])
        free = poly.buffer(-0.1).difference(unary_union(fixtures)) if fixtures else poly.buffer(-0.1)
        x, y = (
            label_point({"polygon": list(free.exterior.coords)[:-1]}) if free.geom_type == "Polygon" else label_point(r)
        )
        name = NL.get(r["kind"], r["name"]) if cv.style.lang == "nl" else (r.get("name") or r["kind"])
        cx, cy = cv.px((x, y))
        lines = [name]
        if cv.style.areas and r.get("printed_area"):
            lines.append(fmt_area(r["printed_area"], cv.style))
        boxes = []
        for i, t in enumerate(lines):
            boxes.append(
                put_text(cv, t, (cx, cy + (i - (len(lines) - 1) / 2) * h * 1.6), h if i == 0 else round(h * 0.8))
            )
        bb = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        cv.text["rooms"].append(
            {
                "room": r["id"],
                "name": name,
                "kind": r["kind"],
                "area": r.get("printed_area") if cv.style.areas else None,
                "at_px": [cx, cy],
                "box_px": bb,
            }
        )


def _tick(cv: Canvas, p: tuple[float, float], horizontal: bool) -> None:
    d = 0.08
    cv.line((p[0] - d, p[1] - d), (p[0] + d, p[1] + d), w=cv.style.line)
    del horizontal


def draw_dims(cv: Canvas, plan: dict) -> None:
    unit = cv.style.dims
    if unit == "none":
        return
    shapes = wall_shapes({"walls": [w for w in plan["walls"] if w["kind"] != "railing"]})
    minx, miny, maxx, maxy = unary_union(shapes).bounds
    full = unary_union(wall_shapes(plan)).bounds
    h = max(8, round(0.16 * cv.s))
    for horizontal in (True, False):
        axis = 0 if horizontal else 1
        perp = [w for w in plan["walls"] if w["kind"] != "railing" and abs(w["a"][axis] - w["b"][axis]) < 1e-6]
        coords = sorted({round(w["a"][axis], 3) for w in perp})
        lo, hi = (minx, maxx) if horizontal else (miny, maxy)
        base = (full[1] if horizontal else full[0]) - 0.7
        outer = base - 0.6
        chains = [(coords, base), ([lo, hi], outer)]
        for vals, off in chains:
            if len(vals) < 2:
                continue

            def P(v: float, o: float, horizontal: bool = horizontal) -> tuple[float, float]:
                return (v, o) if horizontal else (o, v)

            cv.line(P(vals[0] - 0.15, off), P(vals[-1] + 0.15, off), w=1)
            for v in vals:
                cv.line(P(v, off - 0.12), P(v, off + 0.12), w=1)
                _tick(cv, P(v, off), horizontal)
            for a, b in itertools.pairwise(vals):
                d = b - a
                if d < 0.25:
                    continue
                text = fmt_dim(d, unit)
                mid = P((a + b) / 2, off + 0.2)
                c = cv.px(mid)
                bb = put_text(cv, text, c, h, vertical=not horizontal)
                cv.text["dims"].append(
                    {
                        "text": text,
                        "value_m": round(d, 3),
                        "orientation": "horizontal" if horizontal else "vertical",
                        "at_px": list(c),
                        "box_px": bb,
                        "from_px": list(cv.px(P(a, off))),
                        "to_px": list(cv.px(P(b, off))),
                    }
                )


# ---- sheet furniture: title block, legend, north arrow, scale bar --------------------------------------------------
def _box_text(cv: Canvas, x: float, y: float, lines: list[str], h: int) -> None:
    for i, t in enumerate(lines):
        bb = put_text(cv, t, (0, 0), h)  # measure
        w = bb[2] - bb[0]
        cv.img[max(0, int(bb[1])) : int(bb[3]) + 1, max(0, int(bb[0])) : int(bb[2]) + 1] = 255  # undo the probe
        put_text(cv, t, (x + w / 2, y + i * h * 1.8), h)


def draw_sheet_parts(cv: Canvas, panel: tuple[int, int, int, int], rng: random.Random, floor: int) -> None:
    x0, y0, x1, y1 = panel
    st = cv.style
    cv2.rectangle(cv.img, (x0, y0), (x1, y1), 0, 1)
    y = y0 + 20
    if st.legend:
        top = y - 10
        put_text(cv, "LEGEND" if st.lang == "en" else "LEGENDA", (x0 + 50, y), 11)
        y += 26
        items = [
            ("wall", "load-bearing wall"),
            ("door", "door with swing"),
            ("window", "window"),
            ("light", "ceiling light"),
        ]
        for kind, text in items:
            if kind == "wall":
                cv2.rectangle(cv.img, (x0 + 12, y - 5), (x0 + 42, y + 5), 0 if st.walls != "grey" else 120, -1)
            elif kind == "door":
                cv2.line(cv.img, (x0 + 14, y + 6), (x0 + 14, y - 8), 0, 1, cv2.LINE_AA)
                cv2.ellipse(cv.img, (x0 + 14, y + 6), (14, 14), 0, -90, 0, 0, 1, cv2.LINE_AA)
            elif kind == "window":
                for dy in (-4, 0, 4):
                    cv2.line(cv.img, (x0 + 12, y + dy), (x0 + 42, y + dy), 0, 1)
            else:
                cv2.circle(cv.img, (x0 + 27, y), 6, 0, 1, cv2.LINE_AA)
            _box_text(cv, x0 + 52, y, [text], 9)
            y += 26
        cv.regions["legend"] = [x0, top, x1, y]
        cv2.line(cv.img, (x0, y), (x1, y), 0, 1)
        y += 24
    if st.north:
        c = ((x0 + x1) // 2, y + 30)
        cv2.circle(cv.img, c, 24, 0, 1, cv2.LINE_AA)
        tri = np.array([(c[0], c[1] - 22), (c[0] - 8, c[1] + 10), (c[0] + 8, c[1] + 10)], np.int32)
        cv2.fillPoly(cv.img, [tri], 0, cv2.LINE_AA)
        put_text(cv, "N", (c[0], c[1] - 34), 11)
        cv.regions["north_arrow"] = [c[0] - 26, c[1] - 44, c[0] + 26, c[1] + 26]
        y += 76
    if st.scale_bar:
        bx, by = x0 + 16, y + 10
        seg = cv.s
        n_m = max(1, min(3, int((x1 - bx - 30) // seg)))  # whole metres that fit the panel
        for i in range(2 * n_m):
            x_a, x_b = round(bx + i * seg / 2), round(bx + (i + 1) * seg / 2)
            cv2.rectangle(cv.img, (x_a, by), (x_b, by + 6), 0, -1 if i % 2 == 0 else 1)
        for i in range(n_m + 1):
            put_text(cv, str(i), (bx + i * seg, by + 18), 9)
        put_text(cv, "m", (bx + n_m * seg + 14, by + 4), 9)
        cv.regions["scale_bar"] = [bx - 4, by - 4, bx + n_m * seg + 24, by + 26]
        y += 46
    if st.title:
        ty = max(y + 10, y1 - 120)
        cv2.rectangle(cv.img, (x0 + 6, ty), (x1 - 6, y1 - 6), 0, 1)
        lines = (
            ["FLOOR PLAN", f"level {floor}", "scale 1:100 (A3)", f"sheet A-{rng.randint(100, 140)}", "sample drawing"]
            if st.lang == "en"
            else ["PLATTEGROND", f"verdieping {floor}", "schaal 1:100", f"blad A-{rng.randint(100, 140)}", "voorbeeld"]
        )
        _box_text(cv, x0 + 14, ty + 16, lines, 10)
        cv.regions["title_block"] = [x0 + 6, ty, x1 - 6, y1 - 6]


# ---- the sheet -----------------------------------------------------------------------------------------------------
def draw_sheet(
    plan: dict, style: str | Style = "solid", perturb: str | Perturb = "none", seed: int = 0
) -> tuple[np.ndarray, dict]:
    """(grey image, truth). The truth's `affine` maps metres to the final image's pixels."""
    st = STYLES[style] if isinstance(style, str) else style
    pt = PERTURBS[perturb] if isinstance(perturb, str) else perturb
    rng = random.Random(f"{seed}-{st.name}-{pt.name}")
    shapes = wall_shapes(plan)
    room_polys = [Polygon(r["polygon"]) for r in plan["rooms"]]
    minx, miny, maxx, maxy = unary_union(shapes + room_polys).bounds
    s = st.px_per_m
    margin = 2.0 if st.dims != "none" else 0.9
    draw_w = (maxx - minx + margin + 0.9) * s
    draw_h = (maxy - miny + margin + 0.9) * s
    panel_w = 230
    W, H = round(draw_w + panel_w + 30), round(max(draw_h, 470) + 20)
    cv = Canvas(np.full((H, W), 255, np.uint8), s, 10 + (margin - minx) * s, 10 + (maxy + 0.9) * s, st)
    draw_walls(cv, plan)
    draw_openings(cv, plan)
    if st.symbols:
        for f in plan.get("fixtures", []):
            draw_fixture(cv, f)
        for p in plan.get("points", []):
            draw_point(cv, p)
    draw_labels(cv, plan, rng)
    draw_dims(cv, plan)
    cv.regions["drawing"] = [10.0, 10.0, 10 + draw_w, 10 + draw_h]
    panel = (round(draw_w + 20), 10, W - 10, H - 10)
    draw_sheet_parts(cv, panel, rng, plan["storey"].get("floor_level", 0))
    # clutter: stray notes inside the drawing, away from room labels
    for _ in range(pt.clutter):
        t = rng.choice(CLUTTER)
        for _try in range(20):
            p = (rng.uniform(minx, maxx), rng.uniform(miny, maxy))
            c = cv.px(p)
            if all(abs(c[0] - r["at_px"][0]) > 80 or abs(c[1] - r["at_px"][1]) > 40 for r in cv.text["rooms"]):
                cv.text["other"].append({"text": t, "box_px": put_text(cv, t, c, max(8, round(0.13 * s)))})
                break
    affine = np.array([[s, 0, cv.ox], [0, -s, cv.oy]], float)
    img = cv.img
    if pt.rotate_deg:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), pt.rotate_deg, 1.0)
        img = cv2.warpAffine(img, R, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
        affine = R @ np.vstack([affine, [0, 0, 1]])
    if pt.scale != 1.0:
        img = cv2.resize(img, (round(W * pt.scale), round(H * pt.scale)), interpolation=cv2.INTER_AREA)
        affine = affine * pt.scale
    if pt.blur:
        img = cv2.GaussianBlur(img, (0, 0), pt.blur)
    if pt.noise or pt.specks:
        nrng = np.random.default_rng(rng.randint(0, 2**31))
        noisy = img.astype(np.float32) + nrng.normal(0, pt.noise, img.shape)
        ys, xs = nrng.integers(0, img.shape[0], pt.specks), nrng.integers(0, img.shape[1], pt.specks)
        noisy[ys, xs] = nrng.integers(0, 120, pt.specks)
        img = np.clip(noisy, 0, 255).astype(np.uint8)
    if pt.jpeg:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=pt.jpeg)
        img = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L")).copy()

    def tr(p: list[float]) -> list[float]:
        x, y = p
        # the text positions were recorded in the unperturbed sheet's pixels
        m0 = np.array([[s, 0, cv.ox], [0, -s, cv.oy]], float)
        metres = np.linalg.solve(m0[:, :2], np.array([x, y]) - m0[:, 2])
        q = affine[:, :2] @ metres + affine[:, 2]
        return [round(float(q[0]), 1), round(float(q[1]), 1)]

    def tr_box(b: list[float]) -> list[float]:
        pts = [tr([b[0], b[1]]), tr([b[2], b[1]]), tr([b[0], b[3]]), tr([b[2], b[3]])]
        return [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]

    text = {
        "rooms": [{**r, "at_px": tr(r["at_px"]), "box_px": tr_box(r["box_px"])} for r in cv.text["rooms"]],
        "dims": [
            {
                **d,
                "at_px": tr(d["at_px"]),
                "box_px": tr_box(d["box_px"]),
                "from_px": tr(d["from_px"]),
                "to_px": tr(d["to_px"]),
            }
            for d in cv.text["dims"]
        ],
        "other": [{**o, "box_px": tr_box(o["box_px"])} for o in cv.text["other"]],
    }
    truth = {
        "schema": TRUTH_SCHEMA,
        "plan": plan,
        "style": st.name,
        "perturb": pt.name,
        "seed": seed,
        "size": [img.shape[1], img.shape[0]],
        "px_per_m": round(s * pt.scale, 4),
        "affine": [[round(float(v), 6) for v in row] for row in affine],
        "rotate_deg": pt.rotate_deg,
        "units": {"mm": "mm", "cm": "cm", "m": "m"}.get(st.dims),
        "language": st.lang,
        "text": text,
        "regions": {k: tr_box(v) for k, v in cv.regions.items()},
    }
    return img, truth


def metres_to_px(truth: dict, p: Any) -> tuple[float, float]:
    a = np.array(truth["affine"])
    q = a[:, :2] @ np.array(p, float) + a[:, 2]
    return (float(q[0]), float(q[1]))


def with_style(name: str, **kw: Any) -> Style:
    return replace(STYLES[name], **kw)


def bbox_of(plan: dict) -> tuple[float, float, float, float]:
    return unary_union(wall_shapes(plan)).bounds


__all__ = ["PERTURBS", "STYLES", "LineString", "Perturb", "Style", "box", "draw_sheet", "metres_to_px"]
