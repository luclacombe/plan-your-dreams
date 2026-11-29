"""Raster geometry: page image -> ink -> wall mask -> wall lines with the gaps in them, and the evidence in each gap.

All in pixels; nothing here knows the scale. The steps, and why:

- Ink: a threshold between the paper and the darkest marks (Otsu, clamped), so grey poché counts as ink.
- Wall mask: walls are the strokes much thicker than the drawing's thin lines. Hatched poché is first filled (dense
  parallel diagonal strokes become solid), then a morphological opening one step wider than the typical thin
  stroke removes text, dimensions, symbols and door leaves and keeps the walls.
- Pieces: each wall pixel is horizontal or vertical by which way its run through the mask is longer; connected
  pixels of one kind with a steady centre and thickness are a piece, fitted with a line (so a slightly sloped wall
  still fits). What is left and is elongated becomes an angled piece.
- Wall lines: collinear pieces of similar thickness are joined; where they are separated by a gap the gap is kept
  with its evidence (door arc, window lines, fill), and the caller decides which gaps are openings.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from plan_your_dreams.core.runfolder import InputError

Pt = tuple[float, float]


# ---- loading -------------------------------------------------------------------------------------------------------
# Reading cost grows with the page's area (about two model cards per 2400 px tile), so a page is never larger than
# this on its longest side. A 300 dpi A3 sheet is 4961 px and a scan of a real drawing 1400 to 2400, so ordinary
# input is untouched; a poster-size sheet is scaled down instead of read as dozens of tiles (7200 px = 9 tiles max).
MAX_PAGE_SIDE = 7200


def load_page(path: Path | str, page: int = 1, dpi: int = 300) -> np.ndarray:
    """grey uint8 image of a plan file: PDF pages rasterized at dpi, images as they are; both at most MAX_PAGE_SIDE
    px on the longest side."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        if not 1 <= page <= len(pdf):
            raise InputError(f"{path.name} has {len(pdf)} page(s); --page {page} does not exist")
        pg = pdf[page - 1]
        w_pt, h_pt = pg.get_size()
        scale = min(dpi / 72, MAX_PAGE_SIDE / max(w_pt, h_pt, 1.0))  # decided before rasterising, so no huge bitmap
        return np.asarray(pg.render(scale=scale).to_pil().convert("L")).copy()
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise InputError(f"cannot read image {path}")
    if img.ndim == 3 and img.shape[2] == 4:  # transparent background -> white paper
        alpha = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if max(img.shape[:2]) > MAX_PAGE_SIDE:
        f = MAX_PAGE_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


def ink_of(gray: np.ndarray) -> np.ndarray:
    """bool mask of the marks on the paper."""
    paper = gray[gray > 225]
    noisy = len(paper) > 0 and float(np.std(paper)) > 3.8
    g = cv2.medianBlur(gray, 3) if noisy else gray
    otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(otsu, 150, 215))
    return g < thr


def line_ink(gray: np.ndarray) -> np.ndarray:
    """a more sensitive ink for thin-line evidence (window glass, door arcs): a median filter against scan noise
    erases 1 px lines, so this one only smooths lightly and keeps anything clearly darker than the paper."""
    return cv2.GaussianBlur(gray, (3, 3), 0) < 225


def rotate(img: np.ndarray, deg: float, fill: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """image rotated by deg (counter-clockwise, about its centre) and the 2x3 matrix original px -> rotated px."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=fill), m


# ---- wall mask -----------------------------------------------------------------------------------------------------
def _ridge_widths(ink: np.ndarray) -> np.ndarray:
    """stroke widths (px) at the ridge of every stroke: 2 x the distance to the paper at local maxima."""
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 0)
    return 2 * dt[ridge]


def fill_hatching(ink: np.ndarray) -> np.ndarray:
    """dense diagonal strokes (hatched poché) filled solid; isolated diagonals are left alone."""
    k = 9
    d1 = np.eye(k, dtype=np.uint8)
    d2 = np.fliplr(d1).copy()
    u8 = ink.astype(np.uint8)
    diag = cv2.morphologyEx(u8, cv2.MORPH_OPEN, d1) | cv2.morphologyEx(u8, cv2.MORPH_OPEN, d2)
    closed = cv2.morphologyEx(diag, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    solid = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return solid.astype(bool)


def line_weight(ink: np.ndarray) -> float:
    """the drawing's thin line width (px): the widest of the common narrow stroke widths. Anti-aliased edges and
    small text make many 2 px ridges, so the most common width is not it; a bold drawing has a second, wider mode
    of nearly the same size, and that one is the line weight."""
    w = np.round(_ridge_widths(ink), 1)
    narrow = w[w < 5]
    if len(narrow) == 0:
        return 2.0
    u, c = np.unique(narrow, return_counts=True)
    return float(u[c >= 0.25 * c.max()].max())


@dataclass
class Mask:
    walls: np.ndarray  # bool
    thin_px: float  # typical thin stroke width
    kernel: int  # opening kernel size used
    hatched: bool


def wall_mask(ink: np.ndarray, region: tuple[int, int, int, int] | None = None) -> Mask:
    """walls: what survives an opening one step wider than the drawing's typical thin stroke."""
    if region is not None:
        x0, y0, x1, y1 = region
        keep = np.zeros_like(ink)
        keep[y0:y1, x0:x1] = True
        ink = ink & keep
    hatch = fill_hatching(ink)
    hatched = (hatch & ~ink).sum() > 0.01 * max(1, ink.sum())  # the fill added paper between strokes
    base = ink | hatch if hatched else ink
    thin = line_weight(ink)
    k = max(3, round(thin + 1.2))
    walls = cv2.morphologyEx(base.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)
    return Mask(walls=walls, thin_px=thin, kernel=k, hatched=hatched)


def drop_small(mask: np.ndarray, min_side: float) -> np.ndarray:
    """removes components whose bounding box is smaller than min_side both ways (marks, arrows, blobs)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= min_side
    return keep[lab]


# ---- pieces --------------------------------------------------------------------------------------------------------
def run_lengths(mask: np.ndarray) -> np.ndarray:
    """per pixel, the length of the horizontal run of mask pixels it belongs to (0 off the mask)."""
    h, w = mask.shape
    pad = np.zeros((h, w + 2), np.int8)
    pad[:, 1:-1] = mask
    d = np.diff(pad, axis=1)
    starts, ends = np.argwhere(d == 1), np.argwhere(d == -1)
    out = np.zeros((h, w), np.int32)
    for (r, s), (_, e) in zip(starts, ends, strict=True):
        out[r, s:e] = e - s
    return out


@dataclass
class Seg:
    """a wall piece or wall line: centreline p -> q in px, thickness t in px."""

    p: Pt
    q: Pt
    t: float
    kind: str = "h"  # h, v or a (angled)
    gaps: list[dict] = field(default_factory=list)  # filled for wall lines: [{s0, s1, evidence...}]
    parts: list[tuple[float, float]] = field(default_factory=list)  # solid spans along the line (px from p)

    @property
    def length(self) -> float:
        return math.dist(self.p, self.q)

    @property
    def u(self) -> Pt:
        L = self.length or 1.0
        return ((self.q[0] - self.p[0]) / L, (self.q[1] - self.p[1]) / L)

    @property
    def n(self) -> Pt:
        ux, uy = self.u
        return (-uy, ux)

    def at(self, s: float, off: float = 0.0) -> Pt:
        ux, uy = self.u
        nx, ny = self.n
        return (self.p[0] + ux * s + nx * off, self.p[1] + uy * s + ny * off)

    def proj(self, pt: Pt) -> tuple[float, float]:
        """(along from p, signed offset along n)."""
        dx, dy = pt[0] - self.p[0], pt[1] - self.p[1]
        ux, uy = self.u
        return (dx * ux + dy * uy, -dx * uy + dy * ux)


def _pieces_one_way(cand: np.ndarray, horizontal: bool, min_len: float) -> list[Seg]:
    """pieces from pixels that run one way: per column (for horizontal) the extent of the band, split where its
    centre or thickness jumps, each part fitted with a line."""
    m = cand if horizontal else cand.T
    _n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    out: list[Seg] = []
    ys, xs = np.nonzero(lab)
    if len(xs) == 0:
        return out
    labels = lab[ys, xs]
    order = np.lexsort((ys, xs, labels))
    ys, xs, labels = ys[order], xs[order], labels[order]
    bounds = np.flatnonzero(np.diff(labels)) + 1
    for comp_ys, comp_xs in zip(np.split(ys, bounds), np.split(xs, bounds), strict=True):
        cols, idx, _counts = np.unique(comp_xs, return_index=True, return_counts=True)
        top = np.minimum.reduceat(comp_ys, idx)
        bot = np.maximum.reduceat(comp_ys, idx)
        thick = (bot - top + 1).astype(float)
        centre = (top + bot) / 2.0
        brk = [0]
        for i in range(1, len(cols)):
            jump = abs(centre[i] - centre[i - 1]) > 1.6 or abs(thick[i] - thick[i - 1]) > max(2.0, 0.35 * thick[i - 1])
            if jump or cols[i] - cols[i - 1] > 1:
                brk.append(i)
        brk.append(len(cols))
        for a, b in itertools.pairwise(brk):
            if b - a < 2:
                continue
            x0, x1 = float(cols[a]), float(cols[b - 1]) + 1.0
            t = float(np.median(thick[a:b]))
            if x1 - x0 < max(min_len, 0.8 * t):  # a stub beside a door can be shorter than it is thick
                continue
            if b - a >= 4:
                slope, icpt = np.polyfit(cols[a:b] + 0.5, centre[a:b] + 0.5, 1)
            else:
                slope, icpt = 0.0, float(np.mean(centre[a:b])) + 0.5
            t *= math.cos(math.atan(slope))
            p, q = (x0, slope * x0 + icpt), (x1, slope * x1 + icpt)
            if not horizontal:
                p, q = (p[1], p[0]), (q[1], q[0])
            out.append(Seg(p, q, t, "h" if horizontal else "v"))
    return out


def pieces(walls: np.ndarray, min_len: float, straighten: bool = True) -> list[Seg]:
    rh = run_lengths(walls)
    rv = run_lengths(walls.T).T
    horiz = walls & (rh > rv)
    vert = walls & (rv > rh)
    segs = _pieces_one_way(horiz, True, min_len) + _pieces_one_way(vert, False, min_len)
    # angled walls: what neither way explains, if it is long and thin
    covered = np.zeros(walls.shape, np.uint8)
    for s in segs:
        cv2.line(covered, _ip(s.p), _ip(s.q), 1, max(1, round(s.t)) + 4)
    rest = (walls & ~covered.astype(bool)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_len * 2:
            continue
        pts = np.column_stack(np.nonzero(lab == i)[::-1]).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        L, t = max(w, h), min(w, h)
        if min_len > L or 3 * max(t, 1) > L:
            continue
        a = math.radians(ang if w >= h else ang + 90)
        ux, uy = math.cos(a), math.sin(a)
        segs.append(Seg((cx - ux * L / 2, cy - uy * L / 2), (cx + ux * L / 2, cy + uy * L / 2), t, "a"))
    # the page is deskewed, so an h or v piece is axis-aligned: a slope fitted across a junction or a symbol is
    # noise, and it would keep the piece from joining the rest of its wall. A steep one is part of an angled wall.
    for sg in segs if straighten else []:
        if sg.kind == "a":
            continue
        across = abs(sg.u[1]) if sg.kind == "h" else abs(sg.u[0])
        if across > 0.2:  # about 11 degrees
            sg.kind = "a"
        elif sg.kind == "h":
            y = (sg.p[1] + sg.q[1]) / 2
            sg.p, sg.q = (sg.p[0], y), (sg.q[0], y)
        else:
            x = (sg.p[0] + sg.q[0]) / 2
            sg.p, sg.q = (x, sg.p[1]), (x, sg.q[1])
    return segs


def _ip(p: Pt) -> tuple[int, int]:
    return (round(p[0]), round(p[1]))


# ---- gap evidence --------------------------------------------------------------------------------------------------
def _sample(ink_d: np.ndarray, pts: list[Pt]) -> float:
    h, w = ink_d.shape
    hits = [ink_d[round(y), round(x)] for x, y in pts if 0 <= round(x) < w and 0 <= round(y) < h]
    return sum(hits) / len(pts) if pts else 0.0


def door_evidence(ink_d: np.ndarray, line: Seg, s0: float, s1: float) -> dict[str, Any]:
    """best door hypothesis in a gap: a leaf at 90 degrees from one end and the quarter arc its free end draws.
    Returns {score, hinge_s (along the line), side (+1 along n, -1 against), double}."""
    g = s1 - s0
    best: dict[str, Any] = {"score": 0.0}
    hyps: list[tuple[bool, list[tuple[float, float]], float]] = [
        (False, [(s0, 1.0)], g),
        (False, [(s1, -1.0)], g),
        (True, [(s0, 1.0), (s1, -1.0)], g / 2),
    ]
    for double, hinges, r0 in hyps:
        for side in (1.0, -1.0):
            for r in (r0, 0.92 * r0):
                for off in (0.0, side * line.t / 2):
                    arc_hits, leaf_hits = [], []
                    for hs, sign in hinges:
                        h = line.at(hs, off)
                        ux, uy = line.u[0] * sign, line.u[1] * sign
                        nx, ny = line.n[0] * side, line.n[1] * side
                        arc = [
                            (
                                h[0] + r * (math.cos(a) * ux + math.sin(a) * nx),
                                h[1] + r * (math.cos(a) * uy + math.sin(a) * ny),
                            )
                            for a in np.radians(np.arange(12, 80, 4))
                        ]
                        leaf = [(h[0] + k * r * nx, h[1] + k * r * ny) for k in np.linspace(0.2, 0.9, 12)]
                        arc_hits.append(_sample(ink_d, arc))
                        leaf_hits.append(_sample(ink_d, leaf))
                    arc_s, leaf_s = min(arc_hits), min(leaf_hits)
                    score = 0.65 * arc_s + 0.35 * leaf_s
                    if score > best["score"]:
                        best = {
                            "score": round(score, 3),
                            "arc": round(arc_s, 3),
                            "leaf": round(leaf_s, 3),
                            "hinge_s": hinges[0][0],
                            "side": side,
                            "double": double,
                            "radius": r,
                        }
    return best


def window_evidence(ink: np.ndarray, line: Seg, s0: float, s1: float) -> dict[str, Any]:
    """lines parallel to the wall across the gap: their count and whether one runs inside the wall (glass)."""
    g = s1 - s0
    if g < 3:
        return {"lines": 0, "inner": 0}
    half = line.t / 2 + 2
    offs = np.arange(-half, half + 0.01, 1.0)
    ss = np.linspace(s0 + 0.12 * g, s1 - 0.12 * g, max(6, int(g * 0.76)))
    h, w = ink.shape
    frac = []
    for off in offs:
        pts = [line.at(s, off) for s in ss]
        hits = [ink[round(y), round(x)] for x, y in pts if 0 <= round(x) < w and 0 <= round(y) < h]
        frac.append(sum(hits) / len(ss))
    frac_a = np.array(frac)
    on = frac_a >= 0.75
    lines, inner = 0, 0
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            lines += 1
            mid = (offs[i] + offs[j]) / 2
            if abs(mid) < line.t / 2 - 1.5:
                inner += 1
            i = j + 1
        else:
            i += 1
    return {"lines": lines, "inner": inner}


def fill_fraction(walls: np.ndarray, line: Seg, s0: float, s1: float) -> float:
    """share of the gap's band that is wall in the mask (a crossing wall, not an opening)."""
    ss = np.linspace(s0, s1, max(3, int(s1 - s0) + 1))
    offs = np.linspace(-line.t / 3, line.t / 3, 5)
    pts = [line.at(s, o) for s in ss for o in offs]
    return _sample(walls, pts)


# ---- wall lines ----------------------------------------------------------------------------------------------------
def _collinear(a: Seg, b: Seg) -> bool:
    cross = abs(a.u[0] * b.u[1] - a.u[1] * b.u[0])
    if cross > math.sin(math.radians(2.5)):
        return False
    if max(a.t, b.t) > 1.7 * max(1.0, min(a.t, b.t)) and abs(a.t - b.t) > 3:
        return False
    tol = max(2.0, 0.3 * min(a.t, b.t))
    return all(abs(a.proj(p)[1]) <= tol for p in (b.p, b.q))


def wall_lines(segs: list[Seg], walls: np.ndarray, ink: np.ndarray, max_gap: float) -> list[Seg]:
    """collinear pieces joined into lines. Each gap between consecutive pieces is kept with its evidence (door arc,
    window lines, fill) when shorter than max_gap, otherwise the line is split there. ink: thin-line ink
    (line_ink), used only for the evidence."""
    n = len(segs)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _collinear(segs[i], segs[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list[Seg]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(segs[i])
    ink_d = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out: list[Seg] = []
    for g in groups.values():
        ref = max(g, key=lambda s: s.length)
        spans = sorted(
            ((min(ref.proj(s.p)[0], ref.proj(s.q)[0]), max(ref.proj(s.p)[0], ref.proj(s.q)[0]), s) for s in g),
            key=lambda sp: (sp[0], sp[1]),
        )
        # one line per run of spans joined by bridgeable gaps
        runs: list[list[tuple[float, float, Seg]]] = [[spans[0]]]
        for sp in spans[1:]:
            end = max(x[1] for x in runs[-1])
            if sp[0] - end > max_gap:
                runs.append([sp])
            else:
                runs[-1].append(sp)
        for run in runs:
            out.append(_make_line(ref, run, walls, ink, ink_d))
    return out


def _make_line(
    ref: Seg, run: list[tuple[float, float, Seg]], walls: np.ndarray, ink: np.ndarray, ink_d: np.ndarray
) -> Seg:
    lo, hi = min(r[0] for r in run), max(r[1] for r in run)
    weights = np.array([r[1] - r[0] for r in run]) + 1
    offs = np.array([(ref.proj(r[2].p)[1] + ref.proj(r[2].q)[1]) / 2 for r in run])
    off = float(np.average(offs, weights=weights))
    t = float(np.average([r[2].t for r in run], weights=weights))
    line = Seg(ref.at(lo, off), ref.at(hi, off), t, ref.kind)
    # the gaps are where the mask is empty along the line (a crossing wall fills its own junction), so a short
    # stub claimed by a crossing wall never widens an opening
    ss = np.arange(0.0, line.length + 0.5, 1.0)
    offs = np.linspace(-line.t / 3, line.t / 3, 5)
    h, w = walls.shape
    solid = np.zeros(len(ss), bool)
    for k, s_ in enumerate(ss):
        pts = [line.at(s_, o) for o in offs]
        hits = [walls[round(y), round(x)] for x, y in pts if 0 <= round(x) < w and 0 <= round(y) < h]
        solid[k] = sum(hits) >= max(1, len(pts) // 2)
    min_gap = max(2.0, 0.4 * line.t)
    runs: list[list[float]] = []
    for k in np.flatnonzero(solid):
        if runs and ss[k] - runs[-1][1] <= min_gap:
            runs[-1][1] = ss[k]
        else:
            runs.append([ss[k], ss[k]])
    line.parts = [(a, b + 1.0) for a, b in runs]
    for (_, e), (s1, _) in zip(line.parts, line.parts[1:], strict=False):
        s0 = e
        line.gaps.append(
            {
                "s0": s0,
                "s1": s1,
                "fill": round(fill_fraction(walls, line, s0, s1), 3),
                "door": door_evidence(ink_d, line, s0, s1),
                "window": window_evidence(ink, line, s0, s1),
            }
        )
    return line


def intersect(a: Seg, b: Seg) -> Pt | None:
    """intersection of the two infinite centrelines, or None when (nearly) parallel."""
    d = a.u[0] * b.u[1] - a.u[1] * b.u[0]
    if abs(d) < 1e-6:
        return None
    dx, dy = b.p[0] - a.p[0], b.p[1] - a.p[1]
    s = (dx * b.u[1] - dy * b.u[0]) / d
    return a.at(s)


def snap_ends(lines: list[Seg], tol: float) -> None:
    """moves each line end that stops at or inside another line onto the other's centreline (L and T
    junctions), so walls meet the way the contract draws them: centreline to centreline."""
    for i, a in enumerate(lines):
        for end in ("p", "q"):
            pt = getattr(a, end)
            best: tuple[float, Pt] | None = None
            for j, b in enumerate(lines):
                if i == j:
                    continue
                cross = abs(a.u[0] * b.u[1] - a.u[1] * b.u[0])
                if cross < math.sin(math.radians(20)):
                    continue
                along, off = b.proj(pt)
                if abs(off) > b.t / 2 + a.t / 2 + tol or along < -b.t / 2 - tol or along > b.length + b.t / 2 + tol:
                    continue
                x = intersect(a, b)
                if x is None:
                    continue
                d = math.dist(x, pt)
                if d <= b.t / 2 + a.t + tol and (best is None or d < best[0]):
                    best = (d, x)
            if best is not None:
                shift = a.proj(best[1])[0] - (0.0 if end == "p" else a.length)
                setattr(a, end, best[1])
                if end == "p":  # keep gap and part positions measured from p
                    for g in a.gaps:
                        g["s0"] -= shift
                        g["s1"] -= shift
                    a.parts = [(x0 - shift, x1 - shift) for x0, x1 in a.parts]
