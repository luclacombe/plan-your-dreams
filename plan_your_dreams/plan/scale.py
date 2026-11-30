"""Scale: pixels per metre, from what the sheet prints, in order of trust.

1. Dimensions: each printed dimension is matched to pairs of wall features (centrelines and faces) on its axis
   whose midpoint lies near the number; the ratio that most dimensions agree on (within 2%) wins, refined as the
   median of the agreeing ratios. This is a vote, not a fit, so a misread number or an unmatched chain is an
   outlier, not a bias.
2. Printed room areas against measured room polygons (area scales with the square).
3. Standard door widths: an interior door leaf is 0.8 to 0.93 m, so the median door gap / 0.85.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from plan_your_dreams.plan.vision import Seg

TOL = 0.02  # ratios within 2% agree
DOOR_M = 0.85


@dataclass
class Scale:
    px_per_m: float | None
    method: str  # dimensions | areas | doors | none
    residual: float | None = None  # median relative disagreement of the inliers
    inliers: int = 0
    used: int = 0  # how many printed values were tried
    outliers: list[dict[str, Any]] = field(default_factory=list)

    def note(self) -> str:
        if self.px_per_m is None:
            return "no scale found"
        r = f", residual {self.residual:.1%}" if self.residual is not None else ""
        return f"{self.px_per_m:.2f} px/m from {self.method} ({self.inliers} of {self.used} agree{r})"


def _features(lines: list[Seg], axis: int) -> list[float]:
    """coordinates (px) along axis of the centrelines and both faces of the walls perpendicular to it."""
    out: list[float] = []
    for ln in lines:
        d = abs(ln.u[axis])
        if d > 0.1:  # not perpendicular to this axis
            continue
        c = (ln.p[axis] + ln.q[axis]) / 2
        out += [c, c - ln.t / 2, c + ln.t / 2]
    return sorted(out)


def from_dimensions(lines: list[Seg], dims: list[dict]) -> Scale:
    """dims: [{value_m, at: (x, y) px, orientation: horizontal | vertical}]."""
    feats = {0: _features(lines, 0), 1: _features(lines, 1)}
    cands: list[tuple[int, float]] = []  # (dim index, ratio)
    usable = [d for d in dims if d.get("value_m") and 0.2 <= d["value_m"] <= 60]
    for i, d in enumerate(usable):
        axis = 0 if d["orientation"] == "horizontal" else 1
        xs, c = feats[axis], d["at"][axis]
        for a in range(len(xs)):
            for b in range(a + 1, len(xs)):
                span = xs[b] - xs[a]
                if span < 8:
                    continue
                if abs((xs[a] + xs[b]) / 2 - c) <= max(5.0, 0.06 * span):
                    cands.append((i, span / d["value_m"]))
    if not cands:
        return Scale(None, "none", used=len(usable))
    best: tuple[int, float, float] | None = None
    # per dimension, its candidate ratios as one array: the same search as comparing every pair of candidates,
    # without the quadratic Python loop (a sheet with a few hundred wall lines has thousands of candidates)
    per_dim: dict[int, list[float]] = {}
    for i, r2 in cands:
        per_dim.setdefault(i, []).append(r2)
    arrays = [np.array(v) for v in per_dim.values()]
    for _, r in cands:
        mins = np.array([float(np.abs(a / r - 1).min()) for a in arrays])
        near = mins[mins <= TOL]
        if not len(near):
            continue
        spread = float(np.median(near))
        key = (len(near), -spread)
        if best is None or key > (best[0], -best[2]):
            best = (len(near), r, spread)
    assert best is not None
    _, r0, _ = best
    closest: dict[int, float] = {}
    for i, r2 in cands:
        if abs(r2 / r0 - 1) <= TOL and (i not in closest or abs(r2 / r0 - 1) < abs(closest[i] / r0 - 1)):
            closest[i] = r2
    s = statistics.median(closest.values())
    resid = statistics.median(abs(r / s - 1) for r in closest.values())
    outliers = [
        {
            "text": usable[i].get("text", str(usable[i]["value_m"])),
            "value_m": usable[i]["value_m"],
            "at": usable[i]["at"],
        }
        for i in range(len(usable))
        if i not in closest
    ]
    ok = len(closest) >= 2 and len(closest) >= 0.4 * len(usable)
    return Scale(s if ok else None, "dimensions" if ok else "none", resid, len(closest), len(usable), outliers)


def from_areas(pairs: list[tuple[float, float]]) -> Scale:
    """pairs: (measured area px^2, printed area m^2) per labelled room."""
    rs = [math.sqrt(a / p) for a, p in pairs if a > 0 and p and p > 0.5]
    if len(rs) < 2:
        return Scale(None, "none", used=len(rs))
    s = statistics.median(rs)
    inl = [r for r in rs if abs(r / s - 1) <= 0.05]
    resid = statistics.median(abs(r / s - 1) for r in inl) if inl else None
    ok = len(inl) >= max(2, 0.5 * len(rs))
    return Scale(statistics.median(inl) if ok else None, "areas" if ok else "none", resid, len(inl), len(rs))


def ink_spread(rooms: list[tuple[float, float, float]], px_per_m: float | None) -> tuple[float | None, float]:
    """rooms: (measured area px^2, perimeter px, printed area m^2). The measured outline sits a constant distance
    d inside the true wall face (line weight, anti-aliasing), so printed * s^2 = area + d * perimeter. With the
    scale known, d is the median of the per-room solutions; without it, s^2 and d are fitted together (rooms of
    different shapes tell them apart). Returns (px_per_m or the given one, d in px)."""
    rooms = [r for r in rooms if r[2] and r[2] > 0.8 and r[0] > 0]
    if px_per_m:
        if not rooms:
            return px_per_m, 0.0
        d = statistics.median((p * px_per_m**2 - a) / per for a, per, p in rooms)
        return px_per_m, d if -1.5 <= d <= 4 else 0.0
    if len(rooms) < 3:
        return None, 0.0
    import numpy as np

    A = np.array([[p, -per] for _, per, p in rooms])
    b = np.array([a for a, _, _ in rooms])
    (x, d), *_ = np.linalg.lstsq(A, b, rcond=None)
    if x <= 0 or not -1.5 <= d <= 4:
        return None, 0.0
    return math.sqrt(x), float(d)


def from_doors(widths_px: list[float]) -> Scale:
    if not widths_px:
        return Scale(None, "none")
    s = statistics.median(widths_px) / DOOR_M
    resid = statistics.median(abs(w / s / DOOR_M - 1) for w in widths_px)
    return Scale(s, "doors", resid, len(widths_px), len(widths_px))
