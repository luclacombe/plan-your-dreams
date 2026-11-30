"""Register and measure: fit a model's reading of a plan to the ink, then measure what models get wrong.

A frontier model reads the meaning of a drawing well (which walls exist, which door joins which rooms) and the
positions loosely (5-15 cm off), sometimes in a frame of its own (0-1000). Code fixes the positions from the raster:

1. frame: a similarity transform (scale, rotation, shift) that lays the read walls on the drawn ink, tried from a
   few starting frames (as given, a 0-1000 frame, the model's downscaled image), kept only when it clearly fits better;
2. walls: each read wall slides across itself to the drawn wall band (a filled band or two face lines) and takes its
   measured thickness; near-axis walls are squared; ends meet at corners and T-junctions;
3. doors: moved and resized to the gap in their wall; windows put on their wall;
4. rooms: rebuilt from the snapped walls with doors closed (geometry from code), each free space given to the read
   room it overlaps (topology from the model); open-plan spaces are split between their read rooms;
5. scale: from printed dimensions (the PDF text layer, or dimensions the model read) matched to wall spans, else
   from printed room areas against the rebuilt rooms, else the model's own estimate, in that order.

All in image pixels (x right, y down), on a copy of the reading: the JSON shape of the read prompt (`v2/read.py`).
"""

from __future__ import annotations

import contextlib
import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from plan_your_dreams.plan import vision as V

Pt = tuple[float, float]


@dataclass
class Notes:
    """what each step did, for the report and the eval."""

    items: list[dict] = field(default_factory=list)

    def add(self, step: str, detail: str, **kw: Any) -> None:
        self.items.append({"step": step, "detail": detail, **kw})


# ---- small geometry ------------------------------------------------------------------------------------------------
def _xy(p: Any) -> np.ndarray:
    return np.array([float(p[0]), float(p[1])])


def _walls(rd: dict) -> list[dict]:
    return [w for w in rd.get("walls") or [] if w.get("a") is not None and w.get("b") is not None]


def apply(rd: dict, f: Any) -> dict:
    """a copy of the reading with every position mapped by f (px -> px); sizes scaled by f's scale."""
    out = copy.deepcopy(rd)
    k = _scale_of(f)
    for w in _walls(out):
        w["a"], w["b"] = list(f(w["a"])), list(f(w["b"]))
        if w.get("thickness_px"):
            w["thickness_px"] = float(w["thickness_px"]) * k
    for o in out.get("doors") or []:
        if o.get("at") is not None:
            o["at"] = list(f(o["at"]))
            if o.get("width_px"):
                o["width_px"] = float(o["width_px"]) * k
        if o.get("hinge_at") is not None:
            with contextlib.suppress(TypeError, ValueError, IndexError):
                o["hinge_at"] = list(f(o["hinge_at"]))
    for o in out.get("windows") or []:
        o["a"], o["b"] = list(f(o["a"])), list(f(o["b"]))
    for o in out.get("railings") or []:
        if o.get("a") is not None and o.get("b") is not None:
            o["a"], o["b"] = list(f(o["a"])), list(f(o["b"]))
    for r in out.get("rooms") or []:
        r["polygon"] = [list(f(q)) for q in r.get("polygon") or []]
    for key in ("columns", "beams", "shafts"):
        out[key] = [_map_box(b, f) for b in out.get(key) or [] if _ok_box(b)]
    for x in out.get("fixtures") or []:
        if _ok_box(x.get("box")):
            x["box"] = _map_box(x["box"], f)
    for x in out.get("light_points") or []:
        if x.get("at") is not None:
            x["at"] = list(f(x["at"]))
    for x in out.get("questions") or []:
        if isinstance(x, dict) and x.get("at") is not None:
            with contextlib.suppress(TypeError, ValueError, IndexError):
                x["at"] = list(f(x["at"]))
        for opt in (x.get("options") or []) if isinstance(x, dict) else []:
            if isinstance(opt, dict) and isinstance(opt.get("effect"), list):
                opt["effect"] = [map_effect(e, f, k) for e in opt["effect"]]
    for x in out.get("dimensions") or []:
        if x.get("a") is not None and x.get("b") is not None:
            x["a"], x["b"] = list(f(x["a"])), list(f(x["b"]))
    if (out.get("scale") or {}).get("px_per_m"):
        out["scale"]["px_per_m"] = float(out["scale"]["px_per_m"]) * k
    return out


def map_item(e: dict, f: Any, k: float) -> dict:
    """one reading element (a wall, door, window, railing, room, box item) with its positions mapped by f."""
    e = copy.deepcopy(e)
    with contextlib.suppress(TypeError, ValueError, IndexError):
        for key in ("a", "b", "at", "hinge_at"):
            if e.get(key) is not None:
                e[key] = list(f(e[key]))
        if e.get("polygon"):
            e["polygon"] = [list(f(q)) for q in e["polygon"]]
        if _ok_box(e.get("box")):
            e["box"] = _map_box(e["box"], f)
        for key in ("thickness_px", "width_px"):
            if e.get(key):
                e[key] = float(e[key]) * k
    return e


POSITIONS = {"a", "b", "at", "box", "polygon", "hinge_at"}
SIZES = {"width_px", "thickness_px"}


def map_effect(e: Any, f: Any, k: float) -> Any:
    """one answer edit (`answers.py` vocabulary) with its positions mapped by f and its px lengths scaled by k: an
    added item, a filled polygon, a set position or px size. Anything else is left as given (validation judges it)."""
    if not isinstance(e, dict):
        return e
    e = copy.deepcopy(e)
    with contextlib.suppress(TypeError, ValueError, IndexError, KeyError):
        if e.get("where") is not None:  # the place a free-text answer points at (`answers.guard` checks it)
            e["where"] = list(f(e["where"]))
        if e.get("op") == "add" and isinstance(e.get("item"), dict):
            e["item"] = map_item(e["item"], f, k)
        elif e.get("op") == "fill" and e.get("polygon"):
            e["polygon"] = map_item({"polygon": e["polygon"]}, f, k)["polygon"]
        elif e.get("op") == "set" and e.get("field") in POSITIONS and e.get("value") is not None:
            e["value"] = map_item({e["field"]: e["value"]}, f, k)[e["field"]]
        elif e.get("op") == "set" and e.get("field") in SIZES and isinstance(e.get("value"), int | float):
            e["value"] = float(e["value"]) * k
    return e


def _ok_box(b: Any) -> bool:
    try:
        return len(b) >= 4 and all(math.isfinite(float(v)) for v in b[:4])
    except (TypeError, ValueError):
        return False


def _map_box(b: Any, f: Any) -> list[float]:
    p, q = f((b[0], b[1])), f((b[2], b[3]))
    return [min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])]


def _scale_of(f: Any) -> float:
    a, b = np.array(f((0.0, 0.0))), np.array(f((100.0, 0.0)))
    c = np.array(f((0.0, 100.0)))
    return float((np.linalg.norm(b - a) + np.linalg.norm(c - a)) / 200)


# ---- 1. frame ------------------------------------------------------------------------------------------------------
def _samples(rd: dict, step: float = 4.0) -> np.ndarray:
    pts = []
    for w in _walls(rd):
        a, b = _xy(w["a"]), _xy(w["b"])
        n = max(2, int(np.linalg.norm(b - a) / step))
        pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _chamfer(pts: np.ndarray, dist: np.ndarray, cap: float) -> float:
    if not len(pts):
        return cap
    h, w = dist.shape
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    d = np.where(inside, np.minimum(dist[y, x], cap), cap)
    return float(d.mean())


def _umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """similarity (s, R, t) minimising |s R src + t - dst|."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sgn = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ sgn @ vt
    var = (a**2).sum() / len(src)
    s = float(np.trace(np.diag(d) @ sgn) / var) if var else 1.0
    return s, r, md - s * r @ ms


def fit_frame(rd: dict, ink: np.ndarray, notes: Notes | None = None) -> tuple[dict, dict]:
    """the reading laid on the ink, and what was done: {start, scale, rotation_deg, shift, before, after}."""
    h, w = ink.shape
    dist, labels = cv2.distanceTransformWithLabels(
        (~ink).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(ink)
    lab_xy = np.zeros((labels.max() + 1, 2))
    lab_xy[labels[ys, xs]] = np.stack([xs, ys], 1)
    cap = max(12.0, 0.03 * max(w, h))
    base = _samples(rd)
    info: dict[str, Any] = {"start": "as read", "scale": 1.0, "rotation_deg": 0.0, "shift": [0.0, 0.0]}
    if not len(base):
        return rd, info
    starts: dict[str, Any] = {"as read": lambda p: (float(p[0]), float(p[1]))}
    mx = float(np.max(np.abs(base))) if len(base) else 0.0
    if mx <= 1001 and max(w, h) > 1200:
        starts["0-1000 frame"] = lambda p: (float(p[0]) * w / 1000, float(p[1]) * h / 1000)
    if max(w, h) > 1600:  # a model that answers in the image it was shown, downscaled to 1568 px
        k = max(w, h) / 1568
        starts["downscaled image"] = lambda p, k=k: (float(p[0]) * k, float(p[1]) * k)
    scored = {n: _chamfer(np.array([f(p) for p in base]), dist, cap) for n, f in starts.items()}
    name = min(scored, key=scored.get)
    f0 = starts[name]
    pts0 = np.array([f0(p) for p in base])
    s_tot, r_tot, t_tot = 1.0, np.eye(2), np.zeros(2)
    cur = pts0.copy()
    for radius in np.linspace(cap, max(4.0, cap / 4), 12):
        x = np.clip(np.round(cur[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(cur[:, 1]).astype(int), 0, h - 1)
        near = dist[y, x] <= radius
        if near.sum() < 20:
            break
        s, r, t = _umeyama(cur[near], lab_xy[labels[y[near], x[near]]])
        cur = (s * (r @ cur.T)).T + t
        s_tot, r_tot, t_tot = s * s_tot, r @ r_tot, s * (r @ t_tot) + t
    rot = math.degrees(math.atan2(r_tot[1, 0], r_tot[0, 0]))
    before, after = scored["as read"], _chamfer(cur, dist, cap)
    plausible = abs(s_tot - 1) <= 0.08 and abs(rot) <= 3.0
    # Refine only a reading that is clearly off: other ink (furniture, text, dimensions) pulls a fit too, so a
    # reading already within a few px is left to the per-wall snapping instead.
    better = after < 0.6 * scored[name] and scored[name] > 0.006 * max(w, h)
    info.update(before=round(before, 2), after=round(after, 2), start=name)
    if name == "as read" and not (plausible and better):
        info["kept"] = "as read: close enough already, or the fit did not clearly improve"
        return rd, info

    def f(p: Any) -> tuple[float, float]:
        q = s_tot * (r_tot @ np.array(f0(p))) + t_tot if (plausible and better) else np.array(f0(p))
        return (float(q[0]), float(q[1]))

    info.update(scale=round(s_tot, 4) if plausible and better else 1.0, rotation_deg=round(rot, 3))
    info["shift"] = [round(float(t_tot[0]), 2), round(float(t_tot[1]), 2)]
    if notes:
        notes.add("frame", f"reading moved onto the ink from '{name}' (mean distance {before:.1f} -> {after:.1f} px)")
    return apply(rd, f), info


# ---- 2. walls ------------------------------------------------------------------------------------------------------
def _sample_ink(ink: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = ink.shape
    x = np.round(pts[..., 0]).astype(int)
    y = np.round(pts[..., 1]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.zeros(x.shape, bool)
    out[ok] = ink[y[ok], x[ok]]
    return out


def _profile(ink: np.ndarray, a: np.ndarray, b: np.ndarray, reach: int, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    """share of stations along a -> b with ink at each offset -reach..reach across the line."""
    d = b - a
    L = float(np.linalg.norm(d))
    u = d / L
    n = np.array([-u[1], u[0]])
    st = np.linspace(lo * L, hi * L, max(3, min(240, int((hi - lo) * L / 2))))
    off = np.arange(-reach, reach + 1)
    pts = a[None, None, :] + st[:, None, None] * u[None, None, :] + off[None, :, None] * n[None, None, :]
    return _sample_ink(ink, pts).mean(0)


def _band(p: np.ndarray, t: float, reach: int, min_t: float) -> tuple[float, float, float] | None:
    """(centre offset, width, score) of the drawn wall in a cross profile: a filled run, or two face lines."""
    top = float(p.max())
    if top < 0.3:
        return None
    thr = max(0.3, 0.55 * top)
    hot = p >= thr
    runs, i = [], 0
    while i < len(p):
        if hot[i]:
            j = i
            while j + 1 < len(p) and hot[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    lo_w, hi_w = max(min_t, 0.6 * t), max(1.6 * t, t + 10)  # one face line alone is not a wall band
    best = None
    for x in range(len(runs)):
        for y in range(x, min(len(runs), x + 3)):
            s, e = runs[x][0], runs[y][1]
            width = e - s + 1
            if not lo_w <= width <= hi_w:
                continue
            mid = (s + e) / 2 - reach
            fill = float(p[s : e + 1].mean())
            edge = (float(p[s]) + float(p[e])) / 2
            score = max(edge, fill) - 0.4 * abs(mid) / reach - 0.3 * abs(width - t) / max(t, 1)
            if best is None or score > best[2]:
                best = (mid, float(width), score)
    return best if best and best[2] > 0.25 else None


def snap_walls(rd: dict, ink: np.ndarray, ppm: float, notes: Notes | None = None) -> dict:
    """each wall moved across itself onto its drawn band, its thickness measured; per half, so a slight slope fits."""
    out = copy.deepcopy(rd)
    reach = max(6, round(0.25 * ppm))
    min_t = max(3.0, 0.04 * ppm)
    moved = kept = 0
    for w in _walls(out):
        a, b = _xy(w["a"]), _xy(w["b"])
        L = float(np.linalg.norm(b - a))
        if 0.3 * ppm > L:
            kept += 1
            continue
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        t = float(w.get("thickness_px") or 0.15 * ppm)
        whole = _band(_profile(ink, a, b, reach), t, reach, min_t)
        if whole is None:
            w["snapped"] = False
            kept += 1
            continue
        halves = [_band(_profile(ink, a, b, reach, lo, hi), t, reach, min_t) for lo, hi in ((0.05, 0.5), (0.5, 0.95))]
        if all(halves) and abs(halves[0][1] - halves[1][1]) <= max(3, 0.25 * whole[1]) and 1.0 * ppm < L:
            # offsets at the quarter points -> offsets at the ends
            o1, o2 = halves[0][0], halves[1][0]
            oa, ob = o1 - (o2 - o1) / 2, o2 + (o2 - o1) / 2
            if abs(oa - ob) > 0.015 * L:  # more slope than a drawing has: trust the whole-wall fit
                oa = ob = whole[0]
        else:
            oa = ob = whole[0]
        if max(abs(oa), abs(ob)) > 0.15 * ppm:  # farther than models are off: another line, not this wall
            w["snapped"] = False
            kept += 1
            continue
        w["a"] = list(a + n * oa)
        w["b"] = list(b + n * ob)
        w["thickness_px"] = whole[1]
        w["snapped"] = True
        moved += 1
    if notes:
        notes.add("walls", f"{moved} walls snapped to their drawn band, {kept} left as read")
    return out


def square(rd: dict, tol_deg: float = 3.0) -> dict:
    """walls within tol of the drawing's main axes turned onto them (about their middle)."""
    out = copy.deepcopy(rd)
    ws = _walls(out)
    angs, lens = [], []
    for w in ws:
        d = _xy(w["b"]) - _xy(w["a"])
        angs.append(math.degrees(math.atan2(d[1], d[0])) % 90)
        lens.append(float(np.linalg.norm(d)))
    if not ws:
        return out

    # the peak of the length-weighted angles mod 90 (a mean would lean towards an angled facade), refined by the
    # circular mean of the walls within 2 degrees of it
    def gap(x: float, y: float) -> float:
        return abs((x - y + 45) % 90 - 45)

    peak = max(np.arange(0, 90, 0.25), key=lambda c: sum(L for a, L in zip(angs, lens, strict=True) if gap(a, c) <= 1))
    z = sum(
        L * complex(math.cos(math.radians(4 * a)), math.sin(math.radians(4 * a)))
        for a, L in zip(angs, lens, strict=True)
        if gap(a, peak) <= 2
    )
    main = (math.degrees(math.atan2(z.imag, z.real)) / 4) % 90 if z else float(peak)
    for w in ws:
        a, b = _xy(w["a"]), _xy(w["b"])
        d = b - a
        ang = math.degrees(math.atan2(d[1], d[0]))
        target = main + 90 * round((ang - main) / 90)
        if abs(ang - target) <= tol_deg and abs(ang - target) > 1e-6:
            m, L = (a + b) / 2, float(np.linalg.norm(d))
            u = np.array([math.cos(math.radians(target)), math.sin(math.radians(target))])
            w["a"], w["b"] = list(m - u * L / 2), list(m + u * L / 2)
    return out


def _line_x(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> np.ndarray | None:
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    s = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return p1 + s * d1


def junctions(rd: dict, ppm: float) -> dict:
    """wall ends near another wall moved onto it: corners meet at the crossing of the centrelines, a T ends on the
    other wall's centreline."""
    out = copy.deepcopy(rd)
    ws = _walls(out)
    tol = 0.2 * ppm
    for i, w in enumerate(ws):
        for end in ("a", "b"):
            e = _xy(w[end])
            other = "b" if end == "a" else "a"
            d1 = _xy(w[other]) - e
            if np.linalg.norm(d1) < 1e-6:
                continue
            best = None
            for j, v in enumerate(ws):
                if i == j:
                    continue
                pa, pb = _xy(v["a"]), _xy(v["b"])
                d2 = pb - pa
                if abs(np.dot(d1 / np.linalg.norm(d1), d2 / max(np.linalg.norm(d2), 1e-9))) > 0.94:
                    continue  # parallel: not a junction
                reach = tol + max(float(w.get("thickness_px") or 0), float(v.get("thickness_px") or 0)) / 2
                if LineString([pa, pb]).distance(Point(e)) > reach:
                    continue
                x = _line_x(e, d1, pa, d2)
                if x is None or np.linalg.norm(x - e) > reach:
                    continue
                if best is None or np.linalg.norm(x - e) < np.linalg.norm(best - e):
                    best = x
            if best is not None:
                w[end] = list(best)
    return out


# ---- 3. doors and windows ------------------------------------------------------------------------------------------
def _nearest_wall(ws: list[dict], p: np.ndarray, reach: float) -> tuple[dict, float, float] | None:
    """(wall, distance along it from a, distance off it) for the wall whose band is nearest p."""
    best = None
    for w in ws:
        a, b = _xy(w["a"]), _xy(w["b"])
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        u = (b - a) / L
        s = float(np.dot(p - a, u))
        if s < -reach or s > L + reach:
            continue
        off = abs(float(u[0] * (p - a)[1] - u[1] * (p - a)[0]))
        gap = off - float(w.get("thickness_px") or 0) / 2
        if gap <= reach and (best is None or gap < best[2]):
            best = (w, min(max(s, 0.0), L), gap)
    return best


def _gaps(ink: np.ndarray, w: dict, s0: float, s1: float) -> list[tuple[float, float]]:
    """runs along the wall (distance from a) where neither face line nor fill is drawn."""
    a, b = _xy(w["a"]), _xy(w["b"])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    n = np.array([-u[1], u[0]])
    t = float(w.get("thickness_px") or 6)
    s = np.arange(max(0.0, s0), min(L, s1), 1.0)
    if len(s) < 3:
        return []
    offs = np.linspace(-t / 2, t / 2, max(3, int(t // 2) + 1))
    pts = a[None, None, :] + s[:, None, None] * u[None, None, :] + offs[None, :, None] * n[None, None, :]
    solid = _sample_ink(ink, pts).mean(1) >= 0.34
    # a door leaf or arc crossing a face line is a few px of ink inside the gap: close those
    k = 5
    for i in range(len(solid)):
        if solid[i] and not solid[max(0, i - k) : i].all() and not solid[i + 1 : i + 1 + k].all():
            run = solid[max(0, i - k) : i + 1 + k]
            if run.mean() < 0.5:
                solid[i] = False
    runs, i = [], 0
    while i < len(s):
        if not solid[i]:
            j = i
            while j + 1 < len(s) and not solid[j + 1]:
                j += 1
            runs.append((float(s[i]), float(s[j]) + 1.0))
            i = j + 1
        else:
            i += 1
    return runs


def snap_doors(rd: dict, ink: np.ndarray, ppm: float, notes: Notes | None = None) -> dict:
    """each door moved and resized to the gap in its wall (0.5-1.6 m wide, within 0.4 m of where it was read)."""
    out = copy.deepcopy(rd)
    ws = _walls(out)
    n_snap = 0
    for o in out.get("doors") or []:
        if o.get("at") is None:
            continue
        p = _xy(o["at"])
        hit = _nearest_wall(ws, p, 0.3 * ppm)
        if hit is None:
            o["snapped"] = False
            continue
        w, s, _ = hit
        a, b = _xy(w["a"]), _xy(w["b"])
        u = (b - a) / np.linalg.norm(b - a)
        cand = []
        # a gap far narrower or wider than the door as read is something else (a frame post or a leaf splitting the
        # opening, two openings run together); a width a close-up confirmed is held tighter
        read_w = float(o.get("width_px") or 0)
        lo, hi = (0.85, 1.2) if o.get("width_seen") else (0.7, 1.4)
        for g0, g1 in _gaps(ink, w, s - 1.2 * ppm, s + 1.2 * ppm):
            width = g1 - g0
            mid = (g0 + g1) / 2
            if read_w > 0 and not lo * read_w <= width <= hi * read_w:
                continue
            if 0.5 * ppm <= width <= 1.7 * ppm and abs(mid - s) <= 0.4 * ppm + width / 2:
                cand.append((abs(mid - s), g0, g1))
        o["wall_index"] = ws.index(w)
        if not cand:
            o["at"] = list(a + u * s)  # on the wall line at least
            o["snapped"] = False
            continue
        _, g0, g1 = min(cand)
        o["at"] = list(a + u * (g0 + g1) / 2)
        o["width_px"] = g1 - g0
        o["a"], o["b"] = list(a + u * g0), list(a + u * g1)
        o["snapped"] = True
        n_snap += 1
    if notes:
        notes.add("doors", f"{n_snap} of {len(out.get('doors') or [])} doors moved to the gap in their wall")
    return out


def place_windows(rd: dict, ppm: float) -> dict:
    """each window put on the line of its wall (the nearest within 0.4 m), clipped to the wall."""
    out = copy.deepcopy(rd)
    ws = _walls(out)
    for o in out.get("windows") or []:
        a0, b0 = _xy(o["a"]), _xy(o["b"])
        hit = _nearest_wall(ws, (a0 + b0) / 2, 0.4 * ppm)
        if hit is None:
            continue
        w = hit[0]
        a, b = _xy(w["a"]), _xy(w["b"])
        L = float(np.linalg.norm(b - a))
        u = (b - a) / L
        s0, s1 = sorted((float(np.dot(a0 - a, u)), float(np.dot(b0 - a, u))))
        s0, s1 = max(0.0, s0), min(L, s1)
        if s1 - s0 > 0.1 * ppm:
            o["a"], o["b"] = list(a + u * s0), list(a + u * s1)
            o["wall_index"] = ws.index(w)
    return out


# ---- 4. rooms ------------------------------------------------------------------------------------------------------
def rebuild_rooms(rd: dict, size: tuple[int, int], ppm: float, notes: Notes | None = None) -> dict:
    """room polygons from the snapped walls (doors closed), each free space given to the read room it overlaps."""
    out = copy.deepcopy(rd)
    w, h = size
    f = min(1.0, 2400 / max(w, h))  # work at most 2400 px wide
    W, H = max(1, round(w * f)), max(1, round(h * f))
    bar = np.zeros((H, W), np.uint8)
    for wl in _walls(out):
        if "rail" in str(wl.get("type", "")).lower():
            continue
        t = max(2, round(float(wl.get("thickness_px") or 6) * f))
        p, q = (np.array(wl["a"]) * f).round().astype(int), (np.array(wl["b"]) * f).round().astype(int)
        cv2.line(bar, tuple(int(v) for v in p), tuple(int(v) for v in q), 1, t)
    free = (bar == 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(free, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    rooms = [r for r in out.get("rooms") or [] if len(r.get("polygon") or []) >= 3]
    masks = {}
    for i, r in enumerate(rooms):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(r["polygon"], float) * f).astype(np.int32)], 1)
        masks[i] = m.astype(bool)
    owner = np.full((H, W), -1, np.int32)
    for c in range(1, n):
        if c in border:
            continue
        comp = lab == c
        area = int(comp.sum())
        if area < (0.3 * ppm * f) ** 2:
            continue
        cands = [
            i
            for i, m in masks.items()
            if not rooms[i].get("outdoor")
            and (ov := int((m & comp).sum())) > 0
            and (ov > 0.15 * m.sum() or ov > 0.5 * area)
        ]
        if not cands:
            continue
        if len(cands) == 1:
            owner[comp] = cands[0]
            continue
        ys, xs = np.nonzero(comp)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        best_d = np.full((y1 - y0, x1 - x0), np.inf)
        best_i = np.full((y1 - y0, x1 - x0), -1, np.int32)
        # a read room drawn inside another (a walk-in closet inside the bedroom outline) wins the floor both claim:
        # the larger room goes first and later ones take the ties. A stair is a thing in a room, so it goes first.
        stair = lambda i: "stair" in str(rooms[i].get("type", "")).lower() or "stair" in str(rooms[i].get("id", ""))
        for i in sorted(cands, key=lambda i: (not stair(i), -int(masks[i].sum()))):
            d = cv2.distanceTransform((~masks[i][y0:y1, x0:x1]).astype(np.uint8), cv2.DIST_L2, 3)
            better = d <= best_d
            best_d[better], best_i[better] = d[better], i
        sub = comp[y0:y1, x0:x1]
        owner[y0:y1, x0:x1][sub] = best_i[sub]
    taken: list[Polygon] = []
    rebuilt = 0
    for i, r in enumerate(rooms):
        old = Polygon(r["polygon"]).buffer(0)
        m = (owner == i).astype(np.uint8)
        poly = None
        if m.any():
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            parts = []
            for c in cs:
                c = cv2.approxPolyDP(c, 1.2, True)
                if len(c) >= 3 and cv2.contourArea(c) >= (0.2 * ppm * f) ** 2:
                    parts.append(Polygon((c[:, 0, :].astype(float) + 0.5) / f).buffer(0))
            if len(parts) > 1:  # the largest part, and any other floor the read room mostly covers
                parts.sort(key=lambda g: -g.area)
                parts = parts[:1] + [g for g in parts[1:] if g.intersection(old).area >= 0.6 * g.area]
            if parts:
                # one room split by a wall drawn inside it (a shower screen, a partition): the parts are joined
                # across that wall, so the room keeps its whole floor
                poly = unary_union(parts)
                if poly.geom_type == "MultiPolygon":
                    d = 0.15 * ppm
                    poly = poly.buffer(d, join_style="mitre").buffer(-d, join_style="mitre").intersection(old.buffer(d))
        if poly is not None and not poly.is_empty and old.area > 0 and 0.5 <= poly.area / old.area <= 1.8:
            r["polygon_read"] = r["polygon"]
            rebuilt += 1
        else:  # keep the read polygon, minus the walls
            walls = unary_union(
                [LineString([wl["a"], wl["b"]]).buffer(float(wl.get("thickness_px") or 6) / 2) for wl in _walls(out)]
            )
            poly = old.difference(walls) if not walls.is_empty else old
        for t in taken:
            poly = poly.difference(t)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.is_empty or poly.area < 1:
            continue
        poly = poly.simplify(0.8)
        taken.append(poly)
        r["polygon"] = [[round(x, 1), round(y, 1)] for x, y in list(poly.exterior.coords)[:-1]]
    if notes:
        notes.add("rooms", f"{rebuilt} of {len(rooms)} room polygons rebuilt from the snapped walls")
    return out


# ---- 5. scale ------------------------------------------------------------------------------------------------------
NUM = re.compile(r"^\D{0,3}(\d{3,5})\D{0,3}$")


def dims_from_text(items: list[dict]) -> list[dict]:
    """printed dimension numbers (mm, 300-30000) from a text layer: [{value_m, at}]."""
    out = []
    for t in items:
        m = NUM.match(str(t.get("text", "")).strip())
        if m and 300 <= int(m.group(1)) <= 30000:
            out.append({"value_m": int(m.group(1)) / 1000, "at": (float(t["x"]), float(t["y"]))})
    return out


def _spans(rd: dict, at: Pt, horizontal: bool, kinds: tuple[int, ...] = (0, 1, 2)) -> list[float]:
    """candidate lengths a dimension printed at `at` may measure: face-to-face, centre-to-centre and outer spans
    between two walls across that direction, centred on the text (a dimension's number sits mid-span)."""
    lines = []
    for w in _walls(rd):
        a, b = _xy(w["a"]), _xy(w["b"])
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            continue
        vertical = abs(d[0]) < 0.1 * L
        if horizontal != vertical:  # a horizontal dimension measures between vertical walls
            continue
        c = float((a[0] + b[0]) / 2) if horizontal else float((a[1] + b[1]) / 2)
        lines.append((c, float(w.get("thickness_px") or 0) / 2))
    x = at[0] if horizontal else at[1]
    out = []
    for i, (c1, t1) in enumerate(lines):
        for c2, t2 in lines[i + 1 :]:
            (lo, tl), (hi, th) = sorted([(c1, t1), (c2, t2)])
            if hi - lo < 5 or abs((lo + hi) / 2 - x) > 0.2 * (hi - lo):
                continue
            cand = [hi - lo, (hi - th) - (lo + tl), (hi + th) - (lo - tl)]  # centres, inner faces, outer faces
            out += [cand[k] for k in kinds]
    return out


def measure_scale(
    rd: dict, dims: list[dict], prior: float | None, notes: Notes | None = None
) -> tuple[float | None, dict]:
    """px per metre from printed dimensions matched to wall spans; then printed areas; then the model's guess."""
    info: dict[str, Any] = {"method": None, "prior": prior}
    if prior and dims:
        votes, by_kind = [], []  # per dimension: all candidate scales, and those of each convention
        for d in dims:
            ks = []
            for kind in (0, 1, 2):
                spans = [s for horizontal in (True, False) for s in _spans(rd, d["at"], horizontal, (kind,))]
                ks.append([s / d["value_m"] for s in spans if abs(s / d["value_m"] / prior - 1) <= 0.12])
            if any(ks):
                votes.append([v for k in ks for v in k])
                by_kind.append(ks)
        if len(votes) >= 2:
            allv = np.array([v for vs in votes for v in vs])
            # the value most dimensions agree with (each counts once, its candidate nearest the mode). With three
            # candidate spans per wall pair (centres, inner faces, outer faces) chance agreements are common, so
            # values within one vote of the best (when five or more agree) are near-ties: the one a single
            # convention explains best wins (a sheet dimensions mostly one way), then the one nearest the model's
            # own reading of the numbers.
            grid = np.linspace(prior * 0.88, prior * 1.12, 481)

            def near(vs: list[float], g: float) -> bool:
                return any(abs(v / g - 1) <= 0.008 for v in vs)

            support = np.array([sum(near(vs, g) for vs in votes) for g in grid])
            slack = 1 if support.max() >= 5 else 0  # with few dimensions one vote is the whole difference
            ties = [i for i in range(len(grid)) if support[i] >= support.max() - slack]
            one_way = {i: max(sum(near(ks[k], grid[i]) for ks in by_kind) for k in range(3)) for i in ties}
            best = max(one_way.values())
            g = min((grid[i] for i in ties if one_way[i] >= best - 1), key=lambda g: abs(g / prior - 1))
            agree = [min(vs, key=lambda v: abs(v - g)) for vs in votes if any(abs(v / g - 1) <= 0.008 for v in vs)]
            if len(agree) >= max(2, round(0.4 * len(votes))):
                k = float(np.median(agree))
                info.update(
                    method="dimensions", px_per_m=round(k, 3), agree=len(agree), of=len(votes), candidates=len(allv)
                )
                if notes:
                    notes.add("scale", f"{k:.2f} px/m from {len(agree)} of {len(votes)} printed dimensions")
                return k, info
    # printed room areas: a check on the scale (they are rounded and loosely bounded: +-2.5% per room on CubiCasa),
    # the scale itself only when nothing else gives one
    pairs = []
    for r in rd.get("rooms") or []:
        a = r.get("printed_area_m2")
        if isinstance(a, int | float) and a > 1 and len(r.get("polygon") or []) >= 3:
            px = Polygon(r["polygon"]).buffer(0).area
            if px > 0:
                pairs.append(math.sqrt(px / a))
    k_area = None
    if len(pairs) >= 3:
        k0 = float(np.median(pairs))
        near = [p for p in pairs if abs(p / k0 - 1) <= 0.04]
        if len(near) >= max(3, len(pairs) // 2):
            k_area = float(np.median(near))
            info.update(areas_px_per_m=round(k_area, 3), areas_agree=len(near), areas_of=len(pairs))
    if prior:
        info.update(method="model", px_per_m=prior)
        if k_area and abs(k_area / prior - 1) > 0.04:
            info["areas_disagree_pct"] = round(100 * (k_area / prior - 1), 1)
        if notes:
            notes.add(
                "scale", "no printed dimensions matched the walls: the model's estimate is used (it reads them too)"
            )
        return prior, info
    if k_area:
        info.update(method="areas", px_per_m=round(k_area, 3))
        if notes:
            notes.add("scale", f"{k_area:.2f} px/m from printed room areas (no dimensions, no model estimate)")
        return k_area, info
    info.update(method=None, px_per_m=None)
    return None, info


def ink_mask(gray: np.ndarray) -> np.ndarray:
    return V.ink_of(gray)


def extend_to_doors(rd: dict, ppm: float) -> dict:
    """a door read just past the free end of a wall (models stop a wall where its door begins) lengthens that wall
    to hold the door; `junctions` then closes it onto the wall it meets."""
    out = copy.deepcopy(rd)
    ws = _walls(out)
    for o in out.get("doors") or []:
        if o.get("at") is None:
            continue
        p = _xy(o["at"])
        half = float(o.get("width_px") or 0.85 * ppm) / 2
        if any(_holds(w, p, 0.1 * ppm) for w in ws):
            continue
        best = None
        for w in ws:
            a, b = _xy(w["a"]), _xy(w["b"])
            L = float(np.linalg.norm(b - a))
            if L < 1e-6:
                continue
            u = (b - a) / L
            s = float(np.dot(p - a, u))
            off = abs(float(u[0] * (p - a)[1] - u[1] * (p - a)[0]))
            if off > float(w.get("thickness_px") or 6) / 2 + 0.1 * ppm:
                continue
            beyond = -s if s < 0 else s - L if s > L else 0.0
            if 0 < beyond <= half + 0.3 * ppm and (best is None or beyond < best[0]):
                best = (beyond, w, s, a, u)
        if best:
            _, w, s, a, u = best
            if s < 0:
                w["a"] = list(a + u * (s - half))
            else:
                w["b"] = list(a + u * (s + half))
    return out


def walls_for_doors(rd: dict, ppm: float, notes: Notes | None = None) -> dict:
    """a door read where no wall was read gets the wall it sits in: along the axis on which walls stand close on
    both sides of it, from one to the other (models sometimes report the door of a short wall and not the wall).
    A door read a little off the line of a wall that stops short of it (up to 0.5 m across) is moved onto that
    line, and the wall continues through it to the next wall."""
    out = copy.deepcopy(rd)
    ws = _walls(out)
    added = 0
    ts = sorted(float(w.get("thickness_px") or 0) for w in ws if w.get("thickness_px"))
    t_in = ts[len(ts) // 4] if ts else 0.1 * ppm  # a thin wall of this drawing

    def span(p: np.ndarray, u: np.ndarray, half: float) -> tuple[float, np.ndarray, np.ndarray] | None:
        ends = []
        for sgn in (1, -1):
            d = u * sgn
            hit = None
            for w in ws:
                a, b = _xy(w["a"]), _xy(w["b"])
                L = float(np.linalg.norm(b - a))
                if L < 1e-6:
                    continue
                x = _line_x(p, d, a, b - a)
                cands = []
                if x is not None:
                    on = float(np.dot(x - a, (b - a) / L))
                    if -0.05 * ppm <= on <= L + 0.05 * ppm:
                        cands.append(x)
                else:  # a wall on the same line: its nearer end stops the ray
                    off = abs(float(d[0] * (a - p)[1] - d[1] * (a - p)[0]))
                    if off <= max(2.0, float(w.get("thickness_px") or 0) / 2):
                        cands += [a, b]
                for x in cands:
                    t = float(np.dot(x - p, d))
                    if half * 0.8 <= t <= half + 1.2 * ppm and (hit is None or t < hit[0]):
                        hit = (t, x)
            ends.append(hit)
        if all(ends):
            return (ends[0][0] + ends[1][0], ends[0][1], ends[1][1])  # type: ignore[index]
        return None

    for o in out.get("doors") or []:
        if o.get("at") is None:
            continue
        p = _xy(o["at"])
        if _nearest_wall(ws, p, 0.15 * ppm) is not None:
            continue
        half = float(o.get("width_px") or 0.85 * ppm) / 2
        best = None
        for u in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
            sp = span(p, u, half)
            if sp and (best is None or sp[0] < best[0]):
                best = (*sp, p)
        if best is None:  # off the line of a wall that stops short of the door
            for w in ws:
                a, b = _xy(w["a"]), _xy(w["b"])
                L = float(np.linalg.norm(b - a))
                if L < 1e-6:
                    continue
                u = (b - a) / L
                t = float(np.dot(p - a, u))
                off = abs(float(u[0] * (p - a)[1] - u[1] * (p - a)[0]))
                beyond = -t if t < 0 else t - L
                if not (off <= 0.5 * ppm and 0 < beyond <= 1.5 * ppm):
                    continue
                q = a + u * t
                sp = span(q, u, half)
                if sp and (best is None or off < float(np.linalg.norm(best[3] - p))):
                    best = (*sp, q)
        if best:
            ws.append({"a": list(best[2]), "b": list(best[1]), "thickness_px": t_in, "type": "interior",
                       "sure": False, "added_for_door": True})  # fmt: skip
            o["at"] = [float(best[3][0]), float(best[3][1])]
            added += 1
    out["walls"] = ws
    if notes and added:
        notes.add("walls", f"{added} walls added where a door was read without its wall")
    return out


def _holds(w: dict, p: np.ndarray, reach: float) -> bool:
    a, b = _xy(w["a"]), _xy(w["b"])
    L = float(np.linalg.norm(b - a))
    if L < 1e-6:
        return False
    u = (b - a) / L
    s = float(np.dot(p - a, u))
    off = abs(float(u[0] * (p - a)[1] - u[1] * (p - a)[0]))
    return -0.02 * L <= s <= 1.02 * L and off <= float(w.get("thickness_px") or 6) / 2 + reach


def merge_collinear(rd: dict, ppm: float) -> dict:
    """collinear walls joined across a gap that holds a door (models split a wall at its doors; the contract puts an
    opening inside one wall), and across hairline gaps."""
    out = copy.deepcopy(rd)
    doors = [_xy(o["at"]) for o in out.get("doors") or [] if o.get("at") is not None]
    changed = True
    while changed:
        changed = False
        ws = _walls(out)
        for i, w in enumerate(ws):
            a1, b1 = _xy(w["a"]), _xy(w["b"])
            L1 = float(np.linalg.norm(b1 - a1))
            if L1 < 1e-6:
                continue
            u = (b1 - a1) / L1
            for v in ws[i + 1 :]:
                a2, b2 = _xy(v["a"]), _xy(v["b"])
                L2 = float(np.linalg.norm(b2 - a2))
                if L2 < 1e-6 or abs(float(np.dot(u, (b2 - a2) / L2))) < 0.999:
                    continue
                t1, t2 = float(w.get("thickness_px") or 6), float(v.get("thickness_px") or 6)
                if max(t1, t2) > 2 * min(t1, t2):  # a wall and a thin line in line with it are not one wall
                    continue
                n = np.array([-u[1], u[0]])
                if max(abs(float(np.dot(a2 - a1, n))), abs(float(np.dot(b2 - a1, n)))) > max(t1, t2) / 2 + 2:
                    continue
                s2 = sorted((float(np.dot(a2 - a1, u)), float(np.dot(b2 - a1, u))))
                gap0, gap1 = (L1, s2[0]) if s2[0] >= L1 else (s2[1], 0.0) if s2[1] <= 0 else (0.0, 0.0)
                gap = gap1 - gap0
                if gap > 1.8 * ppm:
                    continue
                if gap > 0.1 * ppm:
                    mid = a1 + u * (gap0 + gap1) / 2
                    if not any(
                        np.linalg.norm(d - mid) <= gap / 2 + 0.1 * ppm and abs(float(np.dot(d - a1, n))) <= max(t1, t2)
                        for d in doors
                    ):
                        continue
                lo, hi = min(0.0, s2[0]), max(L1, s2[1])
                w["a"], w["b"] = list(a1 + u * lo), list(a1 + u * hi)
                w["thickness_px"] = (t1 * L1 + t2 * L2) / (L1 + L2)
                w["snapped"] = bool(w.get("snapped")) and bool(v.get("snapped"))
                out["walls"].remove(v)
                changed = True
                break
            if changed:
                break
    return out
