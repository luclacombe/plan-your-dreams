"""Score a plan reading against ground truth (a drawn sheet's truth file, or a converted held-out plan).

The reading's metre frame has its own origin, so the two plans are first aligned by translation only (best wall
overlap near the alignment of their bounding boxes); scale and rotation errors are left in, on purpose, since a
wrong scale is a wrong plan. Then:

- wall IoU: wall footprints rasterized at 2 cm;
- openings: matched by centre (within half the true width, at least 0.3 m); precision, recall, and recall per
  kind group (doors, windows, passages); kind accuracy among matches;
- door swing: a matched door is right when its hinge and its leaf tip at 90 degrees are within 0.25 m of the truth;
- scale error: relative error of px per metre;
- rooms: matched by polygon IoU > 0.5; recall, mean relative area error, kind accuracy.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from plan_your_dreams.core import geom

GRID = 0.02
GROUPS = {
    "door": "doors",
    "front_door": "doors",
    "double_door": "doors",
    "window": "windows",
    "glass_door": "windows",
    "opening": "passages",
    "sliding_door": "passages",
}


def _wall_shapes(plan: dict) -> list[Polygon]:
    from plan_your_dreams.synth.layout import wall_shapes

    return [p for p in wall_shapes(plan) if not p.is_empty]


def _raster(
    polys: list[Polygon], origin: tuple[float, float], size: tuple[int, int], shift: tuple[float, float]
) -> np.ndarray:
    img = np.zeros(size, np.uint8)
    ox, oy = origin
    for p in polys:
        pts = np.array([((x + shift[0] - ox) / GRID, (y + shift[1] - oy) / GRID) for x, y in p.exterior.coords])
        cv2.fillPoly(img, [np.round(pts).astype(np.int32)], 1)
    return img.astype(bool)


def align(pred: dict, truth: dict) -> tuple[tuple[float, float], float]:
    """(dx, dy) that moves pred onto truth, and the wall IoU there."""
    pw, tw = _wall_shapes(pred), _wall_shapes(truth)
    if not pw or not tw:
        return (0.0, 0.0), 0.0
    pb = np.array([p.bounds for p in pw])
    tb = np.array([p.bounds for p in tw])
    pmin, tmin = pb[:, :2].min(0), tb[:, :2].min(0)
    pmax, tmax = pb[:, 2:].max(0), tb[:, 2:].max(0)
    # start from the bounding boxes' centres, then search around it
    d0 = ((tmin + tmax) / 2) - ((pmin + pmax) / 2)
    lo = np.minimum(tmin, pmin + d0) - 1.0
    hi = np.maximum(tmax, pmax + d0) + 1.0
    size = (int((hi[1] - lo[1]) / GRID) + 1, int((hi[0] - lo[0]) / GRID) + 1)
    T = _raster(tw, (lo[0], lo[1]), size, (0, 0))
    best = (0.0, (float(d0[0]), float(d0[1])))
    for step, reach in ((0.1, 0.6), (0.02, 0.1)):
        cx, cy = best[1]
        for dx in np.arange(-reach, reach + 1e-9, step):
            for dy in np.arange(-reach, reach + 1e-9, step):
                P = _raster(pw, (lo[0], lo[1]), size, (cx + dx, cy + dy))
                inter, union = np.logical_and(P, T).sum(), np.logical_or(P, T).sum()
                iou = inter / union if union else 0.0
                if iou > best[0]:
                    best = (float(iou), (float(cx + dx), float(cy + dy)))
    return best[1], best[0]


def _centre(plan: dict, o: dict) -> tuple[float, float]:
    w = geom.walls_by_id(plan)[o["wall"]]
    return geom.along(w, o["at"])


def score(pred: dict, truth_plan: dict, truth_px_per_m: float | None = None) -> dict[str, Any]:
    (dx, dy), iou = align(pred, truth_plan)
    out: dict[str, Any] = {"wall_iou": round(iou, 4), "shift": [round(dx, 3), round(dy, 3)]}
    sp = pred.get("source", {}).get("px_per_m")
    out["scale_error"] = round(abs(sp / truth_px_per_m - 1), 4) if sp and truth_px_per_m else None

    # openings
    pw, tw = geom.walls_by_id(pred), geom.walls_by_id(truth_plan)
    pc = [(o, geom.add(_centre(pred, o), (dx, dy))) for o in pred["openings"] if o["wall"] in pw]
    tc = [(o, _centre(truth_plan, o)) for o in truth_plan["openings"] if o["wall"] in tw]
    pairs = []
    for i, (to, tp) in enumerate(tc):
        for j, (_po, pp) in enumerate(pc):
            d = math.dist(tp, pp)
            if d <= max(0.3, to["width"] / 2):
                pairs.append((d, i, j))
    pairs.sort()
    ti_used, pj_used, matches = set(), set(), []
    for _, i, j in pairs:
        if i not in ti_used and j not in pj_used:
            ti_used.add(i)
            pj_used.add(j)
            matches.append((tc[i][0], pc[j][0]))
    out["openings"] = {"true": len(tc), "found": len(pc), "matched": len(matches)}
    out["opening_precision"] = round(len(matches) / len(pc), 4) if pc else None
    out["opening_recall"] = round(len(matches) / len(tc), 4) if tc else None
    rec: dict[str, list[int]] = {}
    for i, (to, _) in enumerate(tc):
        g = GROUPS[to["kind"]]
        rec.setdefault(g, [0, 0])
        rec[g][1] += 1
        rec[g][0] += i in ti_used
    out["recall_by_kind"] = {g: round(a / b, 4) for g, (a, b) in sorted(rec.items())}
    out["opening_kind_accuracy"] = (
        round(sum(t["kind"] == p["kind"] for t, p in matches) / len(matches), 4) if matches else None
    )
    # door swings
    ok, n = 0, 0
    for t, p in matches:
        if "door" not in t or t["kind"] == "double_door":
            continue
        n += 1
        tl = geom.door_leaf(truth_plan, t, 90)
        pl = geom.door_leaf(pred, p, 90) if "door" in p and p["kind"] in geom.DOOR_KINDS else None
        if tl and pl and pl.width:
            ph, pt = geom.add(pl.hinge, (dx, dy)), geom.add(pl.tip, (dx, dy))
            ok += math.dist(ph, tl.hinge) <= 0.25 and math.dist(pt, tl.tip) <= 0.25
    out["door_swing_accuracy"] = round(ok / n, 4) if n else None
    out["doors_scored"] = n

    # rooms
    tr = [(r, Polygon(r["polygon"])) for r in truth_plan["rooms"]]
    pr = [(r, translate(Polygon(r["polygon"]).buffer(0), dx, dy)) for r in pred["rooms"]]
    rm = []
    for r, tp in tr:
        best = max(
            ((tp.intersection(pp).area / tp.union(pp).area, q) for q, pp in pr), default=(0.0, None), key=lambda x: x[0]
        )
        if best[0] > 0.5 and best[1] is not None:
            rm.append((r, best[1], tp.area))
    out["rooms"] = {"true": len(tr), "found": len(pr), "matched": len(rm)}
    out["room_recall"] = round(len(rm) / len(tr), 4) if tr else None
    out["room_area_error"] = (
        round(float(np.mean([abs(Polygon(p["polygon"]).area / a - 1) for _, p, a in rm])), 4) if rm else None
    )
    out["room_kind_accuracy"] = round(sum(t["kind"] == p["kind"] for t, p, _ in rm) / len(rm), 4) if rm else None
    return out


SUMMARY = (
    "wall_iou",
    "opening_precision",
    "opening_recall",
    "opening_kind_accuracy",
    "door_swing_accuracy",
    "scale_error",
    "room_recall",
    "room_area_error",
    "room_kind_accuracy",
)


def summarize(per_sheet: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """means over sheets (scale error also as median and max), counts pooled for openings."""
    rows = [r for r in per_sheet.values() if "error" not in r]
    out: dict[str, Any] = {"sheets": len(per_sheet), "failed": len(per_sheet) - len(rows)}
    for k in SUMMARY:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    se = [r["scale_error"] for r in rows if r.get("scale_error") is not None]
    if se:
        out["scale_error_median"] = round(float(np.median(se)), 4)
        out["scale_error_max"] = round(float(np.max(se)), 4)
        out["scale_within_2pct"] = round(sum(e <= 0.02 for e in se) / len(se), 4)
    t = sum(r["openings"]["true"] for r in rows)
    f = sum(r["openings"]["found"] for r in rows)
    m = sum(r["openings"]["matched"] for r in rows)
    out["openings_pooled"] = {
        "true": t,
        "found": f,
        "matched": m,
        "precision": round(m / f, 4) if f else None,
        "recall": round(m / t, 4) if t else None,
    }
    kinds: dict[str, list[float]] = {}
    for r in rows:
        for g, v in r["recall_by_kind"].items():
            kinds.setdefault(g, []).append(v)
    out["recall_by_kind"] = {g: round(float(np.mean(v)), 4) for g, v in sorted(kinds.items())}
    return out
