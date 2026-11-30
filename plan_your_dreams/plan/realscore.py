"""Score a plan reading against real-drawing truth, element by element, in the drawing's own pixels.

The metrics are those of the first model probe, so numbers compare with it:

- walls: precision and recall of the wall footprints at 15 cm (and at 5 cm, which shows positional accuracy);
- rooms: for every true room, the best polygon IoU among the read rooms (mean), and the share above 0.5;
- doors: matched by centre within 0.5 m (precision, recall); among matched doors, how many join the right rooms;
- glazing: the share of true glazing (windows and glass doors) within 0.25 m of read glazing;
- invented windows: read windows farther than 0.3 m from any true exterior wall or window;
- columns (centre within 0.35 m), shafts (box IoU >= 0.3), beams (box IoU >= 0.2), lowered ceilings (by room);
- fixtures by group (vocab.FIXTURE_GROUP), matched within 0.3 m; light points by kind within 0.5 m;
- scale error of the reading's px per metre.

Everything is first turned into one shape, a "px plan", whatever it came from: a model's raw reading (the probe's
JSON), a plan.json (through its `source` transform) or a truth file (a PlanSpec in metres and its affine). A metric
is None when the truth does not annotate that kind of element (`annotated` in the truth file).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from plan_your_dreams.core import geom
from plan_your_dreams.plan import vocab

GLASS_DOORS = {"glass_door", "sliding_door"}
DOORS = {"door", "front_door", "double_door", "sliding_door", "glass_door", "opening"}
ALL = ["walls", "doors", "windows", "rooms", "columns", "beams", "shafts", "lowered", "fixtures", "lights"]
CC_GROUPS = ["toilet", "sink", "shower", "bathtub", "kitchen", "hob", "fridge", "laundry", "dishwasher", "fireplace"]

# the eval gate (docs/specs/01-plan-reading.md, Evaluation): no end-to-end claim until the real set passes
GATES = {
    "wall_precision": 0.95,
    "wall_recall": 0.95,
    "door_precision": 0.9,  # after the confirm step
    "door_recall": 0.9,  # after the confirm step
    "room_iou": 0.9,
    "invented_windows": 0,  # at most
    "column_recall": 1.0,
    "shaft_recall": 1.0,
}


# ---- one shape for everything ----------------------------------------------------------------------------------------
def _box(b: Any) -> list[float] | None:
    try:
        x0, y0, x1, y1 = (float(v) for v in b[:4])
    except (TypeError, ValueError, IndexError):
        return None
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _pt(p: Any) -> tuple[float, float] | None:
    try:
        return (float(p[0]), float(p[1]))
    except (TypeError, ValueError, IndexError):
        return None


def empty(px_per_m: float | None = None, size: tuple[int, int] | None = None) -> dict[str, Any]:
    return {
        "px_per_m": px_per_m,
        "size": size,
        "walls": [],  # {a, b, t (px), kind}
        "doors": [],  # {at, w (px), between [room ids], kind}
        "windows": [],  # {a, b}
        "rooms": [],  # {id, kind, polygon, outdoor}
        "columns": [],  # boxes [x0, y0, x1, y1]
        "beams": [],
        "shafts": [],
        "lowered": [],  # room ids
        "fixtures": [],  # {kind, group, box, room}
        "lights": [],  # {kind, at, room}
    }


def from_reading(d: dict) -> dict[str, Any]:
    """a model's raw reading (the probe's JSON shape, image px, y down)."""
    out = empty((d.get("scale") or {}).get("px_per_m"))
    for w in d.get("walls") or []:
        a, b = _pt(w.get("a")), _pt(w.get("b"))
        if a and b:
            out["walls"].append(
                {"a": a, "b": b, "t": float(w.get("thickness_px") or 6), "kind": vocab.wall_kind(w.get("type", ""))}
            )
    for o in d.get("doors") or []:
        at = _pt(o.get("at"))
        if at:
            out["doors"].append(
                {
                    "at": at,
                    "w": float(o.get("width_px") or 0) or None,
                    "between": [str(x) for x in (o.get("between") or [])],
                    "kind": vocab.door_kind(o.get("kind", "")),
                }
            )
    for o in d.get("windows") or []:
        a, b = _pt(o.get("a")), _pt(o.get("b"))
        if a and b:
            out["windows"].append({"a": a, "b": b})
    for r in d.get("rooms") or []:
        poly = [p for p in (_pt(q) for q in r.get("polygon") or []) if p]
        if len(poly) >= 3:
            out["rooms"].append(
                {
                    "id": str(r.get("id", "")),
                    "kind": vocab.room_kind(r.get("type", ""), r.get("id", "")),
                    "polygon": poly,
                    "outdoor": bool(r.get("outdoor")),
                }
            )
    for k in ("columns", "beams", "shafts"):
        out[k] = [b for b in (_box(x) for x in d.get(k) or []) if b]
    out["lowered"] = [str(x.get("room", "")) for x in d.get("lowered_ceilings") or [] if isinstance(x, dict)]
    for f in d.get("fixtures") or []:
        b, kind = _box(f.get("box")), vocab.fixture_kind(f.get("kind", ""))
        if b and kind:
            if kind in vocab.STRUCTURE:  # a column reported as a fixture still counts as a column
                out[kind + "s"].append(b)
                continue
            out["fixtures"].append(
                {"kind": kind, "group": vocab.FIXTURE_GROUP.get(kind), "box": b, "room": f.get("room")}
            )
    for p in d.get("light_points") or []:
        at = _pt(p.get("at"))
        if at:
            out["lights"].append({"kind": vocab.light_kind(p.get("kind", "")), "at": at, "room": p.get("room")})
    return out


def _from_metres(plan: dict, to_px: Any, px_per_m: float, size: Any) -> dict[str, Any]:
    out = empty(px_per_m, size)
    walls = geom.walls_by_id(plan)
    for w in plan.get("walls", []):
        out["walls"].append({"a": to_px(w["a"]), "b": to_px(w["b"]), "t": w["thickness"] * px_per_m, "kind": w["kind"]})
    for o in plan.get("openings", []):
        if o["wall"] not in walls:
            continue
        a, b = geom.opening_ends(plan, o)
        if o["kind"] == "window":
            out["windows"].append({"a": to_px(a), "b": to_px(b)})
            continue
        j = o.get("x_between") or list(geom.rooms_joined(plan, o).values())
        out["doors"].append(
            {
                "at": to_px(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)),
                "w": o["width"] * px_per_m,
                "between": j,
                "kind": o["kind"],
                "a": to_px(a),
                "b": to_px(b),
            }
        )
    storey = (plan.get("storey") or {}).get("ceiling_height") or 2.6
    for r in plan.get("rooms", []):
        out["rooms"].append(
            {
                "id": r["id"],
                "kind": r.get("kind", "other"),
                "polygon": [to_px(q) for q in r["polygon"]],
                "outdoor": bool(r.get("outdoor")),
            }
        )
        if r.get("ceiling_height") and r["ceiling_height"] < storey - 0.05:
            out["lowered"].append(r["id"])
    # x_structure: columns, beams and shafts reader v2 found outside any room (in a wall, outdoors); still read
    for f in [*plan.get("fixtures", []), *plan.get("x_structure", [])]:
        cs = [to_px(c) for c in geom.box_corners(f["box"])]
        b = [min(c[0] for c in cs), min(c[1] for c in cs), max(c[0] for c in cs), max(c[1] for c in cs)]
        if f["kind"] in vocab.STRUCTURE:
            out[f["kind"] + "s"].append(b)
        else:
            out["fixtures"].append(
                {"kind": f["kind"], "group": vocab.FIXTURE_GROUP.get(f["kind"]), "box": b, "room": f.get("room")}
            )
    for p in plan.get("points", []):
        if p["kind"] in ("ceiling_light", "wall_light"):
            out["lights"].append({"kind": p["kind"], "at": to_px(p["at"]), "room": p.get("room")})
    return out


def from_truth(truth: dict) -> dict[str, Any]:
    """a truth file: PlanSpec in metres and the affine metres -> image px."""
    (a, b, c), (d, e, f) = truth["affine"]
    return _from_metres(
        truth["plan"],
        lambda q: (a * q[0] + b * q[1] + c, d * q[0] + e * q[1] + f),
        float(truth["px_per_m"]),
        truth.get("size"),
    )


def plan_to_px(plan: dict, size: tuple[int, int] | None = None) -> Any:
    """plan metres -> the pixels of the page it was read from (`source`: skew, origin, scale), as a function."""
    s = plan.get("source") or {}
    ppm = float(s.get("px_per_m") or 100.0)
    ox, oy = s.get("origin_px") or (0.0, 0.0)
    skew = math.radians(float(s.get("skew_deg") or 0.0))
    cx, cy = (size[0] / 2, size[1] / 2) if size else (0.0, 0.0)

    def to_px(q: Any) -> tuple[float, float]:
        x, y = ox + q[0] * ppm, oy - q[1] * ppm  # deskewed page px
        if not skew:
            return (x, y)
        # the page was turned clockwise by skew to read it (image y down): turn back counter-clockwise
        dx, dy = x - cx, y - cy
        return (cx + dx * math.cos(skew) + dy * math.sin(skew), cy - dx * math.sin(skew) + dy * math.cos(skew))

    return to_px


def from_plan(plan: dict, size: tuple[int, int] | None = None) -> dict[str, Any]:
    """a plan.json, back into the pixels of the page it was read from (`source`: skew, origin, scale)."""
    ppm = float((plan.get("source") or {}).get("px_per_m") or 100.0)
    return _from_metres(plan, plan_to_px(plan, size), ppm, size)


# ---- metrics -------------------------------------------------------------------------------------------------------
def _mask(walls: list[dict], size: tuple[int, int]) -> np.ndarray:
    m = Image.new("L", (int(size[0]), int(size[1])), 0)
    d = ImageDraw.Draw(m)
    for w in walls:
        d.line([tuple(w["a"]), tuple(w["b"])], fill=255, width=max(4, round(w["t"])))
    return np.asarray(m) > 0


def _region(mask: np.ndarray, region: Any) -> np.ndarray:
    if not region:
        return mask
    x0, y0, x1, y1 = (round(v) for v in region)
    r = np.zeros_like(mask)
    r[max(0, y0) : y1, max(0, x0) : x1] = True
    return mask & r


def _wall_scores(pred: dict, truth: dict, size: tuple[int, int], region: Any) -> dict[str, float]:
    g = _region(_mask([w for w in truth["walls"] if w["kind"] != "railing"], size), region)
    p = _region(_mask([w for w in pred["walls"] if w["kind"] != "railing"], size), region)
    if not p.any() or not g.any():
        return {"wall_precision": 0.0, "wall_recall": 0.0, "wall_precision_5cm": 0.0, "wall_recall_5cm": 0.0}
    dg = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 5)
    dp = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5)
    ppm = truth["px_per_m"]
    out = {}
    for tag, tol in (("", 0.15), ("_5cm", 0.05)):
        out[f"wall_precision{tag}"] = round(float((dg[p] <= tol * ppm).mean()), 3)
        out[f"wall_recall{tag}"] = round(float((dp[g] <= tol * ppm).mean()), 3)
    return out


def _iou(a: Polygon, b: Polygon) -> float:
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


def _poly(pts: list) -> Polygon | None:
    try:
        p = Polygon(pts).buffer(0)
    except (ValueError, TypeError):
        return None
    return p if p.area > 0 else None


def _outside(rid: str, rooms: dict[str, dict]) -> str:
    r = rooms.get(rid)
    return "outside" if rid in ("outside", "", None) or (r and r["outdoor"]) else rid


def score(pred: dict, truth: dict, annotated: list[str] | None = None, region: Any = None, groups: Any = None) -> dict:
    """per-sheet metrics: pred and truth are px plans (from_reading / from_plan / from_truth)."""
    ann = set(annotated or ALL)
    ppm = float(truth["px_per_m"])
    size = tuple(truth["size"]) if truth.get("size") else None
    if size is None:  # big enough for both
        xs = [q for w in truth["walls"] + pred["walls"] for q in (w["a"][0], w["b"][0])]
        ys = [q for w in truth["walls"] + pred["walls"] for q in (w["a"][1], w["b"][1])]
        size = (int(max(xs, default=10)) + 50, int(max(ys, default=10)) + 50)
    s: dict[str, Any] = {"n_walls": f"{len(pred['walls'])}/{len(truth['walls'])}"}
    s["scale_error_pct"] = round(100 * (pred["px_per_m"] / ppm - 1), 2) if pred.get("px_per_m") else None
    if "walls" in ann:
        s.update(_wall_scores(pred, truth, size, region))

    # rooms; and pred room id -> truth room id by overlap, for doors, ceilings and fixtures
    tr = {r["id"]: r for r in truth["rooms"]}
    pr = {r["id"]: r for r in pred["rooms"]}
    tpoly = {k: p for k, r in tr.items() if (p := _poly(r["polygon"]))}
    ppoly = {k: p for k, r in pr.items() if (p := _poly(r["polygon"]))}
    gmap: dict[str, str] = {}
    for k, p in ppoly.items():
        best = max(((p.intersection(t).area, tk) for tk, t in tpoly.items()), default=(0.0, None))
        if best[1] and best[0] > 0.3 * p.area:
            gmap[k] = best[1]
    if "rooms" in ann and tpoly:
        ious = [max((_iou(t, p) for p in ppoly.values()), default=0.0) for t in tpoly.values()]
        s["room_iou"] = round(float(np.mean(ious)), 3)
        s["room_recall_50"] = round(float(np.mean([i > 0.5 for i in ious])), 3)
        s["rooms_n"] = f"{len(ppoly)}/{len(tpoly)}"
        s["_room_ious"] = ious
        # open-plan spaces: the truth may split one space at a line nobody drew (CubiCasa does). Where several truth
        # rooms lie mostly inside one read room, score their union against it as well and keep the better of the two.
        merged = list(ious)
        keys = list(tpoly)
        for p in ppoly.values():
            inside = [i for i, k in enumerate(keys) if tpoly[k].intersection(p).area > 0.5 * tpoly[k].area]
            if len(inside) >= 2:
                u = unary_union([tpoly[keys[i]] for i in inside])
                v = _iou(u, p)
                for i in inside:
                    merged[i] = max(merged[i], v)
        s["room_iou_merged"] = round(float(np.mean(merged)), 3)
        s["_room_ious_merged"] = merged

    # doors
    if "doors" in ann:
        tdoors = [o for o in truth["doors"] if o["kind"] in DOORS]
        used: set[int] = set()
        tp = conn_ok = conn_n = 0
        for o in pred["doors"]:
            c = [(math.dist(o["at"], t["at"]), i) for i, t in enumerate(tdoors) if i not in used]
            if not c or min(c)[0] > 0.5 * ppm:
                continue
            i = min(c)[1]
            used.add(i)
            tp += 1
            if o["between"] and tdoors[i]["between"]:
                conn_n += 1
                got = {_outside(gmap.get(x, x), tr) for x in o["between"]}
                want = {_outside(x, tr) for x in tdoors[i]["between"]}
                conn_ok += got == want
        s.update(doors_true=len(tdoors), doors_read=len(pred["doors"]), doors_matched=tp)
        s["door_precision"] = round(tp / len(pred["doors"]), 3) if pred["doors"] else 0.0
        s["door_recall"] = round(tp / len(tdoors), 3) if tdoors else None
        s["door_rooms_right"] = round(conn_ok / conn_n, 3) if conn_n else None
        s.update(_door_rooms_n=conn_n, _door_rooms_ok=conn_ok)

    # glazing and invented windows
    if "windows" in ann:
        tg = [LineString([w["a"], w["b"]]) for w in truth["windows"]]
        tg += [LineString([o["a"], o["b"]]) for o in truth["doors"] if o["kind"] in GLASS_DOORS and "a" in o]
        pg = [LineString([w["a"], w["b"]]) for w in pred["windows"]]
        for o in pred["doors"]:
            if o["kind"] in GLASS_DOORS and o.get("a"):
                pg.append(LineString([o["a"], o["b"]]))
            elif o["kind"] in GLASS_DOORS and o.get("w"):
                pg.append(Point(o["at"]).buffer(o["w"] / 2).exterior)  # a glass door known by centre and width
        total = covered = 0.0
        for seg in tg:
            n = max(2, int(seg.length // 2))
            pts = [seg.interpolate(i / (n - 1), normalized=True) for i in range(n)]
            hit = sum(any(q.distance(p) <= 0.25 * ppm for q in pg) for p in pts)
            total += seg.length
            covered += seg.length * hit / n
        s["glazing_recall"] = round(covered / total, 3) if total else None
        s["glazing_true_m"] = round(total / ppm, 2)
        ext = [LineString([w["a"], w["b"]]) for w in truth["walls"] if w["kind"] in ("exterior", "facade")] + tg
        s["invented_windows"] = sum(
            1
            for w in pred["windows"]
            if not any(LineString([w["a"], w["b"]]).centroid.distance(e) <= 0.3 * ppm for e in ext)
        )

    # structure
    def _boxes_found(pk: str, tk: str, thr: float) -> tuple[int, int, int]:
        T, P = truth[tk], pred[pk]
        hit = sum(any(_iou(box(*p), box(*t)) >= thr for p in P) for t in T)
        extra = sum(not any(_iou(box(*p), box(*t)) >= thr for t in T) for p in P)
        return hit, len(T), extra

    if "columns" in ann:
        T, P = truth["columns"], pred["columns"]
        cen = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        hit = sum(any(math.dist(cen(p), cen(t)) <= 0.35 * ppm for p in P) for t in T)
        extra = sum(not any(math.dist(cen(p), cen(t)) <= 0.35 * ppm for t in T) for p in P)
        s.update(columns_true=len(T), columns_found=hit, columns_extra=extra)
        s["column_recall"] = round(hit / len(T), 3) if T else None
    if "shafts" in ann:
        hit, n, extra = _boxes_found("shafts", "shafts", 0.3)
        s.update(shafts_true=n, shafts_found=hit, shafts_extra=extra, shaft_recall=round(hit / n, 3) if n else None)
    if "beams" in ann:
        hit, n, extra = _boxes_found("beams", "beams", 0.2)
        s.update(beams_true=n, beams_found=hit, beams_extra=extra)
    if "lowered" in ann:
        got = {gmap.get(x, x) for x in pred["lowered"]}
        want = set(truth["lowered"])
        s.update(lowered_true=len(want), lowered_found=len(got & want), lowered_extra=len(got - want))

    # fixtures by group, lights by kind
    if "fixtures" in ann:
        scored = set(groups or CC_GROUPS)
        T = [f for f in truth["fixtures"] if f["group"] in scored]
        P = [f for f in pred["fixtures"] if f["group"] in scored]
        near = lambda f, g: f["group"] == g["group"] and box(*f["box"]).distance(box(*g["box"])) <= 0.3 * ppm
        hit = sum(any(near(t, p) for p in P) for t in T)
        right = sum(any(near(p, t) for t in T) for p in P)
        s.update(fixtures_true=len(T), fixtures_found=hit, fixtures_read=len(P), fixtures_right=right)
        s["fixture_recall"] = round(hit / len(T), 3) if T else None
        s["fixture_precision"] = round(right / len(P), 3) if P else None
    if "lights" in ann:
        T, P = truth["lights"], pred["lights"]
        near = lambda a, b: a["kind"] == b["kind"] and math.dist(a["at"], b["at"]) <= 0.5 * ppm
        s.update(
            lights_true=len(T),
            lights_found=sum(any(near(t, p) for p in P) for t in T),
            lights_read=len(P),
            lights_right=sum(any(near(p, t) for t in T) for p in P),
        )
    return s


def summarize(rows: dict[str, dict]) -> dict[str, Any]:
    """pooled over sheets: walls and room IoU as means over sheets and rooms, counts pooled, plus the gate."""
    ok = [r for r in rows.values() if "error" not in r]
    out: dict[str, Any] = {"n": len(rows), "failed": len(rows) - len(ok)}
    if not ok:
        return out

    def mean(k: str) -> float | None:
        v = [r[k] for r in ok if r.get(k) is not None]
        return round(float(np.mean(v)), 3) if v else None

    def pooled(num: str, den: str) -> float | None:
        d = sum(r.get(den) or 0 for r in ok)
        return round(sum(r.get(num) or 0 for r in ok) / d, 3) if d else None

    for k in ("wall_precision", "wall_recall", "wall_precision_5cm", "wall_recall_5cm", "glazing_recall"):
        out[k] = mean(k)
    ious = [i for r in ok for i in r.get("_room_ious", [])]
    out["room_iou"] = round(float(np.mean(ious)), 3) if ious else None
    out["room_recall_50"] = round(float(np.mean([i > 0.5 for i in ious])), 3) if ious else None
    mi = [i for r in ok for i in r.get("_room_ious_merged", [])]
    out["room_iou_merged"] = round(float(np.mean(mi)), 3) if mi else None
    out["door_precision"] = pooled("doors_matched", "doors_read")
    out["door_recall"] = pooled("doors_matched", "doors_true")
    out["door_rooms_right"] = pooled("_door_rooms_ok", "_door_rooms_n")
    out["invented_windows"] = sum(r.get("invented_windows") or 0 for r in ok)
    out["column_recall"] = pooled("columns_found", "columns_true")
    out["columns_extra"] = sum(r.get("columns_extra") or 0 for r in ok)
    out["shaft_recall"] = pooled("shafts_found", "shafts_true")
    out["fixture_recall"] = pooled("fixtures_found", "fixtures_true")
    out["fixture_precision"] = pooled("fixtures_right", "fixtures_read")
    if any("lights_true" in r for r in ok):
        out["light_recall"] = pooled("lights_found", "lights_true")
        out["light_precision"] = pooled("lights_right", "lights_read")
    if any("lowered_true" in r for r in ok):
        out["lowered_found"] = (
            f"{sum(r.get('lowered_found', 0) for r in ok)}/{sum(r.get('lowered_true', 0) for r in ok)}"
        )
        out["lowered_extra"] = sum(r.get("lowered_extra", 0) for r in ok)
    errs = [abs(r["scale_error_pct"]) for r in ok if r.get("scale_error_pct") is not None]
    out["scale_error_pct_median"] = round(float(np.median(errs)), 2) if errs else None
    out["scale_error_pct_max"] = round(float(max(errs)), 2) if errs else None
    out["gate"] = gate(out)
    return out


def gate(m: dict[str, Any]) -> dict[str, Any]:
    """each gate metric: value, bar, pass (None when the set does not measure it)."""
    res = {}
    for k, bar in GATES.items():
        v = m.get(k)
        ok = None if v is None else (v <= bar if k == "invented_windows" else v >= bar)
        res[k] = {"value": v, "bar": bar, "pass": ok}
    return res


def public(row: dict) -> dict:
    """a per-sheet row without the helper fields (underscored)."""
    return {k: v for k, v in row.items() if not k.startswith("_")}
