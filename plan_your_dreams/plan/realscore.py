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

Honest-metrics additions (what a render would show; each is scored only where the truth annotates it):

- glazing by height band (sill and head), glass area, glazing over solid wall, glass doors found;
- beams by length and depth, columns by size, shaft IoU;
- ceiling height, lowered-ceiling height, storey level;
- door widths and heights, the front door's width, and the hinge side of single hinged doors;
- railings and privacy screens (length found, height right);
- fixtures by kind (the wet ones pooled) and basin mounting;
- and, from the read plan alone, indoor voids (floor area no room covers), rooms no door reaches and doors that join
  outside to outside.

Everything is first turned into one shape, a "px plan", whatever it came from: a model's raw reading (the probe's
JSON), a plan.json (through its `source` transform) or a truth file (a PlanSpec in metres and its affine). A metric
is None when the truth does not annotate that kind of element (`annotated` in the truth file).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from plan_your_dreams.core import geom
from plan_your_dreams.plan import vocab

GLASS_DOORS = {"glass_door", "sliding_door"}
DOORS = {"door", "front_door", "double_door", "sliding_door", "glass_door", "opening"}
ALL = [
    "walls", "doors", "windows", "rooms", "columns", "beams", "shafts", "lowered", "fixtures", "lights",
    "glazing_band", "door_height", "door_width", "storey", "ceiling", "railings", "beam_size", "column_size",
    "fixture_kinds", "fixture_mount", "door_hinge",
]  # fmt: skip
# annotations that follow from another, so truth files written before them need no edit (a door hinge is scored
# only where the truth knows it)
IMPLIED = {"doors": ("door_width", "door_hinge"), "fixtures": ("fixture_kinds",)}
# annotation -> the metrics it switches on (all others are on whenever their element kind is annotated)
NEW_METRICS = {
    "glazing_band": ["glazing_band_recall", "glazing_area_ratio"],
    "windows": ["glazing_over_solid_m", "glass_door_recall"],
    "door_height": ["door_height_err_m"],
    "door_width": ["door_width_mae_m", "front_door_width_err_m"],
    "door_hinge": ["door_hinge_right"],
    "storey": ["floor_level_right"],
    "ceiling": ["ceiling_err_m", "lowered_height_right"],
    "railings": ["railing_recall", "railing_height_right", "screen_recall", "screen_height_right"],
    "beam_size": ["beam_length_ratio", "beam_found_80", "beam_depth_err_m"],
    "column_size": ["columns_size_ok", "shaft_iou_mean"],
    "fixture_kinds": ["fixtures_by_kind", "wet_fixture_recall"],
    "fixture_mount": ["basin_mount_right"],
}
WET = ("shower", "bathtub", "toilet", "basin")
KIND_LIST = ("shower", "bathtub", "toilet", "basin", "sink", "kitchen_run")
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
    "glazing_band_recall": 0.9,
    "rooms_no_door": 0,  # at most
    "doors_outside_outside": 0,  # at most
    "void_m2": 0.5,  # at most
}
AT_MOST = {"invented_windows", "rooms_no_door", "doors_outside_outside", "void_m2"}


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


def _bx(x: Any) -> list[float] | None:
    """a box given as [x0, y0, x1, y1] or as {"box": [...], ...}."""
    return _box(x.get("box") if isinstance(x, dict) else x)


def _num(v: Any) -> float | None:
    try:
        return None if v is None or isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> int | None:
    n = _num(v)
    return None if n is None else round(n)


def _rail_kind(text: Any) -> str:
    w = vocab.words(str(text or ""))
    if "screen" in w or "privacy" in w:
        return "screen"
    if "parapet" in w or "low" in w or "half" in w:
        return "parapet"
    return "railing"


def empty(px_per_m: float | None = None, size: tuple[int, int] | None = None) -> dict[str, Any]:
    return {
        "px_per_m": px_per_m,
        "size": size,
        "walls": [],  # {a, b, t (px), kind}
        "doors": [],  # {at, w (px), between [room ids], kind, height (m), width_m, sill (m), [a, b], [head (m)],
        #              hinge (px: the post the leaf turns on, or None)}
        "windows": [],  # {a, b, sill (m), head (m)}; None where unknown
        "rooms": [],  # {id, kind, polygon, outdoor}
        "columns": [],  # boxes [x0, y0, x1, y1]
        "beams": [],
        "beam_z": [],  # parallel to beams: (bottom, top) in metres, or None
        "shafts": [],
        "lowered": [],  # room ids
        "room_ceiling": {},  # room id -> its own ceiling height (m)
        "floor_level": None,  # storey: the floor's level (int)
        "ceiling": None,  # storey: ceiling height (m)
        "railings": [],  # {a, b, kind: railing | screen | parapet, height (m or None)}
        "fixtures": [],  # {kind, group, box, room, mount: floor | wall_hung}
        "lights": [],  # {kind, at, room}
    }


def _add_structure(out: dict, kind: str, b: list[float], z: tuple[float, float] | None = None) -> None:
    out[kind + "s"].append(b)
    if kind == "beam":
        out["beam_z"].append(z)


def from_reading(d: dict) -> dict[str, Any]:
    """a model's raw reading (the probe's JSON shape, image px, y down)."""
    out = empty((d.get("scale") or {}).get("px_per_m"))
    ppm = out["px_per_m"]
    st = d.get("storey") if isinstance(d.get("storey"), dict) else {}
    out["floor_level"] = _int(st.get("floor_level"))
    out["ceiling"] = _num(st.get("ceiling_height_m"))
    ceil = out["ceiling"]

    def beam_z(depth: Any) -> tuple[float, float] | None:
        depth = _num(depth)
        return (ceil - depth, ceil) if ceil is not None and depth is not None else None

    for w in d.get("walls") or []:
        a, b = _pt(w.get("a")), _pt(w.get("b"))
        if a and b:
            out["walls"].append(
                {"a": a, "b": b, "t": float(w.get("thickness_px") or 6), "kind": vocab.wall_kind(w.get("type", ""))}
            )
    for o in d.get("doors") or []:
        at = _pt(o.get("at"))
        if at:
            wpx = float(o.get("width_px") or 0) or None
            out["doors"].append(
                {
                    "at": at,
                    "w": wpx,
                    "between": [str(x) for x in (o.get("between") or [])],
                    "kind": vocab.door_kind(o.get("kind", "")),
                    "height": _num(o.get("height_m")),
                    "width_m": wpx / ppm if wpx and ppm else None,
                    "sill": _num(o.get("sill_m")) or 0.0,
                    "hinge": _pt(o.get("hinge_at")),
                }
            )
    for o in d.get("windows") or []:
        a, b = _pt(o.get("a")), _pt(o.get("b"))
        if a and b:
            sill = _num(o.get("sill_m"))
            full = vocab.words(o.get("glazing")) == "full_height"
            if sill is None and full:
                sill = geom.FULL_GLASS_SILL
            out["windows"].append({"a": a, "b": b, "sill": sill, "head": _num(o.get("head_m")), "full": full})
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
    info = d.get("beam_info") or []
    for i, x in enumerate(d.get("beams") or []):
        b = _bx(x)
        if not b:
            continue
        depth = x.get("depth_m") if isinstance(x, dict) else None
        if depth is None and i < len(info) and isinstance(info[i], dict):
            depth = info[i].get("depth_m")
        _add_structure(out, "beam", b, beam_z(depth))
    for k in ("columns", "shafts"):
        out[k] = [b for b in (_bx(x) for x in d.get(k) or []) if b]
    for x in d.get("lowered_ceilings") or []:
        if isinstance(x, dict):
            out["lowered"].append(str(x.get("room", "")))
            if _num(x.get("height_m")) is not None:
                out["room_ceiling"][str(x.get("room", ""))] = _num(x.get("height_m"))
    for f in d.get("fixtures") or []:
        b, kind = _bx(f.get("box")), vocab.fixture_kind(f.get("kind", ""))
        if b and kind:
            if kind in vocab.STRUCTURE:  # a column reported as a fixture still counts as a column
                _add_structure(out, kind, b, beam_z(f.get("depth_m")))
                continue
            out["fixtures"].append(
                {
                    "kind": kind,
                    "group": vocab.FIXTURE_GROUP.get(kind),
                    "box": b,
                    "room": f.get("room"),
                    "mount": "wall_hung" if vocab.words(f.get("mount")) == "wall_hung" else "floor",
                }
            )
    for r in d.get("railings") or []:
        a, b = _pt(r.get("a")), _pt(r.get("b"))
        if a and b:
            out["railings"].append(
                {"a": a, "b": b, "kind": _rail_kind(r.get("kind")), "height": _num(r.get("height_m"))}
            )
    for p in d.get("light_points") or []:
        at = _pt(p.get("at"))
        if at:
            out["lights"].append({"kind": vocab.light_kind(p.get("kind", "")), "at": at, "room": p.get("room")})
    return out


HUNG = ("wall-hung", "wall hung", "wall-mounted", "wall mounted", "suspended", "floating")
STANDING = ("floor-standing", "floor standing", "pedestal", "on the floor")


def _mount(f: dict) -> str:
    """a plan fixture's mounting as the builder reads it: its words first, then a raised base."""
    d = str(f.get("desc") or "").lower()
    if any(x in d for x in HUNG):
        return "wall_hung"
    if any(x in d for x in STANDING):
        return "floor"
    return "wall_hung" if (_num(f["box"].get("z")) or 0.0) > 0.1 else "floor"


def _from_metres(plan: dict, to_px: Any, px_per_m: float, size: Any) -> dict[str, Any]:
    out = empty(px_per_m, size)
    walls = geom.walls_by_id(plan)
    st = plan.get("storey") or {}
    out["floor_level"] = _int(st.get("floor_level"))
    out["ceiling"] = _num(st.get("ceiling_height"))
    for w in plan.get("walls", []):
        out["walls"].append({"a": to_px(w["a"]), "b": to_px(w["b"]), "t": w["thickness"] * px_per_m, "kind": w["kind"]})
        kind, h = w["kind"], _num(w.get("height"))
        if kind in ("railing", "parapet", "low"):
            if kind == "low":
                kind = "screen" if h is not None and h >= 1.5 else "parapet"
            elif kind == "railing" and (w.get("x_screen") or (h is not None and h >= 1.5)):
                kind = "screen"  # how the builder reads it: a privacy screen, frosted, full height
            out["railings"].append({"a": to_px(w["a"]), "b": to_px(w["b"]), "kind": kind, "height": h})
    for o in plan.get("openings", []):
        if o["wall"] not in walls:
            continue
        a, b = geom.opening_ends(plan, o)
        sill, height = _num(o.get("sill")), _num(o.get("height"))
        if o["kind"] == "window":
            head = sill + height if sill is not None and height is not None else None
            out["windows"].append({"a": to_px(a), "b": to_px(b), "sill": sill, "head": head, "height": height})
            continue
        j = o.get("x_between") or list(geom.rooms_joined(plan, o).values())
        hinge = None
        if isinstance(o.get("door"), dict) and o["door"].get("hinge") in ("a", "b") and not o.get("x_swing_unknown"):
            hinge = to_px(a if o["door"]["hinge"] == "a" else b)
        out["doors"].append(
            {
                "at": to_px(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)),
                "w": o["width"] * px_per_m,
                "between": j,
                "kind": o["kind"],
                "a": to_px(a),
                "b": to_px(b),
                "height": height,
                "width_m": float(o["width"]),
                "sill": sill or 0.0,
                "hinge": hinge,
            }
        )
    storey = st.get("ceiling_height") or 2.6
    for r in plan.get("rooms", []):
        out["rooms"].append(
            {
                "id": r["id"],
                "kind": r.get("kind", "other"),
                "polygon": [to_px(q) for q in r["polygon"]],
                "outdoor": bool(r.get("outdoor")),
            }
        )
        if r.get("ceiling_height"):
            out["room_ceiling"][r["id"]] = float(r["ceiling_height"])
        if r.get("ceiling_height") and r["ceiling_height"] < storey - 0.05:
            out["lowered"].append(r["id"])
    # x_structure: columns, beams and shafts reader v2 found outside any room (in a wall, outdoors); still read
    for f in [*plan.get("fixtures", []), *plan.get("x_structure", [])]:
        cs = [to_px(c) for c in geom.box_corners(f["box"])]
        b = [min(c[0] for c in cs), min(c[1] for c in cs), max(c[0] for c in cs), max(c[1] for c in cs)]
        if f["kind"] in vocab.STRUCTURE:
            z0, size = _num(f["box"].get("z")) or 0.0, f["box"].get("size") or []
            _add_structure(out, f["kind"], b, (z0, z0 + float(size[2])) if len(size) > 2 else None)
        else:
            out["fixtures"].append(
                {
                    "kind": f["kind"],
                    "group": vocab.FIXTURE_GROUP.get(f["kind"]),
                    "box": b,
                    "room": f.get("room"),
                    "mount": _mount(f),
                }
            )
    for p in plan.get("points", []):
        if p["kind"] in ("ceiling_light", "wall_light"):
            out["lights"].append({"kind": p["kind"], "at": to_px(p["at"]), "room": p.get("room")})
    return out


def shifted(px: dict, dx: float = 0.0, dy: float = 0.0, k: float = 1.0) -> dict[str, Any]:
    """a px plan in another frame: every x, y becomes k * x + dx, k * y + dy and every px length k times longer."""
    f = lambda p: (k * p[0] + dx, k * p[1] + dy)
    bx = lambda b: [k * b[0] + dx, k * b[1] + dy, k * b[2] + dx, k * b[3] + dy]
    out = {**px, "px_per_m": px["px_per_m"] * k if px.get("px_per_m") else px.get("px_per_m")}
    out["walls"] = [{**w, "a": f(w["a"]), "b": f(w["b"]), "t": w["t"] * k} for w in px["walls"]]
    out["windows"] = [{**w, "a": f(w["a"]), "b": f(w["b"])} for w in px["windows"]]
    out["railings"] = [{**r, "a": f(r["a"]), "b": f(r["b"])} for r in px["railings"]]
    out["doors"] = []
    for o in px["doors"]:
        d = {**o, "at": f(o["at"]), "w": o["w"] * k if o.get("w") else o.get("w")}
        if o.get("a"):
            d.update(a=f(o["a"]), b=f(o["b"]))
        if o.get("hinge"):
            d["hinge"] = f(o["hinge"])
        out["doors"].append(d)
    out["rooms"] = [{**r, "polygon": [f(p) for p in r["polygon"]]} for r in px["rooms"]]
    for key in ("columns", "beams", "shafts"):
        out[key] = [bx(b) for b in px[key]]
    out["fixtures"] = [{**x, "box": bx(x["box"])} for x in px["fixtures"]]
    out["lights"] = [{**x, "at": f(x["at"])} for x in px["lights"]]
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


# ---- the honest metrics: what a render would show ----------------------------------------------------------------
def _pts(seg: Any, step: float = 2.0) -> list[Point]:
    n = max(2, int(seg.length // step))
    return [seg.interpolate(i / (n - 1), normalized=True) for i in range(n)]


def _near(a: float | None, b: float | None, tol: float) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol + 1e-6


def _mean(v: list[float]) -> float | None:
    return round(float(np.mean(v)), 3) if v else None


def _glaz(plan: dict, truth: bool = False) -> list[dict]:
    """every piece of glazing (windows, glass doors) as {seg, sill, head}, unknown heights filled the way the build
    fills them: a window's sill 0.9 (full-height glass 0.10, `geom.FULL_GLASS_SILL`), a glass door's 0; no head known ->
    sill + height, else 0.1 m under the ceiling (full-height glass 0.25 m, `geom.FULL_GLASS_HEAD_GAP`).
    For the truth (truth=True) only pieces with some height known are kept."""
    ceil = plan.get("ceiling") or geom.DEFAULT_CEILING
    out = []
    for w in plan["windows"]:
        if truth and w.get("sill") is None and w.get("head") is None and w.get("height") is None:
            continue
        sill = geom.SILL_DEFAULT["window"] if w.get("sill") is None else w["sill"]
        head = w.get("head")
        if head is None:
            head = (
                sill + w["height"]
                if w.get("height") is not None
                else ceil - (geom.FULL_GLASS_HEAD_GAP if w.get("full") else 0.1)
            )
        out.append({"seg": LineString([w["a"], w["b"]]), "sill": sill, "head": head})
    for o in plan["doors"]:
        if o["kind"] not in GLASS_DOORS:
            continue
        if o.get("a"):
            seg: Any = LineString([o["a"], o["b"]])
        elif o.get("w") and not truth:
            seg = Point(o["at"]).buffer(o["w"] / 2).exterior  # a glass door known by centre and width
        else:
            continue
        sill = o.get("sill") or 0.0
        head = o.get("head")
        if head is None:
            head = sill + o["height"] if o.get("height") is not None else ceil - 0.1
        out.append({"seg": seg, "sill": sill, "head": head})
    return out


def _glazing_band(pred: dict, truth: dict, ppm: float) -> dict[str, Any]:
    """along the true glazing: length covered by read glazing of the right sill and head, and the glass area read."""
    pg, tg = _glaz(pred), _glaz(truth, truth=True)
    total = right = area_t = area_p = 0.0
    for t in tg:
        pts = _pts(t["seg"])
        for q in pts:
            share = t["seg"].length / len(pts)
            near = [(g["seg"].distance(q), i) for i, g in enumerate(pg) if g["seg"].distance(q) <= 0.25 * ppm]
            total += share
            area_t += share * (t["head"] - t["sill"])
            if near:
                area_p += share * max(0.0, pg[min(near)[1]]["head"] - pg[min(near)[1]]["sill"])
                right += share * any(
                    _near(pg[i]["sill"], t["sill"], 0.15) and _near(pg[i]["head"], t["head"], 0.15) for _, i in near
                )
    return {
        "glazing_band_recall": round(right / total, 3) if total else None,
        "glazing_area_ratio": round(area_p / area_t, 3) if area_t > 0 else None,
    }


def _glazing_over_solid(pred: dict, truth: dict, ppm: float) -> float:
    """metres of read glazing on a true exterior wall, farther than 0.25 m from any true glazing."""
    ext = [LineString([w["a"], w["b"]]) for w in truth["walls"] if w["kind"] in ("exterior", "facade")]
    tg = [LineString([w["a"], w["b"]]) for w in truth["windows"]]
    tg += [LineString([o["a"], o["b"]]) for o in truth["doors"] if o["kind"] in GLASS_DOORS and o.get("a")]
    pg = [LineString([w["a"], w["b"]]) for w in pred["windows"]]
    pg += [LineString([o["a"], o["b"]]) for o in pred["doors"] if o["kind"] in GLASS_DOORS and o.get("a")]
    over = 0.0
    for seg in pg:
        pts = _pts(seg)
        bad = sum(
            any(e.distance(q) <= 0.25 * ppm for e in ext) and not any(g.distance(q) <= 0.25 * ppm for g in tg)
            for q in pts
        )
        over += seg.length * bad / len(pts)
    return round(over / ppm, 2)


def _door_pairs(pred: dict, truth: dict, ppm: float) -> tuple[list[dict], list[tuple[int, int]]]:
    """true doors, and (pred door, true door) pairs matched by centre within 0.5 m, greedy in the read's order."""
    tdoors = [o for o in truth["doors"] if o["kind"] in DOORS]
    used: set[int] = set()
    pairs = []
    for pi, o in enumerate(pred["doors"]):
        c = [(math.dist(o["at"], t["at"]), i) for i, t in enumerate(tdoors) if i not in used]
        if not c or min(c)[0] > 0.5 * ppm:
            continue
        used.add(min(c)[1])
        pairs.append((pi, min(c)[1]))
    return tdoors, pairs


def _door_sizes(pred: dict, truth: dict, ppm: float, ann: set[str]) -> dict[str, Any]:
    tdoors, pairs = _door_pairs(pred, truth, ppm)
    out: dict[str, Any] = {}
    both = [(pred["doors"][p], tdoors[t]) for p, t in pairs]
    if "door_width" in ann:
        ws = [(o, t) for o, t in both if o.get("w") and t.get("w")]
        out["door_width_mae_m"] = _mean([abs(o["w"] - t["w"]) / ppm for o, t in ws])
        out["front_door_width_err_m"] = _mean([(o["w"] - t["w"]) / ppm for o, t in ws if t["kind"] == "front_door"])
    if "door_hinge" in ann:
        # single hinged doors where both know the hinge: right when the read hinge is nearer the true hinge post than
        # the true free end (the post across the opening)
        hs = [(o["hinge"], t) for o, t in both
              if o.get("hinge") and t.get("hinge") and t["kind"] in ("door", "front_door")]  # fmt: skip
        ok = sum(
            math.dist(h, t["hinge"]) < math.dist(h, (2 * t["at"][0] - t["hinge"][0], 2 * t["at"][1] - t["hinge"][1]))
            for h, t in hs
        )
        out["door_hinge_right"] = round(ok / len(hs), 3) if hs else None
        out["_hinge"] = (ok, len(hs))
    if "door_height" in ann:
        hs = [
            (o["height"], t["height"]) for o, t in both if o.get("height") is not None and t.get("height") is not None
        ]
        out["door_height_err_m"] = _mean([abs(a - b) for a, b in hs])
    return out


def _glass_doors(pred: dict, truth: dict, ppm: float) -> tuple[int, int]:
    """(found, true): true glass and sliding doors with a read glass door centre within 0.5 m."""
    pg = [o for o in pred["doors"] if o["kind"] in GLASS_DOORS]
    tg = [o for o in truth["doors"] if o["kind"] in GLASS_DOORS]
    return sum(any(math.dist(o["at"], t["at"]) <= 0.5 * ppm for o in pg) for t in tg), len(tg)


def _union_len(ivs: list[tuple[float, float]]) -> float:
    tot, end = 0.0, -math.inf
    for a, b in sorted(ivs):
        if b > end:
            tot += b - max(a, end)
            end = b
    return tot


def _beam_sizes(pred: dict, truth: dict, ppm: float) -> dict[str, Any]:
    """per true beam: how much of its length the read beams cover along its long axis (read beams that lie along
    it, within 0.15 m across), whether the best one is as wide (within 30%), and how deep it is."""
    T, P = truth["beams"], pred["beams"]
    tz, pz = truth.get("beam_z") or [], pred.get("beam_z") or []
    ratios, found, derr = [], 0, []
    for ti, t in enumerate(T):
        horiz = t[2] - t[0] >= t[3] - t[1]
        lo, hi, s0, s1 = (t[0], t[2], t[1], t[3]) if horiz else (t[1], t[3], t[0], t[2])
        ivs, best = [], None
        for pi, p in enumerate(P):
            plo, phi, q0, q1 = (p[0], p[2], p[1], p[3]) if horiz else (p[1], p[3], p[0], p[2])
            if not s0 - 0.15 * ppm <= (q0 + q1) / 2 <= s1 + 0.15 * ppm:
                continue
            a, b = max(lo, plo), min(hi, phi)
            if b > a:
                ivs.append((a, b))
                if best is None or b - a > best[0]:
                    best = (b - a, q1 - q0, pi)
        ratio = _union_len(ivs) / (hi - lo)
        ratios.append(ratio)
        if best:
            found += ratio >= 0.8 and abs(best[1] - (s1 - s0)) <= 0.3 * (s1 - s0)
            a_, b_ = (tz[ti] if ti < len(tz) else None), (pz[best[2]] if best[2] < len(pz) else None)
            if a_ and b_:
                derr.append(abs((b_[1] - b_[0]) - (a_[1] - a_[0])))
    return {
        "beam_length_ratio": _mean(ratios),
        "beam_found_80": found if T else None,
        "beam_depth_err_m": _mean(derr),
        "_beams_n": len(T),
    }


def _column_sizes(pred: dict, truth: dict, ppm: float) -> dict[str, Any]:
    cen = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    sides = lambda b: sorted((b[2] - b[0], b[3] - b[1]))
    ok = n = 0
    for t in truth["columns"]:
        c = [(math.dist(cen(p), cen(t)), p) for p in pred["columns"] if math.dist(cen(p), cen(t)) <= 0.35 * ppm]
        if not c:
            continue
        n += 1
        ok += all(abs(a - b) <= 0.3 * b for a, b in zip(sides(min(c, key=lambda x: x[0])[1]), sides(t), strict=True))
    ious = [max((_iou(box(*p), box(*t)) for p in pred["shafts"]), default=0.0) for t in truth["shafts"]]
    return {
        "columns_size_ok": f"{ok}/{n}" if n else None,
        "_col_size": (ok, n),
        "shaft_iou_mean": _mean(ious),
    }


def _heights(pred: dict, truth: dict, gmap: dict[str, str], ann: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "ceiling" in ann:
        pc, tc = pred.get("ceiling"), truth.get("ceiling")
        out["ceiling_err_m"] = round(pc - tc, 3) if pc is not None and tc is not None else None
        want = {k: truth.get("room_ceiling", {}).get(k) for k in truth["lowered"]}
        got: dict[str, list] = {}
        for k, v in pred.get("room_ceiling", {}).items():
            got.setdefault(gmap.get(k, k), []).append(v)
        ok = sum(any(_near(h, tc, 0.05) for h in got.get(k, [])) for k, tc in want.items())
        out["lowered_height_right"] = f"{ok}/{len(want)}" if want else None
        out["_lowh"] = (ok, len(want))
    if "storey" in ann:
        pl, tl = pred.get("floor_level"), truth.get("floor_level")
        out["floor_level_right"] = None if tl is None else pl == tl
    return out


def _railings(pred: dict, truth: dict, ppm: float) -> dict[str, Any]:
    """true railing and screen length within 0.3 m of a read one of the right kind, and how much of it is the
    right height (within 0.15 m)."""
    out: dict[str, Any] = {}
    for tag, tk, pk in (("railing", "railing", {"railing", "parapet"}), ("screen", "screen", {"screen"})):
        T = [r for r in truth["railings"] if r["kind"] == tk and r["a"] != r["b"]]
        P = [
            (LineString([r["a"], r["b"]]), r["height"])
            for r in pred["railings"]
            if r["kind"] in pk and r["a"] != r["b"]
        ]
        total = cov = hr = 0.0
        for r in T:
            seg = LineString([r["a"], r["b"]])
            pts = _pts(seg)
            for q in pts:
                share = seg.length / len(pts)
                near = [(g.distance(q), h) for g, h in P if g.distance(q) <= 0.3 * ppm]
                total += share
                if near:
                    cov += share
                    hr += share * _near(min(near, key=lambda x: x[0])[1], r["height"], 0.15)
        out[f"{tag}_recall"] = round(cov / total, 3) if total else None
        out[f"{tag}_height_right"] = round(hr / cov, 3) if cov else None
        out[f"_{tag}_m"] = (total / ppm, cov / ppm, hr / ppm)
    return out


def _fixture_kinds(pred: dict, truth: dict, ppm: float, groups: Any, ann: set[str]) -> dict[str, Any]:
    scored = set(groups or CC_GROUPS)
    present = {f["kind"] for f in truth["fixtures"]} - vocab.STRUCTURE
    kinds = [k for k in (*KIND_LIST, *sorted(present - set(KIND_LIST))) if vocab.FIXTURE_GROUP.get(k) in scored]
    near = lambda f, g: f["kind"] == g["kind"] and box(*f["box"]).distance(box(*g["box"])) <= 0.3 * ppm
    out: dict[str, Any] = {}
    if "fixture_kinds" in ann:
        by: dict[str, tuple[int, int]] = {}
        for k in kinds:
            T = [f for f in truth["fixtures"] if f["kind"] == k]
            if T:
                by[k] = (sum(any(near(t, p) for p in pred["fixtures"]) for t in T), len(T))
        out["fixtures_by_kind"] = {k: f"{a}/{b}" for k, (a, b) in by.items()}
        wet = [by[k] for k in WET if k in by]
        out["_wet"] = (sum(a for a, _ in wet), sum(b for _, b in wet))
        out["wet_fixture_recall"] = round(out["_wet"][0] / out["_wet"][1], 3) if out["_wet"][1] else None
        out["_fbk"] = by
    if "fixture_mount" in ann:
        T = [f for f in truth["fixtures"] if f["kind"] == "basin"] if "sink" in scored else []
        ok = sum(any(near(t, p) and p.get("mount") == t.get("mount") for p in pred["fixtures"]) for t in T)
        out["basin_mount_right"] = f"{ok}/{len(T)}" if T else None
        out["_bm"] = (ok, len(T))
    return out


def _solid(plan: dict, ppm: float) -> tuple[list, list, list]:
    """wall footprints (not railings; square ends close corners), indoor room polygons, outdoor room polygons."""
    walls = [
        LineString([w["a"], w["b"]]).buffer(w["t"] / 2, cap_style="square")
        for w in plan["walls"]
        if w["kind"] != "railing" and w["a"] != w["b"]
    ]
    polys = [(r["outdoor"], _poly(r["polygon"])) for r in plan["rooms"]]
    return walls, [p for o, p in polys if p and not o], [p for o, p in polys if p and o]


def _voids(plan: dict, ppm: float, region: Any = None) -> tuple[float, int] | None:
    """floor inside the dwelling that no room covers and no wall fills: (m2, pieces over 0.25 m2). The dwelling is
    the walls and indoor rooms with their holes filled, less the outdoor rooms."""
    walls, indoor, outdoor = _solid(plan, ppm)
    if not walls or not indoor:
        return None
    shafts = [box(*b[:4]) for k in ("shafts", "columns") for b in plan.get(k) or []]  # solid to the ceiling
    solid = unary_union([*walls, *indoor, *shafts])
    env = unary_union([Polygon(g.exterior) for g in getattr(solid, "geoms", [solid]) if g.geom_type == "Polygon"])
    if outdoor:
        env = env.difference(unary_union(outdoor))
    if region:
        env = env.intersection(box(*region))
    e = 0.02 * ppm
    v = env.difference(solid).buffer(-e).buffer(e)
    big = [g.area / ppm**2 for g in getattr(v, "geoms", [v]) if g.geom_type == "Polygon" and g.area > 0.25 * ppm**2]
    return round(sum(big), 2), len(big)


def _doors_touch(d: dict, poly: Polygon, ppm: float) -> bool:
    ends = [LineString([d["a"], d["b"]])] if d.get("a") else []
    return any(poly.distance(g) <= 0.3 * ppm for g in [Point(d["at"]), *ends])


def _rooms_no_door(plan: dict, ppm: float) -> int | None:
    """indoor rooms (0.8 m2 and up) that no door touches and that have no open side (0.5 m or more with no wall)
    onto another indoor room."""
    walls, indoor, _ = _solid(plan, ppm)
    if not indoor:
        return None
    wall_u = unary_union(walls) if walls else None
    step = 0.05 * ppm
    n = 0
    for r in indoor:
        if r.area < 0.8 * ppm**2 or any(_doors_touch(d, r, ppm) for d in plan["doors"]):
            continue
        k = max(2, int(r.exterior.length / step))
        pts = np.array([r.exterior.interpolate(i * r.exterior.length / k) for i in range(k)], dtype=object)
        walled = shapely.distance(pts, wall_u) <= 0.03 * ppm if wall_u is not None else np.zeros(k, bool)
        opened = False
        for q in indoor:
            if q is r or r.distance(q) > 0.4 * ppm:
                continue
            free = (shapely.distance(pts, q) <= 0.4 * ppm) & ~walled
            if free.sum() * r.exterior.length / k >= 0.5 * ppm:
                opened = True
                break
        n += not opened
    return n


def _sides(d: dict, plan: dict, ppm: float, rooms: dict[str, dict], polys: dict[str, Polygon]) -> list[str]:
    """the two sides of a door as room ids ('outside' for outdoor rooms and no room): as read, else probed across
    the nearest wall."""
    if len(d.get("between") or []) >= 2:
        return [_outside(x, rooms) for x in d["between"][:2]]
    near = [
        (LineString([w["a"], w["b"]]).distance(Point(d["at"])), w)
        for w in plan["walls"]
        if w["kind"] != "railing" and w["a"] != w["b"]
    ]
    if not near or min(near, key=lambda x: x[0])[0] > 0.5 * ppm:
        return []
    w = min(near, key=lambda x: x[0])[1]
    dx, dy = w["b"][0] - w["a"][0], w["b"][1] - w["a"][1]
    n = math.hypot(dx, dy)
    nx, ny, off = -dy / n, dx / n, w["t"] / 2 + 0.06 * ppm
    out = []
    for sgn in (1, -1):
        p = Point(d["at"][0] + sgn * nx * off, d["at"][1] + sgn * ny * off)
        out.append(_outside(next((k for k, g in polys.items() if g.contains(p)), "outside"), rooms))
    return out


def _doors_outside_outside(plan: dict, ppm: float) -> int:
    rooms = {r["id"]: r for r in plan["rooms"]}
    polys = {k: p for k, r in rooms.items() if (p := _poly(r["polygon"]))}
    return sum(
        bool(s) and all(x == "outside" for x in s) for s in (_sides(d, plan, ppm, rooms, polys) for d in plan["doors"])
    )


def score(pred: dict, truth: dict, annotated: list[str] | None = None, region: Any = None, groups: Any = None) -> dict:
    """per-sheet metrics: pred and truth are px plans (from_reading / from_plan / from_truth)."""
    ann = set(annotated or ALL)
    ann |= {v for k, vs in IMPLIED.items() if k in ann for v in vs}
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
        tdoors, pairs = _door_pairs(pred, truth, ppm)
        tp = len(pairs)
        conn_ok = conn_n = 0
        for pi, i in pairs:
            o = pred["doors"][pi]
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
    s.update(_honest(pred, truth, ann, ppm, gmap, region, groups))
    return s


def _honest(pred: dict, truth: dict, ann: set[str], ppm: float, gmap: dict[str, str], region: Any, groups: Any) -> dict:
    """the metrics that need the truth's heights, sizes and kinds (each switched on by its annotation), then those
    read from the plan alone (voids, rooms no door reaches, doors from outside to outside)."""
    s: dict[str, Any] = {}
    if "glazing_band" in ann:
        s.update(_glazing_band(pred, truth, ppm))
    if "windows" in ann:
        s["glazing_over_solid_m"] = _glazing_over_solid(pred, truth, ppm)
        found, n = _glass_doors(pred, truth, ppm)
        s["glass_door_recall"] = round(found / n, 3) if n else None
        s["_gd"] = (found, n)
    s.update(_door_sizes(pred, truth, ppm, ann))
    if "beam_size" in ann:
        s.update(_beam_sizes(pred, truth, ppm))
    if "column_size" in ann:
        s.update(_column_sizes(pred, truth, ppm))
    s.update(_heights(pred, truth, gmap, ann))
    if "railings" in ann:
        s.update(_railings(pred, truth, ppm))
    s.update(_fixture_kinds(pred, truth, ppm, groups, ann))
    missing = [m for a, ms in NEW_METRICS.items() if a not in ann for m in ms]
    s.update({m: None for m in missing})
    s["not_in_truth"] = sorted(missing)

    v, vt = _voids(pred, ppm, region), _voids(truth, ppm, region)
    s["void_m2"], s["void_pieces"] = v if v else (None, None)
    s["void_m2_true"] = vt[0] if vt else None
    s["rooms_no_door"], s["rooms_no_door_true"] = _rooms_no_door(pred, ppm), _rooms_no_door(truth, ppm)
    s["doors_outside_outside"] = _doors_outside_outside(pred, ppm) if pred["rooms"] else None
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
    out.update(_summarize_honest(ok, mean, pooled))
    errs = [abs(r["scale_error_pct"]) for r in ok if r.get("scale_error_pct") is not None]
    out["scale_error_pct_median"] = round(float(np.median(errs)), 2) if errs else None
    out["scale_error_pct_max"] = round(float(max(errs)), 2) if errs else None
    out["gate"] = gate(out)
    return out


def _summarize_honest(ok: list[dict], mean: Any, pooled: Any) -> dict[str, Any]:
    """the honest metrics over sheets: means for ratios, mean absolute values for errors, pooled counts and lengths for
    recalls, sums for what is wrong in the plan itself."""
    out: dict[str, Any] = {}
    for k in ("glazing_band_recall", "glazing_area_ratio", "beam_length_ratio", "shaft_iou_mean"):
        out[k] = mean(k)
    for k in ("ceiling_err_m", "front_door_width_err_m", "door_width_mae_m", "door_height_err_m", "beam_depth_err_m"):
        v = [abs(r[k]) for r in ok if r.get(k) is not None]
        out[k] = round(float(np.mean(v)), 3) if v else None

    def kn(key: str) -> str | None:
        v = [r[key] for r in ok if r.get(key)]
        return f"{sum(a for a, _ in v)}/{sum(b for _, b in v)}" if v and sum(b for _, b in v) else None

    def ratio(key: str) -> float | None:
        v = [r[key] for r in ok if r.get(key)]
        n = sum(b for _, b in v)
        return round(sum(a for a, _ in v) / n, 3) if n else None

    out["glass_door_recall"] = ratio("_gd")
    out["door_hinge_right"] = ratio("_hinge")
    out["door_hinge_n"] = kn("_hinge")
    beams = [r for r in ok if r.get("beam_found_80") is not None]
    out["beam_found_80"] = (
        f"{sum(r['beam_found_80'] for r in beams)}/{sum(r['_beams_n'] for r in beams)}" if beams else None
    )
    out["columns_size_ok"] = kn("_col_size")
    out["lowered_height_right"] = kn("_lowh")
    levels = [r["floor_level_right"] for r in ok if r.get("floor_level_right") is not None]
    out["floor_level_right"] = f"{sum(levels)}/{len(levels)}" if levels else None
    for tag in ("railing", "screen"):
        v = [r[f"_{tag}_m"] for r in ok if r.get(f"_{tag}_m") and r[f"_{tag}_m"][0]]
        out[f"{tag}_recall"] = round(sum(c for _, c, _ in v) / sum(t for t, _, _ in v), 3) if v else None
        cov = sum(c for _, c, _ in v)
        out[f"{tag}_height_right"] = round(sum(h for _, _, h in v) / cov, 3) if cov else None
    out["wet_fixture_recall"] = ratio("_wet")
    kinds: dict[str, list[int]] = {}
    for r in ok:
        for k, (a, b) in (r.get("_fbk") or {}).items():
            kinds.setdefault(k, [0, 0])
            kinds[k][0] += a
            kinds[k][1] += b
    out["fixtures_by_kind"] = {k: f"{a}/{b}" for k, (a, b) in kinds.items()} or None
    out["basin_mount_right"] = kn("_bm")
    for k in (
        "glazing_over_solid_m",
        "void_m2",
        "void_pieces",
        "void_m2_true",
        "rooms_no_door",
        "rooms_no_door_true",
        "doors_outside_outside",
    ):
        v = [r[k] for r in ok if r.get(k) is not None]
        out[k] = round(float(sum(v)), 2) if v else None
    out["not_in_truth"] = sorted(set.intersection(*(set(r.get("not_in_truth") or []) for r in ok)))
    return out


def gate(m: dict[str, Any]) -> dict[str, Any]:
    """each gate metric: value, bar, pass (None when the set does not measure it)."""
    res = {}
    for k, bar in GATES.items():
        v = m.get(k)
        ok = None if v is None else (v <= bar if k in AT_MOST else v >= bar)
        res[k] = {"value": v, "bar": bar, "pass": ok}
    return res


def public(row: dict) -> dict:
    """a per-sheet row without the helper fields (underscored)."""
    return {k: v for k, v in row.items() if not k.startswith("_")}
