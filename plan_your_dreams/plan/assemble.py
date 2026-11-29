"""From the page raster and the text read on it to a PlanSpec: walls, openings, rooms, scale, in metres.

Code measures; the text only names and scales. Every decision that is a guess is kept as a finding (`Reading.
notes`) with its evidence, so the report can say what was found, what was assumed and what was not found.
"""

from __future__ import annotations

import itertools
import math
import statistics
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from plan_your_dreams import spec
from plan_your_dreams.core import geom
from plan_your_dreams.plan import scale as scl
from plan_your_dreams.plan import vision as V

OUTDOOR = {"balcony", "terrace", "loggia", "garden"}
DEFAULT_HEIGHT = {
    "door": 2.3,
    "front_door": 2.3,
    "double_door": 2.3,
    "sliding_door": 2.3,
    "glass_door": 2.3,
    "window": 1.5,
    "opening": 2.3,
}
INK_SPREAD = 1.0  # px
MAX_OPENING_M = 3.2  # a gap longer than this is two walls ending, not an opening
MAX_PASSAGE_M = 1.8  # a gap with no door or window drawn in it is an opening only up to this width


@dataclass
class Text:
    """what was read on the sheet, in page px (after deskew)."""

    rooms: list[dict] = field(default_factory=list)  # {name, kind, area, at: (x, y), src, call?}
    dims: list[dict] = field(default_factory=list)  # {value_m, text, at, orientation}
    units: str | None = None
    floor_level: int | None = None
    ceiling_height: float | None = None


@dataclass
class Reading:
    plan: dict
    lines: list[V.Seg]
    scale: scl.Scale
    origin: tuple[float, float]
    deskew_deg: float
    kernel: int
    notes: list[dict] = field(default_factory=list)  # {level: info|warn|miss, what, detail}
    rooms_px: list[dict] = field(default_factory=list)  # {id, contour px}
    unmatched_labels: list[dict] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)  # every gap with its decision, for the overlay

    def note(self, level: str, what: str, detail: str) -> None:
        self.notes.append({"level": level, "what": what, "detail": detail})


# ---- deskew --------------------------------------------------------------------------------------------------------
def skew_deg(walls: np.ndarray, min_len: float) -> float:
    """the drawing's rotation (counter-clockwise, degrees) from the slopes of its long straight walls."""
    angs, wts = [], []
    for s in V.pieces(walls, min_len * 2, straighten=False):
        dx, dy = s.q[0] - s.p[0], s.q[1] - s.p[1]
        if s.kind == "h":
            a = -math.degrees(math.atan2(dy, dx))
        elif s.kind == "v":
            a = math.degrees(math.atan2(dx, dy))
        else:
            continue
        if abs(a) < 6:
            angs.append(a)
            wts.append(s.length)
    if not angs:
        return 0.0
    order = np.argsort(angs)
    cum = np.cumsum(np.array(wts)[order])
    return float(np.array(angs)[order][np.searchsorted(cum, cum[-1] / 2)])


# ---- wall network --------------------------------------------------------------------------------------------------
def _touch(a: V.Seg, b: V.Seg, tol: float) -> bool:
    la, lb = LineString([a.p, a.q]), LineString([b.p, b.q])
    return la.distance(lb) <= (a.t + b.t) / 2 + tol


def keep_network(lines: list[V.Seg], tol: float) -> tuple[list[V.Seg], list[V.Seg]]:
    """keeps the connected wall network(s) that carry most of the length; isolated short lines (bold text,
    symbols that survived the mask) are dropped. Returns (kept, dropped)."""
    n = len(lines)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _touch(lines[i], lines[j], tol):
                parent[find(i)] = find(j)
    total: dict[int, float] = {}
    for i, ln in enumerate(lines):
        total[find(i)] = total.get(find(i), 0.0) + ln.length
    if not total:
        return [], []
    biggest = max(total.values())
    keep = [ln for i, ln in enumerate(lines) if total[find(i)] >= 0.15 * biggest]
    drop = [ln for i, ln in enumerate(lines) if total[find(i)] < 0.15 * biggest]
    return keep, drop


# ---- gaps -> openings ----------------------------------------------------------------------------------------------
def classify_gap(g: dict, px_per_m: float | None, door_px: float | None) -> str | None:
    """the kind of opening a gap is, or None when it is not one (filled by a crossing wall, or too wide)."""
    if g["fill"] >= 0.5:
        return None
    width = g["s1"] - g["s0"]
    if px_per_m and width > MAX_OPENING_M * px_per_m:
        return None
    w = g["window"]
    if w["inner"] >= 1 or w["lines"] >= 3:
        return "window"
    d = g["door"]
    if d["score"] >= 0.6:
        return "double_door" if d["double"] else "door"
    limit = MAX_PASSAGE_M * px_per_m if px_per_m else (2.0 * door_px if door_px else None)
    if limit is not None and width <= limit:
        return "opening"
    return None


# ---- rooms ---------------------------------------------------------------------------------------------------------
def solid_raster(shape: tuple[int, int], lines: list[V.Seg], closed: list[tuple[V.Seg, float, float]]) -> np.ndarray:
    """walls drawn as lines (with their openings closed, so rooms stay separate) plus closing bars."""
    m = np.zeros(shape, np.uint8)
    for ln in lines:
        for a, b in ln.parts:
            cv2.line(m, V._ip(ln.at(a)), V._ip(ln.at(b)), 1, max(1, round(ln.t)))
    for ln, s0, s1 in closed:
        cv2.line(m, V._ip(ln.at(s0 - 1)), V._ip(ln.at(s1 + 1)), 1, max(1, round(ln.t)))
    return m.astype(bool)


def free_spaces(solid: np.ndarray, region: tuple[int, int, int, int], min_area_px: float) -> list[np.ndarray]:
    """contours (px) of the free spaces enclosed by walls inside the drawing region."""
    x0, y0, x1, y1 = region
    free = np.zeros(solid.shape, np.uint8)
    free[y0:y1, x0:x1] = 1
    free[solid] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_px:
            continue
        if x <= x0 or y <= y0 or x + w >= x1 or y + h >= y1:
            continue  # reaches the edge of the drawing: outside
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out.append(max(cs, key=cv2.contourArea)[:, 0, :].astype(float))
    return out


def snap_ring(contour: np.ndarray, lines: list[V.Seg], tol: float = 6.0) -> list[tuple[float, float]]:
    """a free-space outline moved onto the wall faces it runs along. The free space stops short of the true face
    (anti-aliased ink, pixel centres), which would make every room a few per cent small and put probes just
    outside it; each edge that runs along a wall is moved onto that wall's face, and corners are recomputed as
    the intersections of consecutive edges."""
    approx = cv2.approxPolyDP(contour.astype(np.float32).reshape(-1, 1, 2), 2.0, True)[:, 0, :].astype(float)
    pts = [tuple(p) for p in approx]
    edges: list[tuple[tuple[float, float], tuple[float, float]]] = []  # (point on the edge, unit direction)
    for a, b in zip(pts, pts[1:] + pts[:1], strict=False):
        L = math.dist(a, b)
        if L < 4:
            continue
        u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        best = None
        for ln in lines:
            if abs(u[0] * ln.u[1] - u[1] * ln.u[0]) > math.sin(math.radians(4)):
                continue
            along, off = ln.proj(mid)
            if along < -ln.t or along > ln.length + ln.t or abs(off) > ln.t / 2 + tol:
                continue
            if best is None or abs(off) < abs(best[1]):
                best = (ln, off)
        if best is not None:
            ln, off = best
            along, _ = ln.proj(mid)
            face = ln.at(along, math.copysign(ln.t / 2, off))
            edges.append((face, ln.u if u[0] * ln.u[0] + u[1] * ln.u[1] > 0 else (-ln.u[0], -ln.u[1])))
        else:
            edges.append((mid, u))
    if len(edges) < 3:
        return pts
    out = []
    for (p1, u1), (p2, u2) in zip(edges[-1:] + edges[:-1], edges, strict=False):
        d = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(d) < 0.05:  # parallel neighbours (an edge split in two): keep the join on the second
            out.append(p2)
            continue
        t = ((p2[0] - p1[0]) * u2[1] - (p2[1] - p1[1]) * u2[0]) / d
        out.append((p1[0] + u1[0] * t, p1[1] + u1[1] * t))
    poly = Polygon(out).buffer(0)
    if poly.geom_type != "Polygon" or poly.area < 0.5 * Polygon(pts).area:
        return pts
    return [tuple(c) for c in poly.exterior.coords[:-1]]


def _kind_of(labels: list[dict]) -> str:
    kinds = [lab["kind"] for lab in labels]
    if {"living", "kitchen"} <= set(kinds) or "living_kitchen" in kinds:
        return "living_kitchen"
    return kinds[0] if kinds else "other"


def _slug(name: str, kind: str, used: set[str]) -> str:
    ascii_name = unicodedata.normalize("NFKD", name or kind).encode("ascii", "ignore").decode()  # "Séjour" -> "Sejour"
    base = "".join(c if c.isalnum() else "_" for c in ascii_name.lower()).strip("_")[:24] or kind
    base = base if base[0].isalnum() else f"r_{base}"
    rid, k = base, 2
    while rid in used:
        rid, k = f"{base}_{k}", k + 1
    used.add(rid)
    return rid


# ---- the reading ---------------------------------------------------------------------------------------------------
def read_geometry(gray: np.ndarray, region: tuple[int, int, int, int], text: Text) -> Reading:
    """gray: the page (already deskewed); region: the drawing's box in px; text: labels and dimensions in px."""
    ink = V.ink_of(gray)
    mask = V.wall_mask(ink, region)
    k = mask.kernel
    walls = V.drop_small(mask.walls, 3 * k)
    segs = V.pieces(walls, 2 * k)
    span = max(region[2] - region[0], region[3] - region[1])
    lines = V.wall_lines(segs, walls, V.line_ink(gray), max_gap=0.3 * span)
    V.snap_ends(lines, tol=3)
    lines, dropped = keep_network(lines, tol=3)
    lines = [ln for ln in lines if ln.length >= 1.5 * ln.t or ln.length >= 4 * k]
    for ln in lines:  # anti-aliased edges count as ink: a wall measures about one pixel too thick
        ln.t = max(1.0, ln.t - INK_SPREAD)

    rd = Reading(plan={}, lines=lines, scale=scl.Scale(None, "none"), origin=(0, 0), deskew_deg=0.0, kernel=k)
    if dropped:
        rd.note("info", "walls", f"{len(dropped)} short isolated strokes were not taken as walls")

    # scale from dimensions first; it decides which plain gaps are passages
    sc = scl.from_dimensions(lines, text.dims) if text.dims else scl.Scale(None, "none")
    door_gaps = [
        g["s1"] - g["s0"] for ln in lines for g in ln.gaps if g["door"]["score"] >= 0.6 and not g["door"]["double"]
    ]
    door_px = statistics.median(door_gaps) if door_gaps else None

    def decide(px_per_m: float | None) -> list[tuple[V.Seg, dict, str | None]]:
        return [(ln, g, classify_gap(g, px_per_m, door_px)) for ln in lines for g in ln.gaps]

    decided = decide(sc.px_per_m)
    min_room_px = (0.6 * sc.px_per_m**2) if sc.px_per_m else (0.5 * (door_px or 3 * k) ** 2)
    closed = [(ln, g["s0"], g["s1"]) for ln, g, kind in decided if kind]
    solid = solid_raster(gray.shape, lines, closed) | walls
    raw = free_spaces(solid, region, min_room_px)
    # snapping to the wall faces can collapse a sliver to a line: such a space is not a room
    raw = [c for c in raw if len({tuple(map(float, p)) for p in snap_ring(c, lines)}) >= 3]
    contours = [np.array(snap_ring(c, lines)) for c in raw]

    # labels -> spaces
    polys = [Polygon(c).buffer(0) for c in contours]
    assigned: dict[int, list[dict]] = {}
    for lab in text.rooms:
        pt = Point(lab["at"])
        hit = next((i for i, p in enumerate(polys) if p.contains(pt)), None)
        if hit is None and polys:
            d, i = min((p.distance(pt), i) for i, p in enumerate(polys))
            hit = i if d <= 2.5 * k + 10 else None
        if hit is None:
            rd.unmatched_labels.append(lab)
        else:
            assigned.setdefault(hit, []).append(lab)

    if sc.px_per_m is None:
        pairs = [
            (polys[i].area, sum(lab["area"] for lab in labs if lab.get("area")))
            for i, labs in assigned.items()
            if any(lab.get("area") for lab in labs)
        ]
        sc = scl.from_areas(pairs)
    # the outline's distance inside the true face, from the printed areas; it corrects wall thickness and rooms
    triples = [
        (polys[i].area, polys[i].length, labs[0]["area"])
        for i, labs in assigned.items()
        if len(labs) == 1 and labs[0].get("area")
    ]
    s_fit, spread = scl.ink_spread(triples, sc.px_per_m if sc.method == "dimensions" else None)
    if sc.method != "dimensions" and s_fit:
        sc = scl.Scale(s_fit, "areas", sc.residual, sc.inliers or len(triples), sc.used or len(triples))
    if abs(spread) >= 0.3:
        for ln in lines:
            ln.t = max(1.0, ln.t - 2 * spread)
        contours = [np.array(snap_ring(c, lines)) for c in raw]
        contours = [c if len({tuple(p) for p in c.tolist()}) >= 3 else np.array(raw[i]) for i, c in enumerate(contours)]
        polys = [Polygon(c).buffer(0) for c in contours]
        rd.note("info", "walls", f"line weight correction: wall faces moved {spread:+.1f} px (from printed areas)")
    if sc.px_per_m is None and door_gaps:
        sc = scl.from_doors(door_gaps)
        rd.note("warn", "scale", f"scale estimated from {len(door_gaps)} door width(s) (0.85 m assumed): check it")
    if sc.px_per_m is None:
        sc = scl.Scale(100.0, "none")
        rd.note(
            "miss", "scale", "no dimensions, areas or doors to scale by: 100 px/m assumed; the plan is not to scale"
        )
    rd.scale = sc
    s = sc.px_per_m
    assert s is not None
    if sc.outliers:
        rd.note(
            "info",
            "scale",
            f"{len(sc.outliers)} dimension(s) did not match the walls: "
            + ", ".join(str(o["text"]) for o in sc.outliers[:8]),
        )

    # outdoor rooms: a balcony label that fell outside every space is enclosed by railings drawn as thin lines
    railings: list[tuple[list[tuple[float, float]], float]] = []
    for lab in list(rd.unmatched_labels):
        if lab["kind"] not in OUTDOOR:
            continue
        found = _outdoor_space(ink, solid, region, lab["at"], min_room_px)
        if found is None:
            rd.note("miss", "rooms", f"outdoor space '{lab['name']}' is labelled but not enclosed: not drawn")
            continue
        contour, rails = found
        contour = np.array(snap_ring(contour, lines))
        contours.append(contour)
        polys.append(Polygon(contour).buffer(0))
        assigned[len(polys) - 1] = [lab]
        rd.unmatched_labels.remove(lab)
        railings += [(r, mask.thin_px) for r in rails]

    # pixel -> metre frame: x right, y up, origin at the lower left of the walls
    xs = [p[0] for ln in lines for p in (ln.p, ln.q)] or [0.0]
    ys = [p[1] for ln in lines for p in (ln.p, ln.q)] or [0.0]
    ox, oy = min(xs), max(ys)
    rd.origin = (ox, oy)

    def m(p: tuple[float, float]) -> list[float]:
        return [round((p[0] - ox) / s, 3), round((oy - p[1]) / s, 3)]

    plan: dict[str, Any] = {
        "schema": spec.tag("plan"),
        "source": {"px_per_m": round(s, 4), "origin_px": [round(ox, 2), round(oy, 2)]},
        "storey": {"ceiling_height": text.ceiling_height or geom.DEFAULT_CEILING},
        "walls": [],
        "openings": [],
        "rooms": [],
        "fixtures": [],
        "points": [],
        "unknowns": [],
    }
    if text.floor_level is not None:
        plan["storey"]["floor_level"] = text.floor_level

    # rooms
    used: set[str] = set()
    for i, c in enumerate(contours):
        ring = [tuple(m(tuple(p))) for p in c]
        if len(ring) < 3:
            continue
        poly = Polygon(ring).buffer(0)
        if poly.geom_type != "Polygon" or poly.area < 0.5:
            continue
        ring = [(round(x, 3), round(y, 3)) for x, y in list(poly.exterior.coords)[:-1]]
        if not Polygon(ring).exterior.is_ccw:
            ring.reverse()
        labs = assigned.get(i, [])
        kind = _kind_of(labs)
        name = " / ".join(lab["name"] for lab in labs if lab.get("name"))
        rid = _slug(labs[0]["name"] if labs else "", kind, used) if labs else _slug("", "space", used)
        room: dict[str, Any] = {"id": rid, "name": name, "kind": kind, "polygon": [list(p) for p in ring]}
        areas = [lab["area"] for lab in labs if lab.get("area")]
        if areas:
            room["printed_area"] = round(sum(areas), 2)
        if kind in OUTDOOR:
            room["outdoor"] = True
        src = labs[0].get("src", "vision") if labs else "derived"
        room["prov"] = {
            "src": "raster",
            "conf": 0.9 if labs else 0.4,
            "note": f"label from {src}" if labs else "no label found",
        }
        if labs and labs[0].get("call"):
            room["prov"]["call"] = labs[0]["call"]
        if not labs:
            rd.note("warn", "rooms", f"space {rid} ({poly.area:.1f} m2) has no label: kind 'other'")
        if areas:
            err = poly.area / sum(areas) - 1
            if abs(err) > 0.05:
                rd.note(
                    "warn", "rooms", f"{rid}: measured {poly.area:.1f} m2 vs printed {sum(areas):.1f} m2 ({err:+.0%})"
                )
        plan["rooms"].append(room)
        rd.rooms_px.append({"id": rid, "contour": c})
    for lab in rd.unmatched_labels:
        rd.note("miss", "rooms", f"label '{lab['name']}' is not inside any enclosed space")

    # walls and openings
    wid = 0
    for ln in lines:
        wid += 1
        w = {
            "id": f"w{wid}",
            "a": m(ln.p),
            "b": m(ln.q),
            "thickness": round(max(0.02, ln.t / s), 3),
            "kind": "interior",
        }
        if geom.wall_len(w) < 0.05:
            continue
        w["prov"] = {"src": "raster", "conf": 0.9}
        ln_id = w["id"]
        plan["walls"].append(w)
        ln.__dict__["wall_id"] = ln_id
    for pts, lw in railings:
        for a, b in itertools.pairwise(pts):
            wid += 1
            w = {"id": f"w{wid}", "a": m(a), "b": m(b), "thickness": round(max(0.03, lw / s), 3), "kind": "railing"}
            if geom.wall_len(w) >= 0.1:
                w["prov"] = {"src": "raster", "conf": 0.7, "note": "thin line around an outdoor space"}
                plan["walls"].append(w)
    oid = 0
    for ln, g, kind in decided:
        wall_id = ln.__dict__.get("wall_id")
        rd.gaps.append({"a": ln.at(g["s0"]), "b": ln.at(g["s1"]), "kind": kind, "evidence": g})
        if not kind or not wall_id:
            continue
        oid += 1
        width = (g["s1"] - g["s0"]) / s
        o: dict[str, Any] = {
            "id": f"o{oid}",
            "wall": wall_id,
            "kind": kind,
            "at": round((g["s0"] + g["s1"]) / 2 / s, 3),
            "width": round(width, 3),
            "height": DEFAULT_HEIGHT[kind],
        }
        conf = {"window": 0.85, "door": min(0.95, g["door"]["score"]), "double_door": min(0.9, g["door"]["score"])}.get(
            kind, 0.5
        )
        o["prov"] = {"src": "raster", "conf": round(float(conf), 2)}
        if kind in ("door", "double_door"):
            d = g["door"]
            side_pt = ln.at((g["s0"] + g["s1"]) / 2, d["side"] * (ln.t / 2 + 0.3 * s))
            o["door"] = {
                "hinge": "a" if abs(d["hinge_s"] - g["s0"]) < abs(d["hinge_s"] - g["s1"]) else "b",
                "swing": "outside",
            }
            o["x_swing_pt"] = m(side_pt)
        plan["openings"].append(o)
    _finish(plan, rd)
    rd.plan = plan
    return rd


def _outdoor_space(
    ink: np.ndarray, solid: np.ndarray, region: tuple[int, int, int, int], at: tuple[float, float], min_area: float
) -> tuple[np.ndarray, list[list[tuple[float, float]]]] | None:
    """the space around an outdoor label bounded by any drawn line, and its edges that are not walls."""
    x0, y0, x1, y1 = region
    block = (ink | solid).astype(np.uint8)
    block = cv2.dilate(block, np.ones((3, 3), np.uint8))
    free = np.zeros(ink.shape, np.uint8)
    free[y0:y1, x0:x1] = 1
    free[block.astype(bool)] = 0
    _n, lab = cv2.connectedComponents(free, connectivity=4)
    # the label sits on its own text: look for the nearest free pixel around it
    cx, cy = round(at[0]), round(at[1])
    best = None
    for r in range(0, 60, 3):
        for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r), (r, r), (-r, -r), (r, -r), (-r, r)):
            x, y = cx + dx, cy + dy
            if y0 <= y < y1 and x0 <= x < x1 and lab[y, x] > 0:
                best = lab[y, x]
                break
        if best:
            break
    if not best:
        return None
    comp = (lab == best).astype(np.uint8)
    ys, xs = np.nonzero(comp)
    if xs.min() <= x0 + 1 or ys.min() <= y0 + 1 or xs.max() >= x1 - 2 or ys.max() >= y1 - 2 or comp.sum() < min_area:
        return None
    # close the holes text leaves, then trace
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    approx = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 3.0, True)[:, 0, :]
    pts = [tuple(map(float, p)) for p in approx]
    # edges not on a wall face are railings; the free space stops 1 px short of the line, so push them out
    sol = cv2.dilate(solid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    rails: list[list[tuple[float, float]]] = []
    run: list[tuple[float, float]] = []
    poly = Polygon(pts)
    cen = poly.centroid
    for a, b in zip(pts, pts[1:] + pts[:1], strict=False):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        on_wall = sol[round(mid[1]), round(mid[0])]
        if on_wall:
            if len(run) >= 2:
                rails.append(run)
            run = []
            continue

        def out(p: tuple[float, float]) -> tuple[float, float]:
            d = (p[0] - cen.x, p[1] - cen.y)
            n = math.hypot(*d) or 1
            return (p[0] + 2 * d[0] / n, p[1] + 2 * d[1] / n)

        if not run:
            run = [out(a)]
        run.append(out(b))
    if len(run) >= 2:
        rails.append(run)
    return c, rails


def _finish(plan: dict, rd: Reading) -> None:
    """door swings, opening and wall kinds from the rooms; defaults listed as unknowns."""
    polys = geom.room_polygons(plan)
    rooms = {r["id"]: r for r in plan["rooms"]}

    def indoor(rid: str) -> bool:
        return rid in rooms and not rooms[rid].get("outdoor")

    for o in plan["openings"]:
        pt = o.pop("x_swing_pt", None)
        joined = geom.rooms_joined(plan, o)
        sides = set(joined.values())
        if "door" in o and pt is not None:
            swing = geom.room_at(plan, tuple(pt), polys, tol=0.1)
            if swing not in sides:
                swing = next((r for r in joined.values() if r != "outside"), "outside")
            o["door"]["swing"] = swing
        if o["kind"] == "door" and "outside" in sides and any(indoor(r) for r in sides):
            o["kind"] = "front_door"
        if o["kind"] == "window" and any(rooms.get(r, {}).get("outdoor") for r in sides) and o["width"] >= 0.7:
            o["kind"] = "glass_door"
            o["height"] = DEFAULT_HEIGHT["glass_door"]
        if o["kind"] == "window" and sides <= {"outside"}:
            rd.note("warn", "openings", f"{o['id']}: window with no room on either side")
    by_wall: dict[str, list[dict]] = {}
    for o in plan["openings"]:
        by_wall.setdefault(o["wall"], []).append(o)
    for w in plan["walls"]:
        if w["kind"] == "railing":
            continue
        n = max(2, int(geom.wall_len(w) / 0.3))
        sides = {"left": set(), "right": set()}
        for i in range(n):
            t = geom.wall_len(w) * (i + 0.5) / n
            for side in ("left", "right"):
                sides[side].add(geom.probe(plan, w, t, side, polys))
        outer = any(all(not indoor(r) for r in rs) for rs in sides.values())
        if not outer:
            continue
        kinds = {o["kind"] for o in by_wall.get(w["id"], [])}
        w["kind"] = "facade" if kinds & {"window", "glass_door"} else "exterior" if "front_door" in kinds else "party"
        w["prov"]["note"] = "outer wall; facade, exterior or party judged from its openings"
    plan["unknowns"] = [
        {
            "field": "storey.ceiling_height",
            "value": plan["storey"]["ceiling_height"],
            "reason": "not read on the plan; default",
        },
        {
            "field": "openings.*.height",
            "value": DEFAULT_HEIGHT,
            "reason": "a plan does not show opening heights; defaults by kind",
        },
        {
            "field": "openings.*.sill",
            "value": geom.SILL_DEFAULT,
            "reason": "sills are not on the plan; contract defaults",
        },
        {
            "field": "source.px_per_m",
            "value": rd.scale.px_per_m,
            "reason": f"scale method: {rd.scale.method}; {rd.scale.note()}",
        },
    ]
    if any(w["kind"] == "railing" for w in plan["walls"]):
        plan["unknowns"].append(
            {
                "field": "walls.railing.height",
                "value": 1.0,
                "reason": "railing height not on the plan; contract default",
            }
        )
