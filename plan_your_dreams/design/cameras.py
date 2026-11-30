"""Camera planner: plan.json + furnish.json -> shots.json (at least one shot per room).

Code only, no model: candidates per room (corners, doorways looking in, a grid), each scored in 2D by ray casting
against walls, posed door leaves and tall furniture, with a door state chosen per shot. User-directed cameras
(`input/shots.json`) are kept as given and only get warnings.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts). Spec: docs/specs/02-design.md.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from plan_your_dreams import spec
from plan_your_dreams.core import geom
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.design import overlay
from plan_your_dreams.design.layout import angle_diff, bearing, norm_deg, r3
from plan_your_dreams.design.space import PASSAGES, Space, footprint, is_solid, z_range
from plan_your_dreams.spec import checks

NAME = "cameras"
PICTURE = "work/cameras/cameras.png"  # the plan with the furniture and the numbered cameras, for the checkpoint

LENSES = (16, 18, 20, 24)  # mm on a 36 mm sensor: 97, 91, 84 and 74 degrees across
RESOLUTION = (1280, 720)
SENSOR = 36.0
WALL_MIN = 0.35  # m between the lens and any wall face
ITEM_MIN = 0.25  # m between the lens and a solid item
COLUMN_MIN = checks.MIN_LEAF_CLEARANCE  # columns and shafts get the same clearance as open leaves
OCCLUDES = 1.3  # items and walls taller than this block the view at eye level
GRID = 0.3
CLEAR = 0.5  # m: no wall, railing or tall solid this close to the lens inside the horizontal view
LOW_WALL = 0.6  # walls and railings at least this tall count for the clearance (below the frame edge at eye height)
TALL_ITEM = 1.0  # solid items at least this tall count too
PITCHES = (-4.0, -8.0, -12.0)  # indoors: small tilts only
PITCHES_OUTDOOR = (-4.0, -8.0, -12.0, -18.0, -24.0, -30.0)
PITCHES_SMALL = (
    -8.0,
    -12.0,
    -18.0,
    -24.0,
    -30.0,
    -36.0,
)  # a small room's fixtures sit below a level frame: tilt to show them
TILT_COST = 0.01  # per degree: of two tilts that show the same fixtures the smaller one wins
FLOOR_TARGET = 0.5  # share of the floor in view that should fall inside the frame
FRAME_MARGIN = 2.0  # degrees of slack at the frame edges
BINS = 180  # horizontal view profile, 2 degrees each
SLIVER = 0.15  # a view of another room narrower than this share of the frame invites invented furniture
GLIMPSE = 0.2  # ... and one at least this wide is a glimpse that helps
KEY_WEIGHT = {
    "bed": 3.0, "sofa": 3.0, "kitchen_run": 3.0, "kitchen_island": 2.0, "dining_table": 2.0, "tv_unit": 2.0,
    "desk": 2.0, "bathtub": 2.0, "shower": 2.0, "toilet": 1.5, "basin": 1.5, "fireplace": 1.5,
    "outdoor_table": 1.5, "wardrobe": 1.0, "built_in": 1.0, "tall_unit": 1.0, "sideboard": 1.0, "bookshelf": 0.8,
    "bench": 0.7, "armchair": 0.6, "stair": 1.5,
}  # fmt: skip
SMALL_ROOM = 6.0  # m2: below this a room gets the small-room camera (widest lens, corner or doorway, long diagonal)
WIDE_LENSES = (14, 16)  # mm: 104 and 97 degrees across; the widest that still paints faithfully
MIN_AREA = 1.0  # m2: below this there is nothing to photograph (a shaft, a sliver)
UNPHOTOGRAPHED = {"storage", "other"}  # cupboards and unnamed leftovers are skipped below UNPHOTOGRAPHED_BELOW
UNPHOTOGRAPHED_BELOW = 4.0
NEAR_WALL = 1.0  # m: a wall this close fills the frame ...
MOSTLY_WALL = 0.5  # ... and when it does across this share of the view the picture is mostly wall
KEYS_SHOWN = 0.4  # share of the key items' weight in frame at which a close wall no longer makes a picture of nothing
MIN_COVERAGE = 0.3  # share of the room's floor in view below which the camera is warned about


def pretty(kind: str) -> str:
    return kind.replace("_", " ")


# ---- the scene -----------------------------------------------------------------------------------------------------
@dataclass
class Variant:
    doors: dict[str, float]
    forced_closed: list[str]
    segs: np.ndarray
    leaves: list[tuple[str, geom.Vec, geom.Vec]]


class Scene:
    """walls, doors, fixtures and furniture of one plan, ready for ray casting."""

    def __init__(self, plan: dict, furnish: dict | None):
        self.space = Space(plan)
        self.plan = self.space.plan
        self.items = [{**f, "layer": "shell"} for f in self.plan["fixtures"]] + list((furnish or {}).get("items", []))
        self.doors = [o for o in self.plan["openings"] if o["kind"] in geom.DOOR_KINDS and "door" in o]
        self.solid = [i for i in self.items if is_solid(i)]
        tall = [i for i in self.solid if z_range(i)[1] > OCCLUDES]
        self.tall_segs = [seg for i in tall for seg in _poly_segs(footprint(i))]
        self.walls = [w for w in self.plan["walls"] if w["height"] >= OCCLUDES]
        self.room_ids = list(self.space.rooms)
        self.default_doors = {o["id"]: geom.door_angle(o) for o in self.doors}
        self.clear_segs = self._clear_segs()

    def _clear_segs(self) -> np.ndarray:
        """the faces of every wall, railing and tall solid that the lens must keep CLEAR of (passages are gaps)."""
        segs: list[tuple[geom.Vec, geom.Vec]] = []
        by_wall: dict[str, list[dict]] = {}
        for o in self.plan["openings"]:
            if o["kind"] in PASSAGES:
                by_wall.setdefault(o["wall"], []).append(o)
        for w in self.plan["walls"]:
            if w["height"] < LOW_WALL:
                continue
            gaps = sorted(geom.opening_span(o) for o in by_wall.get(w["id"], []))
            t, pieces = 0.0, []
            for g0, g1 in gaps:
                if g0 > t + 1e-6:
                    pieces.append((t, g0))
                t = max(t, g1)
            if t < geom.wall_len(w) - 1e-6:
                pieces.append((t, geom.wall_len(w)))
            for a, b in pieces:
                line = LineString([geom.along(w, a), geom.along(w, b)])
                segs += _poly_segs(line.buffer(w["thickness"] / 2, cap_style="flat"))
        for i in self.solid:
            if z_range(i)[1] >= TALL_ITEM:
                segs += _poly_segs(footprint(i))
        return np.array(segs, dtype=float).reshape(-1, 2, 2)

    def variant(self, doors: dict[str, float], forced: list[str] | None = None) -> Variant:
        segs: list[tuple[geom.Vec, geom.Vec]] = list(self.tall_segs)
        by_wall: dict[str, list[dict]] = {}
        for o in self.plan["openings"]:
            by_wall.setdefault(o["wall"], []).append(o)
        leaves = []
        for w in self.walls:
            gaps = []
            for o in by_wall.get(w["id"], []):
                if o["kind"] == "opening" or (o["kind"] in geom.DOOR_KINDS and doors.get(o["id"], 0) > 0):
                    gaps.append(geom.opening_span(o))
            t = 0.0
            for g0, g1 in sorted(gaps):
                if g0 > t + 1e-6:
                    segs.append((geom.along(w, t), geom.along(w, g0)))
                t = max(t, g1)
            if t < geom.wall_len(w) - 1e-6:
                segs.append((geom.along(w, t), geom.along(w, geom.wall_len(w))))
        for o in self.doors:
            ang = doors.get(o["id"], 0.0)
            leaf = geom.door_leaf(self.plan, o, ang) if ang > 0 else None
            if leaf:
                segs.append((leaf.hinge, leaf.tip))
                leaves.append((o["id"], leaf.hinge, leaf.tip))
        return Variant(dict(doors), forced or [], np.array(segs, dtype=float).reshape(-1, 2, 2), leaves)


def _poly_segs(poly: Any) -> list[tuple[geom.Vec, geom.Vec]]:
    c = list(poly.exterior.coords)
    return [(tuple(a), tuple(b)) for a, b in pairwise(c)]


def los_blocked(cam: geom.Vec, pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """for each target point: does any segment cross the straight line from the camera to it?"""
    if not len(pts) or not len(segs):
        return np.zeros(len(pts), bool)
    c = np.asarray(cam)
    d = pts - c  # (P, 2)
    s0, e = segs[:, 0], segs[:, 1] - segs[:, 0]  # (M, 2)
    rel = s0 - c  # (M, 2)
    denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]  # (P, M)
    ok = np.abs(denom) > 1e-12
    safe = np.where(ok, denom, 1.0)
    t = (rel[None, :, 0] * e[None, :, 1] - rel[None, :, 1] * e[None, :, 0]) / safe
    u = (rel[None, :, 0] * d[:, None, 1] - rel[None, :, 1] * d[:, None, 0]) / safe
    hit = ok & (t > 1e-6) & (t < 1 - 1e-6) & (u >= 0) & (u <= 1)
    return hit.any(axis=1)


def ray_profile(cam: geom.Vec, segs: np.ndarray, bins: int = BINS) -> tuple[np.ndarray, np.ndarray]:
    """(bearing of each ray in degrees, distance to the first thing it hits)."""
    ang = np.linspace(-180, 180, bins, endpoint=False) + 180 / bins
    dirs = np.stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))], axis=1)
    s0, e = segs[:, 0], segs[:, 1] - segs[:, 0]
    rel = s0 - np.asarray(cam)
    denom = dirs[:, None, 0] * e[None, :, 1] - dirs[:, None, 1] * e[None, :, 0]
    ok = np.abs(denom) > 1e-12
    safe = np.where(ok, denom, 1.0)
    t = (rel[None, :, 0] * e[None, :, 1] - rel[None, :, 1] * e[None, :, 0]) / safe
    u = (rel[None, :, 0] * dirs[:, None, 1] - rel[None, :, 1] * dirs[:, None, 0]) / safe
    hit = ok & (t > 1e-6) & (u >= 0) & (u <= 1)
    return ang, np.where(hit, t, np.inf).min(axis=1)


# ---- one candidate position, one door state ------------------------------------------------------------------------
@dataclass
class Spot:
    at: geom.Vec
    kind: str  # corner, doorway, grid
    toward: float | None = None  # a heading worth trying (a doorway looks straight in)
    diag: list[float] = field(default_factory=list)  # headings across the room's long diagonal (small rooms)


@dataclass
class View:
    spot: Spot
    variant: Variant
    grid_seen: np.ndarray  # LOS to each floor grid point of the room
    item_seen: list[np.ndarray]  # LOS to 5 sample points per key item
    win_seen: np.ndarray  # LOS to each window midpoint
    bearings: np.ndarray
    t_hit: np.ndarray
    other: np.ndarray  # per ray: the first thing it hits lies in another room
    clear_t: np.ndarray  # per ray: distance to the nearest wall face, railing or tall solid


@dataclass
class Shot:
    spot: Spot
    heading: float
    lens: float
    doors: dict[str, float]
    forced: list[str]
    score: dict[str, Any]
    seen: np.ndarray  # room grid points seen
    total: float = 0.0
    in_frame: list[str] = field(default_factory=list)
    clear: float = math.inf  # nearest wall, railing or tall solid inside the horizontal view
    view: View | None = None
    pitch: float = 0.0


class RoomPlanner:
    def __init__(self, scene: Scene, room_id: str):
        self.scene, self.id = scene, room_id
        sp = scene.space
        self.room = sp.rooms[room_id]
        self.poly = sp.polys[room_id]
        self.outdoor = bool(self.room["outdoor"])
        self.eye = geom.DEFAULT_EYE_OUTDOOR if self.outdoor else geom.DEFAULT_EYE
        minx, miny, maxx, maxy = self.poly.bounds
        xs, ys = np.arange(minx + GRID / 2, maxx, GRID), np.arange(miny + GRID / 2, maxy, GRID)
        gx, gy = np.meshgrid(xs, ys)
        keep = shapely.contains_xy(self.poly, gx.ravel(), gy.ravel())
        self.grid = np.stack([gx.ravel()[keep], gy.ravel()[keep]], axis=1)
        self.keys = [i for i in scene.items if i["room"] == room_id and _weight(i) > 0]
        self.key_w = np.array([_weight(i) for i in self.keys])
        self.key_pts = np.array([_sample_points(i) for i in self.keys]).reshape(-1, 5, 2)
        self.windows = [
            (
                (e.point(eo.t0)[0] + e.point(eo.t1)[0]) / 2,
                (e.point(eo.t0)[1] + e.point(eo.t1)[1]) / 2,
                eo.sill + eo.height / 2,
            )
            for e in sp.edges(room_id)
            for eo in e.openings
            if eo.window
        ]
        self.win_pts = np.array([(x, y) for x, y, _ in self.windows]).reshape(-1, 2)
        self.area = self.poly.area
        self.small = not self.outdoor and self.area < SMALL_ROOM
        self.lenses = WIDE_LENSES if self.small else LENSES
        self.axes = sorted({round(norm_deg(e.heading + k * 90), 1) for e in sp.edges(room_id) for k in range(4)})
        self.columns = [footprint(i) for i in scene.solid if i["kind"] in ("column", "shaft") and i["room"] == room_id]

    # ---- candidates
    def spots(self) -> list[Spot]:
        sp = self.scene.space
        margins = (0.25 if self.outdoor else WALL_MIN, 0.25, 0.15) if not self.small else (WALL_MIN, 0.25, 0.15, 0.1)
        inner = next((b for m in margins if not (b := self.poly.buffer(-m)).is_empty), None)
        if inner is None:
            return []
        out: list[Spot] = []
        depths = (0.9, 0.6, 0.35) if self.small else (0.9,)
        for o, _, mid in sp.passage_mouths(self.id):
            # a doorway looking in: 0.9 m inside the room, in line with the opening, looking straight in
            e0, e1 = geom.opening_ends(self.scene.plan, o)
            centre = geom.mul(geom.add(e0, e1), 0.5)
            inward = geom.sub(mid, centre)  # 0.5 m into the room
            u = (inward[0] / math.hypot(*inward), inward[1] / math.hypot(*inward))
            for depth in depths:  # a small room has no room for the full 0.9 m: the depths that fit
                at = geom.add(centre, geom.mul(u, depth))
                if inner.contains(Point(at)):
                    out.append(Spot(at, "doorway", math.degrees(math.atan2(u[1], u[0]))))
        coords = [tuple(p) for p in self.poly.exterior.coords][:-1]
        for i, v in enumerate(coords):
            prev, nxt = coords[i - 1], coords[(i + 1) % len(coords)]
            u1, u2 = geom.sub(prev, v), geom.sub(nxt, v)
            n1, n2 = math.hypot(*u1), math.hypot(*u2)
            if not n1 or not n2:
                continue
            for off in (0.55, 0.4, 0.3) if self.small else (0.55,):
                at = (v[0] + u1[0] / n1 * off + u2[0] / n2 * off, v[1] + u1[1] / n1 * off + u2[1] / n2 * off)
                if inner.contains(Point(at)):
                    out.append(Spot(at, "corner"))
        step = float(np.clip(math.sqrt(self.area / 45), 0.4, 0.8))
        minx, miny, maxx, maxy = inner.bounds
        x = minx
        while x <= maxx:
            y = miny
            while y <= maxy:
                if inner.contains(Point(x, y)):
                    out.append(Spot((x, y), "grid"))
                y += step
            x += step
        solids = [footprint(i) for i in sc_solid(self.scene, self.id)]

        def clear_of(gap: float) -> list[Spot]:
            near = unary_union([f.buffer(gap) for f in solids])
            return [
                s
                for s in out
                if not near.contains(Point(s.at))
                and not any(c.distance(Point(s.at)) < COLUMN_MIN for c in self.columns)
            ]

        def dedupe(spots: list[Spot]) -> list[Spot]:
            keep: list[Spot] = []
            for s in spots:
                if not any(math.dist(s.at, k.at) < 0.25 for k in keep):
                    keep.append(s)
            return keep

        free = clear_of(ITEM_MIN)
        if self.small:
            # a small room may have to squeeze past its fixtures; and the view from the door looking in, which shows
            # the fixtures best, stands where a fixture beside the doorway leaves less than ITEM_MIN
            squeezed = clear_of(0.1)
            free = free + [s for s in squeezed if s.kind == "doorway" and s not in free]
            if not free:
                free = squeezed
            if any(s.kind != "grid" for s in free):  # a corner or a doorway, never mid-room
                free = [s for s in free if s.kind != "grid"]
        return dedupe(free)

    def headings(self, spot: Spot) -> list[float]:
        hs = list(self.axes)
        c = self.poly.centroid
        hs.append(bearing(spot.at, (c.x, c.y)))
        top = sorted(range(len(self.keys)), key=lambda i: -self.key_w[i])[:3]
        hs += [bearing(spot.at, tuple(self.keys[i]["box"]["at"])) for i in top]
        if spot.toward is not None:
            hs.append(spot.toward)
        if self.small:  # look across the room's longest diagonal: toward the two corners farthest from the lens
            far = sorted(coords_of(self.poly), key=lambda p: -math.dist(spot.at, p))[:2]
            spot.diag = [norm_deg(bearing(spot.at, p)) for p in far if math.dist(spot.at, p) > 0.5]
            if (
                len(self.keys) > 1
            ):  # ... and toward the middle of the fixtures, so that a wide lens takes in all of them
                ang = [math.radians(bearing(spot.at, tuple(k["box"]["at"]))) for k in self.keys]
                mid = math.degrees(math.atan2(sum(map(math.sin, ang)), sum(map(math.cos, ang))))
                spot.diag.append(norm_deg(mid))
            hs += spot.diag
        out: list[float] = []
        for h in hs:
            if math.dist(spot.at, (c.x, c.y)) < 0.05:
                continue
            if all(angle_diff(h, o) > 4 for o in out):
                out.append(norm_deg(h))
        return out

    # ---- doors
    def variants(self, spot: Spot) -> list[Variant]:
        sc = self.scene
        base = dict(sc.default_doors)
        forced = [
            o["id"]
            for o in sc.doors
            if base[o["id"]] > 0 and _leaf_distance(sc.plan, o, base[o["id"]], spot.at) < checks.MIN_LEAF_CLEARANCE
        ]
        v0 = {**base, **dict.fromkeys(forced, 0.0)}
        mine = {o["id"] for o in sc.doors if self.id in sc.space.joined[o["id"]].values()}
        v1 = {**v0, **dict.fromkeys(mine, 0.0)}
        v2 = dict.fromkeys(base, 0.0)
        out, seen = [], []
        for doors, f in ((v0, forced), (v1, forced), (v2, forced)):
            if doors not in seen:
                seen.append(doors)
                out.append(sc.variant(doors, f))
        return out

    # ---- views and scoring
    def view(self, spot: Spot, variant: Variant) -> View:
        cam = spot.at
        segs = variant.segs
        grid_seen = ~los_blocked(cam, self.grid, segs)
        item_seen = []
        for pts in self.key_pts:
            # aim at points a little toward the camera so an item never hides itself
            toward = pts + 0.06 * (np.asarray(cam) - pts) / np.maximum(
                np.linalg.norm(np.asarray(cam) - pts, axis=1, keepdims=True), 1e-6
            )
            item_seen.append(~los_blocked(cam, toward, segs))
        win_seen = ~los_blocked(cam, self.win_pts, segs) if len(self.win_pts) else np.zeros(0, bool)
        bearings, t_hit = ray_profile(cam, segs)
        t_use = np.where(np.isfinite(t_hit), t_hit, 30.0)
        ends = np.asarray(cam) + np.stack(
            [np.cos(np.radians(bearings)), np.sin(np.radians(bearings))], axis=1
        ) * np.maximum((t_use - 0.3)[:, None], 0.0)
        own = shapely.contains_xy(self.poly, ends[:, 0], ends[:, 1])
        elsewhere = np.zeros(len(own), bool)
        for rid, poly in self.scene.space.polys.items():
            if rid != self.id:
                elsewhere |= shapely.contains_xy(poly, ends[:, 0], ends[:, 1])
        clear_t = (
            ray_profile(cam, self.scene.clear_segs)[1] if len(self.scene.clear_segs) else np.full(len(bearings), np.inf)
        )
        return View(spot, variant, grid_seen, item_seen, win_seen, bearings, t_hit, elsewhere & ~own, clear_t)

    def score(self, v: View, heading: float, lens: float, pitch: float | None = None) -> Shot:
        cam = np.asarray(v.spot.at)
        hfov = 2 * math.degrees(math.atan(SENSOR / 2 / lens))
        vfov = 2 * math.degrees(math.atan(SENSOR * RESOLUTION[1] / RESOLUTION[0] / 2 / lens))
        half = hfov / 2

        def in_fov(pts: np.ndarray) -> np.ndarray:
            d = pts - cam
            a = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - heading + 180) % 360 - 180
            return (np.abs(a) <= half) & (np.hypot(d[:, 0], d[:, 1]) > 0.3)

        seen = v.grid_seen & in_fov(self.grid)
        coverage = float(seen.mean()) if len(seen) else 0.0
        # a small room's fixtures sit below a level frame at close range: when no tilt is given, the tilt that shows
        # the most key items (then the smaller one) is the camera's pitch, and the items are scored at that tilt
        tilts = (0.0, *PITCHES_SMALL) if (self.small and pitch is None) else (0.0 if pitch is None else pitch,)
        keys, in_frame, cut, best_tilt = -1.0, [], 0.0, tilts[0]
        for tilt in tilts:
            k_sum, k_frame, k_cut = 0.0, [], 0.0
            if len(self.keys):
                tot = float(self.key_w.sum())
                for i, it in enumerate(self.keys):
                    pts = self.key_pts[i]
                    d = np.hypot(*(pts - cam).T)
                    z0, z1 = z_range(it)
                    dd = np.maximum(d, 0.1)
                    # in the frame vertically when its top is above the bottom edge and its base below the top edge
                    vert = in_frame_vertically(z0, z1, dd, self.eye, tilt, vfov)
                    vis = float((v.item_seen[i] & in_fov(pts) & vert).mean())
                    k_sum += self.key_w[i] * vis / tot
                    if vis >= 0.6:
                        k_frame.append(it["kind"])
                    elif vis > 0:
                        k_cut += self.key_w[i] / tot
            if k_sum - TILT_COST * abs(tilt) > keys - TILT_COST * abs(best_tilt) + 1e-9 or keys < 0:
                keys, in_frame, cut, best_tilt = k_sum, k_frame, k_cut, tilt
        window = float((v.win_seen & in_fov(self.win_pts)).mean()) if len(self.win_pts) else 0.0
        # the view profile: things too close to the lens, slices of other rooms
        a = (v.bearings - heading + 180) % 360 - 180
        m = np.abs(a) <= half
        t = np.where(np.isfinite(v.t_hit), v.t_hit, 30.0)[m]
        edge = np.abs(a[m]) > half * 0.7
        clear = float(np.where(np.isfinite(v.clear_t), v.clear_t, 30.0)[m].min()) if m.any() else math.inf
        close = np.clip((1.2 - t) / 1.2, 0, 1)
        close_pen = float((close * np.where(edge, 2.0, 1.0)).mean()) if len(t) else 0.0
        wall_close = float((t < NEAR_WALL).mean()) if len(t) else 0.0
        other = v.other[m]
        sliver, glimpse, runs = 0.0, 0.0, []
        if other.any():
            idx = np.flatnonzero(np.diff(np.concatenate([[0], other.astype(int), [0]])))
            for s, e in zip(idx[::2], idx[1::2], strict=True):
                frac = (e - s) / len(other)
                runs.append(round(float(frac), 2))
                touches = s == 0 or e == len(other)
                if frac < SLIVER:
                    sliver += (1 + 0.5 * touches) * (1 - frac / SLIVER)
                elif GLIMPSE <= frac <= 0.5 and not glimpse:
                    glimpse = 1.0
        dev = min(angle_diff(heading, ax) for ax in [*self.axes, *v.spot.diag])  # a small room's diagonal is aimed at
        align = float(np.clip((dev - 15) / 30, 0, 1))
        lens_cost = 0.06 * (20 - lens) if lens < 20 else 0.01 * (lens - 20)  # a wide lens distorts: prefer 20
        if self.small:
            lens_cost = 0.0  # a small room needs all the view it can get: the coverage term picks the widest lens
        total = (
            3.0 * coverage + 2.5 * keys + 0.4 * window + 0.3 * glimpse
            - 3.0 * align - 1.5 * close_pen - 1.5 * sliver - 0.4 * cut - lens_cost
        )  # fmt: skip
        breakdown = {
            "total": round(total, 3), "coverage": round(coverage, 3), "key_items": round(keys, 3),
            "windows": round(window, 3), "glimpse": glimpse, "alignment_penalty": round(align, 3),
            "near_penalty": round(close_pen, 3), "sliver_penalty": round(sliver, 3), "cut_off": round(cut, 3),
            "other_room_runs": runs, "spot": v.spot.kind, "heading_off_axis_deg": round(dev, 1),
            "clearance_m": round(min(clear, 30.0), 2), "wall_close_share": round(wall_close, 3),
        }  # fmt: skip
        return Shot(
            v.spot, norm_deg(heading), lens, v.variant.doors, v.variant.forced_closed, breakdown, seen, total, in_frame,
            clear=clear, view=v, pitch=best_tilt if pitch is None else pitch,
        )  # fmt: skip

    def framing(
        self, v: View, heading: float, lens: float, pitch: float, eye: float | None = None
    ) -> tuple[float, float, list[str]]:
        """(share of the floor in view that lies inside the frame, share of the key items' weight in the frame,
        the kinds of key items that are) for a camera at this pitch."""
        eye = self.eye if eye is None else eye
        cam = np.asarray(v.spot.at)
        hfov = 2 * math.degrees(math.atan(SENSOR / 2 / lens))
        vfov = 2 * math.degrees(math.atan(SENSOR * RESOLUTION[1] / RESOLUTION[0] / 2 / lens))

        def in_fov(pts: np.ndarray) -> np.ndarray:
            d = pts - cam
            a = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - heading + 180) % 360 - 180
            return (np.abs(a) <= hfov / 2) & (np.hypot(d[:, 0], d[:, 1]) > 0.3)

        seen = v.grid_seen & in_fov(self.grid)
        floor = 0.0
        if seen.any():
            d = np.hypot(*(self.grid[seen] - cam).T)
            elev = -np.degrees(np.arctan2(eye, d))
            floor = float(((elev >= pitch - vfov / 2 + FRAME_MARGIN) & (elev <= pitch + vfov / 2)).mean())
        keys, kinds = 0.0, []
        if len(self.keys):
            tot = float(self.key_w.sum())
            for i, it in enumerate(self.keys):
                pts = self.key_pts[i]
                z0, z1 = z_range(it)
                dd = np.maximum(np.hypot(*(pts - cam).T), 0.1)
                vis = float((v.item_seen[i] & in_fov(pts) & in_frame_vertically(z0, z1, dd, eye, pitch, vfov)).mean())
                keys += self.key_w[i] * vis / tot
                if vis >= 0.6:
                    kinds.append(it["kind"])
        return floor, keys, kinds

    def choose_pitch(self, v: View, heading: float, lens: float, eye: float | None = None) -> tuple[float, dict]:
        """the smallest tilt down that brings the floor (and the main items) into a room too shallow for a level
        camera: at eye height the floor only enters the frame beyond eye / tan(half the vertical angle)."""
        options = PITCHES_OUTDOOR if self.outdoor else PITCHES
        f0, k0, _ = self.framing(v, heading, lens, 0.0, eye)
        if f0 >= FLOOR_TARGET:
            return 0.0, {}
        best = (0.0, f0, k0)
        for p in options:
            f, k, _ = self.framing(v, heading, lens, p, eye)
            if k < k0 - 0.1:
                continue  # tilting must not lose the main items off the top
            if f > best[1] + 1e-9:
                best = (p, f, k)
            if f >= FLOOR_TARGET:
                best = (p, f, k)
                break
        if best[0] == 0.0 or best[1] < f0 + 0.1:
            return 0.0, {}
        e = self.eye if eye is None else eye
        sees_from = e / math.tan(math.radians(self._vhalf(lens)))
        why = (
            f"floor in frame {f0:.2f} -> {best[1]:.2f}: a level camera at {e} m sees the floor only beyond "
            f"{sees_from:.1f} m"
        )
        return best[0], {"pitch": best[0], "pitch_why": why}

    @staticmethod
    def _vhalf(lens: float) -> float:
        return math.degrees(math.atan(SENSOR * RESOLUTION[1] / RESOLUTION[0] / 2 / lens))

    def spot_shots(self, spot: Spot, headings: list[float]) -> list[Shot]:
        """every way to shoot from one spot: each door state, heading and lens, scored."""
        out: list[Shot] = []
        for variant in self.variants(spot):
            view = self.view(spot, variant)
            out += [self.score(view, h, lens) for h in headings for lens in self.lenses]
        return out

    def candidates(self) -> list[Shot]:
        return [shot for spot in self.spots() for shot in self.spot_shots(spot, self.headings(spot))]


def in_frame_vertically(z0: float, z1: float, d: np.ndarray, eye: float, pitch: float, vfov: float) -> np.ndarray:
    """is any part of something spanning heights z0..z1 at horizontal distance d inside the frame? pitch is in degrees,
    negative = looking down."""
    top = np.degrees(np.arctan2(z1 - eye, d))
    base = np.degrees(np.arctan2(z0 - eye, d))
    return (top >= pitch - vfov / 2 + 3) & (base <= pitch + vfov / 2)


def sc_solid(scene: Scene, room_id: str) -> list[dict]:
    return [i for i in scene.solid if i["room"] == room_id]


def coords_of(poly: Any) -> list[geom.Vec]:
    return [tuple(p) for p in poly.exterior.coords][:-1]


def _weight(item: dict) -> float:
    if item["kind"] in KEY_WEIGHT:
        return KEY_WEIGHT[item["kind"]]
    fp = footprint(item)
    return 0.4 if is_solid(item) and fp.area > 0.5 and item["kind"] not in ("rug", "column", "shaft") else 0.0


def _sample_points(item: dict) -> list[geom.Vec]:
    c = tuple(item["box"]["at"])
    corners = geom.box_corners(item["box"])
    return [c] + [geom.add(c, geom.mul(geom.sub(k, c), 0.9)) for k in corners]


def _leaf_distance(plan: dict, o: dict, angle: float, at: geom.Vec) -> float:
    leaf = geom.door_leaf(plan, o, angle)
    return LineString([leaf.hinge, leaf.tip]).distance(Point(at)) if leaf else math.inf


# ---- selection -----------------------------------------------------------------------------------------------------
def wanted_shots(room: dict, area: float) -> int:
    if room["outdoor"]:
        return 1
    if area >= 40:
        return 3
    if area >= 22 or (room["kind"] == "living_kitchen" and area >= 18):
        return 2
    return 1


def skip_reason(room: dict, area: float) -> str | None:
    """only what is not a room to look at: a shaft or sliver, a cupboard, an unnamed leftover. A bathroom, a toilet or
    a corridor of any size gets a camera, because the report promises an image per room."""
    if area < MIN_AREA or (area < UNPHOTOGRAPHED_BELOW and room["kind"] in UNPHOTOGRAPHED):
        return f"too small to photograph usefully ({area:.1f} m2)"
    return None


def intent(shot: Shot, where: str, room: dict) -> str:
    what = ", ".join(dict.fromkeys(pretty(k) for k in shot.in_frame[:3])) or "the room"
    return f"{room.get('name') or room['id']}: {what} from {where}"


def plan_room(scene: Scene, room_id: str, count: int) -> list[tuple[Shot, str]]:
    p = RoomPlanner(scene, room_id)
    cands = p.candidates()
    clear = [c for c in cands if c.clear >= CLEAR]
    if (
        not clear and p.small and cands
    ):  # nothing reaches 0.5 m: keep the cameras with the most room in front of the lens
        best_clear = max(c.clear for c in cands)
        clear = [c for c in cands if c.clear >= best_clear - 0.1]
    cands = clear or cands  # a room where nothing keeps clear still gets its best camera, with a warning
    chosen: list[Shot] = []
    for _ in range(count):
        best, best_v = None, -math.inf
        union = np.zeros(len(p.grid), bool)
        for c in chosen:
            union |= c.seen
        for c in cands:
            if chosen:
                gain = float((c.seen & ~union).sum()) / max(len(p.grid), 1)
                if gain < 0.2 or any(
                    angle_diff(c.heading, o.heading) < 45 and math.dist(c.spot.at, o.spot.at) < 2.0 for o in chosen
                ):
                    continue
                v = c.total + 2.0 * gain
            else:
                v = c.total
            if v > best_v:
                best, best_v = c, v
        if best is None:
            break
        chosen.append(best)
    out = []
    for c in chosen:
        assert c.view is not None
        if p.small and c.pitch != 0.0:  # a small room's tilt was chosen to show its fixtures
            why = {
                "pitch": c.pitch,
                "pitch_why": f"fixtures in a small room sit below a level frame: tilted {abs(c.pitch):g} degrees down",
            }
        else:
            c.pitch, why = p.choose_pitch(c.view, c.heading, c.lens)
        if why:
            c.score.update(why)
            c.in_frame = p.framing(c.view, c.heading, c.lens, c.pitch)[2] or c.in_frame
        where = {"doorway": "the doorway", "corner": "the corner", "grid": "inside the room"}[c.spot.kind]
        out.append((c, where))
    return out


def warnings_for(scene: Scene, shot: dict) -> list[str]:
    """what a person should know about a camera: steep angle, closeness to leaves, walls and items."""
    out: list[str] = []
    plan = scene.plan
    room = scene.space.rooms.get(shot["room"])
    at = Point(shot["at"])
    if room is None:
        return [f"unknown room {shot['room']}"]
    axes = {round(norm_deg(e.heading + k * 90), 1) for e in scene.space.edges(shot["room"]) for k in range(4)}
    dev = min(angle_diff(shot["heading"], a) for a in axes)
    if dev > 30:
        out.append(f"steep angle ({dev:.0f} degrees off the walls): less faithful")
    wall_d = scene.space.polys[shot["room"]].exterior.distance(at)
    if wall_d < 0.3:
        out.append(f"camera is {wall_d:.2f} m from a wall: wall edges near the lens get painted as extra doors")
    for oid, ang in shot["doors"].items():
        o = next((o for o in scene.doors if o["id"] == oid), None)
        if o is not None and ang > 0:
            d = _leaf_distance(plan, o, ang, shot["at"])
            if d < checks.MIN_LEAF_CLEARANCE:
                out.append(f"within {d:.2f} m of the open leaf of {oid}: it may be painted as an extra door")
    for it in scene.solid:
        if footprint(it).contains(at) and shot["eye"] < z_range(it)[1]:
            out.append(f"camera is inside {it['id']}")
    out += framing_warnings(scene, shot)
    return out


def view_warnings(score: dict[str, Any]) -> list[str]:
    """what the camera's score says about a picture that would show mostly wall, or little of the room."""
    out: list[str] = []
    if score.get("wall_close_share", 0.0) >= MOSTLY_WALL and score.get("key_items", 0.0) < KEYS_SHOWN:
        out.append(
            f"mostly wall: {score['wall_close_share']:.0%} of the view looks at a wall closer than {NEAR_WALL:g} m, "
            "so little of the room will show; move the camera back or aim it across the room"
        )
    if score.get("coverage", 1.0) < MIN_COVERAGE:
        out.append(
            f"only {score['coverage']:.0%} of the room's floor is in view: most of the room is out of the picture"
        )
    return out


def framing_warnings(scene: Scene, shot: dict) -> list[str]:
    """clearance of the lens inside its horizontal view, and a floor that falls below the frame (a camera we never
    move: the person gets the numbers and a suggested tilt)."""
    out: list[str] = []
    p = RoomPlanner(scene, shot["room"])
    lens = shot["lens"]
    half = math.degrees(math.atan(SENSOR / 2 / lens))
    heading = shot["heading"]
    variant = scene.variant({**scene.default_doors, **shot["doors"]})
    view = p.view(Spot(tuple(shot["at"]), "user"), variant)
    a = (view.bearings - heading + 180) % 360 - 180
    m = np.abs(a) <= half
    clear = float(np.where(np.isfinite(view.clear_t), view.clear_t, 30.0)[m].min()) if m.any() else math.inf
    if clear < CLEAR:
        out.append(
            f"a wall, railing or tall item is {clear:.2f} m from the lens inside the view (keep {CLEAR} m): "
            "it fills part of the frame"
        )
    out += view_warnings(p.score(view, heading, lens, shot["pitch"]).score)
    floor, _, _ = p.framing(view, heading, lens, shot["pitch"], shot["eye"])
    if floor < FLOOR_TARGET / 2:
        tilt, _ = p.choose_pitch(view, heading, lens, shot["eye"]) if shot["pitch"] == 0 else (0.0, {})
        hint = f"; pitching down about {abs(tilt):.0f} degrees would bring it in" if tilt else ""
        out.append(
            f"only {floor:.0%} of the floor in view falls inside the frame at pitch {shot['pitch']:g}: floor and low "
            f"furniture sit below the frame{hint}"
        )
    return out


def user_shots(run: Run, scene: Scene) -> list[dict]:
    path = run.path("input", "shots.json")
    if not path.exists():
        return []
    given = spec.load(path, "shots")
    out = []
    for s in geom.normalize(plan=scene.plan, shots=given)["shots"]["shots"]:
        explicit = set(next(g for g in given["shots"] if g["id"] == s["id"]).get("doors", {}))
        for o in scene.doors:  # close the leaves next to the lens, unless the person chose that door's state
            ang = s["doors"].get(o["id"], 0)
            if (
                o["id"] not in explicit
                and ang > 0
                and _leaf_distance(scene.plan, o, ang, s["at"]) < checks.MIN_LEAF_CLEARANCE
            ):
                s["doors"][o["id"]] = 0.0
        s["user_directed"] = True
        s["warnings"] = [*s.get("warnings", []), *warnings_for(scene, s)]
        out.append(s)
    return out


def plan_shots(plan: dict, furnish: dict | None, given: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """(shots, skipped rooms with reasons). `given` are user-directed shots, kept as they are."""
    scene = Scene(plan, furnish)
    shots: list[dict] = list(given or [])
    covered = {s["room"] for s in shots}
    skipped: list[dict] = []
    for room in scene.plan["rooms"]:
        rid = room["id"]
        if rid in covered:
            continue
        area = scene.space.polys[rid].area
        if why := skip_reason(room, area):
            skipped.append({"room": rid, "reason": why})
            continue
        picks = plan_room(scene, rid, wanted_shots(room, area))
        if not picks:
            skipped.append(
                {"room": rid, "reason": "no camera position keeps clear of walls, furniture and door leaves"}
            )
            continue
        for n, (c, where) in enumerate(picks):
            sid = rid if n == 0 else f"{rid}_{n + 1}"
            outdoor = bool(room["outdoor"])
            shot: dict[str, Any] = {
                "id": sid, "room": rid, "at": [r3(c.spot.at[0]), r3(c.spot.at[1])],
                "eye": geom.DEFAULT_EYE_OUTDOOR if outdoor else geom.DEFAULT_EYE,
                "heading": r3(c.heading), "pitch": c.pitch, "lens": c.lens,
                "kind": "outdoor" if outdoor else "interior",
                "intent": intent(c, where, room), "doors": {k: v for k, v in c.doors.items()},
                "user_directed": False, "score": c.score, "warnings": [],
            }  # fmt: skip
            if c.forced:
                shot["score"]["closed_for_clearance"] = c.forced
            if c.clear < CLEAR:
                shot["warnings"].append(
                    f"a wall, railing or tall item is {c.clear:.2f} m from the lens inside the view (wanted {CLEAR} m)"
                )
            shot["warnings"] += view_warnings(c.score)
            if c.total < 1.0:
                shot["warnings"].append(f"weak view (score {c.total:.2f}): check the camera plan for this room")
            shots.append(shot)
    order = {r["id"]: i for i, r in enumerate(scene.plan["rooms"])}
    shots.sort(key=lambda s: (order.get(s["room"], 99), s["id"]))
    return shots, skipped


# ---- the stage -----------------------------------------------------------------------------------------------------
def inputs(run: Run) -> list[str]:
    return ["plan.json", "furnish.json", "input/shots.json"]  # user-directed cameras, when given


def outputs(run: Run) -> list[str]:
    return ["shots.json"]


def run(run: Run, **opts: Any) -> None:
    plan = run.load("plan")
    if errs := checks.plan_errors(plan):
        raise spec.SpecError("plan.json", errs)
    furnish = run.load("furnish") if run.exists("furnish") else None
    scene = Scene(plan, furnish)
    given = user_shots(run, scene)
    shots, skipped = plan_shots(plan, furnish, given)
    doc: dict[str, Any] = {
        "schema": spec.tag("shots"),
        "resolution": list(RESOLUTION),
        "sensor_mm": SENSOR,
        "shots": shots,
    }
    if skipped:
        doc["x_skipped"] = skipped
    mine = {s["id"] for s in shots if not s["user_directed"]}
    errs = [e for e in checks.shots_errors(plan, doc, furnish) if any(f"shot {i}:" in e for i in mine)]
    if errs:  # the planner must never write a camera its own checks reject
        raise spec.SpecError("shots.json", errs)
    run.save("shots", doc)
    for s in skipped:
        print(f"cameras: no shot for {s['room']}: {s['reason']}", file=sys.stderr)
    for s in shots:
        for w in s["warnings"]:
            print(f"cameras: {s['id']}: {w}", file=sys.stderr)


# ---- the picture of the cameras (the guided checkpoint) ----------------------------------------------------------
def refresh(run: Run, status: str = "") -> None:
    """redraw the camera picture from the shots.json that is there now. It runs every time the stage is asked for
    (ran, up to date or provided), because shots.json is often edited by hand after the stage ran: the picture must
    show the cameras that will render, not the ones the planner wrote. Free: no model, no Blender."""
    if not (run.exists("shots") and run.exists("plan")):
        return
    try:
        shots = run.load("shots")
        furnish = run.load("furnish") if run.exists("furnish") else None
        overlay.render_topdown(run.load("plan"), furnish, shots, run.path(PICTURE), shots.get("sensor_mm", SENSOR))
    except (spec.SpecError, KeyError, ValueError, TypeError) as e:
        print(f"cameras: could not draw {PICTURE}: {e}", file=sys.stderr)
        return
    if status in ("ran", "provided"):
        print(f"cameras: the cameras are in shots.json at the run root; the picture of them is {PICTURE}")


def checkpoint_hint(run: Run) -> str:
    """what a person or agent needs at the guided checkpoint after this stage."""
    return (
        f"The cameras are in {run.path('shots.json')} (shots.json at the run root; edit it to move, add or remove a "
        f"view). The picture of them, numbered like the views in the report, is {run.path(PICTURE)}. After editing "
        f"shots.json, run `dreams cameras {run.dir}` to redraw the picture."
    )
