"""Inventory: what the camera actually sees, measured from the passes (spec 04, section 1), and which items are
barely visible (section 2).

Per object and per item (an item = all objects with the same spec and ref; parts kept apart):
- visible pixels and share of the frame, pixel box, horizontal span (fractions of the width), centre;
- in-frame share: the projected (unclipped) box clipped by the frame, over this item's own objects only;
- hidden share: inside its own projected box, pixels of something nearer versus its own visible pixels;
- distance (median ray distance of its pixels), room, and whether it is seen through glass or an opening.

Glass is counted in `id_glass.png`; everything else in `id.png`, where glass is see-through, so an object behind a
window is visible and marked `through_glass`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from plan_your_dreams.render.passes import Passes

NOISE = 0.0002  # share of the frame below which a region is noise, not something the painter should see
SURFACE_KINDS = {"wall", "floor", "ceiling"}
OPENING_KINDS = {"door_leaf", "door_frame", "window_frame", "glass"}
OBJECT_KINDS = {"fixture", "furniture", "decor", "light", "outdoor", "other"}

# barely visible (spec 04, section 2; thresholds from the prototype's graded loops)
FAINT_HIDDEN = 0.6  # mostly behind something nearer
FAINT_IN_FRAME = 0.3  # mostly outside the frame
FAINT_PX = 0.0005  # only a few pixels
FAINT_FAR, FAINT_FAR_SHARE = 6.0, 0.005  # far away and small ...
CLEAR_FAR = (0.9, 0.2, 0.003)  # ... unless fully in frame (>= 90%), unhidden (< 20%) and at least 0.3% of the frame
CLEAR_SHARE = 0.01  # 1% of the frame or more is never faint
MAIN_ROOM = 0.25  # a room is a main part of the frame at this share (or when the camera stands in it)


@dataclass
class Stats:
    px: int = 0
    share: float = 0.0
    box: tuple[float, float, float, float] | None = None  # visible pixels, frame units (x0, y0, x1, y1)
    cx: float = 0.5
    dist: float = 0.0
    in_frame: float = 1.0
    hidden: float = 0.0
    through_glass: float = 0.0  # share of its pixels seen through glass

    @property
    def edges(self) -> list[str]:
        """frame edges this region touches."""
        if not self.box:
            return []
        x0, y0, x1, y1 = self.box
        eps = 0.004
        hits = (("left", x0 <= eps), ("right", x1 >= 1 - eps), ("top", y0 <= eps), ("bottom", y1 >= 1 - eps))
        return [n for n, hit in hits if hit]

    @property
    def cut_off(self) -> bool:
        """part of it lies outside the frame (and it touches the edge there)."""
        return self.in_frame < 0.95 and bool(self.edges)


@dataclass
class Item:
    """one thing in the scene: a furnish item, a fixture, an opening (door, window), a wall piece, a surface."""

    key: str  # "<spec>:<ref>" (walls, floors and ceilings: one per object)
    spec: str
    ref: str | None
    kind: str
    room: str | None
    objects: list[int]
    stats: Stats
    parts: dict[str, Stats] = field(default_factory=dict)  # named parts -> their own stats (0 px included)
    faint: list[str] = field(default_factory=list)  # reasons it is barely visible; [] = clearly visible

    @property
    def label(self) -> str:
        """the name the checklist and the judge use for it."""
        return self.ref or self.key

    @property
    def category(self) -> str:
        if self.kind in SURFACE_KINDS:
            return "surface"
        if self.kind in OPENING_KINDS:
            return "opening"
        if self.kind == "railing":
            return "railing"
        if self.kind == "context":
            return "context"
        return "object"

    @property
    def visible_parts(self) -> list[str]:
        return [p for p, s in self.parts.items() if s.share >= NOISE]

    @property
    def hidden_parts(self) -> list[str]:
        return [p for p, s in self.parts.items() if s.share < NOISE]


@dataclass
class Inventory:
    shot: str
    cam_room: str
    outdoor_cam: bool
    items: list[Item]
    room_share: dict[str, float]  # room -> share of the frame its objects cover
    sky_share: float
    passes: Passes

    def by_label(self) -> dict[str, Item]:
        return {it.label: it for it in self.items}

    def visible(self) -> list[Item]:
        return [it for it in self.items if it.stats.share >= NOISE]

    def faint_labels(self) -> set[str]:
        return {it.label for it in self.items if it.faint}


def _clip_share(box: list[float] | None) -> float:
    if not box:
        return 0.0
    x0, y0, x1, y1 = box
    full = max(1e-9, (x1 - x0) * (y1 - y0))
    return max(0.0, min(x1, 1) - max(x0, 0)) * max(0.0, min(y1, 1) - max(y0, 0)) / full


def _union(boxes: list[list[float]]) -> list[float] | None:
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _stats(ps: Passes, keys: list[int], ids: np.ndarray, glass_ids: np.ndarray) -> Stats:
    """measure the pixels of these objects; `ids` is the pass they are counted in."""
    w, h = ps.size
    mine = np.isin(ids, keys)
    n = int(mine.sum())
    projected = [ps.objects[k]["bbox"] for k in keys]
    out = Stats(px=n, share=n / (w * h), in_frame=round(min(1.0, _clip_share(_union(projected))), 3))
    dists = [ps.objects[k]["dist"] for k in keys]
    out.dist = round(float(np.median(dists)), 2) if dists else 0.0
    if not n:
        return out
    ys, xs = np.nonzero(mine)
    out.box = (xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h)
    out.cx = round(float(xs.mean() + 0.5) / w, 3)
    d = ps.dist[mine]
    if not all(ps.objects[k]["glass"] for k in keys):  # glass is not in the depth pass: keep the object's distance
        out.dist = round(float(np.median(d)), 2)
    out.through_glass = round(float(np.isin(glass_ids[mine], ps.glass_keys).mean()), 3) if ids is not glass_ids else 0.0
    # hidden share: within each object's own projected box (clipped), pixels of something else nearer than its front
    front_n = own_n = 0
    for k in keys:
        b = ps.objects[k]["bbox"]
        if not b:
            continue
        x0, x1 = int(max(b[0], 0) * w), int(np.ceil(min(b[2], 1) * w))
        y0, y1 = int(max(b[1], 0) * h), int(np.ceil(min(b[3], 1) * h))
        if x1 <= x0 or y1 <= y0:
            continue
        own = ids[y0:y1, x0:x1] == k
        if not own.any():
            continue
        near = (
            float(np.percentile(ps.dist[y0:y1, x0:x1][own], 10))
            if not ps.objects[k]["glass"]
            else ps.objects[k]["dist"]
        )
        other = ~mine[y0:y1, x0:x1] & ~ps.sky[y0:y1, x0:x1] & (ps.dist[y0:y1, x0:x1] < near - 0.15)
        front_n += int(other.sum())
        own_n += int(own.sum())
    out.hidden = round(front_n / max(1, front_n + own_n), 3)
    return out


def _item_key(o: dict[str, Any]) -> str:
    if o["kind"] in SURFACE_KINDS or o["ref"] is None:  # each wall piece, floor and ceiling is its own item
        return f"{o['spec']}:{o['ref']}:{o['kind']}:{o['side']}:{o['seg']}:{o['part']}:{o['opening']}:{o['key']}"
    return f"{o['spec']}:{o['ref']}"


def build(ps: Passes, cam_room: str, outdoor_cam: bool = False) -> Inventory:
    groups: dict[str, list[dict[str, Any]]] = {}
    for o in ps.meta["objects"]:
        groups.setdefault(_item_key(o), []).append(o)
    items: list[Item] = []
    for key, objs in groups.items():
        glass = [o["key"] for o in objs if o["glass"]]
        solid = [o["key"] for o in objs if not o["glass"]]
        # an item's stats: solid objects in id.png, glass objects in id_glass.png, merged
        parts_of: dict[str, list[int]] = {}
        for o in objs:
            if o["part"] and o["kind"] not in SURFACE_KINDS:
                parts_of.setdefault(o["part"], []).append(o["key"])
        st = _merge(
            [_stats(ps, solid, ps.ids, ps.ids_glass)] if solid else [],
            [_stats(ps, glass, ps.ids_glass, ps.ids_glass)] if glass else [],
            ps,
            [o["key"] for o in objs],
        )
        body = [o for o in objs if not o["part"]] or objs
        kind = body[0]["kind"]
        rooms = [o["room"] for o in body if o["room"]]
        it = Item(
            key=key,
            spec=objs[0]["spec"],
            ref=objs[0]["ref"],
            kind=kind,
            room=max(set(rooms), key=rooms.count) if rooms else None,
            objects=[o["key"] for o in objs],
            stats=st,
        )
        for part, keys in parts_of.items():
            g = [k for k in keys if ps.objects[k]["glass"]]
            s = [k for k in keys if not ps.objects[k]["glass"]]
            it.parts[part] = _merge(
                [_stats(ps, s, ps.ids, ps.ids_glass)] if s else [],
                [_stats(ps, g, ps.ids_glass, ps.ids_glass)] if g else [],
                ps,
                keys,
            )
        items.append(it)
    room_share: dict[str, float] = {}
    for it in items:
        if it.room:
            room_share[it.room] = room_share.get(it.room, 0.0) + it.stats.share
    inv = Inventory(
        shot=ps.shot,
        cam_room=cam_room,
        outdoor_cam=outdoor_cam,
        items=sorted(items, key=lambda i: -i.stats.share),
        room_share={k: round(v, 4) for k, v in room_share.items()},
        sky_share=round(float(ps.sky.mean()), 4),
        passes=ps,
    )
    mark_faint(inv)
    return inv


def _merge(solid: list[Stats], glass: list[Stats], ps: Passes, keys: list[int]) -> Stats:
    parts = solid + glass
    if len(parts) == 1:
        return parts[0]
    w, h = ps.size
    px = sum(s.px for s in parts)
    boxes = [s.box for s in parts if s.box]
    out = Stats(
        px=px,
        share=px / (w * h),
        in_frame=round(min(1.0, _clip_share(_union([ps.objects[k]["bbox"] for k in keys]))), 3),
        dist=min(s.dist for s in parts) if parts else 0.0,
    )
    if boxes:
        out.box = (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
        out.cx = round(sum(s.cx * s.px for s in parts) / max(1, px), 3)
        out.hidden = round(sum(s.hidden * s.px for s in parts) / max(1, px), 3)
        out.through_glass = round(sum(s.through_glass * s.px for s in parts) / max(1, px), 3)
    return out


def faint_reasons(it: Item) -> list[str]:
    s = it.stats
    why = []
    if s.hidden >= FAINT_HIDDEN:
        why.append("mostly hidden behind something nearer")
    if s.in_frame < FAINT_IN_FRAME:
        why.append("mostly outside the picture")
    if s.share < FAINT_PX:
        why.append("only a few pixels")
    clear = s.in_frame >= CLEAR_FAR[0] and s.hidden < CLEAR_FAR[1] and s.share >= CLEAR_FAR[2]
    if s.dist >= FAINT_FAR and s.share < FAINT_FAR_SHARE and not clear:
        why.append(f"far away, about {s.dist:.0f} m")
    return why


def mark_faint(inv: Inventory) -> None:
    """barely visible: mostly hidden, mostly outside the frame, tiny, or far and small. Only objects (never doors,
    windows, walls or surfaces); never 1% of the frame or more; never the most prominent object of a room that is a
    main part of the frame. Faint items stay in the first prompt: the judge decides whether they cause trouble."""
    objs = [it for it in inv.visible() if it.category == "object"]
    top: dict[str, Item] = {}
    for it in objs:
        if it.room and (it.room not in top or it.stats.share > top[it.room].stats.share):
            top[it.room] = it
    main = {r for r, s in inv.room_share.items() if s >= MAIN_ROOM} | {inv.cam_room}
    for it in objs:
        if it.stats.share >= CLEAR_SHARE or (it.room in main and top.get(it.room) is it):
            continue
        it.faint = faint_reasons(it)
