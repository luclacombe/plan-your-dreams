"""Structure strip: the left-to-right sequence of wall, glass, door and opening at eye level (spec 04, section 3.2).

Painters keep furniture but lose the building's rhythm: they merge two windows across a pier, widen doorways and
turn piers into glass. The strip states that rhythm, measured from the ID and depth passes, one row per separate
piece: each pier its own row, each window and door its own row.

Read along a band just above eye level (1.75 to 2.3 m: above most furniture, below door and window heads). Glass is
read from `id_glass.png`, so a window is a window and not the room behind it. Furniture of the camera's own room is
see-through: its columns take the piece on both sides when they agree, else the wall behind it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from plan_your_dreams.render.inventory import Inventory

BAND = (1.75, 2.3)  # metres above the floor
SKY_ROWS = (0.24, 0.5)  # the sky has no height: count it in these rows (share of the frame height)
MIN_W = 0.015  # narrower runs merge into a neighbour (mullions, specks)
CLOSE_LEAF = 1.5  # a door leaf nearer than this that runs off the frame shows no edges or handle


@dataclass
class Row:
    piece: (
        str  # wall:<ref>:<side> | window:<opening> | leaf:<opening> | room:<room> | outside | railing:<ref> | context
    )
    x0: float
    x1: float
    dist: float | None
    text: str = ""
    beyond: list[str] = field(default_factory=list)  # rooms or 'outside' seen behind glass

    @property
    def kind(self) -> str:
        return self.piece.split(":")[0]


def _piece(o: dict, inv: Inventory, structural: set[str]) -> str | None:
    k = o["kind"]
    if o["ref"] in structural and o["room"] in (inv.cam_room, None):
        return f"column:{o['ref']}"
    if k == "wall":
        if o["part"] in ("lintel", "sill"):
            return None  # part of the opening it frames
        if not inv.outdoor_cam and o["room"] not in (inv.cam_room, None):
            return f"room:{o['room']}"
        return f"wall:{o['ref']}:{o['side']}"
    if k in ("glass", "window_frame"):
        return f"window:{o['opening'] or o['ref']}"
    if k == "door_leaf":
        return f"leaf:{o['opening'] or o['ref']}"
    if k == "railing":
        return f"railing:{o['ref']}"
    if k == "context":
        return "context"
    if k in ("floor", "ceiling", "door_frame"):
        return None
    # objects: see-through in the camera's own space; anything in another room shows that room
    if o["room"] in (inv.cam_room, None):
        return None
    return f"room:{o['room']}"


def strip(inv: Inventory, structural: set[str] | None = None) -> list[Row]:
    """structural: refs of fixtures that are part of the building (columns), read as pieces of their own."""
    ps = inv.passes
    w, h = ps.size
    names: list[str] = [""]
    code_of: dict[str, int] = {}
    lut = np.zeros(max(ps.objects) + 2, np.int32)
    for k, o in ps.objects.items():
        p = _piece(o, inv, structural or set())
        if p is not None:
            code_of.setdefault(p, len(names))
            if code_of[p] == len(names):
                names.append(p)
            lut[k] = code_of[p]
    code = lut[np.clip(ps.ids_glass, 0, len(lut) - 1)]
    sky = ps.sky & (ps.ids_glass == 0)
    if sky.any():
        code_of.setdefault("outside", len(names))
        if code_of["outside"] == len(names):
            names.append("outside")
        code[sky] = code_of["outside"]
    rows_ok = np.zeros(h, bool)
    rows_ok[int(SKY_ROWS[0] * h) : int(SKY_ROWS[1] * h)] = True
    hgt = ps.height
    band = ((hgt >= BAND[0]) & (hgt <= BAND[1]) & ~sky) | (sky & rows_ok[:, None])
    banded = np.where(band, code, 0)
    col = np.zeros(w, np.int32)
    for x in range(w):
        c = banded[:, x]
        c = c[c > 0]
        if len(c):
            col[x] = np.bincount(c).argmax()
    col = _fill(col, names)
    col = _mode(col, 2 * (w // 160) + 1)
    segs = _runs(col)
    segs = _merge_narrow(segs, w)
    rows = []
    for a, b, c in segs:
        piece = names[c]
        m = banded[:, a:b] == c
        d = ps.dist[:, a:b][m & ~ps.sky[:, a:b]]
        dist = float(np.median(d)) if len(d) and piece != "outside" else None
        if piece.startswith("window:"):
            keys = [k for k, o in ps.objects.items() if f"window:{o['opening'] or o['ref']}" == piece]
            dist = float(np.median([ps.objects[k]["dist"] for k in keys])) if keys else dist
        rows.append(
            Row(piece, a / w, b / w, dist, beyond=_beyond(inv, a, b, band) if piece.startswith("window:") else [])
        )
    return rows


def _fill(col: np.ndarray, names: list[str]) -> np.ndarray:
    """columns with nothing structural (furniture in front): the piece on both sides when they agree, else the wall
    next to it (tall furniture stands against walls; a wardrobe beside a door is not a wider door)."""
    col = col.copy()
    w, x = len(col), 0
    while x < w:
        if col[x]:
            x += 1
            continue
        e = x
        while e < w and not col[e]:
            e += 1
        left, right = (col[x - 1] if x else 0), (col[e] if e < w else 0)
        if left and left == right:
            col[x:e] = left
        else:
            walls = [c for c in (left, right) if c and names[c].startswith("wall:")]
            col[x:e] = walls[0] if walls else (left or right)
        x = e
    return col


def _mode(col: np.ndarray, k: int) -> np.ndarray:
    pad = np.pad(col, k // 2, mode="edge")
    return np.array([np.bincount(pad[x : x + k]).argmax() for x in range(len(col))], np.int32)


def _runs(col: np.ndarray) -> list[list[int]]:
    segs: list[list[int]] = []
    for x, c in enumerate(col):
        if segs and segs[-1][2] == c:
            segs[-1][1] = x + 1
        else:
            segs.append([x, x + 1, int(c)])
    return segs


def _merge_narrow(segs: list[list[int]], w: int) -> list[list[int]]:
    while len(segs) > 1:
        narrow = [i for i, s in enumerate(segs) if (s[1] - s[0]) / w < MIN_W]
        if not narrow:
            break
        i = min(narrow, key=lambda i: segs[i][1] - segs[i][0])
        if i == 0:
            j = 1
        elif i == len(segs) - 1:
            j = i - 1
        else:
            j = i - 1 if segs[i - 1][1] - segs[i - 1][0] >= segs[i + 1][1] - segs[i + 1][0] else i + 1
        segs[j] = [min(segs[j][0], segs[i][0]), max(segs[j][1], segs[i][1]), segs[j][2]]
        segs.pop(i)
        merged: list[list[int]] = []
        for s in segs:
            if merged and merged[-1][2] == s[2]:
                merged[-1][1] = s[1]
            else:
                merged.append(s)
        segs = merged
    return segs


def _beyond(inv: Inventory, a: int, b: int, band: np.ndarray) -> list[str]:
    """what the glass in columns a..b looks onto: rooms (other than the camera's), or 'outside'."""
    ps = inv.passes
    behind = ps.ids[:, a:b][band[:, a:b]]
    sky = ps.sky[:, a:b][band[:, a:b]]
    rooms: dict[str, int] = {}
    for k, n in zip(*np.unique(behind[behind > 0], return_counts=True), strict=True):
        r = ps.objects[int(k)]["room"] if int(k) in ps.objects else None
        if r and r != inv.cam_room:
            rooms[r] = rooms.get(r, 0) + int(n)
    if sky.sum():
        rooms["outside"] = rooms.get("outside", 0) + int(sky.sum())
    total = max(1, sum(rooms.values()))
    return [r for r, n in sorted(rooms.items(), key=lambda kv: -kv[1]) if n / total >= 0.2]
