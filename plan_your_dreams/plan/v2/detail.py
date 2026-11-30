"""Zoomed re-reads: small elements looked at again in close-up crops of the sheet.

The first read sees the whole drawing; on a large flat that is still well under the sheet's own detail, and the small
things that change a 3D model are the first to go: a column against a wall, a door's frame posts, a shower tray, a
wall-hung basin. One extra card (role `plan_reader`) shows the reader close-up crops where those matter:

- every wet room (bathroom, toilet, laundry), for fixtures, their mounting and the door;
- every beam with its ends, for the columns or walls it rests on;
- the front door;
- the smallest rooms (cupboards, meter and storage cupboards), for their doors;
- doors whose hinge side the first read did not give or was unsure of (the swing arc is small at full-sheet size).

The reader gets, per crop, the elements it already reported there (in that crop's pixels) and corrects or adds.
Code merges conservatively: an added column, shaft or fixture is kept when nothing of its kind is already within
reach; a door's width, swing and hinge post are taken from the close-up (frame posts are measurable there); a door
it adds is kept (the checks still hold a door with no wall); nothing is removed (a removal becomes a note in the
report).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.core.tasks import TaskFailed, run_tasks
from plan_your_dreams.plan import vocab
from plan_your_dreams.plan.v2 import read as RD
from plan_your_dreams.plan.v2 import register as G

MAX_CROPS = 8
SIDE = 1100  # px: a close-up is shown at least this large on its long side (enlarged when the sheet has less)
WET = {"bathroom", "toilet", "utility"}

PROMPT = """You read an architect's floor plan earlier. Below are {N} close-up crops of the same drawing (image k is \
crop k), each with the elements you reported there, in that crop's pixels (x right, y down). Look closely at each \
crop and correct your reading. Report, in each crop's own pixels:
- columns and posts (solid or hatched squares, often at the end of a beam or against a wall), shafts;
- fixtures: toilet, basin, shower (tray or screen), bath, sink, washing machine or dryer, ventilation unit; with \
mount "wall_hung" or "floor" when the drawing or legend shows it, and a note for anything printed with it;
- doors: centre, clear width between the frame posts in px, the two spaces it joins, the space the leaf opens into, \
hinge_at (the frame post the leaf turns on: the centre of its swing arc), and kind;
- what in the crop you reported before that is not there (by id), in "not_there".
Only what the crop shows. A crop may show nothing new: then return empty lists for it.
{LEGEND}
{ITEMS}

Return only JSON: {{"crops": [{{"crop": 1, "columns": [[x0, y0, x1, y1]], "shafts": [[x0, y0, x1, y1]], \
"fixtures": [{{"kind": "", "room": "", "box": [x0, y0, x1, y1], "mount": null, "note": ""}}], \
"doors": [{{"at": [x, y], "width_px": 0, "between": ["", ""], "swings_into": "", "hinge_at": [x, y], \
"kind": ""}}], \
"not_there": [""]}}]}}"""

SCHEMA = {"type": "object", "properties": {"crops": {"type": "array", "items": {"type": "object"}}},
          "required": ["crops"]}  # fmt: skip


def _bbox(pts: Any) -> tuple[float, float, float, float] | None:
    try:
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
    except (TypeError, ValueError, IndexError):
        return None
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def targets(rd: dict, ppm: float) -> list[tuple[str, tuple[float, float, float, float]]]:
    """(why, page-px box) of the close-ups worth taking, most useful first, at most MAX_CROPS."""
    m = lambda x: x * ppm
    out: list[tuple[str, tuple[float, float, float, float]]] = []
    hinge: list[tuple[str, tuple[float, float, float, float]]] = []
    rooms = [r for r in rd.get("rooms") or [] if isinstance(r, dict) and len(r.get("polygon") or []) >= 3]
    for r in rooms:
        kind = vocab.room_kind(r.get("type", ""), r.get("id", ""))
        if kind in WET:
            b = _bbox(r["polygon"])
            if b:
                out.append((f"the {r.get('id')}: fixtures, their mounting, its door", b))
    for b in rd.get("beams") or []:
        if G._ok_box(b):
            x0, y0, x1, y1 = (float(v) for v in b[:4])
            out.append(("the beam and what it rests on at both ends", (x0, y0, x1, y1)))
    for o in rd.get("doors") or []:
        if o.get("at") is not None and vocab.door_kind(o.get("kind", "")) == "front_door":
            x, y = float(o["at"][0]), float(o["at"][1])
            out.append(("the front door: its frame posts and width", (x - m(1.0), y - m(1.0), x + m(1.0), y + m(1.0))))
    for o in rd.get("doors") or []:  # a hinge side not read: the arc is clearer close up
        kind = vocab.door_kind(o.get("kind", ""))
        if o.get("at") is None or kind in ("double_door", "sliding_door", "opening", "glass_door"):
            continue
        if o.get("hinge_at") is None or o.get("hinge_sure") is False:
            x, y = float(o["at"][0]), float(o["at"][1])
            hinge.append(("a door's hinge side: which frame post the leaf turns on",
                          (x - m(0.9), y - m(0.9), x + m(0.9), y + m(0.9))))  # fmt: skip
    small = []
    for r in rooms:
        p = Polygon(r["polygon"]).buffer(0)
        if not p.is_empty and not r.get("outdoor") and p.area < m(1) * m(1) * 3.0:
            small.append((p.area, r))
    for _, r in sorted(small, key=lambda t: t[0]):
        b = _bbox(r["polygon"])
        if b:
            out.append((f"the {r.get('id')}: its door", b))
    out += hinge
    pad = m(0.5)
    boxes = [(why, (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)) for why, b in out]
    merged: list[tuple[str, tuple[float, float, float, float]]] = []
    for why, b in boxes:  # a target inside one already taken adds nothing
        if any(b[0] >= c[0] - m(0.2) and b[1] >= c[1] - m(0.2) and b[2] <= c[2] + m(0.2) and b[3] <= c[3] + m(0.2)
               for _, c in merged):  # fmt: skip
            continue
        merged.append((why, b))
    return merged[:MAX_CROPS]


def _crop(gray: np.ndarray, b: tuple[float, float, float, float]) -> tuple[np.ndarray, RD.View]:
    h, w = gray.shape
    x0, y0 = max(0, round(b[0])), max(0, round(b[1]))
    x1, y1 = min(w, round(b[2])), min(h, round(b[3]))
    crop = gray[y0:y1, x0:x1]
    k = RD.native_k(crop.shape, max_pixels=1_800_000)
    k = max(k, min(SIDE / max(1, max(crop.shape)), 3.0)) if k >= 1 else k  # enlarge a small close-up
    im = cv2.resize(crop, (max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))),
                    interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)  # fmt: skip
    return im, RD.View((x0, y0, x1, y1), k)


def _inside(view: RD.View, p: Any) -> bool:
    x0, y0, x1, y1 = view.box
    return p is not None and x0 <= float(p[0]) <= x1 and y0 <= float(p[1]) <= y1


def _listed(rd: dict, view: RD.View) -> str:
    rows = []
    ids = rd.get("struct_ids") or {}
    for key in ("doors", "fixtures"):
        for e in rd.get(key) or []:
            p = e.get("at") if key == "doors" else e.get("box")
            c = p if key == "doors" else ([(p[0] + p[2]) / 2, (p[1] + p[3]) / 2] if G._ok_box(p) else None)
            if not _inside(view, c):
                continue
            if key == "doors":
                h = e.get("hinge_at")
                hinge = f", hinged at {[round(v) for v in view.to_view(h)]}" if h is not None else ", hinge not read"
                rows.append(f"{e.get('id')} door at {[round(v) for v in view.to_view(e['at'])]}, width "
                            f"{round(float(e.get('width_px') or 0) * view.k)} px, {e.get('between')}, opens into "
                            f"{e.get('swings_into')}{hinge}")  # fmt: skip
            else:
                b0, b1 = view.to_view(p[:2]), view.to_view(p[2:4])
                rows.append(f"{e.get('id')} {e.get('kind')} box {[round(v) for v in (*b0, *b1)]}")
    for key in ("columns", "beams", "shafts"):
        for i, b in enumerate(rd.get(key) or []):
            if G._ok_box(b) and (_inside(view, b[:2]) or _inside(view, b[2:4])):
                b0, b1 = view.to_view(b[:2]), view.to_view(b[2:4])
                name = (ids.get(key) or [])[i] if i < len(ids.get(key) or []) else f"{key[0]}{i + 1}"
                rows.append(f"{name} {key[:-1]} box {[round(v) for v in (*b0, *b1)]}")
    return "; ".join(rows) or "none"


def _page_pt(view: RD.View, p: Any) -> list[float] | None:
    try:
        return list(view.to_page(p)) if p is not None else None
    except (TypeError, ValueError, IndexError):
        return None


def _center(b: Any) -> np.ndarray:
    return np.array([(float(b[0]) + float(b[2])) / 2, (float(b[1]) + float(b[3])) / 2])


def merge(rd: dict, crops: list[dict], views: list[RD.View], ppm: float) -> tuple[dict, dict]:
    """the close-up answers merged into the reading (page px): (reading, what changed)."""
    out = copy.deepcopy(rd)
    info: dict[str, Any] = {"columns": 0, "shafts": 0, "fixtures": 0, "doors_added": 0, "doors_changed": 0,
                            "not_there": []}  # fmt: skip
    for c in crops:
        try:
            k = int(c.get("crop")) - 1
            view = views[k]
        except (TypeError, ValueError, IndexError):
            continue

        def page_box(b: Any, view: RD.View = view) -> list[float]:
            return [*view.to_page(b[:2]), *view.to_page(b[2:4])]

        for key in ("columns", "shafts"):
            for b in c.get(key) or []:
                if not G._ok_box(b):
                    continue
                pb = page_box(b)
                reach = 0.35 * ppm
                if all(np.linalg.norm(_center(pb) - _center(x)) > reach for x in out.get(key) or []):
                    out.setdefault(key, []).append(pb)
                    out.setdefault("struct_ids", {}).setdefault(key, []).append(f"{key[0]}z{len(out[key])}")
                    info[key] += 1
        for f in c.get("fixtures") or []:
            if not isinstance(f, dict) or not G._ok_box(f.get("box")):
                continue
            kind = vocab.fixture_kind(f.get("kind", ""))
            if not kind:
                continue
            pb = page_box(f["box"])
            near = [
                x for x in out.get("fixtures") or []
                if vocab.fixture_kind(x.get("kind", "")) == kind and G._ok_box(x.get("box"))
                and np.linalg.norm(_center(pb) - _center(x["box"])) <= 0.5 * ppm
            ]  # fmt: skip
            if near:
                for key in ("mount", "note"):
                    if f.get(key) and not near[0].get(key):
                        near[0][key] = f[key]
                continue
            n = len(out.get("fixtures") or []) + 1
            out.setdefault("fixtures", []).append({**f, "box": pb, "id": f"fz{n}", "src": "close-up"})
            info["fixtures"] += 1
        for d in c.get("doors") or []:
            if not isinstance(d, dict) or d.get("at") is None:
                continue
            try:
                at = list(view.to_page(d["at"]))
                width = float(d.get("width_px") or 0) / view.k
            except (TypeError, ValueError):
                continue
            near = min(((math.dist(at, o["at"]), o) for o in out.get("doors") or [] if o.get("at") is not None),
                       default=(math.inf, None), key=lambda t: t[0])  # fmt: skip
            if near[1] is not None and near[0] <= 0.5 * ppm:
                o = near[1]
                o["width_seen"] = True  # a close-up saw this door: snapping keeps its width
                if 0.4 * ppm <= width <= 2.6 * ppm and abs(width - float(o.get("width_px") or 0)) > 0.05 * ppm:
                    o["width_px"] = width
                    o["at"] = at  # the close-up's centre goes with its width (between the frame posts)
                    info["doors_changed"] += 1
                if d.get("swings_into"):
                    o["swings_into"] = d["swings_into"]
                hp = _page_pt(view, d.get("hinge_at"))
                if hp is not None:
                    o["hinge_at"], o["hinge_sure"] = hp, True
                    info["hinges"] = info.get("hinges", 0) + 1
            elif 0.5 * ppm <= width <= 2.6 * ppm:
                n = len(out.get("doors") or []) + 1
                hp = _page_pt(view, d.get("hinge_at"))
                out.setdefault("doors", []).append(
                    {
                        **d,
                        "at": at,
                        "width_px": width,
                        "id": f"dz{n}",
                        "src": "close-up",
                        "width_seen": True,
                        "hinge_at": hp,
                    }
                )
                info["doors_added"] += 1
        info["not_there"] += [str(x) for x in c.get("not_there") or []]
    gone = set(info["not_there"])
    for f in out.get("fixtures") or []:
        if isinstance(f, dict) and str(f.get("id")) in gone:
            f["absent_in_closeup"] = True  # an unsure item a close-up does not see is held without a question
    return out, info


def zoom(
    run: Run, gray: np.ndarray, rd: dict, region: tuple[int, int, int, int], work: str, prefix: str = "",
    legend: Path | str | None = None,
) -> tuple[dict, dict]:  # fmt: skip
    """(the reading after the close-ups, info). No targets: no call."""
    ppm = float((rd.get("scale") or {}).get("px_per_m") or 0) or 100.0
    tg = targets(rd, ppm)
    if not tg:
        return rd, {"crops": 0}
    imgs, views, txt = [], [], []
    for i, (why, b) in enumerate(tg, 1):
        im, view = _crop(gray, b)
        rel = f"{work}/{prefix}closeup{i}.png"
        run.path(rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(run.path(rel)), im)
        imgs.append(rel)
        views.append(view)
        txt.append(f"Crop {i} ({im.shape[1]} x {im.shape[0]} px): {why}. You reported here: {_listed(rd, view)}")
    leg = ""
    if legend is not None:
        imgs.append(f"{work}/legend.png")
        leg = f"Image {len(tg) + 1} is the sheet's legend."
    card = {
        "id": f"{prefix}closeup",
        "role": "plan_reader",
        "stage": "plan",
        "prompt": PROMPT.format(N=len(tg), LEGEND=leg, ITEMS="\n".join(txt)),
        "inputs": [{"path": p, "about": "image"} for p in imgs],
        "output_schema": SCHEMA,
        "output": f"{work}/{prefix}closeup.json",
        "max_tokens": 16000,
    }
    try:
        [ans] = run_tasks(run, [card])
    except TaskFailed as e:
        return rd, {"crops": len(tg), "error": str(e)[:200]}
    out, info = merge(rd, [c for c in ans.get("crops") or [] if isinstance(c, dict)], views, ppm)
    info.update(
        crops=len(tg),
        why=[w for w, _ in tg],
        sizes=[[int(v) for v in cv2.imread(str(run.path(p)), 0).shape[::-1]] for p in imgs],
    )
    return out, info
