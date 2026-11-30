"""Verify: a second model compares a clean redraw of the reading with the original drawing; the reader re-reads
only the places that differ. At most two rounds; what is still different becomes an open question.

Why a redraw: a model is far better at spotting "this wall is in one picture and not the other" than at checking a
list of coordinates. The verifier (role `plan_verifier`) is a different model family from the reader, so it does not
share the reader's blind spots. The re-read (role `plan_reader`) sees a crop around each difference, the elements
the reading has there (with ids), and says per difference whether it is real, what to remove and what to add.
"""

from __future__ import annotations

import copy
from typing import Any

import cv2
import numpy as np

from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.core.tasks import run_tasks
from plan_your_dreams.plan.v2 import read as RD
from plan_your_dreams.plan.v2 import register as G

ROUNDS = 2
MAX_DIFFS = 12  # per round, most visible first
CROP_M = 2.5  # the re-read sees this many metres around a difference
ELEMENTS = ["wall", "door", "window", "room", "column", "beam", "shaft", "fixture"]

VERIFY_PROMPT = """Image 1 is an architect's floor plan. Image 2 is a redraw of what a reader extracted from it, \
drawn over the same area at the same scale: walls in black (thickness as read), windows and glazing in blue, doors \
as red gaps with a red tick, columns and shafts as filled grey boxes, beams as dashed grey boxes, room names in \
green, fixtures as thin orange boxes with their kind.

List where the redraw differs from the drawing, in the building elements only (walls, doors, windows, rooms, \
columns, beams, shafts, built-in fixtures). Ignore furniture, text, dimension lines, hatching and line style. For each \
difference give kind (missing: in the drawing, not in the redraw; extra: in the redraw, not in the drawing; moved; \
wrong_type), the element, its position in image-1 pixels (x right, y down; the images are {W} x {H}), and a short \
note. At most {N}, the most visible in a 3D model first. If they match, return an empty list.

Return only JSON: {{"differences": [{{"kind": "", "element": "", "at": [x, y], "note": ""}}]}}"""

REREAD_PROMPT = """You read an architect's floor plan earlier. A checker compared a redraw of your reading with the \
drawing and found the differences below. Each comes with one crop of the drawing (image k is crop k), {S} px wide, \
with the elements your reading has in that crop, in crop pixels (x right, y down).

For each difference, look at its crop and say whether it is real. If it is, say which listed elements to remove (by \
id) and what to add, in that crop's pixels, in the same shapes as before: walls {{a, b, thickness_px, type}}, doors \
{{at, width_px, between, kind}}, windows {{a, b, room}}, columns, beams and shafts as boxes [x0, y0, x1, y1]. If you \
cannot tell from the drawing, verdict "unsure" with one short question a person could answer.

{ITEMS}

Return only JSON: {{"fixes": [{{"diff": 1, "verdict": "real|not_real|unsure", "remove": [""], "add": {{"walls": [], \
"doors": [], "windows": [], "columns": [], "beams": [], "shafts": []}}, "question": ""}}]}}"""

_XY = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_BOX = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
VERIFY_SCHEMA = {  # every field spelled out: structured output fills an object schema with no properties with {}
    "type": "object",
    "properties": {
        "differences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["missing", "extra", "moved", "wrong_type"]},
                    "element": {"type": "string", "enum": ELEMENTS},
                    "at": _XY,
                    "note": {"type": "string"},
                },
                "required": ["kind", "element", "at", "note"],
            },
        }
    },
    "required": ["differences"],
}
_WALL = {
    "type": "object",
    "properties": {"a": _XY, "b": _XY, "thickness_px": {"type": "number"}, "type": {"type": "string"}},
    "required": ["a", "b", "thickness_px"],
}
_DOOR = {
    "type": "object",
    "properties": {
        "at": _XY,
        "width_px": {"type": "number"},
        "between": {"type": "array", "items": {"type": "string"}},
        "kind": {"type": "string"},
    },
    "required": ["at", "width_px"],
}
_WINDOW = {"type": "object", "properties": {"a": _XY, "b": _XY, "room": {"type": "string"}}, "required": ["a", "b"]}
REREAD_SCHEMA = {
    "type": "object",
    "properties": {
        "fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "diff": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["real", "not_real", "unsure"]},
                    "remove": {"type": "array", "items": {"type": "string"}},
                    "add": {
                        "type": "object",
                        "properties": {
                            "walls": {"type": "array", "items": _WALL},
                            "doors": {"type": "array", "items": _DOOR},
                            "windows": {"type": "array", "items": _WINDOW},
                            "columns": {"type": "array", "items": _BOX},
                            "beams": {"type": "array", "items": _BOX},
                            "shafts": {"type": "array", "items": _BOX},
                        },
                    },
                    "question": {"type": "string"},
                },
                "required": ["diff", "verdict"],
            },
        }
    },
    "required": ["fixes"],
}


def redraw(rd: dict, size: tuple[int, int], view: RD.View | None = None) -> np.ndarray:
    """the reading drawn cleanly (BGR), in page px or, with a view, in the shown image's px."""
    w, h = size
    k = view.k if view else 1.0
    to = view.to_view if view else (lambda p: (float(p[0]), float(p[1])))
    W, H = (round((view.box[2] - view.box[0]) * k), round((view.box[3] - view.box[1]) * k)) if view else (w, h)
    im = np.full((H, W, 3), 255, np.uint8)

    def P(p: Any) -> tuple[int, int]:
        x, y = to(p)
        return round(x), round(y)

    def box(b: Any, color: tuple[int, int, int], fill: bool, dashed: bool = False) -> None:
        if not G._ok_box(b):
            return
        p0, p1 = P(b[:2]), P(b[2:])
        if fill:
            cv2.rectangle(im, p0, p1, color, -1)
        elif dashed:
            for x0, y0, x1, y1 in [(*p0, p1[0], p0[1]), (p1[0], p0[1], *p1), (*p1, p0[0], p1[1]), (p0[0], p1[1], *p0)]:
                n = max(1, int(np.hypot(x1 - x0, y1 - y0) // 8))
                for i in range(0, n, 2):
                    a = (round(x0 + (x1 - x0) * i / n), round(y0 + (y1 - y0) * i / n))
                    b2 = (round(x0 + (x1 - x0) * (i + 1) / n), round(y0 + (y1 - y0) * (i + 1) / n))
                    cv2.line(im, a, b2, color, 2)
        else:
            cv2.rectangle(im, p0, p1, color, 1)

    for r in rd.get("rooms") or []:
        poly = [P(p) for p in r.get("polygon") or [] if isinstance(p, list | tuple) and len(p) >= 2]
        if len(poly) >= 3:
            cv2.polylines(im, [np.array(poly, np.int32)], True, (215, 235, 215), 1)
    for wl in rd.get("walls") or []:
        if wl.get("a") is None or wl.get("b") is None:
            continue
        t = max(1, round(float(wl.get("thickness_px") or 6) * k))
        cv2.line(im, P(wl["a"]), P(wl["b"]), (0, 0, 0), t)
    for o in rd.get("windows") or []:
        if o.get("a") is not None and o.get("b") is not None:
            cv2.line(im, P(o["a"]), P(o["b"]), (230, 120, 0), max(3, round(6 * k)))
    for o in rd.get("doors") or []:
        if o.get("at") is None:
            continue
        c = np.array(P(o["at"]), float)
        half = float(o.get("width_px") or 80) * k / 2
        if o.get("a") is not None and o.get("b") is not None:
            a, b = np.array(P(o["a"]), float), np.array(P(o["b"]), float)
        else:
            a, b = c - np.array([half, 0.0]), c + np.array([half, 0.0])
        u = (b - a) / max(1e-6, float(np.linalg.norm(b - a)))
        n = np.array([-u[1], u[0]])
        cv2.line(
            im, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (255, 255, 255), max(3, round(14 * k))
        )
        cv2.line(im, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (0, 0, 220), 2)
        cv2.line(im, tuple(np.round(c).astype(int)), tuple(np.round(c + n * half * 0.6).astype(int)), (0, 0, 220), 2)
    for b in rd.get("columns") or []:
        box(b, (110, 110, 110), True)
    for b in rd.get("shafts") or []:
        box(b, (160, 160, 160), True)
    for b in rd.get("beams") or []:
        box(b, (110, 110, 110), False, dashed=True)
    for f in rd.get("fixtures") or []:
        if isinstance(f, dict) and G._ok_box(f.get("box")):
            box(f["box"], (0, 140, 255), False)
            x, y = P(f["box"][:2])
            cv2.putText(
                im, str(f.get("kind", ""))[:12], (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 230), 1
            )
    for r in rd.get("rooms") or []:
        poly = np.array([p[:2] for p in r.get("polygon") or [] if isinstance(p, list | tuple) and len(p) >= 2], float)
        if len(poly) >= 3:
            x, y = P(poly.mean(0))
            cv2.putText(im, str(r.get("id", ""))[:18], (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 150, 0), 1)
    return im


def _check_diffs(size: tuple[int, int]) -> Any:
    W, H = size

    def f(card: dict, ans: Any) -> list[str]:
        errs = []
        for i, d in enumerate(ans.get("differences") or []):
            at = d.get("at") if isinstance(d, dict) else None
            if not (isinstance(at, list) and len(at) >= 2 and all(isinstance(v, int | float) for v in at[:2])):
                errs.append(f"difference {i + 1}: at must be [x, y] in image-1 pixels")
            elif not (-0.05 * W <= at[0] <= 1.05 * W and -0.05 * H <= at[1] <= 1.05 * H):
                errs.append(f"difference {i + 1}: at {at} is outside the {W} x {H} image")
        return errs[:5]

    return f


def _local(rd: dict, box: tuple[float, float, float, float]) -> tuple[list[dict], dict[str, tuple[str, int]]]:
    """the reading's elements that touch a page-px box, with short ids, and id -> (list name, index)."""
    x0, y0, x1, y1 = box

    def near(*pts: Any) -> bool:
        return any(p is not None and x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in pts)

    items, ids = [], {}
    for name, tag in (
        ("walls", "w"),
        ("doors", "d"),
        ("windows", "g"),
        ("columns", "c"),
        ("beams", "b"),
        ("shafts", "s"),
    ):
        for i, e in enumerate(rd.get(name) or []):
            if isinstance(e, dict):
                hit = near(e.get("a"), e.get("b"), e.get("at"))
                if not hit and e.get("a") is not None and e.get("b") is not None:
                    hit = near((np.array(e["a"], float) + np.array(e["b"], float)) / 2)
            else:
                hit = G._ok_box(e) and near(e[:2], e[2:])
            if hit:
                eid = f"{tag}{i}"
                ids[eid] = (name, i)
                items.append({"id": eid, "kind": name[:-1], "e": e})
    return items, ids


def _crop(gray: np.ndarray, at: Any, half: float, side: int) -> tuple[np.ndarray, RD.View]:
    h, w = gray.shape
    x0, y0 = max(0, round(at[0] - half)), max(0, round(at[1] - half))
    x1, y1 = min(w, round(at[0] + half)), min(h, round(at[1] + half))
    k = side / max(1, max(x1 - x0, y1 - y0))
    im = cv2.resize(gray[y0:y1, x0:x1], (max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k))))
    return im, RD.View((x0, y0, x1, y1), k)


def _shown(e: Any, view: RD.View) -> Any:
    if isinstance(e, dict):
        out = {}
        for key, v in e.items():
            if key in ("a", "b", "at") and v is not None:
                out[key] = [round(c) for c in view.to_view(v)]
            elif key in ("thickness_px", "width_px") and isinstance(v, int | float):
                out[key] = round(v * view.k)
            elif key in ("type", "kind", "between", "room"):
                out[key] = v
        return out
    return [round(c) for c in (*view.to_view(e[:2]), *view.to_view(e[2:]))]


def _where(e: Any) -> np.ndarray | None:
    """an element's position (page px): a wall or window by its middle, a door by its centre, a box by its centre."""
    try:
        if isinstance(e, dict):
            if e.get("at") is not None:
                return np.array(e["at"][:2], float)
            if e.get("a") is not None and e.get("b") is not None:
                return (np.array(e["a"][:2], float) + np.array(e["b"][:2], float)) / 2
            if G._ok_box(e.get("box")):
                b = e["box"]
                return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], float)
            return None
        if G._ok_box(e):
            return np.array([(e[0] + e[2]) / 2, (e[1] + e[3]) / 2], float)
    except (TypeError, ValueError, IndexError):
        return None
    return None


def apply_fixes(
    rd: dict, fixes: list[dict], crops: list[tuple[dict, RD.View, dict]], reach_px: float = 100.0
) -> tuple[dict, list[dict], int]:
    """apply the re-read's fixes: (reading, open differences as {text, at[, proposal]}, number of changes).

    Verify proposes, it does not delete: it may add an element or adjust one (a removal paired with an addition of the
    same kind within `reach_px`, a metre at the eval scale, is a move), but an element the reader saw that the re-read
    calls not real stays in the reading, and its removal becomes a question for the user with the removal as the
    proposal. On a real plan a re-read once dropped real facade glass doors; a missing glass door is the worse error.
    """
    out = copy.deepcopy(rd)
    drop: dict[str, set[int]] = {}
    adds: dict[str, list[Any]] = {}
    unsure, n = [], 0
    for fx in fixes:
        if not isinstance(fx, dict):
            continue
        try:
            i = int(fx.get("diff")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= i < len(crops):
            continue
        diff, view, ids = crops[i]
        verdict = str(fx.get("verdict", "")).lower()
        if verdict == "unsure":
            unsure.append(
                {"text": str(fx.get("question") or diff.get("note") or "Is this drawn correctly?"), "at": diff["at"]}
            )
            continue
        if verdict != "real":
            continue
        page = G.apply({k: v for k, v in (fx.get("add") or {}).items() if isinstance(v, list)}, view.to_page)
        added: dict[str, list[np.ndarray]] = {}
        for name in ("walls", "doors", "windows", "columns", "beams", "shafts"):
            for e in page.get(name) or []:
                adds.setdefault(name, []).append(e)
                n += 1
                p = _where(e)
                if p is not None:
                    added.setdefault(name, []).append(p)
        for eid in fx.get("remove") or []:
            if eid not in ids:
                continue
            name, j = ids[eid]
            e = (rd.get(name) or [])[j]
            p = _where(e)
            moved = p is not None and any(float(np.linalg.norm(p - q)) <= reach_px for q in added.get(name, []))
            if moved:
                drop.setdefault(name, set()).add(j)
                n += 1
                continue
            what = name[:-1]
            note = diff.get("note") or ""
            unsure.append(
                {
                    "text": f"The checker thinks this {what} is not in the drawing: remove it?"
                    + (f" ({note})" if note else ""),
                    "at": list(p) if p is not None else diff["at"],
                    "proposal": {"action": "remove", "list": name, "item": copy.deepcopy(e)},
                    "options": ["remove it", "keep it"],
                }
            )
    for name, js in drop.items():
        out[name] = [e for j, e in enumerate(out.get(name) or []) if j not in js]
    for name, es in adds.items():
        out.setdefault(name, []).extend(es)
    return out, unsure, n


def remeasure(rd: dict, ink: np.ndarray, size: tuple[int, int], ppm: float) -> dict:
    """the measure steps after the frame (the frame is already fitted), on a reading the re-read changed."""
    rd = G.snap_walls(rd, ink, ppm)
    rd = G.square(rd)
    rd = G.merge_collinear(rd, ppm)
    rd = G.extend_to_doors(rd, ppm)
    rd = G.junctions(rd, ppm)
    rd = G.snap_doors(rd, ink, ppm)
    rd = G.place_windows(rd, ppm)
    return G.rebuild_rooms(rd, size, ppm)


def verify(
    run: Run,
    gray: np.ndarray,
    rd: dict,
    plan: dict,
    ppm: float,
    work: str,
    prefix: str = "",
    region: tuple[int, int, int, int] | None = None,
) -> tuple[dict, list[dict], dict]:
    """(the reading after the re-reads, the differences left as {text, at} in page px, info per round). `region`:
    the drawing's box on the page (ingest), shown at the same detail as the read."""
    h, w = gray.shape
    ink = G.ink_mask(gray)
    region = region or (0, 0, w, h)
    info: dict[str, Any] = {"rounds": []}
    left: list[dict] = []
    asked: list[dict] = []  # unsure verdicts and proposed removals, kept from every round
    for rnd in range(1, ROUNDS + 1):
        view, images = RD.write_inputs(run, gray, region, work)
        W, H = round((region[2] - region[0]) * view.k), round((region[3] - region[1]) * view.k)
        rel = f"{work}/redraw{rnd}.png"
        cv2.imwrite(str(run.path(rel)), redraw(rd, (w, h), view))
        card = {
            "id": f"{prefix}verify{rnd}",
            "role": "plan_verifier",
            "stage": "plan",
            "prompt": VERIFY_PROMPT.format(W=W, H=H, N=MAX_DIFFS),
            "inputs": [{"path": images[0], "about": "image"}, {"path": rel, "about": "image"}],
            "output_schema": VERIFY_SCHEMA,
            "output": f"{work}/{prefix}verify{rnd}.json",
            "max_tokens": 8000,
        }
        [ans] = run_tasks(run, [card], check=_check_diffs((W, H)))
        diffs = [
            {**d, "at": list(view.to_page(d["at"]))}
            for d in (ans.get("differences") or [])[:MAX_DIFFS]
            if isinstance(d, dict) and isinstance(d.get("at"), list)
        ]
        left = [{"text": _diff_text(d), "at": d["at"]} for d in diffs]
        row: dict[str, Any] = {"round": rnd, "differences": len(diffs)}
        info["rounds"].append(row)
        if not diffs:
            break
        side = 768
        half = CROP_M * ppm / 2
        crops, imgs, items_txt = [], [], []
        for i, d in enumerate(diffs):
            im, cv = _crop(gray, d["at"], half, side)
            crel = f"{work}/{prefix}reread{rnd}_{i + 1}.png"
            cv2.imwrite(str(run.path(crel)), im)
            imgs.append(crel)
            items, ids = _local(rd, cv.box)
            crops.append((d, cv, ids))
            listed = "; ".join(f"{x['id']} {x['kind']} {_shown(x['e'], cv)}" for x in items) or "none"
            items_txt.append(
                f"Difference {i + 1} (crop {i + 1}): {d.get('kind', '')} {d.get('element', '')} at "
                f"{[round(c) for c in cv.to_view(d['at'])]}: {d.get('note', '')}\n  elements in this crop: {listed}"
            )
        rcard = {
            "id": f"{prefix}reread{rnd}",
            "role": "plan_reader",
            "stage": "plan",
            "prompt": REREAD_PROMPT.format(S=side, ITEMS="\n".join(items_txt)),
            "inputs": [{"path": p, "about": "image"} for p in imgs],
            "output_schema": REREAD_SCHEMA,
            "output": f"{work}/{prefix}reread{rnd}.json",
            "max_tokens": 16000,
        }
        [fix] = run_tasks(run, [rcard])
        rd2, unsure, n = apply_fixes(rd, fix.get("fixes") or [], crops, reach_px=1.0 * ppm)
        row.update(changes=n, unsure=len(unsure), proposed=sum(1 for x in unsure if x.get("proposal")))
        for x in unsure:  # the same element flagged again in a later round is asked once
            if not any(
                y.get("proposal", {}).get("list") == x.get("proposal", {}).get("list")
                and float(np.hypot(y["at"][0] - x["at"][0], y["at"][1] - x["at"][1])) <= 0.3 * ppm
                for y in asked
            ):
                asked.append(x)
        if n:
            rd = remeasure(rd2, ink, (w, h), ppm)
        if rnd == ROUNDS or not n:
            # what the re-read did not settle stays a question
            settled = {
                int(f["diff"]) - 1
                for f in fix.get("fixes") or []
                if isinstance(f, dict)
                and str(f.get("verdict", "")).lower() in ("real", "not_real")
                and str(f.get("diff", "")).isdigit()
            }
            left = [x for i, x in enumerate(left) if i not in settled]
            break
    left = left + asked
    info["left"] = len(left)
    return rd, left, info


def _diff_text(d: dict) -> str:
    kind, el, note = d.get("kind", ""), d.get("element", "element"), d.get("note", "")
    ask = {
        "missing": f"Is there a {el} here that the model left out?",
        "extra": f"Is this {el} really there?",
        "moved": f"Is this {el} where the model put it?",
        "wrong_type": f"What kind of {el} is this?",
    }.get(kind, f"Is this {el} right?")
    return f"{ask} ({note})" if note else ask
