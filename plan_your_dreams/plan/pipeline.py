"""Plan reading end to end on one page: triage card -> text cards -> geometry -> symbol cards -> valid plan.json.

Diagnostics (card images, answers, overlay, report) go under the work folder the caller names; nothing here
decides the stage protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon, box

from plan_your_dreams.core import geom
from plan_your_dreams.core.openrouter import AuthError, CreditError, MissingKey, OpenRouterError
from plan_your_dreams.core.runfolder import InputError, Run, read_json
from plan_your_dreams.core.tasks import TaskFailed, run_tasks
from plan_your_dreams.plan import assemble as A
from plan_your_dreams.plan import cards as C
from plan_your_dreams.plan import read as R
from plan_your_dreams.plan import vision as V
from plan_your_dreams.spec import checks

TILE = 2400  # a drawing larger than this (px) is read in overlapping tiles
MAX_TILES_PER_SIDE = 3  # at most 3 x 3 = 9 tiles (18 reader cards): each is a paid call, so cost has a ceiling


@dataclass
class Result:
    reading: A.Reading
    page: np.ndarray  # deskewed page the reading was made on
    matrix: np.ndarray  # original page px -> deskewed px
    text: A.Text
    triage: dict[str, Any] | None
    region: tuple[int, int, int, int]
    removed: list[str] = field(default_factory=list)  # what the repair step took out to make the plan valid


def _call_ids(run: Run, card_id: str) -> list[str]:
    p = run.path("tasks", f"{card_id}.json")
    return ((read_json(p).get("answered_by") or {}).get("calls") or []) if p.exists() else []


def tiles(region: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    x0, y0, x1, y1 = region
    nx = min(MAX_TILES_PER_SIDE, max(1, math.ceil((x1 - x0) / TILE)))
    ny = min(MAX_TILES_PER_SIDE, max(1, math.ceil((y1 - y0) / TILE)))
    if nx == ny == 1:
        return [region]
    ov = 0.1
    out = []
    for i in range(nx):
        for j in range(ny):
            w, h = (x1 - x0) / nx, (y1 - y0) / ny
            out.append(
                (
                    round(max(x0, x0 + i * w - ov * w)),
                    round(max(y0, y0 + j * h - ov * h)),
                    round(min(x1, x0 + (i + 1) * w + ov * w)),
                    round(min(y1, y0 + (j + 1) * h + ov * h)),
                )
            )
    return out


def triage(run: Run, gray: np.ndarray, work: str, prefix: str) -> tuple[dict, tuple[int, int, int, int]]:
    h, w = gray.shape
    view = C.write_view(run, gray, (0, 0, w, h), f"{work}/{prefix}sheet.png", C.MAX_SIDE["triage"])
    walls = V.wall_mask(V.ink_of(gray)).walls
    card = C.card(f"{prefix}triage", "triage", "plan_triage", view, f"{work}/{prefix}triage.json", C.TRIAGE_SCHEMA)
    [ans] = run_tasks(run, [card], check=C.triage_check(C.frame_of(walls, (0, 0, w, h))))
    x0, y0 = view.to_page(ans["drawing"][0], ans["drawing"][1])
    x1, y1 = view.to_page(ans["drawing"][2], ans["drawing"][3])
    pad = 0.02 * max(w, h)
    region = (max(0, round(x0 - pad)), max(0, round(y0 - pad)), min(w, round(x1 + pad)), min(h, round(y1 + pad)))
    return ans, region


def read_text(run: Run, gray: np.ndarray, region: tuple[int, int, int, int], work: str, prefix: str) -> A.Text:
    ink = V.line_ink(gray)
    views, cards_, frames = [], [], {}
    for i, t in enumerate(tiles(region)):
        v = C.write_view(run, gray, t, f"{work}/{prefix}text{i}.png", C.MAX_SIDE["text"])
        cid = f"{prefix}text{i}"
        views.append((cid, v))
        cards_.append(C.card(cid, "text", "plan_reader", v, f"{work}/{prefix}text{i}.json", C.TEXT_SCHEMA))
        frames[cid] = C.frame_of(ink, t)
    answers = run_tasks(run, cards_, check=C.text_check(frames), workers=2)
    text = A.Text()
    for (cid, v), a in zip(views, answers, strict=True):
        calls = _call_ids(run, cid)
        for r in a["rooms"]:
            at = v.to_page(r["x"], r["y"])
            if any(o["name"] == r["name"] and math.dist(o["at"], at) < 40 for o in text.rooms):
                continue
            text.rooms.append(
                {
                    "name": r["name"],
                    "kind": r["kind"],
                    "area": r["area_m2"],
                    "at": at,
                    "src": "vision",
                    "call": calls[-1] if calls else None,
                }
            )
        for d in a["dimensions"]:
            at = v.to_page(d["x"], d["y"])
            if any(o["text"] == d["text"] and math.dist(o["at"], at) < 25 for o in text.dims):
                continue
            text.dims.append({"value_m": d["metres"], "text": d["text"], "at": at, "orientation": d["orientation"]})
    return text


def read_symbols(run: Run, gray: np.ndarray, region: tuple[int, int, int, int], work: str, prefix: str) -> list[dict]:
    """symbols in page px: [{kind, box (x0, y0, x1, y1) | None, at, what: fixture | point, call}]."""
    ink = V.line_ink(gray)
    views, cards_, frames = [], [], {}
    for i, t in enumerate(tiles(region)):
        v = C.View(f"{work}/{prefix}text{i}.png", t)  # same image as the text card
        cid = f"{prefix}symbols{i}"
        views.append((cid, v))
        cards_.append(C.card(cid, "symbols", "plan_reader", v, f"{work}/{prefix}symbols{i}.json", C.SYMBOLS_SCHEMA))
        frames[cid] = C.frame_of(ink, t)
    answers = run_tasks(run, cards_, check=C.symbols_check(frames), workers=2)
    out: list[dict] = []
    for (cid, v), a in zip(views, answers, strict=True):
        a = {"fixtures": a["fixtures"][:40], "points": a["points"][:60]}  # the bound the prompt asks for
        calls = _call_ids(run, cid)
        call = calls[-1] if calls else None
        for f in a["fixtures"]:
            p0, p1 = v.to_page(f["box"][0], f["box"][1]), v.to_page(f["box"][2], f["box"][3])
            out.append({"what": "fixture", "kind": f["kind"], "box": (*p0, *p1), "call": call})
        for p in a["points"]:
            out.append({"what": "point", "kind": p["kind"], "at": v.to_page(p["x"], p["y"]), "call": call})
    return out


def place_symbols(plan: dict, symbols: list[dict], to_m: Any, notes: list[dict]) -> None:
    """fixtures snapped against the nearest wall face and turned to face the room; points put in their room."""
    polys = geom.room_polygons(plan)
    walls = [w for w in plan["walls"] if w["kind"] != "railing"]
    n_f = n_p = 0
    for s in symbols:
        if s["what"] == "point":
            at = to_m(s["at"])
            room = geom.room_at(plan, at, polys, tol=0.1)
            if room == "outside":
                continue
            n_p += 1
            plan["points"].append(
                {
                    "id": f"p{n_p}",
                    "kind": s["kind"],
                    "at": [round(at[0], 3), round(at[1], 3)],
                    "room": room,
                    "prov": {"src": "vision", "conf": 0.6, **({"call": s["call"]} if s.get("call") else {})},
                }
            )
            continue
        x0, y0, x1, y1 = s["box"]
        corners = [to_m((x0, y0)), to_m((x1, y1))]
        bx0, bx1 = sorted(c[0] for c in corners)
        by0, by1 = sorted(c[1] for c in corners)
        fp = box(bx0, by0, bx1, by1)
        room = geom.room_at(plan, (fp.centroid.x, fp.centroid.y), polys)
        if room == "outside" or fp.area < 0.01:
            notes.append(
                {"level": "warn", "what": "fixtures", "detail": f"{s['kind']} symbol is not inside a room: left out"}
            )
            continue
        info = geom.kind_info(s["kind"])
        wx, wy = bx1 - bx0, by1 - by0
        facing, cx, cy = 90.0, fp.centroid.x, fp.centroid.y
        near = min(((geom.wall_footprint(w).distance(fp), w) for w in walls), default=(9.0, None), key=lambda t: t[0])
        if near[1] is not None and near[0] <= 0.25:
            w = near[1]
            u = geom.wall_dir(w)
            left = geom.wall_left(w)
            # front faces away from the wall, toward the room
            sign = 1.0 if (cx - w["a"][0]) * left[0] + (cy - w["a"][1]) * left[1] > 0 else -1.0
            n = (left[0] * sign, left[1] * sign)
            facing = math.degrees(math.atan2(n[1], n[0]))
            along_x = abs(u[0]) >= abs(u[1])
            width, depth = (wx, wy) if along_x else (wy, wx)
            # move the back against the wall face
            off = (cx - w["a"][0]) * n[0] + (cy - w["a"][1]) * n[1]
            target = w["thickness"] / 2 + depth / 2
            cx, cy = cx + n[0] * (target - off), cy + n[1] * (target - off)
        else:
            width, depth = wx, wy
        b = {
            "at": [round(cx, 3), round(cy, 3)],
            "size": [round(max(0.1, width), 3), round(max(0.1, depth), 3), info["size"][2]],
            "facing": round(facing, 1) % 360,
        }
        if not Polygon(plan_room(plan, room)).buffer(checks.TOL).contains(geom.box_polygon(b)):
            notes.append(
                {
                    "level": "warn",
                    "what": "fixtures",
                    "detail": f"{s['kind']} in {room} does not fit the room: left out",
                }
            )
            continue
        n_f += 1
        plan["fixtures"].append(
            {
                "id": f"f{n_f}_{s['kind']}",
                "kind": s["kind"],
                "room": room,
                "box": b,
                "prov": {"src": "vision", "conf": 0.6, **({"call": s["call"]} if s.get("call") else {})},
            }
        )


def plan_room(plan: dict, rid: str) -> list:
    return next(r["polygon"] for r in plan["rooms"] if r["id"] == rid)


def repair(plan: dict) -> list[str]:
    """removes what keeps the plan from passing plan_errors, least trusted first; returns what it removed."""
    removed: list[str] = []
    for _ in range(50):
        errs = checks.plan_errors(plan)
        if not errs:
            break
        e = errs[0]
        ids = {k: {x["id"] for x in plan[k]} for k in ("openings", "fixtures", "points", "rooms", "walls")}
        words = e.replace(":", " ").split()
        target = None
        for k in ("openings", "fixtures", "points"):
            hits = [w for w in words if w in ids[k]]
            if hits:
                items = [x for x in plan[k] if x["id"] in hits]
                target = (k, min(items, key=lambda x: x.get("prov", {}).get("conf", 0.5))["id"])
                break
        if target is None and e.startswith("rooms "):
            a, b = words[1], words[3]
            area = {r["id"]: Polygon(r["polygon"]).area for r in plan["rooms"]}
            target = ("rooms", a if area.get(a, 0) < area.get(b, 0) else b)
        if target is None:
            hits = [w for w in words if w in ids["walls"]]
            target = ("walls", hits[0]) if hits else None
        if target is None:
            removed.append(f"could not repair: {e}")
            break
        k, i = target
        plan[k] = [x for x in plan[k] if x["id"] != i]
        if k == "walls":
            plan["openings"] = [o for o in plan["openings"] if o["wall"] != i]
        if k == "rooms":
            for o in plan["openings"]:
                if o.get("door", {}).get("swing") == i:
                    o["door"]["swing"] = next((r for r in geom.rooms_joined(plan, o).values() if r != i), "outside")
        removed.append(f"{k[:-1]} {i}: {e}")
    return removed


def topology(plan: dict) -> list[str]:
    """every door joins two spaces; every room can be reached from the entrance."""
    out = []
    graph: dict[str, set[str]] = {r["id"]: set() for r in plan["rooms"]}
    graph["outside"] = set()
    for o in plan["openings"]:
        j = geom.rooms_joined(plan, o)
        a, b = j["left"], j["right"]
        if a == b:
            out.append(f"opening {o['id']} ({o['kind']}) has {a} on both sides")
            continue
        if o["kind"] != "window":
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
    start = next((o for o in plan["openings"] if o["kind"] == "front_door"), None)
    if start is None:
        out.append("no front door found: reachability not checked")
        return out
    seen, todo = set(), [r for r in geom.rooms_joined(plan, start).values() if r != "outside"]
    while todo:
        r = todo.pop()
        if r in seen or r == "outside":
            continue
        seen.add(r)
        todo += list(graph.get(r, ()))
    for r in plan["rooms"]:
        if r["id"] not in seen and not r.get("outdoor"):
            out.append(f"room {r['id']} cannot be reached from the front door through the openings found")
    return out


def read_plan(run: Run, page_rel: str, work: str, *, page: int = 1, prefix: str = "", symbols: bool = True) -> Result:
    gray0 = V.load_page(run.path(page_rel), page=page)
    if float((gray0 < 200).mean()) < 0.001:
        raise InputError(f"{page_rel}: the page is blank")
    tri, region = triage(run, gray0, work, prefix)
    text = read_text(run, gray0, region, work, prefix)
    text.floor_level = tri.get("floor_level")
    text.ceiling_height = (
        tri.get("ceiling_height_m") if tri.get("ceiling_height_m") and 2.0 <= tri["ceiling_height_m"] <= 4.5 else None
    )
    rd, gray, m = R.read_page(gray0, region, text)
    plan = rd.plan
    plan["source"].update(file=page_rel, page=page)
    if text.ceiling_height:
        plan["unknowns"] = [u for u in plan["unknowns"] if u["field"] != "storey.ceiling_height"]
    syms: list[dict] | None = None
    if symbols and plan["rooms"]:
        try:  # fixtures and points are extras: without them the plan is still a plan
            syms = read_symbols(run, gray0, region, work, prefix)
        except (CreditError, MissingKey, AuthError):
            raise  # not an extra: no credit or key means no stage, whatever the symbols would have added
        except (TaskFailed, OpenRouterError) as e:
            rd.note("miss", "symbols", f"fixtures and points were not read: {type(e).__name__}: {str(e)[:160]}")
    if syms is not None:
        s = rd.scale.px_per_m or 100.0
        ox, oy = rd.origin

        def to_m(p: tuple[float, float]) -> tuple[float, float]:
            q = R._move(m, p)
            return ((q[0] - ox) / s, (oy - q[1]) / s)

        place_symbols(plan, syms, to_m, rd.notes)
    removed = repair(plan)
    return Result(rd, gray, m, text, tri, region, removed)


def read_plan_offline(gray0: np.ndarray, region: tuple[int, int, int, int], text: A.Text) -> Result:
    """the same reading with text given (the plan-geometry eval): no model calls."""
    rd, gray, m = R.read_page(gray0, region, text)
    removed = repair(rd.plan)
    return Result(rd, gray, m, text, None, region, removed)


__all__ = ["Point", "Result", "read_plan", "read_plan_offline", "repair", "topology"]
