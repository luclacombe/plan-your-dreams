"""The confirm step: one static check page a person can actually check (docs/specs/01-plan-reading.md, Confirm).

The dense overlay of reader v1 drew the reading on top of the drawing, where junk lines sit on real ink and look
right. The check page puts the original and a clean redraw of plan.json side by side, at the same scale, with every
element labelled by its plan id, the counts a person knows by heart (spaces, doors, glass doors, windows, columns,
shafts) and the open questions, most visible first, numbered on both pictures. Held-back entries are not drawn: they
are questions. No server: `check.png` (the two pictures) and `check.html` (the picture, counts, questions and how to
answer) in work/plan/.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from plan_your_dreams.core import geom
from plan_your_dreams.plan import realscore as RS

GLASS = {"glass_door", "sliding_door"}
DOORS = {"door", "front_door", "double_door", "opening"}
PANEL = 1100  # px: the longer side of each picture
FONT = cv2.FONT_HERSHEY_SIMPLEX


def counts(plan: dict) -> dict[str, int]:
    """what a person checks first: the numbers they know from the home."""
    ops = plan.get("openings") or []
    structure = [*(plan.get("fixtures") or []), *(plan.get("x_structure") or [])]
    return {
        "spaces": sum(1 for r in plan.get("rooms") or [] if not r.get("outdoor")),
        "outdoor spaces": sum(1 for r in plan.get("rooms") or [] if r.get("outdoor")),
        "doors": sum(1 for o in ops if o["kind"] in DOORS),
        "glass doors": sum(1 for o in ops if o["kind"] in GLASS),
        "windows": sum(1 for o in ops if o["kind"] == "window"),
        "columns": sum(1 for f in structure if f["kind"] == "column"),
        "shafts": sum(1 for f in structure if f["kind"] == "shaft"),
        "beams": sum(1 for f in structure if f["kind"] == "beam"),
    }


def _bbox(plan: dict, to_px: Any, size: tuple[int, int]) -> tuple[int, int, int, int]:
    pts = [to_px(p) for w in plan.get("walls") or [] for p in (w["a"], w["b"])]
    pts += [to_px(p) for r in plan.get("rooms") or [] for p in r["polygon"]]
    w, h = size
    if not pts:
        return (0, 0, w, h)
    m = 0.6 * float((plan.get("source") or {}).get("px_per_m") or 100.0)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (max(0, int(min(xs) - m)), max(0, int(min(ys) - m)), min(w, int(max(xs) + m)), min(h, int(max(ys) + m)))


def _label(im: np.ndarray, text: str, at: tuple[float, float], color: tuple[int, int, int], scale: float) -> None:
    x, y = int(at[0]), int(at[1])
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    cv2.rectangle(im, (x - 2, y - th - 3), (x + tw + 2, y + 3), (255, 255, 255), -1)
    cv2.putText(im, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def _marker(im: np.ndarray, n: int, at: tuple[float, float], r: int) -> None:
    c = (int(at[0]), int(at[1]))
    cv2.circle(im, c, r, (0, 110, 255), -1)
    cv2.circle(im, c, r, (255, 255, 255), 2)
    t = str(n)
    s = r / 18
    (tw, th), _ = cv2.getTextSize(t, FONT, s, 2)
    cv2.putText(im, t, (c[0] - tw // 2, c[1] + th // 2), FONT, s, (255, 255, 255), 2, cv2.LINE_AA)


def redraw(plan: dict, size: tuple[int, int]) -> tuple[np.ndarray, Any]:
    """plan.json drawn cleanly over the page's pixels (BGR), every element labelled with its id; and plan m -> px."""
    w, h = size
    to_px = RS.plan_to_px(plan, size)
    ppm = float((plan.get("source") or {}).get("px_per_m") or 100.0)
    im = np.full((h, w, 3), 255, np.uint8)
    fs = max(0.35, min(1.2, ppm / 160))  # label size follows the drawing's scale

    def P(q: Any) -> tuple[int, int]:
        x, y = to_px(q)
        return (round(x), round(y))

    def poly(pts: list) -> np.ndarray:
        return np.array([P(q) for q in pts], np.int32)

    tints = [(236, 244, 250), (240, 248, 236), (250, 240, 236), (244, 238, 250), (236, 250, 248), (250, 248, 236)]
    for i, r in enumerate(plan.get("rooms") or []):
        cv2.fillPoly(im, [poly(r["polygon"])], (225, 240, 225) if r.get("outdoor") else tints[i % len(tints)])
    for wl in plan.get("walls") or []:
        fp = geom.wall_footprint(wl)
        if wl["kind"] in ("railing", "parapet", "low"):
            cv2.polylines(im, [poly(list(fp.exterior.coords))], True, (120, 120, 120), 1, cv2.LINE_AA)
        else:
            cv2.fillPoly(im, [poly(list(fp.exterior.coords))], (30, 30, 30))
    for o in plan.get("openings") or []:
        a, b = geom.opening_ends(plan, o)
        pa, pb = P(a), P(b)
        wl = geom.walls_by_id(plan).get(o["wall"])
        t = max(3, round((wl["thickness"] if wl else 0.1) * ppm) + 2)
        cv2.line(im, pa, pb, (255, 255, 255), t)
        mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
        if o["kind"] == "window":
            cv2.line(im, pa, pb, (220, 120, 0), max(2, t // 3))
            color = (200, 100, 0)
        else:
            color = (160, 140, 0) if o["kind"] in GLASS else (0, 0, 210)
            cv2.line(im, pa, pb, color, 2)
            if o.get("door"):  # the swing: a quarter circle into the room the leaf opens into
                leaf = geom.door_leaf(plan, o, 90.0)
                if leaf is not None:
                    hp, tp = P(leaf.hinge), P(leaf.tip)
                    cv2.line(im, hp, tp, color, 1, cv2.LINE_AA)
        _label(im, o["id"], (mid[0] + 4, mid[1] - 4), color, fs * 0.8)
    for f in plan.get("fixtures") or []:
        corners = poly(geom.box_corners(f["box"]))
        if f["kind"] in ("column", "shaft", "beam"):
            continue
        cv2.polylines(im, [corners], True, (0, 140, 255), 1, cv2.LINE_AA)
        c = corners.mean(0)
        _label(im, f["kind"].replace("_", " ")[:12], (c[0] - 10, c[1]), (0, 110, 220), fs * 0.6)
    for f in [*(plan.get("fixtures") or []), *(plan.get("x_structure") or [])]:
        if f["kind"] not in ("column", "shaft", "beam"):
            continue
        corners = poly(geom.box_corners(f["box"]))
        if f["kind"] == "column":
            cv2.fillPoly(im, [corners], (90, 90, 90))
        elif f["kind"] == "shaft":
            cv2.fillPoly(im, [corners], (175, 175, 175))
            cv2.line(im, tuple(corners[0]), tuple(corners[2]), (90, 90, 90), 1)
            cv2.line(im, tuple(corners[1]), tuple(corners[3]), (90, 90, 90), 1)
        else:
            for i in range(4):
                p0, p1 = corners[i], corners[(i + 1) % 4]
                n = max(1, int(np.hypot(*(p1 - p0)) // 10))
                for k in range(0, n, 2):
                    cv2.line(im, tuple((p0 + (p1 - p0) * k / n).astype(int)),
                             tuple((p0 + (p1 - p0) * (k + 1) / n).astype(int)), (90, 90, 90), 2)  # fmt: skip
        c = corners.max(0)
        _label(im, f["id"].split("_")[0], (c[0] + 3, c[1]), (60, 60, 60), fs * 0.7)
    for p in plan.get("points") or []:
        cv2.circle(im, P(p["at"]), max(3, round(0.06 * ppm)), (0, 200, 240), -1)
    for r in plan.get("rooms") or []:
        pg = Polygon(r["polygon"])
        c = pg.representative_point()
        text = f"{r['id']}  {pg.area:.1f} m2"
        x, y = P((c.x, c.y))
        (tw, _), _ = cv2.getTextSize(text, FONT, fs, 1)
        _label(im, text, (x - tw / 2, y), (0, 120, 0), fs)
    return im, to_px


def pictures(plan: dict, gray: np.ndarray) -> np.ndarray:
    """the original and the redraw side by side, same crop and scale, question numbers on both (BGR)."""
    h, w = gray.shape
    right, to_px = redraw(plan, (w, h))
    left = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = _bbox(plan, to_px, (w, h))
    left, right = left[y0:y1, x0:x1].copy(), right[y0:y1, x0:x1].copy()
    k = PANEL / max(1, max(x1 - x0, y1 - y0))
    size = (max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k)))
    left = cv2.resize(left, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    right = cv2.resize(right, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    for n, q in enumerate(plan.get("questions") or [], 1):
        if q.get("at"):
            px = to_px(q["at"])
            at = ((px[0] - x0) * k, (px[1] - y0) * k)
            for im in (left, right):
                _marker(im, n, at, 14)
    gap = np.full((size[1], 16, 3), 255, np.uint8)
    head = np.full((44, size[0] * 2 + 16, 3), 255, np.uint8)
    cv2.putText(head, "the drawing", (8, 30), FONT, 0.8, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(head, "what will be built (plan.json)", (size[0] + 24, 30), FONT, 0.8, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([head, np.hstack([left, gap, right])])


def _answer_hint(q: dict) -> str:
    """how to answer, in words: the options (the default marked), or a number with its unit."""
    kind = q.get("kind") or ("choice" if q.get("options") else "text")
    default = q.get("default")
    if q["id"] == "scale":
        return f"a length in metres (default {default})"
    if kind == "number":
        unit = f" in {q['unit']}" if q.get("unit") else ""
        return f"a number{unit} (default {'unknown' if default is None else default})"
    if q.get("options"):
        return " / ".join(
            f"<b>{html.escape(str(o))}</b>" if o == default else html.escape(str(o)) for o in q["options"]
        )
    return "in your own words"


FIELD_WORDS = [  # (pattern, plain words); the register's field names are for code
    (re.compile(r"^storey\.ceiling_height$"), "ceiling height"),
    (re.compile(r"^storey\.floor_level$"), "storey (0 = ground floor)"),
    (re.compile(r"^openings\.door\.height$"), "door height"),
    (re.compile(r"^openings\.(\w+)\.sill$"), r"glass sill height, opening \1"),
    (re.compile(r"^openings\.(\w+)\.head$"), r"height of the top of the glass, opening \1"),
    (re.compile(r"^walls\.(\w+)\.height$"), r"railing or screen height, wall \1"),
    (re.compile(r"^beam(\d+)\.depth$"), r"beam \1 depth"),
    (re.compile(r"^fixtures\.(\w+)\.z$"), r"height above the floor of fixture \1"),
]


def field_words(field: str) -> str:
    for pat, words in FIELD_WORDS:
        if pat.match(field):
            return pat.sub(words, field)
    return field.replace("_", " ").replace(".", " ")


def register_rows(plan: dict) -> str:
    """the defaults register: every value that changes what renders, with where it came from."""
    e = html.escape
    rows = []
    for d in sorted(plan.get("x_defaults") or [], key=lambda d: (d.get("source") == "printed", -d.get("impact", 0))):
        v = d["value"]
        shown = (
            "unknown"
            if v is None
            else f"{v:g} m"
            if isinstance(v, float | int) and "storey.floor" not in d["field"]
            else str(v)
        )
        if d["field"] == "storey.floor_level" and v is not None:
            shown = str(v)
        rows.append(
            f"<tr class='src-{e(str(d['source']))}'><td>{e(field_words(d['field']))}</td><td>{e(shown)}</td>"
            f"<td>{e(str(d['source']))}</td><td>{e(str(d.get('evidence') or ''))}</td></tr>"
        )
    return "".join(rows)


def page_html(plan: dict, run_name: str, png: str = "check.png") -> str:
    e = html.escape
    c = counts(plan)
    rows = "".join(f"<tr><th>{e(k)}</th><td>{v}</td></tr>" for k, v in c.items() if v or k in ("spaces", "doors"))
    qs = plan.get("questions") or []
    items = []
    for n, q in enumerate(qs, 1):
        why = f"<br><span class=h>changes: {e(q['x_why'])}</span>" if q.get("x_why") else ""
        about = f" <span class=h>about {e(', '.join(q['about']))}</span>" if q.get("about") else ""
        items.append(
            f"<li><b>{n}.</b> <code>{e(q['id'])}</code> {e(q['text'])}{about}<br><span class=h>answer: "
            f"{_answer_hint(q)}</span> <span class=i>{e(q['source'])}, impact {q['impact']}</span>{why}</li>"
        )
    answered = plan.get("x_answers") or []
    done = "".join(
        f"<li><code>{e(r['id'])}</code> {e(str(r['answer']))[:160]}"
        + (
            " <span class=h>(applied)</span>"
            if r.get("applied")
            else " <span class=w>(not applied by code: edit plan.json)</span>"
        )
        + "".join(f"<br><span class=w>rejected: {e(x['reason'])}</span>" for x in r.get("rejected") or [])
        + "</li>"
        for r in answered
    )
    dropped = "".join(
        f"<li>{e(d['text'])} <span class=h>({e(d['reason'])})</span></li>" for d in plan.get("x_dropped") or []
    )
    rooms = "".join(
        f"<tr><td><code>{e(r['id'])}</code></td><td>{e(r['kind'])}</td><td>{Polygon(r['polygon']).area:.1f}</td>"
        f"<td>{r.get('ceiling_height', '')}</td></tr>"
        for r in plan.get("rooms") or []
    )
    ops = "".join(
        f"<tr><td><code>{e(o['id'])}</code></td><td>{e(o['kind'])}</td><td>{o['width']:.2f}</td>"
        f"<td>{e(' / '.join(geom.rooms_joined(plan, o).values()))}</td></tr>"
        for o in plan.get("openings") or []
    )
    scale = (plan.get("source") or {}).get("px_per_m")
    method = next((u.get("reason", "") for u in plan.get("unknowns") or [] if u.get("field") == "source.px_per_m"), "")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><title>Plan check</title>
<style>
:root{{--fg:#1d1d1f;--bg:#fff;--mute:#666;--line:#ddd;--accent:#c55a00}}
@media (prefers-color-scheme: dark){{:root{{--fg:#eee;--bg:#161616;--mute:#aaa;--line:#333;--accent:#ff9a3c}}}}
body{{font:15px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0 auto;max-width:1400px;
padding:16px}}
img{{max-width:100%;height:auto;border:1px solid var(--line);background:#fff}}
table{{border-collapse:collapse;margin:4px 0 16px}}td,th{{border-bottom:1px solid var(--line);padding:3px 10px;
text-align:left}}
.h,.d,.i{{color:var(--mute);font-size:13px}}.w,.src-default td,.src-unknown td{{color:var(--accent)}}
li{{margin:6px 0}}
.cols{{display:flex;flex-wrap:wrap;gap:24px}}code{{font-size:13px}}
</style></head><body>
<h1>Plan check: {e(run_name)}</h1>
<p>Left, the drawing; right, what will be built from <code>plan.json</code>. Numbers in orange circles are the open
questions below. Entries the checks held back are not drawn: they are questions until someone confirms them.</p>
<img src="{e(png)}" alt="the drawing and the model's redraw side by side">
<div class=cols><div><h2>Counts</h2><table>{rows}</table>
<p class=h>scale {scale} px per m ({e(method)})</p></div>
<div><h2>Open questions ({len(qs)}), most visible first</h2><ol style="list-style:none;padding:0">{
        "".join(items) or "<li>none</li>"
    }</ol>
{f"<h3>Answered</h3><ul>{done}</ul>" if done else ""}</div></div>
<h2>What the model assumed</h2>
<p class=h>Every value that changes what renders and the sheet does not print is a default: it stands until someone
answers its question above. Printed values and the reader's own are listed too, so nothing is assumed silently.</p>
<table><tr><th>value</th><th>now</th><th>source</th><th>evidence</th></tr>{register_rows(plan)}</table>
{f"<h3>Left out as noise</h3><ul class=h>{dropped}</ul>" if dropped else ""}
<h2>How to answer</h2>
<p>Answer in chat. The agent writes the answers to <code>plan_answers.json</code> in the run folder,
<code>{{"answers": {{"&lt;question id&gt;": "&lt;answer&gt;"}}}}</code>, and runs the plan stage again
(free: the model's reading is cached). Pick an option, give a number (a height in metres: 2.7, "2.7 m" or "2700 mm"),
or say it in your own words: a model reads the words against the drawing and turns them into edits that code checks
and applies. Questions not answered keep their default.</p>
<div class=cols><div><h2>Spaces</h2><table><tr><th>id</th><th>kind</th><th>m2</th><th>ceiling</th></tr>{rooms}
</table></div><div><h2>Doors and windows</h2><table><tr><th>id</th><th>kind</th><th>width</th><th>joins</th></tr>
{ops}</table></div></div>
</body></html>
"""


def write(plan: dict, gray: np.ndarray, out_dir: Path, run_name: str = "") -> tuple[Path, Path]:
    """check.png and check.html in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png, page = out_dir / "check.png", out_dir / "check.html"
    cv2.imwrite(str(png), pictures(plan, gray))
    page.write_text(page_html(plan, run_name), encoding="utf-8")
    return png, page


def summary(plan: dict) -> str:
    """counts and questions as text, for the guided-mode pause message."""
    c = counts(plan)
    line = ", ".join(f"{v} {k}" for k, v in c.items() if v or k in ("spaces", "doors"))
    qs = plan.get("questions") or []
    lines = [f"plan read: {line}; {len(qs)} open question(s)"]
    for n, q in enumerate(qs[:8], 1):
        d = f" (default: {'unknown' if q.get('default') is None else q['default']})" if "default" in q else ""
        lines.append(f"  {n}. [{q['id']}] {q['text']}{d}")
    if len(qs) > 8:
        lines.append(f"  ... and {len(qs) - 8} more in work/plan/check.html")
    return "\n".join(lines)
