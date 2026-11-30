"""Free-text answers -> edits on the reading: one model card for all of them (role `plan_reader`).

Most answers are an option, a number or a yes/no, and code applies them directly (`answers.py`). The rest are free
text: a question with no options (a verify difference, an old reading's question), or an answer that is not one of the
options ("the door is the second panel from the left"). `interpret` shows the model the drawing the reader saw, the
reading's elements (ids, positions in that image's px, and in plan metres, which is what the check page shows) and the
questions with their free-text answers, and asks for edits in the vocabulary of `answers.py`. The answer comes back as
`{"effect": [...], "text": <the free text>}` in page px for each answer the model could express; `finish` validates
every edit (known ids, fields allowed, sane values) and applies the valid ones. One card for all the answers of a run,
cached by its input hash, so a rerun costs nothing.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from shapely.geometry import Polygon

from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.core.tasks import TaskFailed, run_tasks
from plan_your_dreams.plan.v2 import answers as A
from plan_your_dreams.plan.v2 import read as RD
from plan_your_dreams.plan.v2 import register as G

SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "effect": {"type": "array"}, "note": {"type": "string"}},
                "required": ["id", "effect"],
            },
        }
    },
    "required": ["answers"],
}
PROMPT = """A home owner is checking a 3D model that was built from the floor plan in image 1 (image 2 is the same \
drawing with a coordinate grid every 100 px). The model was built from the reading below, and the owner answered some \
of the questions it asked, in their own words. Turn each answer into edits on the reading, so that the model matches \
what the owner says. Use the drawing to place things exactly.

Positions are in image-1 pixels (x right, y down), as in the reading below; lengths ending _px are in the same pixels. \
The owner saw the model's own frame instead: plan metres (x to the right, y up from the plan's bottom-left corner) and \
the plan ids shown as "plan <id>". Each element below is listed with both. Name elements in your edits by the first id \
shown (the reading id).

An edit is one of:
- {{"op": "set", "id": <element id>, "field": <field>, "value": <value>}}: fields. walls: type, thickness_px, a, b. \
doors: at, width_px, between ([room, room], "outside" for outside), swings_into, kind (hinged, sliding, front door, \
glass door, double door, opening), height_m, hinge_at (the frame post the leaf turns on). windows: a, b, room, \
glazing ("full_height" or "window"), sill_m, head_m. \
railings: a, b, kind, height_m. fixtures: kind, room, box, mount, height_m. light points: at, kind, room, serves, \
height_m. columns, beams, shafts: box (beams also depth_m).
- {{"op": "remove", "id": <element id>}}
- {{"op": "add", "list": <walls|doors|windows|railings|columns|beams|shafts|fixtures|light_points>, "item": \
<element, as listed>}}: a door needs at, width_px, kind, between; a window a, b, glazing (and sill_m, head_m); a wall \
a, b, thickness_px, type; a column, beam or shaft a box [x0, y0, x1, y1]; a light point at, kind (ceiling_light or \
wall_light), room, and serves ("mirror" for a light over the basin's mirror).
- {{"op": "storey", "field": <floor_level|ceiling_height_m|door_height_m|heating>, "value": <value>}} (heating: \
underfloor, radiators, convector_pits or mixed)
- {{"op": "room", "id": <room id>, "field": <type|outdoor|ceiling_height_m>, "value": <value>}}
Heights are in metres. A remove, or a move of a wall, door, window, railing, column, beam, shaft or room, also \
carries "where": the position (image-1 px) of the thing on the drawing the owner's words point at. Remove or move an \
element only when the owner's words are about that element and its place: a note that something drawn is not a \
building element (see "Not building elements" below: the reader already left those out) removes nothing. Such edits \
are shown to the owner as a question before anything changes. Say only what the owner says or the drawing shows: \
when an answer cannot be expressed in these \
edits, or changes nothing in the model, give an empty list for it. A door is placed by the centre of its opening on \
its wall; a glass facade panel the owner calls a door is a door of kind "glass door" at the panel's centre (and the \
window stretch it replaces is shortened or removed).

Answer with {{"answers": [{{"id": <question id>, "effect": [<edits>], "note": <one line on what you did>}}]}}, one \
entry for every answer below.

The reading (image-1 px; plan m in brackets):
{ELEMENTS}

The answers to turn into edits:
{ANSWERS}
"""


def _fmt_pt(p: Any, view: RD.View, to_m: Any) -> str:
    v, m = view.to_view(p), to_m(p)
    return f"({v[0]:.0f}, {v[1]:.0f}) [{m[0]:.2f}, {m[1]:.2f}]"


def elements_text(rd: dict, plan_ids: dict[str, str], view: RD.View, to_m: Any) -> str:
    """the reading's elements, one per line: reading id (plan id), positions in view px with plan m in brackets."""
    pid = lambda e: f" (plan {plan_ids[str(e['id'])]})" if str(e.get("id")) in plan_ids else ""
    P = lambda p: _fmt_pt(p, view, to_m)
    k = view.k
    lines: list[str] = []
    for w in rd.get("walls") or []:
        if w.get("a") is not None and w.get("b") is not None:
            lines.append(
                f"wall {w['id']}{pid(w)}: {P(w['a'])} -> {P(w['b'])}, "
                f"thickness {float(w.get('thickness_px') or 0) * k:.0f} px, {w.get('type', '')}"
            )
    for o in rd.get("doors") or []:
        if o.get("at") is not None:
            lines.append(
                f"door {o['id']}{pid(o)}: at {P(o['at'])}, width {float(o.get('width_px') or 0) * k:.0f} px, "
                f"between {o.get('between')}, {o.get('kind', '')}"
            )
    for o in rd.get("windows") or []:
        if o.get("a") is not None and o.get("b") is not None:
            lines.append(
                f"window {o['id']}{pid(o)}: {P(o['a'])} -> {P(o['b'])}, room {o.get('room')}, "
                f"glazing {o.get('glazing')}, sill {o.get('sill_m')}, head {o.get('head_m')}"
            )
    for o in rd.get("railings") or []:
        if o.get("a") is not None and o.get("b") is not None:
            lines.append(
                f"railing {o['id']}{pid(o)}: {P(o['a'])} -> {P(o['b'])}, "
                f"{o.get('kind', '')}, height {o.get('height_m')}"
            )
    for r in rd.get("rooms") or []:
        pts = r.get("polygon") or []
        if len(pts) >= 3:
            c = Polygon(pts).buffer(0).representative_point()
            corners = " ".join(f"({view.to_view(p)[0]:.0f}, {view.to_view(p)[1]:.0f})" for p in pts[:14])
            lines.append(
                f"room {r['id']}{pid(r)}: {r.get('type', '')}{' (outdoor)' if r.get('outdoor') else ''}, "
                f"centre {P((c.x, c.y))}, corners {corners}"
            )
    ids = rd.get("struct_ids") or {}
    for key in A.STRUCT:
        for i, b in enumerate(rd.get(key) or []):
            if A._ok_box(b):
                names = ids.get(key) or []
                name = names[i] if i < len(names) else f"{key[0]}{i + 1}"
                extra = (
                    f", depth {rd['beam_info'][i].get('depth_m')}"
                    if key == "beams" and i < len(rd.get("beam_info") or [])
                    else ""
                )
                lines.append(f"{key[:-1]} {name}{pid({'id': name})}: box {P(b[:2])} - {P(b[2:4])}{extra}")
    for x in rd.get("fixtures") or []:
        if A._ok_box(x.get("box")):
            lines.append(
                f"fixture {x['id']}{pid(x)}: {x.get('kind', '')}, room {x.get('room')}, "
                f"box {P(x['box'][:2])} - {P(x['box'][2:4])}"
            )
    for x in rd.get("light_points") or []:
        if x.get("at") is not None:
            lines.append(
                f"light point {x.get('id', '')}: {x.get('kind', '')} at {P(x['at'])}, room {x.get('room')}, "
                f"serves {x.get('serves')}"
            )
    nb = [x for x in rd.get("not_building") or [] if isinstance(x, dict) and x.get("what")]
    if nb:
        lines.append("Not building elements (drawn on the sheet, already left out of the model, nothing to remove):")
        for x in nb:
            try:
                at = f" at {P(x['where'])}"
            except (TypeError, ValueError, IndexError, KeyError):
                at = ""
            lines.append(f"- {str(x['what'])[:160]}{at}")
    st = rd.get("storey") or {}
    lines.append(f"storey: {json.dumps({k: v for k, v in st.items() if not k.endswith('_evidence')})}")
    return "\n".join(lines)


def _page(e: Any, view: RD.View) -> Any:
    """an edit with its positions and pixel lengths from the shown image's px to page px."""
    return G.map_effect(e, view.to_page, 1 / view.k)


def free_text(qs: list[dict], answers: dict[str, Any]) -> list[tuple[dict, Any]]:
    """(question, answer) for each answer that is neither an option, a number the question takes, nor structured."""
    by_id = {q["id"]: q for q in qs}
    out = []
    for k, a in answers.items():
        q = by_id.get(str(k))
        if q is None or str(k) == "scale" or not isinstance(a, str | int | float) or isinstance(a, bool):
            continue
        if not str(a).strip():
            continue
        if A.resolve(q, a)[0] == "free":
            out.append((q, a))
    return out


def interpret(
    run: Run,
    work: str,
    reading: dict,
    answers: dict[str, Any],
    view: RD.View,
    *,
    ppm: float | None = None,
    verify_diffs: list[dict] | None = None,
    source: dict | None = None,
    scale: dict | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    """`answers` with each free-text answer replaced by `{"effect": [edits in page px], "text": <the free text>}`
    where the model could express it (the others stay as they are, and are recorded as not applied).

    `reading` is the measured reading (page px) that `finish` will get; `view` the image the reader was shown
    (`read.View(region, k)`: `work/drawing.png` and `drawing_grid.png` in the run, written by `read.write_inputs`)."""
    from plan_your_dreams.plan.v2 import pipeline as P
    from plan_your_dreams.plan.v2 import questions as Q

    rd = copy.deepcopy(reading)
    ppm = float(ppm or (rd.get("scale") or {}).get("px_per_m") or 100.0)
    plan, built, _, _, qs = P._finish(rd, ppm, verify_diffs, source, scale, None)
    pending = free_text([*qs, *Q.note_questions(answers)], answers)
    if not pending:
        return answers
    ox, oy = plan["source"]["origin_px"]
    to_m = lambda p: ((float(p[0]) - ox) / ppm, (oy - float(p[1])) / ppm)
    ids = Q.plan_id_map(built, plan, to_m)
    shown = []
    for q, a in pending:
        at = q.get("_at")
        where = f" at {_fmt_pt(at, view, to_m)}" if at is not None else ""
        opts = f" (options: {', '.join(q['options'])})" if q.get("options") else ""
        about = f" about {', '.join(q['about'])}" if q.get("about") else ""
        shown.append(
            f"- question {q['id']}{about}{where}: {q['text']}{opts}\n  answer: {json.dumps(a, ensure_ascii=False)}"
        )
    imgs = [p for p in (f"{work}/drawing.png", f"{work}/drawing_grid.png") if run.path(p).exists()]
    card = {
        "id": f"{prefix}interpret",
        "role": "plan_reader",
        "stage": "plan",
        "prompt": PROMPT.format(ELEMENTS=elements_text(built, ids, view, to_m), ANSWERS="\n".join(shown)),
        "inputs": [{"path": p, "about": "image"} for p in imgs],
        "output_schema": SCHEMA,
        "output": f"{work}/{prefix}interpret.json",
        "max_tokens": 16000,
    }
    try:
        [ans] = run_tasks(run, [card])
    except TaskFailed:
        return answers  # the answers stay free text, recorded as not applied
    out = dict(answers)
    wanted = {q["id"] for q, _ in pending}
    for x in ans.get("answers") or []:
        if not isinstance(x, dict) or str(x.get("id")) not in wanted or not isinstance(x.get("effect"), list):
            continue
        out[str(x["id"])] = {  # an empty list: the model found nothing to change (recorded with its note)
            "effect": [_page(e, view) for e in x["effect"]],
            "text": answers[str(x["id"])],
            "note": str(x.get("note") or "")[:300],
        }
    return out
