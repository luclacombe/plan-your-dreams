"""Open questions for the user, most visible first.

Four sources: the reader's own questions (it says what it is unsure of, with options and what each one changes), the
plausibility checks (each held entry and each broken rule), the verifier's differences left after the re-reads, and the
defaults register (every value the model assumed because the sheet does not print it: ceiling height, storey, glass
down to the floor or on a sill, door and railing heights). Each gets an impact, how visible a wrong answer would be in
the 3D model, and is structured: a kind (choice, yes/no, number, text), its options, the default that stands until
someone answers, and what it is about, in rooms and metres, never the reader's pixel coordinates.

Internally a question also carries the edits each answer makes (`_effects`, `_number`, `_range`, see `answers.py`);
`public` drops them for plan.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from plan_your_dreams.core import geom
from plan_your_dreams.plan import vocab
from plan_your_dreams.plan.v2 import answers as A
from plan_your_dreams.plan.v2 import build

IMPACT_WORDS = [  # first match wins
    (("facade", "glass", "glazing", "curtain"), 0.85),
    (("column", "pillar", "beam", "wall", "structural", "stair"), 0.8),
    (("front_door", "entrance"), 0.75),
    (("door", "window", "opening", "passage", "sliding"), 0.65),
    (("kitchen", "island", "bath", "shower", "fireplace"), 0.55),
    (("ceiling", "lowered", "height"), 0.5),
    (("area", "scale", "dimension", "size"), 0.45),
    (("toilet", "basin", "sink", "radiator", "washer", "dryer", "fridge", "fixture", "cupboard", "wardrobe"), 0.4),
    (("heating", "underfloor"), 0.3),
    (("light", "socket", "switch", "lamp"), 0.2),
]
MARKED = "(marked on the check page)"
HIGH = 0.5  # defaults at or above this impact are asked about
# a number question's bounds (m) by the field its answer goes into
RANGES = {
    "ceiling_height_m": (2.0, 4.5),
    "door_height_m": (1.9, 3.2),
    "floor_level": (-5, 60),
    "width_px": (0.3, 3.5),
    "width_m": (0.3, 3.5),
    "thickness_px": (0.02, 0.8),
    "thickness_m": (0.02, 0.8),
    "height_m": (0.05, 4.5),
    "sill_m": (0.0, 1.5),
    "head_m": (0.3, 4.5),
    "depth_m": (0.1, 1.2),
}


def impact_of(text: str) -> float:
    w = vocab.words(text)
    for keys, v in IMPACT_WORDS:
        if any(k in w for k in keys):
            return v
    return 0.4


def qid(source: str, key: str, at: Any) -> str:
    """a question's id, stable across reruns of the same plan (it is how an answer finds its question again): the
    source, what it is about and where (page px, to 20 px)."""
    try:
        where = f"{round(float(at[0]) / 20)},{round(float(at[1]) / 20)}"
    except (TypeError, ValueError, IndexError):
        where = "-"
    h = hashlib.sha1(f"{source}|{key}|{where}".encode()).hexdigest()[:6]
    return f"q{h}"


def finding_id(f: Any) -> str:
    return f.rule if f.rule in ("scale", "heating") else qid("check", f"{f.rule}|{','.join(f.about)}", f.at)


def verify_id(d: dict) -> str:
    return qid("verify", vocab.words(d["text"])[:40], d.get("at"))


# ---- wording -------------------------------------------------------------------------------------------------------
_AXIS = r"[xy]\s*[=:]?\s*\d+(?:\.\d+)?"
_PIXELS = re.compile(
    rf"(?:\b(?:between|from|at|near|around|about)\s+)?(?:\(\s*\d+\s*,\s*\d+\s*\)|\b{_AXIS}"
    rf"(?:\s*(?:,|and|to|-|–|/)\s*(?:{_AXIS}|\d+(?:\.\d+)?))*|\b\d+(?:\.\d+)?\s*(?:px|pixels?)\b)",
    re.I,
)


def plain(text: str) -> str:
    """the question without the reader's pixel coordinates ("between x 660 and 680" -> "(marked on the check
    page)"): a person looking at the check page cannot see the reader's frame."""
    out = _PIXELS.sub(MARKED, str(text))
    out = re.sub(rf"{re.escape(MARKED)}(?:\s*(?:,|and|or|to)\s*{re.escape(MARKED)})+", MARKED, out)
    return " ".join(out.split())


def _effect_impact(effects: list[Any]) -> float:
    """how visible what an answer builds is."""
    best = 0.0
    for e in effects:
        if not isinstance(e, dict):
            continue
        op, key = e.get("op"), str(e.get("list") or "")
        field = str(e.get("field") or "")
        if op in ("add", "remove") and (key in ("walls", "columns", "beams", "shafts", "rooms") or op == "remove"):
            best = max(best, 0.8)
        elif key in ("doors", "windows") or field in ("glazing", "sill_m", "head_m", "kind", "between"):
            best = max(best, 0.65)
        elif op == "storey":
            best = max(best, 0.7 if field in ("floor_level", "ceiling_height_m") else 0.4)
        elif op in ("add", "set", "room"):
            best = max(best, 0.4)
    return best


# ---- element ids: the reading's -> plan.json's ---------------------------------------------------------------------
def plan_id_map(built: dict, plan: dict, to_m: Any) -> dict[str, str]:
    """reading element id -> plan.json id, for `about`. Walls and railings by their order (build numbers them so),
    rooms by their id, doors, windows, fixtures and structure by the nearest plan element of their kind."""
    out: dict[str, str] = {}
    pw = {w["id"] for w in plan.get("walls") or []}
    used: set[str] = set()
    ws = [w for w in built.get("walls") or [] if w.get("a") is not None and w.get("b") is not None]
    for i, w in enumerate(ws):  # the same ids build gives them, in the same order
        pid = build.plan_id(w.get("id"), "walls", used, f"w{i + 1}")
        if pid in pw:
            out[str(w.get("id"))] = pid
    rails = [r for r in built.get("railings") or [] if r.get("a") is not None and r.get("b") is not None]
    for j, r in enumerate(built.get("railings") or []):
        if r in rails and not r.get("held"):
            pid = build.plan_id(r.get("id"), "railings", used, f"rl{j + 1}")
            if pid in pw:
                out[str(r.get("id"))] = pid
    slug = lambda s: re.sub(r"[^a-z0-9_-]+", "_", str(s).lower()).strip("_-")
    rooms = {r["id"]: r for r in plan.get("rooms") or []}
    for r in built.get("rooms") or []:
        rid = str(r.get("id", ""))
        hit = next((k for k in rooms if k == slug(rid) or rooms[k].get("name") == rid.replace("_", " ")), None)
        if hit:
            out[rid] = hit

    def nearest(p: Any, cands: list[tuple[str, tuple[float, float]]], reach: float) -> str | None:
        best = min(cands, key=lambda c: math.dist(c[1], p), default=None)
        return best[0] if best and math.dist(best[1], p) <= reach else None

    ops = {}
    for o in plan.get("openings") or []:
        try:
            a, b = geom.opening_ends(plan, o)
        except (KeyError, ZeroDivisionError):
            continue
        ops[o["id"]] = (o["kind"], ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    for o in built.get("doors") or []:
        if o.get("at") is None:
            continue
        if build.plan_id(o.get("id"), "doors") in ops:  # the id build gave it (stable)
            out[str(o.get("id"))] = build.plan_id(o.get("id"), "doors")
            continue
        hit = nearest(
            to_m(o["at"]), [(i, c) for i, (k, c) in ops.items() if k != "window"], 0.6
        )  # a glass door is a door
        if hit:
            out[str(o.get("id"))] = hit
    for o in built.get("windows") or []:
        if o.get("a") is None or o.get("b") is None:
            continue
        if build.plan_id(o.get("id"), "windows") in ops:
            out[str(o.get("id"))] = build.plan_id(o.get("id"), "windows")
            continue
        a, b = to_m(o["a"]), to_m(o["b"])
        hit = nearest(
            ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), [(i, c) for i, (k, c) in ops.items() if k == "window"], 1.0
        )
        if hit:
            out[str(o.get("id"))] = hit
    fx = [*(plan.get("fixtures") or []), *(plan.get("x_structure") or [])]
    cands = [(f["id"], f["kind"], tuple(f["box"]["at"])) for f in fx if f.get("box")]

    def box_c(b: Any) -> tuple[float, float]:
        p, q = to_m((b[0], b[1])), to_m((b[2], b[3]))
        return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)

    for x in built.get("fixtures") or []:
        if A._ok_box(x.get("box")):
            k = vocab.fixture_kind(x.get("kind", ""))
            hit = nearest(box_c(x["box"]), [(i, c) for i, kk, c in cands if kk == k], 1.0)
            if hit:
                out[str(x.get("id"))] = hit
    ids = built.get("struct_ids") or {}
    have = {f["id"] for f in fx}
    for key, kind in (("columns", "column"), ("beams", "beam"), ("shafts", "shaft")):
        for i, b in enumerate(built.get(key) or []):
            if i < len(ids.get(key) or []) and f"{ids[key][i]}_{kind}".lower() in have:
                out[ids[key][i]] = f"{ids[key][i]}_{kind}".lower()
            elif i < len(ids.get(key) or []) and A._ok_box(b):
                hit = nearest(box_c(b), [(j, c) for j, kk, c in cands if kk == kind], 0.6)
                if hit:
                    out[ids[key][i]] = hit
    return out


# ---- the internal question ------------------------------------------------------------------------------------------
def public(q: dict) -> dict:
    """the question as plan.json holds it (the schema's keys; no private fields)."""
    out = {k: v for k, v in q.items() if not k.startswith("_") and v is not None}
    if q.get("kind") == "number" and "default" in q:
        out["default"] = q["default"]  # null: unknown, the builder assumes (the storey)
    return out


def _kind_of(options: list[str], kind: str = "") -> str:
    if kind in ("choice", "yes_no", "number", "text"):
        return kind
    if not options:
        return "text"
    return "yes_no" if {A._norm(o) for o in options} <= {"yes", "no"} else "choice"


def _range_for(effects: list[Any]) -> tuple[float, float] | None:
    for e in effects:
        if isinstance(e, dict) and e.get("value") == "$answer":
            r = RANGES.get(str(e.get("field")))
            if r:
                return r
    return None


def reader_questions(rd: dict, known: set[str]) -> tuple[list[dict], list[dict]]:
    """the reader's questions as internal questions, and those dropped as noise ({text, reason}). A question is noise
    when every option builds the same thing (the effects are all empty or all alike), when a number goes nowhere,
    or when it is about elements nothing builds. Old readings' plain {q, at} questions are free text."""
    out: list[dict] = []
    dropped: list[dict] = []
    for x in rd.get("questions") or []:
        x = x if isinstance(x, dict) else {"q": str(x)}
        text = str(x.get("q") or x.get("text") or "").strip()
        if not text:
            continue
        options: list[str] = []
        effects: dict[str, list] = {}
        for o in x.get("options") or []:
            ans = str(o.get("answer", "") if isinstance(o, dict) else o).strip()
            eff = (o.get("effect") if isinstance(o, dict) else None) or []
            if ans and ans not in effects:
                options.append(ans)
                effects[ans] = eff if isinstance(eff, list) else []
        kind = _kind_of(options, str(x.get("kind") or ""))
        if kind == "number" and options and not any("$answer" in json.dumps(e) for e in effects.values()):
            kind = "choice"  # options without a place for the number
        number = None
        if kind == "number":
            number = next((e for e in effects.values() if "$answer" in json.dumps(e)), None)
            options, effects = [], {}
        about = [str(a) for a in x.get("about") or [] if str(a) in known]
        at = x.get("at")
        q: dict[str, Any] = {
            "id": qid("reader", vocab.words(text)[:60], at),
            "text": plain(text),
            "source": "reader",
            "about": about,
            "kind": kind,
            "_at": at,
        }
        why = str(x.get("why") or "")
        if why:
            q["x_why"] = why[:200]
        if x.get("about") and not about and not any(effects.values()) and kind != "number":
            dropped.append({"text": plain(text), "reason": "it is about elements nothing builds"})
            continue
        if kind in ("choice", "yes_no"):
            alike = len({json.dumps(e, sort_keys=True) for e in effects.values()}) <= 1 if effects else True
            if effects and alike:
                dropped.append({"text": plain(text), "reason": "every answer builds the same thing"})
                continue
            q["options"], q["_effects"] = options, effects
            d = A.match_option(options, x.get("default"), kind) if x.get("default") is not None else None
            q["default"] = d or next((o for o in options if not effects[o]), options[0] if options else None)
            if not options:
                q["kind"] = "text"
                q.pop("default", None)
        elif kind == "number":
            if number is None:
                dropped.append({"text": plain(text), "reason": "the number changes nothing in the model"})
                continue
            q.update(unit="m", _number=number, _range=_range_for(number) or (0.01, 60.0))
            lo, hi = q["_range"]
            q["default"] = A.parse_number(x.get("default"), lo, hi)
            if any(e.get("field") == "floor_level" for e in number if isinstance(e, dict)):
                q.pop("unit")
        q["impact"] = round(
            max(impact_of(f"{text} {why}"), _effect_impact([e for v in effects.values() for e in v] + (number or []))),
            2,
        )
        out.append(q)
    return out, dropped


def from_findings(findings: list[Any]) -> list[dict]:
    """the checks' questions as internal questions."""
    out = []
    for f in findings:
        if not f.question:
            continue
        options = list(f.options)
        kind = f.kind
        if f.proposal and not options and "measure" not in f.proposal:
            options = ["yes", "no"]
        if f.rule == "scale":
            kind = "number"
        kind = _kind_of(options, kind)
        q: dict[str, Any] = {
            "id": finding_id(f),
            "text": plain(f.question),
            "impact": round(f.impact, 2),
            "source": "check",
            "about": [str(a) for a in f.about],
            "kind": kind,
            "_at": f.at,
            "_finding": f,
        }
        if f.why:
            q["x_why"] = f.why
        if kind in ("choice", "yes_no"):
            q["options"] = options
            if f.effects:
                q["_effects"] = f.effects
            default = f.default
            if default is None and f.proposal:
                default = options[-1] if options and A._norm(options[-1]) == "no" else "no"
            if default is not None:
                q["default"] = default
        elif kind == "number":
            q["unit"] = f.unit or "m"
            if f.default is not None:
                q["default"] = f.default
            if f.number is not None:
                q["_number"], q["_range"] = f.number, f.range or _range_for(f.number)
        if f.proposal:
            q["proposal"] = f.proposal
        out.append(q)
    return out


def from_verify(diffs: list[dict]) -> list[dict]:
    out = []
    for d in diffs:
        q: dict[str, Any] = {
            "id": verify_id(d),
            "text": plain(d["text"]),
            "impact": impact_of(d["text"]),
            "source": "verify",
            "about": [],
            "_at": d.get("at"),
        }
        if d.get("proposal"):
            q.update(proposal=d["proposal"], options=d.get("options") or ["remove it", "keep it"], kind="yes_no")
            q["default"] = "keep it"  # verify proposes; what the reader saw stays until someone says otherwise
        else:
            q["kind"] = "text"
        out.append(q)
    return out


# ---- the owner's own notes ---------------------------------------------------------------------------------------
NOTES = "notes"  # plan_answers.json key (or note_<anything>) for what no question asks: the heating, a light, a door


def note_questions(answers: dict[str, Any]) -> list[dict]:
    """a free-text question for each owner note in the answers, so `interpret` turns it into edits and it is recorded
    in x_answers like any other answer."""
    return [
        {"id": str(k), "text": "A note from the owner on something the plan does not show or got wrong", "kind": "text",
         "options": [], "source": "check"}
        for k in answers
        if str(k) == NOTES or str(k).startswith("note_")
    ]  # fmt: skip


WHAT = {"walls": "wall", "doors": "door", "windows": "window", "railings": "railing", "columns": "column",
        "beams": "beam", "shafts": "shaft", "rooms": "room"}  # fmt: skip


def held_questions(records: list[dict], rd: dict, ppm: float) -> list[dict]:
    """a yes/no question for each structural edit a free-text answer would make that code held back
    (`answers.guard`): the element is marked on the check page and nothing changes until someone says yes."""
    out = []
    for r in records:
        for h in r.get("held") or []:
            e = h["effect"]
            eid = str(e.get("id"))
            key = h.get("key") or ""
            loc = A._locate(rd, eid)
            item: Any = None
            if loc is not None:
                item = rd[loc[0]][loc[1]]
            elif key == "rooms":
                ri = A._room_index(rd, eid)
                item = rd["rooms"][ri] if ri is not None else None
            if item is None:
                continue
            at = A.where(item) if key != "rooms" else None
            size = ""
            if key == "rooms" and len(item.get("polygon") or []) >= 3:
                poly = Polygon(item["polygon"]).buffer(0)
                c = poly.representative_point()
                at, size = np.array([c.x, c.y]), f", {poly.area / ppm**2:.1f} m2"
            elif isinstance(item, dict) and item.get("a") is not None and item.get("b") is not None:
                size = f", {math.dist(item['a'][:2], item['b'][:2]) / ppm:.1f} m long"
            elif isinstance(item, list | tuple) and len(item) >= 4:
                size = f", {max(abs(item[2] - item[0]), abs(item[3] - item[1])) / ppm:.1f} m long"
            note = " ".join(str(r.get("answer") or "").split())
            note = note if len(note) <= 140 else note[:137] + "..."
            what = WHAT.get(key, "element")
            if e.get("op") == "remove":
                text = (f"An owner note (\"{note}\") was read as removing the {what} {eid} (marked on the check page"
                        f"{size}). Remove it? Nothing is removed on a note alone.")  # fmt: skip
                opts = {"remove it": [e], "keep it": []}
            else:
                text = (f"An owner note (\"{note}\") was read as moving or resizing the {what} {eid} (marked on the "
                        f"check page{size}) by more than {A.BIG_MOVE:g} m. Make this change?")  # fmt: skip
                opts = {"make the change": [e], "keep it as read": []}
            out.append({
                "id": qid("note", f"{r['id']}|{e.get('op')}|{eid}|{e.get('field', '')}", None),
                "text": plain(text), "impact": 0.8, "source": "check", "about": [eid], "kind": "choice",
                "options": list(opts), "default": list(opts)[1], "_effects": opts,
                "_at": [float(at[0]), float(at[1])] if at is not None else None,
                "x_why": f"the {what} stays as read unless you say yes",
            })  # fmt: skip
    return out


def panel_superseded(rq: list[dict], findings: list[Any], answers: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """the reader's unanswered questions about which facade panel is a glass door, when the checks ask about each of
    those panels on its own (`facade_door`): a choice among panels cannot say "both"."""
    panels = {a for f in findings if f.rule == "facade_door" for a in f.about}
    keep, out = [], []
    for q in rq:
        effs = [e for v in (q.get("_effects") or {}).values() for e in v or [] if isinstance(e, dict)]
        doorish = any(
            (e.get("op") == "add" and e.get("list") == "doors")
            or (e.get("op") in ("set", "remove") and str(e.get("id")) in panels)
            for e in effs
        )
        if q["id"] not in answers and doorish and set(q.get("about") or []) & panels:
            out.append({"text": q["text"], "reason": "asked one panel at a time instead"})
            continue
        keep.append(q)
    return keep, out


# ---- the defaults register -> questions ----------------------------------------------------------------------
def _screen(r: dict) -> bool:
    return any(x in vocab.words(str(r.get("kind") or "")) for x in ("screen", "privacy"))


def default_questions(rd: dict, plan: dict, ids: dict[str, str], answered: Any = ()) -> list[dict]:
    """a question for each high-impact value the model assumed (`plan["x_defaults"]`, source default or unknown),
    with the default shown and the edits an answer makes. Glass: one question per wall. A storey question whose id
    is `answered` is made even when another answer already set the same value (the reader asked it too), so its
    answer is applied and recorded, not lost as "no question with this id"."""
    reg = {e["field"]: e for e in plan.get("x_defaults") or []}
    answered = set(answered or ())
    unset = lambda f: (
        ((reg.get(f) or {}).get("source") in ("default", "unknown") and (reg[f].get("impact", 0) >= HIGH))
        or (f in reg and qid("default", f, None) in answered)
    )
    out: list[dict] = []
    ceiling = (plan.get("storey") or {}).get("ceiling_height", build.DEFAULT_CEILING)

    def num(
        key: str,
        text: str,
        default: Any,
        effects: list[dict],
        rng: tuple[float, float],
        fields: list[str],
        impact: float,
        why: str,
        unit: str = "m",
        about: list[str] | None = None,
        at: Any = None,
    ) -> None:
        q = {
            "id": qid("default", key, None),
            "text": text,
            "impact": impact,
            "source": "default",
            "about": about or [],
            "kind": "number",
            "default": default,
            "_number": effects,
            "_range": rng,
            "_fields": fields,
            "_at": at,
            "x_why": why,
        }
        if unit:
            q["unit"] = unit
        out.append(q)

    if unset("storey.ceiling_height"):
        num(
            "storey.ceiling_height",
            f"How high are the ceilings, in metres? The plan does not print it, so the model uses {ceiling:g} m.",
            ceiling,
            [{"op": "storey", "field": "ceiling_height_m", "value": "$answer"}],
            (2.0, 4.5),
            ["storey.ceiling_height"],
            0.7,
            "every wall, door and window height follows",
        )
    if unset("storey.floor_level"):
        num(
            "storey.floor_level",
            "Which storey is this home on (0 = ground floor)? The plan does not say, so the model "
            "assumes the ground lies one storey below the floor.",
            None,
            [{"op": "storey", "field": "floor_level", "value": "$answer"}],
            (-5, 60),
            ["storey.floor_level"],
            0.7,
            "where the ground and the outdoor floors lie",
            unit="",
        )
    if unset("openings.door.height"):
        out.append(_door_question(rd, reg["openings.door.height"]["value"], ceiling))
    # railings and screens: one question per kind, for those with no printed height
    groups: dict[str, list[dict]] = {}
    for r in rd.get("railings") or []:
        h = r.get("height_m")
        if r.get("a") is None or r.get("b") is None or r.get("held"):
            continue
        if isinstance(h, int | float) and 0.3 <= h <= 3.0:
            continue
        kind = (
            "privacy screen"
            if _screen(r)
            else "parapet"
            if "parapet" in vocab.words(str(r.get("kind") or ""))
            else "railing"
        )
        groups.setdefault(kind, []).append(r)
    for kind, rs in sorted(groups.items()):
        fields = [f"walls.{ids[str(r['id'])]}.height" for r in rs if str(r["id"]) in ids]
        reg_hit = [reg[f] for f in fields if f in reg and reg[f]["source"] == "default"]
        if not reg_hit:
            continue
        h = reg_hit[0]["value"]
        many = f"the {len(rs)} {kind}s" if len(rs) > 1 else f"the {kind}"
        mid = np.mean([[(p[0] + q[0]) / 2, (p[1] + q[1]) / 2] for p, q in ((r["a"], r["b"]) for r in rs)], axis=0)
        num(
            f"walls.{kind.replace(' ', '_')}.height",
            f"How high is {many}, in metres? No height is printed, so the model uses {h:g} m.",
            h,
            [{"op": "set", "id": str(r["id"]), "field": "height_m", "value": "$answer"} for r in rs],
            (0.3, 3.0),
            fields,
            0.5,
            f"the {kind}'s height",
            about=[ids[str(r["id"])] for r in rs if str(r["id"]) in ids],
            at=[float(mid[0]), float(mid[1])],
        )
    # lowered ceilings drawn with no height: one question for them all
    back = {v: k for k, v in ids.items()}
    low = [
        f for f, e in reg.items()
        if f.startswith("rooms.") and f.endswith(".ceiling_height") and e["source"] == "default"
    ]  # fmt: skip
    rooms = [f.split(".")[1] for f in low]
    if rooms:
        h = reg[low[0]]["value"]
        names = [r.replace("_", " ") for r in rooms]
        many = ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else names[0]
        num(
            "rooms.lowered.ceiling_height",
            f"The plan marks a lowered ceiling in the {many} but prints no height, so the model uses {h:g} m "
            f"({build.LOWERED_DROP:g} m under the ceiling). How high is it, in metres?",
            h,
            [{"op": "room", "id": back.get(r, r), "field": "ceiling_height_m", "value": "$answer"} for r in rooms],
            (1.8, 4.5),
            low,
            0.5,
            "the ceiling height in those rooms",
            about=rooms,
        )
    out += _glass_questions(rd, plan, reg, ids, float(ceiling))
    return out


DOOR_CHOICES = (2.1, 2.3, 2.4)  # m: the door heights offered (the model's default first; any number is an answer too)


def _door_question(rd: dict, d: float, ceiling: float) -> dict:
    """the door height, asked once: it applies to every door (the front door too), so one answer corrects them all.
    Options are common heights (those that fit under the ceiling); a number in metres (or mm or cm) is an answer too.
    A door the reader gave a height of its own loses it to the answer."""
    heights = sorted({float(d), *(h for h in DOOR_CHOICES if h <= ceiling)})
    label = lambda h: f"{h:g} m"
    own = [str(o["id"]) for o in rd.get("doors") or [] if o.get("id") and isinstance(o.get("height_m"), int | float)]
    clear = [{"op": "set", "id": i, "field": "height_m", "value": None} for i in own]
    effects = {label(h): [{"op": "storey", "field": "door_height_m", "value": h}, *clear] for h in heights}
    effects[label(d)] = []  # the default stands: it still follows the ceiling
    return {
        "id": qid("default", "openings.door.height", None),
        "text": f"How high are the doors, in metres? The plan does not print it, so the model uses {d:g} m for every "
        "door, the front door too. One answer corrects them all.",
        "impact": 0.5,
        "source": "default",
        "about": [],
        "kind": "choice",
        "options": [label(h) for h in heights],
        "default": label(d),
        "_effects": effects,
        "_number": [{"op": "storey", "field": "door_height_m", "value": "$answer"}, *clear],
        "_range": (1.9, min(3.2, ceiling)),
        "_default_number": d,
        "_fields": ["openings.door.height"],
        "_at": None,
        "x_why": "the height of every door opening",
    }


def _glass_questions(rd: dict, plan: dict, reg: dict, ids: dict[str, str], ceiling: float) -> list[dict]:
    """per wall, where the sheet did not give both glass heights: whether glass that is not full height runs to the
    floor or sits on a sill (or, with the sill printed, how high its top is), and how high full-height glass reaches
    (a frame at both ends unless "to the ceiling"). A printed height is never reset by an answer about the other."""
    walls = [
        w for w in rd.get("walls") or [] if w.get("a") is not None and w.get("b") is not None and not w.get("held")
    ]
    door_h = float((reg.get("openings.door.height") or {}).get("value") or build.DEFAULT_DOOR)
    by_wall: dict[tuple[str, bool], list[dict]] = {}
    band: dict[int, build.Band] = {}
    for o in rd.get("windows") or []:
        if o.get("held") or o.get("a") is None or o.get("b") is None or not walls:
            continue
        src = build._glazing_band(o, ceiling, door_h)[2]
        if src["sill"][0] != "default" and src["head"][0] != "default":
            continue
        band[id(o)] = src
        mid = Point((o["a"][0] + o["b"][0]) / 2, (o["a"][1] + o["b"][1]) / 2)
        w = min(walls, key=lambda w: LineString([w["a"], w["b"]]).distance(mid))
        by_wall.setdefault((str(w["id"]), build._is_full(o)), []).append(o)
    out = []
    ops = [o for o in plan.get("openings") or [] if o["kind"] == "window"]
    for (wid, full), group in by_wall.items():
        room = next((vocab.words(str(o.get("room"))).replace("_", " ") for o in group if o.get("room")), "")
        where = f"the {room} facade" if room else "this facade"
        mids = np.array([[(o["a"][0] + o["b"][0]) / 2, (o["a"][1] + o["b"][1]) / 2] for o in group])
        mid = mids.mean(axis=0)
        near = [p for p in ops if _opening_near(plan, p, group, rd)]
        about = [ids[str(o["id"])] for o in group if str(o["id"]) in ids]
        sill_default = any(band[id(o)]["sill"][0] == "default" for o in group)
        head_default = any(band[id(o)]["head"][0] == "default" for o in group)
        fields = lambda part, near=near: [
            f"openings.{p['id']}.{part}" for p in near
            if reg.get(f"openings.{p['id']}.{part}", {}).get("source") == "default"
        ]  # fmt: skip
        if full:
            out.append(_full_glass_question(wid, group, near, reg, ceiling, door_h, where, mid, about, sill_default,
                                            head_default, fields))  # fmt: skip
        elif sill_default:
            out.append(_sill_question(wid, group, where, mid, about, head_default, fields("sill")))
        else:
            out.append(_window_head_question(wid, group, plan, ceiling, where, mid, about, fields("head")))
    return out


def _sill_question(
    wid: str, group: list[dict], where: str, mid: Any, about: list[str], head_default: bool, fields: list[str]
) -> dict:
    """glass not read as full height, with no sill printed: does it run to the floor or sit on a sill?"""
    n = len(group)
    sill = build.DEFAULT_SILL
    floor = [{"op": "set", "id": str(o["id"]), "field": "glazing", "value": "full_height"} for o in group]
    floor += [
        {"op": "set", "id": str(o["id"]), "field": f, "value": None}
        for o in group
        for f in (("sill_m", "head_m") if head_default else ("sill_m",))
    ]
    low = [{"op": "set", "id": str(o["id"]), "field": "glazing", "value": "window"} for o in group]
    return {
        "id": qid("default", f"glass|{wid}", None),
        "text": f"Does the glass on {where} run to the floor? The plan gives no glass heights, so the model "
        f"puts {'each of the ' + str(n) + ' windows' if n > 1 else 'the window'} on a {sill:g} m sill. "
        "Answer 'to the floor', 'on a sill', or the sill's height in metres.",
        "impact": 0.85,
        "source": "default",
        "about": about,
        "kind": "choice",
        "options": ["on a sill", "to the floor"],
        "default": "on a sill",
        "_effects": {"on a sill": low, "to the floor": floor},
        "_number": [*low, *({"op": "set", "id": str(o["id"]), "field": "sill_m", "value": "$answer"} for o in group)],
        "_range": (0.0, 1.5),
        "_fields": fields,
        "_at": [float(mid[0]), float(mid[1])],
        "x_why": "glass to the floor, or a window on a sill",
    }


def _window_head_question(
    wid: str, group: list[dict], plan: dict, ceiling: float, where: str, mid: Any, about: list[str], fields: list[str]
) -> dict:
    """a window whose sill is printed but not its top: how high the top is (a number; the default is shown)."""
    sills = [float(o["sill_m"]) for o in group if isinstance(o.get("sill_m"), int | float)]
    sill = min(sills) if sills else build.DEFAULT_SILL
    head = round(min(sill + build.DEFAULT_WINDOW, ceiling - 0.1), 3)
    many = f"the {len(group)} windows" if len(group) > 1 else "the window"
    return {
        "id": qid("default", f"glasshead|{wid}", None),
        "text": f"How high is the top of {many} on {where}, in metres? The plan prints the sill ({sill:g} m) but not "
        f"the top, so the model puts it {head:g} m above the floor.",
        "impact": 0.6,
        "source": "default",
        "about": about,
        "kind": "number",
        "unit": "m",
        "default": head,
        "_number": [{"op": "set", "id": str(o["id"]), "field": "head_m", "value": "$answer"} for o in group],
        "_range": (min(sill + 0.3, ceiling), ceiling),
        "_fields": fields,
        "_at": [float(mid[0]), float(mid[1])],
        "x_why": "how high the window reaches",
    }


def _full_glass_question(
    wid: str, group: list[dict], near: list[dict], reg: dict, ceiling: float, door_h: float, where: str,
    mid: Any, about: list[str], sill_default: bool, head_default: bool, fields: Any,
) -> dict:  # fmt: skip
    """how high the full-height glass on one wall reaches, or (its top printed) where it starts. Default: a frame at
    both ends (sill 0.10 m, head 0.25 m under the ceiling, never below a door). An answer about the head is a height in
    metres, "with a frame" or "to the ceiling"; a printed sill stays as printed whatever the answer."""
    dsill, dhead, _ = build._full_band({}, ceiling, door_h)
    ids = [str(o["id"]) for o in group]
    n = len(group)
    panels = f"each of the {n} panels" if n > 1 else "the panel"
    if not head_default:  # the top is printed, the foot is not: a frame under the glass, or glass to the floor
        tops = sorted({float(o["head_m"]) for o in group if isinstance(o.get("head_m"), int | float)})
        top = f" ({tops[0]:g} m)" if len(tops) == 1 else ""
        frame = [{"op": "set", "id": i, "field": "sill_m", "value": None} for i in ids]
        floor = [{"op": "set", "id": i, "field": "sill_m", "value": 0.0} for i in ids]
        return {
            "id": qid("default", f"glassfoot|{wid}", None),
            "text": f"Where does the full-height glass on {where} start? The plan prints its top{top} but not its "
            f"foot, so the model puts {panels} on a {dsill:g} m frame. Answer 'with a frame', 'to the floor', or "
            "the height of the bottom of the glass in metres.",
            "impact": 0.6,
            "source": "default",
            "about": about,
            "kind": "choice",
            "options": ["with a frame", "to the floor"],
            "default": "with a frame",
            "_effects": {"with a frame": frame, "to the floor": floor},
            "_number": [{"op": "set", "id": i, "field": "sill_m", "value": "$answer"} for i in ids],
            "_range": (0.0, 0.5),
            "_fields": fields("sill"),
            "_at": [float(mid[0]), float(mid[1])],
            "x_why": "where the glass starts: a frame at the foot, or glass to the floor",
        }
    keep_sill = not sill_default  # printed: an answer about the top leaves it alone
    resets = (("glazing", "full_height"), ("head_m", None), ("to_ceiling", False)) + (
        () if keep_sill else (("sill_m", None),)
    )
    reset = [{"op": "set", "id": i, "field": f, "value": v} for i in ids for f, v in resets]
    top = [e for e in reset if e["field"] != "to_ceiling"] + [
        {"op": "set", "id": i, "field": "to_ceiling", "value": True} for i in ids
    ]
    sills = sorted({float(o["sill_m"]) for o in group if isinstance(o.get("sill_m"), int | float)})
    if keep_sill:
        foot = f"{sills[0]:g} m" if len(sills) == 1 else "printed heights"
        text = (
            f"How high does the full-height glass on {where} reach? The plan prints where it starts ({foot} above "
            f"the floor) but not where it ends, so the model puts the top of {panels} {dhead:g} m up, with a solid "
            f"band of {ceiling - dhead:g} m above it under the ceiling. Does the glass reach the ceiling? Answer "
            "'with a frame', 'to the ceiling', or the height of the top of the glass in metres."
        )
    else:
        text = (
            f"How high does the full-height glass on {where} reach? The plan gives no glass heights, so the model "
            f"puts {panels} {dsill:g} m above the floor with its top {dhead:g} m up ({ceiling - dhead:g} m under the "
            "ceiling: real glazing has a frame at both ends). Answer 'with a frame', 'to the ceiling', or the height "
            "of the top of the glass in metres."
        )
    return {
        "id": qid("default", f"glassfull|{wid}", None),
        "text": text,
        "impact": 0.85,
        "source": "default",
        "about": about,
        "kind": "choice",
        "options": ["with a frame", "to the ceiling"],
        "default": "with a frame",
        "_effects": {"with a frame": reset, "to the ceiling": top},
        "_number": [
            *(e for e in reset if e["field"] != "head_m"),
            *({"op": "set", "id": i, "field": "head_m", "value": "$answer"} for i in ids),
        ],
        "_range": (max(1.8, door_h), ceiling),
        "_fields": fields("sill") + fields("head") if not keep_sill else fields("head"),
        "_at": [float(mid[0]), float(mid[1])],
        "x_why": "how high the glass reaches: a solid band at the top, or glass to the ceiling",
    }


def _opening_near(plan: dict, p: dict, group: list[dict], rd: dict) -> bool:
    """the plan opening lies along one of the reading's windows (page px -> m through the plan's origin)."""
    src = plan.get("source") or {}
    ox, oy = src.get("origin_px", (0, 0))
    k = float(src.get("px_per_m") or 100.0)
    try:
        a, b = geom.opening_ends(plan, p)
    except (KeyError, ZeroDivisionError):
        return False
    c = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    for o in group:
        seg = LineString([((o["a"][0] - ox) / k, (oy - o["a"][1]) / k), ((o["b"][0] - ox) / k, (oy - o["b"][1]) / k)])
        if seg.distance(c) <= 0.3:
            return True
    return False


def mark_answered(plan: dict, asked: list[dict], records: list[dict]) -> None:
    """a default the user answered is no longer a default: its register entries say source "user"."""
    done = {r["id"] for r in records if r.get("applied")}
    fields = {f for q in asked if q["id"] in done for f in q.get("_fields") or []}
    for e in plan.get("x_defaults") or []:
        if e["field"] in fields:
            e["source"], e["evidence"] = "user", "answered in the confirm step"


# ---- one fact, one question -------------------------------------------------------------------------------------
def writes(q: dict) -> frozenset[str]:
    """the facts an answer to this question sets ("storey.ceiling_height_m", "room.hall.ceiling_height_m",
    "g1.head_m"): two questions that set the same facts are one question. Empty when an answer adds, removes or fills
    (those are not compared)."""
    effs = [e for v in (q.get("_effects") or {}).values() for e in v or []] + list(q.get("_number") or [])
    out: set[str] = set()
    for e in effs:
        if not isinstance(e, dict):
            continue
        op, field = e.get("op"), str(e.get("field") or "")
        if op == "storey":
            out.add(f"storey.{field}")
        elif op == "room":
            out.add(f"room.{vocab.words(str(e.get('id')))}.{field}")
        elif op == "set":
            out.add(f"{e.get('id')}.{field}")
        else:
            return frozenset()
    return frozenset(out)


def _rank(q: dict) -> tuple:
    """which of two questions about the same facts is shown: the one that covers more, then the register's (it
    shows the value the model uses), then the more visible."""
    return (len(writes(q)), q.get("source") == "default", q.get("impact", 0))


# ---- the list ------------------------------------------------------------------------------------------------
def collect(
    findings: list[Any],
    reader: list[dict],
    verify: list[dict],
    to_m: Any,
    answered: set[str] | None = None,
    defaults: list[dict] | None = None,
    ids: dict[str, str] | None = None,
    dropped: list[dict] | None = None,
    extra: list[dict] | None = None,
) -> list[dict]:
    """questions in the contract's shape (plan.schema.json `questions`), most visible first, positions in metres.
    `reader` are internal questions (`reader_questions`), `defaults` those of the register, `extra` any others (an
    owner note's held removal). `answered` ids are left out (their answers are applied); `ids` maps the reading's
    element ids to plan ids for `about`. One fact is asked once: a question whose facts an answered question set is
    left out, and of two that set the same facts the one that covers more (then the register's) is kept; the others
    go to `dropped`."""
    answered = answered or set()
    ids = ids or {}
    dropped = dropped if dropped is not None else []

    def pos(at: Any) -> list[float] | None:
        try:
            p = to_m((float(at[0]), float(at[1])))
        except (TypeError, ValueError, IndexError):
            return None
        return [round(p[0], 3), round(p[1], 3)]

    qs = [*from_findings(findings), *reader, *from_verify(verify), *(defaults or []), *(extra or [])]
    done = frozenset().union(*(writes(q) for q in qs if q["id"] in answered))
    open_ = [q for q in qs if q["id"] not in answered]
    keep = []
    for q in open_:
        w = writes(q)
        if w and w <= done:
            dropped.append({"text": q["text"], "reason": "the same fact was answered through another question"})
            continue
        first = lambda o, q=q, w=w: writes(o) == w and open_.index(o) < open_.index(q)
        if w and any(o is not q and w <= writes(o) and (_rank(o) > _rank(q) or (_rank(o) == _rank(q) and first(o)))
                     for o in open_):  # fmt: skip
            dropped.append({"text": q["text"], "reason": "the same fact is asked by another question"})
            continue
        keep.append(q)
    qs = keep
    scale_asked = "scale" in answered or any(q["id"] == "scale" for q in qs)
    out: list[dict] = []
    for q in qs:
        if q["source"] == "reader" and scale_asked and "scale" in vocab.words(q["text"]).split("_"):
            continue  # the scale has its own question (with the model's estimate as the default)
        q = dict(q)
        q["about"] = [ids.get(a, a) for a in q.get("about") or [] if a in ids or a in ids.values()]
        q["at"] = pos(q.get("_at")) if q.get("_at") is not None else None
        out.append(q)
    seen: set[str] = set()
    uniq: list[dict] = []
    for q in sorted(out, key=lambda q: -q["impact"]):
        # the same question at another place is another question (two doors with no wall, say)
        key = vocab.words(q["text"])[:60] + (f"@{q['at'][0]:.1f},{q['at'][1]:.1f}" if q.get("at") else "")
        if key in seen or q["id"] in answered:
            continue
        seen.add(key)
        while q["id"] in {u["id"] for u in uniq}:  # two questions of one kind at one place
            q["id"] = q["id"] + "x"
        uniq.append(q)
    return uniq
