"""The confirm step's answers, applied by code (docs/specs/01-plan-reading.md, "Confirm").

The user answers the plan's open questions in chat; the host agent writes them to `plan_answers.json` in the run
folder, keyed by question id: `{"answers": {"q1a2b3c": "yes", "scale": 0.93, "heating": "underfloor"}}`. The plan
stage reads that file as an input, so changing it reruns the stage (the model cards are cached, so a rerun is free)
and the checks run again on the answered reading. Question ids are stable across reruns (`questions.qid`).

What code applies, for every question whatever its source (the reader, a check, verify, the defaults register):
- a choice or yes/no question: the option named (text matches the option, or yes / no for a two-option question);
  each option carries an effect, a list of edits on the reading (`apply_effects`);
- a number question (a height, a width, the storey): a number, or text such as "2.7", "2.7 m", "2700 mm"; the
  question's effect is applied with the number in place of "$answer";
- a structured answer `{"effect": [...]}` (from the host agent, or from `pipeline.interpret`, which turns free text
  into effects with one model card): the edits are validated one by one and the valid ones applied;
- "default" or "as read": nothing changes;
- a held entry (a question with a `proposal` {list, item}): "yes" builds it, anything else leaves it out;
- a proposed removal from verify (`proposal.action` "remove"): "remove it" (or "yes") removes it, else it stays;
- `scale`: the true length in metres of the measure the question names (the front door's width, or a wall), or
  {"room": <id>, "area_m2": <printed area>} (a NaN, an infinity, zero or a negative length or area is a ValueError);
- anything else is free text: recorded (`x_answers`, applied false) and left to the host agent.
Every answer is recorded in `x_answers` {id, text, answer, applied, effects, rejected} and its question is not asked
again.

An effect is one edit on the reading, positions in page px (`register.map_item` maps a reader's view px):
{"op": "set", "id", "field", "value"}, {"op": "remove", "id"}, {"op": "add", "list", "item"},
{"op": "storey", "field", "value"}, {"op": "room", "id", "field", "value"}, and for the checks {"op": "fill", "id":
<room>, "polygon"} (a room takes over an area). Code checks each edit (known id, field allowed for that kind of
element, a sane value, a position near the plan) and rejects what does not pass, with the reason.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from plan_your_dreams.plan import vocab

FILE = "plan_answers.json"
YES = {"yes", "y", "true", "build it", "add it", "there is", "it is there", "confirmed", "correct"}
REMOVE = {"remove", "remove it", "yes", "y", "true", "not there", "delete it"}
DOOR_KIND = {
    "one door": "hinged",
    "double door": "double door",
    "sliding door": "sliding door",
    "open passage": "opening",
}
HEATING = {"underfloor": "underfloor", "radiators": "radiators", "convector pits": "convector_pits"}


def load(path: Path | None) -> dict[str, Any]:
    """question id -> answer; a missing file is no answers."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object {{'answers': {{question id: answer}}}}")
    ans = data.get("answers", data)
    if not isinstance(ans, dict):
        raise ValueError(f"{path}: 'answers' must map question ids to answers")
    return {str(k): v for k, v in ans.items() if v is not None and str(k) != "schema"}


def _text(a: Any) -> str:
    return " ".join(str(a).lower().replace("_", " ").split()) if isinstance(a, str | int | float | bool) else ""


def where(e: Any) -> np.ndarray | None:
    """an element's position (page px): a wall or window by its middle, a door by its centre, a box by its centre."""
    try:
        if isinstance(e, dict):
            if e.get("at") is not None:
                return np.array(e["at"][:2], float)
            if e.get("a") is not None and e.get("b") is not None:
                return (np.array(e["a"][:2], float) + np.array(e["b"][:2], float)) / 2
            b = e.get("box")
        else:
            b = e
        x0, y0, x1, y1 = (float(v) for v in b[:4])
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2], float)
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def scale_measure(rd: dict) -> dict | None:
    """what the scale question asks the user to confirm: the front door's width (doors are a standard size people
    know), else the widest door, else the longest wall; {what, px, at}."""
    doors = [o for o in rd.get("doors") or [] if o.get("at") is not None and o.get("width_px") and not o.get("held")]
    front = [o for o in doors if "front" in str(o.get("kind", "")).lower()]
    if front or doors:
        o = (front or sorted(doors, key=lambda o: -float(o["width_px"])))[0]
        return {"what": "How wide is the front door" if front else "How wide is this door", "px": float(o["width_px"]),
                "at": [float(o["at"][0]), float(o["at"][1])]}  # fmt: skip
    walls = [w for w in rd.get("walls") or [] if w.get("a") is not None and w.get("b") is not None]
    if not walls:
        return None
    w = max(walls, key=lambda w: math.dist(w["a"][:2], w["b"][:2]))
    mid = where(w)
    return {"what": "How long is this wall", "px": math.dist(w["a"][:2], w["b"][:2]), "at": [float(v) for v in mid]}


def _positive(value: Any, what: str) -> float:
    """a finite number above zero, else a ValueError that says which answer is wrong (a NaN, an infinity, zero or a
    negative would otherwise become a NaN or zero scale that every later step trusts)."""
    try:
        x = float(str(value).lower().replace("m", "").strip()) if not isinstance(value, int | float) else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{FILE}: {what} must be a number, not {value!r}") from None
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"{FILE}: {what} must be a finite number above zero, not {value!r}")
    return x


def scale_from(answer: Any, measure: dict | None, rd: dict) -> float | None:
    """px per metre from the user's answer to the scale question, or None when it cannot be used (no such room or
    measure, or an answer that is not a number). A number that cannot be a length or an area raises ValueError."""
    if isinstance(answer, dict) and answer.get("room") is not None and "area_m2" in answer:
        a = _positive(answer["area_m2"], "the room's area_m2")
        rid = str(answer["room"]).lower()
        for r in rd.get("rooms") or []:
            if (
                str(r.get("id", "")).lower().replace(" ", "_") == rid.replace(" ", "_")
                and len(r.get("polygon") or []) >= 3
            ):
                area_px = Polygon(r["polygon"]).buffer(0).area
                return math.sqrt(area_px / a) if area_px > 0 else None
        return None
    if isinstance(answer, dict):
        answer = answer.get("length_m", answer.get("metres"))
    try:
        m = float(str(answer).lower().replace("m", "").strip())
    except (TypeError, ValueError):
        return None
    m = _positive(m, "the scale length (metres)")
    if m > 20:  # given in mm or cm by mistake
        m = m / 1000 if m > 300 else m / 100
    return None if measure is None else measure["px"] / m


def remove_proposed(
    rd: dict, verify_diffs: list[dict], answers: dict[str, Any], ids: dict[int, str], ppm: float
) -> tuple[dict, list[dict]]:
    """apply the answered removals verify proposed: (reading, records)."""
    out = copy.deepcopy(rd)
    records = []
    for i, d in enumerate(verify_diffs):
        prop = d.get("proposal") or {}
        q = ids.get(i)
        if prop.get("action") != "remove" or q not in answers:
            continue
        yes = _text(answers[q]) in REMOVE
        records.append({"id": q, "text": d["text"], "answer": answers[q], "applied": True})
        if not yes:
            continue
        name, target = prop.get("list"), where(prop.get("item"))
        items = out.get(name) or []
        if target is None or not items:
            continue
        best = min(range(len(items)), key=lambda j: _dist(items[j], target))
        if _dist(items[best], target) <= 0.3 * ppm:
            out[name] = items[:best] + items[best + 1 :]
    return out, records


def _dist(e: Any, p: np.ndarray) -> float:
    q = where(e)
    return float(np.linalg.norm(q - p)) if q is not None else math.inf


def after_checks(
    findings: list[Any], answers: dict[str, Any], fid: Any, rd: dict | None = None, ppm: float = 100.0
) -> list[dict]:
    """apply answers to what the checks held or asked (mutates the reading entries the findings point at, and the
    reading itself through a finding's effects)."""
    records = []
    for f in findings:
        q = fid(f)
        if not f.question or q not in answers or f.rule in ("scale", "heating", "scale_areas"):
            continue
        ans = answers[q]
        qd = {"id": q, "text": f.question, "options": f.options, "kind": f.kind, "_effects": f.effects,
              "_number": f.number, "_range": f.range}  # fmt: skip
        how, _ = resolve(qd, ans)
        if rd is not None and (how == "structured" or (how in ("option", "number") and (f.effects or f.number))):
            records.append(_answer_one(rd, qd, ans, ppm))
            continue
        a = _text(ans)
        applied = True
        e = f.entry
        if f.rule == "thin_wall" and e is not None:
            if a.startswith("a wall") or a in YES:
                e.pop("held", None)
        elif f.rule == "thin_room" and e is not None:
            if a.startswith("a room") or a in YES:
                e.pop("held", None)
        elif f.rule == "door_width" and f.options and e is not None:
            kind = next((v for k, v in DOOR_KIND.items() if a.startswith(k)), None)
            if kind:
                e["kind"] = kind
            else:
                applied = False
        elif f.rule == "front_door" and e is not None:
            if a in ("no", "n", "false"):
                e["kind"] = "hinged"
        elif f.proposal and e is not None:
            if a in YES or a in _text_all(f.options[:1]):
                for x in [e, *f.extra]:
                    x.pop("held", None)
                    x["confirmed"] = True
        else:
            applied = False  # free text: the host agent edits plan.json (or `pipeline.interpret` turns it into edits)
        records.append({"id": q, "text": f.question, "answer": ans, "applied": applied})
    return records


def _text_all(options: list[Any]) -> list[str]:
    return [_text(o) for o in options]


def heating(answer: Any) -> str | None:
    a = _text(answer)
    return next((v for k, v in HEATING.items() if a.startswith(k)), "mixed" if "mixed" in a else None)


# ---- numbers and options -------------------------------------------------------------------------------------------
NUMBER = re.compile(
    r"^(?:about|approx\.?|approximately|circa|ca\.?|~)?\s*(-?\d+(?:[.,]\d+)?)\s*(mm|cm|m|metres?|meters?)?\.?$"
)
DEFAULT_WORDS = {"default", "as read", "keep", "as drawn", "no change", "unknown", "skip", "leave it", "do not know"}
YES_WORDS = {"yes", "y", "true", "yep", "yeah", "sure", "correct", "there is", "build it", "add it", "ok", "okay"}
NO_WORDS = {"no", "n", "false", "nope", "not there", "none", "leave it out", "do not build it"}


def _norm(a: Any) -> str:
    if not isinstance(a, str | int | float) or isinstance(a, bool):
        return " ".join(str(a).lower().split()) if isinstance(a, bool) else ""
    return " ".join(re.sub(r"[^a-z0-9.+ ]+", " ", str(a).lower().replace("_", " ")).split())


def parse_number(answer: Any, lo: float | None = None, hi: float | None = None) -> float | None:
    """a length in metres from a number or text ("2.7", "2.7 m", "2700 mm", "270 cm"), within lo..hi when given. A
    number without a unit is read as metres, else as millimetres, else as centimetres, whichever lands in the range
    (without a range it is metres). None when it is not a number or out of range."""
    if isinstance(answer, bool):
        return None
    unit = None
    if isinstance(answer, int | float):
        x = float(answer)
    elif isinstance(answer, str):
        m = NUMBER.match(answer.strip().lower())
        if not m:
            return None
        x, unit = float(m.group(1).replace(",", ".")), m.group(2)
    else:
        return None
    if not math.isfinite(x):
        return None
    cands = [x / 1000] if unit == "mm" else [x / 100] if unit == "cm" else [x] if unit else [x, x / 1000, x / 100]
    if lo is None and hi is None:
        return cands[0]
    for c in cands:
        if (lo is None or c >= lo) and (hi is None or c <= hi):
            return c
    return None


def match_option(options: list[Any], answer: Any, kind: str | None = None) -> str | None:
    """the option an answer names: the same words, yes / no for a question whose options say yes or no (or, for a
    yes/no question with other words, its first and second option), or the one option the answer starts or is the
    start of."""
    opts = [str(o) for o in options or []]
    a = _norm(answer)
    if not opts or not a:
        return None
    norm = {_norm(o): o for o in opts}
    if a in norm:
        return norm[a]
    yes, no = a in YES_WORDS, a in NO_WORDS
    if yes or no:
        word = "yes" if yes else "no"
        hit = [o for n, o in norm.items() if n == word or n.startswith(word + " ")]
        if hit:
            return hit[0]
        if kind == "yes_no" and len(opts) == 2:  # "yes" is the option that is not a no, "no" the one that is
            negs = [o for n, o in norm.items() if n.startswith(("no ", "not "))]
            pos = [o for o in opts if o not in negs]
            if len(negs) == 1 and len(pos) == 1:
                return pos[0] if yes else negs[0]
        return None
    near = [o for n, o in norm.items() if len(a) >= 2 and (n.startswith(a) or (len(n) >= 3 and a.startswith(n)))]
    return near[0] if len(near) == 1 else None


def resolve(q: dict, answer: Any) -> tuple[str, Any]:
    """how an answer reads for a question: ('structured', effects), ('option', option), ('number', x), ('default',
    None) or ('free', None). `q` has `options`, `kind`, and (private) `_number` (the effect a number goes into) and
    `_range` (lo, hi in metres)."""
    if isinstance(answer, dict):
        if "effect" in answer or "effects" in answer:
            return "structured", answer.get("effect", answer.get("effects"))
        return "free", None
    opt = match_option(q.get("options") or [], answer, q.get("kind"))
    if opt is not None:
        return "option", opt
    if q.get("_number") is not None or q.get("kind") == "number":
        lo, hi = q.get("_range") or (None, None)
        x = parse_number(answer, lo, hi)
        if x is not None:
            return "number", x
    if _norm(answer) in DEFAULT_WORDS:
        return "default", None
    return "free", None


# ---- effects: edits on the reading ---------------------------------------------------------------------------------
LISTS = ("walls", "doors", "windows", "railings", "fixtures", "light_points")
STRUCT = ("columns", "beams", "shafts")
PREFIX = {"walls": "w", "doors": "d", "windows": "g", "railings": "rl", "fixtures": "f", "columns": "c",
          "beams": "b", "shafts": "s", "rooms": "r", "light_points": "lp"}  # fmt: skip
GLAZING = {"full_height", "window"}
MOUNT = {"wall_hung", "floor"}
LIGHTS = {"ceiling_light", "wall_light"}
STOREY_HEATING = {"underfloor", "radiators", "convector_pits", "mixed", "unknown"}


def _ok_box(b: Any) -> bool:
    try:
        return len(b) >= 4 and all(math.isfinite(float(v)) for v in b[:4])
    except (TypeError, ValueError):
        return False


class Rejected(ValueError):
    """an edit code will not make: the reason is what the record shows."""


def ensure_ids(rd: dict) -> dict:
    """every element of the reading has a unique id (the reader's, else made up: w1, d1, g1, rl1, f1; columns, beams
    and shafts get theirs in `struct_ids`, a beam's depth in `beam_info`, by index). Mutates and returns rd."""
    used: set[str] = set()

    def fresh(pre: str) -> str:
        n = 1
        while f"{pre}{n}" in used:
            n += 1
        used.add(f"{pre}{n}")
        return f"{pre}{n}"

    for key in LISTS:
        items = [x for x in rd.get(key) or [] if isinstance(x, dict)]
        if key not in rd and not items:
            continue
        for x in items:
            i = str(x.get("id") or "")
            if not i or i == "None" or i in used:
                x["id"] = fresh(PREFIX[key])
            else:
                x["id"] = i
                used.add(i)
        rd[key] = items
    ids = rd.setdefault("struct_ids", {})
    for key in STRUCT:
        n = len(rd.get(key) or [])
        names = [str(x) for x in (ids.get(key) or [])][:n]
        out = []
        for x in names:
            out.append(x if x not in used else fresh(PREFIX[key]))
            used.add(out[-1])
        while len(out) < n:
            out.append(fresh(PREFIX[key]))
        ids[key] = out
    info = [x if isinstance(x, dict) else {} for x in rd.get("beam_info") or []]
    rd["beam_info"] = [
        {"id": ids["beams"][i], "depth_m": info[i].get("depth_m") if i < len(info) else None}
        for i in range(len(rd.get("beams") or []))
    ]
    return rd


def _locate(rd: dict, eid: str) -> tuple[str, int] | None:
    for key in LISTS:
        for i, e in enumerate(rd.get(key) or []):
            if isinstance(e, dict) and str(e.get("id")) == eid:
                return key, i
    ids = rd.get("struct_ids") or {}
    for key in STRUCT:
        for i, n in enumerate(ids.get(key) or []):
            if n == eid and i < len(rd.get(key) or []):
                return key, i
    return None


def _room_index(rd: dict, rid: str) -> int | None:
    want = vocab.words(rid)
    for i, r in enumerate(rd.get("rooms") or []):
        if vocab.words(str(r.get("id", ""))) == want:
            return i
    return None


class _Ctx:
    def __init__(self, rd: dict, ppm: float):
        self.ppm = ppm
        pts: list[Any] = []
        for w in rd.get("walls") or []:
            pts += [w.get("a"), w.get("b")]
        for r in rd.get("rooms") or []:
            pts += list(r.get("polygon") or [])
        for o in rd.get("doors") or []:
            pts.append(o.get("at"))
        for key in STRUCT:
            for b in rd.get(key) or []:
                pts += [b[:2], b[2:4]] if isinstance(b, list | tuple) and len(b) >= 4 else []
        xy = []
        for p in pts:
            try:
                xy.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError, IndexError):
                continue
        m = 4 * ppm  # balconies and terraces lie outside the walls
        self.bounds = (
            (min(x for x, _ in xy) - m, min(y for _, y in xy) - m, max(x for x, _ in xy) + m, max(y for _, y in xy) + m)
            if xy
            else None
        )

    def pt(self, v: Any, what: str) -> list[float]:
        try:
            p = [float(v[0]), float(v[1])]
        except (TypeError, ValueError, IndexError, KeyError):
            raise Rejected(f"{what} is not a position [x, y]") from None
        if not all(math.isfinite(c) for c in p):
            raise Rejected(f"{what} is not a finite position")
        if self.bounds and not (self.bounds[0] <= p[0] <= self.bounds[2] and self.bounds[1] <= p[1] <= self.bounds[3]):
            raise Rejected(f"{what} {p} lies far outside the plan")
        return [round(p[0], 2), round(p[1], 2)]

    def box(self, v: Any, what: str) -> list[float]:
        try:
            b = [float(c) for c in v[:4]]
            if len(b) < 4:
                raise ValueError
        except (TypeError, ValueError, KeyError):
            raise Rejected(f"{what} is not a box [x0, y0, x1, y1]") from None
        p, q = self.pt(b[:2], what), self.pt(b[2:], what)
        x0, x1, y0, y1 = min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1])
        if x1 - x0 < 0.03 * self.ppm or y1 - y0 < 0.03 * self.ppm:
            raise Rejected(f"{what} is smaller than 3 cm")
        return [x0, y0, x1, y1]


def _number(v: Any, lo: float, hi: float, what: str, optional: bool = False) -> float | None:
    if v is None and optional:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float | str):
        raise Rejected(f"{what} must be a number, not {v!r}")
    try:
        x = float(v)
    except ValueError:
        raise Rejected(f"{what} must be a number, not {v!r}") from None
    if not math.isfinite(x) or not lo <= x <= hi:
        raise Rejected(f"{what} {x:g} is outside {lo:g} to {hi:g}")
    return x


def _word(v: Any, what: str, allowed: set[str] | None = None, optional: bool = False) -> str | None:
    if v is None and optional:
        return None
    if not isinstance(v, str) or not v.strip() or len(v) > 60:
        raise Rejected(f"{what} must be a short word or phrase")
    if allowed is not None and v not in allowed:
        raise Rejected(f"{what} must be one of {sorted(allowed)}, not {v!r}")
    return v.strip()


def _bool(v: Any, what: str) -> bool:
    if not isinstance(v, bool):
        raise Rejected(f"{what} must be true or false")
    return v


def _field(c: _Ctx, key: str, field: str, v: Any) -> Any:
    """a value for a field of an element of this list, checked; Rejected when the field or value is not allowed."""
    ppm = c.ppm
    w = f"{key}.{field}"
    table: dict[str, dict[str, Any]] = {
        "walls": {
            "type": lambda: _word(v, w),
            "thickness_px": lambda: _number(v, 0.02 * ppm, 0.8 * ppm, w),
            "a": lambda: c.pt(v, w), "b": lambda: c.pt(v, w), "sure": lambda: _bool(v, w), "held": lambda: _bool(v, w),
        },
        "doors": {
            "at": lambda: c.pt(v, w), "width_px": lambda: _number(v, 0.3 * ppm, 3.5 * ppm, w),
            "between": lambda: _between(v, w), "swings_into": lambda: _word(v, w, optional=True),
            "kind": lambda: _word(v, w), "height_m": lambda: _number(v, 1.8, 3.5, w, True),
            "held": lambda: _bool(v, w), "hinge_at": lambda: c.pt(v, w),
        },
        "windows": {
            "a": lambda: c.pt(v, w), "b": lambda: c.pt(v, w), "room": lambda: _word(v, w, optional=True),
            "glazing": lambda: _word(v, w, GLAZING), "sill_m": lambda: _number(v, 0, 1.5, w, True),
            "head_m": lambda: _number(v, 0.3, 4.5, w, True), "held": lambda: _bool(v, w),
            "to_ceiling": lambda: _bool(v, w),  # full-height glass to the ceiling, whatever the ceiling answers
        },
        "railings": {
            "a": lambda: c.pt(v, w), "b": lambda: c.pt(v, w), "kind": lambda: _word(v, w),
            "height_m": lambda: _number(v, 0.3, 3.0, w, True), "held": lambda: _bool(v, w),
        },
        "fixtures": {
            "kind": lambda: _fixture(v, w), "room": lambda: _word(v, w, optional=True), "box": lambda: c.box(v, w),
            "mount": lambda: _word(v, w, MOUNT, True), "height_m": lambda: _number(v, 0.05, 3.0, w, True),
            "note": lambda: _word(v, w, optional=True), "held": lambda: _bool(v, w),
        },
        "light_points": {
            "at": lambda: c.pt(v, w), "kind": lambda: _word(v, w, LIGHTS), "room": lambda: _word(v, w, optional=True),
            "serves": lambda: _word(v, w, optional=True), "height_m": lambda: _number(v, 0.3, 4.5, w, True),
            "held": lambda: _bool(v, w),
        },
        "columns": {"box": lambda: c.box(v, w)},
        "shafts": {"box": lambda: c.box(v, w)},
        "beams": {"box": lambda: c.box(v, w), "depth_m": lambda: _number(v, 0.1, 1.2, w, True)},
    }  # fmt: skip
    fn = table[key].get(field)
    if fn is None:
        raise Rejected(f"{field} is not a field of {key} that an answer can set (allowed: {sorted(table[key])})")
    return fn()


def _between(v: Any, what: str) -> list[str]:
    if not isinstance(v, list | tuple) or len(v) != 2 or not all(isinstance(x, str) for x in v):
        raise Rejected(f"{what} must be two room ids")
    return [str(x) for x in v]


def _fixture(v: Any, what: str) -> str:
    k = _word(v, what)
    if not k or vocab.fixture_kind(k) is None:
        raise Rejected(f"{what} {v!r} is not a kind of fixture the model knows")
    return k


def _subst(e: Any, answer: Any, ppm: float) -> Any:
    """the effect with a number answer (metres) in place of "$answer"; a px field takes it converted."""
    if not isinstance(e, dict):
        return e
    e = copy.deepcopy(e)

    def walk(x: Any) -> Any:
        if x == "$answer":
            return answer
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    out = walk(e)
    if isinstance(out, dict) and e.get("value") == "$answer" and str(out.get("field", "")).endswith("_px"):
        out["value"] = None if answer is None else float(answer) * ppm
    return out


def _new_id(rd: dict, key: str, want: Any) -> str:
    used = {str(e.get("id")) for k in LISTS for e in rd.get(k) or [] if isinstance(e, dict)}
    used |= {n for k in STRUCT for n in (rd.get("struct_ids") or {}).get(k, [])}
    used |= {str(r.get("id")) for r in rd.get("rooms") or []}
    if isinstance(want, str) and want and want not in used:
        return want
    n = 1
    while f"{PREFIX[key]}a{n}" in used:
        n += 1
    return f"{PREFIX[key]}a{n}"


def _apply_one(rd: dict, e: Any, c: _Ctx) -> str:
    if not isinstance(e, dict) or not isinstance(e.get("op"), str):
        raise Rejected("an edit is an object with an 'op'")
    op = e["op"]
    if op == "set":
        eid, field = str(e.get("id", "")), str(e.get("field", ""))
        if field in ("width_m", "thickness_m"):  # metres, stored in px
            field = field[:-2] + "_px"
            e = {**e, "field": field, "value": _number(e.get("value"), 0, 50, "the value") * c.ppm}
        loc = _locate(rd, eid)
        if loc is None:
            raise Rejected(f"no element {eid!r} in the reading")
        key, i = loc
        v = _field(c, key, field, e.get("value"))
        if key in STRUCT:
            if field == "box":
                rd[key][i] = v
            else:
                rd["beam_info"][i]["depth_m"] = v
        else:
            rd[key][i][field] = v
            if field == "held" and v is False:
                rd[key][i]["confirmed"] = True
        return f"set {eid}.{field}"
    if op == "remove":
        eid = str(e.get("id", ""))
        loc = _locate(rd, eid)
        if loc is None:
            ri = _room_index(rd, eid)
            if ri is None:
                raise Rejected(f"no element {eid!r} in the reading")
            del rd["rooms"][ri]
            return f"removed room {eid}"
        key, i = loc
        del rd[key][i]
        if key in STRUCT:
            del rd["struct_ids"][key][i]
            if key == "beams":
                del rd["beam_info"][i]
        return f"removed {eid}"
    if op == "add":
        key, item = str(e.get("list", "")), e.get("item")
        if key not in (*LISTS, *STRUCT, "rooms", "light_points"):
            raise Rejected(f"cannot add to {key!r}")
        if not isinstance(item, dict):
            raise Rejected("an added element is an object")
        return _add(rd, key, item, c)
    if op == "storey":
        field, v = str(e.get("field", "")), e.get("value")
        st = rd.setdefault("storey", {})
        if field == "floor_level":
            n = None if v is None else _number(v, -5, 60, "the storey")
            if n is not None and n != int(n):
                raise Rejected(f"the storey must be a whole number, not {n:g}")
            st[field] = None if n is None else int(n)
            st["floor_level_evidence"] = "answered"
        elif field == "ceiling_height_m":
            st[field] = _number(v, 2.0, 4.5, "the ceiling height")
            st["ceiling_evidence"] = "answered"
        elif field == "door_height_m":
            st[field] = _number(v, 1.9, 3.2, "the door height")
        elif field == "heating":
            st[field] = _word(v, "the heating", STOREY_HEATING)
        else:
            raise Rejected(f"storey has no field {field!r} an answer can set")
        return f"storey.{field}"
    if op == "room":
        rid, field, v = str(e.get("id", "")), str(e.get("field", "")), e.get("value")
        ri = _room_index(rd, rid)
        if ri is None:
            raise Rejected(f"no room {rid!r} in the reading")
        if field == "type":
            rd["rooms"][ri]["type"] = _word(v, "the room type")
        elif field == "outdoor":
            rd["rooms"][ri]["outdoor"] = _bool(v, "outdoor")
        elif field == "ceiling_height_m":
            h = _number(v, 1.8, 4.5, "the room's ceiling height")
            low = [x for x in rd.get("lowered_ceilings") or [] if vocab.words(str(x.get("room"))) != vocab.words(rid)]
            rd["lowered_ceilings"] = [*low, {"room": rd["rooms"][ri]["id"], "height_m": h}]
        else:
            raise Rejected(f"a room has no field {field!r} an answer can set")
        return f"room {rid}.{field}"
    if op == "fill":
        rid = str(e.get("id", ""))
        ri = _room_index(rd, rid)
        if ri is None:
            raise Rejected(f"no room {rid!r} in the reading")
        extra = _polygon(c, e.get("polygon"), "the area")
        r = rd["rooms"][ri]
        old = Polygon(r["polygon"]).buffer(0)
        both = unary_union([old, extra])
        if both.geom_type != "Polygon":  # not touching: close the hairline between them
            d = 0.1 * c.ppm
            both = both.buffer(d, join_style="mitre").buffer(-d, join_style="mitre")
        if both.geom_type != "Polygon":
            raise Rejected("the area does not touch the room")
        r["polygon"] = [[round(x, 1), round(y, 1)] for x, y in list(both.exterior.coords)[:-1]]
        return f"room {rid} takes over an area"
    raise Rejected(f"unknown edit {op!r}")


def _polygon(c: _Ctx, v: Any, what: str) -> Polygon:
    if not isinstance(v, list) or len(v) < 3:
        raise Rejected(f"{what} needs at least three corners")
    pts = [c.pt(p, what) for p in v]
    poly = Polygon(pts).buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area < (0.2 * c.ppm) ** 2:
        raise Rejected(f"{what} is smaller than 0.2 m x 0.2 m")
    return poly


def _add(rd: dict, key: str, item: dict, c: _Ctx) -> str:
    new: dict[str, Any] = {}
    ppm = c.ppm
    if key == "rooms":
        poly = _polygon(c, item.get("polygon"), "the room")
        new = {"id": _new_id(rd, key, item.get("id")), "type": _word(item.get("type", "other"), "the room type"),
               "polygon": [[round(x, 1), round(y, 1)] for x, y in list(poly.exterior.coords)[:-1]]}  # fmt: skip
        if item.get("outdoor") is not None:
            new["outdoor"] = _bool(item["outdoor"], "outdoor")
        rd.setdefault("rooms", []).append(new)
        return f"added room {new['id']}"
    if key in STRUCT:
        b = c.box(item.get("box"), f"the {key[:-1]}")
        rd.setdefault(key, []).append(b)
        ids = rd.setdefault("struct_ids", {}).setdefault(key, [])
        name = _new_id(rd, key, item.get("id"))
        ids.append(name)
        if key == "beams":
            rd.setdefault("beam_info", []).append(
                {"id": name, "depth_m": _number(item.get("depth_m"), 0.1, 1.2, "the beam depth", True)}
            )
        return f"added {name}"
    if key == "walls":
        new = {"a": c.pt(item.get("a"), "the wall"), "b": c.pt(item.get("b"), "the wall"),
               "thickness_px": _number(item.get("thickness_px", 0.1 * ppm), 0.02 * ppm, 0.8 * ppm, "the thickness"),
               "type": _word(item.get("type", "interior"), "the wall type")}  # fmt: skip
        if math.dist(new["a"], new["b"]) < 0.2 * ppm:
            raise Rejected("a wall is at least 0.2 m long")
    elif key == "doors":
        new = {"at": c.pt(item.get("at"), "the door"),
               "width_px": _number(item.get("width_px", 0.9 * ppm), 0.3 * ppm, 3.5 * ppm, "the door width"),
               "kind": _word(item.get("kind", "hinged"), "the door kind"),
               "between": _between(item["between"], "between") if item.get("between") else [],
               "confirmed": True}  # fmt: skip
        if item.get("swings_into"):
            new["swings_into"] = _word(item["swings_into"], "swings_into")
        if item.get("height_m") is not None:
            new["height_m"] = _number(item["height_m"], 1.8, 3.5, "the door height")
        if item.get("hinge_at") is not None:
            new["hinge_at"] = c.pt(item["hinge_at"], "the door's hinge")
    elif key == "windows":
        new = {"a": c.pt(item.get("a"), "the window"), "b": c.pt(item.get("b"), "the window"),
               "glazing": _word(item.get("glazing", "window"), "glazing", GLAZING)}  # fmt: skip
        for f, lo, hi in (("sill_m", 0, 1.5), ("head_m", 0.3, 4.5)):
            if item.get(f) is not None:
                new[f] = _number(item[f], lo, hi, f)
        if item.get("room"):
            new["room"] = _word(item["room"], "room")
    elif key == "railings":
        new = {"a": c.pt(item.get("a"), "the railing"), "b": c.pt(item.get("b"), "the railing"),
               "kind": _word(item.get("kind", "railing"), "the railing kind")}  # fmt: skip
        if item.get("height_m") is not None:
            new["height_m"] = _number(item["height_m"], 0.3, 3.0, "the height")
    elif key == "fixtures":
        new = {"kind": _fixture(item.get("kind"), "the fixture"), "box": c.box(item.get("box"), "the fixture")}
        for f in ("room", "note"):
            if item.get(f):
                new[f] = _word(item[f], f)
        if item.get("mount"):
            new["mount"] = _word(item["mount"], "mount", MOUNT)
        if item.get("height_m") is not None:
            new["height_m"] = _number(item["height_m"], 0.05, 3.0, "the height")
    elif key == "light_points":
        new = {"at": c.pt(item.get("at"), "the light"),
               "kind": _word(item.get("kind", "ceiling_light"), "the light kind", LIGHTS)}  # fmt: skip
        for f in ("room", "serves"):
            if item.get(f):
                new[f] = _word(item[f], f)
        if item.get("height_m") is not None:
            new["height_m"] = _number(item["height_m"], 0.3, 4.5, "the height")
    new["id"] = _new_id(rd, key, item.get("id"))
    new["added_by"] = "answer"
    rd.setdefault(key, []).append(new)
    return f"added {new['id']}"


def apply_effects(rd: dict, effects: Any, answer: Any = None, ppm: float = 100.0) -> tuple[list[dict], list[dict]]:
    """apply a list of edits to the reading (mutated), each checked: (the edits applied, [{effect, reason}] rejected).
    `answer` (metres) goes in place of "$answer"."""
    if isinstance(effects, dict):
        effects = [effects]
    if not isinstance(effects, list):
        return [], [{"effect": effects, "reason": "the effect must be a list of edits"}]
    ctx = _Ctx(rd, ppm)
    applied, rejected = [], []
    for e in effects:
        e2 = _subst(e, answer, ppm)
        try:
            _apply_one(rd, e2, ctx)
            applied.append(e2)
        except (Rejected, KeyError, TypeError, ValueError) as err:
            rejected.append({"effect": e, "reason": str(err) if isinstance(err, Rejected) else f"malformed: {err!r}"})
    return applied, rejected


def _answer_one(rd: dict, q: dict, answer: Any, ppm: float) -> dict:
    """apply one answer to one question (an internal question: `options`, `kind`, `_effects`, `_number`, `_range`);
    the x_answers record."""
    how, v = resolve(q, answer)
    d = q.get("_default_number", q.get("default"))
    if how == "number" and q.get("source") == "default" and isinstance(d, int | float) and abs(float(v) - d) < 1e-6:
        # the number the question showed as the model's assumption: an owner keeping it has not measured it, so it
        # stays a default (it still follows other answers, a lowered ceiling the ceiling)
        how = "default"
    shown = answer.get("text", answer) if isinstance(answer, dict) and "text" in answer else answer
    rec: dict[str, Any] = {"id": q["id"], "text": q.get("text", ""), "answer": shown, "applied": False}
    applied: list[dict] = []
    rejected: list[dict] = []
    if how == "option":
        applied, rejected = apply_effects(rd, (q.get("_effects") or {}).get(v) or [], None, ppm)
        rec["applied"] = not rejected
        rec["option"] = v
    elif how == "number":
        if q.get("_number") is None:
            rec["note"] = "this number question changes nothing by itself: the host agent edits plan.json"
        else:
            applied, rejected = apply_effects(rd, q["_number"], v, ppm)
            rec["applied"] = bool(applied) and not rejected
        rec["number"] = v
    elif how == "structured":
        held: list[dict] = []
        if isinstance(answer, dict) and ("text" in answer or is_note(q)):
            v, held, guard_rej = guard(rd, q, v, ppm)
            rejected += guard_rej
        applied, rej = apply_effects(rd, v, None, ppm)
        rejected += rej
        rec["applied"] = bool(applied)
        if held:
            rec["held"] = held
        if isinstance(answer, dict) and answer.get("note"):
            rec["note"] = str(answer["note"])
        if not applied and not rejected:
            rec["note"] = rec.get("note") or "the answer changes nothing in the plan"
    elif how == "default":
        rec["applied"] = True
        rec["note"] = "the default stands (it follows the other answers)"
    else:
        rec["note"] = (
            "free text: not applied by code (the host agent edits plan.json, or interpret turns it into edits)"
        )
    if applied:
        rec["effects"] = applied
    if rejected:
        rec["rejected"] = rejected
    return rec


# ---- free text never silently removes or moves structure -----------------------------------------------------------
GUARDED = {"walls", "doors", "windows", "railings", "columns", "beams", "shafts"}
BIG_MOVE = 0.5  # m: a free-text edit that moves or resizes a structural element more than this is asked first
NOTE_REACH = 0.6  # m: how far the place a note points at may lie from the element it would change


def is_note(q: dict) -> bool:
    return str(q.get("id")) == "notes" or str(q.get("id")).startswith("note_")


def _geom(rd: dict, key: str, i: int) -> Any:
    """an element's shape in page px (a shapely geometry), for distances."""
    from shapely.geometry import LineString, Point, box

    if key in STRUCT:
        b = rd[key][i]
        return box(min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))
    e = rd[key][i]
    if key == "rooms":
        return Polygon(e["polygon"]).buffer(0) if len(e.get("polygon") or []) >= 3 else None
    if e.get("a") is not None and e.get("b") is not None:
        return LineString([e["a"][:2], e["b"][:2]])
    if e.get("at") is not None:
        return Point(e["at"][:2]).buffer(float(e.get("width_px") or 0) / 2 or 1.0)
    if _ok_box(e.get("box")):
        b = e["box"]
        return box(min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))
    return None


def _moved(rd: dict, key: str, i: int, field: str, value: Any, ppm: float) -> float:
    """how far (m) setting this position field moves or resizes the element: its centre's move, or its length's
    change, whichever is larger."""
    try:
        if key in STRUCT:
            old, new = [float(x) for x in rd[key][i][:4]], [float(x) for x in value[:4]]
        else:
            e = rd[key][i]
            if field in ("a", "b"):
                a, b = e["a"][:2], e["b"][:2]
                old = [*a, *b]
                new = [*(value[:2] if field == "a" else a), *(value[:2] if field == "b" else b)]
            elif field == "at":
                old, new = [*e["at"][:2], *e["at"][:2]], [*value[:2], *value[:2]]
            else:
                old, new = [float(x) for x in e["box"][:4]], [float(x) for x in value[:4]]
        old, new = np.array(old, float), np.array(new, float)
    except (TypeError, ValueError, IndexError, KeyError):
        return math.inf
    c = np.linalg.norm((old[:2] + old[2:]) / 2 - (new[:2] + new[2:]) / 2)
    size = abs(np.linalg.norm(old[2:] - old[:2]) - np.linalg.norm(new[2:] - new[:2]))
    return float(max(c, size)) / ppm


def guard(rd: dict, q: dict, effects: Any, ppm: float) -> tuple[list, list[dict], list[dict]]:
    """split edits that came from free text (an owner note, a free-text answer) into those made now, those held for a
    yes (removing a wall, door, window, railing, column, beam or shaft, or moving or resizing one by more than
    `BIG_MOVE`, when the question was not about that element) and those refused (the note points elsewhere: its
    `where` lies more than `NOTE_REACH` from the element). A held edit becomes a question of its own
    (`questions.held_questions`); nothing structural goes on a note's word alone."""
    from shapely.geometry import Point

    if isinstance(effects, dict):
        effects = [effects]
    if not isinstance(effects, list):
        return effects, [], []
    about = {str(a) for a in q.get("about") or []}
    now, held, rejected = [], [], []
    for e in effects:
        if not isinstance(e, dict) or e.get("op") not in ("remove", "set"):
            now.append(e)
            continue
        eid = str(e.get("id", ""))
        loc = _locate(rd, eid)
        ri = _room_index(rd, eid) if loc is None and e["op"] == "remove" else None
        if ri is not None and eid not in about:  # a whole room is structure too
            loc = ("rooms", ri)
        if loc is None or loc[0] not in (*GUARDED, "rooms") or eid in about:
            now.append(e)
            continue
        key, i = loc
        if e["op"] == "set":
            field = str(e.get("field"))
            if field not in ("a", "b", "at", "box") or _moved(rd, key, i, field, e.get("value"), ppm) <= BIG_MOVE:
                now.append(e)
                continue
        shape = _geom(rd, key, i)
        w = e.get("where")
        try:
            pw = Point(float(w[0]), float(w[1])) if w is not None else None
        except (TypeError, ValueError, IndexError):
            pw = None
        if pw is not None and shape is not None and shape.distance(pw) > NOTE_REACH * ppm:
            d = shape.distance(pw) / ppm
            why = f"the note points at a place {d:.1f} m from {eid}: not that element"
            rejected.append({"effect": e, "reason": why})
            continue
        what = "removing" if e["op"] == "remove" else "moving or resizing"
        held.append({"effect": e, "reason": f"{what} {eid} on free text is asked first", "key": key})
    return now, held, rejected


def answer_questions(rd: dict, qs: list[dict], answers: dict[str, Any], ppm: float) -> list[dict]:
    """apply the answers to these (internal) questions on the reading (mutated); an x_answers record for each."""
    return [_answer_one(rd, q, answers[q["id"]], ppm) for q in qs if q["id"] in answers]
