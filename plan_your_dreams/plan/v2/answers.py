"""The confirm step's answers, applied by code (docs/specs/01-plan-reading.md, "Confirm").

The user answers the plan's open questions in chat; the host agent writes them to `plan_answers.json` in the run
folder, keyed by question id: `{"answers": {"q1a2b3c": "yes", "scale": 0.93, "heating": "underfloor"}}`. The plan
stage reads that file as an input, so changing it reruns the stage (the model cards are cached, so a rerun is free)
and the checks run again on the answered reading. Question ids are stable across reruns (`questions.qid`).

What code applies:
- a held entry (a question with a `proposal` {list, item}): "yes" builds it, anything else leaves it out;
- a proposed removal from verify (`proposal.action` "remove"): "remove it" (or "yes") removes it, else it stays;
- a question with `options`: the chosen option (thin wall: "a wall" builds it; a wide door: its kind; the front door:
  "no" makes it an ordinary door; a thin room: "a room" keeps it; heating: the system);
- `scale`: the true length in metres of the measure the question names (the front door's width, or a wall), or
  {"room": <id>, "area_m2": <printed area>} (a NaN, an infinity, zero or a negative length or area is a ValueError);
- anything else is recorded as answered and left to the host agent, which edits plan.json by hand.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon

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


def after_checks(findings: list[Any], answers: dict[str, Any], fid: Any) -> list[dict]:
    """apply answers to what the checks held or asked (mutates the reading entries the findings point at)."""
    records = []
    for f in findings:
        q = fid(f)
        if not f.question or q not in answers or f.rule in ("scale", "heating"):
            continue
        a = _text(answers[q])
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
            if a in YES:
                e.pop("held", None)
                e["confirmed"] = True
        else:
            applied = False  # free text: the host agent edits plan.json
        records.append({"id": q, "text": f.question, "answer": answers[q], "applied": applied})
    return records


def heating(answer: Any) -> str | None:
    a = _text(answer)
    return next((v for k, v in HEATING.items() if a.startswith(k)), "mixed" if "mixed" in a else None)
