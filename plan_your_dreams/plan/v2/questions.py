"""Open questions for the user, most visible first.

Three sources: the reader's own questions (it says what it is unsure of), the plausibility checks (each held entry
and each broken rule), and the verifier's differences left after the re-reads. Each gets an impact, how visible a
wrong answer would be in the 3D model: a missing facade or a column standing in the living room before a light point.
"""

from __future__ import annotations

import hashlib
from typing import Any

from plan_your_dreams.plan import vocab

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


def collect(
    findings: list[Any], reader: list[Any], verify: list[dict], to_m: Any, answered: set[str] | None = None
) -> list[dict]:
    """questions in the contract's shape (plan.schema.json `questions`), most visible first, positions in metres.
    `answered` ids are left out (their answers are applied)."""
    out: list[dict] = []
    answered = answered or set()

    def pos(at: Any) -> list[float] | None:
        try:
            p = to_m((float(at[0]), float(at[1])))
        except (TypeError, ValueError, IndexError):
            return None
        return [round(p[0], 3), round(p[1], 3)]

    for f in findings:
        if not f.question:
            continue
        q: dict[str, Any] = {
            "id": finding_id(f),
            "text": f.question,
            "impact": round(f.impact, 2),
            "source": "check",
            "about": f.about,
        }
        q["at"] = pos(f.at) if f.at else None
        if f.options:
            q["options"] = f.options
        if f.proposal:
            q["proposal"] = f.proposal
        if f.default is not None:
            q["default"] = f.default
        elif f.proposal:
            q["default"] = "no"  # a held entry stays out until someone confirms it
        out.append(q)
    scale_asked = "scale" in answered or any(q["id"] == "scale" for q in out)
    for x in reader:
        text = x.get("q") if isinstance(x, dict) else str(x)
        if not text or (scale_asked and "scale" in vocab.words(str(text)).split("_")):
            continue  # the scale has its own question (with the model's estimate as the default)
        at = x.get("at") if isinstance(x, dict) else None
        out.append(
            {
                "id": qid("reader", vocab.words(str(text))[:60], at),
                "text": str(text),
                "impact": impact_of(str(text)),
                "source": "reader",
                "about": [],
                "at": pos(at) if at else None,
            }
        )
    for d in verify:
        q = {
            "id": qid("verify", vocab.words(d["text"])[:40], d.get("at")),
            "text": d["text"],
            "impact": impact_of(d["text"]),
            "source": "verify",
            "about": [],
            "at": pos(d.get("at")) if d.get("at") else None,
        }
        if d.get("proposal"):
            q["proposal"] = d["proposal"]
            q["options"] = d.get("options") or ["remove it", "keep it"]
            q["default"] = "keep it"  # verify proposes; what the reader saw stays until someone says otherwise
        out.append(q)
    seen: set[str] = set()
    uniq = []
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
