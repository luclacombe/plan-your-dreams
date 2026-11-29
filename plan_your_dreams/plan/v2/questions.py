"""Open questions for the user, most visible first.

Three sources: the reader's own questions (it says what it is unsure of), the plausibility checks (each held entry
and each broken rule), and the verifier's differences left after the re-reads. Each gets an impact, how visible a
wrong answer would be in the 3D model: a missing facade or a column standing in the living room before a light point.
"""

from __future__ import annotations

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


def collect(findings: list[Any], reader: list[Any], verify: list[dict], to_m: Any) -> list[dict]:
    """questions in the contract's shape (plan.schema.json `questions`), most visible first, positions in metres."""
    out: list[dict] = []

    def pos(at: Any) -> list[float] | None:
        try:
            p = to_m((float(at[0]), float(at[1])))
        except (TypeError, ValueError, IndexError):
            return None
        return [round(p[0], 3), round(p[1], 3)]

    for f in findings:
        if not f.question:
            continue
        q: dict[str, Any] = {"text": f.question, "impact": round(f.impact, 2), "source": "check", "about": f.about}
        q["at"] = pos(f.at) if f.at else None
        if f.options:
            q["options"] = f.options
        if f.proposal:
            q["proposal"] = f.proposal
        out.append(q)
    for x in reader:
        text = x.get("q") if isinstance(x, dict) else str(x)
        if not text:
            continue
        at = x.get("at") if isinstance(x, dict) else None
        out.append(
            {
                "text": str(text),
                "impact": impact_of(str(text)),
                "source": "reader",
                "about": [],
                "at": pos(at) if at else None,
            }
        )
    for d in verify:
        out.append(
            {
                "text": d["text"],
                "impact": impact_of(d["text"]),
                "source": "verify",
                "about": [],
                "at": pos(d.get("at")) if d.get("at") else None,
            }
        )
    seen: set[str] = set()
    uniq = []
    for q in sorted(out, key=lambda q: -q["impact"]):
        key = vocab.words(q["text"])[:60]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(q)
    for i, q in enumerate(uniq):
        q["id"] = f"q{i + 1}"
    return uniq
