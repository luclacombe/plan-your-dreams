"""The judge: a task card (role `judge`) that compares a paint with the clay render and the shot's checklist.

The prompt is fixed text, so its sha256 identifies it in call records, results and the calibration registry; what
changes per shot (the checklist) goes in as a text input. The check makes the judge name only checklist items, so
the loop can act on its answer (leave out a barely visible item, waive a deliberate absence).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import executors
from plan_your_dreams.core.models import calibration
from plan_your_dreams.core.models import role as get_role
from plan_your_dreams.core.runfolder import sha256_bytes

PROMPT = (Path(__file__).parent / "prompts" / "judge.md").read_text(encoding="utf-8")

FIXABLE = {"added", "missing", "changed", "moved", "resized", "duplicated"}


def prompt_sha256() -> str:
    return sha256_bytes(PROMPT.encode())


def stamp() -> dict[str, Any]:
    """the judge as result.json records it: model, prompt hash and the trusted calibration entry, or null."""
    r = get_role("judge")
    sha = prompt_sha256()
    ex = executors.resolve(r)
    entry = None if r.overridden else calibration("judge", r.model, sha, ex)
    return {"model": r.model, "prompt_sha256": sha, "calibration": entry["id"] if entry else None}


def card(
    card_id: str,
    clay: str | Path,
    paint: str | Path,
    checklist: str | Path,
    output: str,
    labels: set[str],
    faint: set[str],
    stage: str = "render",
) -> dict[str, Any]:
    """one judge task card. Paths are run-relative (absolute paths work too, e.g. an eval dataset)."""
    return {
        "id": card_id,
        "role": "judge",
        "stage": stage,
        "prompt": PROMPT,
        "inputs": [
            {"path": str(clay), "about": "image 1: the 3D render"},
            {"path": str(paint), "about": "image 2: the painted photo"},
            {"path": str(checklist), "about": "checklist"},
        ],
        "output_schema": spec.output_schema("verdict"),
        "output": output,
        "x_labels": sorted(labels),
        "x_faint": sorted(faint),
    }


def _norm(s: str) -> str:
    return re.sub(r"[\s\[\]]+", " ", s).strip().lower()


def check(c: dict[str, Any], answer: dict[str, Any]) -> list[str]:
    """every problem names a checklist label or none; every faint item reported is a barely visible one."""
    labels = {_norm(x) for x in c.get("x_labels", [])}
    faint = {_norm(x) for x in c.get("x_faint", [])}
    errs = []
    for i, p in enumerate(answer.get("problems", [])):
        item = _norm(p.get("item", ""))
        if item and item not in labels:
            errs.append(
                f'problems/{i}/item "{p["item"]}" is not a checklist label; use one of the labels in brackets or ""'
            )
    for x in answer.get("faint_items_wrong", []):
        if _norm(x) not in faint:
            errs.append(f'faint_items_wrong "{x}" is not marked BARELY VISIBLE in the checklist')
    return errs


def majors(
    verdict: dict[str, Any] | None, left_out: list[str], faint: set[str] | list[str] = ()
) -> list[dict[str, Any]]:
    """major problems that count: a 'missing' barely visible item, or one the prompt left out, is waived (its
    absence is expected)."""
    if not verdict:
        return []
    waived = {_norm(x) for x in [*left_out, *faint]}
    return [
        p
        for p in verdict.get("problems", [])
        if p["severity"] == "major" and not (p["type"] == "missing" and _norm(p.get("item", "")) in waived)
    ]


def classify(framing_ok: bool, verdict: dict[str, Any] | None, left_out: list[str], faint: set[str] | list[str]) -> str:
    """pass | small (up to two fixable object majors) | big."""
    if not framing_ok or verdict is None:
        return "big"
    m = majors(verdict, left_out, faint)
    if not m:
        return "pass"
    if len(m) <= 2 and all(p["part"] == "object" and p["type"] in FIXABLE for p in m):
        return "small"
    return "big"


def inline(verdict: dict[str, Any]) -> dict[str, Any]:
    """the verdict as result.json carries it (no schema tag)."""
    return {k: v for k, v in verdict.items() if k != "schema"}
