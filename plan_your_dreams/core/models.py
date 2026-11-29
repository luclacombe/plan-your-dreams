"""Model roles: which model does what, whether it is measured, and whether the host agent may stand in for it.

How a role's calls reach its model (OpenRouter, or a subscription CLI) is the executor, `core/executors.py`.

A role is measured when an eval decides its model (plan reading, judge calibration, end-to-end). Measured roles
always run through OpenRouter with the pinned model, so their numbers stay true; the host agent may only answer
unmeasured roles. Override a model with DREAMS_MODEL_<ROLE> (e.g. DREAMS_MODEL_JUDGE): an override is reported as
such and a result made with it counts as uncalibrated.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Role:
    name: str
    model: str
    measured_by: str | None  # eval that decides this role's model; None = not measured
    host_allowed: bool  # may the host agent answer this role's task cards
    temperature: float | None  # None = provider default (Anthropic models on OpenRouter take no temperature)
    usd_estimate: float  # per call, reserved against the run budget before an OpenRouter call
    overridden: bool = False
    effort: str | None = None  # reasoning effort for executors that take one (claude CLI --effort)


ROLES: dict[str, Role] = {
    r.name: r
    for r in (
        Role("plan_triage", "anthropic/claude-haiku-5.5", "plan-reading", False, None, 0.01),
        Role("plan_text", "google/gemini-4-argon", "plan-reading", False, 0.0, 0.03),  # reader v1: text, symbols
        Role("plan_reader", "anthropic/claude-opus-5.5", "plan-real", False, None, 0.35),  # reader v2: the plan
        Role("plan_verifier", "google/gemini-4-argon", "plan-real", False, 0.0, 0.08),  # reader v2: redraw check
        Role("designer", "anthropic/claude-sonnet-5.5", None, True, None, 0.04),
        Role("judge", "google/gemini-4-argon", "judge-calibration", False, 0.0, 0.015),
        Role("painter", "google/gemini-nano-banana-2.1", "end-to-end", False, None, 0.06),
    )
}


# a role's former name, kept in card hashes so answers made by the same model and prompt stay valid after a rename
HASH_NAME = {"plan_text": "plan_reader"}


def role(name: str) -> Role:
    r = ROLES[name]
    env = os.environ.get(f"DREAMS_MODEL_{name.upper()}")
    return replace(r, model=env, overridden=True) if env and env != r.model else r


CALIBRATION = Path(__file__).resolve().parent.parent / "calibration.json"


def calibration(role_name: str, model: str, prompt_sha256: str, executor: str = "openrouter") -> dict | None:
    """the trusted calibration entry for this role, model, prompt and executor, or None (= uncalibrated)."""
    entries = json.loads(CALIBRATION.read_text(encoding="utf-8"))["entries"]
    return next(
        (
            e
            for e in entries
            if e["role"] == role_name
            and e["model"] == model
            and e["prompt_sha256"] == prompt_sha256
            and e.get("executor", "openrouter") == executor
            and e.get("trusted")
        ),
        None,
    )
