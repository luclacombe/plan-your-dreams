"""One real call per role, a few cents in all: proves the request shapes, structured output and image decoding work
with the providers that actually serve each model. Run with DREAMS_ALLOW_PAID=1 before fanning out work, and when a
model changes."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.core import openrouter, tasks
from plan_your_dreams.core.models import ROLES
from plan_your_dreams.core.runfolder import Run

pytestmark = pytest.mark.paid
CLAY = Path(__file__).resolve().parent / "fixtures" / "passes-minimal" / "synthetic_living" / "clay.png"
ROOMS = {
    "type": "object",
    "properties": {"rooms": {"type": "integer"}, "note": {"type": "string"}},
    "required": ["rooms", "note"],
    "additionalProperties": False,
}


@pytest.mark.parametrize("role", ["plan_triage", "plan_reader", "designer"])
def test_structured_chat(run: Run, role: str) -> None:
    reply = openrouter.chat(
        run, role, "A flat has a living room, a bedroom and a bathroom. How many rooms?", schema=ROOMS, max_tokens=4000
    )
    assert openrouter.parse_json(reply.text)["rooms"] in (2, 3)
    rec = spec.load(run.path("calls", f"{reply.call_id}.json"), "call")
    assert rec["usd"] is not None and rec["served"]


def test_judge_card_with_the_real_verdict_schema(run: Run) -> None:
    (run.path("work")).mkdir(exist_ok=True)
    Image.open(CLAY).save(run.path("work", "clay.png"))
    card = {
        "id": "judge-smoke",
        "role": "judge",
        "stage": "render",
        "output": "work/verdict.json",
        "prompt": "This is a grey clay render of a living room. Judge it as if it were the painted image: "
        "is it a plausible room? Report problems, if any.",
        "inputs": [{"path": "work/clay.png", "about": "the image to judge"}],
        "output_schema": spec.output_schema("verdict"),
    }
    verdict = tasks.run_task(run, card)
    assert verdict["verdict"] in ("pass", "fail")


def test_painter_returns_an_image_of_the_right_size(run: Run) -> None:
    reply = openrouter.image(
        run,
        "painter",
        "Paint this clay render as a photoreal, bright Scandinavian living room. "
        "Keep every wall, window and object exactly where it is.",
        [CLAY],
        size=(1280, 720),
    )
    assert reply.png and reply.aspect_ok, reply.text
    assert Image.open(io.BytesIO(reply.png)).size == (1280, 720)


def test_every_role_model_is_offered() -> None:
    known = openrouter.model_ids()
    assert {r.model for r in ROLES.values()} <= known
