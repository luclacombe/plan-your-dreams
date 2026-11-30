"""Shared test setup: a run folder made from the sample, and a fake OpenRouter so no test spends money.

Tests marked `paid` call the real API and only run with DREAMS_ALLOW_PAID=1; tests marked `live` call a real model
through a subscription CLI (no money, but the user's allowance) and only run with DREAMS_ALLOW_LIVE=1; tests marked
`blender` need Blender.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from plan_your_dreams.core import openrouter, tools
from plan_your_dreams.core.runfolder import Run, new_run

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "examples" / "sample-01"
FIXTURES = ROOT / "tests" / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    paid = os.environ.get("DREAMS_ALLOW_PAID") == "1"
    live = os.environ.get("DREAMS_ALLOW_LIVE") == "1"
    blender = tools.find_blender() is not None
    for it in items:
        if "paid" in it.keywords and not paid:
            it.add_marker(pytest.mark.skip(reason="paid: set DREAMS_ALLOW_PAID=1"))
        if "live" in it.keywords and not live:
            it.add_marker(pytest.mark.skip(reason="live: set DREAMS_ALLOW_LIVE=1"))
        if "blender" in it.keywords and not blender:
            it.add_marker(pytest.mark.skip(reason="no Blender found"))


@pytest.fixture(autouse=True)
def _openrouter_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """every role on the (faked) OpenRouter path: a test must never reach a subscription CLI by accident."""
    monkeypatch.setenv("DREAMS_EXECUTOR", "openrouter")


@pytest.fixture
def sample() -> dict[str, Any]:
    return {
        n: json.loads((SAMPLE / f"{n}.json").read_text(encoding="utf-8"))
        for n in ("plan", "site", "style", "furnish", "shots")
    }


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return new_run(tmp_path / "run", from_dir=str(SAMPLE), budget=1.0)


class FakeOpenRouter:
    """stands in for openrouter._post: answers from a queue of replies (text, or a callable of the request body),
    records every request, and reports a cost like the real API."""

    def __init__(self) -> None:
        self.replies: list[str | Callable[[dict], str] | Exception] = []
        self.requests: list[dict] = []

    def __call__(self, body: dict, timeout: float, retry_timeouts: bool, tries: int = 3) -> dict:
        self.requests.append(body)
        if not self.replies:
            raise AssertionError("FakeOpenRouter: no reply queued")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        text = r(body) if callable(r) else r
        finish = "length" if text == "<cut>" else "stop"
        return {
            "id": f"gen-{len(self.requests)}",
            "model": body["model"],
            "choices": [{"finish_reason": finish, "message": {"content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
        }

    def last_text(self) -> str:
        content = self.requests[-1]["messages"][-1]["content"]
        return next(p["text"] for p in content if p["type"] == "text")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeOpenRouter:
    f = FakeOpenRouter()
    monkeypatch.setattr(openrouter, "_post", f)
    monkeypatch.setattr(openrouter, "api_key", lambda: "test-key")
    return f
