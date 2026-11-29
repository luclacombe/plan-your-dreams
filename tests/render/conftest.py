"""Render tests: a run folder from the sample with the synthetic shot's passes (tests/fixtures/passes-minimal), and a
fake painter that returns images, so the loop runs end to end without spending money."""

from __future__ import annotations

import base64
import io
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from plan_your_dreams.core import openrouter
from plan_your_dreams.core.runfolder import Run, new_run, read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "examples" / "sample-01"
PASSES = ROOT / "tests" / "fixtures" / "passes-minimal" / "synthetic_living"
SHOT = "synthetic_living"
TALL_UNIT = {
    "id": "kitchen_tall",
    "kind": "tall_unit",
    "room": "living",
    "box": {"at": [5.5, 0.4], "size": [0.6, 0.62, 2.3], "facing": 90},
    "desc": "a tall unit with a fridge and an oven",
    "parts": {"fridge": "an integrated fridge behind a full-height front", "oven": "a built-in oven at eye height"},
}


def make_run(tmp: Path, budget: float | None = 1.0) -> Run:
    run = new_run(tmp / "run", from_dir=str(SAMPLE), budget=budget)
    plan = read_json(run.path("plan.json"))
    plan.setdefault("fixtures", []).append(TALL_UNIT)
    write_json(run.path("plan.json"), plan)
    shots = read_json(run.path("shots.json"))
    shots["shots"] = [{"id": SHOT, "room": "living", "at": [3.0, 2.4], "heading": -90, "lens": 18}]
    write_json(run.path("shots.json"), shots)
    shutil.copytree(PASSES, run.path("passes", SHOT))
    return run


@pytest.fixture
def frun(tmp_path: Path) -> Run:
    return make_run(tmp_path)


def png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class FakeModels:
    """stands in for openrouter._post. Image requests get the clay render back (a perfectly framed 'paint'), or a
    zoomed-out one when asked; judge requests get the next verdict from a queue (a dict, or a callable of the
    request body)."""

    def __init__(self, clay: Path):
        self.clay = Image.open(clay).convert("RGB")
        self.verdicts: list[dict[str, Any] | Callable[[dict], dict[str, Any]] | Exception] = []
        self.paints: list[str | Exception] = []  # "ok" (default), "zoomed", "none" (no image), or an error to raise
        self.paint_cost = 0.04
        self.requests: list[dict] = []

    def __call__(self, body: dict, timeout: float, retry_timeouts: bool, tries: int = 3) -> dict:
        self.requests.append(body)
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.002}
        if "modalities" in body:
            kind = self.paints.pop(0) if self.paints else "ok"
            if isinstance(kind, Exception):
                raise kind
            msg: dict[str, Any] = {"content": ""}
            if kind != "none":
                img = self.clay
                if kind == "zoomed":
                    w, h = img.size
                    small = img.resize((int(w * 0.85), int(h * 0.85)))
                    img = Image.new("RGB", (w, h), (90, 90, 90))
                    img.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
                msg["images"] = [{"image_url": {"url": png_b64(img)}}]
            return {
                "id": "gen-img",
                "model": body["model"],
                "choices": [{"finish_reason": "stop", "message": msg}],
                "usage": {**usage, "cost": self.paint_cost},
            }
        if not self.verdicts:
            raise AssertionError("FakeModels: no verdict queued")
        v = self.verdicts.pop(0)
        if isinstance(v, Exception):
            raise v
        v = v(body) if callable(v) else v
        return {
            "id": "gen-j",
            "model": body["model"],
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(v)}}],
            "usage": usage,
        }

    def n_paints(self) -> int:
        return sum("modalities" in r for r in self.requests)

    def n_judge(self) -> int:
        return sum("modalities" not in r for r in self.requests)


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> FakeModels:
    f = FakeModels(PASSES / "clay.png")
    monkeypatch.setattr(openrouter, "_post", f)
    monkeypatch.setattr(openrouter, "api_key", lambda: "test-key")
    return f


def verdict(*problems: tuple[str, str, str, str], faint: tuple[str, ...] = (), score: int = 8) -> dict[str, Any]:
    """problems as (severity, part, type, item)."""
    ps = [{"severity": s, "part": p, "type": t, "item": i, "text": f"{t} {i or p}"} for s, p, t, i in problems]
    return {
        "verdict": "fail" if any(p["severity"] == "major" for p in ps) else "pass",
        "score": score,
        "problems": ps,
        "faint_items_wrong": list(faint),
    }
