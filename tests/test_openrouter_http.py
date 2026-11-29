"""The transport under the fake: HTTP status mapping and retries, the .env reader, and that the key stays out of files.
`urlopen` is replaced, so nothing here reaches the network; the key is a made-up value."""

from __future__ import annotations

import io
import json
import urllib.error
from typing import Any

import pytest

from plan_your_dreams.core import openrouter
from plan_your_dreams.core.runfolder import Run

FAKE_KEY = "sk-or-v1-not-a-real-key-0123456789abcdef"
OK_REPLY = {
    "id": "gen-1",
    "model": "google/gemini-4-argon",
    "choices": [{"finish_reason": "stop", "message": {"content": '{"rooms": 3}'}}],
    "usage": {"cost": 0.001},
}


class Wire:
    """stands in for urlopen: answers from a queue (a dict is a JSON reply, an int an HTTP error status)."""

    def __init__(self) -> None:
        self.replies: list[dict | int | Exception] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, req: Any, timeout: float) -> io.BytesIO:
        self.headers.append(dict(req.header_items()))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        if isinstance(r, int):
            raise urllib.error.HTTPError(req.full_url, r, "x", {}, io.BytesIO(f"provider said {r}".encode()))  # type: ignore[arg-type]
        return io.BytesIO(json.dumps(r).encode())


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    w = Wire()
    monkeypatch.setattr(openrouter.urllib.request, "urlopen", w)
    monkeypatch.setattr(openrouter, "api_key", lambda: FAKE_KEY)
    monkeypatch.setattr(openrouter.time, "sleep", lambda s: None)
    return w


@pytest.mark.parametrize(
    ("status", "error"), [(401, openrouter.AuthError), (403, openrouter.AuthError), (402, openrouter.CreditError)]
)
def test_errors_retrying_cannot_fix_are_not_retried(wire: Wire, status: int, error: type) -> None:
    wire.replies = [status]
    with pytest.raises(error):
        openrouter._post({"model": "m"}, 5, False)
    assert len(wire.headers) == 1


@pytest.mark.parametrize(("status", "error"), [(429, openrouter.RateLimited), (503, openrouter.ProviderError)])
def test_rate_limits_and_provider_errors_are_retried_then_raised(wire: Wire, status: int, error: type) -> None:
    wire.replies = [status, status, status]
    with pytest.raises(error):
        openrouter._post({"model": "m"}, 5, False)
    assert len(wire.headers) == 3
    wire.replies = [status, OK_REPLY]
    assert openrouter._post({"model": "m"}, 5, False)["id"] == "gen-1"


def test_a_timeout_is_retried_only_when_the_call_is_cheap_to_repeat(wire: Wire) -> None:
    wire.replies = [TimeoutError()]
    with pytest.raises(TimeoutError):
        openrouter._post({"model": "m"}, 5, False)
    wire.replies = [TimeoutError(), OK_REPLY]
    assert openrouter._post({"model": "m"}, 5, True)["id"] == "gen-1"


def test_an_error_object_in_a_200_reply_is_a_provider_error(wire: Wire) -> None:
    wire.replies = [{"error": {"message": "upstream failed"}}] * 3
    with pytest.raises(openrouter.ProviderError):
        openrouter._post({"model": "m"}, 5, False)


def test_the_key_is_sent_but_never_lands_in_a_run_folder(run: Run, wire: Wire) -> None:
    wire.replies = [OK_REPLY, 500, 500, 500]
    openrouter.chat(run, "plan_reader", "count the rooms")
    with pytest.raises(openrouter.ProviderError):
        openrouter.chat(run, "plan_reader", "count the rooms again")
    assert wire.headers[0]["Authorization"] == f"Bearer {FAKE_KEY}"  # it was used ...
    files = [p for p in run.dir.rglob("*") if p.is_file()]
    assert len(list(run.path("calls").glob("*.json"))) == 2 and files
    assert [p for p in files if FAKE_KEY.encode() in p.read_bytes()] == []  # ... and is in no file of the run


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("OPENROUTER_API_KEY=abc", "abc"),
        ("export OPENROUTER_API_KEY=abc", "abc"),
        ("  OPENROUTER_API_KEY=abc  # my key", "abc"),
        ("OTHER=1\nOPENROUTER_API_KEY='abc' # comment", "abc"),
        ('export OPENROUTER_API_KEY="abc"', "abc"),
        ("OPENROUTER_API_KEY=abc # trailing comment", "abc"),
        ("# OPENROUTER_API_KEY=abc", None),
        ("OPENROUTER_API_KEY=", None),
        ("", None),
    ],
)
def test_the_env_file_reader(text: str, key: str | None) -> None:
    assert openrouter.key_from_env_file(text) == key
