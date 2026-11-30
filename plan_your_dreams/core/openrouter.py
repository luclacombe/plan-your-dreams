"""The one gateway to models: OpenRouter's chat completions endpoint, for text, vision and image output.

Every call:
1. reserves its estimated cost against the run budget (BudgetExceeded before spending, not after);
2. is written to calls/<id>.json with the full request text, input hashes, raw reply, served model, generation id,
   parameters, usage, real cost and latency, so any verdict can be traced to exactly what produced it;
3. settles the real cost in ledger.jsonl.

The key comes from OPENROUTER_API_KEY or ~/.config/plan-your-dreams/.env and is never written anywhere.
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.core.models import Role
from plan_your_dreams.core.models import role as get_role
from plan_your_dreams.core.runfolder import Run, now, sha256_bytes, write_json

API = "https://openrouter.ai/api/v1"
CONFIG_ENV = Path.home() / ".config" / "plan-your-dreams" / ".env"


# ---- errors --------------------------------------------------------------------------------------------------------
class OpenRouterError(RuntimeError):
    pass


class MissingKey(OpenRouterError):
    pass


class AuthError(OpenRouterError):
    pass


class CreditError(OpenRouterError):
    pass


class RateLimited(OpenRouterError):
    pass


class ProviderError(OpenRouterError):
    pass


class BadReply(OpenRouterError):
    """the model answered, but not usably (cut off, no JSON, no image). Worth retrying with feedback."""


# ---- transport -----------------------------------------------------------------------------------------------------
def key_from_env_file(text: str) -> str | None:
    """the OPENROUTER_API_KEY line of a .env file: `KEY=v`, `export KEY=v`, quoted, with a trailing `# comment`."""
    for line in text.splitlines():
        line = line.strip().removeprefix("export ").lstrip()
        if line.startswith("OPENROUTER_API_KEY="):
            raw = line.split("=", 1)[1].strip()
            if raw[:1] in ("'", '"'):
                return raw[1:].split(raw[0], 1)[0] or None
            return re.split(r"\s+#", raw)[0].strip() or None
    return None


def api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    if CONFIG_ENV.exists() and (k := key_from_env_file(CONFIG_ENV.read_text(encoding="utf-8"))):
        return k
    raise MissingKey(f"no OpenRouter key: set OPENROUTER_API_KEY or put OPENROUTER_API_KEY=... in {CONFIG_ENV}")


def _http(method: str, path: str, body: dict | None, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
            "X-Title": "plan-your-dreams",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:500]
        err = {401: AuthError, 403: AuthError, 402: CreditError, 429: RateLimited}.get(e.code, ProviderError)
        raise err(f"OpenRouter {e.code}: {msg}") from e
    if isinstance(d, dict) and d.get("error"):
        raise ProviderError(f"OpenRouter error: {json.dumps(d['error'])[:500]}")
    return d


def _post(body: dict, timeout: float, retry_timeouts: bool, tries: int = 3) -> dict:
    """POST a completion. Rate limits and provider errors are retried; a timeout is retried only when the call
    is cheap to repeat (a timed-out call may still be billed)."""
    for i in range(tries):
        try:
            return _http("POST", "/chat/completions", body, timeout)
        except (RateLimited, ProviderError):
            if i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if not retry_timeouts or i == tries - 1:
                raise
        time.sleep(4 * (i + 1))
    raise AssertionError("unreachable")


def key_info() -> dict:
    """GET /key: usage and limit of the current key (free)."""
    return _http("GET", "/key", None, 30)["data"]


def model_ids() -> set[str]:
    """GET /models: the ids OpenRouter offers right now (free), so doctor can catch a retired model."""
    return {m["id"] for m in _http("GET", "/models", None, 30)["data"]}


# ---- inputs and records --------------------------------------------------------------------------------------------
def image_size(p: Path) -> dict:
    """{"size": [w, h]} of an image file as sent (what the model was shown, before any resize of its own), or {}."""
    try:
        from PIL import Image

        with Image.open(p) as im:
            return {"size": [int(im.width), int(im.height)]}
    except (OSError, ValueError):
        return {}


def _image_part(item: str | Path) -> tuple[dict, dict]:
    """(message part, input record) for an image path or URL."""
    s = str(item)
    if s.startswith(("data:", "http")):
        return {"type": "image_url", "image_url": {"url": s}}, {"path": s[:60], "sha256": sha256_bytes(s.encode())}
    p = Path(item)
    data = p.read_bytes()
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    url = f"data:{mime};base64," + base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": url}}, {
        "path": p.as_posix(),
        "sha256": sha256_bytes(data),
        **image_size(p),
    }


def _record_path(run: Run, call_id: str) -> Path:
    return run.path("calls", f"{call_id}.json")


@dataclass
class ChatReply:
    text: str
    finish_reason: str | None
    usd: float | None
    call_id: str
    served: str | None


@dataclass
class ImageReply:
    png: bytes | None  # the image as PNG, resized to the requested size when the aspect matches
    raw_size: tuple[int, int] | None
    aspect_ok: bool
    text: str
    usd: float | None
    call_id: str
    served: str | None


def _call(
    run: Run,
    r: Role,
    kind: str,
    text: str,
    images: list[str | Path],
    body: dict,
    *,
    stage: str,
    ref: str,
    attempt: int,
    system: str | None,
    timeout: float,
    retry_timeouts: bool,
    fallback: str | None = None,
) -> tuple[dict | None, dict]:
    """reserve, post, record, settle. Returns (response or None on error, record)."""
    call_id = f"{dt_compact()}-{stage or 'x'}-{uuid.uuid4().hex[:6]}"
    rec: dict[str, Any] = {
        "schema": spec.tag("call"),
        "id": call_id,
        "ts": now(),
        "role": r.name,
        "stage": stage,
        "ref": ref,
        "kind": kind,
        "model": r.model,
        "served": None,
        "generation": None,
        "params": {k: v for k, v in body.items() if k not in ("messages", "model")},
        "prompt_sha256": sha256_bytes(text.encode()),
        "system_sha256": sha256_bytes(system.encode()) if system else None,
        "inputs": [],
        "request_text": text,
        "reply_text": None,
        "reply_image": None,
        "finish_reason": None,
        "usage": {},
        "usd": None,
        "usd_estimate": r.usd_estimate,
        "executor": "openrouter",
        "billing": "api",
        "fallback": fallback,
        "latency_s": 0.0,
        "attempt": attempt,
        "error": None,
    }
    parts = []
    for im in images:
        part, irec = _image_part(im)
        if not str(im).startswith(("data:", "http")):
            irec["path"] = run.rel(im)
        parts.append(part)
        rec["inputs"].append(irec)
    text_part = {"type": "text", "text": text}
    content = [text_part, *parts] if kind == "image" else [*parts, text_part]  # image models: instruction first
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    body = {"model": r.model, "messages": msgs, "usage": {"include": True}, **body}
    run.reserve(r.usd_estimate)
    t0 = time.time()
    d = None
    try:
        d = _post(body, timeout, retry_timeouts)
        choice = d["choices"][0]
        u = d.get("usage") or {}
        rec.update(
            served=d.get("model"),
            generation=d.get("id"),
            usage=u,
            usd=u.get("cost"),
            finish_reason=choice.get("finish_reason"),
            reply_text=choice["message"].get("content") or "",
        )
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:1000]
        if isinstance(e, OpenRouterError):  # refused with an HTTP error: not billed. A timeout keeps the estimate.
            rec["usd"] = 0.0
        raise
    finally:
        rec["latency_s"] = round(time.time() - t0, 2)
        write_json(_record_path(run, call_id), rec)
        run.settle(
            r.usd_estimate,
            {
                "call": call_id,
                "stage": stage,
                "role": r.name,
                "model": r.model,
                "usd": rec["usd"],
                "usd_estimate": r.usd_estimate,
                "executor": "openrouter",
                "billing": "api",
            },
        )
    return d, rec


def dt_compact() -> str:
    return now().replace("-", "").replace(":", "").replace("+0000", "Z")[:16]


def _strict_ok(schema: dict) -> bool:
    """can the schema be sent with strict: true? Strict mode needs every object closed with every property
    required, all the way down (anyOf branches and array items included) and no $ref left to resolve."""
    if "$ref" in schema:
        return False
    if any(not all(_strict_ok(b) for b in schema.get(k, [])) for k in ("anyOf", "oneOf", "allOf")):
        return False
    types = schema.get("type")
    types = types if isinstance(types, list) else [types]
    if "object" in types:
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is not False or set(schema.get("required", [])) != set(props):
            return False
        if not all(_strict_ok(p) for p in props.values()):
            return False
    return "array" not in types or _strict_ok(schema.get("items", {}))


# ---- public API ----------------------------------------------------------------------------------------------------
def chat(
    run: Run,
    role: str | Role,
    text: str,
    images: list[str | Path] = (),
    *,
    system: str | None = None,
    schema: dict | None = None,
    stage: str = "",
    ref: str = "",
    attempt: int = 1,
    max_tokens: int = 8000,
    timeout: float = 600,
    fallback: str | None = None,
) -> ChatReply:
    """one text reply. With schema, asks for structured output (falls back to the prompt when the model's
    providers do not support it). A reply cut off by the token limit raises BadReply."""
    r = get_role(role) if isinstance(role, str) else role
    body: dict[str, Any] = {"max_tokens": max_tokens}
    if r.temperature is not None:
        body["temperature"] = r.temperature
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": _strict_ok(schema), "schema": schema},
        }
        body["provider"] = {"require_parameters": True}
    try:
        _, rec = _call(
            run,
            r,
            "chat",
            text,
            list(images),
            body,
            stage=stage,
            ref=ref,
            attempt=attempt,
            system=system,
            timeout=timeout,
            retry_timeouts=True,
            fallback=fallback,
        )
    except ProviderError as e:
        if schema is None or ("response_format" not in str(e) and "parameters" not in str(e)):
            raise
        body.pop("response_format")
        body.pop("provider")
        _, rec = _call(
            run,
            r,
            "chat",
            text,
            list(images),
            body,
            stage=stage,
            ref=ref,
            attempt=attempt,
            system=system,
            timeout=timeout,
            retry_timeouts=True,
            fallback=fallback,
        )
    if rec["finish_reason"] == "length":
        raise BadReply(f"reply cut off at {max_tokens} tokens (call {rec['id']}): answer more briefly")
    return ChatReply(rec["reply_text"] or "", rec["finish_reason"], rec["usd"], rec["id"], rec["served"])


def image(
    run: Run,
    role: str | Role,
    text: str,
    images: list[str | Path] = (),
    *,
    size: tuple[int, int],
    stage: str = "",
    ref: str = "",
    attempt: int = 1,
    timeout: float = 600,
) -> ImageReply:
    """one generated or edited image. Never retried on timeout (it may have been billed)."""
    r = get_role(role) if isinstance(role, str) else role
    w, h = size
    body: dict[str, Any] = {"modalities": ["image", "text"], "image_config": {"aspect_ratio": _aspect_name(w, h)}}
    if r.temperature is not None:
        body["temperature"] = r.temperature
    d, rec = _call(
        run,
        r,
        "image",
        text,
        list(images),
        body,
        stage=stage,
        ref=ref,
        attempt=attempt,
        system=None,
        timeout=timeout,
        retry_timeouts=False,
    )
    msg = d["choices"][0]["message"]
    imgs = msg.get("images") or []
    png, raw, ok = None, None, False
    if imgs:
        raw_bytes = base64.b64decode(re.sub(r"^data:[^,]+,", "", imgs[0]["image_url"]["url"]))
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        raw = im.size
        ok = abs(im.size[0] / im.size[1] - w / h) <= 0.02 * (w / h)
        if ok and im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        png = buf.getvalue()
        rec["reply_image"] = {"sha256": sha256_bytes(png), "size": list(raw)}
        write_json(_record_path(run, rec["id"]), rec)
    return ImageReply(png, raw, ok, msg.get("content") or "", rec["usd"], rec["id"], rec["served"])


def _aspect_name(w: int, h: int) -> str:
    known = {"16:9": 16 / 9, "4:3": 4 / 3, "3:2": 3 / 2, "1:1": 1.0, "2:3": 2 / 3, "3:4": 3 / 4, "9:16": 9 / 16}
    return min(known, key=lambda k: abs(known[k] - w / h))


def parse_json(text: str) -> Any:
    """the JSON answer in a reply: the whole text if it is JSON, else the last complete top-level object.
    Never an object nested inside a cut-off one."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    dec, found, depth, in_str, esc = json.JSONDecoder(), None, 0, False, False
    starts: list[int] = []
    for i, ch in enumerate(t):  # top-level '{' positions only
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                starts.append(i)
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
    for s in reversed(starts):
        try:
            found, _ = dec.raw_decode(t, s)
            break
        except json.JSONDecodeError:
            continue
    if found is None:
        raise BadReply("no complete JSON object in the reply")
    return found
