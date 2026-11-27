"""Minimal OpenRouter client: chat (text + images in, text out) and image (text + images in, image out).

Key: env OPENROUTER_API_KEY, else OPENROUTER_API_KEY=... in ~/.config/plan-your-dreams/.env.
Every call is charged to a ledger (a Run or a Ledger) with the real cost OpenRouter reports, and a budget is checked
before the call when a Run with budget_usd is given.
"""
import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://openrouter.ai/api/v1/chat/completions"
CONFIG_ENV = Path.home() / ".config" / "plan-your-dreams" / ".env"


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    if CONFIG_ENV.exists():
        for line in CONFIG_ENV.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError(f"OPENROUTER_API_KEY not set (env or {CONFIG_ENV})")


def data_url(path):
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def _post(body, timeout, tries=3):
    req = urllib.request.Request(API, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < tries - 1:
                time.sleep(5 * (i + 1))
                continue
            raise RuntimeError(f"OpenRouter {e.code}: {e.read().decode(errors='replace')[:500]}") from e
        except (urllib.error.URLError, TimeoutError):
            if i < tries - 1:
                time.sleep(5 * (i + 1))
                continue
            raise


def _charge(ledger, rec):
    if ledger is not None:
        ledger.charge(rec) if hasattr(ledger, "charge") else ledger.add(rec)


def _check(ledger):
    if ledger is not None and hasattr(ledger, "check_budget"):
        ledger.check_budget()


def chat(model, text, images=(), system=None, max_tokens=8000, json_schema=None, reasoning=None, ledger=None,
         stage="", note="", timeout=600):
    """-> (reply text, usd, usage). images: file paths or data/https URLs. json_schema asks for structured output."""
    _check(ledger)
    content = [{"type": "image_url", "image_url": {"url": i if str(i).startswith(("data:", "http")) else data_url(i)}}
               for i in images] + [{"type": "text", "text": text}]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "usage": {"include": True}}
    if json_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "strict": False,
                                                                          "schema": json_schema}}
    if reasoning is not None:
        body["reasoning"] = reasoning
    t0 = time.time()
    d = _post(body, timeout)
    u = d.get("usage") or {}
    usd = u.get("cost") or 0.0
    _charge(ledger, {"stage": stage, "kind": "chat", "model": model, "usd": usd, "s": round(time.time() - t0, 1),
                     "note": note})
    return d["choices"][0]["message"].get("content") or "", usd, u


def image(model, text, images=(), aspect="16:9", ledger=None, stage="", note="", timeout=600):
    """-> (png bytes or None, usd, reply text). One image-model call: prompt plus input images."""
    _check(ledger)
    content = [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": i if str(i).startswith(("data:", "http")) else data_url(i)}}
        for i in images]
    body = {"model": model, "messages": [{"role": "user", "content": content}], "modalities": ["image", "text"],
            "image_config": {"aspect_ratio": aspect}, "usage": {"include": True}}
    t0 = time.time()
    d = _post(body, timeout)
    m = d["choices"][0]["message"]
    usd = (d.get("usage") or {}).get("cost") or 0.0
    imgs = m.get("images") or []
    png = base64.b64decode(re.sub(r"^data:[^,]+,", "", imgs[0]["image_url"]["url"])) if imgs else None
    _charge(ledger, {"stage": stage, "kind": "image", "model": model, "usd": usd, "s": round(time.time() - t0, 1),
                     "note": note, "ok": png is not None})
    return png, usd, m.get("content") or ""


def parse_json(text):
    """the last complete JSON object in a reply (replies may carry reasoning or fences around it)."""
    t = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M)
    dec, found, i = json.JSONDecoder(), None, 0
    while (i := t.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(t, i)
            found, i = obj, end
        except json.JSONDecodeError:
            i += 1
    if found is None:
        raise ValueError("no JSON object in reply")
    return found
