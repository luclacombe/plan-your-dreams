"""Task cards: the single way a stage asks a model for a judgement.

A card is a file (tasks/<id>.json) with a prompt, input files, an output JSON schema, a role and an output path.
`run_tasks` answers a batch of cards and returns validated results:

- Validation is schema + the stage's own `check(card, answer) -> errors`, inside one retry loop: a rejected answer goes
  back to the model together with the reasons (3 attempts), then the card fails.
- Answers are cached by a hash of everything that shapes them (prompt, input file contents, schema, role, model,
  executor), so a changed prompt or input is never answered from an old result.
- Executor: the role's model executor (OpenRouter or a subscription CLI, `core/executors.py`), or the host agent
  when the run says so and the role allows it (measured roles never go to the host). Host cards are written all at
  once and the stage stops with TaskPending; the host answers them (`dreams task show / done`) and reruns the
  stage, which picks the answers up and checks them like any other.
- Errors that retrying cannot fix (budget, key, credit) are raised at once.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import executors, openrouter
from plan_your_dreams.core.models import HASH_NAME
from plan_your_dreams.core.models import role as get_role
from plan_your_dreams.core.runfolder import Run, read_json, sha256_bytes, sha256_path, write_json

IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
Check = Callable[[dict, Any], list[str]]  # (card, answer) -> reasons to reject it


class TaskPending(Exception):
    """cards wait for the host agent: answer them, then rerun the stage."""

    waits_for_host = True  # the stage protocol records the stage as pending, not failed

    def __init__(self, cards: list[str]):
        super().__init__(f"{len(cards)} task card(s) wait for the host agent: {', '.join(cards)}")
        self.cards = cards


class TaskFailed(RuntimeError):
    pass


def _prompt_text(run: Run, card: dict) -> str:
    p = card["prompt"]
    return run.path(p[1:]).read_text(encoding="utf-8") if p.startswith("@") else p


def input_hash(run: Run, card: dict) -> str:
    r = get_role(card["role"])
    blob = {
        "prompt": _prompt_text(run, card),
        "schema": card["output_schema"],
        "role": HASH_NAME.get(r.name, r.name),
        "model": r.model,
        "inputs": [(i["path"], sha256_path(run.path(i["path"]))) for i in card.get("inputs", [])],
    }
    ex = executors.resolve(r)
    if ex != "openrouter":  # an answer is reused only from the executor it was made on (openrouter kept implicit,
        blob["executor"] = ex  # so answers cached before executors existed stay valid)
    return sha256_bytes(json.dumps(blob, sort_keys=True).encode())


def _schema_errors(obj: Any, schema: dict) -> list[str]:
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
        for e in spec.Validator(schema).iter_errors(obj)
    ]


def _errors(obj: Any, card: dict, check: Check | None) -> list[str]:
    errs = _schema_errors(obj, card["output_schema"])
    return errs or (check(card, obj) if check else [])


def _card_path(run: Run, card_id: str) -> Path:
    return run.path("tasks", f"{card_id}.json")


def _save_failed(run: Run, card: dict) -> None:
    """record a failed or rejected attempt. A good cached card (done, its answer file still there) is never
    overwritten by it: the failure goes to tasks/<id>.failed instead, so a call that cannot be answered (the executor
    changed, the CLI is down, a changed prompt the model cannot satisfy) leaves the cache as it was."""
    path = _card_path(run, card["id"])
    if path.exists():
        try:
            old = read_json(path)
        except (OSError, ValueError):
            old = {}
        if old.get("status") == "done" and run.path(old.get("output", card["output"])).exists():
            write_json(path.with_suffix(".failed"), card)
            return
    write_json(path, card)


def _prepare(run: Run, card: dict) -> dict:
    c = {
        "schema": spec.tag("task"),
        "stage": "",
        "inputs": [],
        "status": "pending",
        "attempts": 0,
        "errors": [],
        "answered_by": None,
        **card,
    }
    c["input_hash"] = input_hash(run, c)
    old = _card_path(run, c["id"])
    if old.exists():
        prev = read_json(old)
        # a host answer is only good for a role the host may answer; a measured role's cache must be the pinned model's
        host_made = (prev.get("answered_by") or {}).get("executor") == "host"
        if prev.get("input_hash") == c["input_hash"] and not (host_made and not get_role(c["role"]).host_allowed):
            c.update(
                status=prev["status"],
                attempts=prev["attempts"],
                errors=prev["errors"],
                answered_by=prev.get("answered_by"),
            )
    return spec.validate(c, "task")


def _ask(run: Run, card: dict, previous: Any, errors: list[str]) -> tuple[Any, str]:
    """one attempt; images go as files, text inputs inline. Returns (parsed answer, call id)."""
    images, texts = [], []
    for i in card["inputs"]:
        p = run.path(i["path"])
        if p.suffix.lower() in IMAGES:
            images.append(p)
        else:
            about = f" ({i['about']})" if i.get("about") else ""
            texts.append(f"--- {i['path']}{about}\n{p.read_text(encoding='utf-8')}")
    if errors:
        shown = (
            ""
            if previous is None
            else ("Your previous answer was:\n" + json.dumps(previous, ensure_ascii=False)[:6000] + "\n")
        )
        texts.append(
            shown
            + "It was rejected for these reasons:\n- "
            + "\n- ".join(errors[:10])
            + "\nAnswer again, fixing every reason."
        )
    texts.append("Answer with one JSON object that matches this JSON schema:\n" + json.dumps(card["output_schema"]))
    reply = executors.chat(
        run,
        card["role"],
        "\n\n".join([_prompt_text(run, card), *texts]),
        images,
        schema=card["output_schema"],
        stage=card["stage"],
        ref=card["id"],
        attempt=card["attempts"],
        max_tokens=card.get("max_tokens", 8000),
    )
    return openrouter.parse_json(reply.text), reply.call_id


def _answer_openrouter(
    run: Run, card: dict, check: Check | None, max_attempts: int, previous: Any = None, errors: list[str] | None = None
) -> Any:
    """ask until the answer passes schema and check; each rejected answer goes back with its reasons."""
    errors, calls = list(errors or []), []
    for _ in range(max_attempts):
        card["attempts"] += 1
        try:
            obj, call = _ask(run, card, previous, errors)
            calls.append(call)
            errors = _errors(obj, card, check)
        except openrouter.BadReply as e:  # unparseable or cut off: worth another try; any other error is raised
            obj, errors = None, [str(e)]
        if not errors:
            write_json(run.path(card["output"]), obj)
            card.update(
                status="done",
                answered_by={
                    "executor": executors.executor_of(card["role"]),
                    "model": get_role(card["role"]).model,
                    "calls": calls,
                },
            )
            write_json(_card_path(run, card["id"]), card)
            return obj
        previous = obj if obj is not None else previous
        card["errors"].extend(errors[:5])
        _save_failed(run, card)
    card["status"] = "failed"
    _save_failed(run, card)
    raise TaskFailed(f"task {card['id']} failed after {max_attempts} attempts: {card['errors'][-3:]}")


def run_tasks(
    run: Run, cards: list[dict], check: Check | None = None, max_attempts: int = 3, workers: int = 1
) -> list[Any]:
    """answer a batch of cards; returns their validated answers in order.

    Cached answers that still pass are reused. Cards for the host agent are all written first, then TaskPending
    lists them, so the host answers a whole batch per round. OpenRouter cards run on `workers` threads.
    """
    results: list[Any] = [None] * len(cards)
    pending: list[str] = []
    todo: list[tuple[int, dict, Any, list[str]]] = []
    for i, raw in enumerate(cards):
        card = _prepare(run, raw)
        out = run.path(card["output"])
        previous, errs = None, []
        if card["status"] == "done" and out.exists():
            previous = read_json(out)
            errs = _errors(previous, card, check)
            if not errs:
                results[i] = previous
                continue
            out.replace(out.with_name(f"{out.stem}.rejected{card['attempts']}{out.suffix}"))
            card.update(status="pending", errors=card["errors"] + errs[:5])
        if run.executor == "host" and get_role(card["role"]).host_allowed:
            card["status"] = "pending"
            write_json(_card_path(run, card["id"]), card)
            pending.append(card["id"])
        else:
            todo.append((i, card, previous, errs))
    if pending:
        raise TaskPending(pending)

    def one(job: tuple[int, dict, Any, list[str]]) -> None:
        i, card, previous, errs = job
        results[i] = _answer_openrouter(run, card, check, max_attempts, previous, errs)

    if workers <= 1:
        for job in todo:
            one(job)
    else:
        with ThreadPoolExecutor(workers) as pool:
            for f in [pool.submit(one, job) for job in todo]:
                f.result()  # re-raises the first failure; the others still finish and keep their answers
    return results


def run_task(run: Run, card: dict, check: Check | None = None, max_attempts: int = 3) -> Any:
    return run_tasks(run, [card], check, max_attempts)[0]


# ---- host protocol (used by `dreams task ...`) --------------------------------------------------------------------
def list_cards(run: Run) -> list[dict]:
    return [read_json(p) for p in sorted(run.path("tasks").glob("*.json")) if not p.name.endswith(".tmp")]


def done(run: Run, card_id: str) -> list[str]:
    """the host wrote the output file: validate it against the card's schema and mark the card answered.
    The stage's own checks run when the stage is rerun."""
    card = read_json(_card_path(run, card_id))
    if run.executor != "host":
        return [f"this run's executor is {run.executor}: the host does not answer its cards"]
    if not get_role(card["role"]).host_allowed:
        return [f"the {card['role']} role is measured: OpenRouter answers it with the pinned model, not the host"]
    if card["status"] != "pending":
        return [f"card {card_id} is {card['status']}, not waiting for the host"]
    out = run.path(card["output"])
    if not out.exists():
        return [f"no answer at {card['output']}"]
    errs = _schema_errors(read_json(out), card["output_schema"])
    if errs:
        return errs
    card.update(
        status="done", attempts=card["attempts"] + 1, answered_by={"executor": "host", "model": "host", "calls": []}
    )
    write_json(_card_path(run, card_id), card)
    return []
