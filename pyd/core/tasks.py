"""Task cards: every judgement step (read a legend, propose furniture, judge a paint ...) is a card with a prompt,
input files, an output JSON schema and a tier (fast | standard | deep). Code validates the output either way.

Two executors (pyd/executors, owned by the packaging session):
  host        the agent running the skill does the card itself and writes the output file, then `pyd task done`
  openrouter  the CLI calls a model for the tier through OpenRouter (headless runs and evals)

Stages call run_task(); it writes tasks/<id>.json and returns the validated result, or raises TaskPending when the
host executor must do the card (the skill then does it and reruns the stage).
"""
import json
import os

import jsonschema

from pyd.core.runfolder import write_json


class TaskPending(Exception):
    def __init__(self, card_path):
        super().__init__(f"task waiting for the host agent: {card_path}")
        self.card_path = card_path


def executor_for(card):
    want = card.get("executor", "any")
    return os.environ.get("PYD_EXECUTOR", "openrouter") if want == "any" else want


def run_task(run, card, max_attempts=3):
    """write the card, run it (or hand it to the host), validate the output; returns the output object."""
    card = {"schema": "pyd.task/0.1", "status": "pending", "attempts": 0, "errors": [], **card}
    cpath = run.path("tasks", f"{card['id']}.json")
    out = run.path(card["output"])
    if out.exists():
        obj = json.loads(out.read_text())
        if not list(jsonschema.Draft202012Validator(card["output_schema"]).iter_errors(obj)):
            return obj
    write_json(cpath, card)
    if executor_for(card) == "host":
        raise TaskPending(cpath)
    from pyd.executors import openrouter as ex  # provided by the executors package
    while card["attempts"] < max_attempts:
        card["attempts"] += 1
        try:
            obj = ex.run(run, card)
            errs = [e.message for e in jsonschema.Draft202012Validator(card["output_schema"]).iter_errors(obj)]
        except Exception as e:  # noqa: BLE001 - report every failure on the card
            obj, errs = None, [f"{type(e).__name__}: {e}"]
        if not errs:
            write_json(out, obj)
            card["status"] = "done"
            write_json(cpath, card)
            return obj
        card["errors"].extend(errs[:5])
        write_json(cpath, card)
    card["status"] = "failed"
    write_json(cpath, card)
    raise RuntimeError(f"task {card['id']} failed {max_attempts} times: {card['errors'][-3:]}")
