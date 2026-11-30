"""Plan reading: the floor plan image or PDF -> plan.json.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/01-plan-reading.md. Diagnostics (card images and answers, overlay.png, report.md) go to
work/plan/; they are not outputs, so they never decide whether the stage is up to date.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2

from plan_your_dreams import spec
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.plan import pipeline
from plan_your_dreams.plan import report as rep
from plan_your_dreams.plan import vision as V
from plan_your_dreams.spec import checks

NAME = "plan"
WORK = "work/plan"


def inputs(run: Run) -> list[str]:
    """the plan image, and the user's answers to the plan's questions once there are some (changing them reruns
    the stage; the model cards are cached, so that rerun is free)."""
    from plan_your_dreams.plan.v2 import answers

    out = [p for p in [run.info.get("inputs", {}).get("plan")] if p]
    if run.path(answers.FILE).exists():
        out.append(answers.FILE)
    return out


def outputs(run: Run) -> list[str]:
    return ["plan.json"]


def reader(opts: dict[str, Any]) -> str:
    """which reader: opts["reader"], else DREAMS_PLAN_READER, else v2. Reader v1 stays reachable (`--reader v1`) only
    as the eval baseline; see docs/specs/01-plan-reading.md."""
    return str(opts.get("reader") or os.environ.get("DREAMS_PLAN_READER") or "v2")


def verify_on(opts: dict[str, Any]) -> bool:
    """the verify step (a second model, paid on OpenRouter): on unless opts["verify"] is false or
    DREAMS_PLAN_VERIFY=0."""
    v = opts.get("verify")
    if v is None:
        v = os.environ.get("DREAMS_PLAN_VERIFY", "1").strip().lower() not in ("0", "false", "no", "off")
    return bool(v)


def run_v2(run: Run, src: str, page: int, legend: str | None, verify: bool = True) -> None:
    from plan_your_dreams.plan.v2 import answers as AN
    from plan_your_dreams.plan.v2 import confirm
    from plan_your_dreams.plan.v2 import pipeline as P2
    from plan_your_dreams.plan.v2 import read as RD
    from plan_your_dreams.plan.v2 import verify as VF

    text = RD.text_layer(run.path(src), page)
    try:
        answers = AN.load(run.path(AN.FILE))
    except (ValueError, json.JSONDecodeError) as e:
        raise spec.SpecError(AN.FILE, [str(e)]) from e
    res = P2.read_plan(
        run,
        src,
        WORK,
        page=page,
        text_items=text,
        legend=Path(legend) if legend else None,
        answers=answers,
        verify=verify,
    )
    gray = V.load_page(run.path(src), page=page)
    run.path(WORK).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(run.path(WORK, "overlay.png")),
        VF.redraw(res.steps.get("verified") or res.steps["checked"], gray.shape[::-1]),
    )
    confirm.write(res.plan, gray, run.path(WORK), run.dir.name)
    lines = ["# Plan reading (reader v2)", "", f"Scale: {res.scale}", "", f"Sheet: {res.sheet}", "", "## Notes"]
    lines += [f"- {n['step']}: {n['detail']}" for n in res.notes.items]
    lines += ["", "## Findings"] + [f"- {f.rule} ({f.action}): {f.detail}" for f in res.findings]
    lines += ["", "## Open questions (most visible first)"]
    lines += [f"- {q['id']} ({q['impact']}, {q['source']}): {q['text']}" for q in res.plan.get("questions", [])]
    lines += ["", "## What the model assumed (defaults register)"]
    lines += [f"- {d['field']}: {d['value']} ({d['source']}{'; ' + d['evidence'] if d.get('evidence') else ''})"
              for d in res.plan.get("x_defaults") or []]  # fmt: skip
    lines += ["", "## Answers applied"]
    for a in res.plan.get("x_answers") or []:
        note = f"; {a['note']}" if a.get("note") else ""
        lines.append(f"- {a['id']}: {a.get('answer')!r} -> applied {a.get('applied')}{note}")
    lines += ["", "## Left out as noise (a question whose answer would change nothing built)"]
    lines += [f"- {d.get('text')} ({d.get('reason')})" for d in res.plan.get("x_dropped") or []]
    if res.verify:
        lines += ["", f"Verify: {res.verify}"]
    run.path(WORK, "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    errs = checks.plan_errors(res.plan)
    if errs:
        raise spec.SpecError("plan.json", [*errs, f"see {WORK}/report.md and overlay.png"])
    run.save("plan.json", res.plan)


def checkpoint_hint(run: Run) -> str:
    """what guided mode says when it pauses after this stage: where the check page is and how to answer."""
    from plan_your_dreams.plan.v2 import answers, confirm

    if not run.path(WORK, "check.html").exists() or not run.exists("plan"):
        return f"check {WORK}/overlay.png and {WORK}/report.md against the drawing"
    return (
        f"{confirm.summary(run.load('plan'))}\n"
        f"check page: {run.path(WORK, 'check.html')} (picture: {WORK}/check.png). Answer the questions in "
        f'{answers.FILE} ({{"answers": {{question id: answer}}}}: an option, a number, or your own words) and run '
        "again; a question left unanswered keeps the default shown with it"
    )


def run(run: Run, **opts: Any) -> None:
    """opts: page (PDF page, default 1), symbols (v1: read fixtures and points, default True), reader (v1 | v2),
    legend (v2: an image of the sheet's legend), verify (v2: the paid verify step, default on)."""
    src = inputs(run)
    if not src:
        raise FileNotFoundError("no floor plan in this run: create it with `dreams new <run> --plan <image or pdf>`")
    if reader(opts) == "v2":
        run_v2(run, src[0], int(opts.get("page") or 1), opts.get("legend"), verify_on(opts))
        return
    res = pipeline.read_plan(run, src[0], WORK, page=int(opts.get("page") or 1), symbols=opts.get("symbols", True))
    plan = res.reading.plan
    rep.overlay(res, run.path(WORK, "overlay.png"))
    run.path(WORK, "report.md").write_text(rep.markdown(res), encoding="utf-8")
    errs = checks.plan_errors(plan)
    if errs:
        raise spec.SpecError("plan.json", [*errs, f"see {WORK}/report.md and overlay.png"])
    run.save("plan.json", plan)
