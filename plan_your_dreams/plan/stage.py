"""Plan reading: the floor plan image or PDF -> plan.json.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/01-plan-reading.md. Diagnostics (card images and answers, overlay.png, report.md) go to
work/plan/; they are not outputs, so they never decide whether the stage is up to date.
"""

from __future__ import annotations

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
    return [p for p in [run.info.get("inputs", {}).get("plan")] if p]


def outputs(run: Run) -> list[str]:
    return ["plan.json"]


def reader(opts: dict[str, Any]) -> str:
    """which reader: opts["reader"], else DREAMS_PLAN_READER, else v1 (v2 becomes the default once the confirm step
    exists and the real-plan gate passes; see docs/specs/01-plan-reading.md)."""
    return str(opts.get("reader") or os.environ.get("DREAMS_PLAN_READER") or "v1")


def run_v2(run: Run, src: str, page: int, legend: str | None) -> None:
    from plan_your_dreams.plan.v2 import pipeline as P2
    from plan_your_dreams.plan.v2 import read as RD
    from plan_your_dreams.plan.v2 import verify as VF

    text = RD.text_layer(run.path(src), page)
    res = P2.read_plan(run, src, WORK, page=page, text_items=text, legend=Path(legend) if legend else None)
    gray = V.load_page(run.path(src), page=page)
    run.path(WORK).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(run.path(WORK, "overlay.png")),
        VF.redraw(res.steps.get("verified") or res.steps["checked"], gray.shape[::-1]),
    )
    lines = ["# Plan reading (reader v2)", "", f"Scale: {res.scale}", "", "## Notes"]
    lines += [f"- {n['step']}: {n['detail']}" for n in res.notes.items]
    lines += ["", "## Findings"] + [f"- {f.rule} ({f.action}): {f.detail}" for f in res.findings]
    lines += ["", "## Open questions (most visible first)"]
    lines += [f"- {q['id']} ({q['impact']}, {q['source']}): {q['text']}" for q in res.plan.get("questions", [])]
    if res.verify:
        lines += ["", f"Verify: {res.verify}"]
    run.path(WORK, "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    errs = checks.plan_errors(res.plan)
    if errs:
        raise spec.SpecError("plan.json", [*errs, f"see {WORK}/report.md and overlay.png"])
    run.save("plan.json", res.plan)


def run(run: Run, **opts: Any) -> None:
    """opts: page (PDF page, default 1), symbols (v1: read fixtures and points, default True), reader (v1 | v2),
    legend (v2: an image of the sheet's legend)."""
    src = inputs(run)
    if not src:
        raise FileNotFoundError("no floor plan in this run: create it with `dreams new <run> --plan <image or pdf>`")
    if reader(opts) == "v2":
        run_v2(run, src[0], int(opts.get("page") or 1), opts.get("legend"))
        return
    res = pipeline.read_plan(run, src[0], WORK, page=int(opts.get("page") or 1), symbols=opts.get("symbols", True))
    plan = res.reading.plan
    rep.overlay(res, run.path(WORK, "overlay.png"))
    run.path(WORK, "report.md").write_text(rep.markdown(res), encoding="utf-8")
    errs = checks.plan_errors(plan)
    if errs:
        raise spec.SpecError("plan.json", [*errs, f"see {WORK}/report.md and overlay.png"])
    run.save("plan.json", plan)
