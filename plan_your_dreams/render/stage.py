"""Render: passes + style + furnishing + shots -> render/<shot>/ (prompts, paints, verdicts, result.json).

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts).
Spec: docs/specs/04-render.md.
"""

from __future__ import annotations

from typing import Any

from plan_your_dreams.core import geom, openrouter
from plan_your_dreams.core.models import role
from plan_your_dreams.core.runfolder import BudgetExceeded, InputError, Run, write_json
from plan_your_dreams.render import checks, loop
from plan_your_dreams.render.compile import Scene

NAME = "render"
TYPICAL_PAINTS = (2, 4)  # paints per shot, typical range, for the dry-run estimate


def inputs(run: Run) -> list[str]:
    # plan.json gives room names and kinds (surfaces by kind), site.json the view outside; both optional
    return ["passes", "style.json", "furnish.json", "shots.json", "plan.json", "site.json"]


def outputs(run: Run) -> list[str]:
    return ["render"]


def scene(run: Run) -> Scene:
    def opt(name: str) -> dict[str, Any]:
        return run.load(name) if run.exists(name) else {}

    plan = opt("plan")
    return Scene(
        style=opt("style"),
        furnish=opt("furnish"),
        plan=geom.normalize(plan=plan)["plan"] if plan else {},
        site=opt("site"),
    )


def shots(run: Run, only: list[str] | None = None) -> list[dict[str, Any]]:
    sh = run.load("shots")
    plan = run.load("plan") if run.exists("plan") else None
    sh = geom.normalize(plan=plan, shots=sh)["shots"] if plan else geom.normalize(shots=sh)["shots"]
    out = [s for s in sh["shots"] if not only or s["id"] in only]
    missing = set(only or []) - {s["id"] for s in out}
    if missing:
        raise InputError(f"no such shot(s) in shots.json: {', '.join(sorted(missing))}")
    return out


def run(run: Run, shots_only: list[str] | None = None, cap: int = loop.CAP, workers: int = 4, **opts: Any) -> None:
    sc = scene(run)
    ctxs = []
    for s in shots(run, shots_only):
        if not run.path("passes", s["id"], "objects.json").exists():
            print(f"{s['id']}: no passes, skipped (run build first)")
            continue
        ctxs.append(loop.prepare(run, sc, s))
    if not ctxs:
        raise FileNotFoundError("no passes to render: run `dreams build <run>` first")
    results = loop.run_loop(ctxs, cap=cap, workers=workers)
    # results are written; a stop for money still ends the stage as failed (exit code 4), so the next run resumes it
    stopped = [r["shot"] for r in results.values() if r["stopped_by"] == "credit"]
    if stopped:
        raise openrouter.CreditError(f"the OpenRouter account ran out of credit; {len(stopped)} shot(s) stopped early")
    stopped = [r["shot"] for r in results.values() if r["stopped_by"] == "budget"]
    if stopped:
        raise BudgetExceeded(f"the run budget is used up; {len(stopped)} shot(s) stopped early")
    stopped = [r["shot"] for r in results.values() if r["stopped_by"] == "judge"]
    if stopped:  # exit code 1 (not money): the paints are kept unjudged and the next run judges them first
        raise loop.JudgeUnavailable(
            f"the judge model is not reachable; {len(stopped)} shot(s) have paints that are not judged yet. "
            "Run the same command again later: they are judged first, no new paint is bought for them."
        )


def dry_run(run: Run, shots_only: list[str] | None = None) -> dict[str, Any]:
    """compile prompts and checklists into work/render/<shot>/, run the prompt checks and estimate the cost. Free:
    no model calls, and the stage is not marked done."""
    sc = scene(run)
    report: dict[str, Any] = {"shots": {}, "failures": 0}
    for s in shots(run, shots_only):
        if not run.path("passes", s["id"], "objects.json").exists():
            report["shots"][s["id"]] = {"skipped": "no passes"}
            continue
        ctx = loop.prepare(run, sc, s, out_dir=run.path("work", "render", s["id"]))
        c = ctx.prompts[1]
        res = checks.run_all(ctx.inv, c, sc)
        write_json(ctx.dir / "checks.json", res)
        n = sum(len(v) for v in res.values())
        report["failures"] += n
        report["shots"][s["id"]] = {
            "words": len(c.text.split()),
            "structure_rows": len(c.rows),
            "objects_described": len(c.lines),
            "barely_visible": sorted(ctx.faint),
            "check_failures": n,
        }
    per = role("painter").usd_estimate + role("judge").usd_estimate
    k = sum(1 for v in report["shots"].values() if "skipped" not in v)
    report["estimate_usd"] = [round(k * TYPICAL_PAINTS[0] * per, 2), round(k * TYPICAL_PAINTS[1] * per, 2)]
    report["estimate_cap_usd"] = round(k * loop.CAP * per + k * loop.EDITS * per, 2)
    write_json(run.path("work", "render", "dry_run.json"), report)
    return report


def summary(report: dict[str, Any]) -> str:
    lines = [f"{k:28} {v}" for k, v in report["shots"].items()]
    lo, hi = report["estimate_usd"]
    lines.append(f"prompt check failures: {report['failures']}")
    lines.append(f"estimate: ${lo:.2f} to ${hi:.2f} typical, at most ${report['estimate_cap_usd']:.2f} at the caps")
    return "\n".join(lines)
