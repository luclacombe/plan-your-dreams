"""`dreams plan <run>`: run the plan-reading stage alone (docs/specs/01-plan-reading.md)."""

from __future__ import annotations

import argparse

from plan_your_dreams.core import stages
from plan_your_dreams.core.runfolder import Run


def cmd_plan(a: argparse.Namespace) -> int:
    run = Run(a.run)
    done = stages.run_stage(
        run, "plan", force=a.force, page=a.page, symbols=not a.no_symbols, reader=a.reader, legend=a.legend
    )
    print(f"plan     {done}")
    if done == "ran":
        print(f"{run.path('plan.json')}\ncheck {run.path('work', 'plan', 'overlay.png')} and report.md")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("plan", help="read the floor plan into plan.json (overlay and report in work/plan/)")
    p.add_argument("run", help="run folder")
    p.add_argument("--page", type=int, default=1, help="PDF page to read (default 1)")
    p.add_argument("--no-symbols", action="store_true", help="v1 only: skip reading fixtures and points")
    p.add_argument("--force", action="store_true", help="replace a provided or hand-edited plan.json")
    p.add_argument(
        "--reader",
        choices=["v1", "v2"],
        help="plan reader: v2 (default) or v1 (the old raster reader, kept as the eval baseline); "
        "or DREAMS_PLAN_READER",
    )
    p.add_argument("--legend", help="v2: an image of the sheet's legend, shown to the reader")
    p.set_defaults(func=cmd_plan)
