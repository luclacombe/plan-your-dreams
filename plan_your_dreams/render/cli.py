"""`dreams render <run> [--shots a,b] [--cap N] [--dry-run] [--force]`."""

from __future__ import annotations

import argparse

from plan_your_dreams.core import stages
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.render import loop
from plan_your_dreams.render import stage as render_stage


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("render", help="paint, check and judge every shot (or --dry-run: prompts and checks, free)")
    p.add_argument("run")
    p.add_argument("--shots", help="comma-separated shot ids: a partial run, recorded as pending")
    p.add_argument("--cap", type=int, default=loop.CAP, help=f"fresh paints per shot (default {loop.CAP})")
    p.add_argument("--dry-run", action="store_true", help="compile prompts and checklists into work/render/, no calls")
    p.add_argument("--force", action="store_true", help="rerun even when up to date (resumes budget-stopped shots)")
    p.set_defaults(func=main)


def main(a: argparse.Namespace) -> int:
    run = Run(a.run)
    only = [s.strip() for s in a.shots.split(",") if s.strip()] if a.shots else None
    if a.dry_run:
        print(render_stage.summary(render_stage.dry_run(run, only)))
        return 0
    status = stages.run_stage(run, "render", force=a.force, partial=bool(only), shots_only=only, cap=a.cap)
    print(f"render {status}")
    return 0
