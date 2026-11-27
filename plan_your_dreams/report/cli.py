"""`dreams report <run>`: make report/report.pdf and report/review.html from the render results, on their own."""

from __future__ import annotations

import argparse
from typing import Any

from plan_your_dreams.core import runfolder, stages


def main(a: argparse.Namespace) -> int:
    run = runfolder.Run(a.run)
    status = stages.run_stage(run, "report", force=a.force)
    for f in stages.module("report").outputs(run):
        print(f"{status}: {run.path(f)}")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("report", help="make report.pdf and review.html from the render results")
    p.add_argument("run")
    p.add_argument("--force", action="store_true", help="rebuild even when up to date; replaces hand edits")
    p.set_defaults(func=main)
