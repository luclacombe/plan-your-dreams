"""`dreams design` and `dreams cameras`: the two stages of this package, runnable alone.

Both turn their options into input files so reruns stay make-like: `--style` writes a `style: NAME` line into
input/brief.md, `--shots` copies the file to input/shots.json (the cameras stage reads it as user-directed cameras).
"""

from __future__ import annotations

import argparse
import shutil
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import stages
from plan_your_dreams.core.runfolder import Run
from plan_your_dreams.design import presets


def cmd_design(a: argparse.Namespace) -> int | None:
    run = Run(a.run)
    if a.style:
        path = run.path("input", "brief.md")
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        new = presets.set_style_line(text, a.style)
        if new != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(new, encoding="utf-8")
    print(f"design   {stages.run_stage(run, 'design', force=a.force)}")
    return None


def cmd_cameras(a: argparse.Namespace) -> int | None:
    run = Run(a.run)
    if a.shots:
        spec.load(a.shots, "shots")  # refuse a file that is not a shots.json before it becomes an input
        dst = run.path("input", "shots.json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.shots, dst)
    print(f"cameras  {stages.run_stage(run, 'cameras', force=a.force)}")
    return None


def register(sub: Any) -> None:
    d = sub.add_parser("design", help="site, style and furniture from the plan and the brief (stage design)")
    d.add_argument("run")
    d.add_argument("--style", choices=presets.names(), help="style preset; written into input/brief.md")
    d.add_argument("--force", action="store_true", help="rerun even when up to date; replaces hand edits")
    d.set_defaults(func=cmd_design)

    c = sub.add_parser("cameras", help="plan the camera shots (stage cameras)")
    c.add_argument("run")
    c.add_argument("--shots", help="a shots.json with cameras you chose: kept as given, other rooms are planned")
    c.add_argument("--force", action="store_true", help="rerun even when up to date; replaces hand edits")
    c.set_defaults(func=cmd_cameras)
