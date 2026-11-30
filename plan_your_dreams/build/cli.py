"""`dreams build <run> [--shots a,b]`: the build stage alone."""

from __future__ import annotations

import argparse
import sys

from plan_your_dreams.core import runfolder, stages


def cmd_build(a: argparse.Namespace) -> int:
    run = runfolder.Run(a.run)
    shots = [s for s in a.shots.split(",") if s] if a.shots else None
    if shots:
        known = [s["id"] for s in run.load("shots")["shots"]]
        unknown = [s for s in shots if s not in known]
        if unknown:
            print(f"unknown shot(s): {', '.join(unknown)}; this run has: {', '.join(known)}", file=sys.stderr)
            return 2
    result = stages.run_stage(
        run, "build", force=a.force, partial=bool(shots), shots=shots, gpu=a.gpu, samples=a.samples, fresh=a.force
    )
    print(f"build {result}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("build", help="build the 3D scene and the passes of every shot (Blender)")
    p.add_argument("run")
    p.add_argument("--shots", help="comma-separated shot ids: a partial run, finished by the next full run")
    p.add_argument(
        "--gpu", action="store_true", help="render the clay pass on the GPU (default: CPU, same image everywhere)"
    )
    p.add_argument("--samples", type=int, help="Cycles samples for the clay pass (default 32, denoised)")
    p.add_argument(
        "--force", action="store_true", help="rerun even when up to date and re-render every shot; replaces hand edits"
    )
    p.set_defaults(func=cmd_build)
