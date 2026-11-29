"""`dreams synth ...`: drawn plan sheets with ground truth (docs/specs/01-plan-reading.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plan_your_dreams.synth.draw import PERTURBS, STYLES


def cmd_sheet(a: argparse.Namespace) -> int:
    from plan_your_dreams.synth.sheets import write_sheet

    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    truth = write_sheet(plan, Path(a.out), a.style, a.perturb, a.seed)
    print(f"{a.out} ({truth['size'][0]}x{truth['size'][1]} px, {truth['px_per_m']} px/m) + truth")
    return 0


def cmd_devset(a: argparse.Namespace) -> int:
    from plan_your_dreams.synth.sheets import write_devset

    paths = write_devset(Path(a.specs), Path(a.out), Path(a.manifest) if a.manifest else None)
    print(f"{len(paths)} sheets -> {a.out}")
    return 0


def cmd_heldout(a: argparse.Namespace) -> int:
    from plan_your_dreams.synth import heldout

    try:
        paths = heldout.build(Path(a.out), n=a.n, cache=Path(a.cache) if a.cache else None)
    except heldout.Unavailable as e:
        print(f"held-out set unavailable: {e}", file=sys.stderr)
        return 6
    print(f"{len(paths)} held-out sheets -> {a.out}")
    return 0


def cmd_real(a: argparse.Namespace) -> int:
    from plan_your_dreams.synth import heldout

    try:
        paths = heldout.build_split(Path(a.out), a.split, cache=Path(a.cache) if a.cache else None)
    except heldout.Unavailable as e:
        print(f"real-drawing set unavailable: {e}", file=sys.stderr)
        return 6
    print(f"{len(paths)} {a.split} sheets -> {a.out}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("synth", help="drawn plan sheets with ground truth, and the plan-reading datasets")
    ss = p.add_subparsers(dest="synth_cmd", required=True)
    s = ss.add_parser("sheet", help="draw a plan sheet (PNG) and its truth file from a PlanSpec")
    s.add_argument("plan", help="plan.json")
    s.add_argument("-o", "--out", required=True, help="output .png (truth goes next to it as .truth.json)")
    s.add_argument("--style", default="solid", choices=sorted(STYLES))
    s.add_argument("--perturb", default="none", choices=sorted(PERTURBS))
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sheet)
    d = ss.add_parser("devset", help="draw the plan-reading dev set (every spec in two styles, with perturbations)")
    d.add_argument("specs", nargs="?", default="evals/plan/specs", help="folder of PlanSpecs")
    d.add_argument("-o", "--out", required=True, help="output folder (keep it out of the repo)")
    d.add_argument("--manifest", default="evals/plan/devset.json", help="which styles each spec keeps ('' for none)")
    d.set_defaults(func=cmd_devset)
    h = ss.add_parser("heldout", help="fetch a fixed CubiCasa5K subset and convert it (never committed)")
    h.add_argument("-o", "--out", required=True, help="output folder (keep it out of the repo)")
    h.add_argument("-n", type=int, default=10, help="number of plans")
    h.add_argument("--cache", help="download cache (default ~/.cache/plan-your-dreams/cubicasa5k)")
    h.set_defaults(func=cmd_heldout)
    r = ss.add_parser("real", help="fetch a pinned CubiCasa5K split (dev: tune on it; heldout: never) and convert it")
    r.add_argument("--split", required=True, choices=["dev", "heldout"])
    r.add_argument("-o", "--out", required=True, help="output folder (keep it out of the repo)")
    r.add_argument("--cache", help="download cache (default ~/.cache/plan-your-dreams/cubicasa5k)")
    r.set_defaults(func=cmd_real)
