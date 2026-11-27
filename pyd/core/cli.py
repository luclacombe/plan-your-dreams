"""pyd: the command line. Each stage package registers its own subcommands in pyd/<package>/cli.py:

    def register(sub):            # sub = argparse subparsers
        p = sub.add_parser("build", help="...")
        p.add_argument("run")
        p.set_defaults(func=main)  # main(args) -> exit code or None

so stage owners never edit this file. Packages without a cli.py are skipped.
"""
import argparse
import importlib
import json
import sys

from pyd import spec
from pyd.core import runfolder

PACKAGES = ["pyd.plan", "pyd.synth", "pyd.design", "pyd.build", "pyd.render", "pyd.report", "pyd.executors"]


def cmd_new(a):
    run = runfolder.new_run(a.run, plan=a.plan, brief=a.brief, refs=a.ref or (), budget=a.budget, mode=a.mode,
                           from_dir=a.from_dir)
    print(run.dir)


def cmd_status(a):
    run = runfolder.Run(a.run)
    info = run.info
    for s, st in info.get("stages", {}).items():
        print(f"{s:10} {st['status']:8} {st.get('note', '')}")
    for name, f in runfolder.SPEC_FILES.items():
        p = run.path(f)
        if p.exists():
            errs = spec.errors(json.loads(p.read_text()))
            print(f"{f:13} {'ok' if not errs else 'INVALID: ' + '; '.join(errs[:3])}")
    left = run.budget_left()
    print(f"spent ${run.spent():.3f}" + (f", ${left:.2f} left" if left is not None else ""))


def cmd_validate(a):
    bad = 0
    for f in a.files:
        errs = spec.errors(json.loads(open(f).read()))
        print(f"{f}: {'ok' if not errs else ''}")
        for e in errs:
            print("   ", e)
        bad += bool(errs)
    return 1 if bad else 0


def build_parser():
    p = argparse.ArgumentParser(prog="pyd", description="Plan Your Dreams: floor plan in, renders and a PDF out.")
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a run folder from a plan")
    n.add_argument("run")
    n.add_argument("--plan")
    n.add_argument("--brief")
    n.add_argument("--ref", action="append")
    n.add_argument("--budget", type=float)
    n.add_argument("--mode", choices=["auto", "guided"], default="auto")
    n.add_argument("--from", dest="from_dir", help="copy spec files from an example folder (e.g. examples/sample-01)")
    n.set_defaults(func=cmd_new)
    s = sub.add_parser("status", help="stage status, spec validity and spend of a run")
    s.add_argument("run")
    s.set_defaults(func=cmd_status)
    v = sub.add_parser("validate", help="validate spec files against their schema")
    v.add_argument("files", nargs="+")
    v.set_defaults(func=cmd_validate)
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name + ".cli")
        except ModuleNotFoundError as e:
            if e.name in (name + ".cli", name):
                continue
            raise
        mod.register(sub)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    sys.exit(a.func(a) or 0)


if __name__ == "__main__":
    main()
