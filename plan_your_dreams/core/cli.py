"""dreams: the command line. Agent hosts (Claude Code, Codex) drive the pipeline through it, so every command has a
stable exit code and the ones a host reads have `--json`.

Exit codes:
    0 ok              3 task cards wait for the host agent   6 missing tool or API key
    1 unexpected      4 budget or credit exhausted            7 a hand edit conflicts with a rerun
    2 usage           5 a file does not match its contract    8 paused at a guided-mode checkpoint

Component packages add their own subcommands in `<package>/cli.py`:

    def register(sub):            # sub = argparse subparsers
        p = sub.add_parser("build", help="...")
        p.add_argument("run")
        p.set_defaults(func=main)  # main(args) -> exit code or None
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import evals, openrouter, runfolder, stages, tasks, tools
from plan_your_dreams.core.models import ROLES, role
from plan_your_dreams.spec import checks

PACKAGES = ("plan", "synth", "design", "build", "render", "report")

OK, UNEXPECTED, USAGE, PENDING, BUDGET, INVALID, MISSING, EDITED, PAUSED = range(9)


def _out(obj: Any, as_json: bool, text: str) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False) if as_json else text)


# ---- new / status / validate ---------------------------------------------------------------------------------------
def cmd_new(a: argparse.Namespace) -> int:
    run = runfolder.new_run(
        a.run,
        plan=a.plan,
        brief=a.brief,
        refs=tuple(a.ref or ()),
        budget=a.budget,
        mode=a.mode,
        executor=a.executor,
        from_dir=a.from_dir,
    )
    print(run.dir)
    return OK


def spec_report(run: runfolder.Run) -> dict[str, list[str]]:
    """file -> contract errors, including the cross-file checks."""
    out: dict[str, list[str]] = {}
    loaded: dict[str, dict] = {}
    for name, f in runfolder.SPEC_FILES.items():
        p = run.path(f)
        if p.exists():
            obj = runfolder.read_json(p)
            out[f] = spec.errors(obj, name)
            if not out[f]:
                loaded[name] = obj
    if "plan" in loaded:
        out["plan.json"] += checks.plan_errors(loaded["plan"])
        if "furnish" in loaded:
            out["furnish.json"] += checks.furnish_errors(loaded["plan"], loaded["furnish"])
        if "shots" in loaded:
            out["shots.json"] += checks.shots_errors(loaded["plan"], loaded["shots"], loaded.get("furnish"))
    for p in sorted(run.path("passes").glob("*/objects.json")):
        rel = p.relative_to(run.dir).as_posix()
        obj = runfolder.read_json(p)
        out[rel] = spec.errors(obj, "objects") or checks.objects_errors(obj)
    return out


def cmd_status(a: argparse.Namespace) -> int:
    run = runfolder.Run(a.run)
    info = run.info
    cards = tasks.list_cards(run) if run.path("tasks").exists() else []
    st = {
        "run": str(run.dir),
        "mode": info["mode"],
        "executor": info["executor"],
        "stages": {n: info.get("stages", {}).get(n, {"status": "pending"}) for n in stages.STAGES},
        "stale": run.stale(),
        "tasks": {
            "pending": [c["id"] for c in cards if c["status"] == "pending"],
            "failed": [c["id"] for c in cards if c["status"] == "failed"],
        },
        "specs": spec_report(run),
        "spent_usd": round(run.spent(), 4),
        "budget_usd": info.get("budget_usd"),
    }
    lines = [f"{run.dir}  ({info['mode']}, executor {info['executor']})"]
    for n, s in st["stages"].items():
        stale = f"  STALE: {', '.join(st['stale'][n])} changed" if n in st["stale"] else ""
        lines.append(f"  {n:8} {s['status']:8} {s.get('note', '')}{stale}")
    for f, errs in st["specs"].items():
        lines.append(f"  {f:22} {'ok' if not errs else 'INVALID: ' + '; '.join(errs[:3])}")
    if st["tasks"]["pending"]:
        lines.append(f"  tasks waiting for the host: {', '.join(st['tasks']['pending'])}")
    left = run.budget_left()
    lines.append(f"  spent ${run.spent():.3f}" + (f", ${left:.2f} left" if left is not None else ""))
    _out(st, a.json, "\n".join(lines))
    return OK


def cmd_validate(a: argparse.Namespace) -> int:
    report: dict[str, list[str]] = {}
    for target in a.paths:
        p = Path(target)
        if p.is_dir():
            run = runfolder.Run(p)
            report.update({f"{p}/{f}": e for f, e in spec_report(run).items()})
        else:
            obj = runfolder.read_json(p)
            try:
                report[str(p)] = spec.errors(obj)
            except spec.SpecError as e:
                report[str(p)] = e.errors
    lines = []
    for f, errs in report.items():
        lines.append(f"{f}: {'ok' if not errs else 'INVALID'}")
        lines += [f"    {e}" for e in errs]
    _out(report, a.json, "\n".join(lines))
    return INVALID if any(report.values()) else OK


# ---- run / task / eval ---------------------------------------------------------------------------------------------
def cmd_run(a: argparse.Namespace) -> int:
    run = runfolder.Run(a.run)
    stages.run_all(run, only=a.only, until=a.until, force=a.force)
    return OK


def cmd_task(a: argparse.Namespace) -> int:
    run = runfolder.Run(a.run)
    if a.action == "list":
        cards = [
            {k: c[k] for k in ("id", "role", "stage", "status", "attempts", "output")} for c in tasks.list_cards(run)
        ]
        _out(
            cards,
            a.json,
            "\n".join(f"{c['id']:24} {c['status']:8} {c['role']:11} -> {c['output']}" for c in cards)
            or "no task cards",
        )
        return OK
    if not a.id:
        print("task show/done needs a card id", file=sys.stderr)
        return USAGE
    if a.action == "show":
        card = runfolder.read_json(run.path("tasks", f"{a.id}.json"))
        card["prompt_text"] = tasks._prompt_text(run, card)
        _out(card, True, "")
        return OK
    errs = tasks.done(run, a.id)
    for e in errs:
        print(e, file=sys.stderr)
    return INVALID if errs else OK


def cmd_eval(a: argparse.Namespace) -> int:
    if a.name == "list":
        for n, ev in sorted(evals.registry().items()):
            print(f"{n:22} {ev.about}")
        return OK
    if not a.dataset:
        print("dreams eval <name> needs --dataset", file=sys.stderr)
        return USAGE
    result, path = evals.run_eval(a.name, Path(a.dataset), budget=a.budget, notes=a.notes or "")
    _out(result, a.json, f"{path}\n" + json.dumps(result["metrics"], indent=1) + f"\ncost ${result['cost_usd']:.3f}")
    return OK


def cmd_label(a: argparse.Namespace) -> int:
    lab = evals.add_label(
        Path(a.labels),
        Path(a.image),
        a.verdict,
        shot=a.shot or "",
        notes=a.notes or "",
        labeller=a.labeller or os.environ.get("USER", ""),
    )
    print(f"{lab['verdict']} {lab['image_sha256'][:12]} -> {a.labels}")
    return OK


# ---- doctor --------------------------------------------------------------------------------------------------------
def cmd_doctor(a: argparse.Namespace) -> int:
    checks_: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, fix: str = "") -> None:
        checks_.append({"check": name, "ok": ok, "detail": detail, **({"fix": fix} if fix and not ok else {})})

    add("python", sys.version_info >= (3, 11), platform.python_version(), "install Python 3.11 or newer")
    add("uv", bool(shutil.which("uv")), shutil.which("uv") or "not found", "https://docs.astral.sh/uv/")
    exe = tools.find_blender()
    v = tools.blender_version(exe) if exe else None
    add(
        "blender",
        bool(v and v[:2] >= tools.MIN_BLENDER),
        f"{exe} ({'.'.join(map(str, v)) if v else 'version unknown'})" if exe else "not found",
        "install Blender 4.2+ from blender.org, or set DREAMS_BLENDER",
    )
    try:
        info = openrouter.key_info()
        left = info.get("limit_remaining")
        add("openrouter key", True, f"ok, {'no limit' if left is None else f'${left:.2f} left on the key'}")
    except openrouter.OpenRouterError as e:
        add(
            "openrouter key",
            False,
            str(e).splitlines()[0],
            "put OPENROUTER_API_KEY in the environment or ~/.config/plan-your-dreams/.env",
        )
    try:
        known = openrouter.model_ids()
    except openrouter.OpenRouterError as e:
        known = None
        add("model list", False, str(e).splitlines()[0], "check the network and the key")
    for r in ROLES:
        rr = role(r)
        ok = known is None or rr.model in known
        add(
            f"model {r}",
            ok,
            rr.model + (" (overridden)" if rr.overridden else "") + ("" if ok else ": not offered"),
            f"set DREAMS_MODEL_{r.upper()} to a model OpenRouter offers",
        )
    _out(
        checks_,
        a.json,
        "\n".join(
            f"{'ok ' if c['ok'] else 'NO '} {c['check']:20} {c['detail']}"
            + (f"\n      fix: {c['fix']}" if "fix" in c else "")
            for c in checks_
        ),
    )
    return OK if all(c["ok"] for c in checks_) else MISSING


# ---- parser and error mapping --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dreams",
        description="Plan Your Dreams: a floor plan in, room renders and a PDF out.",
        epilog=__doc__.split("Component packages")[0].split("Exit codes:")[1],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("new", help="create a run folder")
    n.add_argument("run")
    n.add_argument("--plan", help="floor plan image or PDF")
    n.add_argument("--brief", help="markdown brief: who lives there, taste, must-haves")
    n.add_argument("--ref", action="append", help="reference image (repeatable)")
    n.add_argument("--budget", type=float, help="USD cap for the run's model calls")
    n.add_argument("--mode", choices=["auto", "guided"], default="auto")
    n.add_argument(
        "--executor",
        choices=["openrouter", "host"],
        default="openrouter",
        help="who answers unmeasured judgement steps (style, furnishing): OpenRouter or the host agent",
    )
    n.add_argument("--from", dest="from_dir", help="start from an example folder (e.g. examples/sample-01)")
    n.set_defaults(func=cmd_new)

    s = sub.add_parser("status", help="stages, stale inputs, waiting task cards, contract checks and spend")
    s.add_argument("run")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    v = sub.add_parser("validate", help="check spec files or a whole run folder against the contracts")
    v.add_argument("paths", nargs="+")
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("run", help="run the pipeline (stages that are up to date are skipped)")
    r.add_argument("run")
    r.add_argument("--only", choices=list(stages.STAGES))
    r.add_argument("--until", choices=list(stages.STAGES))
    r.add_argument("--force", action="store_true", help="rerun even when up to date; replaces hand edits")
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("task", help="task cards for the host agent: list, show <id>, done <id>")
    t.add_argument("action", choices=["list", "show", "done"])
    t.add_argument("run")
    t.add_argument("id", nargs="?")
    t.add_argument("--json", action="store_true")
    t.set_defaults(func=cmd_task)

    e = sub.add_parser("eval", help="run an eval and write a result file ('dreams eval list' shows them)")
    e.add_argument("name")
    e.add_argument("--dataset")
    e.add_argument("--budget", type=float)
    e.add_argument("--notes")
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_eval)

    lb = sub.add_parser("label", help="append a human good/bad label for an image (keyed by its content hash)")
    lb.add_argument("image")
    lb.add_argument("verdict", choices=["good", "bad"])
    lb.add_argument("--labels", default="labels.jsonl")
    lb.add_argument("--shot")
    lb.add_argument("--notes")
    lb.add_argument("--labeller")
    lb.set_defaults(func=cmd_label)

    d = sub.add_parser("doctor", help="check Python, uv, Blender, the OpenRouter key and the model roles")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_doctor)

    for pkg in PACKAGES:
        name = f"plan_your_dreams.{pkg}.cli"
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as err:
            if err.name == name:
                continue
            raise
        mod.register(sub)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    try:
        code = a.func(a) or OK
    except tasks.TaskPending as e:
        print(
            f"{e}\nAnswer them with `dreams task show {a.run} <id>` and `dreams task done {a.run} <id>`, "
            "then run the same command again.",
            file=sys.stderr,
        )
        code = PENDING
    except stages.Paused as e:
        print(e, file=sys.stderr)
        code = PAUSED
    except (runfolder.BudgetExceeded, openrouter.CreditError) as e:
        print(f"budget: {e}", file=sys.stderr)
        code = BUDGET
    except spec.SpecError as e:
        print(f"invalid: {e}", file=sys.stderr)
        code = INVALID
    except (tools.ToolMissing, openrouter.MissingKey, openrouter.AuthError) as e:
        print(f"missing: {e}", file=sys.stderr)
        code = MISSING
    except runfolder.HandEdited as e:
        print(f"hand edit: {e}", file=sys.stderr)
        code = EDITED
    except (FileNotFoundError, FileExistsError) as e:
        print(e, file=sys.stderr)
        code = USAGE
    except KeyboardInterrupt:
        code = UNEXPECTED
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        if os.environ.get("DREAMS_DEBUG"):
            traceback.print_exc()
        else:
            print("(set DREAMS_DEBUG=1 for the traceback)", file=sys.stderr)
        code = UNEXPECTED
    sys.exit(code)


if __name__ == "__main__":
    main()
