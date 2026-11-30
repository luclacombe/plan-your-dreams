"""The pipeline as a list of stages, each run under the run folder's stage protocol.

A stage lives in its component package as `<package>/stage.py` (or several, for packages with more than one stage)
and exposes:

    NAME = "build"
    def inputs(run) -> list[str]      # run-relative files or folders the stage reads
    def outputs(run) -> list[str]     # files or folders it writes
    def run(run, **opts) -> None      # do the work; may raise TaskPending for host cards

and, optionally:

    def refresh(run, status) -> None  # redraw derived review files after the stage ran, was up to date or provided
    def checkpoint_hint(run) -> str   # what to look at when guided mode pauses after this stage

Core decides whether to run it (make-like: a stage that is done, whose inputs and outputs are unchanged, is up to
date), records hashes, protects hand-edited outputs, and stops at guided-mode checkpoints. Stages never call each
other; the only coupling is the files in the run folder.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from plan_your_dreams.core.openrouter import CreditError
from plan_your_dreams.core.runfolder import BudgetExceeded, Run, sha256_path

# stage name -> module; order is the pipeline order
STAGES: dict[str, str] = {
    "plan": "plan_your_dreams.plan.stage",
    "design": "plan_your_dreams.design.stage",
    "cameras": "plan_your_dreams.design.cameras",
    "build": "plan_your_dreams.build.stage",
    "render": "plan_your_dreams.render.stage",
    "report": "plan_your_dreams.report.stage",
}
# guided mode pauses after these, so a person can check the shell and the camera plan before money is spent
CHECKPOINTS = {"guided": ("plan", "cameras"), "auto": ()}


class Paused(Exception):
    """guided mode stopped after a checkpoint stage; check its output and run again to continue."""

    def __init__(self, stage: str, hint: str = ""):
        super().__init__(
            f"paused after '{stage}' for review: check its output, then run again to continue"
            + (f"\n{hint}" if hint else "")
        )
        self.stage = stage


def module(name: str) -> ModuleType:
    return importlib.import_module(STAGES[name])


def up_to_date(run: Run, name: str, mod: ModuleType) -> bool:
    st = run.info.get("stages", {}).get(name, {})
    if st.get("status") != "done":
        return False
    files = {**st.get("inputs", {}), **st.get("outputs", {})}
    wanted = set(mod.inputs(run)) | set(mod.outputs(run))
    present = {f for f in wanted if run.path(f).exists()}
    return present <= set(files) and all(
        run.path(f).exists() and sha256_path(run.path(f)) == h for f, h in files.items()
    )


def run_stage(run: Run, name: str, force: bool = False, partial: bool = False, **opts: Any) -> str:
    """returns 'ran', 'provided' or 'up to date'. partial=True for a run limited to part of the work
    (e.g. some shots): it is recorded as pending, so the next full run finishes the stage."""
    mod = module(name)
    status = _run_stage(run, name, mod, force, partial, opts)
    if refresh := getattr(mod, "refresh", None):  # derived review files (a picture) follow the files as they are now
        refresh(run, status)
    return status


def _run_stage(run: Run, name: str, mod: ModuleType, force: bool, partial: bool, opts: dict[str, Any]) -> str:
    if not force and not partial and up_to_date(run, name, mod):
        return "up to date"
    with run.stage(name, mod.inputs(run), mod.outputs(run), force=force, partial=partial) as go:
        if not go:
            return "provided"
        mod.run(run, **opts)
    return "ran"


def run_all(
    run: Run, *, only: str | None = None, until: str | None = None, force: bool = False, report: Any = print
) -> dict[str, str]:
    names = list(STAGES)
    if only:
        names = [only]
    elif until:
        names = names[: names.index(until) + 1]
    pause = CHECKPOINTS.get(run.info.get("mode", "auto"), ())
    done: dict[str, str] = {}
    for name in names:
        try:
            done[name] = run_stage(run, name, force=force)
        except (BudgetExceeded, CreditError):
            if name == "render" and "report" in names and not only:  # the partial results are worth a report
                try:
                    done["report"] = run_stage(run, "report")
                    report(f"{'report':8} {done['report']} (partial: render stopped for money)")
                except Exception as e:  # the stop for money is the news; a failed report must not hide it
                    report(f"report   failed: {e}")
            raise
        report(f"{name:8} {done[name]}")
        if done[name] == "ran" and name in pause and not only:
            hint = getattr(module(name), "checkpoint_hint", None)
            raise Paused(name, hint(run) if hint else "")
    return done
