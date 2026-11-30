"""The run folder: everything for one plan, as files, plus the stage protocol and the money guard.

Layout (docs/CONTRACTS.md has the full table): run.json, input/, plan.json, site.json, style.json, furnish.json,
shots.json, build/, passes/<shot>/, render/<shot>/, tasks/, calls/, report/, ledger.jsonl, and work/<stage>/ for
diagnostics a stage does not declare as outputs (overlays, contact sheets, dry runs), so they never change the
hashes that decide whether a stage is up to date.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from plan_your_dreams import spec

SPEC_FILES = {
    "plan": "plan.json",
    "site": "site.json",
    "style": "style.json",
    "furnish": "furnish.json",
    "shots": "shots.json",
}


DEFAULT_BUDGET = 3.0  # USD a new run may spend unless the caller says otherwise (`dreams new --no-budget` lifts it)


class BudgetExceeded(RuntimeError):
    pass


def check_budget(usd: Any) -> float:
    """a budget is a finite number of USD, 0 or more; NaN and infinity would silently switch the cap off."""
    if isinstance(usd, bool) or not isinstance(usd, int | float) or not math.isfinite(usd) or usd < 0:
        raise spec.SpecError("budget", [f"must be a finite number of USD, 0 or more, not {usd!r}"])
    return float(usd)


class InputError(ValueError):
    """what the user gave cannot be used (an unreadable plan file, a page or a shot that is not there): exit code 2."""


class HandEdited(RuntimeError):
    """a stage must rerun (its inputs changed) but an output it wrote was edited by hand since."""


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(p: Path) -> str:
    """hash of a file, or of a folder's files (relative path + content), so a folder output can be tracked too."""
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(f.relative_to(p).as_posix().encode() + b"\0" + sha256_path(f).encode())
    return h.hexdigest()


def write_json(path: Path | str, obj: Any) -> None:
    """atomic write: a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path | str) -> Any:
    """a JSON file; one that is not valid JSON raises SpecError naming the file (exit 5), not a bare parse error."""
    p = Path(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise spec.SpecError(str(p), [f"not valid JSON: {e}"]) from e


# money is guarded per folder, shared by every Run object and thread in this process
_GUARDS: dict[Path, tuple[threading.Lock, list[float]]] = {}
_GUARDS_LOCK = threading.Lock()


def _guard(folder: Path) -> tuple[threading.Lock, list[float]]:
    with _GUARDS_LOCK:
        return _GUARDS.setdefault(folder, (threading.Lock(), [0.0]))


def _spec_kind(name: str) -> str | None:
    """'plan' or 'plan.json' -> 'plan'; None for any other file."""
    return name if name in SPEC_FILES else next((k for k, f in SPEC_FILES.items() if f == name), None)


class Run:
    def __init__(self, path: Path | str):
        self.dir = Path(path).resolve()

    # ---- files
    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def rel(self, p: str | Path) -> str:
        """a file as a call record names it: relative to this run folder when it is inside, else just its file
        name, so a record that gets shared carries no local folder or user name."""
        q = Path(p).resolve()
        return q.relative_to(self.dir).as_posix() if q.is_relative_to(self.dir) else q.name

    def exists(self, name: str) -> bool:
        return self.path(SPEC_FILES.get(name, name)).exists()

    def load(self, name: str) -> Any:
        """a spec by name (plan, shots ...) or a json file by relative path. The five spec files are always checked
        against their own schema, with or without a "schema" key, so a hand-made file cannot skip the contract."""
        p = self.path(SPEC_FILES.get(name, name))
        obj = read_json(p)
        if kind := _spec_kind(name):
            return spec.validate(obj, kind, what=str(p))
        return spec.validate(obj, what=str(p)) if isinstance(obj, dict) and "schema" in obj else obj

    def save(self, name: str, obj: Any) -> None:
        if kind := _spec_kind(name):
            spec.validate(obj, kind, what=name)
        elif isinstance(obj, dict) and "schema" in obj:
            spec.validate(obj, what=name)
        write_json(self.path(SPEC_FILES.get(name, name)), obj)

    # ---- run.json
    @property
    def info(self) -> dict[str, Any]:
        p = self.path("run.json")
        if not p.exists():
            raise FileNotFoundError(f"not a run folder (no run.json): {self.dir}")
        return read_json(p)

    @property
    def executor(self) -> str:
        return self.info.get("executor", "openrouter")

    def _update_stage(self, name: str, **fields: Any) -> None:
        info = self.info
        st = info.setdefault("stages", {}).setdefault(name, {"status": "pending"})
        st.update(fields, at=now())
        self.save("run.json", info)

    @contextmanager
    def stage(
        self, name: str, inputs: list[str], outputs: list[str], force: bool = False, partial: bool = False
    ) -> Iterator[bool]:
        """run a stage under the protocol. Yields False when the stage must not run.

        Only a stage that never ran or finished cleanly can be skipped; after a stop (running, waiting for the
        host, failed) it always runs again, so a half-written output is never mistaken for a finished one.
        - Outputs that exist but were not written by this stage (copied from an example, written by hand) are used
          as they are: the stage is marked done with the note 'provided', and those outputs are protected.
        - An output the stage wrote and someone edited since is kept when the stage's inputs are unchanged (the
          edit is a correction; later stages see a changed input), and becomes protected.
        - A stage that must run but would replace a protected output refuses (HandEdited) unless force.
        - Input hashes are recorded when the stage finishes, with the output hashes, so later stages can be
          reported stale. A partial run (part of the shots) is recorded as pending, never done.
        """
        prev = self.info.get("stages", {}).get(name, {})
        clean = prev.get("status") in (None, "done")
        written, protected = prev.get("outputs", {}), set(prev.get("protected", []))
        existing = [o for o in outputs if self.path(o).exists()]
        ins = self._hashes(inputs)
        if not force and clean and existing:
            edited = [o for o in existing if o in written and written[o] != sha256_path(self.path(o))]
            if edited and ins == prev.get("inputs", {}):
                self._update_stage(
                    name,
                    status="done",
                    note=f"hand-edited, kept: {', '.join(edited)}",
                    outputs=self._hashes(outputs),
                    protected=sorted(protected | set(edited)),
                )
                yield False
                return
            if not edited and len(existing) == len(outputs) and not any(o in written for o in existing):
                self._update_stage(
                    name,
                    status="done",
                    note="provided",
                    inputs=ins,
                    outputs=self._hashes(outputs),
                    protected=sorted(outputs),
                )
                yield False
                return
            foreign = {o for o in existing if o not in written}  # someone else's file in this stage's place
            mine = protected | set(edited) | foreign
            if mine & set(existing):
                raise HandEdited(
                    f"{name}: {', '.join(sorted(mine & set(existing)))} was provided or edited by hand and the "
                    "stage's inputs changed; rerun with --force to replace it, or delete it"
                )
        self._update_stage(name, status="running", note="partial" if partial else "")
        try:
            yield True
        except BaseException as e:
            waiting = getattr(e, "waits_for_host", False)
            self._update_stage(name, status="pending" if waiting else "failed", note=f"{type(e).__name__}: {e}"[:300])
            raise
        if partial:
            self._update_stage(name, status="pending", note="partial run: run the stage in full to finish it")
        else:
            # an input the stage itself created while it ran (a task answer) is recorded as it ended, so the stage is
            # up to date right after it finishes and an edit of that file later is seen as a change
            ins = {**self._hashes(inputs), **ins}
            self._update_stage(name, status="done", note="", inputs=ins, outputs=self._hashes(outputs), protected=[])

    def _hashes(self, files: list[str]) -> dict[str, str]:
        return {f: sha256_path(self.path(f)) for f in files if self.path(f).exists()}

    def stale(self) -> dict[str, list[str]]:
        """stage -> inputs that changed since the stage last ran."""
        out = {}
        for name, st in self.info.get("stages", {}).items():
            if st.get("status") != "done":
                continue
            changed = [
                f
                for f, h in st.get("inputs", {}).items()
                if not self.path(f).exists() or sha256_path(self.path(f)) != h
            ]
            if changed:
                out[name] = changed
        return out

    # ---- money
    def _ledger_lines(self) -> list[dict[str, Any]]:
        p = self.path("ledger.jsonl")
        if not p.exists():
            return []
        out = []
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise spec.SpecError(f"{p}:{n}", [f"not valid JSON: {e}"]) from e
        return out

    def spent(self) -> float:
        """real cost where OpenRouter reported it, the estimate where it did not."""
        return sum(r["usd"] if r.get("usd") is not None else r.get("usd_estimate", 0.0) for r in self._ledger_lines())

    def budget_left(self) -> float | None:
        b = self.info.get("budget_usd")
        return None if b is None else check_budget(b) - self.spent()

    def set_budget(self, usd: float) -> None:
        """a new cap for the run's model calls (the run's own run.json, validated)."""
        info = self.info
        info["budget_usd"] = check_budget(usd)
        self.save("run.json", info)

    def reserve(self, usd: float) -> None:
        """reserve an estimated cost before a paid call; raises BudgetExceeded when it would not fit.
        Thread-safe, so parallel paints cannot overshoot together."""
        lock, reserved = _guard(self.dir)
        with lock:
            left = self.budget_left()
            if left is not None and left - reserved[0] < usd:
                raise BudgetExceeded(
                    f"run budget ${self.info['budget_usd']:.2f} reached "
                    f"(spent ${self.spent():.2f}, ${reserved[0]:.2f} in flight)"
                )
            reserved[0] += usd

    def settle(self, reserved_usd: float, record: dict[str, Any]) -> None:
        """release a reservation and append the real cost to the ledger."""
        lock, reserved = _guard(self.dir)
        with lock:
            reserved[0] = max(0.0, reserved[0] - reserved_usd)
            with self.path("ledger.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": now(), **record}) + "\n")


def new_run(
    path: Path | str,
    plan: str | None = None,
    brief: str | None = None,
    refs: tuple[str, ...] = (),
    budget: float | None = None,
    mode: str = "auto",
    executor: str = "openrouter",
    from_dir: str | None = None,
) -> Run:
    """create a run folder. from_dir copies spec files (plan.json ...) and plan.png / brief.md from an example."""
    run = Run(path)
    if budget is not None:
        check_budget(budget)
    if run.path("run.json").exists():
        raise FileExistsError(f"run folder already exists: {run.dir}")
    run.dir.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Any] = {}
    if from_dir:
        src = Path(from_dir)
        for f in SPEC_FILES.values():
            if (src / f).exists():
                shutil.copy2(src / f, run.path(f))
        plan = plan or next((str(p) for p in (src / "plan.png", src / "plan.pdf") if p.exists()), None)
        brief = brief or (str(src / "brief.md") if (src / "brief.md").exists() else None)
    if plan:
        dst = run.path("input", "plan" + Path(plan).suffix.lower())
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plan, dst)
        inputs.update(plan=dst.relative_to(run.dir).as_posix(), plan_name=Path(plan).name)
    if brief:
        dst = run.path("input", "brief.md")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(brief, dst)
        inputs["brief"] = dst.relative_to(run.dir).as_posix()
    if refs:
        inputs["refs"] = []
        for r in refs:
            dst = run.path("input", "refs", Path(r).name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r, dst)
            inputs["refs"].append(dst.relative_to(run.dir).as_posix())
    info: dict[str, Any] = {
        "schema": spec.tag("run"),
        "id": run.dir.name,
        "created": now(),
        "mode": mode,
        "executor": executor,
        "inputs": inputs,
        "stages": {},
    }
    if budget is not None:
        info["budget_usd"] = check_budget(budget)
    run.save("run.json", info)
    return run
