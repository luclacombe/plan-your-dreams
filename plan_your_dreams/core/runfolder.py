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


class BudgetExceeded(RuntimeError):
    pass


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
    return json.loads(Path(path).read_text(encoding="utf-8"))


# money is guarded per folder, shared by every Run object and thread in this process
_GUARDS: dict[Path, tuple[threading.Lock, list[float]]] = {}
_GUARDS_LOCK = threading.Lock()


def _guard(folder: Path) -> tuple[threading.Lock, list[float]]:
    with _GUARDS_LOCK:
        return _GUARDS.setdefault(folder, (threading.Lock(), [0.0]))


class Run:
    def __init__(self, path: Path | str):
        self.dir = Path(path).resolve()

    # ---- files
    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def exists(self, name: str) -> bool:
        return self.path(SPEC_FILES.get(name, name)).exists()

    def load(self, name: str) -> Any:
        """a spec by name (plan, shots ...) or a json file by relative path; spec files are validated."""
        p = self.path(SPEC_FILES.get(name, name))
        obj = read_json(p)
        return spec.validate(obj, what=str(p)) if isinstance(obj, dict) and "schema" in obj else obj

    def save(self, name: str, obj: Any) -> None:
        if isinstance(obj, dict) and "schema" in obj:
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
    def stage(self, name: str, inputs: list[str], outputs: list[str], force: bool = False) -> Iterator[bool]:
        """run a stage under the protocol. Yields False when the stage must not run.

        - Outputs that exist but were not written by this stage (provided by hand, e.g. from an example) are used
          as they are: the stage is marked done with the note 'provided'.
        - An output this stage wrote and someone edited since is kept when the stage's inputs are unchanged (the
          edit is a correction; later stages see it as a changed input). When the inputs changed too, the edit
          and a fresh run conflict: HandEdited, unless force.
        - Input and output hashes are recorded, so later stages can be reported stale.
        """
        prev = self.info.get("stages", {}).get(name, {})
        written = prev.get("outputs", {})
        existing = [o for o in outputs if self.path(o).exists()]
        if not force and existing:
            edited = [o for o in existing if o in written and written[o] != sha256_path(self.path(o))]
            if edited:
                if self._hashes(inputs) != prev.get("inputs", {}):
                    raise HandEdited(
                        f"{name}: {', '.join(edited)} was edited by hand and the stage's inputs "
                        "changed too; rerun with --force to replace the edit, or revert it"
                    )
                self._update_stage(
                    name, status="done", note=f"hand-edited, kept: {', '.join(edited)}", outputs=self._hashes(outputs)
                )
                yield False
                return
            if len(existing) == len(outputs) and not any(o in written for o in existing):
                self._update_stage(
                    name, status="done", note="provided", inputs=self._hashes(inputs), outputs=self._hashes(outputs)
                )
                yield False
                return
        self._update_stage(name, status="running", note="", inputs=self._hashes(inputs))
        try:
            yield True
        except BaseException as e:
            self._update_stage(name, status="failed", note=f"{type(e).__name__}: {e}"[:300])
            raise
        self._update_stage(name, status="done", outputs=self._hashes(outputs))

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
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def spent(self) -> float:
        """real cost where OpenRouter reported it, the estimate where it did not."""
        return sum(r["usd"] if r.get("usd") is not None else r.get("usd_estimate", 0.0) for r in self._ledger_lines())

    def budget_left(self) -> float | None:
        b = self.info.get("budget_usd")
        return None if b is None else b - self.spent()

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
        info["budget_usd"] = budget
    run.save("run.json", info)
    return run
