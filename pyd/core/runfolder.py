"""A run folder holds everything for one plan: inputs, specs, build, passes, renders, report, cost ledger.

Layout (docs/CONTRACTS.md has the full table):
  run.json  input/  plan.json site.json style.json furnish.json shots.json  build/  passes/<shot>/
  render/<shot>/  tasks/  report/  ledger.jsonl
"""
import datetime as dt
import json
import os
import shutil
from pathlib import Path

from pyd import spec

STAGES = ["read-plan", "design", "cameras", "build", "render", "report"]
SPEC_FILES = {"plan": "plan.json", "site": "site.json", "style": "style.json", "furnish": "furnish.json",
              "shots": "shots.json"}


class BudgetExceeded(RuntimeError):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write_json(path, obj):
    """atomic write: a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


class Run:
    def __init__(self, path):
        self.dir = Path(path).resolve()

    # ---- files
    def path(self, *parts):
        return self.dir.joinpath(*parts)

    def exists(self, name):
        return self.path(SPEC_FILES.get(name, name)).exists()

    def load(self, name, validate=True):
        """load a spec by name (plan, shots, ...) or any json file by relative path."""
        p = self.path(SPEC_FILES.get(name, name))
        obj = json.loads(p.read_text())
        return spec.validate(obj) if validate and isinstance(obj, dict) and "schema" in obj else obj

    def save(self, name, obj, validate=True):
        if validate and isinstance(obj, dict) and "schema" in obj:
            spec.validate(obj)
        write_json(self.path(SPEC_FILES.get(name, name)), obj)

    # ---- state
    @property
    def info(self):
        p = self.path("run.json")
        return json.loads(p.read_text()) if p.exists() else {"schema": "pyd.run/0.1", "id": self.dir.name}

    def stage(self, name, status, note=""):
        info = self.info
        info.setdefault("stages", {})[name] = {"status": status, "at": now(), **({"note": note} if note else {})}
        self.save("run.json", info)

    # ---- money
    def spent(self):
        p = self.path("ledger.jsonl")
        if not p.exists():
            return 0.0
        return sum(json.loads(l).get("usd") or 0 for l in p.read_text().splitlines() if l.strip())

    def budget_left(self):
        b = self.info.get("budget_usd")
        return None if b is None else b - self.spent()

    def check_budget(self, need=0.0):
        left = self.budget_left()
        if left is not None and left < need:
            raise BudgetExceeded(f"run budget ${self.info['budget_usd']:.2f} reached (spent ${self.spent():.2f})")

    def charge(self, rec):
        Ledger(self.path("ledger.jsonl")).add(rec)


class Ledger:
    """append-only cost log, one JSON line per paid call."""

    def __init__(self, path):
        self.path = Path(path)

    def add(self, rec):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"ts": now(), **rec}) + "\n")


def new_run(path, plan=None, brief=None, refs=(), budget=None, mode="auto", from_dir=None):
    """create a run folder. from_dir: copy spec files (plan.json ...) and plan.png / brief.md from an example."""
    run = Run(path)
    run.dir.mkdir(parents=True, exist_ok=True)
    inputs = {}
    if from_dir:
        src = Path(from_dir)
        for f in SPEC_FILES.values():
            if (src / f).exists():
                shutil.copy2(src / f, run.path(f))
        plan = plan or next((str(p) for p in (src / "plan.png", src / "plan.pdf") if p.exists()), None)
        brief = brief or (str(src / "brief.md") if (src / "brief.md").exists() else None)
    for key, src in (("plan", plan), ("brief", brief)):
        if src:
            dst = run.path("input", Path(src).name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            inputs[key] = str(dst.relative_to(run.dir))
    if refs:
        inputs["refs"] = []
        for r in refs:
            dst = run.path("input", "refs", Path(r).name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r, dst)
            inputs["refs"].append(str(dst.relative_to(run.dir)))
    info = {"schema": "pyd.run/0.1", "id": run.dir.name, "created": now(), "mode": mode, "inputs": inputs,
            "stages": {s: {"status": "pending"} for s in STAGES}}
    if budget is not None:
        info["budget_usd"] = budget
    run.save("run.json", info)
    return run
