"""Evals: every measured model role has an eval that says how well its model and prompt do on a fixed dataset.

A component registers its evals in `<package>/evals.py` as `EVALS = {name: Eval(...)}`. `dreams eval <name>
--dataset <dir>` runs one and writes a result file (schema dreams.eval) that pins what was measured: git commit
and whether the tree was dirty, the dataset's content hash, the models, the executor each measured role ran on
(OpenRouter or a subscription CLI), prompt hashes, the metrics and the cost.
A result is only comparable with another one when those match, which is the point of recording them.

Human labels (labels.jsonl, one dreams.label per line) are keyed by the image's sha256, not its path, so a label
survives renames and can never silently attach to a different image.
"""

from __future__ import annotations

import importlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core import executors
from plan_your_dreams.core.models import ROLES, role
from plan_your_dreams.core.runfolder import Run, new_run, now, sha256_path, write_json

PACKAGES = ("plan", "render")  # the packages with an evals.py
REPO = Path(__file__).resolve().parents[2]
DEFAULT_BUDGET = 1.0  # USD an eval may spend unless `dreams eval --no-budget` lifts the cap


@dataclass(frozen=True)
class Eval:
    """run(run, dataset_dir) -> (metrics, prompt hashes). The eval spends through `run`, so its budget and call
    records work like any pipeline run; roles lists the model roles it measures."""

    about: str
    roles: tuple[str, ...]
    run: Callable[[Run, Path], tuple[dict[str, Any], dict[str, str]]]
    public: bool = True  # False: the dataset is private; only the numbers may be published


def registry() -> dict[str, Eval]:
    out: dict[str, Eval] = {}
    for pkg in PACKAGES:
        out.update(importlib.import_module(f"plan_your_dreams.{pkg}.evals").EVALS)
    return out


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()

    return {"sha": git("rev-parse", "HEAD") or "unknown", "dirty": bool(git("status", "--porcelain"))}


def run_eval(
    name: str,
    dataset: Path,
    root: Path = Path("evals"),
    budget: float | None = None,
    public: bool | None = None,
    notes: str = "",
) -> tuple[dict[str, Any], Path]:
    ev = registry().get(name)
    if ev is None:
        raise KeyError(f"no eval named {name!r}; known: {', '.join(sorted(registry())) or 'none'}")
    dataset = Path(dataset).resolve()
    base = stamp = now().replace(":", "").replace("+0000", "Z")
    for i in range(2, 100):  # two evals started in the same second get their own folders (mkdir is atomic)
        try:
            (Path(root) / "runs" / f"{name}-{stamp}").mkdir(parents=True)
            break
        except FileExistsError:
            stamp = f"{base}-{i}"
    work = new_run(Path(root) / "runs" / f"{name}-{stamp}", budget=budget)
    metrics, prompts = ev.run(work, dataset)
    result = {
        "schema": spec.tag("eval"),
        "name": name,
        "created": now(),
        "git": git_state(),
        "dataset": {
            "name": dataset.name,
            "sha256": sha256_path(dataset),
            # the eval reports how many items it measured; else count the dataset's top-level entries
            "n": int(metrics.get("n", sum(1 for p in dataset.iterdir() if not p.name.startswith(".")))),
            "public": ev.public if public is None else public,
        },
        "models": {r: role(r).model for r in ev.roles if r in ROLES},
        "executors": {r: executors.executor_of(r) for r in ev.roles if r in ROLES},
        "prompts": prompts,
        "metrics": metrics,
        "cost_usd": round(work.spent(), 4),
        "notes": notes,
    }
    spec.validate(result, "eval")
    path = Path(root) / "results" / name / f"{stamp}.json"
    write_json(path, result)
    return result, path


# ---- human labels --------------------------------------------------------------------------------------------------
def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    """image sha256 -> latest label; later lines win, so a relabel is an append."""
    out: dict[str, dict[str, Any]] = {}
    if not Path(path).exists():
        return out
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            lab = spec.validate(json.loads(line), "label", what=f"{path}:{n}")
            out[lab["image_sha256"]] = lab
    return out


def add_label(
    path: Path, image: Path, verdict: str, *, shot: str = "", run: str = "", notes: str = "", labeller: str = ""
) -> dict[str, Any]:
    if not Path(image).is_file():
        raise FileNotFoundError(f"no such image: {image}")
    lab = {
        "schema": spec.tag("label"),
        "image_sha256": sha256_path(Path(image)),
        "image": str(image),
        "shot": shot,
        "run": run,
        "verdict": verdict,
        "notes": notes,
        "labeller": labeller,
        "ts": now(),
    }
    spec.validate(lab, "label")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    return lab


def binary_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """(predicted_good, labelled_good) pairs -> the judge metrics that matter here: how many good images it
    keeps (recall on good) and how many bad ones it lets through (false pass rate)."""
    tp = sum(p and t for p, t in pairs)
    fp = sum(p and not t for p, t in pairs)
    good = sum(t for _, t in pairs)
    bad = len(pairs) - good
    return {
        "n": len(pairs),
        "good": good,
        "bad": bad,
        "keeps_good": round(tp / good, 3) if good else None,
        "passes_bad": round(fp / bad, 3) if bad else None,
        "accuracy": round(sum(p == t for p, t in pairs) / len(pairs), 3) if pairs else None,
    }
