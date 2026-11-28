"""Eval `judge-calibration` (spec 04, section 7): the judge's verdicts against human labels.

    dreams eval judge-calibration --dataset DIR [--budget USD]

Dataset layout (what `make_dataset` writes from render folders):
    labels.jsonl                 one dreams.label per line, keyed by the image's sha256
    <shot>/clay.png              the 3D render the paint was painted from
    <shot>/checklist.txt         the shot's checklist, as the judge sees it in a run
    <shot>/checklist.json        {"labels": [...], "faint": [...]}: what the judge's check accepts
    <shot>/paints/*.png          the paints

Each labelled paint is judged with the same card the stage uses (same prompt, so the same prompt hash). A paint counts
as kept when the judge finds no major problem after the loop's own waivers (a missing barely visible item). Metrics:
`core.evals.binary_metrics` (keeps good, passes bad, accuracy), the same two rates when a paint the loop would edit
(up to two fixable object majors) also counts as kept, the score's AUC, and failed calls.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from plan_your_dreams.core import tasks
from plan_your_dreams.core.evals import Eval, binary_metrics, load_labels
from plan_your_dreams.core.runfolder import BudgetExceeded, Run, read_json, sha256_path, write_json
from plan_your_dreams.render import judge

WORKERS = 6


def _paints(dataset: Path) -> dict[str, tuple[Path, Path]]:
    """image sha256 -> (paint, its shot folder)."""
    out = {}
    for p in sorted(dataset.glob("*/paints/*.png")):
        out[sha256_path(p)] = (p, p.parent.parent)
    return out


def auc(scores: list[tuple[float, bool]]) -> float | None:
    """probability that a good image scores higher than a bad one (ties count half)."""
    good = [s for s, t in scores if t]
    bad = [s for s, t in scores if not t]
    if not good or not bad:
        return None
    wins = sum((g > b) + 0.5 * (g == b) for g in good for b in bad)
    return round(wins / (len(good) * len(bad)), 3)


def _reuse(run: Run) -> int:
    """seed this run with the verdicts of earlier runs of this eval next to it. The task cache only answers from
    them when the input hash matches (same paint, clay, checklist, prompt, schema and model), so a rerun after adding
    labels pays only for the new ones."""
    n = 0
    for prev in sorted(run.dir.parent.glob("judge-calibration-*")):
        if prev == run.dir:
            continue
        for sub in ("tasks", "verdicts"):
            for f in (prev / sub).glob("*.json"):
                dst = run.path(sub, f.name)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
                    n += sub == "tasks"
    return n


def run_calibration(run: Run, dataset: Path) -> tuple[dict[str, Any], dict[str, str]]:
    seeded = _reuse(run)
    labels = load_labels(dataset / "labels.jsonl")
    paints = _paints(dataset)
    todo = [(sha, lab, *paints[sha]) for sha, lab in labels.items() if sha in paints]
    missing = len(labels) - len(todo)

    def one(job: tuple) -> tuple[str, dict[str, Any] | None, str]:
        sha, _, paint, shot = job
        meta = read_json(shot / "checklist.json")
        cd = judge.card(
            f"judge-{sha[:16]}",
            (shot / "clay.png").resolve(),
            paint.resolve(),
            (shot / "checklist.txt").resolve(),
            f"verdicts/{sha[:16]}.json",
            set(meta["labels"]),
            set(meta["faint"]),
            stage="eval",
        )
        try:
            return sha, tasks.run_task(run, cd, check=judge.check), shot.name
        except tasks.TaskFailed:
            return sha, None, shot.name

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(one, j) for j in todo]
        stopped = None
        for f in futures:
            try:
                sha, v, shot = f.result()
            except BudgetExceeded as e:
                stopped = str(e)
                continue
            meta = read_json(dataset / shot / "checklist.json")
            good = labels[sha]["verdict"] == "good"
            keep = v is not None and not judge.majors(v, [], meta["faint"])
            status = judge.classify(True, v, [], meta["faint"])  # pass | small (the loop edits it) | big
            rows.append(
                {
                    "sha256": sha,
                    "shot": shot,
                    "label": "good" if good else "bad",
                    "judge": v,
                    "keep": keep,
                    "status": status,
                }
            )
    judged = [r for r in rows if r["judge"] is not None]
    metrics = binary_metrics([(r["keep"], r["label"] == "good") for r in judged])
    fix = binary_metrics([(r["status"] != "big", r["label"] == "good") for r in judged])
    metrics.update(
        keeps_good_or_edits=fix["keeps_good"],
        passes_bad_or_edits=fix["passes_bad"],
        auc_score=auc([(float(r["judge"]["score"]), r["label"] == "good") for r in judged]),
        failed=len(rows) - len(judged),
        unmatched_labels=missing,
        seeded_verdicts=seeded,
        usd_per_image=round(run.spent() / max(1, len(rows)), 4),
    )
    if stopped:
        metrics["stopped_by_budget"] = stopped
    write_json(run.path("rows.json"), rows)
    return metrics, {"judge": judge.prompt_sha256()}


def make_dataset(out: Path, folders: list[tuple[Path, Path]], labels: list[dict[str, Any]]) -> None:
    """write a dataset folder from render folders: folders = [(render/<shot>, its passes clay.png)], labels =
    dreams.label dicts for paints in those folders (keyed by sha256, so file names do not matter)."""
    for folder, clay in folders:
        d = out / folder.name
        (d / "paints").mkdir(parents=True, exist_ok=True)
        shutil.copy2(clay, d / "clay.png")
        for f in ("checklist.txt", "checklist.json"):
            shutil.copy2(folder / f, d / f)
        for p in sorted((folder / "paints").glob("*.png")):
            shutil.copy2(p, d / "paints" / p.name)
    (out / "labels.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labels), "utf-8")


EVALS = {
    "judge-calibration": Eval(
        about="judge verdicts vs human good/bad labels on paints (keeps good, passes bad, score AUC)",
        roles=("judge",),
        run=run_calibration,
        public=False,
    )
}
