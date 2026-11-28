"""Plan-reading evals. A dataset is a folder of `<name>.png` + `<name>.truth.json` (drawn by `dreams synth devset`,
or the held-out set from `dreams synth heldout`).

- plan-reading: the whole reading, model cards included (roles plan_triage and plan_reader). Paid. Card answers
  are kept in a cache outside the repo (keyed like every card: prompt, image, schema, model), so rerunning after a
  code-only change costs nothing; the result counts cached cards apart and its cost is this run's new spend.
- plan-geometry: the same code with the text taken from the truth file (what a perfect reader returns). Free. It
  separates what the geometry code gets wrong from what the model gets wrong.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import traceback
from pathlib import Path
from typing import Any

from plan_your_dreams.core.evals import Eval
from plan_your_dreams.core.runfolder import BudgetExceeded, Run
from plan_your_dreams.core.tasks import TaskFailed
from plan_your_dreams.plan import cards as C
from plan_your_dreams.plan import pipeline as P
from plan_your_dreams.plan import read as R
from plan_your_dreams.plan import score as S
from plan_your_dreams.plan import vision as V
from plan_your_dreams.spec import checks

CACHE = Path(os.environ.get("DREAMS_EVAL_CACHE", Path.home() / ".cache" / "plan-your-dreams" / "eval-cards"))


def sheets(dataset: Path) -> list[tuple[Path, dict]]:
    out = []
    for png in sorted(Path(dataset).glob("*.png")):
        t = png.with_suffix(".truth.json")
        if t.exists():
            out.append((png, json.loads(t.read_text(encoding="utf-8"))))
    if not out:
        raise FileNotFoundError(f"no <name>.png + <name>.truth.json pairs in {dataset}")
    return out


def _slug(stem: str) -> str:
    s = "".join(c if c.isalnum() or c in "-_" else "-" for c in stem.lower())
    return s if s[0].isalnum() else f"s{s}"


def _row(plan: dict, truth: dict, res: P.Result) -> dict[str, Any]:
    row = S.score(plan, truth["plan"], truth.get("px_per_m"))
    row["plan_errors"] = len(checks.plan_errors(plan))
    row["scale_method"] = res.reading.scale.method
    row["removed_by_repair"] = len(res.removed)
    return row


def text_metrics(text: Any, truth: dict, m: Any) -> dict[str, Any]:
    """how much of the drawn text the model read: room labels (position within 40 px and the same kind) and
    dimensions (within 25 px, value within 1%). Positions are compared in the deskewed page."""
    t = truth.get("text")
    if not t:
        return {}
    rooms = [(R._move(m, tuple(r["at_px"])), r["kind"]) for r in t["rooms"]]
    dims = [(R._move(m, tuple(d["at_px"])), d["value_m"]) for d in t["dims"]]
    got_r = sum(any(math.dist(p, r["at"]) < 40 and r["kind"] == k for r in text.rooms) for p, k in rooms)
    near_r = sum(any(math.dist(p, r["at"]) < 40 for r in text.rooms) for p, _ in rooms)
    got_d = sum(
        any(math.dist(p, d["at"]) < 25 and abs(d["value_m"] - v) <= 0.01 * v for d in text.dims) for p, v in dims
    )
    return {
        "labels_true": len(rooms),
        "labels_read": near_r,
        "labels_kind_right": got_r,
        "labels_extra": max(0, len(text.rooms) - near_r),
        "dims_true": len(dims),
        "dims_read": got_d,
    }


def _geometry(run: Run, dataset: Path) -> tuple[dict[str, Any], dict[str, str]]:
    rows: dict[str, Any] = {}
    for png, truth in sheets(dataset):
        if not truth.get("text"):
            continue
        try:
            res = P.read_plan_offline(V.load_page(png), R.region_from_truth(truth), R.text_from_truth(truth))
            rows[png.stem] = _row(res.reading.plan, truth, res)
        except Exception as e:  # one bad sheet must not hide the others
            rows[png.stem] = {"error": f"{type(e).__name__}: {e}"}
    return {**S.summarize(rows), "per_sheet": rows}, {}


def _copy_tree(src: Path, dst: Path) -> int:
    n = 0
    if not src.exists():
        return 0
    for f in src.rglob("*"):
        if f.is_file():
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            n += 1
    return n


def _reading(run: Run, dataset: Path) -> tuple[dict[str, Any], dict[str, str]]:
    rows: dict[str, Any] = {}
    cached = 0
    for png, truth in sheets(dataset):
        name = _slug(png.stem)
        work = f"work/plan/{name}"
        cache = CACHE / name  # sheet names are unique across sets; a stale answer fails its input hash
        page = run.path(work, "page.png")
        page.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, page)
        # cached cards come back only when their input hash still matches (core.tasks checks it)
        _copy_tree(cache / "tasks", run.path("tasks"))
        _copy_tree(cache / "work", run.path(work))
        before = {p.name for p in run.path("tasks").glob(f"{name}-*.json")} if run.path("tasks").exists() else set()
        spent0 = run.spent()
        try:
            res = P.read_plan(run, f"{work}/page.png", work, prefix=f"{name}-", symbols=False)
            row = _row(res.reading.plan, truth, res)
            row.update(text_metrics(res.text, truth, res.matrix))
            row["cost_usd"] = round(run.spent() - spent0, 5)
            rows[png.stem] = row
        except BudgetExceeded:
            raise
        except (TaskFailed, Exception) as e:
            rows[png.stem] = {"error": f"{type(e).__name__}: {e}"}
            if os.environ.get("DREAMS_DEBUG"):
                traceback.print_exc()
        if run.spent() == spent0 and before:
            cached += 1
        for f in run.path("tasks").glob(f"{name}-*.json"):
            t = cache / "tasks" / f.name
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
        for f in run.path(work).glob("*.json"):
            t = cache / "work" / f.name
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
    summary = S.summarize(rows)
    ok = [r for r in rows.values() if "error" not in r and "labels_true" in r]
    if ok:
        lt, dt = sum(r["labels_true"] for r in ok), sum(r["dims_true"] for r in ok)
        summary["text"] = {
            "label_recall": round(sum(r["labels_read"] for r in ok) / lt, 4) if lt else None,
            "label_kind_accuracy": round(
                sum(r["labels_kind_right"] for r in ok) / max(1, sum(r["labels_read"] for r in ok)), 4
            ),
            "extra_labels": sum(r["labels_extra"] for r in ok),
            "dim_recall": round(sum(r["dims_read"] for r in ok) / dt, 4) if dt else None,
        }
    summary["sheets_answered_from_cache"] = cached
    return {**summary, "per_sheet": rows}, C.prompt_hashes()


EVALS = {
    "plan-reading": Eval(
        about="plan sheets -> plan.json with the model cards; wall IoU, openings, door swings, scale, rooms (paid)",
        roles=("plan_triage", "plan_reader"),
        run=_reading,
    ),
    "plan-geometry": Eval(
        about="the plan-reading geometry with the drawn text as truth (free): what code alone gets right",
        roles=(),
        run=_geometry,
    ),
}
