"""Plan-reading evals. A dataset is a folder of `<name>.png` + `<name>.truth.json` (drawn by `dreams synth devset`,
or the held-out set from `dreams synth heldout`).

- plan-reading: the whole reading, model cards included (roles plan_triage and plan_text). Paid. Card answers
  are kept in a cache outside the repo (keyed like every card: prompt, image, schema, model), so rerunning after a
  code-only change costs nothing; the result counts cached cards apart and its cost is this run's new spend.
- plan-geometry: the same code with the text taken from the truth file (what a perfect reader returns). Free. It
  separates what the geometry code gets wrong from what the model gets wrong.

Real plans (reader v2, `docs/specs/01-plan-reading.md`), scored with `realscore` against the eval gate:
- plan-real: reader v2 without the verify step, scored after every step (read, frame, walls, openings, rooms,
  checked, plan). The read is one `plan_reader` card per sheet (Opus on the Claude subscription by default), cached
  like every eval card. With DREAMS_PLAN_REPLAY=<tag>, sheets that have `<stem>.reading.<tag>.json` replay that
  reading instead (a reading saved earlier, in page px) and the others are skipped: the code steps then rerun free.
- plan-real-verified: the same plus the verify step (a `plan_verifier` card per round, paid, and re-read cards).
- plan-real-v1: the current reader (plan-reading's cards) scored with the same real-plan metrics, for comparison.
A sheet may carry `<stem>.text.json` (the PDF text layer, [{text, x, y}] in page px) and `<stem>.legend.png`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import traceback
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, Point

from plan_your_dreams.core import openrouter
from plan_your_dreams.core.evals import Eval
from plan_your_dreams.core.runfolder import BudgetExceeded, Run, sha256_path
from plan_your_dreams.core.tasks import TaskFailed
from plan_your_dreams.plan import cards as C
from plan_your_dreams.plan import pipeline as P
from plan_your_dreams.plan import read as R
from plan_your_dreams.plan import realscore as RS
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


# ---- real plans ------------------------------------------------------------------------------------------------------
def real_items(dataset: Path) -> list[dict[str, Any]]:
    """the sheets of a real-plan dataset with their optional text layer, legend and replayed reading."""
    tag = os.environ.get("DREAMS_PLAN_REPLAY")
    out = []
    for png, truth in sheets(dataset):
        d = png.parent
        replay = d / f"{png.stem}.reading.{tag}.json" if tag else None
        if tag and not replay.exists():  # type: ignore[union-attr]
            continue
        out.append(
            {
                "name": png.stem,
                "png": png,
                "truth": truth,
                "text": d / f"{png.stem}.text.json" if (d / f"{png.stem}.text.json").exists() else None,
                "legend": d / f"{png.stem}.legend.png" if (d / f"{png.stem}.legend.png").exists() else None,
                "replay": replay,
            }
        )
    if not out:
        raise FileNotFoundError(f"no sheets to score in {dataset}" + (f" with a {tag} replay" if tag else ""))
    return out


def _cache_in(run: Run, name: str, work: str) -> set[str]:
    cache = CACHE / name
    _copy_tree(cache / "tasks", run.path("tasks"))
    _copy_tree(cache / "work", run.path(work))
    return {p.name for p in run.path("tasks").glob(f"{name}-*.json")} if run.path("tasks").exists() else set()


def _cache_out(run: Run, name: str, work: str) -> None:
    cache = CACHE / name
    for f in run.path("tasks").glob(f"{name}-*.json"):
        t = cache / "tasks" / f.name
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
    for f in run.path(work).glob("*.json"):
        t = cache / "work" / f.name
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)


def _summary(rows: dict[str, dict[str, dict]], order: list[str]) -> dict[str, Any]:
    steps = {k: RS.summarize({n: r[k] for n, r in rows.items() if k in r}) for k in order}
    steps = {k: v for k, v in steps.items() if v.get("n", 0) > v.get("failed", 0)}  # steps some sheet reached
    last = steps.get(order[-1], {})
    return {
        "n": len(rows),
        "gate": last.get("gate"),
        "steps": steps,
        "per_sheet": {n: {k: RS.public(v) for k, v in r.items()} for n, r in rows.items()},
    }


def real_eval(run: Run, items: list[dict[str, Any]], verify: bool = False) -> tuple[dict[str, Any], dict[str, str]]:
    """reader v2 on real sheets, scored after each step. Items as `real_items` gives them: {name, png, truth (a
    truth file), text, legend, replay}. Your own adapter, kept outside the repo, may give `truth_px` (a realscore px
    plan) in place of `truth`, with `annotated`, `region` (the scored box, page px) and `groups` (fixture groups
    scored)."""
    from plan_your_dreams.plan.v2 import pipeline as P2
    from plan_your_dreams.plan.v2 import read as RD

    rows: dict[str, dict[str, dict]] = {}
    reads = {"replayed": 0, "cached": 0, "live": 0}
    extra: dict[str, Any] = {}
    for it in items:
        name = _slug(it["name"])
        work = f"work/plan/{name}"
        tfile = it.get("truth") or {}
        truth = it.get("truth_px") or RS.from_truth(tfile)  # truth_px: a px plan given directly (an adapter)
        ann = it.get("annotated", tfile.get("annotated"))
        groups = it.get("groups") or tfile.get("fixture_groups")
        text = RD.load_text_layer(it.get("text"))
        try:
            gray = V.load_page(it["png"])
            if it.get("replay"):
                rd = json.loads(Path(it["replay"]).read_text(encoding="utf-8"))
                reads["replayed"] += 1
                if verify:
                    page = run.path(work, "page.png")
                    page.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(it["png"], page)
                    _cache_in(run, name, work)
                res = P2.run_code(
                    rd, gray, text, run=run if verify else None, work=work, verify=verify, prefix=f"{name}-"
                )
            else:
                page = run.path(work, "page.png")
                page.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(it["png"], page)
                before = _cache_in(run, name, work)
                calls0 = len(list(run.path("calls").glob("*.json"))) if run.path("calls").exists() else 0
                res = P2.read_plan(
                    run, f"{work}/page.png", work, text_items=text, legend=it.get("legend"), verify=verify,
                    prefix=f"{name}-",
                )  # fmt: skip
                calls1 = len(list(run.path("calls").glob("*.json"))) if run.path("calls").exists() else 0
                reads["cached" if before and calls1 == calls0 else "live"] += 1
            h, w = gray.shape
            row: dict[str, dict] = {}
            for k, x in res.steps.items():
                px = RS.from_plan(x, (w, h)) if k == "plan" else RS.from_reading(x)
                row[k] = RS.score(px, truth, ann, region=it.get("region"), groups=groups)
            # the confirm step, with a user who answers the door and window questions truthfully (the gate counts
            # doors after the confirm step): held entries they would confirm are built, removals they would accept
            # are made; every other question keeps its default
            sim = simulate_answers(res.plan, truth)
            plan_c, *_ = P2.finish(res.measured, res.px_per_m or 100.0, res.left, source=res.plan.get("source"),
                                   scale=res.scale, answers=sim)  # fmt: skip
            row["confirmed"] = RS.score(
                RS.from_plan(plan_c, (w, h)), truth, ann, region=it.get("region"), groups=groups
            )
            row["confirmed"]["answers"] = len(sim)
            row["plan"].update(
                plan_errors=len(checks.plan_errors(res.plan)),
                questions=len(res.plan.get("questions") or []),
                scale_method=res.scale.get("method"),
            )
            rows[it["name"]] = row
            if res.verify:
                extra.setdefault("verify", {})[it["name"]] = res.verify
            # what the model was shown: the sheet file, where ingest cut it, each image's size and hash, so a result
            # shows the eval saw what a user's run sees
            extra.setdefault("ingest", {})[it["name"]] = {
                "sheet_sha256": sha256_path(Path(it["png"])),
                **(res.sheet or {}),
                "inputs": _card_inputs(run, name, verify),
            }
        except BudgetExceeded:
            raise
        except Exception as e:  # one bad sheet must not hide the others
            rows[it["name"]] = {k: {"error": f"{type(e).__name__}: {e}"} for k in P2.STEPS}
            if os.environ.get("DREAMS_DEBUG"):
                traceback.print_exc()
        finally:
            if not it.get("replay") or verify:
                _cache_out(run, name, work)
    out = _summary(rows, P2.STEPS)
    out["reads"] = reads
    out.update(extra)
    return out, {"plan_reader_v2": RD.prompt_sha256()}


def _card_inputs(run: Run, name: str, verify: bool = False) -> dict[str, list[dict]]:
    """card id -> the images it showed the model: [{file, sha256 (first 16), size}]. Only the cards this path runs
    (the tasks folder can hold cards of other runs from the cache)."""
    out: dict[str, list[dict]] = {}
    kinds = ("triage", "read", "closeup", "interpret", *(("verify", "reread") if verify else ()))
    for f in sorted(run.path("tasks").glob(f"{name}-*.json")) if run.path("tasks").exists() else []:
        if not f.stem[len(name) + 1 :].rstrip("0123456789").startswith(kinds):
            continue
        card = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for i in card.get("inputs") or []:
            p = run.path(i["path"])
            if p.exists() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                rows.append({"file": p.name, "sha256": sha256_path(p)[:16], **openrouter.image_size(p)})
        if rows:
            out[f.stem] = rows
    return out


def simulate_answers(plan: dict, truth: dict) -> dict[str, str]:
    """a truthful user's answers to the plan's door and window questions, from the truth (page px): a held door is
    confirmed when a true door is within 0.5 m, a proposed door removal accepted when none is; a held window is
    confirmed when true glazing is within 0.3 m."""
    ppm = float(truth["px_per_m"])
    tdoors = [o["at"] for o in truth["doors"] if o["kind"] in RS.DOORS]
    glass = [LineString([w["a"], w["b"]]) for w in truth["windows"]]
    out: dict[str, str] = {}
    for q in plan.get("questions") or []:
        prop = q.get("proposal") or {}
        item = prop.get("item")
        if not isinstance(item, dict):
            continue
        if prop.get("list") == "doors" and item.get("at") is not None:
            near = any(math.dist(item["at"][:2], t) <= 0.5 * ppm for t in tdoors)
            if prop.get("action") == "remove":
                out[q["id"]] = "keep it" if near else "remove it"
            else:
                out[q["id"]] = "yes" if near else "no"
        elif prop.get("list") == "windows" and item.get("a") is not None and item.get("b") is not None:
            mid = Point((item["a"][0] + item["b"][0]) / 2, (item["a"][1] + item["b"][1]) / 2)
            near = any(g.distance(mid) <= 0.3 * ppm for g in glass)
            if prop.get("action") == "remove":
                out[q["id"]] = "keep it" if near else "remove it"
            else:
                out[q["id"]] = "yes" if near else "no"
    return out


def _real(run: Run, dataset: Path) -> tuple[dict[str, Any], dict[str, str]]:
    return real_eval(run, real_items(dataset), verify=False)


def _real_verified(run: Run, dataset: Path) -> tuple[dict[str, Any], dict[str, str]]:
    return real_eval(run, real_items(dataset), verify=True)


def v1_eval(run: Run, items: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, str]]:
    """the current reader on real sheets with the real-plan metrics (one step: its plan.json)."""
    rows: dict[str, dict[str, dict]] = {}
    for it in items:
        name = _slug(it["name"])
        work = f"work/plan/{name}"
        page = run.path(work, "page.png")
        page.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["png"], page)
        _cache_in(run, name, work)
        try:
            res = P.read_plan(run, f"{work}/page.png", work, prefix=f"{name}-", symbols=False)
            gray = V.load_page(it["png"])
            h, w = gray.shape
            px = RS.from_plan(res.reading.plan, (w, h))
            row = RS.score(px, RS.from_truth(it["truth"]), it["truth"].get("annotated"))
            row["plan_errors"] = len(checks.plan_errors(res.reading.plan))
            rows[it["name"]] = {"plan": row}
        except BudgetExceeded:
            raise
        except Exception as e:
            rows[it["name"]] = {"plan": {"error": f"{type(e).__name__}: {e}"}}
            if os.environ.get("DREAMS_DEBUG"):
                traceback.print_exc()
        finally:
            _cache_out(run, name, work)
    return _summary(rows, ["plan"]), C.prompt_hashes()


def _real_v1(run: Run, dataset: Path) -> tuple[dict[str, Any], dict[str, str]]:
    # the cached plan-reading answers were made through OpenRouter; a card's input hash includes its executor, so
    # triage stays there (it is a Claude model, which would otherwise default to the subscription) to reuse them
    os.environ.setdefault("DREAMS_EXECUTOR_PLAN_TRIAGE", "openrouter")
    return v1_eval(run, real_items(dataset))


EVALS = {
    "plan-reading": Eval(
        about="plan sheets -> plan.json with the model cards; wall IoU, openings, door swings, scale, rooms (paid)",
        roles=("plan_triage", "plan_text"),
        run=_reading,
    ),
    "plan-real": Eval(
        about="reader v2 on real plans, scored after each step against the eval gate (Opus read on subscription)",
        roles=("plan_reader",),
        run=_real,
    ),
    "plan-real-verified": Eval(
        about="reader v2 with the verify step (redraw compared by a second model, targeted re-reads; paid)",
        roles=("plan_reader", "plan_verifier"),
        run=_real_verified,
    ),
    "plan-real-v1": Eval(
        about="the current reader (plan-reading cards) on real plans with the real-plan metrics, for comparison",
        roles=("plan_triage", "plan_text"),
        run=_real_v1,
    ),
    "plan-geometry": Eval(
        about="the plan-reading geometry with the drawn text as truth (free): what code alone gets right",
        roles=(),
        run=_geometry,
    ),
}
