"""What the report shows, read once from the run folder so the PDF and the review page always agree.

Reads only files: `shots.json`, `plan.json`, `style.json`, `render/<shot>/result.json`, `ledger.jsonl` and the
timestamps in `run.json`. A shot with no `result.json` is shown as not rendered, never skipped.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plan_your_dreams import spec
from plan_your_dreams.core.runfolder import Run, read_json

UNCALIBRATED = (
    "The judge that checked these images is not calibrated: its model and prompt have not been compared with enough "
    "human labels yet, so a pass means the automatic judge found no major problem, not a measured accuracy."
)


@dataclass
class Shot:
    n: int  # 1-based, the number on the plan
    shot: dict[str, Any]
    room_name: str
    result: dict[str, Any] | None
    render_dir: Path
    clay: Path | None

    @property
    def id(self) -> str:
        return self.shot["id"]

    @property
    def outcome(self) -> str:
        return self.result["outcome"] if self.result else "missing"

    @property
    def chosen_path(self) -> Path | None:
        """the image to show: the chosen paint, or none when the shot has no usable paint."""
        if not self.result or not self.result.get("chosen"):
            return None
        p = self.render_dir / self.result["chosen"]
        return p if p.exists() else None


@dataclass
class Data:
    run_id: str
    date: str
    plan: dict[str, Any]
    shots_doc: dict[str, Any]
    style: dict[str, Any] | None
    shots: list[Shot]
    spent: float
    budget: float | None
    elapsed: str | None
    models: dict[str, str] = field(default_factory=dict)
    uncalibrated: bool = False

    def counts(self) -> dict[str, int]:
        out = {"pass": 0, "needs_look": 0, "failed": 0, "missing": 0}
        for s in self.shots:
            out[s.outcome] += 1
        return out


def collect(run: Run) -> Data:
    for f in ("plan.json", "shots.json"):
        if not run.exists(f):
            raise FileNotFoundError(f"report needs {f} in {run.dir}: run the earlier stages first")
    plan = run.load("plan")
    shots_doc = run.load("shots")
    style = run.load("style") if run.exists("style") else None
    rooms = {r["id"]: r.get("name") or r["id"] for r in plan["rooms"]}

    shots: list[Shot] = []
    for i, sh in enumerate(shots_doc["shots"], 1):
        d = run.path("render", sh["id"])
        rp = d / "result.json"
        result = spec.validate(read_json(rp), "result", what=str(rp)) if rp.exists() else None
        clay = run.path("passes", sh["id"], "clay.png")
        shots.append(Shot(i, sh, rooms.get(sh["room"], sh["room"]), result, d, clay if clay.exists() else None))
    if not any(s.result for s in shots):
        raise FileNotFoundError(f"no render/<shot>/result.json in {run.dir}: run the render stage first")

    results = [s.result for s in shots if s.result]
    models = {
        "painter": ", ".join(sorted({r["painter"]["model"] for r in results})),
        "judge": ", ".join(sorted({r["judge"]["model"] for r in results})),
    }
    info = run.info
    return Data(
        run_id=info.get("id", run.dir.name),
        date=dt.date.today().isoformat(),
        plan=plan,
        shots_doc=shots_doc,
        style=style,
        shots=shots,
        spent=run.spent(),
        budget=info.get("budget_usd"),
        elapsed=elapsed(info),
        models=models,
        uncalibrated=any(r["judge"]["calibration"] is None for r in results),
    )


def elapsed(info: dict[str, Any]) -> str | None:
    """wall-clock time from the run's creation to its last finished stage before the report. It includes time spent
    waiting for the person at guided checkpoints or for the host agent: stage timestamps are all core records."""
    try:
        start = dt.datetime.fromisoformat(info["created"])
        ends = [
            dt.datetime.fromisoformat(st["at"])
            for n, st in info.get("stages", {}).items()
            if n != "report" and st.get("status") == "done" and st.get("at")
        ]
    except (KeyError, ValueError):
        return None
    if not ends:
        return None
    return human_duration((max(ends) - start).total_seconds())


def human_duration(seconds: float) -> str:
    m = max(0, round(seconds / 60))
    if m < 1:
        return "under a minute"
    if m < 60:
        return f"{m} min"
    return f"{m // 60} h {m % 60:02d} min"


def money(usd: float) -> str:
    return f"${usd:.2f}" if usd >= 0.01 or usd == 0 else f"${usd:.3f}"


def main_problems(result: dict[str, Any], limit: int = 4) -> tuple[list[str], int]:
    """the judge's main problems in plain words (majors first), and how many more were left out."""
    probs = sorted(result["problems"], key=lambda p: p["severity"] != "major")
    lines = [p["text"].strip() for p in probs[:limit]]
    return lines, max(0, len(probs) - limit)


def why_failed(result: dict[str, Any]) -> str:
    """one plain sentence for a failed shot."""
    n = len(result["attempts"])
    tries = f"{n} attempt{'s' if n != 1 else ''}" if n else "no attempt"
    stop = {
        "cap": "the attempt limit for this view was reached",
        "budget": "the run budget ran out",
        "credit": "the OpenRouter account ran out of credit",
        "judge": "the judge model could not be reached",
    }.get(result.get("stopped_by") or "")
    return f"No usable image after {tries}" + (f"; {stop}." if stop else ".")
