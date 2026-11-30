"""Reader v2 end to end on one page: read -> register and measure -> checks -> verify -> questions -> plan.json.

`measure` and `finish` are pure code (no model), so the eval can rerun them on a cached or replayed reading for
free; `read_plan` adds the model steps. Every step's reading is kept (`Result.steps`) so the eval can score each.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from plan_your_dreams.core.runfolder import InputError, Run
from plan_your_dreams.core.tasks import run_tasks
from plan_your_dreams.plan import vision as V
from plan_your_dreams.plan.v2 import build, questions
from plan_your_dreams.plan.v2 import checks as K
from plan_your_dreams.plan.v2 import read as RD
from plan_your_dreams.plan.v2 import register as G

STEPS = ["read", "frame", "walls", "openings", "rooms", "checked", "verified", "plan"]


@dataclass
class Result:
    plan: dict
    steps: dict[str, dict]  # step name -> reading (page px) after that step; "plan" is the plan.json itself
    px_per_m: float | None
    scale: dict
    frame: dict
    findings: list[K.Finding]
    notes: G.Notes
    removed: list[str] = field(default_factory=list)
    verify: dict = field(default_factory=dict)


def measure(
    rd: dict, gray: np.ndarray, text_items: list[dict] | None = None
) -> tuple[dict[str, dict], float | None, dict, dict, G.Notes]:
    """the code steps on a reading in page px: (step readings, px per m, scale info, frame info, notes)."""
    notes = G.Notes()
    ink = G.ink_mask(gray)
    h, w = gray.shape
    steps = {"read": rd}
    rd, frame = G.fit_frame(rd, ink, notes)
    steps["frame"] = rd
    prior = float((rd.get("scale") or {}).get("px_per_m") or 0) or None
    ppm0 = prior or 100.0
    rd = G.snap_walls(rd, ink, ppm0, notes)
    rd = G.square(rd)
    rd = G.merge_collinear(rd, ppm0)
    rd = G.extend_to_doors(rd, ppm0)
    rd = G.junctions(rd, ppm0)
    steps["walls"] = rd
    rd = G.snap_doors(rd, ink, ppm0, notes)
    rd = G.place_windows(rd, ppm0)
    steps["openings"] = rd
    rd = G.rebuild_rooms(rd, (w, h), ppm0, notes)
    dims = G.dims_from_text(text_items or [])
    # the model's own list of dimensions only without a text layer: the same printed number counted twice (once
    # at its exact text position, once where the model put it) would outvote the others
    dims = dims or [
        {"value_m": float(d["value_mm"]) / 1000, "at": tuple((np.array(d["a"], float) + np.array(d["b"], float)) / 2)}
        for d in rd.get("dimensions") or []
        if isinstance(d, dict)
        and isinstance(d.get("value_mm"), int | float)
        and d.get("a")
        and d.get("b")
        and d["value_mm"] > 300
    ]
    ppm, scale = G.measure_scale(rd, dims, prior, notes)
    rd = copy.deepcopy(rd)
    rd["scale"] = {**(rd.get("scale") or {}), "px_per_m": ppm, "method": scale.get("method")}
    steps["rooms"] = rd
    return steps, ppm, scale, frame, notes


def finish(
    rd: dict,
    ppm: float,
    verify_diffs: list[dict] | None = None,
    source: dict | None = None,
    scale: dict | None = None,
) -> tuple[dict, dict, list[K.Finding], list[str]]:
    """checks, questions and plan.json on a measured reading: (plan, the reading as built, findings, removed)."""
    rd = copy.deepcopy(rd)
    findings = K.check(rd, ppm)
    scale = scale or {}
    if scale.get("areas_disagree_pct"):
        findings.append(
            K.Finding(
                "scale",
                f"printed room areas put the scale {scale['areas_disagree_pct']:+.1f}% from the one used",
                "asked",
                None,
                "Which length on the plan can you confirm (a printed dimension), to fix the scale?",
                0.5,
            )
        )
    if scale.get("method") in ("model", "areas", None):
        findings.append(
            K.Finding(
                "scale",
                "no printed dimension matched the walls: the scale is "
                + ("the model's estimate" if scale.get("method") == "model" else "from printed room areas"),
                "asked",
                None,
                "No printed dimension could be matched: which length on the plan do you know (a wall, a room)?",
                0.9,  # every size in the model follows from it
                ["scale"],
            )
        )
    scale_method = scale.get("method")
    built = K.apply(rd)
    ox_oy: dict[str, float] = {}

    def to_m(p: Any) -> tuple[float, float]:
        return ((p[0] - ox_oy["ox"]) / ppm, (ox_oy["oy"] - p[1]) / ppm)

    plan, removed = build.to_plan(built, ppm, source=source, scale_method=scale_method)
    ox_oy["ox"], ox_oy["oy"] = plan["source"]["origin_px"]
    plan["questions"] = questions.collect(findings, rd.get("questions") or [], verify_diffs or [], to_m)
    return plan, built, findings, removed


def read(
    run: Run,
    gray: np.ndarray,
    region: tuple[int, int, int, int],
    work: str,
    text_items: list[dict] | None = None,
    legend: Path | None = None,
    prefix: str = "",
) -> dict:
    """the model's reading of the drawing, in page px (one plan_reader card, cached by input hash)."""
    view, images = RD.write_inputs(run, gray, region, work)
    if legend is not None:
        dst = run.path(work, "legend.png")
        dst.write_bytes(Path(legend).read_bytes())
        images.append(f"{work}/legend.png")
    shown = [
        {"text": t["text"], "x": view.to_view((t["x"], t["y"]))[0], "y": view.to_view((t["x"], t["y"]))[1]}
        for t in text_items or []
    ]
    x0, y0, x1, y1 = region
    W, H = round((x1 - x0) * view.k), round((y1 - y0) * view.k)
    text = RD.prompt(W, H, shown if text_items else None, legend is not None)
    card = RD.card(f"{prefix}read", work, images, text)
    [ans] = run_tasks(run, [card], check=RD.check((W, H)))
    return RD.to_page(ans, view)


def read_plan(
    run: Run,
    page_rel: str,
    work: str,
    *,
    page: int = 1,
    text_items: list[dict] | None = None,
    legend: Path | None = None,
    region: tuple[int, int, int, int] | None = None,
    verify: bool = True,
    prefix: str = "",
) -> Result:
    gray = V.load_page(run.path(page_rel), page=page)
    if float((gray < 200).mean()) < 0.001:
        raise InputError(f"{page_rel}: the page is blank")
    h, w = gray.shape
    region = region or (0, 0, w, h)
    rd = read(run, gray, region, work, text_items, legend, prefix)
    return run_code(
        rd, gray, text_items, source={"file": page_rel, "page": page}, run=run, work=work, verify=verify, prefix=prefix
    )


def run_code(
    rd: dict,
    gray: np.ndarray,
    text_items: list[dict] | None = None,
    *,
    source: dict | None = None,
    run: Run | None = None,
    work: str = "work/plan",
    verify: bool = False,
    prefix: str = "",
) -> Result:
    """everything after the read: measure, checks, (verify with model calls when run is given), plan."""
    steps, ppm, scale, frame, notes = measure(rd, gray, text_items)
    cur = steps["rooms"]
    plan, built, findings, removed = finish(cur, ppm or 100.0, source=source, scale=scale)
    steps["checked"] = built
    vinfo: dict[str, Any] = {}
    if verify and run is not None:
        from plan_your_dreams.plan.v2 import verify as VF

        cur, left, vinfo = VF.verify(run, gray, cur, plan, ppm or 100.0, work, prefix)
        plan, built, findings, removed = finish(cur, ppm or 100.0, left, source=source, scale=scale)
        steps["verified"] = built
    steps["plan"] = plan
    return Result(plan, steps, ppm, scale, frame, findings, notes, removed, vinfo)
