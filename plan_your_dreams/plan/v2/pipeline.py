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
from plan_your_dreams.plan import vocab
from plan_your_dreams.plan.v2 import answers as A
from plan_your_dreams.plan.v2 import build, questions
from plan_your_dreams.plan.v2 import checks as K
from plan_your_dreams.plan.v2 import ingest as ING
from plan_your_dreams.plan.v2 import read as RD
from plan_your_dreams.plan.v2 import register as G

STEPS = ["read", "frame", "walls", "openings", "rooms", "checked", "verified", "plan", "confirmed"]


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
    measured: dict = field(default_factory=dict)  # the reading after measure (and verify), before checks
    left: list[dict] = field(default_factory=list)  # verify's open differences (questions, some with proposals)
    sheet: dict = field(default_factory=dict)  # ingest: where the drawing and legend were found, the zoomed re-reads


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
    rd = G.walls_for_doors(rd, ppm0, notes)
    steps["walls"] = rd
    rd = G.snap_doors(rd, ink, ppm0, notes)
    rd = G.place_windows(rd, ppm0)
    steps["openings"] = rd
    rd = G.rebuild_rooms(rd, (w, h), ppm0, notes)
    # printed dimensions from the PDF text layer only. The model's own list of dimensions (positions it estimated)
    # made the held-out scale worse on 5 of 7 sheets (median 1.1% -> 4.4%): its scale already reflects them.
    dims = G.dims_from_text(text_items or [])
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
    answers: dict[str, Any] | None = None,
) -> tuple[dict, dict, list[K.Finding], list[str]]:
    """answers, checks, questions and plan.json on a measured reading: (plan, the reading as built, findings,
    removed). `answers` (question id -> answer, `answers.py`) are applied first; answered questions leave the list."""
    rd = copy.deepcopy(rd)
    answers = answers or {}
    verify_diffs = verify_diffs or []
    scale = dict(scale or {})
    records: list[dict] = []
    measure = A.scale_measure(rd)
    if "scale" in answers:
        new = A.scale_from(answers["scale"], measure, rd)
        records.append({"id": "scale", "text": "scale", "answer": answers["scale"], "applied": new is not None})
        if new:
            ppm, scale = new, {**scale, "method": "user", "areas_disagree_pct": None}
    if "heating" in answers and (h := A.heating(answers["heating"])):
        rd.setdefault("storey", {})["heating"] = h
        records.append({"id": "heating", "text": "heating", "answer": answers["heating"], "applied": True})
    vids = {i: questions.qid("verify", vocab.words(d["text"])[:40], d.get("at")) for i, d in enumerate(verify_diffs)}
    rd, recs = A.remove_proposed(rd, verify_diffs, answers, vids, ppm)
    records += recs
    findings = K.check(rd, ppm)
    if scale.get("areas_disagree_pct"):
        findings.append(
            K.Finding(
                "scale_areas",
                f"printed room areas put the scale {scale['areas_disagree_pct']:+.1f}% from the one used",
                "asked",
                None,
                "Which length on the plan can you confirm (a printed dimension), to fix the scale?",
                0.5,
            )
        )
    if scale.get("method") in ("model", "areas", None):
        est = f" The model measures {measure['px'] / ppm:.2f} m." if measure else ""
        findings.append(
            K.Finding(
                "scale",
                "no printed dimension matched the walls: the scale is "
                + ("the model's estimate" if scale.get("method") == "model" else "from printed room areas"),
                "asked",
                tuple(measure["at"]) if measure else None,
                "No printed dimension could be matched, so every size follows the model's estimate. "
                + (
                    f"{measure['what']} (marked), in metres?{est}"
                    if measure
                    else "Which length do you know, in metres?"
                )
                + " A printed room area works too.",
                0.9,  # every size in the model follows from it
                ["scale"],
                proposal={"measure": measure} if measure else None,
                default=round(measure["px"] / ppm, 2) if measure else None,
            )
        )
    records += A.after_checks(findings, answers, questions.finding_id)
    scale_method = scale.get("method")
    built = K.apply(rd)
    ox_oy: dict[str, float] = {}

    def to_m(p: Any) -> tuple[float, float]:
        return ((p[0] - ox_oy["ox"]) / ppm, (ox_oy["oy"] - p[1]) / ppm)

    plan, removed = build.to_plan(built, ppm, source=source, scale_method=scale_method)
    ox_oy["ox"], ox_oy["oy"] = plan["source"]["origin_px"]
    answered = {r["id"] for r in records}
    plan["questions"] = questions.collect(findings, rd.get("questions") or [], verify_diffs, to_m, answered)
    if records:
        plan["x_answers"] = records
    return plan, built, findings, removed


def read(
    run: Run,
    gray: np.ndarray,
    region: tuple[int, int, int, int],
    work: str,
    text_items: list[dict] | None = None,
    legend: Path | str | None = None,
    prefix: str = "",
    notes: list[str] | None = None,
) -> dict:
    """the model's reading of the drawing, in page px (one plan_reader card, cached by input hash). `region` is the
    drawing's box on the page (ingest), `legend` an image of the legend (a path, or run-relative), `notes` the
    sheet's other text (title block, notes)."""
    view, images = RD.write_inputs(run, gray, region, work)
    if legend is not None:
        src = Path(legend) if Path(legend).is_absolute() else run.path(str(legend))
        dst = run.path(work, "legend.png")
        if src.resolve() != dst.resolve():
            dst.write_bytes(src.read_bytes())
        images.append(f"{work}/legend.png")
    text_items = ING.drawing_text(text_items, region)
    shown = [
        {"text": t["text"], "x": view.to_view((t["x"], t["y"]))[0], "y": view.to_view((t["x"], t["y"]))[1]}
        for t in text_items or []
    ]
    x0, y0, x1, y1 = region
    W, H = round((x1 - x0) * view.k), round((y1 - y0) * view.k)
    text = RD.prompt(W, H, shown if text_items else None, legend is not None, notes)
    card = RD.card(f"{prefix}read", work, images, text)
    [ans] = run_tasks(run, [card], check=RD.check((W, H)))
    return RD.to_page(RD.normalize(ans), view)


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
    answers: dict[str, Any] | None = None,
    triage: bool = True,
    detail: bool = True,
) -> Result:
    """read one page: ingest (drawing and legend found on the sheet, unless `region` is given), the read at full
    detail, zoomed re-reads where small elements need them, then the code steps (`run_code`)."""
    gray = V.load_page(run.path(page_rel), page=page)
    if float((gray < 200).mean()) < 0.001:
        raise InputError(f"{page_rel}: the page is blank")
    if region is None:
        sheet = ING.find(run, gray, work, text_items, prefix, use_triage=triage)
    else:
        sheet = ING.Sheet(tuple(region), "given")  # type: ignore[arg-type]
    leg: Path | str | None = legend
    if leg is None and sheet.legend is not None:
        leg = ING.write_legend(run, gray, sheet.legend, work)
    rd = read(run, gray, sheet.drawing, work, text_items, leg, prefix, sheet.notes + sheet.legend_text)
    rd = RD.storey_fallback(rd, sheet.triage)
    if detail:
        from plan_your_dreams.plan.v2 import detail as DT

        rd, dinfo = DT.zoom(run, gray, rd, sheet.drawing, work, prefix, legend=leg)
    else:
        dinfo = {}
    res = run_code(
        rd,
        gray,
        text_items,
        source={"file": page_rel, "page": page},
        run=run,
        work=work,
        verify=verify,
        prefix=prefix,
        answers=answers,
        region=sheet.drawing,
    )
    res.sheet = {**sheet.info(), "detail": dinfo}
    return res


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
    answers: dict[str, Any] | None = None,
    region: tuple[int, int, int, int] | None = None,
) -> Result:
    """everything after the read: measure, checks, (verify with model calls when run is given), plan."""
    steps, ppm, scale, frame, notes = measure(rd, gray, text_items)
    cur = steps["rooms"]
    plan, built, findings, removed = finish(cur, ppm or 100.0, source=source, scale=scale, answers=answers)
    steps["checked"] = built
    vinfo: dict[str, Any] = {}
    left: list[dict] = []
    if verify and run is not None:
        from plan_your_dreams.plan.v2 import verify as VF

        cur, left, vinfo = VF.verify(run, gray, cur, plan, ppm or 100.0, work, prefix, region=region)
        plan, built, findings, removed = finish(cur, ppm or 100.0, left, source=source, scale=scale, answers=answers)
        steps["verified"] = built
    steps["plan"] = plan
    res = Result(plan, steps, ppm, scale, frame, findings, notes, removed, vinfo)
    res.measured, res.left = cur, left
    return res
