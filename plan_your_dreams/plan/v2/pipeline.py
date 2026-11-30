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


def _known_ids(rd: dict) -> set[str]:
    """the ids of the elements an answer's edits and a reader question's `about` may name."""
    ids = {str(x.get("id")) for k in A.LISTS for x in rd.get(k) or [] if isinstance(x, dict)}
    ids |= {n for k in A.STRUCT for n in (rd.get("struct_ids") or {}).get(k, [])}
    return ids | {str(r.get("id")) for r in rd.get("rooms") or []}


def _finish(
    rd: dict,
    ppm: float,
    verify_diffs: list[dict] | None = None,
    source: dict | None = None,
    scale: dict | None = None,
    answers: dict[str, Any] | None = None,
) -> tuple[dict, dict, list[K.Finding], list[str], list[dict]]:
    """`finish`, and every question it knew (answered ones too, with the edits each answer makes): what `interpret`
    needs to read free-text answers."""
    rd = copy.deepcopy(rd)
    A.ensure_ids(rd)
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
    areas_id = questions.qid("check", "scale_areas|", None)
    if areas_id in answers and scale.get("areas_px_per_m"):  # printed areas disagree: keep the scale, or take theirs
        pick = A.match_option(AREAS_OPTIONS, answers[areas_id], "choice")
        records.append({"id": areas_id, "text": "scale from the printed areas", "answer": answers[areas_id],
                        "applied": pick is not None})  # fmt: skip
        if pick == AREAS_OPTIONS[1]:
            ppm, scale = float(scale["areas_px_per_m"]), {**scale, "method": "areas", "areas_disagree_pct": None}
    if "heating" in answers:
        a = answers["heating"]
        if isinstance(a, dict):
            records.append(A._answer_one(rd, {"id": "heating", "text": "heating"}, a, ppm))
        else:
            h = A.heating(a)
            if h:
                rd.setdefault("storey", {})["heating"] = h
            records.append({"id": "heating", "text": "heating", "answer": a, "applied": bool(h) or A._norm(a) in
                            ("not sure", "unknown", "default")})  # fmt: skip
    vids = {i: questions.verify_id(d) for i, d in enumerate(verify_diffs)}
    rd, recs = A.remove_proposed(rd, verify_diffs, answers, vids, ppm)
    records += recs
    vq = questions.from_verify(verify_diffs)
    records += A.answer_questions(rd, [q for q in vq if "proposal" not in q], answers, ppm)
    # the reader's own questions: answered before the checks, so the checks see the answered reading
    rq, dropped = questions.reader_questions(rd, _known_ids(rd))
    records += A.answer_questions(rd, rq, answers, ppm)
    records += A.answer_questions(rd, questions.note_questions(answers), answers, ppm)  # the owner's own notes
    # a structural edit free text would make (remove beam b1) waits for a yes: its own question, answered here
    hq = questions.held_questions(records, rd, ppm)
    records += A.answer_questions(rd, hq, answers, ppm)
    findings = K.check(rd, ppm)
    if scale.get("areas_disagree_pct"):
        findings.append(
            K.Finding(
                "scale_areas",
                f"printed room areas put the scale {scale['areas_disagree_pct']:+.1f}% from the one used",
                "asked",
                None,
                f"Printed room areas put the scale {scale['areas_disagree_pct']:+.1f}% from the one used. Keep the "
                "scale measured from the drawing, or take the one the printed areas give?",
                0.5,
                options=list(AREAS_OPTIONS),
                default=AREAS_OPTIONS[0],
                kind="choice",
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
                kind="number",
                unit="m",
            )
        )
    for f in findings:  # an area no room covers goes to the room beside it, unless someone says otherwise
        if f.apply_default and f.question and questions.finding_id(f) not in answers:
            A.apply_effects(rd, f.effects.get(f.default) or [], None, ppm)
    late = A.after_checks(findings, answers, questions.finding_id, rd, ppm)
    records += late
    hq_late = questions.held_questions(late, rd, ppm)
    records += A.answer_questions(rd, hq_late, answers, ppm)
    hq += hq_late
    # the reader's own "which panel is the door" questions give way to the per-panel ones (several can be doors)
    rq, superseded = questions.panel_superseded(rq, findings, answers)
    dropped += superseded
    dropped += [
        {"text": f.detail, "reason": "no answer changes the model (kept as a finding)"}
        for f in findings
        if f.rule == "area"
    ]
    scale_method = scale.get("method")
    built = K.apply(rd)
    plan, removed = build.to_plan(built, ppm, source=source, scale_method=scale_method)

    def to_m_of(p: dict) -> Any:
        ox, oy = p["source"]["origin_px"]
        return lambda q: ((q[0] - ox) / ppm, (oy - q[1]) / ppm)

    # the defaults register: every value the model assumed becomes a question; answers go onto the reading
    ids = questions.plan_id_map(built, plan, to_m_of(plan))
    dq = questions.default_questions(rd, plan, ids, answers)
    drecs = A.answer_questions(rd, dq, answers, ppm)
    records += drecs
    if drecs:
        built = K.apply(rd)
        plan, removed = build.to_plan(built, ppm, source=source, scale_method=scale_method)
        ids = questions.plan_id_map(built, plan, to_m_of(plan))
        questions.mark_answered(plan, dq, drecs)
    recorded = {r["id"] for r in records}
    for k, a in answers.items():
        if k not in recorded and str(k) != "schema":
            records.append({"id": k, "text": "", "answer": a, "applied": False,
                            "note": "no question with this id in this reading"})  # fmt: skip
    answered = {r["id"] for r in records}
    asked = questions.collect(findings, rq, verify_diffs, to_m_of(plan), answered, dq, ids, dropped, hq)
    plan["questions"] = [questions.public(q) for q in asked]
    if records:
        plan["x_answers"] = records
    if dropped:
        plan["x_dropped"] = dropped
    everything = [*questions.from_findings(findings), *rq, *vq, *dq, *hq]
    return plan, built, findings, removed, everything


AREAS_OPTIONS = ["keep the measured scale", "use the scale the printed areas give"]


def finish(
    rd: dict,
    ppm: float,
    verify_diffs: list[dict] | None = None,
    source: dict | None = None,
    scale: dict | None = None,
    answers: dict[str, Any] | None = None,
) -> tuple[dict, dict, list[K.Finding], list[str]]:
    """answers, checks, questions and plan.json on a measured reading: (plan, the reading as built, findings,
    removed). `answers` (question id -> answer, `answers.py`) are applied first, free text already turned into
    edits by `interpret.interpret`; answered questions leave the list and are recorded in `x_answers`. Questions the
    reader asked that change nothing are left out and listed in `x_dropped` (with the checks' notes, for report.md)."""
    plan, built, findings, removed, _ = _finish(rd, ppm, verify_diffs, source, scale, answers)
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
    if answers and run is not None and run.path(work, "drawing.png").exists():
        # free-text answers become edits on the reading (one cached card); structured ones pass through
        from plan_your_dreams.plan.v2 import interpret as IN

        h, w = gray.shape
        x0, y0, x1, y1 = region or (0, 0, w, h)
        view = RD.View((x0, y0, x1, y1), RD.native_k((y1 - y0, x1 - x0)))
        answers = IN.interpret(run, work, cur, answers, view, ppm=ppm, scale=scale, source=source, prefix=prefix)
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
