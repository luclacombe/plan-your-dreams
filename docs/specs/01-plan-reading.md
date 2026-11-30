# SPEC 01: Plan reading

Status: reader v2 (below) is the default reader, with a confirm step; reader v1 is kept only as the eval baseline
(`--reader v1`; its known gap is double-line walls). Owns `plan_your_dreams/plan/`, `plan_your_dreams/synth/`, `evals/plan/`,
`tests/plan/`.

## Purpose

Turn a floor plan image or PDF into `plan.json` (PlanSpec, `docs/CONTRACTS.md`): walls, openings with door swings,
rooms, fixtures and points, in metres, with provenance and the assumptions it made. Everything downstream trusts
this file, so a wrong wall here produces a confidently wrong image later. Getting the plan right, or saying where it
is unsure, matters more than covering every drawing style.

## Interface

- Stage `plan` (`plan/stage.py`, interface in `core/stages.py`): input `input/plan.*`, output `plan.json`. Run by
  `dreams run`, or alone by `dreams plan <run> [--page N]` (registered in `plan/cli.py`). Guided mode pauses after
  this stage so a person can check the shell.
- Diagnostics go to `work/plan/` and are not stage outputs: `overlay.png` (the extracted plan drawn over the
  original) and `report.md` (validator results, unknowns, low-confidence items). Task card answers go there too.
- `dreams synth sheet <plan.json> -o <png> [--style S] [--perturb P]`: draws a plan sheet from a PlanSpec, plus a
  ground-truth file with the px-to-metre transform.
- Eval `plan-reading` (`plan/evals.py`, `EVALS`): `dreams eval plan-reading --dataset <dir>`.
- `dreams plan <run> [--legend <image>]`: reader v2. A PDF's text layer is read with pypdfium2 and given to the
  reader with exact positions. `--reader v1` (or `DREAMS_PLAN_READER=v1`) runs the old raster reader, kept as the
  eval baseline.
- Confirm step: `work/plan/check.html` and `check.png` (below), answers in `plan_answers.json` at the run root, an
  input of the plan stage.
- `dreams synth real --split dev|heldout -o <dir>`: the real-drawing sets (below). Evals `plan-real`,
  `plan-real-verified` and `plan-real-v1` score them.

## Pipeline

| Step | How | Output | Checked by |
|---|---|---|---|
| Ingest | PDF pages rasterized at 300 dpi with pypdfium2; images loaded as is | page raster | page found, not blank |
| Triage | task card, role `plan_triage`: where the drawing, legend, title block, scale bar and north arrow are; units and language | sheet regions | regions inside the page |
| Text | task cards, role `plan_text`, on tiles: room names, printed areas, dimension numbers, with approximate positions | labels | every label inside the drawing |
| Scale | code: match dimension numbers to measured pixel lengths, robust fit; fallbacks below | px per metre | residual < 2%, outliers listed |
| Walls | code: binarize, wall mask from stroke thickness (distance transform), centrelines, merge collinear, snap near-axis angles | walls with thickness | walls connected |
| Openings | code: gaps along wall lines; door arcs (arc fit) give hinge and swing; parallel thin lines in a gap mean window | openings | inside their wall, no overlaps, no T-junction inside a span |
| Rooms | code: free space with openings closed, polygons simplified with shapely; labels matched by position | rooms | closed, counter-clockwise, non-overlapping, areas within 5% of printed |
| Symbols | task card, role `plan_text`, per room crop, legend-aware: fixtures and points with approximate boxes; code snaps them to walls | fixtures, points | inside their room, parts from `kinds.json` |
| Defaults | ceiling height 2.6 m unless printed, storey level from the title block if present | `unknowns` | every default listed |
| Validate | `spec.checks.plan_errors` plus topology: every door joins two spaces, every room reachable from the entrance | report | failures go back to the step that caused them |

Model steps go through `core.tasks.run_tasks` with a `check(card, answer)` that encodes the step's rule (for example "every
label lies inside the drawing region"). A rejected answer goes back to the model with its reasons, three attempts in
all. Both roles are measured by the `plan-reading` eval, so they always run on OpenRouter with the pinned model, even
when the run's executor is the host agent.

Model steps return positions in tile coordinates; code turns them into metres. The model never invents geometry:
anything it reports that code cannot find in the raster is kept as low confidence and listed in the report.

**Scale fallbacks**, in order: printed room areas against measured polygon areas; then standard door widths
(interior doors 0.8 to 0.93 m); then, in guided mode, ask the user for one known length, and in auto mode use the
door-width estimate and flag it in `unknowns` and the report. The method used is recorded in the provenance.

## Reader v2

Reader v1 finds walls with raster code and asks a model only for text and symbols; on real drawings (double-line
walls, hatching, furniture) the raster step fails (held-out walls 0.74 / 0.72 precision / recall, room IoU 0.14,
570 invented windows). An early probe (one vision-model read of whole sheets, with the prompt now in
`plan/v2/read.py`) showed a strong vision model reads the whole plan well, with errors code can check. Reader v2
(`plan/v2/`) is: the model reads, code registers and measures, rules check, a second model verifies,
and what stays unsure becomes a question.

| Step | Module | What |
|---|---|---|
| read | `v2/read.py` | one task card, role `plan_reader` (Opus 5.5; on the Claude subscription when logged in, `core/executors.py`): the drawing, the same with a labelled grid, the legend and the PDF text layer when there are; returns walls, doors, windows, rooms, columns, beams, shafts, lowered ceilings, fixtures, light points (with what they serve), heating, printed dimensions and its own questions, in image px |
| frame | `v2/register.py` `fit_frame` | similarity fit (ICP on the ink distance field) from a few start frames (as read, a 0-1000 frame, the model's downscaled frame); refined only when the reading is clearly off, since furniture and text ink pull a good reading off |
| walls | `snap_walls`, `square`, `merge_collinear`, `extend_to_doors`, `junctions`, `walls_for_doors` | each wall moved across itself onto its drawn band (a fill or two face lines) and its thickness measured; turned onto the drawing's main axes (the peak direction, not the mean, which an angled facade pulls); walls split at their doors joined; corners and T-junctions closed; a door read without its wall gets one between the walls on either side |
| openings | `snap_doors`, `place_windows` | each door moved to the gap in its wall (0.5-1.7 m wide, within 0.4 m); windows put on their wall |
| rooms | `rebuild_rooms` | free space between the snapped walls (doors closed), each part given to the read room it overlaps; a room split by a line drawn inside it keeps its whole floor |
| scale | `measure_scale` | printed dimensions from the PDF text layer matched to wall spans (centre, inner-face and outer-face candidates; near-ties go to the value one convention explains, then to the model's reading); else the model's own reading, with a question at impact 0.9. Printed areas are only a check (rounded, +-2.5% per room) |
| checks | `v2/checks.py` | door width, a door joins two spaces, exactly one front door, every room reachable, windows only on exterior walls, rooms at least 0.6 m wide, wet rooms have a sanitary fixture, measured vs printed areas, contradictions with what the reader called not a building element, free-standing items, heating. A check fixes only what is certain; it holds back an entry it doubts (not built) and asks about it |
| verify | `v2/verify.py` | the reading redrawn cleanly; role `plan_verifier` (Gemini, a different model family) lists where redraw and drawing differ; the reader re-reads a crop around each difference with the elements it has there, and says real / not real / unsure with fixes; the fixed reading is measured again. At most two rounds. Verify proposes, it never deletes: additions are made, a removal paired with an addition of the same kind within 1 m is a move (made), and a bare removal becomes a question (default "keep it") |
| questions | `v2/questions.py` | the reader's questions, every held entry and broken rule, and the differences left after verify, ordered by how visible a wrong answer would be in 3D (facade and structure first, light points last). Ids are stable across reruns (a hash of source, rule and position to 20 px; `scale` and `heating` are fixed), and each question has a `default`: what the plan does when nobody answers |
| plan | `v2/build.py` | plan.json: walls with provenance, openings fitted into free wall stretches (clear of junctions), rooms to the wall faces, fixtures clipped to their room, structure outside rooms in `x_structure`, light points with `serves`, `storey.heating`, `questions` |

Contract additions (`tools/gen_schemas.py`): `storey.heating` (underfloor, radiators, convector_pits, mixed,
unknown), `points[].serves`, top-level `questions` [{id, text, about, at, impact, source, options, proposal,
default}].
`x_structure` is an extension field (columns, beams and shafts that do not fit a room).

A door with no wall within 0.15 m of it (read off its wall, or in a gap no wall reaches) is held as a question;
confirmed, it gets a short wall of its own. A door read a little off the line of a wall that stops short of it is
moved onto that line first. A window read across a door in the same wall gives way to the door.

### Confirm

The plan stage writes a static check page, `work/plan/check.html` with `check.png`: the original drawing and a clean
redraw of plan.json side by side, every wall, opening and room numbered, the counts, and the open questions sorted
by impact with an orange marker at each one's place. No server. In guided mode the pause after the plan stage prints
the counts, the first questions and the page's path; the skill shows the page at the same point.

The user answers in chat. The host agent writes the answers to `plan_answers.json` at the run root,
`{"answers": {"<question id>": <answer>}}`, and reruns the plan stage. That file is an input of the stage, so the
rerun happens on its own; the model cards are cached, so it costs nothing, and the checks run again on the answered
reading. Code applies (`v2/answers.py`):

- a held entry (a question with a `proposal`): "yes" builds it; anything else leaves it out (default "no");
- a removal verify proposed: "remove it" removes it; default "keep it";
- a question with `options`: the chosen option (thin line: "a wall" builds it; a wide door: its kind; front door:
  "no" makes it an ordinary door; a thin room: "a room" keeps it; heating: the system);
- `scale`, asked when no printed dimension could be matched: the true length in metres of the measure it names
  (the front door's width by default, else the widest door or the longest wall), or `{"room": id, "area_m2": n}`.
  Its default is the model's own estimate;
- anything else is recorded in `x_answers` (applied false) and the host edits plan.json by hand.

Held elements are shown as questions, never built until answered. `x_answers` records every answer and whether
code applied it.

## Datasets

- **Dev set (synthetic, committed).** Hand-made PlanSpecs in `evals/plan/specs/` (about a dozen layouts: studio,
  one and two bedrooms, corridor and L-shaped plans, a balcony, an angled wall), each drawn by `synth` in several
  drafting styles (solid or hatched walls, line weights, fonts, with or without dimensions, legend, title block and
  scale bar) and perturbations (slight rotation, scan noise, JPEG compression, low resolution, clutter text). A drawn
  sheet and its PlanSpec are an exact test pair. `examples/sample-01/plan.png` is drawn from the sample's PlanSpec
  and is the end-to-end input.
- **Real-drawing sets (never committed).** Fixed subsets of CubiCasa5K (CC BY-NC-SA 4.0 per its Zenodo record),
  fetched on demand into a cache outside the repository, pinned by name and sha256 in
  `synth/heldout_manifest.json`: `dev` (30 sheets, for tuning: the three sheets the probe read plus the first
  val-split sheets) and `heldout` (20 sheets, the first test-split sheets, never tuned on). Truth: walls, openings
  with the rooms they join, rooms, columns and fixed furniture as fixtures. CubiCasa splits open-plan spaces at lines
  nobody drew, so `room_iou_merged` also scores the union of truth rooms one read room covers.
- Real plans of other people are never committed; score your own plans outside the repository.

## Evaluation

The `plan-reading` eval scores extracted plans against ground truth: wall IoU (rasterized), opening precision and
recall per kind, door swing accuracy, scale error, room area error, room type accuracy. Each run writes a
`dreams.eval` result with the git commit, dataset hash, models and prompt hashes, so two results compare only when
those match.

Targets on the dev set: wall IoU >= 0.9, opening recall >= 0.9, scale error <= 2%. At most two tuning rounds on the
dev set, then one held-out measurement; fix only failures that repeat.

Real plans (`plan/realscore.py`, the probe's metrics): walls within 15 cm (precision and recall of the wall raster,
also at 5 cm), room IoU, doors within 0.5 m and whether they join the right rooms, glazing found along the truth
windows, invented windows (away from exterior walls), columns, shafts, beams, lowered ceilings, fixtures by group,
light points, scale error. The gate (`realscore.GATES`) is walls 0.95 / 0.95, doors 0.9 / 0.9 (after the
confirm step), room IoU 0.9, no invented window, every column and shaft. `plan-real` scores reader v2 after every
step (read, frame, walls, openings, rooms, checked, plan, confirmed), `plan-real-verified` adds the verify step, and
`plan-real-v1` scores reader v1 the same way. `confirmed` is plan.json after a simulated user answers the door
and window questions truthfully from the truth (a held door within 0.5 m of a true door is confirmed, a proposed
removal of one is refused; glazing within 0.3 m); every other question keeps its default. Results record the executor each role ran on. Your own plans can be
scored by an adapter outside the repository with the same code (`real_eval` accepts a px truth and a scored region).

Held-out, 20 sheets, 30 Nov 2026 (after phase B1: results `plan-real/2026-11-30T013520Z.json` and
`plan-real-verified/2026-11-30T013554Z.json`):

| | walls P / R | room IoU (merged) | doors P / R | door rooms | glazing | invented windows | fixtures R |
|---|---|---|---|---|---|---|---|
| reader v1 | 0.737 / 0.716 | 0.14 (0.18) | 0.04 / 0.36 | 0.09 | 0.37 | 570 | 0.0 |
| reader v2, read only | 0.960 / 0.935 | 0.79 (0.83) | 0.86 / 0.80 | 0.88 | 0.92 | 2 | 0.71 |
| reader v2, checked | 0.962 / 0.940 | 0.79 (0.83) | 0.86 / 0.77 | 0.89 | 0.87 | 2 | 0.69 |
| reader v2, plan.json | 0.962 / 0.940 | 0.79 (0.83) | 0.86 / 0.75 | 0.88 | 0.87 | 2 | 0.67 |
| reader v2, confirmed | 0.961 / 0.940 | 0.79 (0.83) | 0.86 / 0.78 | 0.85 | 0.89 | 2 | 0.67 |
| reader v2 with verify, after verify | 0.962 / 0.945 | 0.79 (0.83) | 0.86 / 0.79 | 0.89 | 0.88 | 3 | 0.69 |
| reader v2 with verify, plan.json | 0.962 / 0.945 | 0.79 (0.83) | 0.86 / 0.77 | 0.88 | 0.88 | 3 | 0.66 |
| reader v2 with verify, confirmed | 0.961 / 0.945 | 0.79 (0.83) | 0.87 / 0.80 | 0.85 | 0.89 | 3 | 0.66 |

Before phase B1 (`2026-11-30T002842Z`) plan.json lost doors (recall 0.79 at the checked step to 0.75) and fixtures
(0.69 to 0.64). Now a door that no wall reaches is held as a question (so the checked step reads lower), and the
confirmed step gets back to about the openings step; fixtures lose 0.69 to 0.67. The doors that still go are lost
when they are moved onto a gap in their wall (openings step) and at junctions. Confirmed doors join the right rooms
less often (0.85): the short wall built for a confirmed door does not separate the rooms it joins.

Verify on held-out: 32 Gemini rounds ($0.31 with the Opus re-reads on the subscription) over 20 sheets; it made
44 changes on 12 sheets and proposed 18 removals, which are now questions (default "keep it") instead of deletions.
It added one invented window.

On CubiCasa the register steps are close to neutral (the Opus reading is already within the annotation noise); they
fix frame errors (a Gemini reading in a 0-1000 frame went from walls 0.71 / 0.61 to 0.94 / 1.0) and the scale. Most
CubiCasa sheets print no dimensions, so their scale is the model's estimate (median error 1.1%, worst 15%) and the
plan asks for one known length.

## Budget

Reader v1: model steps cost at most $0.15 per plan. Reader v2: one Opus read (about $0.15-0.25 at API prices, $0 on
the Claude subscription), up to two Gemini verify calls (about $0.01 each) and up to two Opus re-reads of crops.

## Tests

- Unit: scale fit and fallbacks, wall extraction and opening detection on synthetic sheets, room polygons,
  coordinate transforms. Free and fast.
- Contract: every written plan.json passes the schema and `plan_errors`.
- Paid tests are marked `paid` and run only with `DREAMS_ALLOW_PAID=1`.

## Acceptance

- `dreams plan` on the sample's drawn sheet yields a plan.json that passes `spec.checks.plan_errors` and meets the
  targets against the sample's PlanSpec.
- An eval result over at least 20 dev sheets in at least two styles, and one held-out result.
- On a real architect's sheet: the overlay and report show what was found and what was not.

## Out of scope

- Vector PDFs: extracting lines directly is more exact than the raster path. Later, behind the same output.
- Curved walls are approximated by segments; multi-storey plans are read one storey at a time.
