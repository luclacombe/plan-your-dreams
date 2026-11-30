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

### Ingest

A sale plan is one sheet: the floor plan, a legend, notes, a key plan and a title block. Read whole, the plan is a
small part of the image (often about 15% of an A2 sheet) and the reader sees it at a fraction of the detail it can
take: on one real sheet the plan arrived at 0.58x the linear resolution of a hand crop, and columns, door leaves and
fixtures were lost. `v2/ingest.py` splits the sheet first:

- the drawing box is the cluster of thick strokes (walls), with every cluster at least 0.3 of the heaviest one's
  weight kept (a house drawn floor by floor on one sheet), long thin rules (frames, title-block lines) left out, and
  6% padding for labels and dimension chains. A box over 0.6 of the image means the image is the drawing (a scan or
  a crop): no cut;
- otherwise a small card (role `plan_triage`, Haiku) gives boxes for the drawing, the legend and the title block and
  the storey it prints; its drawing box is merged in when it holds the walls;
- the text layer is split the same way: items inside the drawing go to the reader with their positions, the legend's
  words with the legend, the title block and notes as plain text.

The reader then gets the drawing at the model's native budget, never enlarged: long side at most 2576 px and at most
3.6 MP (measured through the executor: Opus 5.5 takes about w*h/784 tokens up to about 4800, so larger images are
downscaled by the service), plus the legend as its own image at the same budget. Every call record lists its image
inputs with size and hash.

**Close-ups** (`v2/detail.py`): after the read, up to eight crops are re-read at full detail (wet rooms, beams with
their ends, the front door, small rooms, then doors whose hinge side the read did not give or was unsure of), each
crop enlarged to 1100 px when small, with the elements already read there. The close-up adds columns, shafts, fixtures
and doors it sees, takes a door's width and centre from it when they differ by more than 5 cm (between the frame
posts), takes the post the leaf turns on (`hinge_at`), and names what it does not see; it removes nothing.

| Step | Module | What |
|---|---|---|
| ingest | `v2/ingest.py`, `v2/detail.py` | the drawing and legend cut from the sheet (above); close-ups after the read |
| read | `v2/read.py` | one task card, role `plan_reader` (Opus 5.5; on the Claude subscription when logged in, `core/executors.py`): the drawing, the same with a labelled grid, the legend and the PDF text layer when there are; returns walls, doors (with `hinge_at`, the frame post at the centre of the swing arc), windows (glass heights only where printed; `may_be_door` on a glazed panel with an opening leaf or a step that could be a door), rooms, columns, beams, shafts, lowered ceilings, fixtures, light points (with what they serve), heating, printed dimensions, `sure: false` on what it doubts (light points too) and its own questions (never "which one panel is the door"), in image px |
| frame | `v2/register.py` `fit_frame` | similarity fit (ICP on the ink distance field) from a few start frames (as read, a 0-1000 frame, the model's downscaled frame); refined only when the reading is clearly off, since furniture and text ink pull a good reading off |
| walls | `snap_walls`, `square`, `merge_collinear`, `extend_to_doors`, `junctions`, `walls_for_doors` | each wall moved across itself onto its drawn band (a fill or two face lines) and its thickness measured; turned onto the drawing's main axes (the peak direction, not the mean, which an angled facade pulls); walls split at their doors joined; corners and T-junctions closed; a door read without its wall gets one between the walls on either side |
| openings | `snap_doors`, `place_windows` | each door moved to the gap in its wall (0.5-1.7 m wide, within 0.4 m, and 0.7-1.4 times the width read, 0.85-1.2 when a close-up saw it: a frame post or a leaf can split an opening into a narrower gap); windows put on their wall |
| rooms | `rebuild_rooms` | free space between the snapped walls (doors closed), each part given to the read room it overlaps; a room split by a line drawn inside it keeps its whole floor |
| scale | `measure_scale` | printed dimensions from the PDF text layer matched to wall spans (centre, inner-face and outer-face candidates; near-ties go to the value one convention explains, then to the model's reading); else the model's own reading, with a question at impact 0.9. Printed areas are only a check (rounded, +-2.5% per room) |
| checks | `v2/checks.py` | door width (a front door under 0.8 m is a question, any door under 0.5 m is held), exactly one front door, windows only on exterior walls, rooms at least 0.6 m wide, wet rooms (a bathroom has a shower or a bath, a basin alone does not count; a toilet room a toilet), measured vs printed areas, contradictions with what the reader called not a building element, free-standing items, heating. Doors are checked against the geometry, not the reader's labels: the rooms on either side of a door are the room polygons along its host wall's normal. From them: the reader's `between` is replaced where the geometry clearly disagrees (a finding), every indoor room must be reachable from the front door, a room no door leads into gets "where is its door?" (impact by room kind, a bathroom high), a door with no room on either side inside the outline of the home is a question. Also: indoor area no room covers (more than 0.5 m2; shafts and columns count as covered) is given to the room it touches, or, closed off, made a shaft when it is small (at most 2.5 m2) with no door and a cupboard otherwise, unless someone says otherwise; an unsure item a close-up did not see is held without a question; a beam with nothing under an end asks for columns; a wall added only to host a door nobody drew a wall for is held with its door. Rooms of any size need a door: a cupboard with none is asked like a room (a door to a neighbour, or "no door: no access"); planted outdoor rooms (a green roof, `geom.is_planted`) are not rooms one enters and are left out. Glass in the facade that may be a door (`may_be_door`, or a glass door read unsure) is asked one panel at a time, "a door" or "a window", the default as read; the reader's own question choosing one panel among several gives way to these (`x_dropped`). A light point read unsure is held with a yes/no question; a wall light goes to the basin or mirror it serves, a ceiling light stays where it is drawn. A check fixes only what is certain, never invents geometry unasked (a door or column is added only on an answer), and holds back an entry it doubts (not built) with a question |
| verify | `v2/verify.py` | the reading redrawn cleanly; role `plan_verifier` (Gemini, a different model family) lists where redraw and drawing differ; the reader re-reads a crop around each difference with the elements it has there, and says real / not real / unsure with fixes; the fixed reading is measured again. At most two rounds. Verify proposes, it never deletes: additions are made, a removal paired with an addition of the same kind within 1 m is a move (made), and a bare removal becomes a question (default "keep it") |
| questions | `v2/questions.py` | four sources: the reader's own questions (with options, a default, and what each option changes), every held entry and broken rule, the differences left after verify, and the defaults register (each value the model assumed because the sheet does not print it). Ordered by how visible a wrong answer would be in 3D (facade and structure first, light points last). Every question is structured: a stable id (a hash of source, rule and position to 20 px; `scale` and `heating` are fixed), `about` (plan ids), `at` in metres, a `kind` (choice, yes_no, number, text), `options`, a `default` that stands until someone answers, plain wording in rooms and metres (the reader's pixel coordinates are replaced by "(marked on the check page)"). A reader question whose options all build the same thing, or whose number goes nowhere, is noise: left out, and listed in `x_dropped` |
| plan | `v2/build.py` | plan.json: walls with provenance, openings fitted into free wall stretches (clear of junctions), a door's `hinge` from the reader's `hinge_at` (the end of the opening nearer it; "a" as a registered default when not read), rooms to the wall faces, fixtures clipped to their room, structure outside rooms in `x_structure` (a shaft or column read inside another of its kind merged into it), light points with `serves` (kept where drawn; one just outside its room, such as a wall light on the facade line of a balcony, goes to the nearest spot of that room), `storey.heating`, `questions`. Ids come from the reading's (`d3`, `g2`, `b1_beam`, `f4_toilet`), so an element keeps its id when another is removed and two check pages label alike |
| confirm | `v2/answers.py`, `v2/interpret.py`, `v2/confirm.py` | answers applied by code to the reading before the checks (see Confirm); free text turned into edits by one model card; the check page |

Contract additions (`tools/gen_schemas.py`): `storey.heating` (underfloor, radiators, convector_pits, mixed,
unknown), `points[].serves`, top-level `questions` [{id, text, about, at, impact, source (reader, check, verify,
default), kind, unit, options, proposal, default}].
`x_structure` is an extension field (columns, beams and shafts that do not fit a room).

A door with no wall within 0.15 m of it (read off its wall, or in a gap no wall reaches) is held as a question;
confirmed, it gets a short wall of its own. A door read a little off the line of a wall that stops short of it is
moved onto that line first. A window read across a door in the same wall gives way to the door.

### Confirm

The plan stage writes a static check page, `work/plan/check.html` with `check.png`: the original drawing and a clean
redraw of plan.json side by side, every wall, opening and room numbered, the counts, the open questions sorted by
impact with an orange marker at each one's place (each with its options, the default marked, and what it changes), and
the defaults register: every value that changes what renders with its source (printed, reader, default, unknown or
user) and evidence. No server. In guided mode the pause after the plan stage prints the counts, the first questions
with their defaults and the page's path; the skill shows the page at the same point.

**The register becomes questions.** A value the sheet does not print and that changes what renders is a default
(`x_defaults`), and each high-impact one is asked: the ceiling height (number, m), the storey (number; null means
unknown, and the builder then puts the ground one storey below the floor), the door height (asked once, for every
door including the front door: 2.1 m by default, options 2.1, 2.3 and 2.4 m, any number in metres, mm or cm is an
answer too), the height of railings and privacy screens (one question per kind), lowered ceilings drawn without a
height (one question; the default is 0.3 m under the ceiling, and follows an answered ceiling), and, per wall, the
glass: where glass is not read as full height, whether it runs to the floor or sits on a sill (the default is a sill;
a sill height in metres is also an answer), and where it is read as full height, how high it reaches. Real
full-height glazing has a frame at both ends, so the default is a sill of 0.10 m and a head 0.25 m under the ceiling
(never lower than the doors; `geom.FULL_GLASS_SILL`, `FULL_GLASS_HEAD_GAP`), registered as `openings.<id>.sill` and
`.head`, each with its own source: a printed sill (a step under the glass) leaves the head a default, asked ("does the
glass reach the ceiling, or is there a solid band above it?") without touching the printed sill; a printed head leaves
the foot asked; a window with a printed sill and no top gets a number question for its top. The answer is "with a
frame" (the default), "to the ceiling" (head at the ceiling, sill as printed or 0, also when the ceiling is answered in
the same round) or the height of the top of the glass in metres. A glass door in that facade
reaches the same head. An answered default has source "user". A number answer, or the default option, equal to the
default the question showed keeps it a default: the owner has not measured it, so it still follows their other
answers.

**Answers.** The user answers in chat. The host agent writes the answers to `plan_answers.json` at the run root,
`{"answers": {"<question id>": <answer>}}`, and reruns the plan stage. That file is an input of the stage, so the
rerun happens on its own; the model cards are cached, so it costs nothing. Code applies every answer to the reading
before the checks run, so the checks see the answered reading (`v2/answers.py`). Each option of a question carries an
effect, a list of edits on the reading: set a field of an element, remove it, add one (a light point too), set a
storey value, change a room, or give an area to a room. A reader's options are written in the drawing's pixels and
mapped to the page with the reading, every position and pixel length in them. Code checks each edit (a known id, a field that kind of element has, a sane value, a
position near the plan) and applies the valid ones.

- a choice or yes/no question: the option named (the same words, yes or no, or the start of one option);
- a number question: a number, or text such as "2.7", "2.7 m" or "2700 mm" (the unit is read against the range that
  makes sense for the question); the question's edit is applied with the number in it;
- a structured answer `{"effect": [...]}`, which is how the host agent states edits itself;
- a held entry (a question with a `proposal`): "yes" builds it; anything else leaves it out (default "no");
- a removal verify proposed: "remove it" removes it; default "keep it";
- `scale`, asked when no printed dimension could be matched: the true length in metres of the measure it names (the
  front door's width by default, else the widest door or the longest wall), or `{"room": id, "area_m2": n}`. Its
  default is the model's own estimate;
- "default", "as read" or "unknown": the default stands;
- `notes` (or `note_<topic>`): what the owner says that no question asks (the heating, a light over the mirror, a
  door that opens the other way), in their words; it goes through the free-text card below.

**One fact, one question.** Each question knows the facts its answers set (`questions.writes`: a storey value, a
room's ceiling, an element's field). Two questions that set the same facts are shown once (the one that covers more,
then the register's, which shows the value in use); a question whose facts another answer already set is not shown;
both go to `x_dropped`. An answer to either is applied and recorded (a register question whose id is answered is made
even when another answer already set its value), never "no question with this id".

**Free text.** Any other answer (an answer that is not an option and, for a number question, not a number; any answer
to a question with no options, such as one from an old reading or from verify) is turned into edits by one model card
for all of them (`v2/interpret.py`, role `plan_reader`, cached by input hash). The card sees the drawing the reader saw,
the reading's elements with their ids, positions and plan metres, and each question with its free-text answer, and
returns edits; code maps their positions to the page, validates them like any others and applies the valid ones. An
edit code rejects is recorded with its reason. The host calls `interpret` before `finish`. The card also sees what the
reader listed as not building elements (a floor marking, a hatch), and gives each removal or move a `where`: the place
on the drawing the owner's words point at. Free text never changes structure on its own (`answers.guard`): removing a
wall, door, window, railing, column, beam, shaft or room, or moving or resizing one by more than 0.5 m, when the
question was not about that element, is held and becomes its own question with the element marked ("remove it" /
"keep it", default keep); a `where` more than 0.6 m from the element refuses the edit (the note is about something
else).

**Records.** `x_answers` records every answer to every question, from any source: `{id, text, answer, applied,
effects, rejected, note}`; an answered question is not asked again, and an answer to a question that no longer exists
is recorded as not applied. A reader question that changes nothing whatever the answer is not asked; it and the
checks' notes that no answer could change are listed in `x_dropped` (and `report.md`).

Held elements are shown as questions, never built until answered. A check that finds area no room covers does give it
to the room beside it (or makes it a cupboard) by default, because floor and ceiling beat a hole, and says so in its
question; every other check leaves the plan as read until it is answered.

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
light points, the hinge side of single hinged doors where the truth knows it (`door_hinge_right`), scale error. The gate (`realscore.GATES`) is walls 0.95 / 0.95, doors 0.9 / 0.9 (after the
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

Held-out, 20 sheets, 30 Nov 2026, phase C (ingest at the model's native image size, close-ups, door snapping that
keeps the width read; result `plan-real/2026-11-30T034539Z.json`, all reads on the subscription, $0). The metrics
gained door width, rooms with no door, doors outside on both sides, uncovered floor, glazing band and heights;
`annotated` per dataset keeps CubiCasa from being scored on what it does not annotate (sill and head heights there
are generator defaults):

| | walls P / R | room IoU (merged) | doors P / R | door rooms | glazing | invented windows | fixtures R | columns | door width MAE |
|---|---|---|---|---|---|---|---|---|---|
| reader v2, read only | 0.974 / 0.935 | 0.80 (0.84) | 0.90 / 0.87 | 0.89 | 0.88 | 2 | 0.70 | 0.23 | 0.046 m |
| reader v2, checked | 0.975 / 0.944 | 0.80 (0.84) | 0.90 / 0.85 | 0.90 | 0.88 | 2 | 0.69 | 0.23 | 0.056 m |
| reader v2, plan.json | 0.971 / 0.944 | 0.79 (0.84) | 0.90 / 0.84 | 0.90 | 0.88 | 2 | 0.67 | 0.23 | 0.056 m |
| reader v2, confirmed | 0.971 / 0.944 | 0.79 (0.84) | 0.90 / 0.86 | 0.89 | 0.88 | 2 | 0.67 | 0.23 | 0.056 m |

Against the B1 result re-scored with the same metrics (confirmed: doors 0.86 / 0.78, door width MAE 0.105 m, rooms
with no door 12, columns 0.25), the close-ups and the width-keeping snap lift doors and halve the width error;
columns do not improve (small CubiCasa columns are still missed). All 20 sheets are one plan each, so ingest keeps
them whole; the sheet split is measured on a real sale sheet with a private adapter (not in the repository), where
it fixed most of what an end-to-end audit found wrong (structure, door widths, glazing, fixture mounting).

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
