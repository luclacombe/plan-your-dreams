# SPEC 01: Plan reading

Status: built and tested; the known gap is double-line walls (README, Results). Owns `plan_your_dreams/plan/`, `plan_your_dreams/synth/`, `evals/plan/`, `tests/plan/`.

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

## Pipeline

| Step | How | Output | Checked by |
|---|---|---|---|
| Ingest | PDF pages rasterized at 300 dpi with pypdfium2; images loaded as is | page raster | page found, not blank |
| Triage | task card, role `plan_triage`: where the drawing, legend, title block, scale bar and north arrow are; units and language | sheet regions | regions inside the page |
| Text | task cards, role `plan_reader`, on tiles: room names, printed areas, dimension numbers, with approximate positions | labels | every label inside the drawing |
| Scale | code: match dimension numbers to measured pixel lengths, robust fit; fallbacks below | px per metre | residual < 2%, outliers listed |
| Walls | code: binarize, wall mask from stroke thickness (distance transform), centrelines, merge collinear, snap near-axis angles | walls with thickness | walls connected |
| Openings | code: gaps along wall lines; door arcs (arc fit) give hinge and swing; parallel thin lines in a gap mean window | openings | inside their wall, no overlaps, no T-junction inside a span |
| Rooms | code: free space with openings closed, polygons simplified with shapely; labels matched by position | rooms | closed, counter-clockwise, non-overlapping, areas within 5% of printed |
| Symbols | task card, role `plan_reader`, per room crop, legend-aware: fixtures and points with approximate boxes; code snaps them to walls | fixtures, points | inside their room, parts from `kinds.json` |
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

## Datasets

- **Dev set (synthetic, committed).** Hand-made PlanSpecs in `evals/plan/specs/` (about a dozen layouts: studio,
  one and two bedrooms, corridor and L-shaped plans, a balcony, an angled wall), each drawn by `synth` in several
  drafting styles (solid or hatched walls, line weights, fonts, with or without dimensions, legend, title block and
  scale bar) and perturbations (slight rotation, scan noise, JPEG compression, low resolution, clutter text). A drawn
  sheet and its PlanSpec are an exact test pair. `examples/sample-01/plan.png` is drawn from the sample's PlanSpec
  and is the end-to-end input.
- **Held-out set (real drawings, never committed).** A fixed subset of CubiCasa5K, fetched on demand into a local
  cache that git ignores (size and licence), with its ground truth converted to PlanSpec walls, openings and rooms.
  Used to measure at milestones, never to tune.
- Real plans of other people are never committed; private checks happen outside the repository.

## Evaluation

The `plan-reading` eval scores extracted plans against ground truth: wall IoU (rasterized), opening precision and
recall per kind, door swing accuracy, scale error, room area error, room type accuracy. Each run writes a
`dreams.eval` result with the git commit, dataset hash, models and prompt hashes, so two results compare only when
those match.

Targets on the dev set: wall IoU >= 0.9, opening recall >= 0.9, scale error <= 2%. At most two tuning rounds on the
dev set, then one held-out measurement; fix only failures that repeat.

## Budget

Model steps cost at most $0.15 per plan. Most of the work is free code.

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
