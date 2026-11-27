# SPEC 01: Plan reading

Status: draft for review. Owns `pyd/plan/`, `pyd/synth/`, `evals/plan/`, `tests/plan/`.

## Purpose

Turn a floor plan image or PDF into `plan.json` (PlanSpec, `docs/CONTRACTS.md`): walls, openings with door swings,
rooms, fixtures and points, in metres, with provenance and the assumptions it made. Everything downstream trusts
this file, so a wrong wall here produces a confidently wrong image later. Getting the plan right, or saying where it
is unsure, matters more than covering every drawing style.

## Interface

- `pyd read-plan <run> [--page N]`: reads `input/plan.*`, writes `plan.json`, `plan_overlay.png` (the extracted plan
  drawn over the original) and `plan_report.md` (validator results, unknowns, low-confidence items).
- `pyd synth sheet <plan.json> -o <png> [--style S]`: draws a plan sheet from a PlanSpec, plus a ground-truth file
  with the px-to-metre transform.
- `pyd synth random --n N --seed S -o <dir>`: random plausible apartments with their sheets.
- `pyd eval plan <dir>`: runs plan reading over a folder of sheets with ground truth and writes a metrics report.

## Pipeline

| Step | How | Output | Checked by |
|---|---|---|---|
| Ingest | PDF pages rasterized at 300 dpi with pypdfium2; images loaded as is | page raster | page found, not blank |
| Triage | task card (fast): where the drawing, legend, title block, scale bar and north arrow are; units and language | sheet regions | regions inside the page |
| Text | task card (standard) on tiles: room names, printed areas, dimension numbers, with approximate positions | labels | every label inside the drawing |
| Scale | code: match dimension numbers to measured pixel lengths, robust fit, cross-check with printed areas | px per metre | residual < 2%, outliers listed |
| Walls | code: binarize, wall mask from stroke thickness (distance transform), centrelines, merge collinear, snap near-axis angles | walls with thickness | walls connected |
| Openings | code: gaps along wall lines; door arcs (arc fit) give hinge and swing; parallel thin lines in a gap mean window | openings | inside their wall, no overlaps |
| Rooms | code: free space with openings closed, polygons simplified with shapely; labels matched by position | rooms | closed, non-overlapping, areas within 5% of printed |
| Symbols | task card (standard) per room crop, legend-aware: fixtures and points with approximate boxes; code snaps them to walls | fixtures, points | inside their room |
| Defaults | ceiling height 2.6 m unless printed, storey level from the title block if present | `unknowns` | every default listed |
| Validate | topology: every door joins two spaces, every room reachable from the entrance | report | failures go back to the step that caused them, 3 tries |

Model steps return positions in tile coordinates; code turns them into metres. The model never invents geometry:
anything it reports that code cannot find in the raster is kept as low confidence and listed in the report.

## Synthetic plans

The generator builds a plausible apartment (footprint, then rooms by type, doors that connect them, windows on
exterior walls, fixtures in wet rooms and kitchens), writes its PlanSpec, and draws it in several drafting styles:
solid or hatched walls, line weights, fonts, with or without dimensions, legend and title block. The drawn sheet and
its PlanSpec are an exact test pair. `examples/sample-01/plan.png` is drawn from the sample's PlanSpec and is the
end-to-end input.

## Evaluation

`evals/plan` scores extracted plans against ground truth: wall IoU (rasterized), opening precision and recall per
kind, door swing accuracy, scale error, room area error, room type accuracy.

Targets on clean synthetic sheets: wall IoU >= 0.9, opening recall >= 0.9, scale error <= 2%. Real plans are checked
by hand against their overlay; real plans of other people are never committed.

## Budget

Model steps cost at most $0.15 per plan. Most of the work is free code.

## Acceptance

- `pyd read-plan` on the sample's drawn sheet yields a plan.json that passes `pyd.spec.checks.plan_errors` and
  meets the targets against the sample's PlanSpec.
- An eval report over at least 20 synthetic plans in at least two styles.
- On a real architect's sheet: the overlay and report show what was found and what was not.

## Open questions

- Vector PDFs: extracting lines directly is more exact than the raster path. Later, behind the same output.
- Plans with angled or curved walls: angles are supported; curves are approximated by segments.
