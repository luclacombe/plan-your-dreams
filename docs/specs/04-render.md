# SPEC 04: Render

Status: built and tested. Owns `plan_your_dreams/render/`, `tests/render/`.

## Purpose

For each shot, turn the passes into an accepted photoreal image or an honest "needs a look":
inventory, prompt, paint, framing check, judge, loop. Writes `render/<shot>/` (`docs/CONTRACTS.md`, Render output).

## Interface

- Stage `render` (`render/stage.py`, interface in `core/stages.py`): passes, style, furnishing and shots in,
  `render/` out. Alone: `dreams render <run> [--shots a,b] [--cap N] [--dry-run]`; `--shots` is a partial run
  (`run_stage(..., partial=True)`), recorded as pending until a full run.
- `--dry-run` compiles prompts and checklists into `work/render/<shot>/` and estimates cost, without paid calls and
  without marking the stage done.
- Build and test against `tests/fixtures/passes-minimal/` before the builder exists. Its one synthetic shot holds
  the cases the inventory must get right: wall piers split by windows, glass hidden in `id.png` but shown in
  `id_glass.png`, an outdoor view through the glass, a door leaf next to the camera running off the frame (unclipped
  bbox), and a tall unit whose fridge part shows while its oven part is in frame but has 0 pixels.
  `tests/fixtures/render-minimal/` is the shape of what this stage writes.

## 1. Inventory (code)

From `objects.json`, `id.png`, `id_glass.png` and `depth.png` (decoded with its `near` and `far`), per object and
per item (an item = all objects with the same spec and ref; parts kept apart):
- visible pixels and share of the frame, pixel bounding box, horizontal span (percent from the left);
- in-frame share: projected box clipped by the frame, computed for this item's own objects only;
- hidden share: visible pixels versus the projected box area, so "mostly behind something" is measurable;
- distance, room, whether it is seen through an opening or glass.

## 2. Faint items (code, then the judge)

An item is *barely visible* when it is mostly hidden, mostly outside the frame, tiny, or far and small; a share of 1%
or more is never faint. Faint items are not removed up front. They are marked in the judge's checklist; if the
judge finds one painted bigger, clearer, moved or duplicated, later prompt versions leave it out (`left_out`), and
the judge stops counting its absence as a problem. Whether something is a problem depends on context, so the judge
decides.

Prototype lessons that set the rules:
- A room's most prominent object is protected only when that room is a main part of the frame.
- "Far" alone does not make a fully visible, unhidden item faint.

## 3. Prompt (code)

Compiled per shot from the inventory and the specs, never hand-written:
1. Fixed rules: geometry and framing are locked; change only surfaces and light; add nothing.
2. Structure strip: the left-to-right sequence of wall, glass, door and opening at eye level, with widths in percent
   of the frame, one row per separate piece (each pier its own row). For an outdoor camera, facade pieces are
   described as the facade, not as the room behind the glass.
3. Objects in the camera's room, then rooms seen through openings, each with position (side, percent span for flat
   wall items and cut-off items, distance) and size words from measured size, never from adjectives in the spec.
4. Only the parts that have pixels: a fixture with only its tray visible is described as "only the edge of a shower
   tray shows; the rest is hidden behind the wall". A part with no pixels is never mentioned.
5. Plain wording for regions without objects (a dark far wall is "a plain wall"), and for a door leaf too close to
   show its edges ("a flat white surface").
6. Surfaces per room (`core.geom.surface`), then the style's look and daylight paragraphs, then the references for
   visible kinds only.

The painter's first image is the clay render with the line art over it.

## 4. Paint, check, judge, loop

- Paint: `core.openrouter.image` with role `painter`, at the shot's resolution, two at a time. Never retried on a
  timeout (it may have been billed). Paints are saved as `render/<shot>/paints/v<prompt version>-<n>.png`.
- Framing check (free): edge alignment between the clay lines and the paint's edges; more than 5% zoom or shift is a
  big mistake and skips the judge.
- Judge: a task card with role `judge` whose output schema is `spec.output_schema("verdict")` (self-contained,
  without its tag), run through `core.tasks.run_tasks` with a `check(card, answer)` that every problem names an
  item on that shot's checklist or none, and every faint item it reports is on the checklist. Inputs: clay, paint and the checklist built from the inventory. It
  returns problems, each with severity (major or minor), part (building, object, view), type (missing, added,
  moved, resized, changed, duplicated, framing, style, other) and the checklist item, plus the faint items painted
  wrong.
- Loop per shot:
  1. A paint with no major problems passes.
  2. Up to two object majors of fixable types get one targeted edit, on fresh paints only.
  3. Anything bigger gets a repaint, with a new prompt version if faint items were dropped.
  4. Caps: 6 paints and 2 edits per shot.
  5. A major repeated across paints is reported in `repeated` as a likely pipeline problem.
  6. State is saved after every step, so the loop resumes.
- Pick: the best passing paint; ties broken by fewer minor problems, then score.

## 5. Money

Every call reserves its estimate against the run budget before it is made (`Run.reserve`, thread-safe, so parallel
paints cannot overshoot together) and records its real cost. Spending is breadth-first: every shot gets its first
paint and verdict before any shot gets a retry, and retries go to shots without a pass. A shot stopped by the budget
ends as `needs_look` with `stopped_by: budget` (`credit` when the OpenRouter account ran out); the stage writes every
result and then exits 4, so the next run resumes it. An unreachable judge model stops the shot the same way (`stopped_by: judge`, exit 1) without buying more paints. About $0.05 per paint and $0.015 per judge
call; a typical shot takes 2 to 4 paints.

## 6. Prompt checks (free tests)

These invariants run on compiled prompts for every fixture and for any run with `--dry-run`. The prototype's repeated
defects were visible in the prompt text before any paint was bought.
- No part with zero pixels is described.
- No fully visible item is called cut off.
- One structure row per separate structural piece.
- No size word contradicts the measured size.
- Every object above the noise floor is described, waived as faint, or a surface.

## 7. Judge calibration

Eval `judge-calibration` (`render/evals.py`, `EVALS`): `dreams eval judge-calibration --dataset <dir>`, where the
dataset holds paints with their clay and checklist and a `labels.jsonl` keyed by each paint's sha256. Metrics come
from `core.evals.binary_metrics`: how many good images the judge keeps, how many bad ones it passes, accuracy. Rerun
whenever the judge model, its prompt, the painter or the checklist changes.

A result becomes a trusted entry in `plan_your_dreams/calibration.json` (role, model, prompt sha256) at 100 or more
labels with at least 30 good. Every `result.json` stamps the judge's model, prompt sha256 and that entry's id, or
null, which the report shows as an uncalibrated judge. The judge is chosen now on a private labelled set (only the
numbers are published); a public set grows from sample renders labelled in the review page (spec 05). The painter's
model is measured by the end-to-end eval, which the orchestrator owns.

## Tests

- Inventory, faint rules and prompt compiler on `passes-minimal`: glass handling, unclipped boxes, the 0-pixel oven
  part never described, one structure row per pier.
- The loop against the fake OpenRouter (`tests/conftest.py`): pass, edit, repaint, caps, budget stop, resume.
- `result.json` passes the `result` schema.

## Acceptance

- Prompt checks pass on `passes-minimal` and on the sample's passes.
- `dreams render --dry-run` on the sample writes prompts and checklists for every shot for free.
- One paid loop on a few shots confirms the path end to end within $3.
- A `judge-calibration` result recorded for the chosen judge.

## Out of scope

Video, exterior shots, depth-conditioned image models (not offered through OpenRouter), judge ensembles.
