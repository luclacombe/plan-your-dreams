# SPEC 04: Render

Status: draft for review. Owns `pyd/render/`, `tests/render/`.

## Purpose

For each shot, turn the passes into an accepted photoreal image or an honest "needs a look":
inventory, prompt, paint, framing check, judge, loop. Writes `render/<shot>/` (`docs/CONTRACTS.md`, Render output).

## Interface

`pyd render <run> [--shots a,b] [--cap N] [--dry-run]`. `--dry-run` compiles prompts and checklists and estimates
cost without painting.

## 1. Inventory (code)

From `objects.json`, `id.png`, `id_glass.png` and `depth.png`, per object and per item (an item = all objects with
the same spec and ref; parts kept apart):
- visible pixels and share of the frame, pixel bounding box, horizontal span (percent from the left);
- in-frame share: projected box clipped by the frame, computed for this item's own objects only;
- hidden share: visible pixels versus the projected box area, so "mostly behind something" is measurable;
- distance, room, whether it is seen through an opening or glass.

## 2. Faint items (code, then the judge)

An item is *barely visible* when it is mostly hidden, mostly outside the frame, tiny, or far and small; a share of 1%
or more is never faint. Faint items are not removed up front. They are marked in the judge's checklist; if the
judge finds one painted bigger, clearer, moved or duplicated, later prompt versions leave it out, and the judge
stops counting its absence as a problem. Whether something is a problem depends on context, so the judge decides.

Prototype lessons that set the rules:
- A room's most prominent object is protected only when that room is a main part of the frame.
- "Far" alone does not make a fully visible, unhidden item faint.

## 3. Prompt (code)

Compiled per shot from the inventory and the specs, never hand-written:
1. Fixed rules: geometry and framing are locked; change only surfaces and light; add nothing.
2. Structure strip: the left-to-right sequence of wall, glass, door and opening at eye level, with widths in percent
   of the frame, one row per separate piece (each pier its own row). For an outdoor or exterior camera, facade
   pieces are described as the facade, not as the room behind the glass.
3. Objects in the camera's room, then rooms seen through openings, each with position (side, percent span for flat
   wall items and cut-off items, distance) and size words from measured size, never from adjectives in the spec.
4. Only the parts that have pixels: a fixture with only its tray visible is described as "only the edge of a shower
   tray shows; the rest is hidden behind the wall". A part with no pixels is never mentioned.
5. Plain wording for regions without objects (a dark far wall is "a plain wall"), and for a door leaf too close to
   show its edges ("a flat white surface").
6. Surfaces per room, then the style's look and daylight paragraphs, then the references for visible kinds only.

The painter's first image is the clay render with the line art over it.

## 4. Paint, check, judge, loop

- Paint: the image model from `pyd/core/models.py`, two at a time.
- Framing check (free): edge alignment between the clay lines and the paint's edges; more than 5% zoom or shift is a
  big mistake and skips the judge.
- Judge (vision model): gets clay, paint and a checklist built from the inventory. It returns problems, each with
  severity (major or minor), part (building, object, view), type (missing, added, moved, resized, changed) and the
  checklist item it concerns, plus the faint items painted wrong.
- Loop per shot:
  1. A paint with no major problems passes.
  2. Up to two object majors of fixable types get one targeted edit, on fresh paints only.
  3. Anything bigger gets a repaint, with a new prompt version if faint items were dropped.
  4. Caps: 6 paints and 2 edits per shot.
  5. A major repeated across paints is reported as a pipeline problem.
  6. State is saved after every step, so the loop resumes.
- Pick: the best passing paint; ties broken by fewer minor problems, then score.

## 5. Prompt checks (free tests)

These invariants run on compiled prompts for every fixture in `tests/render/` and for any run with `--dry-run`. The
prototype's repeated defects were visible in the prompt text before any paint was bought.
- No part with zero pixels is described.
- No fully visible item is called cut off.
- One structure row per separate structural piece.
- No size word contradicts the measured size.
- Every object above the noise floor is described, waived as faint, or a surface.

## 6. Judge calibration

`pyd render calibrate <labels.jsonl>` compares judge verdicts with human labels (image, pass/fail, notes) and reports
agreement, the bad images it caught, and the good ones it kept. Run it whenever the judge model, the painter or the
checklist changes. The labels come from human review pages (spec 05).

## Budget

About $0.05 per paint and $0.012 per judge call (prototype numbers). Typical shot: 2 to 4 paints. The run budget
guard stops the loop; a shot stopped by the budget is "needs a look", not a failure of the run.

## Acceptance

- Prompt checks pass on the sample's passes and on hand-made unit fixtures.
- `pyd render --dry-run` on the sample writes prompts and checklists for every shot for free.
- One paid loop on a few shots confirms the path end to end within $3.
- `result.json` per contract for every shot.
