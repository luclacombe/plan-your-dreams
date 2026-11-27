# Contracts: how the stages hand off

Every stage reads and writes files in one run folder. The formats below are the only coupling between stages, so
stages can be built, tested and replaced independently. Schemas: `pyd/spec/*.schema.json` (shared definitions in
`pyd/spec/common.json`). Cross-file checks: `pyd/spec/checks.py`. Example of every file: `examples/sample-01/`.

## Conventions

- Units: metres and degrees.
- Plan axes: x to the right, y up (north on a north-up plan), z up from the finished floor of the storey.
- Heading: 0 = +x, 90 = +y, counter-clockwise.
- Polygons: counter-clockwise, not closed (the last point does not repeat the first).
- Ids: lowercase `[a-z0-9_-]`, unique within their list. Openings and fixtures refer to walls and rooms by id.
- Provenance: any entry may carry `prov: {src, conf, note}`; `src` is one of vector, ocr, vision, legend, default,
  user, hand, derived. Anything the plan does not say goes in `plan.json` `unknowns` with the value used and why.
- Extra fields are allowed everywhere. A stage may add an optional field without a schema change. When another
  stage starts to rely on it, it moves into the schema and this file.
- Every spec file starts with `"schema": "pyd.<name>/0.1"`. `pyd validate <files>` checks schema validity.

## Run folder

| Path | Written by | Read by |
|---|---|---|
| `run.json` | `pyd new`, every stage (status) | all |
| `input/` | `pyd new` (plan image or PDF, brief, reference images) | plan reading, design |
| `plan.json` | plan reading (`pyd read-plan`) | everything after |
| `site.json`, `style.json`, `furnish.json` | design (`pyd design`) | builder, render, report |
| `shots.json` | camera planner (`pyd cameras`) | builder, render, report |
| `build/scene.blend` | builder (`pyd build`) | builder (passes) |
| `passes/<shot>/` | builder | render |
| `render/<shot>/` | render (`pyd render`) | report |
| `tasks/<id>.json` | any stage via `pyd.core.tasks.run_task` | executors, host agent |
| `report/` | report (`pyd report`) | the user |
| `ledger.jsonl` | `pyd.core.openrouter` (every paid call) | budget guard, report |

A stage marks itself in `run.json` (`Run.stage(name, "running" | "done" | "failed", note)`). Stages are rerunnable:
they overwrite their own outputs only.

## Specs

**plan.json (PlanSpec).** What the floor plan says.
- `walls`: a centreline `a -> b`, `thickness`, `kind` (exterior, facade, party, interior, railing, parapet, low),
  `height` (null = up to the ceiling).
- `openings`: on one wall. `at` = distance from `wall.a` to the opening centre along the wall, plus `width`,
  `height` and `sill`. For doors, `door.hinge` is the end of the opening nearer `wall.a` or `wall.b`, `door.swing`
  is the room the leaf opens into, and `open_deg` is how far the builder opens it (default 90).
- `rooms`: `polygon` = the clear interior (inside faces of the walls), `kind`, `outdoor` for balconies and terraces,
  `ceiling.height`.
- `fixtures`: what is built in (kitchen run, tall unit, shower, toilet, column ...), as a `box`. `parts` names the
  parts that can be seen separately (`{"oven": "a built-in oven at eye height"}`); the builder makes each part its
  own object, so the render stage can tell which parts are in the picture.
- `points`: ceiling lights, sockets, TV points; furnishing uses them as hints.
- `storey.ceiling_height` is the default room height.

**box** (fixtures and furniture): `at` = footprint centre, `size` = [width across the front, depth front-to-back,
height], `facing` = the heading the front faces, `z` = base height above the floor (wall-hung items, pendants).

**site.json.** Dwelling type, floor level, storeys above, `north_deg`, the outside context and view (text), and
neighbouring buildings as boxes with heights.

**style.json.** `look` (the style paragraph that ends every paint prompt), `daylight`, `palette`, `surfaces` (wall,
floor, ceiling, overridable per room id or room kind in `by_room`), `materials` per object kind, and `refs`
(reference images with what they show).

**furnish.json.** Movable furniture and decor: `kind`, `room`, `box`, `desc` (what the painter must make of it),
optional `parts`, `refs` (style ref ids), `layer` (shell, style or brief) and `reason`.

**shots.json.** `resolution` (default 1280 x 720, the paint model's 16:9 output), `sensor_mm` (36), and the shots:
`room`, `at`, `eye` (camera height above the floor, default 1.6), `heading`, `pitch` (0 = level), `lens` (mm),
`kind` (interior, outdoor = on a balcony or terrace, exterior = outside the building), `intent`, `user_directed`
(a user asked for this exact shot: later stages may warn but never change it), `warnings`.

## Passes (builder -> render)

`passes/<shot>/`, all at the shot resolution and pixel-aligned:

| File | Content |
|---|---|
| `clay.png` | RGB 8-bit render of the untextured model, approximate colours from style.json, daylight |
| `id.png` | RGBA 8-bit, flat colour per object, no anti-aliasing, glass hidden (so you see through it) |
| `id_glass.png` | as `id.png`, glass drawn |
| `depth.png` | 16-bit grey, linear in camera distance: 1 at `depth.near` (0.3 m), 0 at `depth.far` (12 m) and beyond |
| `normal.png` | RGB 8-bit world-space normal, (n + 1) / 2 |
| `lines.png` | RGBA: black edge lines on transparent, from ID, depth and normal discontinuities, glass edges included |
| `objects.json` | the camera, the files above, and one entry per object (below) |

Each object in `objects.json`: `key` (index), `color` (its sRGB colour in `id.png`), `name`, `spec` (plan,
furnish, site or context), `ref` (the id of the spec entry it builds), `part` (named part or null), `kind`, `room`,
`glass`, `dist` (camera to bounding-box centre, m), `bbox` (projected bounding box, normalised 0-1, y down, or null),
`behind` (partly behind the camera), `center` (world xyz).

How finely the builder must split objects (the render stage describes what it can count):
- Each wall is built as two skins, one per side, each tagged with the room on that side (`outside` for the exterior
  face), and each skin is split into separate objects at every opening (`part`: `seg0`, `seg1`, ... `lintel`,
  `sill`). A pier between two windows is therefore its own object.
- One floor and one ceiling object per room.
- Doors: leaf (`door_leaf`) and frame (`door_frame`), `ref` = the opening id. Windows and glass doors: frame
  (`window_frame`) and glass (`glass`). Railings: `railing`.
- Every fixture and furniture item: at least one object with `ref` = its id; each named part its own object.
- Context (neighbours, ground): `spec: "site"` or `"context"`, `kind: "context"`, `room: null`.

## Render output (render -> report)

`render/<shot>/`: `prompts/v<n>.txt`, `paints/*.png`, `judge/*.json`, and `result.json`:
`{shot, outcome: "pass" | "needs_look" | "failed", chosen: "paints/<file>.png" | null, score, problems: [...],
left_out: [...], cost_usd}`. The report shows `chosen` for each shot and flags anything that is not a pass.

## Task cards

A card (`pyd/spec/task.schema.json`) is one judgement step: `prompt` (text or `@file`), `inputs` (files in the run
folder; images are attached, text is inlined), `output_schema`, `output` (where the result JSON goes) and `tier`
(fast, standard, deep). Stages call `pyd.core.tasks.run_task(run, card)`: the openrouter executor answers it with the
tier's model and the output is validated against `output_schema` (3 attempts, previous errors fed back); the host
executor raises `TaskPending` and the agent running the skill writes the output, then reruns the stage. Stage
validators (geometry, collisions ...) run on the result either way.

## Money

Every paid call goes through `pyd.core.openrouter.chat` / `.image` with `ledger=run` (or a `Ledger`), which writes
the real cost OpenRouter reports to `ledger.jsonl` and checks `run.json` `budget_usd` before the call
(`BudgetExceeded`). Models per role: `pyd/core/models.py`, overridable with `PYD_MODEL_<ROLE>`. The key comes from
`OPENROUTER_API_KEY` or `~/.config/plan-your-dreams/.env`.

## CLI

`pyd new | status | validate` live in `pyd/core/cli.py`. Each stage package adds its own subcommands in
`pyd/<package>/cli.py` with `register(subparsers)`, so stage owners never edit the core CLI:

| Command | Package |
|---|---|
| `pyd read-plan <run>` | `pyd.plan` |
| `pyd synth ...` | `pyd.synth` |
| `pyd design <run>`, `pyd cameras <run>` | `pyd.design` |
| `pyd build <run> [--shots a,b]` | `pyd.build` |
| `pyd render <run> [--shots a,b]` | `pyd.render` |
| `pyd report <run>` | `pyd.report` |
| `pyd task list | show | done <run> ...` | `pyd.executors` |
