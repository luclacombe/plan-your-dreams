# SPEC 02: Design (site, style, furniture, cameras)

Status: built and tested. Owns `plan_your_dreams/design/`, `tests/design/`.

## Purpose

Decide what the plan does not say: what is outside, how it looks, what furniture stands where, and where the
cameras go. Two stages (interface in `core/stages.py`):
- `design` (`design/stage.py`): `plan.json` and the brief in, `site.json`, `style.json`, `furnish.json` out.
  Alone: `dreams design <run> [--style NAME]`.
- `cameras` (`design/cameras.py`): `plan.json` and `furnish.json` in, `shots.json` out. Alone:
  `dreams cameras <run> [--shots FILE]`. User-directed cameras are kept as given.

Options become input files so reruns stay make-like: `--style` writes a `style: NAME` line into `input/brief.md`,
and `--shots` copies the file to `input/shots.json`, which the cameras stage reads. Diagnostics go to `work/`:
`work/design/topdown.png` (furniture, no cameras) and `work/cameras/cameras.png` (furniture and the cameras, numbered
like the views in the report). The camera picture is redrawn from the `shots.json` that is there every time the
stage is asked for (ran, up to date or provided), so a hand edit of `shots.json` shows after `dreams cameras <run>`;
the stage output and the guided pause after `cameras` say where `shots.json` (the run root) and the picture are.

## Layers

The default run is complete: a styled, furnished apartment from the plan alone, so a user with no brief still gets
finished rooms. Each furniture item records which pass added it (`layer`: `style` for the rule-based set, `brief`
for edits from the brief; the shell is the plan's own fixtures), so a person can see what each layer added and
extra context never changes the plan reading. Guided mode pauses after `plan` (check the shell) and after `cameras`
(check furniture and camera cones on the top-down image) before any paid painting.

## Site and style

- Site: dwelling type, storeys above, north, context and view text (from the brief, else neutral), neighbour
  massing as simple boxes (box height = building height). The storey level lives in `plan.json`.
- Style: a few named presets written for this project (for example warm-modern, scandinavian, industrial). Keys are
  settled in the schema: `surfaces` (required default wall, floor and ceiling), `by_kind` (per room kind, for
  example bathrooms tiled), `by_room` (per room id, wins over `by_kind`), `materials` (per kind from `kinds.json`,
  plus door, window_frame and railing), `look` and `daylight` paragraphs for the render stage, and `refs` with the
  kinds each reference image is for. `core.geom.surface` is the one lookup every stage uses. An outdoor room's floor
  never falls back to `surfaces.floor` (the interior floor): the designer sets balcony, terrace and loggia floors in
  `by_kind` and a garden, green roof or gravel strip in `by_room`; without that, `geom.surface` reads the
  room's name (green roof, or a garden on a roof: low planted succulents; gravel; lawn) and then its kind. The design check refuses a `by_room`
  outdoor floor equal to the interior floor, and a planted room (`geom.is_planted`) gets no furniture.
- A brief adjusts the preset through one task card (role `designer`, output schema `spec.output_schema("style")`);
  the answer must pass the style schema and a check that every key it uses exists.

## Furniture

1. A rule-based layout per room kind places a sensible set: bedroom (bed with its head against a wall away from the
   door, bedside tables, wardrobe), living (sofa facing the TV point or the main wall, coffee table, rug, lamp),
   dining near the kitchen, study (desk by a window). Plan hints guide it: TV and socket points, ceiling light
   points (dining table under a pendant), windows, door swings.
2. Optionally, one task card (role `designer`) adjusts the set from the brief ("a piano in the living room", "no
   rug"). It returns edits (add, remove, move, describe), not a new layout, so validators can check each edit.
3. Validators (code), passed as the card's `check=`: inside the room, no collisions, door swings clear, walkways at
   least 0.8 m, tall items do not block windows, items the brief asks for are present. An edit that still fails
   after the retries is reported, not silently dropped.

`designer` is the one unmeasured role, so with `dreams new --executor host` the host agent answers these cards:
the stage raises `TaskPending` (exit 3), the host answers with `dreams task show/done`, and the rerun checks the
answers like any other.

The answer files (`work/design/look.json`, `work/design/furniture_edits.json`) are inputs of the stage. To revise an
answer after it was accepted, edit its file and run again: the stage reruns and re-checks the edited answer (no
`--force`, no card reset), and only the stages that read `site.json`, `style.json` or `furnish.json` rerun after it,
because they are judged by those files' hashes.

Kinds come from the shared registry `spec/kinds.json` (54 kinds): category, default size, front, the only legal
part names, whether it stands against a wall, clearance, and whether a camera may stand inside it. The builder makes
the same kinds, so design and builder cannot drift apart. Changes to `kinds.json` go through the orchestrator.

## Cameras

Lessons from the prototype that shape the planner:
- A door leaf or wall edge close to the lens gets painted as an extra door.
- A thin slice of another room seen through a doorway gets invented furniture.
- Moving a camera 40 cm forward turned an unreadable bathroom view into a clear one.
- Steep diagonal views got less faithful paints than views close to square on.

Planner:
1. Candidates per room: corners, doorways looking in, points along the long axis; lens 16 to 24 mm (36 mm sensor),
   eye and pitch from `geom.normalize` defaults (1.6 m, 1.5 m outdoors, level). Shot kinds are `interior` and
   `outdoor` only.
2. Door states per shot (`doors`: opening id to leaf angle, 0 closed to 180): defaults from `geom.door_angle` (front
   doors closed, others open 90). The planner closes a door whose leaf would sit near the lens or block the view,
   and keeps doors open where a glimpse of the next room helps.
3. Score each candidate in 2D by ray casting against walls, posed door leaves (`geom.door_leaf`) and tall
   furniture: share of the room floor seen, key items in frame (bed, sofa, kitchen run ...), heading within about 15
   degrees of a wall axis, at least `checks.MIN_LEAF_CLEARANCE` (0.5 m) from open leaves and columns, not inside a
   solid item, penalties for a near occluder at a frame edge and for slivers of other rooms.
4. Pick at least one shot per room, extra shots for large or multi-use rooms. Only a cupboard or unnamed leftover
   under 4 m2, or anything under 1 m2, is skipped (with a reason): a bathroom, toilet or corridor of any size gets
   a camera. Rooms under 6 m2 use the small-room camera: lens 14 or 16 mm, placed in a corner or just inside a
   doorway (never mid-room), aimed across the longest diagonal, with the lens kept clear of fixtures and walls as far as
   the room allows. Record the score breakdown in `score`.
   At that range a level frame at eye height holds only walls, so a small room's key items (fixtures) are scored at the
   tilt that shows them (up to 36 degrees down, the smaller tilt wins a tie; it becomes the shot's `pitch`), the view
   from the doorway looking in is a candidate even when a fixture stands beside the door (spots may squeeze to 0.1 m
   from low fixtures), and one heading aims at the middle of the fixtures so that a wide lens takes them all in.
   A camera whose view is mostly wall (half the view or more looks at a wall closer than 1 m, and fixtures are not
   what shows) or shows under 30% of the room's floor gets a warning, planned or hand-placed.
5. User-directed shots are copied unchanged and get `warnings` (for example "steep angle: less faithful").

Not in v1: rescoring the chosen shots on their built ID pass and nudging the worst. It would loop cameras, build,
cameras, which the stage order does not express; if the prototype's evidence holds that it is needed, it becomes a
manual `dreams cameras --force` step after a build.

## Tests

- Layout rules and validators on the sample and on synthetic rooms; door states and leaf clearance; planner
  scoring on hand-checked cases.
- Every written file passes its schema and `spec.checks` (`furnish_errors`, `shots_errors`).
- Designer cards against the fake OpenRouter in `tests/conftest.py`, including the host path.

## Acceptance

- On the sample and at least two other plans, both stages write files that pass the schemas, `spec.checks` and the
  validators.
- A top-down image per plan with furniture and camera cones, for review.
- Spend at most $0.10 per run (designer cards only; nothing when the host answers them).

## Out of scope

Exterior shots of the building, multi-storey furnishing, and furniture from 3D model libraries.
