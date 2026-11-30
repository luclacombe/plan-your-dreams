# SPEC 03: Builder

Status: built and tested. Owns `plan_your_dreams/build/`, `tests/build/`.

## Purpose

Turn the specs into a 3D model and, for every shot, the pixel-aligned passes the render stage reads (`docs/CONTRACTS.md`,
Passes). The render stage can only describe what the builder lets it count, so object granularity is part of the
job, not a detail.

## Interface

Stage `build` (`build/stage.py`, interface in `core/stages.py`): the five spec files in, `build/scene.blend` and
`passes/<shot>/` out. Alone: `dreams build <run> [--shots a,b]` (`--shots` is a partial run, recorded
as pending until a full run). A full run renders only the shots whose key changed: the key covers the shared
scene (geometry, lights, sun), the shot's own entry (camera, door leaves), the sample count and the render code, so a
camera edit re-renders that one shot (`work/build/shot_keys.json`); `--force` renders every shot.
`tests/fixtures/passes-minimal/` shows the exact
output of one shot (`objects.json`, clay, id, id_glass, depth, lines) and validates against the `objects` schema.

## Structure

Three layers, so most of the code is testable without Blender:

1. **Geometry (normal Python, no Blender).** From the specs, normalized once with `core.geom.normalize` (wall
   heights, sills, ceilings, box z, eye, pitch and door states all come from there), to a list of objects: mesh
   (vertices, faces), material key, and contract metadata. Opening spans, door leaves and which room lies on each
   side of a wall come from `core.geom`, never re-derived. Deterministic: same specs, same objects in the same order.
   Written to `build/scene.json`.
2. **Blender script (Blender's bundled Python only).** Imports nothing from this package; reads `build/scene.json`
   and the shots, instantiates meshes, materials, lights and cameras, saves the scene, and renders the passes. No
   geometry decisions here. Run through `core.tools.run_blender` (`--python-exit-code 1`, return code checked,
   Blender 4.2 or newer, full output in `build/blender.log`); a missing Blender exits with code 6.
3. **Post-processing (normal Python with numpy).** Line art from ID, depth and normal discontinuities (glass and
   window frame edges included); projected boxes and distances; `objects.json`.

## Geometry rules

- Walls from centrelines and thickness, built as two skins, one per side, split at every opening and at every room
  boundary (`geom.rooms_along`); where another wall meets a face (a junction) there is no skin. Each skin is tagged
  with `side` (of the a to b centreline), `part` (`seg`, `lintel` or `sill`), `seg` (index from a, per side),
  `opening` for lintels and sills, and `room` (`outside` on exterior faces). The prototype showed painters merging
  piers into one big window; the render stage needs them as separate pieces to say so.
- Openings: doors as frame plus leaf. There is no door angle in the plan: each shot carries its own door states
  (`shots.json` `doors`), so leaves are posed per shot with `geom.door_leaf` before that shot's passes are rendered.
  Windows as frame plus glass between sill and head (the head never above the wall; an opening with no `height` gets
  `geom.HEIGHT_DEFAULT` or `DOOR_HEIGHT`, never above the ceiling). Sill 0 with the head at the ceiling is glass from
  the floor up in thin frames (the plan stage's default for full-height glass is a frame at both ends instead: sill
  0.10 m, head 0.25 m under the ceiling, never below a door; "to the ceiling" is an owner's answer, `spec 01`); glazing wider than 1.8 m is a row of panes between mullions. A glass door is a sash
  (stiles, rails, handle) with glass inside it, flush in the glazing next to it. Sliding doors and plain openings.
- One floor and one ceiling per room, the ceiling at the room's own height (lowered ceilings); outdoor rooms get a
  slab 0.1 m below the indoor floor (`OUTDOOR_STEP`) and no ceiling, and the wall skins, sills and railings on an
  outdoor side start at that level. A `railing` wall is a glass balustrade (metal bars when `materials.railing`
  says metal) between posts with a handrail, at the wall's height (about 1.0-1.2 m); a railing 1.5 m or taller (or
  with `x_screen`) is a frosted privacy screen (about 1.8 m). A parapet or low wall is a wall with a coping slab.
  An outdoor floor never takes the home's interior floor colour: `geom.surface` gives it the style's `by_room` text,
  else what the room's name says it is (a green roof (or a garden on a roof) is a low planted green surface, a gravel strip is grey
  gravel, a lawn is green), else the style's `by_kind` text, else by kind (garden: lawn; anything else: light grey
  concrete tiles).
- Structure the plan lists twice (a column, shaft or beam of the same kind and height whose footprint lies inside
  another's) is built once, as the larger one; `scene.merged` says which, and the build check lists it under "built
  once" and in its notes instead of reporting it as unbuilt.
- Indoor area inside the outer walls that no room covers (`scene.unassigned_areas`) gets a bare floor and ceiling
  (`spec` context, `ref` `unassigned<i>`), so the model has no hole; the build check reports it.
- Structure: columns and shafts as boxes from the floor to the ceiling; beams under the ceiling, their depth from
  the box height when given (0.05-1.2 m), else 0.3 m. Structure outside any room (`x_structure`) is built too.
- No radiator under underfloor heating (`storey.heating`) unless the plan placed one, with a warning.
- Context: neighbour boxes from the site spec (`ref` = `neighbour_<index>`), ground at street level (storey level
  times storey height below), sky. The ground is always below the outdoor floor step, never level with a floor:
  with `storey.floor_level` missing it lies one storey down and the build report says so.
- Fixtures and furniture from a small parametric library keyed by `spec/kinds.json`: recognisable blockout shapes
  at the given box (sofa with arms and back, bed with headboard, table with legs ...), not detailed models. The
  parts named in `kinds.json` (oven, sink basin, shower tray, glass and head ...) are separate objects with that
  `part`. Unknown kinds become a plain box, with a warning.
- Mounting: a basin with no base height is wall-hung (a mirror on the wall when a mirror light serves it); a toilet
  is wall-hung when the plan says so or gives a base height, and by default in an apartment (said in the build
  report); a ventilation or heat-recovery unit (words in `desc`) hangs at its `box.z`, 1.2 m when none; a washer
  with a dryer named or stacked, or a box 1.5 m or taller, is two units. `box.z` and the box height from plan.json
  are always kept.
- Ceiling lights from plan points; wall lights at their height on their host wall.

## Build check

`build/check.py`, run by the build stage before Blender (no model, no render): the geometry layer's objects seen
from above, compared with plan.json by code. Every wall built where the plan has it (half its footprint at least)
and no wall where it has none; every door and window with its frame, a window with its glass, a door with its leaf;
every fixture and piece of structure on its footprint and at its height (columns and shafts floor to ceiling, beams
under the ceiling, railings low); every room with its floor and, indoors, its ceiling at the room's height; every
light point built; no built object that refers to nothing in plan.json; no ground level with a floor; no indoor
area in no room (reported with its area); no room without a door; no door whose two sides are both outdoors (sides
measured from where the opening sits, not from labels); the plan items with no object, items an open question holds
back, the kinds not modelled by design (sockets, switches), and the assumptions the build made (unknown storey,
mounting defaults). It writes `work/build/check.json`,
`check.md` and `topview.png` (the built scene from above with the plan's walls outlined) and prints the mismatches;
they are reported, not fatal. It exists because paints alone cannot show that the model matches the plan: a missing
wall, a door without its frame or a column that was never built still renders as a plausible picture.
- Object identity is `(spec, ref, kind, part, side, seg, opening)` and must be unique (`checks.objects_errors`).

## Passes

- Resolution from `shots.json`, 1280 x 720 by default (the painter's output size, so no resampling later).
- Clay: approximate colours from the style spec (oak looks like oak, a stone floor like stone; the prototype found
  that blockout colour steers the painted material) and clear daylight without blown-out windows. Cycles on the CPU
  by default, so every OS gets the same image without a GPU; GPU is opt-in.
- ID: flat colour per object, no anti-aliasing, no dither; glass hidden in `id.png`, drawn in `id_glass.png`. Keys
  are assigned in a stable order of the identity tuple and coded 5 bits per channel (`(key % 32) * 8 + 4`, then
  `key // 32`, `key // 1024`), so colours survive 8-bit rounding and do not change between runs.
- Depth: 16-bit PNG, `ray-distance-linear-16bit`, with `near` and `far` in `objects.json` (distance along the ray,
  not planar z). Normal is optional.
- `objects.json`: per object its key, colour, identity fields, room, glass flag, distance, `center`, and `bbox`:
  the projected box in frame units (0 to 1, y down), not clipped to the frame, null when wholly behind the camera,
  with `behind` set when part of it is.

## Performance

All passes for one shot in under 60 seconds on a recent laptop; the scene is built once per run.

## Tests

- Geometry unit tests without Blender: skins split at openings and room boundaries, no skin at junctions, door
  leaves posed per shot, part objects, unique identities, determinism.
- Post-processing tests on synthetic images: line art, projection, unclipped boxes.
- Blender tests (`@pytest.mark.blender`, skipped when no Blender is found): build the sample; every wall, opening,
  room, fixture and furniture item has objects with the right metadata; every `objects.json` passes the schema and
  `objects_errors`; depth ranges; each shot sees its own room's floor.
- Build check: a clean sample has no mismatch; a wall or fixture taken out of the scene is reported.
- A camera edit re-renders only that shot (Blender replaced by a stub).

## Acceptance

`dreams build` on a run started from `examples/sample-01` writes valid passes for all seven shots within the time
budget, plus a contact sheet of clay and lines in `work/build/` for review.

## Out of scope

Photoreal materials, furniture from model libraries, and animation.
