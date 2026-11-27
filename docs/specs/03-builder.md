# SPEC 03: Builder

Status: draft for review. Owns `pyd/build/`, `tests/build/`.

## Purpose

Turn the specs into a 3D model and, for every shot, the pixel-aligned passes the render stage reads (`docs/CONTRACTS.md`,
Passes). The render stage can only describe what the builder lets it count, so object granularity is part of the
job, not a detail.

## Interface

`pyd build <run> [--shots a,b]` writes `build/scene.blend` and `passes/<shot>/` for each shot.

## Structure

Three layers, so most of the code is testable without Blender:

1. **Geometry (normal Python, no Blender).** From plan, furnish and site specs to a list of objects: mesh (vertices,
   faces), material key, and contract metadata (spec, ref, part, kind, room, glass). Deterministic: same specs, same
   objects in the same order.
2. **Blender script (Blender's bundled Python only).** Reads the object list and the shots as JSON, instantiates
   meshes, materials, lights and cameras, saves the scene, and renders clay, ID, glass ID, depth and normal images.
   No geometry decisions here.
3. **Post-processing (normal Python with numpy).** Line art from ID, depth and normal discontinuities (glass and
   window frame edges included); projected boxes and distances; `objects.json`.

## Geometry rules

- Walls from centrelines and thickness, built as two skins, one per side, each tagged with the room on that side
  (`outside` on exterior faces), and split at every opening: piers, lintels and sills are separate objects. The
  prototype showed painters merging piers into one big window; the render stage needs to see them as separate
  pieces to say so.
- Openings: doors as frame plus leaf, the leaf opened `open_deg` into the swing room on the hinge side; windows as
  frame plus glass at sill height; glass doors, sliding doors and plain openings.
- One floor and one ceiling per room; outdoor rooms get a slab and no ceiling. Railings with their height.
- Context: neighbour boxes from the site spec, ground at street level (floor level times about 3 m below), sky.
- Fixtures and furniture from a small parametric library keyed by the shared kind registry: recognisable blockout
  shapes at the given box (sofa with arms and back, bed with headboard, table with legs ...), not detailed models.
  Named parts (oven, sink, hob, shower tray, glass and head, toilet, basin ...) are separate objects. Unknown kinds
  become a plain box, with a warning.
- Ceiling lights from plan points.

## Passes

- Clay: approximate colours from the style spec (oak looks like oak, a stone floor like stone; the prototype found
  that blockout colour steers the painted material) and clear daylight without blown-out windows.
- ID: flat colour per object, no anti-aliasing, no dither; glass hidden in `id.png`, drawn in `id_glass.png`.
  Colours come from a stable ordering of (spec, ref, part, side, segment), so they do not change between runs.
- Depth and normal: raw data values, no tone mapping.
- Resolution from `shots.json` (default 1280 x 720, the painter's output size, so no resampling later).

## Performance

All passes for one shot in under 60 seconds on a recent laptop; the scene is built once per run. Blender 4.2 LTS or
newer.

## Tests

- Geometry unit tests without Blender: pier split, door leaf placement and swing, room tagging of skins, part
  objects, determinism.
- Blender tests (`@pytest.mark.blender`): build the sample; every wall, opening, room, fixture and furniture item has
  objects with the right metadata; depth and normal ranges; each shot sees its own room's floor.

## Acceptance

`pyd build` on a run started from `examples/sample-01` writes valid passes for all seven shots within the time
budget, plus a contact sheet of clay and lines for review.
