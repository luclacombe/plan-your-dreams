# SPEC 02: Design (site, style, furniture, cameras)

Status: draft for review. Owns `pyd/design/`, `tests/design/`.

## Purpose

Decide what the plan does not say: what is outside, how it looks, what furniture stands where, and where the
cameras go. Two commands:
- `pyd design <run> [--style NAME] [--brief FILE]` writes `site.json`, `style.json`, `furnish.json`.
- `pyd cameras <run> [--shots FILE]` writes `shots.json`. `--shots` takes user-directed cameras, which are kept as
  given.

## Layers

The default run is the shell from the plan alone: fixtures from the plan, neutral style, no furniture. Style,
furniture and the user's brief are separate layers on top (`layer`: shell, style, brief), so extra context never
changes the plan reading, and a person can see what each layer added.

## Site and style

- Site: dwelling type, floor level (from the plan if printed, else a logged default), storeys above, north, outside
  context and view text (from the brief, else neutral), neighbour massing as simple boxes.
- Style: a few named presets written for this project (for example warm-modern, scandinavian, japandi, industrial),
  each with surfaces per room kind (bathrooms tiled, kitchens with a splashback ...), materials per object kind, and
  the look and daylight paragraphs used by the render stage. A brief can pick or adjust a preset through one task
  card (standard tier); the result is validated against the style schema.

## Furniture

1. A rule-based layout per room kind places a sensible set: bedroom (bed with its head against a wall away from the
   door, bedside tables, wardrobe), living (sofa facing the TV point or the main wall, coffee table, rug, lamp),
   dining near the kitchen, study (desk by a window). Plan hints guide it: TV and socket points, ceiling light
   points (dining table under a pendant), windows, door swings.
2. Optionally, one task card per run adjusts the set from the brief ("a piano in the living room", "no rug"). It
   returns edits (add, remove, move, describe), not a new layout, so validators can check each edit.
3. Validators (code): inside the room, no collisions, door swings clear, walkways at least 0.8 m, tall items do not
   block windows, items the brief asks for are present. A failed edit is reported, not silently dropped.

Furniture kinds come from one shared registry (`pyd/spec/kinds.json`, to be added to the contracts): kind, default
size, category, named parts, clearance. The builder makes the same kinds, so design and builder cannot drift apart.

## Cameras

Lessons from the prototype that shape the planner:
- A door leaf or wall edge close to the lens gets painted as an extra door.
- A thin slice of another room seen through a doorway gets invented furniture.
- Moving a camera 40 cm forward turned an unreadable bathroom view into a clear one.
- Steep diagonal views got less faithful paints than views close to square on.

Planner:
1. Candidates per room: corners, doorways looking in, points along the long axis; lens 16 to 24 mm (36 mm sensor),
   eye 1.6 m (1.5 m outdoors), level.
2. Score each in 2D by ray casting against walls and tall furniture: share of the room floor seen, key items in
   frame (bed, sofa, kitchen run ...), heading within about 15 degrees of a wall axis, at least 0.5 m from door leaves
   and columns, penalties for a near occluder at a frame edge and for slivers of other rooms.
3. Pick at least one shot per room (tiny rooms such as a storage cupboard may be skipped with a reason), extra shots
   for large or multi-use rooms. Record the score breakdown in each shot.
4. User-directed shots are copied unchanged and get warnings (for example "steep angle: less faithful").

Later, once the builder exists: rescore the chosen shots on their ID pass (pixel share of key items, slivers) and
nudge the worst ones. Small nudges only; never for user-directed shots.

## Acceptance

- On the sample and at least two other plans, both commands write valid files that pass `pyd.spec.checks` and the
  validators.
- A top-down image per plan with furniture and camera cones, for review.
- Spend at most $0.10 per run (brief task cards only).
