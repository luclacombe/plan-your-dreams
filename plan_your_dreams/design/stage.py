"""Design: plan.json + the brief -> site.json, style.json, furnish.json.

The default run is complete and costs nothing: a style preset, a neutral site and the rule-based furniture layout.
A brief adjusts it through two `designer` task cards (look: style and site; furniture: edits), checked by code and
answered by OpenRouter or, with `--executor host`, by the host agent. Nothing is written until every card is answered,
so a stop (pending host cards, budget) never leaves half a design.

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts). Spec: docs/specs/02-design.md.
"""

from __future__ import annotations

import sys
from typing import Any

from shapely.ops import unary_union

from plan_your_dreams import spec
from plan_your_dreams.core import geom, tasks
from plan_your_dreams.core.runfolder import Run, read_json, write_json
from plan_your_dreams.design import edits, layout, overlay, presets
from plan_your_dreams.design.space import Space
from plan_your_dreams.design.validate import furniture_errors
from plan_your_dreams.spec import checks

NAME = "design"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


ANSWERS = ["work/design/look.json", "work/design/furniture_edits.json"]  # the designer cards' answers


def inputs(run: Run) -> list[str]:
    # the answers are inputs too: an answer the host or the person edits after it was accepted must make the stage
    # run again (the card re-checks it), and the stages that read furnish.json follow through its hash
    return ["plan.json", "input/brief.md", "input/refs", *ANSWERS]


def outputs(run: Run) -> list[str]:
    return ["site.json", "style.json", "furnish.json"]


# ---- defaults ------------------------------------------------------------------------------------------------------
def portable(schema: Any) -> Any:
    """a task-card schema without `propertyNames`, which structured-output providers reject. The real contract is
    enforced by the card's check instead (`check_look` validates style and site against their full schemas)."""
    if isinstance(schema, dict):
        return {k: portable(v) for k, v in schema.items() if k != "propertyNames"}
    if isinstance(schema, list):
        return [portable(v) for v in schema]
    return schema


def default_site(plan: dict) -> dict:
    """neutral: nothing is known about the surroundings unless the brief says."""
    floor = plan["storey"].get("floor_level")
    return {
        "schema": spec.tag("site"),
        "dwelling": "apartment" if floor and floor >= 1 else "other",
        "north_deg": 90,
        "context": {"kind": "other", "view": "an ordinary residential outdoor view, nothing in particular"},
        "neighbours": [],
    }


def refs_in(run: Run) -> list[str]:
    d = run.path("input", "refs")
    return (
        sorted(p.relative_to(run.dir).as_posix() for p in d.glob("*") if p.suffix.lower() in IMAGE_EXT)
        if d.exists()
        else []
    )


# ---- cards ---------------------------------------------------------------------------------------------------------
def plan_view(space: Space) -> dict[str, Any]:
    """the plan as a model needs it to place things: rooms, openings, fixtures, points, in metres."""
    p = space.plan
    return {
        "units": "metres; x right, y up (north); heading 0 = +x, 90 = +y, counter-clockwise",
        "ceiling_height": p["storey"]["ceiling_height"],
        "rooms": [
            {
                "id": r["id"],
                "name": r.get("name"),
                "kind": r["kind"],
                "outdoor": r["outdoor"],
                "area_m2": round(space.polys[r["id"]].area, 1),
                "polygon": r["polygon"],
            }
            for r in p["rooms"]
        ],
        "openings": [
            {
                "id": o["id"],
                "kind": o["kind"],
                "from": [round(c, 2) for c in geom.opening_ends(p, o)[0]],
                "to": [round(c, 2) for c in geom.opening_ends(p, o)[1]],
                "sill": o["sill"],
                "joins": space.joined[o["id"]],
                **({"swings_into": o["door"]["swing"]} if "door" in o else {}),
            }
            for o in p["openings"]
        ],
        "fixtures": [{"id": f["id"], "kind": f["kind"], "room": f["room"], "box": f["box"]} for f in p["fixtures"]],
        "points": [
            {"kind": q["kind"], "at": q["at"], "room": q.get("room")}
            for q in p["points"]
            if q["kind"] in ("ceiling_light", "tv", "socket")
        ],
    }


def furniture_view(items: list[dict]) -> list[dict]:
    return [
        {"id": i["id"], "kind": i["kind"], "room": i["room"], "box": i["box"], "desc": i.get("desc")} for i in items
    ]


LOOK_PROMPT = """You are an interior designer. A home is being rendered from its floor plan; you decide how it looks.

Start from the style preset (preset.json) and adjust it to the brief and to the reference images, if any. Change only
what the brief or the images give a reason to change; keep the rest of the preset. Answer with two parts:

- "style": a complete style (name, look, daylight, palette, surfaces, by_kind, by_room, materials, refs).
  * look: ONE paragraph that ends every paint prompt: the visual language of the home, photographic, no people, no text.
  * daylight: daytime light, ceiling lights off, lamps in view softly warm.
  * surfaces: default wall, floor and ceiling text. by_kind: overrides per room kind (bathrooms tiled, for example).
    by_room: overrides per room id. Use only room ids from plan_summary.json.
  * outdoor rooms (outdoor: true in plan_summary.json) never take the interior floor. Balcony, terrace and loggia
    floors are in by_kind; a garden, a green roof or a gravel strip is its own surface: set its floor in
    by_room by the room's id ("low planted green roof, muted green", "pale grey gravel", "short green lawn").
    Code gives such rooms a matching floor from their name when you say nothing, and no furniture goes on a green roof.
  * materials: one short phrase per object kind: how it looks (colour, material, finish), concrete enough to paint.
  * refs: one entry per reference image: id (lowercase, dashes), file (the path given), about (what it shows that
    matters), kinds (object kinds it is for, optional).
- "site": what is around the home, only what the brief says (dwelling type, storeys_above, north_deg = the plan
  heading of north, context kind and view text, neighbour buildings as boxes with box height = building height,
  placed OUTSIDE the plan). If the brief says nothing, answer neutrally: no neighbours.

Brief:
{brief}
"""

FURNITURE_PROMPT = """You are an interior designer adjusting the furniture of a home. A rule-based layout is in
furnish_base.json (what the plan's fixtures leave open); plan_view.json is the plan in metres.

Apply the brief to the layout with EDITS, never a new layout:
- add: kind, room, at [x, y] (footprint centre), facing (heading the item's front faces; kinds.json says what the front
  is), optionally size [width across the front, depth, height] and z, plus desc (what a painter must paint) and reason.
- remove / move / describe: by the id of an existing furniture item (plan fixtures cannot be changed).
Rules the code will check: every item inside its room; no overlaps; door swings and doorways clear (the leaf of a
door that swings into a room sweeps a quarter circle of its width); tall items (taller than the window sill + 0.4 m)
must not stand in front of a window; keep walkways at least 0.8 m wide; keep the free space in front of wardrobes,
kitchens and appliances. Items you place a little off are nudged to the nearest valid spot by the code, and an edit
that cannot be made valid is sent back to you with the reason.

Be economical: only the edits the brief needs (a brief that only sets a mood needs none), no describe edits for items
whose look the brief does not change (the code describes them from the style), desc under 15 words, reason under 8
words. Moving existing furniture is allowed but rarely needed; prefer adding to free wall space.

Also list in "wanted" every furniture kind (with room, when the brief names one) that the brief explicitly asks for,
and in "unwanted" every kind it rules out ("no rug"). Code checks both lists against the result. If the brief asks
nothing about furniture, return no edits and empty lists.

Allowed furniture kinds: {kinds}.

Brief:
{brief}
"""


def check_look(run: Run, space: Space) -> Any:
    rooms = set(space.rooms)
    footprint = unary_union(list(space.polys.values()))

    def check(card: dict, answer: Any) -> list[str]:
        st, site = answer["style"], answer["site"]
        errs = [f"style.{e}" for e in spec.errors({"schema": spec.tag("style"), **st}, "style")]
        errs += [f"site.{e}" for e in spec.errors({"schema": spec.tag("site"), **site}, "site")]
        if errs:
            return errs
        errs = [
            f"style.by_room: unknown room id {r!r}; rooms are {', '.join(sorted(rooms))}"
            for r in st.get("by_room", {})
            if r not in rooms
        ]
        for rid in st.get("by_room", {}):
            floor = st["by_room"][rid].get("floor")
            if rid in rooms and space.rooms[rid]["outdoor"] and floor and floor == st["surfaces"].get("floor"):
                errs.append(
                    f"style.by_room.{rid}: {rid} is outdoors and cannot have the interior floor ({floor!r}); "
                    "give it an outdoor surface (decking, concrete tiles, gravel, lawn or planting)"
                )
        for k in ("wall", "floor", "ceiling"):
            if not st["surfaces"].get(k):
                errs.append(f"style.surfaces.{k} is required")
        if len(st["look"].split()) < 12:
            errs.append("style.look must be a full paragraph describing the look")
        have = set(refs_in(run))
        seen: set[str] = set()
        for r in st.get("refs", []):
            if r["file"] not in have:
                errs.append(
                    f"style.refs {r['id']}: file {r['file']!r} is not a reference image (images are {sorted(have)})"
                )
            if r["id"] in seen:
                errs.append(f"style.refs: duplicate id {r['id']}")
            seen.add(r["id"])
        for i, n in enumerate(site.get("neighbours", [])):
            if geom.box_polygon(n["box"]).intersection(footprint.buffer(0.3)).area > 0.01:
                errs.append(f"site.neighbours[{i}] overlaps the home; neighbours stand outside the plan")
        return errs

    return check


def combined_check(look: Any, furn: Any) -> Any:
    return lambda card, answer: (look if card["id"] == "design-look" else furn)(card, answer)


ATTEMPTS = {"design-furniture": 2}  # a second furniture answer costs ~7 cents; a third rarely fixes what two did not


def run_cards(run: Run, cards: list[dict], check: Any) -> list[Any | None]:
    """answer each card on its own: a card that still fails after its retries is reported (None), the others go on.
    Cards for the host are all written first, then one TaskPending lists them (a round per batch, not per card)."""
    answers: list[Any | None] = []
    pending: list[str] = []
    for card in cards:
        try:
            answers.append(tasks.run_task(run, card, check, max_attempts=ATTEMPTS.get(card["id"], 3)))
        except tasks.TaskPending as e:
            pending += e.cards
            answers.append(None)
        except tasks.TaskFailed as e:
            print(f"design: {e}", file=sys.stderr)
            answers.append(None)
    if pending:
        raise tasks.TaskPending(pending)
    return answers


def call_id(run: Run, card_id: str) -> str | None:
    try:
        by = read_json(run.path("tasks", f"{card_id}.json")).get("answered_by") or {}
        calls = by.get("calls", [])
    except FileNotFoundError:
        return None
    return calls[0] if calls else None


def failed_reasons(run: Run, card_id: str) -> list[str]:
    try:
        return read_json(run.path("tasks", f"{card_id}.json")).get("errors", [])[-3:]
    except FileNotFoundError:
        return []


# ---- the stage -----------------------------------------------------------------------------------------------------
def run(run: Run, **opts: Any) -> None:
    plan = run.load("plan")
    plan_errs = checks.plan_errors(plan)
    if plan_errs:
        raise spec.SpecError("plan.json", plan_errs)
    space = Space(plan)
    brief_path = run.path("input", "brief.md")
    raw = brief_path.read_text(encoding="utf-8") if brief_path.exists() else ""
    name = presets.style_name(raw) or presets.DEFAULT
    if name not in presets.PRESETS:
        raise spec.SpecError("input/brief.md", [f"unknown style {name!r}; choose one of {', '.join(presets.names())}"])
    brief = presets.brief_text(raw)
    refs = refs_in(run)

    base_style = {"schema": spec.tag("style"), **presets.preset(name)}
    items, notes = layout.layout(plan, space)
    site = default_site(plan)
    style = base_style
    style_src: dict[str, Any] = {"preset": name, "brief": False}

    cards: list[dict] = []
    work = run.path("work", "design")
    if brief or refs:
        write_json(work / "preset.json", presets.preset(name))
        write_json(work / "plan_summary.json", plan_view(space))
        cards.append(
            {
                "id": "design-look",
                "role": "designer",
                "stage": NAME,
                "prompt": LOOK_PROMPT.format(brief=brief or "(no brief; use the reference images)"),
                "inputs": [
                    {"path": "work/design/preset.json", "about": "the style preset to start from"},
                    {"path": "work/design/plan_summary.json", "about": "rooms and openings of the home"},
                    *({"path": r, "about": "reference image"} for r in refs[:6]),
                ],
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "style": portable(spec.output_schema("style")),
                        "site": portable(spec.output_schema("site")),
                    },
                    "required": ["style", "site"],
                    "additionalProperties": False,
                },
                "output": "work/design/look.json",
            }
        )
    if brief:
        write_json(work / "plan_view.json", plan_view(space))
        write_json(work / "furnish_base.json", furniture_view(items))
        cards.append(
            {
                "id": "design-furniture",
                "role": "designer",
                "stage": NAME,
                "prompt": FURNITURE_PROMPT.format(brief=brief, kinds=", ".join(edits.furniture_kinds())),
                "inputs": [
                    {"path": "work/design/plan_view.json", "about": "the plan in metres"},
                    {"path": "work/design/furnish_base.json", "about": "the rule-based furniture layout"},
                ],
                "output_schema": edits.edits_schema(),
                "output": "work/design/furniture_edits.json",
            }
        )

    look_answer: Any = None
    edit_answer: Any = None
    if cards:
        furn_check = edits.make_check(space, items, base_style["materials"])
        check = combined_check(check_look(run, space), furn_check)
        answers = run_cards(run, cards, check)
        by_id = {c["id"]: a for c, a in zip(cards, answers, strict=True)}
        look_answer, edit_answer = by_id.get("design-look"), by_id.get("design-furniture")
        if "design-look" in by_id and look_answer is None:
            notes.append(
                "the brief's style and site could not be applied: " + "; ".join(failed_reasons(run, "design-look"))
            )
        if "design-furniture" in by_id and edit_answer is None:
            notes.append(
                "the brief's furniture edits were not accepted: " + "; ".join(failed_reasons(run, "design-furniture"))
            )
            if saved := furn_check.salvage():  # keep what can stand: a partly adjusted home beats the bare layout
                items, salvage_notes = saved
                notes += [f"salvaged: {n}" for n in salvage_notes]

    if look_answer:
        style = {"schema": spec.tag("style"), **look_answer["style"]}
        site = {"schema": spec.tag("site"), **look_answer["site"]}
        style_src = {"preset": name, "brief": bool(brief), "refs": len(refs), "call": call_id(run, "design-look")}
    materials = style.get("materials", {})
    if edit_answer:
        items, errs, edit_notes = edits.apply_edits(items, edit_answer["edits"], space, materials)
        if errs:  # the card's check applied the same edits, so this cannot happen
            raise spec.SpecError("furniture edits", errs)
        notes += edit_notes
        if edit_answer.get("notes"):
            notes.append(f"designer: {edit_answer['notes']}")
    for it in items:
        if it["layer"] == "brief":
            cid = call_id(run, "design-furniture")
            it["prov"] = {"src": "derived", "note": "from the brief", **({"call": cid} if cid else {})}
    for it in items:  # style layer descriptions follow the final style; brief ones keep the model's words
        if it["layer"] == "style" and not it.get("x_described"):
            it["desc"] = layout.describe(it, materials)
            it.setdefault("prov", {"src": "derived", "note": "rule-based layout"})

    leftover = furniture_errors(space.plan, {"items": items}, space)
    notes += [f"validator: {e}" for e in leftover]
    furnish: dict[str, Any] = {"schema": spec.tag("furnish"), "items": items}
    if notes:
        furnish["x_notes"] = notes
    style = {**style, "x_source": style_src}
    if e := spec.errors(furnish) + checks.furnish_errors(space.plan, furnish):
        raise spec.SpecError("furnish.json", e)
    for n, obj in (("site", site), ("style", style), ("furnish", furnish)):
        run.save(n, obj)
    overlay.render_topdown(plan, furnish, None, run.path("work", "design", "topdown.png"))
    if notes:
        print("design notes:\n  " + "\n  ".join(notes), file=sys.stderr)
