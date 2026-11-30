"""Prompt and checklist compiler (spec 04, section 3): from the inventory and the specs, never hand-written.

Every line says what the camera sees, not what the catalogue says: only parts with pixels, cut-off things as
cut off, size words from the measured size, positions as spans of the frame. The judge's checklist is compiled from
the same inventory, with the names (labels) the judge must use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plan_your_dreams.core import geom
from plan_your_dreams.render.inventory import Inventory, Item
from plan_your_dreams.render.structure import CLOSE_LEAF, Row, strip

RULES = (
    "The first attached image is a plain, untextured 3D model render of a real home, seen from one camera. Its "
    "geometry is exact and must not change. Turn it into a photorealistic interior photograph of exactly this view.\n\n"
    "Thin dark lines in the first image trace the exact edges of every wall, ceiling, opening, door and object. They "
    "are construction guides only: keep every edge exactly on its line, and do not draw the lines in the photo.\n\n"
    "Keep exactly the same camera position, height, angle, lens and framing, and every wall, ceiling edge, door, "
    "opening, window, column, unit and piece of furniture in the same place, at the same size and the same "
    "proportions. Do not move, widen, lengthen or enlarge anything. You only change surfaces and light: real "
    "materials, soft realistic daylight and shadows, and realistic shapes for the simple blocks within the same "
    "footprint. Pictures, shelves and screens on a wall stay flat on that wall.\n\n"
    "Keep every object the render shows, and add nothing: no extra doors, doorways, openings, windows, furniture, "
    "rugs, mats, lamps, plants or decorations beyond what the render shows."
)
RULES_LEFT_OUT = (
    " A few small or far-away things the render shows are not listed below: paint them exactly as they appear in "
    "the render, just as small and faint, in the same place, never bigger or clearer."
)
RULES_LAMPS = (
    " Each lamp keeps exactly the shade the render shows: its light comes from inside the shade, and no bulb, globe or "
    "other piece hangs below it or sticks out of it."
)
LAMP_KINDS = {"lamp", "floor_lamp", "pendant_lamp", "table_lamp", "wall_lamp"}
FRAMING = (
    "Framing is locked: the output must show exactly the same field of view as the first image, edge to edge. Do not "
    "zoom out, do not widen the view and do not reveal anything outside its borders."
)
SIZE_WORDS = {"tiny", "small", "little", "large", "big", "huge", "oversized", "giant", "massive", "enormous"}
SMALL, LARGE = 0.003, 0.08  # share of the frame: "small in the picture" below, "large in the picture" above
FLAT_DEPTH = 0.12  # metres: a box this thin hangs flat on a wall (pictures, mirrors, screens)


# ---- the specs the compiler reads -----------------------------------------------------------------------------------
@dataclass
class Scene:
    """the spec files render reads, indexed. Any of them may be missing (a fixture run): text falls back to the
    names in objects.json."""

    style: dict[str, Any] = field(default_factory=dict)
    furnish: dict[str, Any] = field(default_factory=dict)
    plan: dict[str, Any] = field(default_factory=dict)
    site: dict[str, Any] = field(default_factory=dict)

    def entry_of(self, spec: str, ref: str | None) -> dict[str, Any]:
        """the spec-file entry behind an object (by its `spec` and `ref` in objects.json), {} when there is none."""
        if spec == "furnish":
            return next((x for x in self.furnish.get("items", []) if x["id"] == ref), {})
        if spec == "plan":
            for key in ("fixtures", "openings", "rooms", "walls"):
                e = next((x for x in self.plan.get(key, []) if x["id"] == ref), None)
                if e:
                    return e
        return {}

    def entry(self, it: Item) -> dict[str, Any]:
        return self.entry_of(it.spec, it.ref)

    def room(self, rid: str | None) -> dict[str, Any]:
        return next((r for r in self.plan.get("rooms", []) if r["id"] == rid), {"id": rid, "kind": "other"})

    def room_name(self, rid: str | None) -> str:
        if rid in (None, "outside"):
            return "outside"
        r = self.room(rid)
        return (r.get("name") or str(rid).replace("_", " ")).lower()


@dataclass
class Compiled:
    shot: str
    version: int
    text: str
    lines: list[tuple[str | None, str]]  # (item label or None, line) for every object line, for the prompt checks
    rows: list[Row]
    images: list[Path]  # reference images after the clay (style refs for kinds in view)
    left_out: list[str]
    checklist: str = ""


# ---- words -------------------------------------------------------------------------------------------------------
def words(kind: str) -> str:
    return kind.replace("_", " ")


def strip_size_words(text: str) -> str:
    """size comes from the measurement, never from an adjective in the spec."""
    out = re.sub(r"\b(" + "|".join(sorted(SIZE_WORDS)) + r")\b,?\s*", "", text, flags=re.I)
    out = re.sub(r"\b(a|an) ([aeiou])", lambda m: f"an {m.group(2)}", re.sub(r"\s{2,}", " ", out)).strip()
    return re.sub(r"[;,]\s*$", "", re.sub(r";\s*;", ";", out))


def side(cx: float) -> str:
    return "on the left" if cx < 0.33 else ("in the centre" if cx < 0.67 else "on the right")


def far_words(d: float | None) -> str:
    if d is None:
        return ""
    return ", close to the camera" if d < 2.0 else (f", about {d:.0f} m away" if d > 3.5 else "")


def span(x0: float, x1: float) -> str:
    return f"{round(100 * x0)}–{round(100 * x1)}% of the width"


def size_class(share: float) -> str | None:
    return "small" if share < SMALL else ("large" if share > LARGE else None)


def spec_kind(scene: Scene, it: Item) -> str:
    return scene.entry(it).get("kind") or it.kind


def is_flat(scene: Scene, it: Item) -> bool:
    box = scene.entry(it).get("box")
    return bool(box and box["size"][1] <= FLAT_DEPTH) or spec_kind(scene, it) in ("art", "mirror", "curtain")


def looks(scene: Scene, it: Item) -> str:
    """what it looks like, with no word about a part that does not show."""
    if it.category == "context":
        return "a neighbouring building"
    if it.category == "railing":
        return "a railing"
    e = scene.entry(it)
    k = spec_kind(scene, it)
    desc = e.get("desc") or ""
    hidden = it.hidden_parts
    if not desc or any(re.search(rf"\b{re.escape(p)}", desc, re.I) for p in hidden):
        mat = scene.style.get("materials", {}).get(k)
        name = words(k) if k not in ("fixture", "furniture", "decor", "other", "light") else words(it.label)
        desc = f"a {name}" + (f" with {mat}" if mat else "")
    return strip_size_words(desc)


def part_text(scene: Scene, it: Item, part: str) -> str:
    t = (scene.entry(it).get("parts") or {}).get(part)
    return strip_size_words(t) if t else f"the {words(part)}"


def edge_words(edges: list[str]) -> str:
    e = [x for x in edges if x in ("left", "right", "top", "bottom")]
    return (", ".join(e[:-1]) + " and " + e[-1] + " edges") if len(e) > 1 else f"{e[0]} edge" if e else "edge"


def where(scene: Scene, it: Item) -> str:
    s = it.stats
    out = side(s.cx)
    if s.box and (is_flat(scene, it) or s.cut_off or s.dist < 2.0):
        out += f", at {span(s.box[0], s.box[2])}"
    return out + far_words(s.dist)


def visibility(scene: Scene, it: Item) -> str:
    """how much of it shows, measured; '' when it is plainly, fully in view."""
    s = it.stats
    if it.category == "context":
        return "seen through the glass; keep it as the render shows it" if s.through_glass >= 0.5 else ""
    shown = it.visible_parts
    body_px = s.px - sum(it.parts[p].px for p in it.parts)
    if it.parts and body_px / max(1, s.px) < 0.05 and shown:  # only some parts show
        rest = "outside the picture" if s.cut_off else "hidden behind nearer things"
        return f"only {' and '.join(part_text(scene, it, p) for p in shown)} shows; the rest of it is {rest}"
    bits = []
    if s.cut_off:
        if s.in_frame < 0.5 and s.share < 0.015:
            bits.append(
                f"only part of it shows at the {edge_words(s.edges)}; the rest is outside the picture. "
                "Paint just that part, no bigger than in the render, and do not bring more of it into view"
            )
        else:
            bits.append(f"it is cut off by the {edge_words(s.edges)}; keep it cropped exactly like that")
    elif s.hidden >= 0.5:
        bits.append("it is partly hidden behind nearer things; show only what the render shows")
    if it.parts and shown and len(shown) < len(it.parts):
        bits.append(f"of its parts, only {' and '.join(part_text(scene, it, p) for p in shown)} shows")
    sc = size_class(s.share)
    if sc == "small":
        bits.append("small in the picture; keep it exactly that small")
    elif sc == "large":
        bits.append("large in the picture")
    return "; ".join(bits)


def describe(scene: Scene, it: Item) -> str:
    vis = visibility(scene, it)
    base = looks(scene, it)
    if vis.startswith("only ") and "the rest of it" in vis:
        return f"{vis} (it is {base})"
    shown = [p for p in it.visible_parts if not re.search(rf"\b{re.escape(words(p))}", base, re.I)]
    if shown and "of its parts" not in vis:
        base += "; with " + " and ".join(part_text(scene, it, p) for p in shown)
    return re.sub(r"\s*;\s*;", ";", base + (f"; {vis}" if vis else ""))


# ---- structure rows ------------------------------------------------------------------------------------------------
def row_text(scene: Scene, inv: Inventory, r: Row) -> str:
    kind, _, rest = r.piece.partition(":")
    d = far_words(r.dist)
    if kind == "wall":
        return f"solid wall{d}"
    if kind == "window":
        o = scene.entry(_opening_item(inv, rest)) if _opening_item(inv, rest) else {}
        what = {"window": "a window", "glass_door": "a glass door", "sliding_door": "a glass sliding door"}.get(
            o.get("kind", ""), "glass (a window or glass door)"
        )
        if inv.outdoor_cam:
            inside = [scene.room_name(b) for b in r.beyond if b != "outside"]
            return f"{what}, looking into the {' and the '.join(inside)}{d}" if inside else f"{what}{d}"
        beyond = ["the outside" if b == "outside" else f"the {scene.room_name(b)}" for b in r.beyond]
        return f"{what} with {' and '.join(beyond) or 'the outside'} behind it{d}"
    if kind == "leaf":
        it = _opening_item(inv, rest)
        leaf = it.parts.get("leaf") if it else None
        if leaf and leaf.dist < CLOSE_LEAF and leaf.in_frame < 0.7:
            return (
                "a flat plain white surface right next to the camera (the edge of an open door): keep it plain, "
                "with no handle, no hinges and no second door"
            )
        room = it.room if it else None
        if room in (inv.cam_room, None) or inv.outdoor_cam:
            return f"an open door leaf, swung open toward the camera into this room{d}"
        return f"an open door leaf, swung open away from the camera into the {scene.room_name(room)}{d}"
    if kind == "room":
        return f"an open doorway through to the {scene.room_name(rest)}{d}"
    if kind == "outside":
        return "open view to the outside"
    if kind == "railing":
        return f"a railing{d}"
    if kind == "column":
        return f"a column, floor to ceiling{d}"
    if kind == "context":
        return f"the neighbouring building{d}"
    return f"{r.piece}{d}"


def structural(scene: Scene, inv: Inventory) -> set[str]:
    """fixtures that are part of the building's structure across the frame (columns)."""
    return {it.ref for it in inv.items if it.ref and spec_kind(scene, it) in ("column",)}


def _opening_item(inv: Inventory, opening: str) -> Item | None:
    return next((it for it in inv.items if it.category == "opening" and it.ref == opening), None)


def structure_block(scene: Scene, inv: Inventory, rows: list[Row]) -> list[str]:
    head = (
        "Structure across the picture, from the left edge to the right edge, at eye level and above. This is the "
        "fixed layout of the building: keep every part exactly this wide and in this order; never add, remove, "
        "merge, split, widen or move a wall, window, door or opening:"
    )
    if inv.outdoor_cam:
        head = head.replace("of the building", "of the facade in front of you")
    out = [head]
    for r in rows:
        r.text = row_text(scene, inv, r)
        out.append(f"- {span(r.x0, r.x1)}: {r.text}")
    return out


# ---- the prompt ----------------------------------------------------------------------------------------------------
def _groups(inv: Inventory) -> tuple[list[Item], dict[str, list[Item]], list[Item]]:
    """(objects in the camera's own space, rooms seen beyond -> their items, outside context)."""
    here, beyond, outside = [], {}, []
    for it in inv.visible():
        if it.category in ("opening",):
            continue
        if it.category == "context" or it.room in (None, "outside"):
            if it.category != "surface":
                outside.append(it)
            continue
        if it.room == inv.cam_room:
            here.append(it)
        else:
            beyond.setdefault(it.room, []).append(it)
    return here, beyond, outside


def compile_prompt(
    scene: Scene,
    inv: Inventory,
    version: int = 1,
    left_out: list[str] | tuple[str, ...] = (),
    run_dir: Path | None = None,
) -> Compiled:
    left = set(left_out)
    rows = strip(inv, structural(scene, inv))
    lines: list[tuple[str | None, str]] = []
    lamps = any(spec_kind(scene, it) in LAMP_KINDS for it in inv.visible() if not it.faint)
    rules = RULES + (RULES_LAMPS if lamps else "") + (RULES_LEFT_OUT if left else "")
    out = [rules, "", *structure_block(scene, inv, rows), ""]
    here, beyond, outside = _groups(inv)
    cam = scene.room_name(inv.cam_room)
    if inv.outdoor_cam:
        out.append(f"You are standing outside, on the {cam}, looking at the facade and in through the glass.")
    else:
        out.append(f"You are standing in the {cam}.")
    objs = sorted(
        [it for it in here if it.category in ("object", "railing") and it.label not in left], key=lambda i: i.stats.cx
    )
    if objs:
        out.append("\nOut here, from left to right:" if inv.outdoor_cam else "\nIn this room, from left to right:")
        for it in objs:
            line = f"- {where(scene, it)}: {describe(scene, it)}."
            lines.append((it.label, line))
            out.append(line)
    for rid, its in sorted(beyond.items(), key=lambda kv: _cx(kv[1])):
        share = sum(i.stats.share for i in its)
        tg = sum(i.stats.through_glass * i.stats.share for i in its) / max(1e-9, share)
        dist = sorted(i.stats.dist for i in its)[len(its) // 2]
        head = (
            f"\nThrough the {'glass' if tg >= 0.5 else 'opening'} {side(_cx(its))}, about {dist:.0f} m away, you see "
            f"part of the {scene.room_name(rid)}."
        )
        if share < 0.01:
            head += " Only a small piece of it shows; keep it exactly that small."
        out.append(head + " What shows of it, exactly as in the render:")
        for it in sorted(
            [i for i in its if i.category in ("object", "railing") and i.label not in left], key=lambda i: i.stats.cx
        ):
            line = f"- {where(scene, it)}: {describe(scene, it)}."
            lines.append((it.label, line))
            out.append(line)
        for it in sorted(
            [i for i in its if i.kind == "wall" and i.stats.share >= 0.003 and i.stats.box], key=lambda i: i.stats.cx
        ):
            box = it.stats.box
            assert box
            out.append(f"- at {span(box[0], box[2])}: a plain wall{far_words(it.stats.dist)}, nothing on it.")
    ctx = [it for it in outside if it.label not in left]
    if ctx or inv.sky_share > 0.005:
        out.append("\nOutside, through the glass:")
        for it in sorted(ctx, key=lambda i: i.stats.cx):
            line = f"- {where(scene, it)}: {describe(scene, it)}."
            lines.append((it.label, line))
            out.append(line)
        view = (scene.site.get("context") or {}).get("view")
        if view and inv.sky_share > 0.005:
            out.append(f"- {view}")
    out += surfaces(scene, inv)
    out += no_window_lines(scene, inv)
    style = scene.style
    out.append("")
    out += [t for t in (style.get("daylight"), style.get("look")) if t]
    refs = style_refs(scene, inv, run_dir)
    if refs:
        what = ", ".join(f"image {i + 2}: {r['about']}" for i, r in enumerate(refs))
        out.append(
            f"\nThe other attached images are references for materials and products only ({what}). Do not copy their "
            "rooms, windows, layout or furniture positions; the first image decides all geometry."
        )
    out += ["", FRAMING]
    return Compiled(
        shot=inv.shot,
        version=version,
        text="\n".join(out).strip() + "\n",
        lines=lines,
        rows=rows,
        images=[Path(r["file"]) if run_dir is None else run_dir / r["file"] for r in refs],
        left_out=sorted(left),
    )


def _cx(its: list[Item]) -> float:
    total = sum(i.stats.share for i in its) or 1.0
    return sum(i.stats.cx * i.stats.share for i in its) / total


def surfaces(scene: Scene, inv: Inventory) -> list[str]:
    """surface texts per room in view (core.geom.surface), largest rooms first."""
    seen: dict[str, set[str]] = {}
    for it in inv.visible():
        if it.category == "surface" and it.room and it.room != "outside":
            seen.setdefault(it.room, set()).add(it.kind)
    out = []
    for rid in sorted(seen, key=lambda r: -inv.room_share.get(r, 0)):
        room = scene.room(rid)
        bits = [
            f"{w}: {t}"
            for w in ("wall", "floor", "ceiling")
            if w in seen[rid] and (t := geom.surface(scene.style, room, w))
        ]
        if bits:
            out.append(f"- the {scene.room_name(rid)}: " + "; ".join(bits) + ".")
    return ["\nSurfaces:", *out] if out else []


def no_window_lines(scene: Scene, inv: Inventory) -> list[str]:
    """rooms in view that have no window at all: painters invent one to light them (prototype, bathroom views)."""
    objs = inv.passes.meta["objects"]
    if not any(o["glass"] for o in objs):
        return []
    lit = {o["room"] for o in objs if o["glass"]}
    rooms = {it.room for it in inv.visible() if it.room and it.room != "outside" and it.category == "surface"}
    dark = sorted(r for r in rooms - lit if not scene.room(r).get("outdoor"))
    return [f"\nThe {scene.room_name(r)} has no window: never add one; its ceiling light is on." for r in dark]


def style_refs(scene: Scene, inv: Inventory, run_dir: Path | None) -> list[dict[str, Any]]:
    kinds = {spec_kind(scene, it) for it in inv.visible() if it.stats.in_frame >= 0.5 or it.stats.share >= 0.015}
    kinds |= {it.kind for it in inv.visible() if it.category == "surface" and it.stats.share >= 0.015}
    out = []
    for r in scene.style.get("refs", []):
        if set(r.get("kinds") or []) & kinds and (run_dir is None or _own_ref(run_dir, r["file"])):
            out.append(r)
    return out


def _own_ref(run_dir: Path, file: str) -> bool:
    """a reference image is a file inside <run>/input/refs: a style.json (possibly someone else's) must not make the
    renderer read and upload any other file on the machine, so an absolute path or a `..` is not a reference."""
    p = (run_dir / file).resolve()
    return p.is_file() and p.is_relative_to((run_dir / "input" / "refs").resolve())


# ---- the judge's checklist -----------------------------------------------------------------------------------------
def checklist(scene: Scene, inv: Inventory, rows: list[Row]) -> str:
    cam = scene.room_name(inv.cam_room)
    out = [
        f"Camera: standing outside, on the {cam}, looking at the facade."
        if inv.outdoor_cam
        else f"Camera: standing in the {cam}."
    ]
    out.append("\nStructure across the picture, left to right, at eye level and above:")
    for r in rows:
        out.append(f"- {span(r.x0, r.x1)}: {r.text or row_text(scene, inv, r)}")
    out.append("\nObjects in the render, left to right. Each line starts with its checklist label in brackets:")
    here, beyond, outside = _groups(inv)
    objs = [
        i
        for i in here + [x for v in beyond.values() for x in v] + outside
        if i.category in ("object", "railing", "context")
    ]
    for it in sorted(objs, key=lambda i: i.stats.cx):
        room = "this room" if it.room == inv.cam_room else f"the {scene.room_name(it.room)}"
        mark = f" BARELY VISIBLE ({', '.join(it.faint)})." if it.faint else ""
        vis = visibility(scene, it) or "in view"
        out.append(f"- [{it.label}] in {room}, {where(scene, it)}: {vis}.{mark} Looks like: {looks(scene, it)}")
    surf = surfaces(scene, inv)
    if surf:
        out += surf
    out.append(
        "\nNothing else is in the render: anything not listed here and not visible in the render is an addition."
    )
    return "\n".join(out) + "\n"


def labels(inv: Inventory) -> set[str]:
    """every label the checklist names."""
    return {it.label for it in inv.visible() if it.category in ("object", "railing", "context")}
