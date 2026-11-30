"""A small parametric library of blockout shapes, keyed by `spec/kinds.json`.

Each builder takes an item's box and returns a Shape: the pieces of the item's own object (`main`) and one list of
pieces per named part. A piece is a mesh with a clay colour. Shapes are recognisable, not detailed: a sofa has arms,
a back and seat cushions, a bed a headboard and a mattress, a table has legs. Parts that only exist as facade
detail (a tall unit's fridge and oven fronts, a wardrobe's doors, a vanity under a basin) are drawn only when the
item names them (`parts`) or its description mentions them; parts that are part of the form (a shower's tray and
glass, a sink's basin and tap) are always drawn.

Local frame of an item: u across the front (along the box's width), v from the back (-d/2) to the front (+d/2),
height measured up from the box's base `z`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from plan_your_dreams.build import colors
from plan_your_dreams.build.mesh import Mesh, frustum, prism, sphere
from plan_your_dreams.core import geom

RGB = colors.RGB
DARK: RGB = (0.07, 0.07, 0.08)
LIGHT: RGB = (0.90, 0.90, 0.88)
METAL: RGB = (0.22, 0.22, 0.24)
STEEL: RGB = (0.62, 0.63, 0.65)
FOLIAGE: RGB = (0.27, 0.46, 0.24)
GLASS: RGB = (0.78, 0.88, 0.92)


@dataclass
class Piece:
    mesh: Mesh
    color: RGB
    glass: bool = False


# words in an item's description or parts that say how it is mounted or what it is
HUNG_WORDS = ("wall-hung", "wall hung", "wall-mounted", "wall mounted", "suspended", "floating")
FLOOR_WORDS = ("floor-standing", "floor standing", "free-standing", "freestanding", "pedestal", "close-coupled")
VENT_WORDS = ("ventilation", "heat recovery", "heat-recovery", "wtw", "hrv", "mvhr", "ventilator")
STACK_WORDS = ("stack", "tower", "dryer on top", "dryer above")
VENT_Z = 1.2  # m: base height of a wall-mounted ventilation unit when the plan gives none
HUNG_GAP = 0.2  # m: a wall-hung toilet bowl hangs this far above the floor


@dataclass
class Shape:
    main: list[Piece] = field(default_factory=list)
    parts: dict[str, list[Piece]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)  # declared parts this shape cannot draw
    defaults: list[str] = field(default_factory=list)  # choices made because the plan said nothing (the build report)


class Ctx:
    """one item's local frame, colours and the primitives the builders use."""

    def __init__(
        self, kind: str, box: dict, parts: dict, desc: str, mat: str, ceiling: float, opts: dict | None = None
    ):
        self.kind, self.parts, self.desc, self.ceiling = kind, parts, (desc or "").lower(), ceiling
        self.opts = opts or {}
        self.text = " ".join([self.desc, *(str(v).lower() for v in parts.values())])
        self.cx, self.cy = box["at"]
        self.w, self.d, self.h = box["size"]
        self.z0 = box.get("z", 0.0)
        self.f = geom.heading_vec(box["facing"])
        self.s = (-self.f[1], self.f[0])  # the box's u axis (see geom.box_corners)
        self.rot = math.atan2(self.s[1], self.s[0])
        self.main, acc = colors.main_and_accent(desc, mat, kind=kind)
        self.accent = acc or colors.shade(self.main, 0.8)
        self.round = "round" in self.desc or "oval" in self.desc
        self.out = Shape()

    # frame
    def xy(self, u: float, v: float) -> tuple[float, float]:
        return (self.cx + self.s[0] * u + self.f[0] * v, self.cy + self.s[1] * u + self.f[1] * v)

    def box(self, u0: float, u1: float, v0: float, v1: float, za: float, zb: float) -> Mesh:
        return prism([self.xy(u0, v0), self.xy(u1, v0), self.xy(u1, v1), self.xy(u0, v1)], self.z0 + za, self.z0 + zb)

    def cyl(self, u: float, v: float, rx: float, ry: float, za: float, zb: float, top: float = 1.0) -> Mesh:
        x, y = self.xy(u, v)
        return frustum(x, y, rx, ry, self.z0 + za, self.z0 + zb, top=top, rot=self.rot)

    def ball(self, u: float, v: float, z: float, r: float, rz: float | None = None) -> Mesh:
        x, y = self.xy(u, v)
        return sphere(x, y, self.z0 + z, r, r, rz or r)

    def want(self, part: str) -> bool:
        return part in self.parts or part in self.desc

    def says(self, *words: str) -> bool:
        return any(w in self.text for w in words)

    def hung(self, default: bool) -> tuple[bool, bool]:
        """(wall-hung?, only by default?): the plan's words first, then a raised base (box z), then the default."""
        if self.says(*HUNG_WORDS):
            return True, False
        if self.says(*FLOOR_WORDS):
            return False, False
        if self.z0 > 0.05:
            return True, False
        return default, True

    # output
    def add(self, mesh: Mesh, color: RGB | None = None, part: str | None = None, glass: bool = False) -> None:
        (self.out.main if part is None else self.out.parts.setdefault(part, [])).append(
            Piece(mesh, color or self.main, glass)
        )


Builder = Callable[[Ctx], None]
BUILDERS: dict[str, Builder] = {}


def builder(*kinds: str) -> Callable[[Builder], Builder]:
    def reg(fn: Builder) -> Builder:
        for k in kinds:
            BUILDERS[k] = fn
        return fn

    return reg


def legs(c: Ctx, top: float, inset: float = 0.04, t: float = 0.05, color: RGB | None = None, part: str | None = None):
    for su in (-1, 1):
        for sv in (-1, 1):
            u, v = su * (c.w / 2 - inset - t / 2), sv * (c.d / 2 - inset - t / 2)
            c.add(c.box(u - t / 2, u + t / 2, v - t / 2, v + t / 2, 0, top), color or c.accent, part)


# ---- fixtures -------------------------------------------------------------------------------------------------------
@builder("kitchen_run", "kitchen_island")
def _kitchen(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2 - 0.02, 0.08, c.h - 0.04))
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2 - 0.02, 0, 0.08), DARK)  # plinth
    top = c.accent if c.accent != colors.shade(c.main, 0.8) else colors.WORDS["quartz"]
    c.add(c.box(-c.w / 2 - 0.01, c.w / 2 + 0.01, -c.d / 2, c.d / 2 + 0.02, c.h - 0.04, c.h), top)


@builder("tall_unit")
def _tall(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))
    spans = {
        "fridge": (0.04, min(1.85, c.h * 0.62), colors.shade(c.main, 1.1)),
        "oven": (1.0, 1.58, DARK),
        "microwave": (1.62, 2.0, DARK),
        "doors": (min(1.85, c.h * 0.62) + 0.02, c.h - 0.04, colors.shade(c.main, 1.05)),
    }
    for name, (za, zb, col) in spans.items():
        if c.want(name):
            c.add(c.box(-c.w / 2 + 0.03, c.w / 2 - 0.03, c.d / 2, c.d / 2 + 0.015, za, min(zb, c.h - 0.02)), col, name)


@builder("sink")
def _sink(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, c.h - 0.01, c.h + 0.002), STEEL)
    c.add(
        c.box(-c.w * 0.4, c.w * 0.4, -c.d * 0.35, c.d * 0.35, c.h - 0.012, c.h + 0.004),
        colors.shade(STEEL, 0.55),
        "basin",
    )
    c.add(c.box(-0.015, 0.015, -c.d / 2 + 0.03, -c.d / 2 + 0.06, c.h, c.h + 0.24), DARK, "tap")
    c.add(c.box(-0.015, 0.015, -c.d / 2 + 0.03, -c.d / 2 + 0.17, c.h + 0.21, c.h + 0.24), DARK, "tap")


@builder("hob")
def _hob(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h + 0.004), DARK)


def _drum_door(c: Ctx, za: float, zb: float) -> None:
    c.add(c.box(-c.w * 0.4, c.w * 0.4, c.d / 2, c.d / 2 + 0.01, za + (zb - za) * 0.15, za + (zb - za) * 0.85), DARK)


@builder("oven", "dishwasher", "washer", "dryer", "fridge", "boiler", "extractor")
def _appliance(c: Ctx) -> None:
    if c.kind in ("washer", "dryer") and (c.h >= 1.5 or (c.kind == "washer" and c.says("dryer", *STACK_WORDS))):
        # a washer and a dryer stacked: two units. A box 1.5 m or taller is the pair; a lower one is the washer
        # with the dryer on top of it.
        unit = c.h / 2 if c.h >= 1.5 else c.h
        for i in range(2):
            za, zb = i * (unit + 0.01), i * (unit + 0.01) + unit
            c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, za, zb))
            _drum_door(c, za, zb)
        return
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))
    if c.kind in ("oven", "dishwasher", "washer", "dryer"):
        _drum_door(c, 0, c.h)
    if c.kind == "fridge":
        c.add(c.box(c.w / 2 - 0.07, c.w / 2 - 0.05, c.d / 2, c.d / 2 + 0.03, c.h * 0.3, c.h * 0.7), DARK)


def _vent(c: Ctx) -> None:
    """a ventilation or heat-recovery unit hangs on the wall at its height: a box with a front panel and duct stubs."""
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))
    c.add(c.box(-c.w * 0.4, c.w * 0.4, c.d / 2, c.d / 2 + 0.01, c.h * 0.15, c.h * 0.85), colors.shade(c.main, 0.85))
    for u in (-0.25, 0.25):
        c.add(c.cyl(u * c.w * 1.6, -c.d * 0.1, 0.06, 0.06, c.h, c.h + 0.12), METAL)


@builder("radiator", "column", "beam", "shaft")
def _plain(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))


@builder("shower")
def _shower(c: Ctx) -> None:
    for su in (-1, 1):
        for sv in (-1, 1):
            u, v = su * (c.w / 2 - 0.02), sv * (c.d / 2 - 0.02)
            c.add(c.box(u - 0.015, u + 0.015, v - 0.015, v + 0.015, 0, c.h), DARK)
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, 0.05), LIGHT, "tray")
    c.add(c.box(-c.w / 2, c.w / 2, c.d / 2 - 0.012, c.d / 2, 0.05, min(c.h, 2.0)), GLASS, "glass", glass=True)
    c.add(c.box(c.w / 2 - 0.012, c.w / 2, -c.d / 2, c.d / 2, 0.05, min(c.h, 2.0)), GLASS, "glass", glass=True)
    c.add(c.cyl(0, -c.d / 2 + 0.2, 0.12, 0.12, c.h - 0.12, c.h - 0.1), METAL, "head")


@builder("bathtub")
def _bath(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h), LIGHT)
    c.add(
        c.box(-c.w / 2 + 0.06, c.w / 2 - 0.06, -c.d / 2 + 0.06, c.d / 2 - 0.06, c.h - 0.01, c.h + 0.004),
        (0.82, 0.84, 0.85),
        "tub",
    )
    c.add(c.box(c.w / 2 - 0.15, c.w / 2 - 0.09, -c.d / 2 + 0.02, -c.d / 2 + 0.2, c.h, c.h + 0.12), METAL, "tap")


@builder("toilet")
def _toilet(c: Ctx) -> None:
    hung, default = c.hung(c.opts.get("hung_default", True))
    if default and hung:
        c.out.defaults.append("toilet")
    if not hung:
        c.add(c.box(-c.w * 0.45, c.w * 0.45, -c.d * 0.1, c.d / 2, c.h - 0.04, c.h), LIGHT)  # seat
        c.add(c.box(-c.w * 0.4, c.w * 0.4, -c.d * 0.1, c.d / 2 - 0.04, 0.02, c.h - 0.04), LIGHT, "bowl")
        c.add(c.box(-c.w * 0.45, c.w * 0.45, -c.d / 2, -c.d / 2 + 0.2, c.h - 0.1, c.h + 0.4), LIGHT, "cistern")
        return
    # wall-hung: the bowl hangs clear of the floor on a concealed cistern, a pre-wall panel with a flush plate
    low = HUNG_GAP if c.z0 < 0.05 else 0.02
    c.add(c.box(-c.w * 0.45, c.w * 0.45, -c.d * 0.1, c.d / 2, c.h - 0.04, c.h), LIGHT)
    c.add(c.box(-c.w * 0.4, c.w * 0.4, -c.d * 0.1, c.d / 2 - 0.04, low, c.h - 0.04), LIGHT, "bowl")
    c.add(c.box(-c.w * 0.4, c.w * 0.4, -c.d / 2, -c.d / 2 + 0.15, -c.z0, 1.15 - c.z0), LIGHT, "cistern")
    c.add(c.box(-0.09, 0.09, -c.d / 2 + 0.15, -c.d / 2 + 0.157, 0.9 - c.z0, 1.0 - c.z0), DARK, "cistern")


@builder("basin")
def _basin(c: Ctx) -> None:
    """wall-hung by default (a slim unit under the worktop, floor clear below); floor-standing only when the plan
    says pedestal or a vanity cabinet on the floor, or when its base (box z) is raised, as given."""
    hung, default = c.hung(not c.want("vanity"))
    if default and hung:
        c.out.defaults.append("basin")
    if c.z0 > 0.05 or not hung:
        c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h), LIGHT)
    else:
        depth = 0.45 if c.want("vanity") else 0.2  # a hung vanity unit or a slim hung basin
        c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, c.h - depth, c.h), LIGHT)
    c.add(c.box(-c.w * 0.38, c.w * 0.38, -c.d * 0.34, c.d * 0.34, c.h - 0.012, c.h + 0.004), (0.8, 0.8, 0.8), "basin")
    c.add(c.box(-0.015, 0.015, -c.d / 2 + 0.03, -c.d / 2 + 0.06, c.h, c.h + 0.2), METAL, "tap")
    if c.want("vanity") and c.z0 > 0.1:
        c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, -c.z0, 0), c.accent, "vanity")
    if c.want("mirror") or c.opts.get("mirror"):  # on the wall above the basin, in front of the wall face
        c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, -c.d / 2 + 0.015, c.h + 0.2, c.h + 1.05), (0.72, 0.78, 0.8), "mirror")


@builder("stair")
def _stair(c: Ctx) -> None:
    n = max(3, round(c.h / 0.18))
    for i in range(n):
        v0 = c.d / 2 - (i + 1) * c.d / n
        c.add(c.box(-c.w / 2, c.w / 2, v0, c.d / 2 if i == 0 else v0 + c.d / n * 2, 0, c.h * (i + 1) / n))


@builder("fireplace")
def _fireplace(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))
    c.add(c.box(-c.w * 0.3, c.w * 0.3, c.d / 2, c.d / 2 + 0.01, 0.1, c.h * 0.6), DARK)


@builder("built_in", "wardrobe")
def _closet(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))
    if c.want("doors"):
        n = max(1, round(c.w / 0.6))
        for i in range(n):
            u0, u1 = -c.w / 2 + c.w * i / n + 0.01, -c.w / 2 + c.w * (i + 1) / n - 0.01
            c.add(c.box(u0, u1, c.d / 2, c.d / 2 + 0.015, 0.03, c.h - 0.03), colors.shade(c.main, 1.03), "doors")


# ---- furniture ------------------------------------------------------------------------------------------------------
@builder("sofa", "armchair")
def _sofa(c: Ctx) -> None:
    arm = min(0.16, c.w * 0.18)
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0.08, 0.3), colors.shade(c.main, 0.9))  # base
    c.add(c.box(-c.w / 2 + arm, c.w / 2 - arm, -c.d / 2, -c.d / 2 + 0.2, 0.3, c.h), colors.shade(c.main, 0.9))  # back
    for s in (-1, 1):
        c.add(
            c.box(s * (c.w / 2 - arm / 2) - arm / 2, s * (c.w / 2 - arm / 2) + arm / 2, -c.d / 2, c.d / 2, 0.3, 0.6),
            colors.shade(c.main, 0.9),
        )
    legs(c, 0.08, color=DARK, t=0.05)
    n = max(1, round((c.w - 2 * arm) / 0.7))
    cw = (c.w - 2 * arm) / n
    for i in range(n):
        u0 = -c.w / 2 + arm + i * cw
        c.add(c.box(u0 + 0.01, u0 + cw - 0.01, -c.d / 2 + 0.2, c.d / 2 - 0.02, 0.3, 0.46), c.main, "cushions")
        c.add(
            c.box(u0 + 0.03, u0 + cw - 0.03, -c.d / 2 + 0.2, -c.d / 2 + 0.38, 0.46, min(c.h - 0.05, 0.78)),
            c.main,
            "cushions",
        )


def _round_or_box(c: Ctx, za: float, zb: float, color: RGB | None = None) -> Mesh:
    if c.round:
        return c.cyl(0, 0, c.w / 2, c.d / 2, za, zb)
    return c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, za, zb)


@builder("coffee_table", "side_table", "dining_table", "outdoor_table", "stool", "bench")
def _table(c: Ctx) -> None:
    top = 0.04 if c.h > 0.3 else 0.03
    c.add(_round_or_box(c, c.h - top, c.h))
    if c.round or c.kind in ("outdoor_table", "side_table"):
        c.add(c.cyl(0, 0, 0.04, 0.04, 0, c.h - top), c.accent)
        c.add(c.cyl(0, 0, min(c.w, c.d) * 0.3, min(c.w, c.d) * 0.3, 0, 0.02), c.accent)
    else:
        legs(c, c.h - top)


@builder("tv_unit", "sideboard", "dresser")
def _cabinet(c: Ctx) -> None:
    lift = 0.12 if c.kind != "dresser" else 0.08
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, lift, c.h))
    legs(c, lift, inset=0.03, t=0.04, color=DARK)
    if c.kind == "tv_unit" and c.want("tv"):
        tw = min(c.w * 0.7, 1.4)
        c.add(c.box(-tw / 2, tw / 2, -c.d / 2 + 0.12, -c.d / 2 + 0.16, c.h + 0.07, c.h + 0.07 + tw * 0.5), DARK, "tv")
        c.add(c.box(-0.1, 0.1, -c.d / 2 + 0.08, -c.d / 2 + 0.2, c.h, c.h + 0.07), DARK, "tv")


@builder("bookshelf")
def _shelf(c: Ctx) -> None:
    t = 0.025
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, -c.d / 2 + 0.01, 0, c.h), colors.shade(c.main, 0.7))
    for s in (-1, 1):
        u0 = -c.w / 2 if s < 0 else c.w / 2 - t
        c.add(c.box(u0, u0 + t, -c.d / 2, c.d / 2, 0, c.h))
    n = max(3, round(c.h / 0.38))
    for i in range(n + 1):
        z = (c.h - t) * i / n
        c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, z, z + t))


@builder("dining_chair", "desk_chair", "outdoor_chair")
def _chair(c: Ctx) -> None:
    seat = 0.45 if c.kind != "desk_chair" else 0.47
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2 + 0.04, c.d / 2, seat - 0.04, seat))
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, -c.d / 2 + 0.04, seat - 0.04, c.h))
    if c.kind == "desk_chair":
        c.add(c.cyl(0, 0, 0.03, 0.03, 0.08, seat - 0.04), DARK)
        c.add(c.cyl(0, 0, c.w * 0.45, c.d * 0.45, 0, 0.08), DARK)
    else:
        legs(c, seat - 0.04, inset=0.01, t=0.04, color=DARK if c.kind == "outdoor_chair" else c.accent)


@builder("desk")
def _desk(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, c.h - 0.04, c.h))
    for s in (-1, 1):
        c.add(
            c.box(
                s * (c.w / 2 - 0.02) - 0.02, s * (c.w / 2 - 0.02) + 0.02, -c.d / 2 + 0.03, c.d / 2 - 0.03, 0, c.h - 0.04
            ),
            c.accent,
        )


@builder("bed")
def _bed(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0.12, 0.3), colors.shade(c.accent, 0.9))
    legs(c, 0.12, inset=0.02, t=0.06, color=DARK)
    c.add(
        c.box(-c.w / 2, c.w / 2, -c.d / 2, -c.d / 2 + 0.06, 0.12, min(1.0, c.h + 0.5)),
        colors.shade(c.accent, 0.8),
        "headboard",
    )
    c.add(c.box(-c.w / 2 + 0.03, c.w / 2 - 0.03, -c.d / 2 + 0.07, c.d / 2 - 0.02, 0.3, c.h), c.main, "mattress")
    if "throw" in c.desc:
        c.add(c.box(-c.w / 2 + 0.02, c.w / 2 - 0.02, c.d * 0.1, c.d * 0.3, c.h, c.h + 0.02), c.accent, "mattress")
    c.add(
        c.box(-c.w * 0.4, c.w * 0.4, -c.d / 2 + 0.1, -c.d / 2 + 0.4, c.h, c.h + 0.12),
        colors.shade(c.main, 1.04),
        "mattress",
    )


@builder("bedside_table")
def _bedside(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0.1, c.h))
    legs(c, 0.1, inset=0.02, t=0.03, color=DARK)
    if c.want("lamp"):
        c.add(c.cyl(0, 0, 0.07, 0.07, c.h, c.h + 0.18), LIGHT, "lamp")
        c.add(c.cyl(0, 0, 0.13, 0.13, c.h + 0.18, c.h + 0.36, top=0.75), (0.93, 0.9, 0.82), "lamp")


@builder("ottoman")
def _ottoman(c: Ctx) -> None:
    c.add(_round_or_box(c, 0.05, c.h))
    legs(c, 0.05, inset=0.03, t=0.04, color=DARK)


# ---- decor, lights, outdoor ----------------------------------------------------------------------------------------
@builder("rug")
def _rug(c: Ctx) -> None:
    c.add(_round_or_box(c, 0, max(c.h, 0.01)))


@builder("plant", "planter")
def _plant(c: Ctx) -> None:
    pr = min(c.w, c.d) * 0.4
    pot_h = min(0.4, c.h * 0.3)
    pot_col = (
        colors.parse(c.desc)[-1]
        if colors.parse(c.desc) and ("pot" in c.desc or c.kind == "planter")
        else colors.WORDS["stone"]
    )
    c.add(c.cyl(0, 0, pr, pr, 0, pot_h, top=0.85), pot_col)
    c.add(c.cyl(0, 0, 0.02, 0.02, pot_h, c.h * 0.65), colors.shade(FOLIAGE, 0.5))
    leaves = (
        (0, 0, c.h * 0.72, 0.28),
        (0.1, 0.05, c.h * 0.9, 0.2),
        (-0.1, -0.05, c.h * 0.55, 0.2),
        (0.08, -0.1, c.h * 0.6, 0.17),
    )
    for u, v, z, r in leaves:
        r = min(r, min(c.w, c.d) * 0.55)
        c.add(c.ball(u * c.w, v * c.d, z, r, r * 1.3), FOLIAGE, "leaves" if c.kind == "plant" else "plant")


@builder("art", "mirror", "curtain")
def _flat(c: Ctx) -> None:
    col = {"mirror": (0.72, 0.78, 0.8), "curtain": colors.shade(c.main, 1.1)}.get(c.kind, c.main)
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h), col)


@builder("floor_lamp", "table_lamp")
def _lamp(c: Ctx) -> None:
    base = c.main if colors.parse(c.desc) else DARK
    r = min(c.w, c.d) / 2
    c.add(c.cyl(0, 0, 0.015, 0.015, 0.03, c.h - 0.3), base)
    c.add(c.cyl(0, 0, r * 0.6, r * 0.6, 0, 0.03), base, "base")
    shade_col = (0.93, 0.9, 0.82) if "linen" in c.desc or "shade" in c.desc else LIGHT
    c.add(c.cyl(0, 0, r, r, c.h - 0.3, c.h, top=0.8), shade_col, "shade")


@builder("pendant_lamp")
def _pendant(c: Ctx) -> None:
    c.add(c.cyl(0, 0, c.w / 2, c.d / 2, 0, c.h, top=0.7), (0.93, 0.9, 0.82))
    top = c.z0 + c.h
    if c.ceiling > top:
        c.add(c.cyl(0, 0, 0.005, 0.005, c.h, c.ceiling - c.z0), DARK, "cord")


@builder("wall_lamp")
def _wall_lamp(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h), METAL)


@builder("other")
def _other(c: Ctx) -> None:
    c.add(c.box(-c.w / 2, c.w / 2, -c.d / 2, c.d / 2, 0, c.h))


# ---- entry point ---------------------------------------------------------------------------------------------------
def build_shape(
    kind: str,
    box: dict,
    parts: dict | None,
    desc: str | None,
    mat: str | None,
    ceiling: float,
    opts: dict | None = None,
) -> Shape:
    """the pieces of one fixture or furniture item. A kind without a builder becomes a plain box.

    opts: what the plan around the item says: `mirror` (a mirror light serves this basin) and `hung_default`
    (a toilet or basin with no mounting words is wall-hung)."""
    fn = BUILDERS.get(kind, _other)
    c = Ctx(kind, box, parts or {}, desc or "", mat or "", ceiling, opts)
    if kind in ("boiler", "extractor") and c.says(*VENT_WORDS):  # a ventilation unit hangs on the wall
        if c.z0 < 0.05:
            c.z0 = VENT_Z
            c.out.defaults.append("vent")
        fn = _vent
    fn(c)
    c.out.missing = [p for p in (parts or {}) if p not in c.out.parts]
    return c.out
