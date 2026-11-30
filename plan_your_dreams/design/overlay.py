"""Top-down review image: the plan's rooms and walls, doors with their leaves, fixtures, furniture by layer and the
cameras with their view cones. A person checks this before any paid painting (guided mode pauses after `cameras`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from plan_your_dreams.core import geom

PX_PER_M = 90
CONE_RADIUS = 2.0
MARGIN = 40
COLORS = {
    "room": (244, 240, 232),
    "outdoor": (226, 236, 222),
    "wall": (60, 60, 60),
    "window": (90, 170, 220),
    "door": (150, 100, 60),
    "fixture": (170, 170, 170),
    "style": (110, 150, 210),
    "brief": (230, 150, 60),
    "text": (40, 40, 40),
    "cone": (220, 60, 60),
}


def render_topdown(plan: dict, furnish: dict | None, shots: dict | None, path: Path, sensor_mm: float = 36.0) -> None:
    n = geom.normalize(plan=plan, furnish=furnish, shots=shots)
    plan, furnish, shots = n["plan"], n.get("furnish"), n.get("shots")
    xs = [p[0] for r in plan["rooms"] for p in r["polygon"]] + [
        c for w in plan["walls"] for c in (w["a"][0], w["b"][0])
    ]
    ys = [p[1] for r in plan["rooms"] for p in r["polygon"]] + [
        c for w in plan["walls"] for c in (w["a"][1], w["b"][1])
    ]
    for sh in (shots or {}).get("shots", []):  # keep the view cones in the picture
        xs += [sh["at"][0] - CONE_RADIUS, sh["at"][0] + CONE_RADIUS]
        ys += [sh["at"][1] - CONE_RADIUS, sh["at"][1] + CONE_RADIUS]
    x0, x1, y0, y1 = min(xs) - 0.3, max(xs) + 0.3, min(ys) - 0.3, max(ys) + 0.3
    width, height = int((x1 - x0) * PX_PER_M) + 2 * MARGIN, int((y1 - y0) * PX_PER_M) + 2 * MARGIN
    img = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    glass = Image.new("RGBA", (width, height), (0, 0, 0, 0))  # translucent things (rugs, view cones) on their own layer
    g = ImageDraw.Draw(glass)

    def px(p: geom.Vec) -> tuple[float, float]:
        return (MARGIN + (p[0] - x0) * PX_PER_M, height - MARGIN - (p[1] - y0) * PX_PER_M)

    def poly(points: list[geom.Vec], fill: Any = None, outline: Any = None, w: int = 1, top: bool = False) -> None:
        (g if top else d).polygon([px(p) for p in points], fill=fill, outline=outline, width=w)

    for r in plan["rooms"]:
        poly(r["polygon"], COLORS["outdoor" if r["outdoor"] else "room"])
        c = geom.Polygon(r["polygon"]).representative_point()
        d.text(px((c.x, c.y)), r["id"], fill=(150, 150, 150), anchor="mm")
    for w in plan["walls"]:
        poly(list(geom.wall_footprint(w).exterior.coords), COLORS["wall"])
    for o in plan["openings"]:
        w = geom.walls_by_id(plan)[o["wall"]]
        a, b = geom.opening_ends(plan, o)
        col = COLORS["window"] if o["kind"] in ("window", "glass_door") else (255, 255, 255)
        poly(list(geom.wall_footprint({**w, "a": a, "b": b, "thickness": w["thickness"] + 0.01}).exterior.coords), col)
        if "door" in o:
            leaf = geom.door_leaf(plan, o, 90.0)
            if leaf:
                d.line([px(leaf.hinge), px(leaf.tip)], fill=COLORS["door"], width=2)
    for f in plan["fixtures"]:
        poly(geom.box_corners(f["box"]), COLORS["fixture"], (110, 110, 110))
    for it in sorted((furnish or {}).get("items", []), key=lambda i: i["kind"] != "rug"):  # rugs lie underneath
        col = COLORS.get(it.get("layer", "style"), COLORS["style"])
        corners = geom.box_corners(it["box"])
        rug = it["kind"] == "rug"
        poly(corners, tuple((c + 255) // 2 for c in col) if rug else col, (120, 120, 120) if rug else (30, 30, 30))
        fx = geom.heading_vec(it["box"]["facing"])
        c = it["box"]["at"]
        tip = (c[0] + fx[0] * it["box"]["size"][1] / 2, c[1] + fx[1] * it["box"]["size"][1] / 2)
        d.line([px(tuple(c)), px(tip)], fill=(30, 30, 30), width=2)
        d.text(px(tuple(c)), it["kind"][:10], fill=COLORS["text"], anchor="mm")
    marks = []
    for n, s in enumerate((shots or {}).get("shots", []), 1):
        hfov = 2 * math.degrees(math.atan(sensor_mm / 2 / s["lens"]))
        at = tuple(s["at"])
        arc = [-hfov / 2 + hfov * i / 12 for i in range(13)]
        pts = [at] + [
            (
                at[0] + 2.0 * math.cos(math.radians(s["heading"] + a)),
                at[1] + 2.0 * math.sin(math.radians(s["heading"] + a)),
            )
            for a in arc
        ]
        poly(pts, (*COLORS["cone"], 55), (*COLORS["cone"], 200), top=True)
        marks.append((px(at), n, s["id"]))
    img = Image.alpha_composite(img, glass)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=13)
    for (x, y), n, label in marks:  # numbered like the views in the report: the order of shots.json
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=COLORS["cone"], outline=(255, 255, 255))
        d.text((x, y), str(n), fill=(255, 255, 255), anchor="mm", font=font)
        d.text((x + 12, y - 8), label, fill=COLORS["cone"], font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path)
