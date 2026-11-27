"""Diagnostics a person checks after plan reading: the extracted plan drawn over the page, and a short report of
what was found, what was assumed and what was not found."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from plan_your_dreams.core import geom
from plan_your_dreams.plan import pipeline as P
from plan_your_dreams.spec import checks

COLOURS = {  # BGR
    "wall": (200, 120, 20),
    "railing": (200, 60, 200),
    "door": (40, 40, 220),
    "window": (40, 170, 40),
    "other": (0, 140, 255),
    "rejected": (160, 160, 160),
    "label": (180, 0, 180),
}


def overlay(res: P.Result, out: Path) -> None:
    rd, plan = res.reading, res.reading.plan
    s = rd.scale.px_per_m or 100.0
    ox, oy = rd.origin

    def px(p: list[float] | tuple[float, float]) -> tuple[int, int]:
        return (round(ox + p[0] * s), round(oy - p[1] * s))

    base = cv2.cvtColor(res.page, cv2.COLOR_GRAY2BGR)
    img = (base.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
    fill = img.copy()
    for i, r in enumerate(plan["rooms"]):
        hue = (i * 47) % 180
        col = cv2.cvtColor(np.uint8([[[hue, 90, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.fillPoly(fill, [np.array([px(p) for p in r["polygon"]], np.int32)], col)
    img = cv2.addWeighted(fill, 0.35, img, 0.65, 0)
    for w in plan["walls"]:
        col = COLOURS["railing" if w["kind"] == "railing" else "wall"]
        cv2.line(img, px(w["a"]), px(w["b"]), col, max(1, round(w["thickness"] * s * 0.5)), cv2.LINE_AA)
    for g in rd.gaps:
        if g["kind"] is None:
            cv2.line(img, tuple(map(round, g["a"])), tuple(map(round, g["b"])), COLOURS["rejected"], 2)
    for o in plan["openings"]:
        a, b = geom.opening_ends(plan, o)
        kind = (
            "door" if o["kind"] in geom.DOOR_KINDS else "window" if o["kind"] in ("window", "glass_door") else "other"
        )
        cv2.line(img, px(a), px(b), COLOURS[kind], 4, cv2.LINE_AA)
        leaf = geom.door_leaf(plan, o, 90)
        if leaf:
            cv2.line(img, px(leaf.hinge), px(leaf.tip), COLOURS["door"], 2, cv2.LINE_AA)
    for f in plan["fixtures"]:
        cv2.polylines(img, [np.array([px(c) for c in geom.box_corners(f["box"])], np.int32)], True, (90, 90, 0), 1)
    for p in plan["points"]:
        cv2.circle(img, px(p["at"]), 4, (90, 90, 0), 1)
    fs = max(0.4, min(1.0, s / 120))
    for r in plan["rooms"]:
        c = geom.Polygon(r["polygon"]).representative_point()
        t = f"{r['id']} {geom.Polygon(r['polygon']).area:.1f} m2"
        cv2.putText(img, t, px((c.x, c.y)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    for lab in rd.unmatched_labels:
        x, y = map(round, lab["at"])
        cv2.drawMarker(img, (x, y), COLOURS["label"], cv2.MARKER_TILTED_CROSS, 18, 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def markdown(res: P.Result, title: str = "Plan reading") -> str:
    rd, plan = res.reading, res.reading.plan
    lines = [f"# {title}", ""]
    errs = checks.plan_errors(plan)
    kinds: dict[str, int] = {}
    for o in plan["openings"]:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    lines += [
        "## Found",
        "",
        f"- scale: {rd.scale.note()}",
        f"- deskew: {rd.deskew_deg:+.2f} degrees" if rd.deskew_deg else "- deskew: none needed",
        f"- walls: {len(plan['walls'])} ({sum(w['kind'] == 'railing' for w in plan['walls'])} railings)",
        "- openings: " + (", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) or "none"),
        f"- rooms: {len(plan['rooms'])}; fixtures: {len(plan['fixtures'])}; points: {len(plan['points'])}",
        f"- contract checks: {'pass' if not errs else '; '.join(errs)}",
        "",
        "| room | kind | measured m2 | printed m2 | label |",
        "|---|---|---|---|---|",
    ]
    for r in plan["rooms"]:
        a = geom.Polygon(r["polygon"]).area
        pa = r.get("printed_area", "-")
        note = r.get("prov", {}).get("note", "")
        lines.append(f"| {r['id']} | {r['kind']} | {a:.1f} | {pa} | {note} |")
    lines += ["", "## Not found or unsure", ""]
    misses = [n for n in rd.notes if n["level"] in ("miss", "warn")]
    misses += [{"level": "warn", "what": "topology", "detail": t} for t in P.topology(plan)]
    misses += [{"level": "warn", "what": "repair", "detail": f"removed {r}"} for r in res.removed]
    rejected = [g for g in rd.gaps if g["kind"] is None and g["evidence"]["fill"] < 0.5]
    if rejected:
        misses.append(
            {
                "level": "info",
                "what": "openings",
                "detail": f"{len(rejected)} gap(s) in walls not taken as openings (grey in the overlay)",
            }
        )
    lines += [f"- **{n['what']}** ({n['level']}): {n['detail']}" for n in misses] or ["- nothing"]
    lines += ["", "## Assumed", ""]
    lines += [f"- `{u['field']}` = {u.get('value')}: {u['reason']}" for u in plan["unknowns"]]
    info = [n for n in rd.notes if n["level"] == "info"]
    if info:
        lines += ["", "## Notes", ""] + [f"- {n['what']}: {n['detail']}" for n in info]
    lines += [
        "",
        "Overlay colours: blue walls, purple railings, red doors (with the leaf at 90 degrees), green windows, orange "
        "other openings, grey gaps not taken as openings, magenta crosses for labels outside every room.",
        "",
    ]
    return "\n".join(lines)
