"""Write the shared test fixtures, so render and report can be built and tested before builder and render exist.

tests/fixtures/passes-minimal/synthetic_living/   what build writes for one shot: clay, id, id_glass, depth, lines
                                                  and objects.json. Drawn in 2D, not projected from a scene, so it
                                                  is exact and tiny; refs point at examples/sample-01 so prompts can
                                                  look items up. It holds the cases the render inventory must get
                                                  right: wall piers split by windows, glass that hides what is behind
                                                  it only in id_glass, an outdoor view through the glass, a door leaf
                                                  next to the camera running off the frame (unclipped bbox), and a
                                                  tall unit whose fridge part shows while its oven part is in frame
                                                  but fully hidden (0 px) behind a plant.
tests/fixtures/render-minimal/synthetic_living/   what render writes for one shot: result.json and the chosen paint
                                                  (a placeholder made from the clay pass).

Run: uv run python tools/make_fixtures.py   (deterministic; tests check the committed files match)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from plan_your_dreams import spec

ROOT = Path(__file__).resolve().parent.parent
PASSES = ROOT / "tests" / "fixtures" / "passes-minimal" / "synthetic_living"
RENDER = ROOT / "tests" / "fixtures" / "render-minimal" / "synthetic_living"
W, H = 320, 180
NEAR, FAR = 0.3, 12.0


def id_color(key: int) -> list[int]:
    """the builder's key -> colour code: 5 bits per channel, centred in each 8-wide bucket, so it survives
    8-bit rounding and decodes with (c - 4) // 8."""
    return [(key % 32) * 8 + 4, ((key // 32) % 32) * 8 + 4, ((key // 1024) % 32) * 8 + 4]


# (name, spec, ref, part, side, seg, opening, kind, room, glass, dist, rects, center)
# rects are [x0, y0, x1, y1] in frame units
# drawn back to front; an object's bbox is the union of its rects (so it may run past the frame)
OBJECTS = [
    (
        "neighbour 0",
        "site",
        "neighbour_0",
        None,
        None,
        None,
        None,
        "context",
        "outside",
        False,
        30.0,
        [[0, 0.35, 1, 0.78]],
        [3.0, -26.0, 7.0],
    ),
    (
        "railing w_rail_s",
        "plan",
        "w_rail_s",
        None,
        None,
        None,
        None,
        "railing",
        "balcony",
        False,
        4.4,
        [[0.50, 0.56, 0.72, 0.70]],
        [4.2, -1.6, 0.5],
    ),
    (
        "ceiling living",
        "plan",
        "living",
        None,
        None,
        None,
        None,
        "ceiling",
        "living",
        False,
        2.6,
        [[0, 0, 1, 0.12]],
        [3.0, 1.2, 2.6],
    ),
    (
        "floor living",
        "plan",
        "living",
        None,
        None,
        None,
        None,
        "floor",
        "living",
        False,
        2.4,
        [[0, 0.78, 1, 1]],
        [3.0, 1.2, 0.0],
    ),
    (
        "w_south left seg 0",
        "plan",
        "w_south",
        "seg",
        "left",
        0,
        None,
        "wall",
        "living",
        False,
        3.0,
        [[0, 0.12, 0.08, 0.78]],
        [0.3, 0.1, 1.3],
    ),
    (
        "w_south left lintel win_living_w",
        "plan",
        "w_south",
        "lintel",
        "left",
        None,
        "win_living_w",
        "wall",
        "living",
        False,
        3.1,
        [[0.08, 0.12, 0.40, 0.28]],
        [1.6, 0.1, 2.4],
    ),
    (
        "w_south left sill win_living_w",
        "plan",
        "w_south",
        "sill",
        "left",
        None,
        "win_living_w",
        "wall",
        "living",
        False,
        3.0,
        [[0.08, 0.62, 0.40, 0.78]],
        [1.6, 0.1, 0.45],
    ),
    (
        "w_south left seg 1",
        "plan",
        "w_south",
        "seg",
        "left",
        1,
        None,
        "wall",
        "living",
        False,
        2.9,
        [[0.40, 0.12, 0.50, 0.78]],
        [3.0, 0.1, 1.3],
    ),
    (
        "w_south left lintel gd_balcony",
        "plan",
        "w_south",
        "lintel",
        "left",
        None,
        "gd_balcony",
        "wall",
        "living",
        False,
        2.9,
        [[0.50, 0.12, 0.72, 0.20]],
        [4.4, 0.1, 2.4],
    ),
    (
        "w_south left seg 2",
        "plan",
        "w_south",
        "seg",
        "left",
        2,
        None,
        "wall",
        "living",
        False,
        3.1,
        [[0.72, 0.12, 0.80, 0.78]],
        [5.5, 0.1, 1.3],
    ),
    (
        "window frame win_living_w",
        "plan",
        "win_living_w",
        "frame",
        None,
        None,
        "win_living_w",
        "window_frame",
        "living",
        False,
        3.05,
        [[0.08, 0.28, 0.095, 0.62], [0.385, 0.28, 0.40, 0.62], [0.08, 0.28, 0.40, 0.30], [0.08, 0.60, 0.40, 0.62]],
        [1.6, 0.0, 1.5],
    ),
    (
        "door frame gd_balcony",
        "plan",
        "gd_balcony",
        "frame",
        None,
        None,
        "gd_balcony",
        "window_frame",
        "living",
        False,
        2.95,
        [[0.50, 0.20, 0.515, 0.78], [0.705, 0.20, 0.72, 0.78], [0.50, 0.20, 0.72, 0.22]],
        [4.4, 0.0, 1.1],
    ),
    (
        "glass win_living_w",
        "plan",
        "win_living_w",
        "glass",
        None,
        None,
        "win_living_w",
        "glass",
        "living",
        True,
        3.05,
        [[0.095, 0.30, 0.385, 0.60]],
        [1.6, 0.0, 1.5],
    ),
    (
        "glass gd_balcony",
        "plan",
        "gd_balcony",
        "glass",
        None,
        None,
        "gd_balcony",
        "glass",
        "living",
        True,
        2.95,
        [[0.515, 0.22, 0.705, 0.78]],
        [4.4, 0.0, 1.1],
    ),
    (
        "kitchen_tall",
        "plan",
        "kitchen_tall",
        None,
        None,
        None,
        None,
        "fixture",
        "living",
        False,
        3.0,
        [[0.80, 0.12, 1.0, 0.78]],
        [6.4, 0.3, 1.1],
    ),
    (
        "kitchen_tall fridge",
        "plan",
        "kitchen_tall",
        "fridge",
        None,
        None,
        None,
        "fixture",
        "living",
        False,
        2.95,
        [[0.82, 0.15, 0.98, 0.52]],
        [6.4, 0.35, 1.5],
    ),
    (
        "kitchen_tall oven",
        "plan",
        "kitchen_tall",
        "oven",
        None,
        None,
        None,
        "fixture",
        "living",
        False,
        2.95,
        [[0.84, 0.56, 0.96, 0.70]],
        [6.4, 0.35, 0.9],
    ),
    (
        "sofa",
        "furnish",
        "sofa",
        None,
        None,
        None,
        None,
        "furniture",
        "living",
        False,
        2.2,
        [[0.15, 0.55, 0.55, 0.92]],
        [2.4, 0.9, 0.4],
    ),
    (
        "plant",
        "furnish",
        "plant",
        None,
        None,
        None,
        None,
        "decor",
        "living",
        False,
        2.0,
        [[0.78, 0.50, 1.0, 0.95]],
        [5.9, 0.9, 0.6],
    ),
    (
        "door frame d_living",
        "plan",
        "d_living",
        "frame",
        None,
        None,
        "d_living",
        "door_frame",
        "living",
        False,
        1.3,
        [[0.06, 0.20, 0.08, 0.85]],
        [3.8, 1.9, 1.0],
    ),
    (
        "door leaf d_living",
        "plan",
        "d_living",
        "leaf",
        None,
        None,
        "d_living",
        "door_leaf",
        "living",
        False,
        1.2,
        [[-0.05, 0.20, 0.06, 0.85]],
        [3.8, 2.0, 1.0],
    ),
]


def px(r: list[float]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = r
    clip = lambda v, n: round(min(max(v, 0.0), 1.0) * n)
    return clip(x0, W), clip(y0, H), clip(x1, W), clip(y1, H)


def make_passes() -> dict:
    ids = np.zeros((H, W, 3), np.uint8)
    ids_glass = np.zeros((H, W, 3), np.uint8)
    dist = np.full((H, W), FAR, np.float32)
    dist_glass = np.full((H, W), FAR, np.float32)
    objects = []
    for key, (name, sp, ref, part, side, seg, opening, kind, room, glass, d, rects, center) in enumerate(OBJECTS, 1):
        col = id_color(key)
        for r in rects:
            x0, y0, x1, y1 = px(r)
            if not glass:
                ids[y0:y1, x0:x1] = col
                dist[y0:y1, x0:x1] = d
            ids_glass[y0:y1, x0:x1] = col
            dist_glass[y0:y1, x0:x1] = d
        bbox = [min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects)]
        objects.append(
            {
                "key": key,
                "color": col,
                "name": name,
                "spec": sp,
                "ref": ref,
                "part": part,
                "side": side,
                "seg": seg,
                "opening": opening,
                "kind": kind,
                "room": room,
                "glass": glass,
                "dist": d,
                "bbox": bbox,
                "behind": False,
                "center": center,
            }
        )

    # clay: flat grey by distance with a soft vertical gradient; lines: id or depth edges, black on white
    shade = np.clip(230 - (dist_glass - 1.0) * 18, 70, 235)[..., None] * np.linspace(1.0, 0.85, H)[:, None, None]
    clay = np.repeat(shade, 3, axis=2).astype(np.uint8)
    edge = np.zeros((H, W), bool)
    for a in (ids_glass, dist_glass[..., None]):
        edge[:, 1:] |= np.any(a[:, 1:] != a[:, :-1], axis=-1)
        edge[1:, :] |= np.any(a[1:, :] != a[:-1, :], axis=-1)
    lines = np.where(edge, 0, 255).astype(np.uint8)
    depth = np.round(np.clip((FAR - dist) / (FAR - NEAR), 0, 1) * 65535).astype(np.uint16)

    PASSES.mkdir(parents=True, exist_ok=True)
    Image.fromarray(clay).save(PASSES / "clay.png", optimize=True)
    Image.fromarray(ids).save(PASSES / "id.png", optimize=True)
    Image.fromarray(ids_glass).save(PASSES / "id_glass.png", optimize=True)
    Image.fromarray(lines).save(PASSES / "lines.png", optimize=True)
    Image.fromarray(depth).save(PASSES / "depth.png")
    doc = {
        "schema": spec.tag("objects"),
        "shot": "synthetic_living",
        "camera": {"at": [3.0, 2.4], "z": 1.6, "heading": -90.0, "pitch": 0.0, "lens": 18.0, "sensor_mm": 36.0},
        "resolution": [W, H],
        "files": {
            "clay": "clay.png",
            "id": "id.png",
            "id_glass": "id_glass.png",
            "depth": "depth.png",
            "lines": "lines.png",
        },
        "depth": {"near": NEAR, "far": FAR, "encoding": "ray-distance-linear-16bit"},
        "objects": objects,
    }
    spec.validate(doc, "objects")
    (PASSES / "objects.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return doc


def make_render() -> None:
    paint = Image.open(PASSES / "clay.png").convert("RGB").resize((1280, 720), Image.Resampling.BILINEAR)
    (RENDER / "paints").mkdir(parents=True, exist_ok=True)
    paint.save(RENDER / "paints" / "v1-1.png", optimize=True)
    sha = hashlib.sha256((RENDER / "paints" / "v1-1.png").read_bytes()).hexdigest()
    zero = "0" * 64
    verdict = {
        "verdict": "pass",
        "score": 8,
        "notes": "placeholder",
        "faint_items_wrong": [],
        "problems": [
            {
                "severity": "minor",
                "part": "object",
                "type": "changed",
                "item": "plant",
                "text": "the plant is a different species than described",
            }
        ],
    }
    result = {
        "schema": spec.tag("result"),
        "shot": "synthetic_living",
        "outcome": "pass",
        "chosen": "paints/v1-1.png",
        "chosen_sha256": sha,
        "problems": verdict["problems"],
        "left_out": ["kitchen_tall oven"],
        "repeated": [],
        "judge": {"model": "judge/model", "prompt_sha256": zero, "calibration": None},
        "painter": {"model": "painter/model"},
        "attempts": [
            {
                "n": 1,
                "kind": "paint",
                "of": None,
                "prompt_version": 1,
                "prompt_sha256": zero,
                "file": "paints/v1-1.png",
                "sha256": sha,
                "calls": [],
                "framing": {"zoom": 1.0, "dx": 0.0, "dy": 0.0, "ok": True},
                "verdict": verdict,
                "majors": 0,
                "cost_usd": 0.0,
            }
        ],
        "cost_usd": 0.0,
        "stopped_by": None,
    }
    spec.validate(result, "result")
    (RENDER / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_passes()
    make_render()
    print("wrote", PASSES.relative_to(ROOT), "and", RENDER.relative_to(ROOT))
