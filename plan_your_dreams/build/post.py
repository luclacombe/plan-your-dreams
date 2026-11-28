"""Post-processing (normal Python with numpy): line art from the passes, projected boxes and distances, and the
`objects.json` of a shot. Pure functions on arrays and meshes, so they are tested on synthetic images."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from plan_your_dreams import spec
from plan_your_dreams.build.mesh import Mesh
from plan_your_dreams.build.scene import Obj

CREASE_DEG = 28.0  # normals further apart than this draw a line (a corner, not a curved surface)
DEPTH_JUMP = 0.035  # relative distance jump that counts as an occlusion edge
CLIP_NEAR = 0.02  # the camera's near clip (m): geometry nearer than this is cut off before projecting


# ---- ids and passes --------------------------------------------------------------------------------------------------
def id_key(key: int) -> list[int]:
    return [(key % 32) * 8 + 4, ((key // 32) % 32) * 8 + 4, ((key // 1024) % 32) * 8 + 4]


def decode_ids(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) 8-bit ID image -> (H, W) object keys, 0 where nothing is drawn."""
    c = np.round((rgb.astype(np.float32) - 4) / 8).astype(np.int64)
    keys = c[..., 0] + 32 * c[..., 1] + 1024 * c[..., 2]
    keys[rgb.sum(axis=-1) == 0] = 0
    return keys


def decode_depth(depth16: np.ndarray, near: float, far: float) -> np.ndarray:
    """16-bit pass -> distance along the ray in metres; `far` where nothing is hit."""
    return far - depth16.astype(np.float32) / 65535.0 * (far - near)


def _pair_edges(dx: np.ndarray, dy: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """a discontinuity between two neighbouring pixels marks both, so lines are two pixels wide."""
    e = np.zeros(shape, bool)
    e[:, :-1] |= dx
    e[:, 1:] |= dx
    e[:-1, :] |= dy
    e[1:, :] |= dy
    return e


def _depth_edges(d: np.ndarray, valid: np.ndarray, axis: int) -> np.ndarray:
    """a jump in distance between neighbours that the neighbouring jumps do not explain: a floor receding into
    the distance jumps a little at every pixel (and about as much as its neighbours), an occlusion edge jumps once."""
    a, b = (d[:, :-1], d[:, 1:]) if axis == 1 else (d[:-1, :], d[1:, :])
    ok = (valid[:, :-1] & valid[:, 1:]) if axis == 1 else (valid[:-1, :] & valid[1:, :])
    j = b - a
    pad = ((0, 0), (1, 1)) if axis == 1 else ((1, 1), (0, 0))
    jp = np.pad(j, pad, mode="edge")
    avg = (jp[:, :-2] + jp[:, 2:]) / 2 if axis == 1 else (jp[:-2, :] + jp[2:, :]) / 2
    lo = np.minimum(a, b)
    return ok & (np.abs(j) / lo > DEPTH_JUMP) & (np.abs(j - avg) / lo > DEPTH_JUMP)


def line_art(ids_glass: np.ndarray, solid: np.ndarray, depth: np.ndarray, normal: np.ndarray | None) -> np.ndarray:
    """boolean edge mask from three discontinuities: object id (glass drawn), distance and surface normal.

    ids_glass (H, W) keys with glass drawn; solid (H, W) bool, True where the glass-free passes hit something;
    depth (H, W) metres; normal (H, W, 3) unit vectors or None."""
    sh = ids_glass.shape
    e = _pair_edges(ids_glass[:, 1:] != ids_glass[:, :-1], ids_glass[1:, :] != ids_glass[:-1, :], sh)
    e |= _pair_edges(_depth_edges(depth, solid, 1), _depth_edges(depth, solid, 0), sh)
    if normal is not None:
        cos = math.cos(math.radians(CREASE_DEG))
        n = np.where(solid[..., None], normal, 0.0)
        hx = ((n[:, 1:] * n[:, :-1]).sum(-1) < cos) & solid[:, 1:] & solid[:, :-1]
        hy = ((n[1:, :] * n[:-1, :]).sum(-1) < cos) & solid[1:, :] & solid[:-1, :]
        e |= _pair_edges(hx, hy, sh)
    return e


def decode_normal(rgb: np.ndarray) -> np.ndarray:
    n = rgb.astype(np.float32) / 255.0 * 2 - 1
    return n / np.maximum(1e-6, np.linalg.norm(n, axis=-1, keepdims=True))


def lines_for_shot(shot_dir, near: float, far: float) -> np.ndarray:
    """lines.png for a rendered shot folder: black lines on white, as the contract says."""
    ids_glass = decode_ids(np.asarray(Image.open(shot_dir / "id_glass.png").convert("RGB")))
    ids = decode_ids(np.asarray(Image.open(shot_dir / "id.png").convert("RGB")))
    depth = decode_depth(np.asarray(Image.open(shot_dir / "depth.png")), near, far)
    normal_path = shot_dir / "normal.png"
    normal = decode_normal(np.asarray(Image.open(normal_path).convert("RGB"))) if normal_path.exists() else None
    edges = line_art(ids_glass, ids > 0, depth, normal)
    return np.where(edges, 0, 255).astype(np.uint8)


# ---- projection ------------------------------------------------------------------------------------------------------
def camera_basis(cam: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """right, up, forward unit vectors in plan axes (x right, y up, z up) for heading and pitch in degrees."""
    h, p = math.radians(cam["heading"]), math.radians(cam["pitch"])
    fwd = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), math.sin(p)])
    right = np.array([math.sin(h), -math.cos(h), 0.0])
    up = np.cross(right, fwd)
    return right, up, fwd


def _clip_near(poly: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: the part of a camera-space polygon in front of the near plane."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ina, inb = a[2] >= CLIP_NEAR, b[2] >= CLIP_NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (CLIP_NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def project_meshes(meshes: list[Mesh], cam: dict, res: list[int]) -> tuple[list[float] | None, bool]:
    """(bbox in frame units, behind): the projected box of the meshes, y down, not clipped to the frame; None when
    wholly behind the camera; behind when any part of it is."""
    right, up, fwd = camera_basis(cam)
    origin = np.array([cam["at"][0], cam["at"][1], cam["z"]])
    f_px = cam["lens"] / cam["sensor_mm"] * res[0]
    pts, behind = [], False
    for verts, faces in meshes:
        v = np.asarray(verts, float) - origin
        c = np.stack([v @ right, v @ up, v @ fwd], axis=1)
        if (c[:, 2] >= CLIP_NEAR).all():
            pts.append(c)
            continue
        behind = True
        for face in faces:
            q = _clip_near(c[list(face)])
            if len(q):
                pts.append(q)
    if not pts:
        return None, True
    c = np.concatenate(pts)
    x = (res[0] / 2 + f_px * c[:, 0] / c[:, 2]) / res[0]
    y = (res[1] / 2 - f_px * c[:, 1] / c[:, 2]) / res[1]
    return [
        round(float(x.min()), 4),
        round(float(y.min()), 4),
        round(float(x.max()), 4),
        round(float(y.max()), 4),
    ], behind


def objects_doc(shot_id: str, shot: dict[str, Any], objs: list[Obj]) -> dict[str, Any]:
    """the objects.json of one shot (contract: docs/CONTRACTS.md, Passes)."""
    cam, res = shot["camera"], shot["resolution"]
    eye = np.array([cam["at"][0], cam["at"][1], cam["z"]])
    out = []
    for o in sorted(objs, key=lambda o: o.key):
        meshes = o.meshes()
        if not meshes:
            continue
        allv = np.concatenate([np.asarray(m[0], float) for m in meshes])
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        centre = (lo + hi) / 2
        bbox, behind = project_meshes(meshes, cam, res)
        out.append(
            {
                "key": o.key,
                "color": id_key(o.key),
                "name": o.name,
                "spec": o.spec,
                "ref": o.ref,
                "part": o.part,
                "side": o.side,
                "seg": o.seg,
                "opening": o.opening,
                "kind": o.kind,
                "room": o.room,
                "glass": o.glass,
                "dist": round(float(np.linalg.norm(centre - eye)), 3),
                "bbox": bbox,
                "behind": behind,
                "center": [round(float(x), 3) for x in centre],
            }
        )
    return {
        "schema": spec.tag("objects"),
        "shot": shot_id,
        "camera": cam,
        "resolution": list(res),
        "files": {
            "clay": "clay.png",
            "id": "id.png",
            "id_glass": "id_glass.png",
            "depth": "depth.png",
            "lines": "lines.png",
            "normal": "normal.png",
        },
        "depth": {"near": shot["near"], "far": shot["far"], "encoding": "ray-distance-linear-16bit"},
        "objects": out,
    }


# ---- review ----------------------------------------------------------------------------------------------------------
def contact_sheet(passes_dir, shot_ids: list[str], out_path, tile: int = 400) -> None:
    """clay, clay with lines, ID (glass drawn) and depth for every shot: one image to look at."""
    cols = ["clay", "clay + lines", "id_glass", "depth"]
    first = Image.open(passes_dir / shot_ids[0] / "clay.png")
    th = round(tile * first.height / first.width)
    sheet = Image.new("RGB", (tile * len(cols) + 5 * (len(cols) + 1), (th + 16) * len(shot_ids) + 20), "white")
    dr = ImageDraw.Draw(sheet)
    for c, name in enumerate(cols):
        dr.text((5 + c * (tile + 5), 4), name, fill="black")
    for r, sid in enumerate(shot_ids):
        d = passes_dir / sid
        clay = np.asarray(Image.open(d / "clay.png").convert("RGB"), float)
        lines = np.asarray(Image.open(d / "lines.png").convert("L"), float) < 128
        both = (clay * (1 - 0.85 * lines[..., None])).astype(np.uint8)
        depth = np.asarray(Image.open(d / "depth.png"), float) / 65535.0
        hit = depth > 0
        if hit.any():  # stretch what the camera sees to the full grey range: near is white
            lo, hi = np.percentile(depth[hit], 1), np.percentile(depth[hit], 99)
            depth = np.where(hit, np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1), 0.0)
        tiles = [
            Image.fromarray(clay.astype(np.uint8)),
            Image.fromarray(both),
            Image.open(d / "id_glass.png").convert("RGB"),
            Image.fromarray((depth * 255).astype(np.uint8)).convert("RGB"),
        ]
        y = 20 + r * (th + 16)
        dr.text((5, y), sid, fill="black")
        for c, im in enumerate(tiles):
            sheet.paste(
                im.resize((tile, th), Image.Resampling.NEAREST if c == 2 else Image.Resampling.LANCZOS),
                (5 + c * (tile + 5), y + 12),
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
