"""Read one shot's passes (docs/CONTRACTS.md, Passes): object keys per pixel, ray distance per pixel, the camera.

Everything downstream (inventory, structure strip, framing check) works on these arrays, never on the PNGs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from plan_your_dreams.core.runfolder import read_json


def decode_ids(path: Path) -> np.ndarray:
    """object key per pixel: 5 bits per channel, centred in each bucket ((k % 32) * 8 + 4, ...); 0 = nothing."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
    s = np.clip(np.round((a - 4) / 8), 0, 31).astype(np.int32)
    return s[..., 0] + s[..., 1] * 32 + s[..., 2] * 1024


def encode_key(k: int) -> tuple[int, int, int]:
    return ((k % 32) * 8 + 4, (k // 32 % 32) * 8 + 4, (k // 1024 % 32) * 8 + 4)


@dataclass
class Passes:
    """one shot's passes. `ids` hides glass (you see through it), `ids_glass` draws it; `dist` is metres along the
    ray (far where nothing was hit)."""

    folder: Path
    meta: dict[str, Any]
    ids: np.ndarray
    ids_glass: np.ndarray
    dist: np.ndarray
    eye: float = 1.6  # lens height above the storey floor (shots.json), for the eye-level band
    objects: dict[int, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, folder: Path, eye: float | None = None) -> Passes:
        meta = read_json(folder / "objects.json")
        files, dep = meta["files"], meta["depth"]
        raw = np.asarray(Image.open(folder / files["depth"]), dtype=np.float64) / 65535.0
        near, far = dep["near"], dep["far"]
        dist = far - raw * (far - near)  # value = (far - d) / (far - near)
        return cls(
            folder=folder,
            meta=meta,
            ids=decode_ids(folder / files["id"]),
            ids_glass=decode_ids(folder / files["id_glass"]),
            dist=dist,
            eye=meta["camera"]["z"] if eye is None else eye,
            objects={o["key"]: o for o in meta["objects"]},
        )

    @property
    def shot(self) -> str:
        return self.meta["shot"]

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.ids.shape
        return w, h

    @property
    def far(self) -> float:
        return float(self.meta["depth"]["far"])

    def file(self, name: str) -> Path:
        return self.folder / self.meta["files"][name]

    @cached_property
    def focal_px(self) -> float:
        cam = self.meta["camera"]
        return cam["lens"] / cam["sensor_mm"] * self.size[0]

    @cached_property
    def height(self) -> np.ndarray:
        """height above the storey floor of what each pixel sees (metres), from the ray distance and the camera."""
        cam = self.meta["camera"]
        w, h = self.size
        f = self.focal_px
        u = (np.arange(w) + 0.5 - w / 2) / f
        v = -(np.arange(h) + 0.5 - h / 2) / f
        p = math.radians(cam.get("pitch", 0.0))
        # camera axes: forward (pitched), up (pitched); ray = forward + u*right + v*up, normalised
        up_z = v[:, None] * math.cos(p) + math.sin(p)
        norm = np.sqrt(1.0 + u[None, :] ** 2 + v[:, None] ** 2)
        ray_z = np.broadcast_to(up_z, (h, w)) / norm
        return self.eye + self.dist * ray_z

    @cached_property
    def glass_keys(self) -> np.ndarray:
        return np.array([k for k, o in self.objects.items() if o["glass"]], dtype=np.int32)

    @cached_property
    def sky(self) -> np.ndarray:
        """pixels that hit nothing (the open sky or the far background)."""
        return (self.ids == 0) & (self.dist >= self.far - 1e-3)
