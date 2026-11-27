"""Tiny mesh toolkit: a mesh is (vertices, faces) with faces as index tuples, wound counter-clockwise seen from
outside. Pure Python, so the whole geometry layer runs and is tested without Blender."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

Vert = tuple[float, float, float]
Mesh = tuple[list[Vert], list[tuple[int, ...]]]
Pt = tuple[float, float]


def signed_area(poly: Sequence[Pt]) -> float:
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))
    )


def ccw(poly: Sequence[Pt]) -> list[Pt]:
    return list(poly) if signed_area(poly) >= 0 else list(reversed(poly))


def prism(poly: Sequence[Pt], z0: float, z1: float) -> Mesh:
    """a polygon (any winding, not closed) extruded from z0 to z1; top and bottom are single n-gons."""
    p = ccw(poly)
    n = len(p)
    verts: list[Vert] = [(x, y, z0) for x, y in p] + [(x, y, z1) for x, y in p]
    faces: list[tuple[int, ...]] = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return verts, faces


def frustum(
    cx: float, cy: float, rx: float, ry: float, z0: float, z1: float, n: int = 16, top: float = 1.0, rot: float = 0.0
) -> Mesh:
    """an elliptical cylinder (top = 1) or cone frustum (top scales the top radii), its x axis turned by rot
    radians; 16 sides stay under the 28 degree crease angle, so the line art does not outline a curved surface."""
    c, s = math.cos(rot), math.sin(rot)
    ring = [(rx * math.cos(2 * math.pi * i / n), ry * math.sin(2 * math.pi * i / n)) for i in range(n)]
    bottom = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ring]
    verts: list[Vert] = [(x, y, z0) for x, y in bottom]
    verts += [(cx + (x - cx) * top, cy + (y - cy) * top, z1) for x, y in bottom]
    faces: list[tuple[int, ...]] = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return verts, faces


def sphere(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, n: int = 8) -> Mesh:
    """a low-poly UV sphere (n segments, n/2 rings); stands in for foliage."""
    rings = max(2, n // 2)
    verts: list[Vert] = [(cx, cy, cz - rz)]
    for r in range(1, rings):
        a = math.pi * r / rings - math.pi / 2
        for s in range(n):
            t = 2 * math.pi * s / n
            verts.append(
                (cx + rx * math.cos(a) * math.cos(t), cy + ry * math.cos(a) * math.sin(t), cz + rz * math.sin(a))
            )
    verts.append((cx, cy, cz + rz))
    faces: list[tuple[int, ...]] = [(0, 1 + (s + 1) % n, 1 + s) for s in range(n)]
    for r in range(rings - 2):
        b = 1 + r * n
        faces += [(b + s, b + (s + 1) % n, b + n + (s + 1) % n, b + n + s) for s in range(n)]
    top = len(verts) - 1
    b = 1 + (rings - 2) * n
    faces += [(top, b + s, b + (s + 1) % n) for s in range(n)]
    return verts, faces


def merge(meshes: Iterable[Mesh]) -> Mesh:
    verts: list[Vert] = []
    faces: list[tuple[int, ...]] = []
    for v, f in meshes:
        o = len(verts)
        verts += v
        faces += [tuple(i + o for i in face) for face in f]
    return verts, faces


def bounds(meshes: Iterable[Mesh]) -> tuple[Vert, Vert]:
    xs, ys, zs = zip(*(v for m in meshes for v in m[0]), strict=True)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def rounded(mesh: Mesh, nd: int = 4) -> Mesh:
    return [(round(x, nd), round(y, nd), round(z, nd)) for x, y, z in mesh[0]], mesh[1]
