"""Held-out set: a fixed subset of CubiCasa5K (Kalervo et al. 2019, CC BY-NC 4.0), real drawings with annotated
walls, openings and rooms. Fetched on demand into a cache outside the repository, never committed.

The archive is 5.5 GB; only its zip directory and the chosen plans are read, with HTTP range requests. The subset
is the first `n` plans of the dataset's own test split in its `high_quality_architectural` folder that convert
cleanly, so it is the same on every machine.

Conversion (`model.svg` -> PlanSpec): SVG units are centimetres and match `F1_scaled.png` pixel for pixel, so the
truth scale is 100 px/m. Walls are mitred quadrilaterals: the mid-points of the two short edges give the
centreline, the distance between the long edges the thickness. Windows and doors are polygons inside their wall,
projected onto its axis. A door's panel path starts at the closed leaf tip, arcs to the open tip and ends at the
hinge, which gives the hinge end and the swing side. Spaces become rooms by their class name.
"""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from plan_your_dreams.core import geom
from plan_your_dreams.core.runfolder import sha256_path

URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
CACHE = Path.home() / ".cache" / "plan-your-dreams" / "cubicasa5k"
UA = {"User-Agent": "plan-your-dreams-eval"}
NS = "{http://www.w3.org/2000/svg}"
PX_PER_M = 100.0  # svg units are cm and match F1_scaled.png pixels
TRUTH_SCHEMA = "dreams-synth.truth/0.1"

ROOM_KINDS = [  # first keyword found in the space class wins
    ("outdoor", "balcony"),
    ("balcony", "balcony"),
    ("terrace", "terrace"),
    ("kitchen", "kitchen"),
    ("living", "living"),
    ("dining", "dining"),
    ("bed", "bedroom"),
    ("sauna", "bathroom"),
    ("bath", "bathroom"),
    ("wash", "bathroom"),
    ("toilet", "toilet"),
    ("wc", "toilet"),
    ("entry", "hall"),
    ("lobby", "hall"),
    ("hall", "hall"),
    ("corridor", "corridor"),
    ("storage", "storage"),
    ("closet", "storage"),
    ("wardrobe", "storage"),
    ("utility", "utility"),
    ("technical", "utility"),
    ("garage", "other"),
    ("office", "study"),
    ("library", "study"),
]


class Unavailable(RuntimeError):
    """the held-out data cannot be fetched (offline, moved, or not a zip)."""


class Mismatch(Unavailable):
    """a downloaded file is not the one the manifest pins: the dataset changed, or the cache is damaged."""


MANIFEST = json.loads(Path(__file__).with_name("heldout_manifest.json").read_text(encoding="utf-8"))["files"]


def _check(item: str, d: Path) -> None:
    """compare the two raw files of one plan with the committed sha256 manifest (items it does not list pass)."""
    for f in ("model.svg", "F1_scaled.png"):
        want = MANIFEST.get(f"{item}/{f}")
        if want and sha256_path(d / f) != want:
            raise Mismatch(f"{item}/{f} differs from the manifest (plan_your_dreams/synth/heldout_manifest.json)")


class _HttpFile(io.RawIOBase):
    """a seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b: Any) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _remote_zip() -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(io.BufferedReader(_HttpFile(URL), buffer_size=1 << 20))
    except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, KeyError, ValueError) as e:
        raise Unavailable(f"{URL}: {e}") from e


def fetch(n: int, cache: Path) -> list[Path]:
    """the raw folders (model.svg + F1_scaled.png) of the first n candidates, from the cache or the archive."""
    raw = cache / "raw"
    order_file = cache / "test_order.txt"
    z = None
    if not order_file.exists():
        z = _remote_zip()
        order = [x.strip("/") for x in z.read("cubicasa5k/test.txt").decode().split()]
        order = [x for x in order if x.startswith("high_quality_architectural/")]
        cache.mkdir(parents=True, exist_ok=True)
        order_file.write_text("\n".join(order) + "\n", encoding="utf-8")
    order = order_file.read_text(encoding="utf-8").split()
    out = []
    for item in order[:n]:
        d = raw / item.replace("/", "-")
        fresh = not (d / "model.svg").exists() or not (d / "F1_scaled.png").exists()
        if fresh:
            z = z or _remote_zip()
            d.mkdir(parents=True, exist_ok=True)
            for f in ("model.svg", "F1_scaled.png"):
                (d / f).write_bytes(z.read(f"cubicasa5k/{item}/{f}"))
        try:
            _check(item, d)
        except Mismatch:
            if fresh:
                shutil.rmtree(d)  # never leave files in the cache that did not pass
            raise
        out.append(d)
    return out


# ---- svg -> PlanSpec -------------------------------------------------------------------------------------------------
def _matrix(t: str | None) -> np.ndarray:
    m = np.eye(3)
    for kind, args in re.findall(r"(matrix|translate|scale)\(([^)]*)\)", t or ""):
        v = [float(x) for x in re.split(r"[ ,]+", args.strip()) if x]
        if kind == "matrix":
            k = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif kind == "translate":
            k = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        else:
            k = np.diag([v[0], v[1] if len(v) > 1 else v[0], 1])
        m = m @ k
    return m


def _walk(el: ET.Element, m: np.ndarray, out: list[tuple[ET.Element, np.ndarray]]) -> None:
    for c in el:
        cm = m @ _matrix(c.get("transform"))
        if c.tag == NS + "g":
            out.append((c, cm))
        _walk(c, cm, out)


def _points(el: ET.Element | None, m: np.ndarray) -> np.ndarray | None:
    if el is None or not el.get("points"):
        return None
    p = np.array([[float(v) for v in q.split(",")[:2]] for q in el.get("points", "").split()], float)
    return (m[:2, :2] @ p.T).T + m[:2, 2]


def _m(p: Any, height: float) -> tuple[float, float]:
    """svg px (y down) -> metres (y up)."""
    return (round(float(p[0]) / PX_PER_M, 3), round((height - float(p[1])) / PX_PER_M, 3))


def _centreline(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(a, b, thickness px) of a wall polygon."""
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) == 4:
        e = [np.linalg.norm(p[(i + 1) % 4] - p[i]) for i in range(4)]
        i = 0 if e[0] + e[2] >= e[1] + e[3] else 1  # long sides i and i+2
        a = (p[(i + 1) % 4] + p[(i + 2) % 4]) / 2
        b = (p[(i + 3) % 4] + p[i]) / 2
        d = b - a
        if np.linalg.norm(d) < 1e-6:
            return None
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = abs(float(np.dot(p[i] - p[(i + 2) % 4], n)))
        return a, b, t
    if len(p) < 3:
        return None
    import cv2

    (cx, cy), (w, h), ang = cv2.minAreaRect(p.astype(np.float32))
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    if h > w:
        u, w, h = np.array([-u[1], u[0]]), h, w
    c = np.array([cx, cy])
    return c - u * w / 2, c + u * w / 2, float(h)


def _room_kind(cls: str) -> str:
    c = cls.lower()
    return next((k for key, k in ROOM_KINDS if key in c), "other")


def _door_path(g: ET.Element, m: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(hinge, open tip)] in svg px from the panel paths of a door group."""
    out = []
    for p in g.iter(NS + "path"):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", p.get("d", ""))]
        cmds = re.findall(r"[a-zA-Z]", p.get("d", ""))
        if len(nums) < 8 or cmds[:3] != ["M", "q", "l"]:
            continue
        s = np.array(nums[0:2])
        tip = s + np.array(nums[4:6])
        hinge = tip + np.array(nums[6:8])
        out.append(tuple((m[:2, :2] @ v) + m[:2, 2] for v in (hinge, tip)))
    return out


def convert(svg: Path, height: float) -> tuple[dict, list[float]]:
    """(PlanSpec-shaped truth plan, wall bbox in px)."""
    root = ET.parse(svg).getroot()
    groups: list[tuple[ET.Element, np.ndarray]] = []
    _walk(root, _matrix(root.get("transform")), groups)
    walls, openings, rooms, pending = [], [], [], []
    xs: list[float] = []
    ys: list[float] = []
    for g, m in groups:
        cls = g.get("class", "")
        first = cls.split(" ")[0]
        if first in ("Wall", "Railing"):
            p = _points(g.find(NS + "polygon"), m)
            cl = _centreline(p) if p is not None else None
            if cl is None:
                continue
            a, b, t = cl
            xs += list(p[:, 0])
            ys += list(p[:, 1])
            kind = "railing" if first == "Railing" else "exterior" if "External" in cls else "interior"
            wid = f"w{len(walls) + 1}"
            w = {"id": wid, "a": list(_m(a, height)), "b": list(_m(b, height)), "kind": kind}
            w["thickness"] = round(max(0.03, t / PX_PER_M), 3)
            if kind == "railing":
                w["height"] = 1.0
            walls.append(w)
            if first == "Wall":
                for c in g:
                    cc = c.get("class", "")
                    if c.tag == NS + "g" and cc.split(" ")[:1] and cc.split(" ")[0] in ("Window", "Door"):
                        pending.append((w, c, m @ _matrix(c.get("transform")), cc.split(" ")[0]))
        elif first == "Space":
            p = _points(g.find(NS + "polygon"), m)
            if p is None or len(p) < 3:
                continue
            poly = Polygon([_m(q, height) for q in p]).buffer(0)
            if poly.is_empty or poly.area < 0.5 or poly.geom_type != "Polygon":
                continue
            poly = orient(poly)
            rid = f"r{len(rooms) + 1}"
            kind = _room_kind(cls)
            rooms.append(
                {
                    "id": rid,
                    "name": cls.split(" ", 1)[-1],
                    "kind": kind,
                    "polygon": [list(map(lambda v: round(v, 3), q)) for q in list(poly.exterior.coords)[:-1]],
                    "printed_area": round(poly.area, 1),
                    **({"outdoor": True} if kind in ("balcony", "terrace") else {}),
                }
            )
    for w, c, m, kind in pending:
        p = _points(c.find(NS + "polygon"), m)
        if p is None:
            continue
        a, b = np.array(w["a"]), np.array(w["b"])
        length = float(np.linalg.norm(b - a))
        u = (b - a) / length
        ts = [float(np.dot(np.array(_m(q, height)) - a, u)) for q in p]
        t0, t1 = max(0.0, min(ts)), min(length, max(ts))
        if t1 - t0 < 0.3:
            continue
        o: dict[str, Any] = {"id": f"o{len(openings) + 1}", "wall": w["id"], "at": round((t0 + t1) / 2, 3)}
        o["width"] = round(t1 - t0, 3)
        if kind == "Window":
            o.update(kind="window", height=1.2, sill=0.9)
        else:
            leaves = _door_path(c, m)
            o.update(kind="double_door" if len(leaves) >= 2 else "door", height=2.1, sill=0)
            if leaves:
                hinge, tip = (np.array(_m(v, height)) for v in leaves[0])
                th = float(np.dot(hinge - a, u))
                o["door"] = {"hinge": "a" if abs(th - t0) <= abs(th - t1) else "b"}
                left = np.array([-u[1], u[0]])
                o["x_side"] = "left" if float(np.dot(tip - hinge, left)) > 0 else "right"
            else:
                o["door"] = {"hinge": "a"}
                o["x_side"] = "left"
                o["x_swing_unknown"] = True
        openings.append(o)
    plan = {"walls": walls, "openings": openings, "rooms": rooms, "fixtures": [], "points": [], "unknowns": []}
    for o in openings:
        side = o.pop("x_side", None)
        if "door" in o and side:
            joined = geom.rooms_joined(plan, o)
            o["door"]["swing"] = joined[side]
            if o["kind"] == "door" and "outside" in joined.values() and set(joined.values()) != {"outside"}:
                o["kind"] = "front_door" if not any(q["kind"] == "front_door" for q in openings) else "door"
    bbox = [min(xs), min(ys), max(xs), max(ys)] if xs else [0.0, 0.0, 0.0, 0.0]
    return plan, bbox


def build(out: Path, n: int = 10, cache: Path | None = None) -> list[Path]:
    """write <out>/cc-<id>.png + .truth.json for the first n test plans; returns the png paths."""
    from PIL import Image

    cache = Path(cache or CACHE)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for d in fetch(n, cache):
        png = d / "F1_scaled.png"
        w, h = Image.open(png).size
        try:
            plan, bbox = convert(d / "model.svg", float(h))
        except (ET.ParseError, ValueError, KeyError) as e:
            print(f"skipped {d.name}: {e}")
            continue
        if len(plan["walls"]) < 4 or not plan["rooms"]:
            print(f"skipped {d.name}: {len(plan['walls'])} walls, {len(plan['rooms'])} rooms")
            continue
        stem = "cc-" + d.name.rsplit("-", 1)[-1]
        pad = 40
        truth = {
            "schema": TRUTH_SCHEMA,
            "plan": plan,
            "style": "cubicasa5k",
            "perturb": "none",
            "seed": None,
            "size": [w, h],
            "px_per_m": PX_PER_M,
            "affine": [[PX_PER_M, 0.0, 0.0], [0.0, -PX_PER_M, float(h)]],
            "rotate_deg": 0.0,
            "units": "mm",
            "language": "fi",
            "text": None,
            "regions": {
                "drawing": [max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(w, bbox[2] + pad), min(h, bbox[3] + pad)]
            },
            "source": {"dataset": "CubiCasa5K (CC BY-NC 4.0)", "item": d.name.replace("-", "/", 1)},
        }
        shutil.copy2(png, out / f"{stem}.png")
        (out / f"{stem}.truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
        written.append(out / f"{stem}.png")
    return written
