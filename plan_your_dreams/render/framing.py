"""Framing check (free): does the paint show the same field of view as the clay render?

The most common painter failure is a zoom-out that reveals things outside the frame. Edge maps of both images are
compared over a range of uniform scales; for each scale, FFT cross-correlation finds the best shift. More than 5%
zoom or shift is a big mistake and the judge is skipped (no money spent judging a paint that cannot pass).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

WIDTH = 448  # edge maps are compared at this width
MAX_PCT = 5.0
SCALES = np.arange(0.85, 1.2001, 0.01)


def _edges(img: Image.Image, w: int, h: int) -> np.ndarray:
    g = img.convert("L").resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(1.2))
    a = np.asarray(g, np.float64)
    gy, gx = np.gradient(a)
    m = np.hypot(gx, gy)
    e = (m > np.percentile(m, 88)).astype(np.uint8) * 255
    e = np.asarray(Image.fromarray(e).filter(ImageFilter.MaxFilter(3)), np.float64) / 255
    return e - e.mean()


def check(clay: Path | Image.Image, paint: Path | Image.Image) -> dict[str, float | bool]:
    """{zoom, dx, dy, ok}: zoom in percent (> 0 = the paint shows the scene smaller, i.e. zoomed out), shift in
    percent of the width. Scales are searched coarse to fine; the clay's spectrum is computed once."""
    c = clay if isinstance(clay, Image.Image) else Image.open(clay)
    p = paint if isinstance(paint, Image.Image) else Image.open(paint)
    hc = round(WIDTH * c.height / c.width)
    hp = round(WIDTH * p.height / p.width)
    smax = float(SCALES[-1])
    p = p.convert("RGB").resize((round(WIDTH * smax) + 2, round(hp * smax) + 2), Image.Resampling.LANCZOS)
    ce = _edges(c, WIDTH, hc)
    nc = np.sqrt((ce**2).sum())
    shape = (hc + round(hp * smax) + 2, WIDTH + round(WIDTH * smax) + 2)
    fc = np.fft.rfft2(ce, shape)
    lim = int(0.08 * WIDTH)
    tried: dict[float, tuple[float, float, float]] = {}

    def at(s: float) -> tuple[float, float, float]:
        s = round(s, 2)
        if s not in tried:
            pw, ph = round(WIDTH * s), round(hp * s)
            pe = _edges(p, pw, ph)
            r = np.fft.irfft2(fc * np.fft.rfft2(pe[::-1, ::-1], shape), shape)
            r /= max(1e-9, nc * np.sqrt((pe**2).sum()))
            cy, cx = (hc - ph) / 2 + ph - 1, (WIDTH - pw) / 2 + pw - 1  # index of a centred placement
            y0, x0 = round(cy) - lim, round(cx) - lim
            win = r[max(0, y0) : y0 + 2 * lim + 1, max(0, x0) : x0 + 2 * lim + 1]
            iy, ix = np.unravel_index(np.argmax(win), win.shape)
            tried[s] = (float(win[iy, ix]), float(max(0, x0) + ix - cx), float(max(0, y0) + iy - cy))
        return tried[s]

    coarse = max(SCALES[::3], key=lambda s: at(s)[0])
    s = max(
        (coarse + d for d in (-0.02, -0.01, 0.0, 0.01, 0.02) if SCALES[0] - 1e-9 <= coarse + d <= smax + 1e-9),
        key=lambda s: at(s)[0],
    )
    _, dx, dy = at(s)
    zoom, sx, sy = round((round(float(s), 2) - 1) * 100, 1), round(dx / WIDTH * 100, 1), round(dy / WIDTH * 100, 1)
    return {"zoom": zoom, "dx": sx, "dy": sy, "ok": bool(max(abs(zoom), abs(sx), abs(sy)) <= MAX_PCT)}


def describe(fr: dict[str, float | bool]) -> str:
    """what the check found, in plain words, for a paint it rejected: the worst of zoom and shift, with the limit."""
    zoom, dx, dy = float(fr["zoom"]), float(fr["dx"]), float(fr["dy"])
    worst = max((abs(zoom), "zoom"), (abs(dx), "dx"), (abs(dy), "dy"))[1]
    if worst == "zoom":
        how = f"zoomed {'out' if zoom > 0 else 'in'} {abs(zoom):g}%"
    else:
        v = dx if worst == "dx" else dy
        how = f"shifted {abs(v):g}% {('right' if v > 0 else 'left') if worst == 'dx' else ('down' if v > 0 else 'up')}"
    return f"the paint is {how}, past the {MAX_PCT:g}% limit"
