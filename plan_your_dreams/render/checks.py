"""Prompt checks (spec 04, section 6): invariants on a compiled prompt, free, run on every fixture and dry run.

The prototype's repeated defects were visible in the prompt text before any paint was bought: a hidden oven
described, a fully visible lamp called cut off, two piers merged into one row, a "large" photo that covered 5% of
the width, a dark wall left undescribed. Each check returns readable failures; [] = the prompt is clean.
"""

from __future__ import annotations

import re

from plan_your_dreams.render.compile import SIZE_WORDS, Compiled, Scene, part_text, size_class
from plan_your_dreams.render.inventory import Inventory


def _lines_of(c: Compiled, label: str) -> list[str]:
    return [line for lab, line in c.lines if lab == label]


def no_hidden_parts(inv: Inventory, c: Compiled, scene: Scene) -> list[str]:
    """no part with zero pixels is described."""
    out = []
    for it in inv.items:
        for part in it.hidden_parts:
            words = {part.replace("_", " ")}
            text = (scene.entry(it).get("parts") or {}).get(part)
            if text:
                words.add(part_text(scene, it, part))
            for line in _lines_of(c, it.label):
                if any(re.search(rf"\b{re.escape(w)}\b", line, re.I) for w in words):
                    out.append(f"{it.label}: part '{part}' has no pixels but is described: {line[:120]}")
    return out


def no_false_cut_off(inv: Inventory, c: Compiled) -> list[str]:
    """no fully visible item is called cut off."""
    out = []
    for it in inv.items:
        if it.stats.cut_off:
            continue
        for line in _lines_of(c, it.label):
            if re.search(r"cut off|outside the picture", line):
                out.append(f"{it.label}: fully in frame but called cut off: {line[:120]}")
    return out


def one_row_per_piece(c: Compiled) -> list[str]:
    """one structure row per separate piece: no piece split over two rows next to each other, and no window or door
    in two rows."""
    out = []
    for a, b in zip(c.rows, c.rows[1:], strict=False):
        if a.piece == b.piece:
            out.append(f"{a.piece} split over two rows at {b.x0:.0%}")
    openings = [r.piece for r in c.rows if r.kind in ("window", "leaf")]
    for p in {p for p in openings if openings.count(p) > 1}:
        out.append(f"{p} appears in {openings.count(p)} rows")
    return out


def size_words_match(inv: Inventory, c: Compiled) -> list[str]:
    """no size word contradicts the measured size."""
    by = inv.by_label()
    out = []
    for label, line in c.lines:
        it = by.get(label or "")
        if not it:
            continue
        found = {w.lower() for w in re.findall(r"[A-Za-z]+", line)} & SIZE_WORDS
        want = size_class(it.stats.share)
        for w in found:
            if w not in ("small", "large") or w != want:
                out.append(f"{label}: '{w}' but it covers {it.stats.share:.2%} of the frame")
    return out


def everything_covered(inv: Inventory, c: Compiled) -> list[str]:
    """every object above the noise floor is described, left out as barely visible, or is a surface."""
    described = {lab for lab, _ in c.lines}
    out = []
    for it in inv.visible():
        if it.category in ("object", "railing", "context") and it.label not in described and it.label not in c.left_out:
            out.append(f"{it.label}: visible ({it.stats.share:.2%}) but neither described nor left out")
    return out


def run_all(inv: Inventory, c: Compiled, scene: Scene) -> dict[str, list[str]]:
    return {
        "no_hidden_parts": no_hidden_parts(inv, c, scene),
        "no_false_cut_off": no_false_cut_off(inv, c),
        "one_row_per_piece": one_row_per_piece(c),
        "size_words_match": size_words_match(inv, c),
        "everything_covered": everything_covered(inv, c),
    }


def failures(results: dict[str, list[str]]) -> list[str]:
    return [f"{k}: {e}" for k, errs in results.items() for e in errs]
