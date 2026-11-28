"""Write drawn sheets with their truth files, alone or as the plan-reading dev set.

A dataset folder holds `<name>.png` + `<name>.truth.json` pairs; the plan-reading evals read any such folder (the
drawn dev set, or the held-out set converted to the same format).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from plan_your_dreams import spec
from plan_your_dreams.synth.draw import PERTURBS, STYLES, draw_sheet

# the dev set: every spec in two styles; perturbations cycle so each appears on several layouts
DEV_STYLES = ("solid", "hatched", "grey", "bold")
DEV_PERTURBS = ("none", "rotate", "scan", "lowres", "clutter")


def write_sheet(plan: dict, out: Path, style: str = "solid", perturb: str = "none", seed: int = 0) -> dict:
    """draws plan to out (.png) and writes out.truth.json next to it; returns the truth."""
    spec.validate(plan, "plan")
    img, truth = draw_sheet(plan, style, perturb, seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), img):
        raise OSError(f"could not write {out}")
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8")
    return truth


def dev_manifest(specs: list[Path], fixed: dict[str, list[list[str]]] | None = None) -> list[tuple[Path, str, str]]:
    """(spec, style, perturbation) per dev sheet, 2 sheets per spec. A spec in `fixed` keeps its sheets; the others
    take the next styles and perturbations in the rotation, so adding a layout never redraws the existing sheets
    (which would change the dataset and miss the eval's card cache)."""
    fixed = fixed or {}
    out = []
    for sp in sorted(specs):
        out += [(sp, style, perturb) for style, perturb in fixed.get(sp.stem, [])]
    new = [sp for sp in sorted(specs) if sp.stem not in fixed]
    i, k = len(fixed), 2 * len(fixed)
    for sp in new:
        for j in range(2):
            out.append((sp, DEV_STYLES[(i + j) % len(DEV_STYLES)], DEV_PERTURBS[k % len(DEV_PERTURBS)]))
            k += 1
        i += 1
    return out


def write_devset(specs_dir: Path, out_dir: Path, manifest: Path | None = None) -> list[Path]:
    """draws the dev set. With a manifest (json: spec name -> [[style, perturbation], ...]), listed specs keep their
    sheets and the manifest is rewritten to list every spec drawn."""
    fixed = json.loads(manifest.read_text(encoding="utf-8")) if manifest and manifest.exists() else {}
    sheets = dev_manifest(list(Path(specs_dir).glob("*.json")), fixed)
    if manifest:
        listing: dict[str, list[list[str]]] = {}
        for sp, style, perturb in sheets:
            listing.setdefault(sp.stem, []).append([style, perturb])
        rows = ",\n".join(f" {json.dumps(name)}: {json.dumps(pairs)}" for name, pairs in sorted(listing.items()))
        manifest.write_text("{\n" + rows + "\n}\n", encoding="utf-8")
    paths = []
    for sp, style, perturb in sheets:
        plan = json.loads(sp.read_text(encoding="utf-8"))
        p = Path(out_dir) / f"{sp.stem}-{style}-{perturb}.png"
        write_sheet(plan, p, style, perturb)
        paths.append(p)
    return paths


assert set(DEV_STYLES) <= set(STYLES) and set(DEV_PERTURBS) <= set(PERTURBS)
