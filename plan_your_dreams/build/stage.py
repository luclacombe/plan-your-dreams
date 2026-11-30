"""Builder: the five spec files -> build/scene.blend and passes/<shot>/ (Blender).

Stage interface (core/stages.py): NAME, inputs(run), outputs(run), run(run, **opts). Spec: docs/specs/03-builder.md.

Three layers: geometry in normal Python (scene.py -> build/scene.json), a thin Blender script that instantiates it
and renders clay, id, id_glass, depth and normal (blender/scene_script.py, run through core.tools.run_blender), and
post-processing in numpy (post.py: lines.png and objects.json).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.build import check as bcheck
from plan_your_dreams.build import post
from plan_your_dreams.build.scene import build_scene
from plan_your_dreams.core import geom, tools
from plan_your_dreams.core.runfolder import InputError, Run, write_json
from plan_your_dreams.spec import checks

NAME = "build"
DEFAULT_SAMPLES = 32  # Cycles samples of the clay pass (denoised): about 25 s a shot on a recent 8-core laptop
SCRIPT = Path(__file__).parent / "blender" / "scene_script.py"
SPEC_NAMES = ("plan", "site", "style", "furnish", "shots")
PASS_FILES = ("clay.png", "id.png", "id_glass.png", "depth.png", "lines.png", "objects.json")
KEYS = ("work", "build", "shot_keys.json")


def inputs(run: Run) -> list[str]:
    return ["plan.json", "site.json", "style.json", "furnish.json", "shots.json"]


def outputs(run: Run) -> list[str]:
    return ["build/scene.blend", "passes"]


def load_specs(run: Run) -> dict[str, Any]:
    specs = {n: run.load(n) for n in SPEC_NAMES}
    errs = (
        checks.plan_errors(specs["plan"])
        + checks.furnish_errors(specs["plan"], specs["furnish"])
        + checks.shots_errors(specs["plan"], specs["shots"], specs["furnish"])
    )
    if errs:
        raise spec.SpecError("specs do not pass the cross checks", errs)
    return specs


def report_check(run: Run, specs: dict[str, Any], scene: Any) -> dict[str, Any]:
    """the build check (build/check.py): the built scene from above against plan.json, in work/build/."""
    plan = geom.normalize(specs["plan"])["plan"]
    res = bcheck.check(plan, scene)
    write_json(run.path("work", "build", "check.json"), res)
    run.path("work", "build", "check.md").write_text(bcheck.markdown(res), encoding="utf-8")
    bcheck.topview(plan, scene, run.path("work", "build", "topview.png"))
    if res["ok"]:
        print("build check: every plan entry is built where and as the plan says")
    else:
        print(f"build check: {len(res['mismatches'])} mismatch(es) with plan.json (work/build/check.md)")
        for m in res["mismatches"][:10]:
            print(f"  {m}")
    return res


def shot_keys(scene_doc: dict[str, Any], samples: int) -> dict[str, str]:
    """a key per shot over everything its passes depend on: the shared scene (geometry, lights, sun), the shot's
    own entry (camera, its door leaves), the sample count and the code that renders and post-processes. A shot
    whose key is unchanged keeps its passes, so a camera edit re-renders that one shot, not all of them."""
    code = b"".join(f.read_bytes() for f in (SCRIPT, Path(post.__file__)))
    shared = json.dumps({k: v for k, v in scene_doc.items() if k != "shots"}, sort_keys=True).encode()
    base = hashlib.sha256(code + shared + str(samples).encode()).hexdigest()
    return {
        sid: hashlib.sha256((base + json.dumps(s, sort_keys=True)).encode()).hexdigest()[:16]
        for sid, s in scene_doc["shots"].items()
    }


def run(run: Run, shots: list[str] | None = None, gpu: bool = False, samples: int | None = None, **opts: Any) -> None:
    """shots: render these (whatever changed). Without, render the shots whose key changed (`shot_keys`), or all
    with fresh=True."""
    t0 = time.time()
    specs = load_specs(run)
    scene = build_scene(specs)
    known = list(scene.shots)
    unknown = [s for s in shots or [] if s not in known]
    if unknown:
        raise InputError(f"unknown shot(s) {', '.join(unknown)}; the run has {', '.join(known)}")
    for w in scene.warnings:
        print(f"warning: {w}")
    report_check(run, specs, scene)
    scene_doc = scene.to_json()
    write_json(run.path("build", "scene.json"), scene_doc)
    keys = shot_keys(scene_doc, samples or DEFAULT_SAMPLES)
    kpath = run.path(*KEYS)
    prev = json.loads(kpath.read_text(encoding="utf-8")) if kpath.exists() else {}
    if shots:
        todo = list(shots)
    elif opts.get("fresh") or not run.path("build", "scene.blend").exists():
        todo = known
    else:
        have = lambda sid: all(run.path("passes", sid, f).exists() for f in PASS_FILES)
        todo = [sid for sid in known if prev.get(sid) != keys[sid] or not have(sid)]
        kept = [sid for sid in known if sid not in todo]
        if kept:
            print(f"build: {len(kept)} shot(s) unchanged, passes kept: {', '.join(kept)}")
    job = {
        "scene": str(run.path("build", "scene.json")),
        "blend": str(run.path("build", "scene.blend")),
        "out": str(run.path("passes")),
        "shots": todo,
        "gpu": gpu,
        "samples": samples or DEFAULT_SAMPLES,
    }
    write_json(run.path("build", "job.json"), job)
    t_geom = time.time() - t0
    if todo:  # the script renders every shot when given none
        tools.run_blender(SCRIPT, [run.path("build", "job.json")], log=run.path("build", "blender.log"))
    t_blender = time.time() - t0 - t_geom

    for sid in todo:
        d = run.path("passes", sid)
        s = scene.shots[sid]
        edges = post.lines_for_shot(d, s["near"], s["far"])
        Image.fromarray(edges).save(d / "lines.png", optimize=True)
        doc = post.objects_doc(sid, s, scene.shot_objects(sid))
        spec.validate(doc, "objects", what=f"{sid}/objects.json")
        errs = checks.objects_errors(doc)
        if errs:
            raise spec.SpecError(f"{sid}/objects.json", errs)
        write_json(d / "objects.json", doc)
        lines_share = float((edges == 0).mean())
        print(f"{sid}: {len(doc['objects'])} objects, lines cover {lines_share:.1%}")

    if not shots:  # a full run: drop passes of shots that no longer exist
        for old in run.path("passes").iterdir():
            if old.is_dir() and old.name not in known:
                shutil.rmtree(old)
    write_json(kpath, {sid: k for sid, k in {**prev, **{t: keys[t] for t in todo}}.items() if sid in known})
    post.contact_sheet(run.path("passes"), todo if shots else known, run.path("work", "build", "contact.png"))
    timing = {
        "geometry_s": round(t_geom, 1),
        "blender_s": round(t_blender, 1),
        "shots": todo,
        "objects": len(scene.objects),
    }
    write_json(run.path("work", "build", "timing.json"), timing)
    print(f"build: {json.dumps(timing)}")
