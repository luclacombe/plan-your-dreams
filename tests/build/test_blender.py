"""Build the sample in Blender and check what comes out. Skipped when no Blender is found.

The clay pass uses 8 samples here (the default is 32): the checks are about structure, not noise, and the test
stays about a minute. Timing against the 60 s budget is measured by `dreams build` itself (work/build/timing.json).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.build import post
from plan_your_dreams.core import stages
from plan_your_dreams.core.runfolder import Run, new_run
from plan_your_dreams.spec import checks
from tests.conftest import SAMPLE

pytestmark = pytest.mark.blender

SHOTS = ["living_from_kitchen", "living_to_kitchen", "hall", "bath", "bedroom", "bedroom2", "balcony"]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Run, float]:
    run = new_run(tmp_path_factory.mktemp("build") / "run", from_dir=str(SAMPLE))
    t = time.time()
    assert stages.run_stage(run, "build", samples=8) == "ran"
    return run, time.time() - t


def objects(run: Run, shot: str) -> dict:
    return json.loads(run.path("passes", shot, "objects.json").read_text(encoding="utf-8"))


def test_all_seven_shots_have_every_pass(built):
    run, _ = built
    assert (run.path("build", "scene.blend")).stat().st_size > 10_000
    for shot in SHOTS:
        d = run.path("passes", shot)
        for f in ("clay.png", "id.png", "id_glass.png", "depth.png", "lines.png", "normal.png", "objects.json"):
            assert (d / f).exists(), f"{shot}/{f}"
        assert Image.open(d / "clay.png").size == (1280, 720)
        assert Image.open(d / "depth.png").mode == "I;16"
        assert Image.open(d / "lines.png").mode == "L"


def test_objects_json_is_valid_for_every_shot(built):
    run, _ = built
    for shot in SHOTS:
        doc = objects(run, shot)
        assert spec.errors(doc, "objects") == []
        assert checks.objects_errors(doc) == []
        assert doc["shot"] == shot and doc["resolution"] == [1280, 720]


def test_the_stage_is_recorded_done_and_a_rerun_is_up_to_date(built):
    run, _ = built
    assert run.info["stages"]["build"]["status"] == "done"
    assert stages.run_stage(run, "build") == "up to date"


def test_every_id_in_the_image_is_an_object_of_the_shot(built):
    run, _ = built
    for shot in SHOTS:
        doc = objects(run, shot)
        keys = {o["key"] for o in doc["objects"]}
        ids = post.decode_ids(np.asarray(Image.open(run.path("passes", shot, "id_glass.png")).convert("RGB")))
        assert set(np.unique(ids)) - {0} <= keys, shot
        assert (ids == 0).mean() < 0.6  # most of the frame is the home, not the sky


def test_id_has_no_antialiasing_and_glass_is_only_in_id_glass(built):
    run, _ = built
    d = run.path("passes", "living_from_kitchen")
    doc = objects(run, "living_from_kitchen")
    glass = {o["key"] for o in doc["objects"] if o["glass"]}
    plain = post.decode_ids(np.asarray(Image.open(d / "id.png").convert("RGB")))
    drawn = post.decode_ids(np.asarray(Image.open(d / "id_glass.png").convert("RGB")))
    assert not (set(np.unique(plain)) & glass)
    assert set(np.unique(drawn)) & glass
    rgb = np.asarray(Image.open(d / "id.png").convert("RGB")).reshape(-1, 3)
    colours = {tuple(c) for c in np.unique(rgb, axis=0)}
    allowed = {tuple(o["color"]) for o in doc["objects"]} | {(0, 0, 0)}
    assert colours <= allowed  # every pixel is exactly an object's colour: no blending at edges


def test_depth_is_ray_distance_inside_its_range(built):
    run, _ = built
    for shot in ("hall", "balcony"):
        doc = objects(run, shot)
        near, far = doc["depth"]["near"], doc["depth"]["far"]
        d = post.decode_depth(np.asarray(Image.open(run.path("passes", shot, "depth.png"))), near, far)
        solid = post.decode_ids(np.asarray(Image.open(run.path("passes", shot, "id.png")).convert("RGB"))) > 0
        assert near < d[solid].min() and d[solid].max() <= far  # the endless ground clamps to far outdoors
        if shot == "hall":
            assert d[solid].max() < far
        # the nearest pixels are at least as near as the nearest object centre allows: sanity, not exact
        assert d[solid].min() < 3.0


def test_depth_is_the_analytic_ray_distance_to_the_floor(built):
    """pixels that see the floor must carry the distance along their ray to the plane z = 0: this pins down the
    camera conventions (heading, pitch, lens, sensor), the ray-distance encoding and the near/far range at once."""
    run, _ = built
    for shot, room in (("hall", "hall"), ("bedroom2", "bedroom2")):
        doc = objects(run, shot)
        cam, (w, h) = doc["camera"], doc["resolution"]
        key = next(o["key"] for o in doc["objects"] if o["kind"] == "floor" and o["ref"] == room)
        ids = post.decode_ids(np.asarray(Image.open(run.path("passes", shot, "id.png")).convert("RGB")))
        d = post.decode_depth(
            np.asarray(Image.open(run.path("passes", shot, "depth.png"))), doc["depth"]["near"], doc["depth"]["far"]
        )
        right, up, fwd = post.camera_basis(cam)
        f_px = cam["lens"] / cam["sensor_mm"] * w
        ys, xs = np.nonzero(ids == key)
        sel = np.arange(0, len(xs), max(1, len(xs) // 500))
        xs, ys = xs[sel], ys[sel]
        rays = (
            right[None] * ((xs + 0.5 - w / 2) / f_px)[:, None]
            + up[None] * (-(ys + 0.5 - h / 2) / f_px)[:, None]
            + fwd[None]
        )
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        expected = cam["z"] / -rays[:, 2]
        assert np.abs(d[ys, xs] - expected).max() < 0.02 + 0.005 * expected.max(), shot


def test_each_shot_sees_its_own_rooms_floor(built):
    run, _ = built
    shots = {s["id"]: s for s in json.loads((SAMPLE / "shots.json").read_text(encoding="utf-8"))["shots"]}
    for shot in SHOTS:
        if shots[shot]["kind"] == "outdoor":
            # the sample's balcony camera stands 0.25 m behind a 1.1 m railing, which hides the balcony floor
            # (a camera-planning matter, reported to the orchestrator): outdoor shots are not held to this
            continue
        doc = objects(run, shot)
        room = shots[shot]["room"]
        floor = next(o["key"] for o in doc["objects"] if o["kind"] == "floor" and o["ref"] == room)
        ids = post.decode_ids(np.asarray(Image.open(run.path("passes", shot, "id.png")).convert("RGB")))
        assert (ids == floor).sum() > 100, f"{shot} does not show the floor of {room}"


def test_projected_boxes_enclose_what_is_rendered(built):
    """the pinhole model in post.py and the Blender camera agree: every visible pixel of an object lies inside its
    projected box, and the box is not much larger than what is visible for big objects."""
    run, _ = built
    for shot in ("living_from_kitchen", "hall", "bedroom"):
        doc = objects(run, shot)
        ids = post.decode_ids(np.asarray(Image.open(run.path("passes", shot, "id_glass.png")).convert("RGB")))
        h, w = ids.shape
        checked = 0
        for o in doc["objects"]:
            ys, xs = np.nonzero(ids == o["key"])
            if len(xs) < 300:
                continue
            x0, x1, y0, y1 = xs.min() / w, (xs.max() + 1) / w, ys.min() / h, (ys.max() + 1) / h
            b = o["bbox"]
            assert b is not None, o["name"]
            tol = 0.004
            assert b[0] - tol <= x0 and b[1] - tol <= y0 and x1 <= b[2] + tol and y1 <= b[3] + tol, (
                shot,
                o["name"],
                b,
                (x0, y0, x1, y1),
            )
            checked += 1
        assert checked > 10


def test_the_sample_builds_within_the_time_budget(built):
    run, seconds = built
    timing = json.loads(run.path("work", "build", "timing.json").read_text(encoding="utf-8"))
    assert timing["blender_s"] / len(SHOTS) < 60
    assert run.path("work", "build", "contact.png").exists()
    _ = seconds


def test_a_partial_run_is_recorded_pending(tmp_path: Path):
    run = new_run(tmp_path / "run", from_dir=str(SAMPLE))
    assert stages.run_stage(run, "build", partial=True, shots=["bath"], samples=4) == "ran"
    assert run.info["stages"]["build"]["status"] == "pending"
    assert (run.path("passes", "bath", "objects.json")).exists() and not run.path("passes", "hall").exists()


def test_a_missing_blender_exits_with_the_missing_tool_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from plan_your_dreams.core import cli

    run = new_run(tmp_path / "run", from_dir=str(SAMPLE))
    monkeypatch.setenv("DREAMS_BLENDER", str(tmp_path / "nope"))
    with pytest.raises(SystemExit) as e:
        cli.main(["build", str(run.dir)])
    assert e.value.code == 6
