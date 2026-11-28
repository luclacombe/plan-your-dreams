"""Post-processing on synthetic images and meshes: no Blender needed."""

from __future__ import annotations

import numpy as np
import pytest

from plan_your_dreams.build import post
from plan_your_dreams.build.mesh import prism

CAM = {"at": [0.0, 0.0], "z": 0.0, "heading": 90.0, "pitch": 0.0, "lens": 18.0, "sensor_mm": 36.0}
RES = [320, 180]


def vbox(x0, x1, y0, y1, z0=-1.0, z1=1.0):
    return prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1)


def test_id_colours_round_trip_with_8_bit_rounding():
    keys = np.array([[1, 31, 32, 1023, 1024, 20000, 32767]])
    rgb = np.array([[post.id_key(int(k)) for k in keys[0]]], np.uint8)
    assert (post.decode_ids(rgb) == keys).all()
    noisy = np.clip(rgb.astype(int) + np.random.default_rng(1).integers(-3, 4, rgb.shape), 0, 255).astype(np.uint8)
    assert (post.decode_ids(noisy) == keys).all()
    assert post.decode_ids(np.zeros((1, 1, 3), np.uint8))[0, 0] == 0  # nothing drawn


def test_depth_decoding_is_distance_along_the_ray():
    d = np.array([[65535, 0, 32768]], np.uint16)
    out = post.decode_depth(d, 0.1, 10.1)
    assert (
        out[0, 0] == pytest.approx(0.1, abs=1e-3)
        and out[0, 1] == pytest.approx(10.1, abs=1e-3)
        and out[0, 2] == pytest.approx(5.1, abs=0.01)
    )


def test_lines_follow_id_and_depth_edges_and_creases():
    h, w = 40, 60
    ids = np.ones((h, w), np.int64)
    ids[:, 30:] = 2
    depth = np.full((h, w), 4.0, np.float32)
    depth[10:20, 5:15] = 2.0  # an object in front of a wall, same id: only the depth edge shows it
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = 1
    normal[25:, :, :] = (0, 1, 0)  # a floor meeting the wall: a crease
    edges = post.line_art(ids, ids > 0, depth, normal)
    assert edges[:, 29:31].all()  # the id edge, two pixels wide
    assert edges[10:20, 4:6].all() and edges[9:11, 5:15].all()  # the depth edge around the object
    assert edges[24:26, :].all()  # the crease
    assert not edges[2:8, 2:20].any()  # flat wall: no line


def test_a_receding_floor_draws_no_depth_lines():
    h, w = 120, 160
    rows = np.arange(h, dtype=np.float32)[:, None] - 59.5  # below the horizon
    depth = np.where(rows > 0, 1.5 * 60 / np.maximum(rows, 0.5), 40.0) * np.ones((h, w), np.float32)
    solid = np.broadcast_to(rows > 3, (h, w))
    ids = np.ones((h, w), np.int64)
    assert not post.line_art(ids, solid, depth, None)[70:].any()


def test_glass_edges_are_drawn_from_the_glass_id_image():
    ids_glass = np.ones((20, 20), np.int64)
    ids_glass[5:15, 5:15] = 3  # a pane
    solid = np.ones((20, 20), bool)  # seen through: the glass-free passes show the wall behind
    depth = np.full((20, 20), 3.0, np.float32)
    assert post.line_art(ids_glass, solid, depth, None)[5:15, 4:6].all()


def test_projection_of_a_box_ahead():
    bbox, behind = post.project_meshes([vbox(-1, 1, 4, 6)], CAM, RES)
    assert not behind
    # 18 mm lens on a 36 mm sensor: focal length of 160 px over 320 px; the near face (y = 4) spans +-0.25 of a frame
    assert 0 < bbox[1] < 0.5 < bbox[3] < 1
    assert bbox[0] < 0.5 < bbox[2]
    assert bbox[0] == pytest.approx(0.5 - 160 / 4 / 320, abs=1e-3)  # x = -1 at distance 4


def test_boxes_are_not_clipped_to_the_frame():
    bbox, _ = post.project_meshes([vbox(-30, 30, 4, 6)], CAM, RES)
    assert bbox[0] < -1 and bbox[2] > 2


def test_a_box_wholly_behind_the_camera_has_no_bbox():
    bbox, behind = post.project_meshes([vbox(-1, 1, -6, -4)], CAM, RES)
    assert bbox is None and behind


def test_a_box_partly_behind_is_flagged_and_still_projects():
    bbox, behind = post.project_meshes([vbox(1, 2, -3, 3)], CAM, RES)
    assert behind and bbox is not None and bbox[2] > 1  # a leaf next to the lens runs far off the frame


def test_pitch_moves_the_view():
    up = {**CAM, "pitch": 20.0}
    level, _ = post.project_meshes([vbox(-1, 1, 4, 6)], CAM, RES)
    tilted, _ = post.project_meshes([vbox(-1, 1, 4, 6)], up, RES)
    assert tilted[1] > level[1]  # looking up pushes the same box down the frame (y grows downward)
