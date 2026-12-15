"""Operator review overlay and debug montage (R1.5)."""

from __future__ import annotations

import numpy as np

from plate2dxf.pipeline import run_pipeline
from plate2dxf.review import draw_overlay, save_debug
from plate2dxf.testing import make_scene, rectangle_outline


def _good_result():
    hole = rectangle_outline(40, 40) + [320.0, 150.0]
    scene = make_scene(plate_size_mm=(220, 150), plate_center_mm=(320, 180),
                       holes_mm=[hole], marker_length_mm=40.0, seed=1)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                       marker_layout_mm=scene.truth.markers_mm)
    return scene.plate, res


def test_overlay_is_drawn():
    image, res = _good_result()
    vis = draw_overlay(image, res)
    assert vis.shape == image.shape
    assert not np.array_equal(vis, image)  # something was drawn


def test_save_debug_writes_stages_and_montage(tmp_path):
    image, res = _good_result()
    out = save_debug(res, tmp_path, source_image=image)
    for name in ("mask.png", "score.png", "clean.png", "montage.png", "overlay.png"):
        assert (out / name).exists(), name
