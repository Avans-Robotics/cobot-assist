"""Tests for the randomised synthetic scene + markers-on-plate modelling (Phase 7)."""

from __future__ import annotations

import numpy as np

from plate2dxf.app import Controller
from plate2dxf.testing import make_random_scene


def test_markers_on_plate_are_part_of_the_mask():
    """The fix for the carved-out overlay: markers ON the plate must be part of the
    plate in the pipeline mask (their detected footprints are stamped back in), not
    carved out by shadow suppression."""
    for seed in range(6):
        c = Controller()
        c.set_source("synthetic")
        c.load_synthetic(seed=seed)
        r = c.run()
        h, w = r.mask.shape
        assert r.calibration is not None and len(r.calibration.detected_corners) == 4
        for mid, corners in r.calibration.detected_corners.items():
            cx, cy = corners.mean(axis=0)
            xi, yi = int(round(cx)), int(round(cy))
            assert 0 <= xi < w and 0 <= yi < h
            assert r.mask[yi, xi] > 0, f"marker {mid} carved out of plate (seed {seed})"


def test_random_scene_runs_metric_ok_across_seeds():
    for seed in range(8):
        c = Controller()
        c.set_source("synthetic")
        c.load_synthetic(seed=seed)
        r = c.run()
        assert r.ok, f"seed {seed} did not produce metric geometry"
        assert r.calibration is not None and r.calibration.residual_mm < 1.0


def test_random_scene_shape_variety():
    """Over many seeds we should see both rectangles (4 verts) and L-shapes (6)."""
    vert_counts = {len(make_random_scene(seed=s).truth.outline_mm) for s in range(40)}
    assert 4 in vert_counts and 6 in vert_counts


def test_random_scene_markers_span_the_plate():
    """Markers should be spread (not clustered), so calibration corrects perspective."""
    scene = make_random_scene(seed=3)
    centers = np.array([c.mean(axis=0) for c in scene.truth.markers_mm.values()])
    extent = centers.max(axis=0) - centers.min(axis=0)
    assert extent.min() > 20.0  # span in both x and y, in mm
