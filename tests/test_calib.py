"""Tests for Phase 3 ArUco calibration, scored against metric ground truth.

Calibration accuracy is judged by measuring known marker-to-marker distances (which
are frame-invariant) through the recovered pixel→mm homography and comparing to the
true mm distances, plus the reported residual and perspective handling.
"""

from __future__ import annotations

import numpy as np
import pytest

from plate2dxf.calib import (
    CalibrationError,
    calibrate_from_image,
    detect_markers,
    transform_to_mm,
)
from plate2dxf.testing import make_scene

MARKER_MM = 40.0


def _marker_centers_px(detected: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {mid: c.mean(axis=0) for mid, c in detected.items()}


def _true_center_distance(truth, a: int, b: int) -> float:
    ca = truth.markers_mm[a].mean(axis=0)
    cb = truth.markers_mm[b].mean(axis=0)
    return float(np.linalg.norm(ca - cb))


def _measured_center_distance(image, calib, a: int, b: int) -> float:
    det = detect_markers(image)
    centers = _marker_centers_px(det)
    mm = transform_to_mm(np.array([centers[a], centers[b]]), calib)
    return float(np.linalg.norm(mm[0] - mm[1]))


def test_detect_all_markers():
    scene = make_scene(marker_length_mm=MARKER_MM, seed=1)
    det = detect_markers(scene.plate)
    assert set(det) == set(scene.truth.markers_mm)


def test_no_markers_raises():
    blank = np.full((480, 640, 3), 110, np.uint8)
    with pytest.raises(CalibrationError):
        calibrate_from_image(blank, marker_length_mm=MARKER_MM)


def test_single_marker_recovers_scale_but_is_limited_at_distance():
    """One small marker recovers SCALE well, but corner noise grows with distance.

    Documents the engineering conclusion (validated, not a defect): a single ~40mm
    marker yields ~1mm error at ~0.4m, exceeding the R4.1 ±1mm target, so a
    multi-marker layout / board is required for accuracy (see the multi-marker test).
    """
    scene = make_scene(marker_length_mm=MARKER_MM, perspective=0.0, seed=2)
    single = calibrate_from_image(scene.plate, marker_length_mm=MARKER_MM)
    multi = calibrate_from_image(scene.plate, marker_length_mm=MARKER_MM,
                                 marker_layout_mm=scene.truth.markers_mm)
    # Scale from one marker is good (<2%).
    assert abs(single.mm_per_px - scene.truth.mm_per_px) / scene.truth.mm_per_px < 0.02
    d_true = _true_center_distance(scene.truth, 0, 2)
    err_single = abs(_measured_center_distance(scene.plate, single, 0, 2) - d_true)
    err_multi = abs(_measured_center_distance(scene.plate, multi, 0, 2) - d_true)
    assert err_single < 3.0          # bounded
    assert err_multi < err_single    # multi-marker is meaningfully better


def test_multi_marker_residual_and_accuracy():
    scene = make_scene(marker_length_mm=MARKER_MM, perspective=0.0, seed=3)
    calib = calibrate_from_image(scene.plate, marker_length_mm=MARKER_MM,
                                 marker_layout_mm=scene.truth.markers_mm)
    assert calib.residual_mm < 0.3, f"residual {calib.residual_mm:.3f}mm"
    for a, b in [(0, 1), (0, 2), (1, 3)]:
        err = abs(_measured_center_distance(scene.plate, calib, a, b)
                  - _true_center_distance(scene.truth, a, b))
        assert err < 0.3, f"pair {a},{b} error {err:.3f}mm"


def test_perspective_corrected_by_multi_marker():
    scene = make_scene(marker_length_mm=MARKER_MM, perspective=0.12, seed=4)
    multi = calibrate_from_image(scene.plate, marker_length_mm=MARKER_MM,
                                 marker_layout_mm=scene.truth.markers_mm)
    single = calibrate_from_image(scene.plate, marker_length_mm=MARKER_MM)
    d_true = _true_center_distance(scene.truth, 0, 2)
    err_multi = abs(_measured_center_distance(scene.plate, multi, 0, 2) - d_true)
    err_single = abs(_measured_center_distance(scene.plate, single, 0, 2) - d_true)
    assert err_multi < 0.5, f"multi error {err_multi:.3f}mm"
    assert err_multi < err_single, f"multi {err_multi:.3f} should beat single {err_single:.3f}"
