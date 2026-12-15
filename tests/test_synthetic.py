"""Tests for the synthetic scene generator (the numeric-validation backbone).

If these fail, every later phase's accuracy validation is suspect, so they assert
the generator's geometry is faithful: markers are ArUco-detectable at their known
positions and holes are rendered as 'unchanged' regions.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from plate2dxf.testing import make_scene, place_sheets, rectangle_outline


def _detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def test_scene_shapes_and_truth():
    scene = make_scene(image_size=(800, 600), mm_per_px=0.5, plate_size_mm=(150, 100))
    assert scene.empty.shape == (600, 800, 3)
    assert scene.plate.shape == (600, 800, 3)
    assert len(scene.truth.markers_mm) == 4
    # outline spans 150x100 mm
    span = scene.truth.outline_mm.max(axis=0) - scene.truth.outline_mm.min(axis=0)
    assert np.allclose(span, [150, 100], atol=1e-6)


def test_markers_detectable_in_both_frames():
    scene = make_scene(seed=1)
    det = _detector()
    for img in (scene.empty, scene.plate):
        corners, ids, _ = det.detectMarkers(img)
        assert ids is not None
        assert set(ids.flatten().tolist()) == set(scene.truth.markers_mm)


def test_marker_reprojection_error_subpixel():
    """Detected corners must match ground-truth projection to well under 1px."""
    scene = make_scene(seed=1)
    det = _detector()
    corners, ids, _ = det.detectMarkers(scene.plate)
    det_map = {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners, strict=True)}
    errs = []
    for mid, world_corners in scene.truth.markers_mm.items():
        gt_px = scene.truth.project(world_corners)
        errs.append(np.linalg.norm(det_map[mid] - gt_px, axis=1))
    errs = np.concatenate(errs)
    assert errs.max() < 0.5, f"max corner error {errs.max():.3f}px"


def test_holes_render_as_unchanged_regions():
    """The plate frame must equal the empty frame inside a hole (=> detected as hole)."""
    hole = rectangle_outline(40, 40) + np.array([300.0, 150.0])
    scene = make_scene(plate_size_mm=(220, 160), plate_center_mm=(320, 180),
                       holes_mm=[hole], noise_sigma=0.0, seed=2)
    hole_px = scene.truth.project(hole).astype(np.int32)
    mask = np.zeros(scene.empty.shape[:2], np.uint8)
    cv2.fillPoly(mask, [hole_px], 255)
    # Erode to avoid antialiased boundary pixels.
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    diff = cv2.absdiff(scene.empty, scene.plate).max(axis=2)
    assert int(diff[mask > 0].max()) == 0


def test_plate_region_changes_between_frames():
    scene = make_scene(plate_size_mm=(200, 120), noise_sigma=0.0, seed=2)
    diff = cv2.absdiff(scene.empty, scene.plate).max(axis=2)
    # Plate occupies 200*120 mm at 0.5 mm/px -> 400*240 px = 96000 px of change.
    assert (diff > 30).sum() > 50_000


@pytest.mark.parametrize("perspective", [0.0, 0.12])
def test_markers_detectable_under_perspective(perspective):
    scene = make_scene(perspective=perspective, seed=4)
    det = _detector()
    _c, ids, _ = det.detectMarkers(scene.plate)
    assert ids is not None and len(ids) == 4


def _corner_errors_px(scene) -> np.ndarray:
    det = _detector()
    corners, ids, _ = det.detectMarkers(scene.plate)
    det_map = {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners, strict=True)}
    assert set(det_map) == set(scene.truth.markers_mm)
    return np.concatenate([np.linalg.norm(det_map[m] - scene.truth.project(c), axis=1)
                           for m, c in scene.truth.markers_mm.items()])


def test_markers_rendered_at_subpixel_truth_under_perspective():
    """Marker corners are warped to their exact (unrounded) projections; rounding them to
    whole pixels gave ~0.75 px rms corner error at perspective 0.15 (Phase 6b)."""
    errs = _corner_errors_px(make_scene(perspective=0.15, seed=4))
    assert np.sqrt((errs ** 2).mean()) < 0.45, errs


def test_place_sheets_is_rigid_rotation_then_translation():
    from plate2dxf.cli.make_markers import sheet_set

    sset = sheet_set(2, 40.0, 2, 30.0, "DICT_4X4_50")
    world = place_sheets(sset, {0: (30.0, 100.0, 50.0), 1: (-15.0, 400.0, 60.0)})
    assert sorted(world) == list(range(8))
    # sheet origin (marker 0's TL corner) lands on the translation
    assert np.allclose(world[0][0], [100.0, 50.0])
    edge = world[0][1] - world[0][0]                 # TL -> TR follows the rotation
    assert np.isclose(np.degrees(np.arctan2(edge[1], edge[0])), 30.0)
    # distances inside a sheet are preserved
    local = sset.sheets[1]
    assert np.isclose(np.linalg.norm(world[4][0] - world[7][2]),
                      np.linalg.norm(local[4][0] - local[7][2]))


def test_explicit_rotated_marker_corners_are_rendered_and_detectable():
    from plate2dxf.cli.make_markers import sheet_set

    sset = sheet_set(2, 40.0, 2, 30.0, "DICT_4X4_50")
    world = place_sheets(sset, {0: (25.0, 80.0, 30.0), 1: (-20.0, 470.0, 200.0)})
    scene = make_scene(marker_length_mm=40.0, marker_corners_mm=world,
                       plate_center_mm=(320, 180), plate_size_mm=(160, 100))
    assert set(scene.truth.markers_mm) == set(world)
    assert _corner_errors_px(scene).max() < 0.6


@pytest.mark.parametrize("offset_mm", [0.13, 0.31])
def test_plate_and_hole_are_rendered_at_their_true_area(offset_mm):
    """cv2.fillPoly fills every pixel a polygon touches (+0.5 px per side); the renderer
    now covers pixels by area so ground truth is unbiased (off the pixel grid)."""
    hole = rectangle_outline(40, 30) + [320.0 + offset_mm, 180.0 + offset_mm]
    scene = make_scene(plate_size_mm=(200, 120), plate_center_mm=(320 + offset_mm, 180 + offset_mm),
                       holes_mm=[hole], marker_centers_mm={}, marker_length_mm=40.0)
    changed = (cv2.absdiff(scene.empty, scene.plate).max(axis=2) > 0).sum()
    exact = (200 * 120 - 40 * 30) / 0.5 ** 2
    assert abs(changed - exact) < 0.002 * exact, (changed, exact)
