"""End-to-end PoC accuracy tests (Phase 4 milestone; R4.1/R4.2).

Runs the full pipeline (differencing → ArUco calibration → contours) on synthetic
scenes with known ground truth and measures outline + hole deviation in mm against
the R4.1 targets (outline ±1 mm, hole position ±0.5 mm). Uses a known multi-marker
layout (the production recommendation per Phase 3).
"""

from __future__ import annotations

import cv2
import numpy as np

from conftest import area_centroid
from plate2dxf.dxf import read_dxf
from plate2dxf.pipeline import run_pipeline
from plate2dxf.testing import make_scene, rectangle_outline


# --- geometric deviation helpers (mm) ---------------------------------------- #
def _pt_seg(p, a, b):
    ab = b - a
    denom = float(ab @ ab) + 1e-12
    t = max(0.0, min(1.0, float((p - a) @ ab) / denom))
    proj = a + t * ab
    return float(np.hypot(*(p - proj)))


def boundary_deviation(detected, truth):
    """Max and RMS distance (mm) from the detected polygon boundary to the true one."""
    detected = np.asarray(detected, float)
    truth = np.asarray(truth, float)
    samples = []
    n = len(detected)
    for i in range(n):
        a, b = detected[i], detected[(i + 1) % n]
        for t in np.linspace(0, 1, 16, endpoint=False):
            samples.append(a + (b - a) * t)
    samples = np.array(samples)
    m = len(truth)
    d = np.array([min(_pt_seg(p, truth[j], truth[(j + 1) % m]) for j in range(m))
                  for p in samples])
    return float(d.max()), float(np.sqrt((d ** 2).mean()))


def _ref_center(truth, calib):
    return truth.markers_mm[calib.reference_id].mean(axis=0)


def test_poc_rectangle_with_hole_accuracy():
    hole = rectangle_outline(40, 40) + [320.0, 150.0]
    scene = make_scene(plate_size_mm=(220, 150), plate_center_mm=(320, 180),
                       holes_mm=[hole], marker_length_mm=40.0, seed=1)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                       marker_layout_mm=scene.truth.markers_mm)
    assert res.ok, res.warnings
    ref = _ref_center(scene.truth, res.calibration)

    gt_outline = scene.truth.outline_mm - ref
    dmax, drms = boundary_deviation(res.outline_mm, gt_outline)
    assert dmax < 1.0, f"outline max deviation {dmax:.3f}mm (R4.1 ±1mm)"
    assert drms < 0.5, f"outline RMS deviation {drms:.3f}mm"

    # hole position (centroid) within ±0.5 mm
    assert len(res.holes_mm) == 1
    gt_hole_c = area_centroid(hole - ref)
    det_hole_c = area_centroid(res.holes_mm[0])
    pos_err = float(np.hypot(*(det_hole_c - gt_hole_c)))
    assert pos_err < 0.5, f"hole position error {pos_err:.3f}mm (R4.1 ±0.5mm)"


def test_poc_non_rectangular_outline():
    # An L-shaped plate (world mm), centred in the frame; markers auto-placed around it.
    # off the pixel grid: an edge exactly through pixel centres is half-covered pixels,
    # which no binary mask can place better than +-0.5 px (here 0.25 mm)
    lshape = np.array([[0, 0], [120, 0], [120, 40], [40, 40], [40, 100], [0, 100]],
                      dtype=np.float64) + [260.1, 130.1]
    scene = make_scene(outline_mm=lshape, marker_length_mm=40.0, seed=2)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                       marker_layout_mm=scene.truth.markers_mm)
    assert res.ok, res.warnings
    ref = _ref_center(scene.truth, res.calibration)
    dmax, drms = boundary_deviation(res.outline_mm, lshape - ref)
    assert dmax < 1.0, f"L-shape max deviation {dmax:.3f}mm"
    assert drms < 0.5, f"L-shape RMS deviation {drms:.3f}mm"
    # Straight-edge fitting recovers exactly the L's 6 corners (not a staircase).
    assert len(res.outline_mm) == 6


def test_straightening_improves_edges():
    """Straight-edge line fitting yields exact corners and better accuracy than RDP."""
    # off the pixel grid: an edge exactly through pixel centres is half-covered pixels,
    # which no binary mask can place better than +-0.5 px (here 0.25 mm)
    lshape = np.array([[0, 0], [120, 0], [120, 40], [40, 40], [40, 100], [0, 100]],
                      dtype=np.float64) + [260.1, 130.1]
    scene = make_scene(outline_mm=lshape, marker_length_mm=40.0, seed=2)
    kw = {"marker_length_mm": 40.0, "marker_layout_mm": scene.truth.markers_mm}
    base = run_pipeline(scene.empty, scene.plate, straighten=False, **kw)
    straight = run_pipeline(scene.empty, scene.plate, straighten=True, **kw)
    ref = _ref_center(scene.truth, straight.calibration)
    mx_base, _ = boundary_deviation(base.outline_mm, lshape - ref)
    mx_str, _ = boundary_deviation(straight.outline_mm, lshape - ref)
    assert len(straight.outline_mm) == 6
    assert mx_str < mx_base, f"straighten {mx_str:.3f} should beat RDP {mx_base:.3f}"
    assert mx_str < 0.3, f"straightened max deviation {mx_str:.3f}mm"


def test_poc_exports_valid_dxf(tmp_path):
    scene = make_scene(plate_size_mm=(200, 120), marker_length_mm=40.0, seed=3)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                       marker_layout_mm=scene.truth.markers_mm)
    path = res.export_dxf(tmp_path / "poc.dxf")
    outlines, _holes = read_dxf(path)
    assert len(outlines) == 1
    span = outlines[0].max(axis=0) - outlines[0].min(axis=0)
    assert np.allclose(span, [200, 120], atol=1.0)  # full round-trip preserves size


def test_rotation_handled_with_spanning_markers():
    """Pipeline handles rotated plates when markers span the plate (corner markers).

    (Regression for a validator finding: the default marker layout, not rotation,
    was the limitation — the pipeline itself is accurate to 45 deg.)
    """
    centers = {0: (50.0, 50.0), 1: (590.0, 50.0), 2: (590.0, 310.0), 3: (50.0, 310.0)}
    for ang in (30.0, 45.0):
        scene = make_scene(plate_size_mm=(200, 120), plate_rotation_deg=ang,
                           marker_length_mm=40.0, marker_centers_mm=centers, seed=1)
        res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                           marker_layout_mm=scene.truth.markers_mm)
        assert res.ok, (ang, res.warnings)
        ref = _ref_center(scene.truth, res.calibration)
        dmax, _ = boundary_deviation(res.outline_mm, scene.truth.outline_mm - ref)
        assert dmax < 1.0, f"rot{ang} max deviation {dmax:.3f}mm"


def test_single_marker_calibration_is_flagged():
    """No layout -> single-marker calibration -> pipeline warns accuracy is reduced."""
    scene = make_scene(plate_size_mm=(200, 120), marker_length_mm=40.0, seed=2)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0)  # no layout
    assert any("single-marker" in w.lower() for w in res.warnings), res.warnings


def test_inconsistent_markers_rejected_by_residual_gate():
    """A bad marker layout (one marker displaced) -> high residual -> ok=False."""
    scene = make_scene(plate_size_mm=(200, 120), marker_length_mm=40.0, seed=3)
    layout = {k: v.copy() for k, v in scene.truth.markers_mm.items()}
    layout[1] = layout[1] + [12.0, 0.0]  # displace one marker by 12 mm
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                       marker_layout_mm=layout)
    assert not res.ok
    assert any("residual" in w.lower() for w in res.warnings), res.warnings


def test_no_markers_degrades_gracefully():
    # A marker-less scene (the user's plain sample-photo case): differencing still
    # finds the plate, but calibration fails -> ok=False with a clear warning (R2.5).
    empty = np.full((400, 600, 3), 110, np.uint8)
    plate = empty.copy()
    cv2.rectangle(plate, (150, 120), (450, 300), (238, 238, 238), thickness=cv2.FILLED)
    res = run_pipeline(empty, plate, marker_length_mm=40.0)
    assert not res.ok
    assert res.outline_px is not None  # pixel geometry still available
    assert any("fiducial" in w.lower() or "marker" in w.lower() for w in res.warnings)
