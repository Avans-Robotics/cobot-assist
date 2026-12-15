"""Multi-sheet calibration (Phase 6b; R1.3, R3.5, R4.1).

Two kinds of ground truth:
  * ideal detections: marker corners projected through a known homography plus small
    noise (no rendering), which isolates the solver itself;
  * rendered synthetic scenes (``make_scene`` + ``place_sheets``), which include the
    ArUco detector's own corner errors.

Frame W (R3.5): origin at the reference marker centre, axes along the reference sheet.
"""

from __future__ import annotations

import json
import re

import cv2
import numpy as np
import pytest

from conftest import area_centroid, sheets_on_plate_job
from plate2dxf.calib import (
    Calibration,
    CalibrationError,
    SheetSet,
    calibrate_multisheet,
    detect_markers,
    load_board,
    save_sheet_manifest,
    solve_sheets,
)
from plate2dxf.calib.aruco import detect_markers_with_duplicates
from plate2dxf.calib.solver import sheet_to_plane
from plate2dxf.cli import run_pipeline as cli
from plate2dxf.cli.make_markers import board_layout, save_board_json, sheet_set
from plate2dxf.dxf import read_dxf
from plate2dxf.pipeline import _multisheet_checks, _multisheet_gates, run_pipeline
from plate2dxf.testing import make_scene, place_sheets, rectangle_outline
from test_pipeline_e2e import boundary_deviation


def _centred(sset: SheetSet, spec: dict[int, tuple[float, float, float]]):
    """{sheet: (theta_deg, cx, cy)} -> place_sheets placements with the sheet centred."""
    out = {}
    for b, (deg, cx, cy) in spec.items():
        centre = np.vstack(list(sset.sheets[b].values())).mean(axis=0)
        t = np.array([cx, cy]) - sheet_to_plane((np.radians(deg), 0.0, 0.0), centre[None])[0]
        out[b] = (deg, float(t[0]), float(t[1]))
    return out


def _to_frame(placements, world, ref_sheet: int, ref_marker: int):
    """World mm -> frame W of the given reference sheet/marker."""
    theta = np.radians(placements[ref_sheet][0])
    origin = world[ref_marker].mean(axis=0)
    return lambda p: sheet_to_plane((-theta, 0.0, 0.0), np.asarray(p, float) - origin)


def _expected_pose(placement, to_w, ref_theta_deg):
    deg, tx, ty = placement
    return np.array([np.radians(deg - ref_theta_deg), *to_w([[tx, ty]])[0]])


def _apply(h, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(-1, 2)


def _keystone(src_mm, k_left, k_right, size=(1280, 720)):
    """World-mm -> px homography mapping the mm rectangle ``src_mm`` to a keystoned view."""
    w, h = size
    dst = np.float32([[k_left * w, 0], [w - k_right * w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(np.float32(src_mm), dst).astype(np.float64)


def _ideal_detections(world, world_to_px, rng, noise_px, ids=None, size=(1280, 720)):
    det = {}
    for m, c in world.items():
        if ids is not None and m not in ids:
            continue
        p = _apply(world_to_px, c)
        if (p >= 5).all() and (p[:, 0] < size[0] - 5).all() and (p[:, 1] < size[1] - 5).all():
            det[m] = p + rng.normal(0.0, noise_px, p.shape)
    return det


SSET = sheet_set(4, 50.0, 2, 30.0, "DICT_4X4_50")          # 130 mm sheets, ids 0-15
SPEC = {0: (30.0, 95.0, 95.0), 1: (-30.0, 545.0, 95.0),
        2: (-15.0, 95.0, 265.0), 3: (20.0, 545.0, 265.0)}  # +-30 deg, around a plate
VIEW_MM = [[0, 0], [640, 0], [640, 360], [0, 360]]


# --------------------------------------------------------------------------- solver
@pytest.mark.parametrize("noise_px, pose_mm, map_mm", [(0.0, 1e-6, 1e-6), (0.05, 0.25, 0.3)])
def test_solver_recovers_rotated_sheet_placements_from_ideal_detections(noise_px, pose_mm,
                                                                         map_mm):
    """Exact without noise; with 0.05 px corner noise the single-view perspective (seen
    only through each sheet's foreshortening) leaves ~0.1 mm on sheet positions."""
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    det = _ideal_detections(world, world_to_px, np.random.default_rng(0), noise_px)
    assert len(det) == 16

    sol = solve_sheets([det], SSET)
    assert sol.reference_sheet == 0 and sol.reference_marker == 0
    assert sol.residual_rms_mm < max(noise_px, 1e-6) and sol.per_image_rms_mm[0] < 0.05
    assert sol.markers_used == [set(range(16))] and not sol.warnings

    to_w = _to_frame(placements, world, 0, 0)
    for b, placement in placements.items():
        d = sol.sheet_poses[b] - _expected_pose(placement, to_w, placements[0][0])
        assert abs(np.degrees(d[0])) < 0.02 and np.hypot(d[1], d[2]) < pose_mm, (b, d)
    # the mapping is correct across the whole view, and the origin is the ref centre
    grid = np.array([[x, y] for x in range(0, 641, 80) for y in range(0, 361, 60)], float)
    err = np.linalg.norm(_apply(sol.image_to_plane[0], _apply(world_to_px, grid))
                         - to_w(grid), axis=1)
    assert err.max() < map_mm, err.max()
    origin = _apply(sol.image_to_plane[0], _apply(world_to_px, world[0].mean(axis=0)))
    assert np.linalg.norm(origin) < max(noise_px, 1e-6)


def test_reference_sheet_can_be_chosen():
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    det = _ideal_detections(world, world_to_px, np.random.default_rng(1), 0.05)
    sol = solve_sheets([det], SSET, reference_sheet=2)
    assert sol.reference_sheet == 2 and sol.reference_marker == 8
    assert np.allclose(sol.sheet_poses[2][0], 0.0)
    origin = _apply(sol.image_to_plane[0], _apply(world_to_px, world[8].mean(axis=0)))
    assert np.linalg.norm(origin) < 0.02
    with pytest.raises(CalibrationError, match="Reference sheet 7"):
        solve_sheets([det], SSET, reference_sheet=7)


def test_solver_on_rendered_scene():
    """Rendered scene, sheets rotated up to +-30 deg: sub-0.2 mm rms, origin at the
    reference marker centre. Sheet poses carry the detector's corner bias on rotated
    markers (measured ~0.1-0.2 deg per marker), hence the looser pose tolerance."""
    sset = sheet_set(4, 40.0, 2, 30.0, "DICT_4X4_50")
    spec = {0: (30.0, 90.0, 90.0), 1: (-30.0, 550.0, 90.0),
            2: (-15.0, 90.0, 270.0), 3: (20.0, 550.0, 270.0)}
    placements = _centred(sset, spec)
    world = place_sheets(sset, placements)
    scene = make_scene(plate_size_mm=(200, 120), plate_center_mm=(320, 180),
                       marker_length_mm=40.0, marker_corners_mm=world, perspective=0.05)
    det = detect_markers(scene.plate)
    assert sorted(det) == list(range(16))

    sol = solve_sheets([det], sset)
    assert sol.residual_rms_mm < 0.2, sol.residual_rms_mm
    to_w = _to_frame(placements, world, 0, 0)
    origin = _apply(sol.image_to_plane[0], scene.truth.project(world[0].mean(axis=0)[None]))
    assert np.linalg.norm(origin) < 0.15, origin
    for b, placement in placements.items():
        d = sol.sheet_poses[b] - _expected_pose(placement, to_w, placements[0][0])
        assert abs(np.degrees(d[0])) < 0.2 and np.hypot(d[1], d[2]) < 1.5, (b, d)


def test_misdecoded_marker_barely_moves_the_solution():
    """Each of the 16 markers displaced by 10 px (~5 mm) in 8 directions (128 cases): the
    marker is dropped with a warning naming it and the plane mapping over the plate moves
    < 0.1 mm. Before the in-sheet consensus and the robust start, 10 of these cases (all
    on the reference sheet) dropped the good markers and kept the bad one (9 mm off)."""
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    det0 = _ideal_detections(world, world_to_px, np.random.default_rng(2), 0.05)
    clean = solve_sheets([det0], SSET)
    grid_px = _apply(world_to_px, [[x, y] for x in range(150, 491, 34) for y in range(80, 281, 25)])
    for marker in range(16):
        for deg in range(0, 360, 45):
            det = dict(det0)
            det[marker] = det0[marker] + 10.0 * np.array([np.cos(np.radians(deg)),
                                                          np.sin(np.radians(deg))])
            bad = solve_sheets([det], SSET)
            shift = np.linalg.norm(_apply(bad.image_to_plane[0], grid_px)
                                   - _apply(clean.image_to_plane[0], grid_px), axis=1)
            assert shift.max() < 0.1, (marker, deg, shift.max())
            assert bad.markers_used == [set(range(16)) - {marker}], (marker, deg)
            assert any(f"{marker} (image 0" in w for w in bad.warnings), bad.warnings


def test_unsafe_pruning_raises_instead_of_returning_a_polluted_fit():
    """View 1 sees only markers 4 and 5, both decoded a quarter turn off: dropping them
    would leave the view with no markers, so calibration fails loudly (it used to return
    a fit 56 mm off with no warning)."""
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    rng = np.random.default_rng(7)
    det0 = _ideal_detections(world, world_to_px, rng, 0.05, ids={0, 1, 2, 3, 4, 5})
    det1 = _ideal_detections(world, world_to_px, rng, 0.05, ids={4, 5})
    det1[4] = np.roll(det1[4], 1, axis=0)
    det1[5] = np.roll(det1[5], -1, axis=0)
    with pytest.raises(CalibrationError, match=r"Image 1: 2 of its 2 sheet markers"):
        solve_sheets([det0, det1], SSET)


def test_reference_sheet_seen_through_one_marker():
    """Reference sheet 0 visible through marker 0 only, 0.3 px noise, 20 seeds: the solve
    starts from a fully seen sheet, so no marker is dropped and the plate maps within a
    few mm; what remains is the frame axes resting on one marker, which is warned about.
    Before: 14 of 40 such solves were 40 to 93 mm off."""
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    to_w = _to_frame(placements, world, 0, 0)
    grid = np.array([[x, y] for x in range(190, 451, 26) for y in range(95, 266, 17)], float)
    ids = {0} | set(range(4, 16))
    for seed in range(20):
        det = _ideal_detections(world, world_to_px, np.random.default_rng(seed), 0.3, ids=ids)
        sol = solve_sheets([det], SSET)
        assert sol.markers_used == [ids], seed
        assert any("seen through one marker only" in w for w in sol.warnings)
        err = np.linalg.norm(_apply(sol.image_to_plane[0], _apply(world_to_px, grid))
                             - to_w(grid), axis=1)
        assert err.max() < 5.0, (seed, err.max())


def test_sheet_whose_markers_disagree_is_ignored_and_the_origin_moves():
    """Markers 2 and 3 come from a second print of sheet 0 lying elsewhere: no majority, so
    sheet 0 is ignored in that image and the frame origin moves to sheet 1, both warned."""
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    copy = place_sheets(SSET, _centred(SSET, {0: (0.0, 320.0, 180.0)}))
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    det = _ideal_detections(world, world_to_px, np.random.default_rng(8), 0.05)
    for m in (2, 3):
        det[m] = _apply(world_to_px, copy[m])
    sol = solve_sheets([det], SSET)
    assert sol.reference_sheet == 1 and sol.reference_marker == 4
    assert sol.markers_used == [set(range(4, 16))]
    assert any("Ignored sheet 0 in image 0" in w for w in sol.warnings)
    assert any("Frame origin is on sheet 1" in w for w in sol.warnings)


@pytest.mark.parametrize("corners", [np.full((4, 2), np.nan), np.full((4, 2), np.inf),
                                     np.zeros((3, 2))])
def test_malformed_corners_raise_calibration_error(corners):
    with pytest.raises(CalibrationError, match=r"Marker\(s\) \[5\]"):
        solve_sheets([{0: np.zeros((4, 2)), 5: corners}], SSET)


def test_unknown_ids_are_ignored_with_a_warning():
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    det = _ideal_detections(world, world_to_px, np.random.default_rng(3), 0.05)
    det[40] = det[0] + 300.0
    sol = solve_sheets([det], SSET)
    assert sol.residual_rms_mm < 0.05
    assert sol.markers_used == [set(range(16))]
    assert len(sol.warnings) == 1 and "[40]" in sol.warnings[0]


def test_image_without_shared_sheet_raises_naming_it():
    placements = _centred(SSET, SPEC)
    world = place_sheets(SSET, placements)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    rng = np.random.default_rng(4)
    det0 = _ideal_detections(world, world_to_px, rng, 0.05, ids={0, 1, 2, 3})
    det1 = _ideal_detections(world, world_to_px, rng, 0.05, ids={4, 5, 6, 7})
    with pytest.raises(CalibrationError, match=r"Image\(s\) \[1\]"):
        solve_sheets([det0, det1], SSET)
    with pytest.raises(CalibrationError, match="No marker of the sheet manifest"):
        solve_sheets([{}], SSET)


def _check_multi_image(sset, placements, world, dets, world_to_px, tol_mm):
    sol = solve_sheets(dets, sset)
    ref_marker = min(sset.sheets[sol.reference_sheet])
    to_w = _to_frame(placements, world, sol.reference_sheet, ref_marker)
    for b, placement in placements.items():
        d = sol.sheet_poses[b] - _expected_pose(placement, to_w,
                                                placements[sol.reference_sheet][0])
        assert abs(np.degrees(d[0])) < 0.05 and np.hypot(d[1], d[2]) < tol_mm, (b, d)
    grid = np.array([[x, y] for x in np.linspace(0, 1280, 9) for y in np.linspace(0, 720, 5)])
    for h_true, h_est in zip(world_to_px, sol.image_to_plane, strict=True):
        world_pts = _apply(np.linalg.inv(h_true), grid)
        err = np.linalg.norm(_apply(h_est, grid) - to_w(world_pts), axis=1)
        assert err.max() < 2 * tol_mm, err.max()
    return sol


def test_multi_image_chain_of_shared_sheets():
    """Three views of one plane under different homographies, chained by shared sheets
    (view 0: sheets 0+1, view 1: 1+2, view 2: 2+3), as a 6c sweep calibration uses."""
    spec = {0: (5.0, 100.0, 120.0), 1: (-10.0, 400.0, 130.0),
            2: (15.0, 700.0, 110.0), 3: (0.0, 1000.0, 125.0)}
    placements = _centred(SSET, spec)
    world = place_sheets(SSET, placements)
    rng = np.random.default_rng(5)
    views, dets = [], []
    for k, (x0, kl, kr) in enumerate([(0, 0.08, 0.02), (300, 0.0, 0.10), (600, 0.05, 0.05)]):
        h = _keystone([[x0, -40], [x0 + 500, -40], [x0 + 500, 290], [x0, 290]], kl, kr)
        views.append(h)
        dets.append(_ideal_detections(world, h, rng, 0.1,
                                      ids=set(SSET.sheets[k]) | set(SSET.sheets[k + 1])))
    sol = _check_multi_image(SSET, placements, world, dets, views, tol_mm=0.15)
    assert [len(m) for m in sol.markers_used] == [8, 8, 8]


def _sweep_16x10(noise_px=0.1):
    """A 4x4 grid of keystoned views over 1.5 x 0.7 m with 10 sheets (the 6c size)."""
    sset = sheet_set(10, 50.0, 2, 30.0, "DICT_4X4_50")
    rng = np.random.default_rng(6)
    spec = {b: (float(rng.uniform(-10, 10)), 150.0 + 300 * (b % 5) + rng.uniform(-15, 15),
                250.0 + 200 * (b // 5) + rng.uniform(-15, 15)) for b in range(10)}
    placements = _centred(sset, spec)
    world = place_sheets(sset, placements)
    views, dets = [], []
    for i in range(4):
        for j in range(4):
            x0, y0 = 300 * j, 83 * i
            h = _keystone([[x0, y0], [x0 + 600, y0], [x0 + 600, y0 + 450], [x0, y0 + 450]],
                          *rng.uniform(0, 0.08, 2))
            views.append(h)
            dets.append(_ideal_detections(world, h, rng, noise_px))
    return sset, placements, world, views, dets


def _view_errors(sol, sset, placements, world, views):
    """Worst full-image mapping error (mm) per view, in the solution's frame W."""
    to_w = _to_frame(placements, world, sol.reference_sheet, min(sset.sheets[sol.reference_sheet]))
    grid = np.array([[x, y] for x in np.linspace(0, 1280, 9) for y in np.linspace(0, 720, 5)])
    return np.array([np.linalg.norm(_apply(h_est, grid) - to_w(_apply(np.linalg.inv(h), grid)),
                                    axis=1).max()
                     for h, h_est in zip(views, sol.image_to_plane, strict=True)])


def test_sixteen_views_ten_sheets():
    sset, placements, world, views, dets = _sweep_16x10()
    sol = _check_multi_image(sset, placements, world, dets, views, tol_mm=0.3)
    assert len(sol.sheet_poses) == 10 and sol.residual_rms_mm < 0.1


@pytest.mark.parametrize("partial", [False, True])
def test_multi_view_outlier_is_dropped(partial):
    """One marker displaced by 10 px in one of 16 views, on a sheet that view sees fully
    (in-sheet consensus) or through at most 2 markers (dropped after the joint fit): every
    view's full-image mapping stays at the clean level. Before, single outliers like this
    left views 22 to 112 mm off with a clean-looking residual."""
    sset, placements, world, views, dets = _sweep_16x10()

    def sheet_count(det, m):
        return sum(1 for x in det if x // 4 == m // 4)

    k, m = next((k, m) for k, det in enumerate(dets) for m in sorted(det)
                if (sheet_count(det, m) <= 2 if partial else sheet_count(det, m) == 4))
    clean = _view_errors(solve_sheets(dets, sset), sset, placements, world, views)
    bad_dets = [dict(d) for d in dets]
    bad_dets[k][m] = dets[k][m] + [10.0, 4.0]
    sol = solve_sheets(bad_dets, sset)
    errors = _view_errors(sol, sset, placements, world, views)
    assert errors.max() < clean.max() + 0.05, (errors.max(), clean.max())
    assert sol.markers_used[k] == set(dets[k]) - {m}
    assert any(f"{m} (image {k}," in w for w in sol.warnings), sol.warnings


# ------------------------------------------------------------- single-image wrapper
# 50 mm markers as printed by `plate2dxf-make-markers --sheets`; smaller rotations than
# SPEC so the larger sheets stay clear of each other and the image border.
SPEC50 = {0: (8.0, 100.0, 95.0), 1: (-12.0, 540.0, 95.0),
          2: (15.0, 100.0, 265.0), 3: (-6.0, 540.0, 265.0)}


def _rendered(sheets=(0, 1, 2, 3), perspective=0.1, **kw):
    placements = _centred(SSET, {b: SPEC50[b] for b in sheets})
    world = place_sheets(SSET, placements)
    scene = make_scene(plate_size_mm=(200, 120), plate_center_mm=(320, 180),
                       marker_length_mm=50.0, marker_corners_mm=world,
                       perspective=perspective, **kw)
    return scene, placements, world


def test_calibrate_multisheet_fills_a_regular_calibration():
    scene, _placements, world = _rendered()
    calib = calibrate_multisheet(scene.plate, SSET)
    assert calib.reference_id == 0 and calib.n_sheets == 4 and calib.n_markers_used == 16
    assert calib.detected_ids == list(range(16)) and set(calib.detected_corners) == set(range(16))
    assert calib.marker_length_mm == 50.0 and calib.residual_mm < 0.3
    assert np.allclose(calib.image_to_mm @ calib.mm_to_image, np.eye(3), atol=1e-9)
    # nominal scale at the reference marker: 50 mm over its projected edge length
    ref_px = scene.truth.project(world[0])
    edge = np.linalg.norm(ref_px - np.roll(ref_px, -1, axis=0), axis=1).mean()
    assert calib.mm_per_px == pytest.approx(50.0 / edge, rel=0.01)
    assert not any("one sheet" in w for w in calib.warnings)


def test_calibrate_multisheet_warns_with_a_single_sheet():
    scene, _placements, _world = _rendered(sheets=(1,))
    calib = calibrate_multisheet(scene.plate, SSET)
    assert calib.n_sheets == 1 and calib.reference_id == 4
    assert any("one sheet only" in w for w in calib.warnings)


def test_calibrate_multisheet_without_manifest_markers_raises():
    scene = make_scene(marker_centers_mm={40: (60.0, 60.0)}, marker_length_mm=40.0)
    with pytest.raises(CalibrationError, match="sheet manifest"):
        calibrate_multisheet(scene.plate, SSET)


def _scaled_sheet(world, sheet, scale):
    """Corners of ``world`` with one sheet printed at ``scale`` (about the sheet centre)."""
    ids = sorted(SSET.sheets[sheet])
    centre = np.vstack([world[m] for m in ids]).mean(axis=0)
    return {m: (c - centre) * scale + centre if m in ids else c for m, c in world.items()}


def test_sheet_scale_diagnostic_finds_the_misprinted_sheet():
    """Sheet 1 printed at 97%: it bends the rigid joint fit (good sheets then look 1% off),
    so it is set aside, the rest re-solved, and it is measured against the clean result."""
    placements = _centred(SSET, SPEC)
    world = _scaled_sheet(place_sheets(SSET, placements), 1, 0.97)
    world_to_px = _keystone(VIEW_MM, 0.10, 0.06)
    det = _ideal_detections(world, world_to_px, np.random.default_rng(9), 0.05)
    sol = solve_sheets([det], SSET)
    assert sol.sheet_scale[1] == pytest.approx(0.97, abs=0.002)
    assert all(abs(sol.sheet_scale[b] - 1.0) < 0.002 for b in (0, 2, 3)), sol.sheet_scale
    assert 1 not in sol.sheet_poses and sol.residual_rms_mm < 0.05


def test_duplicate_ids_are_dropped_with_a_warning():
    """Sheet 0 printed twice with both copies in view: ids 0-3 are ambiguous, every copy is
    ignored and the frame moves to sheet 1 (the detector used to keep the last copy
    silently, moving the origin by 213 mm in the validator's repro)."""
    placements = _centred(SSET, {b: SPEC50[b] for b in (0, 1, 3)})
    first = place_sheets(SSET, placements)
    second = place_sheets(SSET, _centred(SSET, {0: SPEC50[2]}))
    kw = dict(plate_size_mm=(200, 120), plate_center_mm=(320, 180), marker_length_mm=50.0,
              perspective=0.1)
    a = make_scene(marker_corners_mm=first, **kw)
    b = make_scene(marker_corners_mm=second, **kw)
    image = a.plate.copy()
    for c in second.values():                      # paste the second print into view
        quad = b.truth.project(c)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, ((quad - quad.mean(0)) * 1.5 + quad.mean(0)).astype(np.int32), 255)
        image[mask > 0] = b.plate[mask > 0]

    detected, duplicates = detect_markers_with_duplicates(image)
    assert duplicates == [0, 1, 2, 3] and not set(detected) & {0, 1, 2, 3}
    assert detect_markers(image).keys() == detected.keys()
    calib = calibrate_multisheet(image, SSET)
    assert calib.reference_id == 4 and calib.n_sheets == 2
    assert "[0, 1, 2, 3] seen more than once" in calib.warnings[0]


# ------------------------------------------------------------------------ pipeline
def _misprint_scene(sheet, scale):
    world = _scaled_sheet(place_sheets(SSET, _centred(SSET, SPEC50)), sheet, scale)
    return make_scene(plate_size_mm=(260, 170), plate_center_mm=(320, 180),
                      marker_length_mm=50.0, marker_corners_mm=world, perspective=0.15)


@pytest.mark.parametrize("sheet", [1, 0])
def test_sheet_printed_at_97_percent_rejects_the_geometry(sheet):
    """A 'fit to page' print used to pass (ok=True, 2.2-6 mm off). Now the misprinted sheet
    (also the reference sheet) is named with its measured size and the result rejected."""
    scene = _misprint_scene(sheet, 0.97)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=50.0, sheet_set=SSET)
    assert not res.ok
    named = [w for w in res.warnings if "of its nominal size" in w]
    assert len(named) == 1 and named[0].startswith(f"Sheet {sheet} measures"), named
    assert 96.6 < float(re.search(r"measures ([\d.]+)%", named[0]).group(1)) < 97.4


def test_sheets_printed_at_100_percent_pass_the_misprint_check():
    scene = _misprint_scene(1, 1.0)
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=50.0, sheet_set=SSET)
    assert res.ok, res.warnings
    assert all(abs(s - 1.0) < 0.005 for s in res.calibration.sheet_scale.values())


def test_multisheet_residual_gates_never_sit_under_a_pixel_and_a_half():
    """At 1.25 mm/px (40 px markers) a fixed 1.0 mm reject gate was 0.8 px and rejected
    11 of 300 clean scenes; it is now max(1.0 mm, 1.5 px), the warning max(0.5 mm, 0.75 px)."""
    calib = Calibration(image_to_mm=np.eye(3), mm_to_image=np.eye(3), mm_per_px=0.5,
                        reference_id=0, residual_mm=0.2, detected_ids=list(range(8)),
                        marker_length_mm=50.0, n_markers_used=8)
    assert _multisheet_gates(calib, 1.0) == (0.5, 1.0)
    calib.mm_per_px = 1.25
    assert _multisheet_gates(calib, 1.0) == pytest.approx((0.9375, 1.875))
    calib.residual_mm = 1.2
    notes, ok = _multisheet_checks(calib, SSET, 1.0)
    assert ok and len(notes) == 1 and "above 0.94mm" in notes[0]


def test_multisheet_gate_thresholds():
    calib = Calibration(image_to_mm=np.eye(3), mm_to_image=np.eye(3), mm_per_px=0.5,
                        reference_id=0, residual_mm=0.7, detected_ids=list(range(8)) + [40],
                        marker_length_mm=50.0, n_markers_used=8)
    notes, ok = _multisheet_checks(calib, SSET, 1.0)      # raised residual: warn only
    assert ok and len(notes) == 1 and "0.70mm is above 0.50mm" in notes[0]
    calib.residual_mm, calib.n_markers_used = 0.2, 3      # most markers dropped: reject
    notes, ok = _multisheet_checks(calib, SSET, 1.0)
    assert not ok and notes == ["Only 3 of 8 detected sheet markers fit the calibration; "
                                "geometry rejected."]
    calib.n_markers_used, calib.misprint = 8, "Sheet 2 measures 100.7% of its nominal size."
    notes, ok = _multisheet_checks(calib, SSET, 1.0)
    assert not ok and notes == ["Sheet 2 measures 100.7% of its nominal size. Geometry rejected."]


# known-limitations #1: perspective 0.15, a hole 15 mm from the plate's far corner.
LIM1_PLACEMENTS = {0: (8.0, 30.0, 25.0), 1: (-12.0, 480.0, 45.0),
                   2: (15.0, 50.0, 185.0), 3: (-6.0, 480.0, 205.0)}
LIM1_HOLE = rectangle_outline(30, 30) + [420.0, 235.0]


def _lim1_errors(sheets, *, use_manifest=True):
    """(hole centroid error, outline max deviation) in mm, plus the pipeline result."""
    world = place_sheets(SSET, {b: LIM1_PLACEMENTS[b] for b in sheets})
    scene = make_scene(plate_size_mm=(260, 170), plate_center_mm=(320, 180),
                       holes_mm=[LIM1_HOLE], marker_length_mm=50.0, marker_corners_mm=world,
                       perspective=0.15)
    kw = {"sheet_set": SSET} if use_manifest else {}
    res = run_pipeline(scene.empty, scene.plate, marker_length_mm=50.0, **kw)
    to_w = _to_frame(LIM1_PLACEMENTS, world, 0, res.calibration.reference_id)
    assert len(res.holes_mm) == 1, res.warnings
    hole_err = float(np.linalg.norm(area_centroid(res.holes_mm[0])
                                    - area_centroid(to_w(LIM1_HOLE))))
    outline_err, _ = boundary_deviation(res.outline_mm, to_w(scene.truth.outline_mm))
    return hole_err, outline_err, res


def test_known_limitation_1_mitigated_by_sheets_spanning_the_plate():
    """Measured on this scene (hole / outline max, mm): single marker 6.53 / 6.40, one sheet
    in the corner 2.80 / 3.80 (the documented ~2.76 mm case), 3 sheets 0.37 / 0.81,
    4 sheets 0.35 / 0.78. Over 20 varied scenes the 3-4 sheet hole error reaches about
    1 mm (docs/known-limitations.md #1), so only what holds reliably is asserted:
    multi-sheet is far better than one marker, and the outline is within R4.1 here."""
    marker_hole, marker_outline, marker_res = _lim1_errors((0, 1, 2, 3), use_manifest=False)
    sheet_hole, sheet_outline, sheet_res = _lim1_errors((0,))
    assert marker_res.calibration.n_markers_used == 1
    assert any("one sheet only" in w for w in sheet_res.warnings)
    assert sheet_hole > 1.0 and sheet_outline > 1.0       # the limitation, reproduced

    for sheets in ((0, 1, 3), (0, 1, 2, 3)):
        hole, outline, res = _lim1_errors(sheets)
        assert res.ok, res.warnings
        assert res.calibration.n_sheets == len(sheets)
        assert outline <= 1.0, (sheets, outline)
        assert hole < marker_hole / 3 and outline < marker_outline / 3


# --------------------------------------------------------------------- CLI / loader
def test_load_board_detects_both_formats(tmp_path):
    manifest = load_board(save_sheet_manifest(tmp_path / "boards.json", SSET))
    assert isinstance(manifest, SheetSet) and sorted(manifest.sheets) == [0, 1, 2, 3]
    assert np.allclose(manifest.sheets[1][5], SSET.sheets[1][5])
    layout = load_board(save_board_json(tmp_path / "board.json",
                                        board_layout([0, 1], 40.0, 2, 30.0)))
    assert isinstance(layout, dict) and sorted(layout) == [0, 1]


def test_cli_board_accepts_a_sheet_manifest(tmp_path, capsys):
    """plate2dxf-run --board boards.json: the manifest overrides --dict/--marker-mm and
    the DXF lands in frame W within R4.1 (sheets lying on the plate, as on the D435)."""
    job = sheets_on_plate_job(tmp_path)
    out = tmp_path / "plate.dxf"
    rc = cli.main(["--source", "file", "--empty", str(job["empty"]),
                   "--plate", str(job["plate"]), "--board", str(job["boards"]),
                   "--marker-mm", "40", "--dict", "DICT_5X5_50", "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "is a sheet manifest (6 sheets, DICT_4X4_50, 50 mm markers)" in text
    assert "sheets       : 3" in text
    outlines, holes = read_dxf(out)
    assert len(outlines) == 1 and len(holes) == 1
    assert boundary_deviation(outlines[0], job["outline_w"])[0] < 1.0
    assert np.linalg.norm(area_centroid(holes[0]) - area_centroid(job["hole_w"])) < 0.5


@pytest.mark.parametrize("content, message", [
    ({"marker_mm": 50, "sheets": {}}, "missing dictionary"),
    ({"dictionary": "DICT_4X4_50", "marker_mm": 50, "sheets": {}}, "lists no sheets"),
    ({"dictionary": "DICT_4X4_50", "marker_mm": 50, "sheets": {"0": {"ids": [0]}}},
     "sheet 0 needs a layout"),
    ([1, 2], "expected a JSON object"),
    ({"dictionary": "DICT_NOPE", "marker_mm": 50, "sheets": {"0": {"layout": {}}}},
     "unknown ArUco dictionary 'DICT_NOPE'"),
    ({"dictionary": "DICT_4X4_50", "marker_mm": -50, "sheets": {"0": {"layout": {}}}},
     "marker_mm must be a positive number"),
    ({"dictionary": "DICT_4X4_50", "marker_mm": "x", "sheets": {"0": {"layout": {}}}},
     "marker_mm must be a positive number"),
])
def test_malformed_board_file_gives_a_clear_error(tmp_path, content, message):
    path = tmp_path / "boards.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message):
        load_board(path)


@pytest.mark.parametrize("content, message", [
    ({"marker_mm": 50, "sheets": {}}, "missing dictionary"),
    ({"dictionary": "DICT_NOPE", "marker_mm": 50, "sheets": {"0": {"layout": {}}}},
     "unknown ArUco dictionary"),
    ({"dictionary": "DICT_4X4_50", "marker_mm": 0, "sheets": {"0": {"layout": {}}}},
     "marker_mm must be a positive number"),
])
def test_cli_reports_a_malformed_manifest_without_a_traceback(tmp_path, capsys, content, message):
    image = tmp_path / "x.png"
    cv2.imwrite(str(image), np.zeros((20, 20, 3), np.uint8))
    bad = tmp_path / "boards.json"
    bad.write_text(json.dumps(content))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--source", "file", "--empty", str(image), "--plate", str(image),
                  "--board", str(bad), "--out", str(tmp_path / "p.dxf")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--board:" in err and message in err and "Traceback" not in err


# ------------------------------------------------- scale-independence (validator round 2)
REAL6 = sheet_set(6, 50.0, 2, 30.0, "DICT_4X4_50")   # as printed: make-markers --sheets 6


def _clean_view(seed, mm_per_px, n_sheets, perspective, misprint=None):
    """Sheets of the printed set lying apart in a 1280x720 view (no plate in the way)."""
    rng = np.random.default_rng(seed)
    w, h = 1280 * mm_per_px, 720 * mm_per_px
    ids = sorted(rng.choice(6, n_sheets, replace=False).tolist())
    centres = []
    while len(centres) < n_sheets:
        c = rng.uniform([100, 100], [w - 100, h - 100])
        if all(np.linalg.norm(c - o) > 200 for o in centres):
            centres.append(c)
    spec = {b: (float(rng.uniform(-180, 180)), *c) for b, c in zip(ids, centres, strict=True)}
    world = place_sheets(REAL6, _centred(REAL6, spec))
    if misprint is not None:
        sheet, scale = misprint
        ids_m = sorted(REAL6.sheets[sheet])
        centre = np.vstack([world[m] for m in ids_m]).mean(axis=0)
        world.update({m: (world[m] - centre) * scale + centre for m in ids_m})
    return make_scene(image_size=(1280, 720), mm_per_px=mm_per_px, plate_size_mm=(30, 30),
                      plate_center_mm=(w / 2, h / 2), marker_length_mm=50.0,
                      marker_corners_mm=world, perspective=perspective), ids


@pytest.mark.parametrize("mm_per_px", [1.0, 1.25])
def test_clean_small_markers_are_not_rejected(mm_per_px):
    """At 1.0-1.25 mm/px (6c on a UR10e) a fixed 1 mm in-sheet threshold split 3-21% of
    clean sheets and 2 mm post-fit drops hit good markers; both are now in pixels and the
    fit starts with plain least squares (clean tables: docs/known-limitations.md #1)."""
    for seed in range(6):
        scene, ids = _clean_view(seed, mm_per_px, 4, perspective=0.2)
        calib = calibrate_multisheet(scene.plate, REAL6)
        assert calib.n_sheets == 4 and not calib.misprint, (seed, calib.warnings)
        assert not any("Ignored" in w for w in calib.warnings), (seed, calib.warnings)


def test_five_pixel_outlier_is_flagged_at_075_mm_per_px():
    scene, ids = _clean_view(1, 0.75, 3, perspective=0.1)
    det0 = detect_markers(scene.plate)
    m = min(REAL6.sheets[ids[0]])
    for deg in range(0, 360, 45):
        det = dict(det0)
        det[m] = det0[m] + 5.0 * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        sol = solve_sheets([det], REAL6)
        assert m not in sol.markers_used[0], deg
        assert any(f"{m} (image 0," in w for w in sol.warnings), sol.warnings


def test_misprint_never_blames_the_wrong_sheet():
    """3 sheets, one at 97%: one view can make another sheet look off instead (it used to
    say "Sheet 5 measures 102.6%: reprint it"). A sheet is named only when leaving it out
    clearly fits best; otherwise the disagreeing sheets are listed."""
    for seed in range(6):
        scene, ids = _clean_view(seed, 0.75, 3, perspective=0.1)
        bad = ids[seed % 3]
        scene, _ = _clean_view(seed, 0.75, 3, perspective=0.1, misprint=(bad, 0.97))
        calib = calibrate_multisheet(scene.plate, REAL6)
        named = re.match(r"Sheet (\d+) measures", calib.misprint)
        if named:
            assert int(named.group(1)) == bad, (seed, calib.misprint)
        elif calib.misprint:
            assert f"sheet {bad} " in calib.misprint, (seed, calib.misprint)


@pytest.mark.parametrize("n_sheets, warned", [(2, True), (3, True), (4, False)])
def test_views_with_few_sheets_warn_that_a_misprint_may_go_undetected(n_sheets, warned):
    """Single view: with fewer than 4 sheets (3 spread sheets still miss a 97% print in
    13 of 40 views) the operator is told to check the 100 mm line on each page."""
    scene, ids = _clean_view(0, 0.75, n_sheets, perspective=0.1, misprint=None)
    calib = calibrate_multisheet(scene.plate, REAL6)
    assert calib.n_sheets == n_sheets
    assert any("may go undetected from this view" in w for w in calib.warnings) == warned
