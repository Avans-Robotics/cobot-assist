"""Tests for Phase 4 contour extraction + simplification."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from plate2dxf.calib import Calibration
from plate2dxf.contour import extract_contours


def _rect_mask_with_hole():
    mask = np.zeros((400, 500), np.uint8)
    cv2.rectangle(mask, (100, 80), (400, 280), 255, thickness=cv2.FILLED)  # 300x200 px plate
    cv2.rectangle(mask, (220, 150), (300, 210), 0, thickness=cv2.FILLED)   # 80x60 px hole
    return mask


def _scale_calib(s: float) -> Calibration:
    H = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)
    return Calibration(image_to_mm=H, mm_to_image=np.linalg.inv(H), mm_per_px=s,
                       reference_id=0, residual_mm=0.0, detected_ids=[0],
                       marker_length_mm=40.0)


def test_extract_outline_and_hole_pixels():
    res = extract_contours(_rect_mask_with_hole(), calib=None)
    assert res.outline_px is not None
    assert len(res.holes_px) == 1
    # outer bbox ~ 300x200 px
    span = res.outline_px.max(axis=0) - res.outline_px.min(axis=0)
    assert np.allclose(span, [300, 200], atol=3)


def test_metric_conversion_and_simplification():
    res = extract_contours(_rect_mask_with_hole(), calib=_scale_calib(0.5),
                           simplify_mm=0.5)
    assert res.outline_mm is not None
    # 300x200 px @ 0.5 mm/px -> 150x100 mm
    span = res.outline_mm.max(axis=0) - res.outline_mm.min(axis=0)
    assert np.allclose(span, [150, 100], atol=1.0)
    # a rectangle simplifies to ~4 corners
    assert len(res.outline_mm) <= 6
    assert len(res.holes_mm) == 1
    hole_span = res.holes_mm[0].max(axis=0) - res.holes_mm[0].min(axis=0)
    assert np.allclose(hole_span, [40, 30], atol=1.0)  # 80x60 px @0.5


def test_no_contours_returns_empty():
    res = extract_contours(np.zeros((100, 100), np.uint8), calib=None)
    assert res.outline_mm is None and res.outline_px is None


def test_contours_follow_pixel_edges_not_centres():
    """findContours runs through boundary pixel centres; the plate edge is half a pixel
    further out, so the outline grows and holes shrink by 0.5 px (before: a 80 x 60 px
    hole came out 81 x 61 px, +3% area)."""
    mask = np.zeros((300, 400), np.uint8)
    mask[50:250, 50:350] = 255                         # 300 x 200 px plate
    mask[100:160, 150:230] = 0                          # 80 x 60 px hole
    c = extract_contours(mask, None)
    assert cv2.contourArea(c.outline_px.astype(np.float32)) == pytest.approx(60000, abs=1)
    assert cv2.contourArea(c.holes_px[0].astype(np.float32)) == pytest.approx(4800, abs=1)


def test_nicked_hole_edges_keep_four_true_corners():
    """1-px nicks along a hole's edges must not become vertices: the contour start is
    moved to a true corner and stub edges under 8 px are dropped (before: 1 in 300
    such holes kept an extra vertex, its corner 25 px off)."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        th = np.radians(rng.uniform(-8, 8))
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        hole = (np.array([[-40, -30], [40, -30], [40, 30], [-40, 30]], float) @ rot.T
                + rng.uniform([185, 125], [195, 135]))
        mask = np.zeros((300, 400), np.uint8)
        mask[50:250, 50:350] = 255
        cv2.fillPoly(mask, [np.round(hole * 16).astype(np.int32)], 0, shift=4)
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(edge[90:170, 130:250])
        for i in rng.choice(len(ys), 6, replace=False):
            mask[ys[i] + 90, xs[i] + 130] ^= 255
        holes = extract_contours(mask, None).holes_px
        h = max(holes, key=lambda q: cv2.contourArea(q.astype(np.float32)))
        assert len(h) == 4
        assert max(np.linalg.norm(hole - v, axis=1).min() for v in h) < 1.6



def test_stitched_seam_does_not_throw_a_hole_corner_far_away():
    """A hole from the stitched sweep demo (seed: its canvas mask) has small nicks where
    the poses meet; two nearly parallel fitted edge lines intersected 126 mm (250 px) away.
    Every corner must stay on the hole's bounding box."""
    mask = cv2.imread(str(Path(__file__).parent / "seeds" / "stitched_hole_seam.png"),
                      cv2.IMREAD_GRAYSCALE)
    holes = extract_contours(mask, None).holes_px
    assert len(holes) == 1
    assert np.all((holes[0] > 35) & (holes[0] < 165)), holes[0]
