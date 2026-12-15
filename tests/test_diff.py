"""Tests for Phase 2 differencing, scored against synthetic ground truth.

Accuracy is measured as IoU between the predicted plate mask and the true mask
rasterised from ground-truth geometry, plus checks that holes are punched, shadows
are suppressed, and a second object raises the R2.6c warning.
"""

from __future__ import annotations

import cv2
import numpy as np

from plate2dxf.diff import plate_mask_from_pair
from plate2dxf.testing import make_scene, rectangle_outline


def true_mask(truth) -> np.ndarray:
    w, h = truth.image_size
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [truth.project(truth.outline_mm).astype(np.int32)], 255)
    for hole in truth.holes_mm:
        cv2.fillPoly(m, [truth.project(hole).astype(np.int32)], 0)
    return m


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = pred > 0, true > 0
    union = np.logical_or(p, t).sum()
    return float(np.logical_and(p, t).sum()) / float(union) if union else 1.0


def test_clean_rectangle_with_hole():
    hole = rectangle_outline(40, 40) + np.array([300.0, 150.0])
    scene = make_scene(plate_size_mm=(220, 160), plate_center_mm=(320, 180),
                       holes_mm=[hole], seed=1)
    res = plate_mask_from_pair(scene.empty, scene.plate)
    score = iou(res.mask, true_mask(scene.truth))
    assert score > 0.98, f"IoU {score:.4f}"
    # Hole is punched: centre of the hole is background (0) in the mask.
    cx, cy = scene.truth.project(hole.mean(axis=0, keepdims=True))[0].astype(int)
    assert res.mask[cy, cx] == 0
    assert res.confidence > 0.8


def test_shadow_suppression_helps():
    scene = make_scene(plate_size_mm=(200, 120),
                       shadow={"offset_mm": (20, 20), "strength": 0.5}, seed=2)
    truth = true_mask(scene.truth)
    on = iou(plate_mask_from_pair(scene.empty, scene.plate,
                                  shadow_suppression=True).mask, truth)
    off = iou(plate_mask_from_pair(scene.empty, scene.plate,
                                   shadow_suppression=False).mask, truth)
    assert on > 0.97, f"IoU(shadow on) {on:.4f}"
    assert on > off, f"suppression should help: on={on:.4f} off={off:.4f}"


def test_suppressed_shadow_does_not_tank_confidence():
    """A correctly-suppressed shadow is reported as a warning but must NOT drive a
    clean mask's confidence to zero (confidence reflects mask quality, not shadows)."""
    scene = make_scene(plate_size_mm=(200, 120),
                       shadow={"offset_mm": (20, 20), "strength": 0.5}, seed=2)
    res = plate_mask_from_pair(scene.empty, scene.plate)
    assert res.confidence > 0.8, f"confidence {res.confidence:.3f}"
    assert any("shadow" in w.lower() for w in res.warnings)


def test_lighting_change_tolerated():
    scene = make_scene(plate_size_mm=(200, 120), lighting_delta=0.08, seed=3)
    res = plate_mask_from_pair(scene.empty, scene.plate)
    assert iou(res.mask, true_mask(scene.truth)) > 0.97


def test_normalization_handles_large_global_lighting_shift():
    """A big global exposure/white-balance shift (e.g. D435 auto-exposure between shots)
    is recovered by photometric normalization (R2.3/R2.6b)."""
    scene = make_scene(plate_size_mm=(200, 120), lighting_delta=0.30, seed=7)
    truth = true_mask(scene.truth)
    on = iou(plate_mask_from_pair(scene.empty, scene.plate,
                                  normalize_illumination=True).mask, truth)
    off = iou(plate_mask_from_pair(scene.empty, scene.plate,
                                   normalize_illumination=False).mask, truth)
    assert on > 0.97, f"normalized IoU {on:.4f}"
    assert on > off + 0.5, f"normalization should help a lot: on={on:.4f} off={off:.4f}"


def test_noise_tolerated():
    scene = make_scene(plate_size_mm=(200, 120), noise_sigma=3.0, seed=4)
    res = plate_mask_from_pair(scene.empty, scene.plate)
    assert iou(res.mask, true_mask(scene.truth)) > 0.95


def test_hand_in_frame_warns():
    scene = make_scene(plate_size_mm=(160, 100), plate_center_mm=(420, 180), seed=5)
    plate = scene.plate.copy()
    # Simulate a hand/object: a large *coloured* (skin-toned) region far from the
    # plate + markers. Colour matters: a dark, low-chroma blob would correctly be
    # treated as shadow, whereas a hand carries chroma (R2.6c vs K6).
    cv2.rectangle(plate, (40, 480), (220, 670), (90, 140, 190), thickness=cv2.FILLED)
    res = plate_mask_from_pair(scene.empty, plate)
    assert any("hand" in wmsg.lower() or "object" in wmsg.lower() for wmsg in res.warnings), \
        res.warnings


def test_shape_mismatch_raises():
    scene = make_scene(seed=6)
    try:
        plate_mask_from_pair(scene.empty, scene.plate[:, :640])
    except ValueError:
        return
    raise AssertionError("expected ValueError on shape mismatch")


def test_large_plate_on_textured_background_is_not_a_shadow():
    """The photometric fit used every pixel, so a plate covering a third of the frame
    inflated the gain (1.6-1.75) on a textured background and ~135k off-plate pixels were
    suppressed as a 'large shadow' (93 of 150 sheets-on-plate scenes warned). It now fits
    on pixels that look unchanged."""
    hole = rectangle_outline(40, 30) + [640.0, 360.0]
    scene = make_scene(image_size=(1280, 720), mm_per_px=0.75, plate_size_mm=(560, 300),
                       plate_center_mm=(480, 270), holes_mm=[hole], marker_centers_mm={},
                       background_texture=12.0, noise_sigma=1.0, seed=2)
    res = plate_mask_from_pair(scene.empty, scene.plate)
    assert not any("shadow" in w for w in res.warnings), res.warnings
    plate = np.zeros(scene.plate.shape[:2], np.uint8)
    outline_px = scene.truth.project(scene.truth.outline_mm)
    cv2.fillPoly(plate, [np.round(outline_px).astype(np.int32)], 255)
    assert int(((res.debug["shadow"] > 0) & (plate == 0)).sum()) < 100
