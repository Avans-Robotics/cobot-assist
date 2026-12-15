"""Tests for the two-shot workflow + sanity checks (Phase 1)."""

from __future__ import annotations

import numpy as np

from plate2dxf.capture import Camera, Frame, capture_two_shot, check_pair, estimate_shift_px
from plate2dxf.testing import make_scene


class _FakeCamera(Camera):
    """Returns preset frames in order."""

    def __init__(self, frames):
        self._frames = list(frames)
        self._i = 0

    def capture(self) -> Frame:
        f = self._frames[self._i]
        self._i += 1
        return f


def _scene_frames():
    scene = make_scene(plate_size_mm=(200, 120), seed=3)
    return Frame(scene.empty, source="synthetic"), Frame(scene.plate, source="synthetic")


def test_aligned_pair_passes_sanity():
    empty, plate = _scene_frames()
    report = check_pair(empty, plate)
    assert report.same_resolution
    assert not report.camera_moved, report.notes
    assert not report.lighting_changed, report.notes
    assert report.ok
    assert report.shift_px < 2.0


def test_camera_move_is_detected():
    empty, plate = _scene_frames()
    moved = Frame(np.roll(plate.image, 8, axis=1), source="synthetic")  # 8px x-shift
    report = check_pair(empty, moved)
    assert report.camera_moved
    assert report.shift_px > 2.0
    assert not report.ok
    assert any("moved" in n.lower() for n in report.notes)


def test_lighting_change_is_detected():
    empty, plate = _scene_frames()
    brighter = Frame(np.clip(plate.image.astype(np.float32) * 1.4, 0, 255).astype(np.uint8))
    report = check_pair(empty, brighter)
    assert report.lighting_changed
    assert report.brightness_delta > 12.0


def test_resolution_mismatch_flagged():
    empty, plate = _scene_frames()
    smaller = Frame(plate.image[:, :640], source="synthetic")
    report = check_pair(empty, smaller)
    assert not report.same_resolution
    assert not report.ok


def test_estimate_shift_identical_is_zero():
    _, plate = _scene_frames()
    _dx, _dy, mag = estimate_shift_px(plate.image, plate.image)
    assert mag < 0.5


def test_overexposed_frame_is_flagged():
    empty, plate = _scene_frames()
    blown = Frame(np.full_like(plate.image, 255), source="synthetic")
    report = check_pair(empty, blown)
    assert report.overexposed
    assert any("overexposed" in n.lower() for n in report.notes)


def test_underexposed_frame_is_flagged():
    empty, plate = _scene_frames()
    dark = Frame(np.zeros_like(plate.image), source="synthetic")
    report = check_pair(empty, dark)
    assert report.underexposed
    assert any("underexposed" in n.lower() for n in report.notes)


def test_well_exposed_pair_not_flagged():
    empty, plate = _scene_frames()
    report = check_pair(empty, plate)
    assert not report.overexposed
    assert not report.underexposed


def test_capture_two_shot_uses_prompts_and_camera():
    empty, plate = _scene_frames()
    prompts = []
    cam = _FakeCamera([empty, plate])
    result = capture_two_shot(cam, prompt=prompts.append)
    assert result.empty is empty and result.plate is plate
    assert len(prompts) == 2  # one before each capture
    assert result.sanity.ok
