"""Shared test fixtures/helpers for the app tests.

Sets Qt to the offscreen platform so the GUI tests run headless, and provides a
hardware-free :class:`FakeCamera` plus small image helpers.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # before any QApplication

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from plate2dxf.capture import Camera, Frame  # noqa: E402


class FakeCamera(Camera):
    """In-memory camera implementing the preview/lock/capture surface the GUI uses."""

    def __init__(self, frames: list[np.ndarray]):
        self._frames = frames
        self._i = 0
        self.lock_calls = 0
        self.preview_calls = 0
        self.started = False
        self.closed = False

    def start_preview(self) -> None:
        self.started = True

    def preview(self) -> Frame:
        self.preview_calls += 1
        return Frame(self._frames[0].copy(), source="fake")

    def lock(self) -> None:
        self.lock_calls += 1

    def capture(self) -> Frame:
        img = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return Frame(img.copy(), source="fake")

    def close(self) -> None:
        self.closed = True


def no_marker_pair() -> tuple[np.ndarray, np.ndarray]:
    """An empty/plate pair with NO ArUco markers — calibration fails, ok=False, but the
    diff still finds a plate region (the no-printer QA path)."""
    empty = np.full((240, 320, 3), 110, np.uint8)
    plate = empty.copy()
    cv2.rectangle(plate, (90, 70), (240, 180), (235, 235, 235), -1)
    return empty, plate


def sheets_on_plate_job(out_dir, perspective: float = 0.0) -> dict:
    """Synthetic stand-in for the first real multi-sheet test (Phase 6b): 3 of 6 sheets
    printed by ``make-markers --sheets 6`` (50 mm markers, DICT_4X4_50) lying on a
    560 x 300 mm plate with one hole. Writes empty.png, plate.png and boards.json into
    ``out_dir``; returns their paths and the ground truth in frame W (mm)."""
    from pathlib import Path

    from plate2dxf.calib import save_sheet_manifest
    from plate2dxf.calib.solver import sheet_to_plane
    from plate2dxf.cli.make_markers import sheet_set
    from plate2dxf.testing import make_scene, place_sheets, rectangle_outline

    sset = sheet_set(6, 50.0, 2, 30.0, "DICT_4X4_50")
    placements = {0: (3.0, 225.0, 140.0), 2: (-4.0, 560.0, 135.0), 4: (2.0, 390.0, 265.0)}
    world = place_sheets(sset, placements)
    hole = rectangle_outline(40, 30) + [640.0, 360.0]
    scene = make_scene(image_size=(1280, 720), mm_per_px=0.75, plate_size_mm=(560, 300),
                       plate_center_mm=(480, 270), holes_mm=[hole], marker_length_mm=50.0,
                       marker_corners_mm=world, markers_on_plate=True, perspective=perspective,
                       background_texture=12.0, noise_sigma=1.0, seed=3)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "empty.png"), scene.empty)
    cv2.imwrite(str(out / "plate.png"), scene.plate)

    def to_w(p):
        return sheet_to_plane((-np.radians(3.0), 0.0, 0.0),
                              np.asarray(p, float) - world[0].mean(axis=0))
    return {"empty": out / "empty.png", "plate": out / "plate.png",
            "boards": save_sheet_manifest(out / "boards.json", sset),
            "outline_w": to_w(scene.truth.outline_mm), "hole_w": to_w(hole)}


def area_centroid(polygon) -> np.ndarray:
    """Area centroid of a polygon (cv2.moments). Hole positions are compared with this,
    not the vertex mean, which an extra vertex (e.g. a corner stub) would pull."""
    m = cv2.moments(np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
