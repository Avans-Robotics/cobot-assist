"""Two-shot acquisition workflow + sanity checks (Phase 1).

Implements the primary capture flow (R2.4): capture the empty work surface, then
the surface with the plate. Sanity checks guard the assumptions the differencing
stage relies on:
  * same resolution (trivially required),
  * the camera did not move between shots (R2.6a / R2.7) — estimated by global
    image translation via phase correlation, which is dominated by the static
    background and ignores the localised plate change,
  * lighting did not change substantially between shots (R2.6b) — compared on the
    border strips, which are background in both shots.

The "hand left in frame" / marker-moved checks (R2.6c, marker-based R2.6a) are
refined later once ArUco detection (Phase 3) and differencing (Phase 2) exist;
this module provides the hardware-independent geometric checks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .base import Camera
from .frame import Frame


@dataclass
class SanityReport:
    """Result of comparing the empty and with-plate frames."""

    same_resolution: bool
    camera_moved: bool
    lighting_changed: bool
    shift_px: float
    brightness_delta: float
    overexposed: bool = False
    underexposed: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.same_resolution and not self.camera_moved and not self.lighting_changed


@dataclass
class TwoShotResult:
    empty: Frame
    plate: Frame
    sanity: SanityReport


def _to_gray_f32(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def estimate_shift_px(empty: np.ndarray, plate: np.ndarray) -> tuple[float, float, float]:
    """Estimate global (dx, dy) pixel shift between two images via phase correlation.

    Returns (dx, dy, magnitude). A localised change (the plate appearing) leaves the
    static background dominant, so a rigid camera yields a near-zero magnitude.
    """
    a = _to_gray_f32(empty)
    b = _to_gray_f32(plate)
    if a.shape != b.shape:
        raise ValueError("images must be the same size to estimate shift")
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _response = cv2.phaseCorrelate(a, b, window)
    return float(dx), float(dy), float(np.hypot(dx, dy))


def _border_brightness(image: np.ndarray, frac: float = 0.08) -> float:
    """Mean grayscale brightness of the outer border strips (background regions)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bh = max(1, int(h * frac))
    bw = max(1, int(w * frac))
    strips = np.concatenate([
        gray[:bh, :].ravel(), gray[-bh:, :].ravel(),
        gray[:, :bw].ravel(), gray[:, -bw:].ravel(),
    ])
    return float(strips.mean())


def exposure_fractions(image: np.ndarray) -> tuple[float, float]:
    """Return (saturated_fraction, near-black_fraction) of an image — an exposure guard.

    Bright sun can blow out the frame even with auto-exposure (the scene exceeds the
    sensor's dynamic range); a clipped frame makes differencing useless (R2.6b).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float((gray >= 250).mean()), float((gray <= 5).mean())


def check_pair(
    empty: Frame,
    plate: Frame,
    *,
    move_thresh_px: float = 2.0,
    lighting_thresh: float = 12.0,
    clip_frac: float = 0.25,
) -> SanityReport:
    """Run the two-shot sanity checks and return a :class:`SanityReport`."""
    notes: list[str] = []

    same_resolution = empty.resolution == plate.resolution
    if not same_resolution:
        notes.append(
            f"Resolution mismatch: empty={empty.resolution} plate={plate.resolution}"
        )
        # Can't compare pixels meaningfully; report and bail on geometric checks.
        return SanityReport(
            same_resolution=False, camera_moved=True, lighting_changed=True,
            shift_px=float("nan"), brightness_delta=float("nan"), notes=notes,
        )

    _dx, _dy, shift = estimate_shift_px(empty.image, plate.image)
    camera_moved = shift > move_thresh_px
    if camera_moved:
        notes.append(
            f"Camera appears to have moved ~{shift:.1f}px between shots "
            f"(threshold {move_thresh_px}px). Re-capture with a rigid mount (R2.7)."
        )

    brightness_delta = abs(_border_brightness(plate.image) - _border_brightness(empty.image))
    lighting_changed = brightness_delta > lighting_thresh
    if lighting_changed:
        notes.append(
            f"Lighting changed ~{brightness_delta:.1f} grey levels on the static "
            f"border between shots (threshold {lighting_thresh}). Accuracy may drop (R2.6b)."
        )

    overexposed = underexposed = False
    for label, frame in (("Empty", empty), ("With-plate", plate)):
        sat, dark = exposure_fractions(frame.image)
        if sat > clip_frac:
            overexposed = True
            notes.append(
                f"{label} frame is overexposed ({sat * 100:.0f}% saturated) — shade the "
                f"surface or reduce light (direct sun?); detection will be unreliable."
            )
        if dark > clip_frac:
            underexposed = True
            notes.append(
                f"{label} frame is underexposed ({dark * 100:.0f}% near-black) — add light."
            )

    return SanityReport(
        same_resolution=same_resolution,
        camera_moved=camera_moved,
        lighting_changed=lighting_changed,
        shift_px=shift,
        brightness_delta=brightness_delta,
        overexposed=overexposed,
        underexposed=underexposed,
        notes=notes,
    )


def capture_two_shot(
    camera: Camera,
    *,
    prompt: Callable[[str], object] = input,
    move_thresh_px: float = 2.0,
    lighting_thresh: float = 12.0,
) -> TwoShotResult:
    """Interactive two-shot capture (R2.4).

    Prompts the operator to clear the surface, captures the empty frame, prompts to
    place the plate, captures the with-plate frame, then runs the sanity checks.
    ``prompt`` defaults to :func:`input`; pass a no-op for non-interactive use.
    """
    prompt("Clear the work surface, then press Enter to capture the EMPTY frame...")
    empty = camera.capture()
    prompt("Place the plate (keep the camera fixed), then press Enter to capture...")
    plate = camera.capture()
    sanity = check_pair(empty, plate, move_thresh_px=move_thresh_px,
                        lighting_thresh=lighting_thresh)
    return TwoShotResult(empty=empty, plate=plate, sanity=sanity)
