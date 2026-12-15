"""End-to-end pipeline: two-shot pair → metric plate geometry → DXF (Phase 4).

Composes the proven stages — differencing (Phase 2), ArUco calibration (Phase 3),
contour extraction (Phase 4) — into a single call that returns the outline + holes in
millimetres plus all warnings/confidence, and can export the DXF. Degrades gracefully:
if no fiducials are found it still returns the pixel-space mask/contours and flags that
metric output is unavailable (R2.5 fallback territory).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .calib import (
    Calibration,
    CalibrationError,
    SheetSet,
    calibrate_from_image,
    calibrate_multisheet,
)
from .capture.frame import Frame
from .capture.two_shot import check_pair
from .contour import extract_contours
from .diff import plate_mask_from_pair
from .dxf import write_dxf
from .step import DEFAULT_THICKNESS_MM, write_step

MULTISHEET_WARN_MM = 0.5   # multi-sheet residual above this is flagged (lens distortion is
MULTISHEET_WARN_PX = 0.75  # not corrected yet, so only the reject gate rejects) ...
MULTISHEET_REJECT_PX = 1.5  # ... and both gates never sit under these many pixels


@dataclass
class PipelineResult:
    ok: bool                                   # metric geometry available (DXF-ready)
    mask: np.ndarray
    confidence: float
    calibration: Calibration | None
    outline_mm: np.ndarray | None
    holes_mm: list[np.ndarray] = field(default_factory=list)
    outline_px: np.ndarray | None = None
    holes_px: list[np.ndarray] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    debug: dict = field(default_factory=dict)   # intermediate diff stages (QA)
    edge_residual_px: float = 0.0               # max straight-edge fit residual (straightness)

    def export_dxf(self, path: str | Path) -> Path:
        if not self.ok or self.outline_mm is None:
            raise RuntimeError("No metric geometry to export (calibration failed?).")
        return write_dxf(path, self.outline_mm, self.holes_mm)

    def export_step(self, path: str | Path, thickness_mm: float = DEFAULT_THICKNESS_MM) -> Path:
        if not self.ok or self.outline_mm is None:
            raise RuntimeError("No metric geometry to export (calibration failed?).")
        return write_step(path, self.outline_mm, self.holes_mm, thickness_mm=thickness_mm)


def _fill_marker_footprints(mask: np.ndarray, corners_by_id: dict[int, np.ndarray]) -> np.ndarray:
    """Stamp detected ArUco quads that lie ON the plate into the mask as solid plate.

    Markers placed on the plate (the operator's workflow) are black-and-white: their
    black modules read as a low-chroma luminance drop and get removed by shadow
    suppression, carving the marker out of the plate (or turning it into a spurious
    hole). Because the marker is a *detected fiducial known to lie on the plate*, we
    fill its footprint back in. Markers OFF the plate (centre outside the plate's outer
    contour) are left untouched, so the markers-on-the-surface workflow is unaffected.
    """
    if not corners_by_id:
        return mask
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    outer = max(contours, key=cv2.contourArea)
    out = mask.copy()
    for corners in corners_by_id.values():
        quad = np.asarray(corners, dtype=np.float32)
        centre = quad.mean(axis=0)
        if cv2.pointPolygonTest(outer, (float(centre[0]), float(centre[1])), False) < 0:
            continue
        # expand about the centre to also cover the marker's white quiet zone / AA edge
        expanded = centre + (quad - centre) * 1.4
        cv2.fillConvexPoly(out, expanded.astype(np.int32), 255)
    return out


def _drop_marker_shadow_warning(warnings: list[str], shadow_mask: np.ndarray | None,
                                corners_by_id: dict[int, np.ndarray]) -> list[str]:
    """Drop the diff's "large shadow suppressed" warning when that suppressed region is
    essentially the (black, low-chroma) markers — they are fiducials on the plate, not a
    cast shadow. A genuine cast shadow (little overlap with the markers) is kept."""
    if shadow_mask is None or not corners_by_id:
        return warnings
    shadow = shadow_mask > 0
    total = int(shadow.sum())
    if total == 0:
        return warnings
    marker_mask = np.zeros(shadow.shape, np.uint8)
    for corners in corners_by_id.values():
        quad = np.asarray(corners, dtype=np.float32)
        centre = quad.mean(axis=0)
        cv2.fillConvexPoly(marker_mask, (centre + (quad - centre) * 1.6).astype(np.int32), 255)
    if np.logical_and(shadow, marker_mask > 0).sum() >= 0.6 * total:
        return [w for w in warnings if "shadow was detected and suppressed" not in w]
    return warnings


def _multisheet_gates(calib: Calibration, max_residual_mm: float) -> tuple[float, float]:
    """(warn, reject) residual levels in mm for multi-sheet calibration: the usual mm
    levels, but never under 0.75 / 1.5 px at the reference marker. With 40 px markers
    (1.25 mm/px) the fixed 1.0 mm gate was under 1 px and rejected 11 of 300 clean
    scenes."""
    return (max(MULTISHEET_WARN_MM, MULTISHEET_WARN_PX * calib.mm_per_px),
            max(max_residual_mm, MULTISHEET_REJECT_PX * calib.mm_per_px))


def _multisheet_checks(calib: Calibration, sheet_set: SheetSet,
                       max_residual_mm: float) -> tuple[list[str], bool]:
    """Quality gate for multi-sheet calibration (Phase 6b, R4.1): misprinted sheets and
    too many dropped markers reject the geometry; a raised residual only warns."""
    notes, ok = [], True
    warn_mm, reject_mm = _multisheet_gates(calib, max_residual_mm)
    if warn_mm < calib.residual_mm <= reject_mm:
        notes.append(
            f"Multi-sheet calibration residual {calib.residual_mm:.2f}mm is above "
            f"{warn_mm:.2f}mm: check that the sheets lie flat and are printed at "
            "100% (lens distortion is not corrected yet).")
    if calib.misprint:
        notes.append(f"{calib.misprint} Geometry rejected.")
        ok = False
    n_detected = sum(sheet_set.sheet_of(m) is not None for m in calib.detected_ids)
    if 2 * calib.n_markers_used < n_detected:
        notes.append(
            f"Only {calib.n_markers_used} of {n_detected} detected sheet markers fit the "
            "calibration; geometry rejected.")
        ok = False
    return notes, ok


def run_pipeline(
    empty: np.ndarray,
    plate: np.ndarray,
    *,
    marker_length_mm: float,
    dictionary: str = "DICT_4X4_50",
    marker_layout_mm: dict[int, np.ndarray] | None = None,
    reference_id: int | None = None,
    simplify_mm: float = 0.3,
    straighten: bool = True,
    max_residual_mm: float = 1.0,
    diff_kwargs: dict | None = None,
    sheet_set: SheetSet | None = None,
) -> PipelineResult:
    """Run the full plate→geometry pipeline on a two-shot pair.

    Accuracy gating (so the tool never silently exports wrong geometry): metric output
    is rejected (``ok=False``) when the calibration residual exceeds ``max_residual_mm``;
    a single-marker calibration is flagged because its scale rests entirely on
    ``marker_length_mm`` and it cannot correct perspective away from the marker (R4.1).

    ``sheet_set`` (a ``boards.json`` manifest) switches to multi-sheet calibration
    (Phase 6b): printed sheets anywhere in view are solved for jointly, and the
    manifest's dictionary and marker size replace ``dictionary``/``marker_length_mm``.
    """
    warnings: list[str] = []

    # Surface capture-quality problems (camera moved / lighting changed between the
    # two shots) here too, so a bad pair is flagged loudly rather than silently
    # producing a garbage mask (R2.6/R2.7).
    sanity = check_pair(Frame(empty), Frame(plate))
    warnings.extend(sanity.notes)

    diff = plate_mask_from_pair(empty, plate, **(diff_kwargs or {}))
    warnings.extend(diff.warnings)

    calib: Calibration | None = None
    calib_quality_ok = True
    try:
        if sheet_set is not None:
            calib = calibrate_multisheet(plate, sheet_set)
        else:
            calib = calibrate_from_image(
                plate, marker_length_mm=marker_length_mm, dictionary=dictionary,
                reference_id=reference_id, marker_layout_mm=marker_layout_mm,
            )
        warnings.extend(calib.warnings)
        reject_mm = max_residual_mm
        if sheet_set is not None:
            notes, calib_quality_ok = _multisheet_checks(calib, sheet_set, max_residual_mm)
            warnings.extend(notes)
            reject_mm = _multisheet_gates(calib, max_residual_mm)[1]
        if calib.residual_mm > reject_mm:
            warnings.append(
                f"Calibration residual {calib.residual_mm:.2f}mm exceeds "
                f"{reject_mm:.2f}mm — markers inconsistent; geometry rejected."
            )
            calib_quality_ok = False
        if calib.n_markers_used < 2:
            warnings.append(
                "Single-marker calibration: scale depends entirely on the given "
                "marker length and perspective is uncorrected away from the marker; "
                "accuracy may exceed the R4.1 target. Use markers spanning the plate."
            )
    except CalibrationError as exc:
        warnings.append(f"{exc} Metric export unavailable; pixel geometry only (R2.5).")

    # Markers on the plate are detected fiducials known to lie on it; fill their
    # footprints into the mask so shadow suppression doesn't carve them out (R1.2).
    mask = diff.mask
    if calib is not None:
        mask = _fill_marker_footprints(mask, calib.detected_corners)
        warnings = _drop_marker_shadow_warning(warnings, diff.debug.get("shadow"),
                                               calib.detected_corners)

    contours = extract_contours(mask, calib, simplify_mm=simplify_mm,
                                straighten=straighten)
    ok = bool(calib is not None and calib_quality_ok
              and contours.outline_mm is not None and mask.any())

    return PipelineResult(
        ok=ok,
        mask=mask,
        confidence=diff.confidence,
        calibration=calib,
        outline_mm=contours.outline_mm,
        holes_mm=contours.holes_mm,
        outline_px=contours.outline_px,
        holes_px=contours.holes_px,
        warnings=warnings,
        debug=diff.debug,
        edge_residual_px=contours.edge_residual_px,
    )
