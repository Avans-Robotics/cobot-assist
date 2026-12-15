"""ArUco calibration: pixels → millimetres with perspective correction (Phase 3).

Detects ArUco fiducials of known size (R2.2) and computes a homography mapping image
pixels to a flat metric plane in millimetres (R1.3, R3.2). The coordinate origin is
the reference fiducial's centre, with axes aligned to its frame (R3.5).

Two modes:
  * single reference marker (known size) → homography from its 4 corners. Exact for a
    fronto-parallel view; perspective far from the marker is only as good as one marker
    allows.
  * known multi-marker layout → least-squares homography over all detected markers,
    which corrects perspective across the whole plane and yields a meaningful residual.

The calibration residual (RMS of marker corners reprojected into mm) is reported so a
caller can gate on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


class CalibrationError(RuntimeError):
    """Raised when calibration is impossible (e.g. no fiducials detected)."""


@dataclass
class Calibration:
    image_to_mm: np.ndarray            # 3x3 homography: pixel -> mm (origin at ref centre)
    mm_to_image: np.ndarray            # inverse
    mm_per_px: float                   # nominal scale at the reference marker
    reference_id: int
    residual_mm: float                 # RMS marker-corner reprojection error, mm
    detected_ids: list[int]
    marker_length_mm: float
    n_markers_used: int = 1            # markers contributing to the homography
    warnings: list[str] = field(default_factory=list)
    detected_corners: dict[int, np.ndarray] = field(default_factory=dict)  # id -> (4,2) px
    n_sheets: int = 0                  # sheets in a multi-sheet solve (0 = not multi-sheet)
    # multi-sheet only: measured size of each sheet vs the manifest (1.0 = printed at 100%)
    sheet_scale: dict[int, float] = field(default_factory=dict)
    misprint: str = ""                 # multi-sheet: why sheet sizes look wrong ("" = fine)


def detect_markers(
    image: np.ndarray,
    dictionary: str = "DICT_4X4_50",
    *,
    refine: bool = True,
) -> dict[int, np.ndarray]:
    """Detect ArUco markers; return {id: (4,2) px corners} (TL,TR,BR,BL), subpixel.

    An id seen more than once (e.g. a sheet printed twice) is ambiguous and dropped;
    :func:`detect_markers_with_duplicates` also reports which ids that were.
    """
    return detect_markers_with_duplicates(image, dictionary, refine=refine)[0]


def detect_markers_with_duplicates(
    image: np.ndarray,
    dictionary: str = "DICT_4X4_50",
    *,
    refine: bool = True,
) -> tuple[dict[int, np.ndarray], list[int]]:
    """Like :func:`detect_markers`, plus the sorted ids that were seen more than once
    (every copy of those is dropped)."""
    const = getattr(cv2.aruco, dictionary, None)
    if const is None:
        raise ValueError(f"Unknown ArUco dictionary: {dictionary!r}")
    aruco_dict = cv2.aruco.getPredefinedDictionary(const)
    params = cv2.aruco.DetectorParameters()
    if refine:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(image)
    out: dict[int, np.ndarray] = {}
    duplicates: set[int] = set()
    if ids is not None:
        for i, c in zip(ids.flatten(), corners, strict=True):
            if int(i) in out:
                duplicates.add(int(i))
            out[int(i)] = c.reshape(4, 2).astype(np.float64)
    for i in duplicates:
        del out[i]
    return out, sorted(duplicates)


def _duplicate_warning(ids: list[int]) -> str:
    return (f"Marker id(s) {ids} seen more than once (a sheet printed twice?); every copy "
            "was ignored.")


def _centered_corners(length_mm: float) -> np.ndarray:
    h = length_mm / 2.0
    return np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float64)


def calibrate_from_image(
    image: np.ndarray,
    *,
    marker_length_mm: float,
    dictionary: str = "DICT_4X4_50",
    reference_id: int | None = None,
    marker_layout_mm: dict[int, np.ndarray] | None = None,
) -> Calibration:
    """Calibrate pixels→mm from ArUco markers in ``image``.

    ``marker_layout_mm`` (id → (4,2) mm corners in any common frame, e.g. a printed
    marker board) enables multi-marker least-squares calibration; without it, the
    single reference marker is used.
    """
    detected, duplicates = detect_markers_with_duplicates(image, dictionary)
    if not detected:
        raise CalibrationError("No ArUco fiducials detected; cannot establish scale (R2.2).")

    warnings: list[str] = [_duplicate_warning(duplicates)] if duplicates else []
    if reference_id is not None and reference_id in detected:
        ref = reference_id
    else:
        if reference_id is not None:
            warnings.append(f"Reference id {reference_id} not detected; using {min(detected)}.")
        ref = min(detected)

    length = float(marker_length_mm)

    if marker_layout_mm is not None:
        ref_center = np.asarray(marker_layout_mm[ref], dtype=np.float64).mean(axis=0)
        src_pts, dst_pts = [], []
        for mid, px in detected.items():
            if mid in marker_layout_mm:
                src_pts.append(px)
                dst_pts.append(np.asarray(marker_layout_mm[mid], dtype=np.float64) - ref_center)
        src = np.vstack(src_pts)
        dst = np.vstack(dst_pts)
        n_used = len(src_pts)
        image_to_mm, _ = cv2.findHomography(src, dst, method=0)
        if image_to_mm is None:
            raise CalibrationError("Homography estimation failed for the marker layout.")
    else:
        if len(detected) > 1:
            warnings.append(
                "Multiple markers detected but no layout given; calibrated from the "
                "reference marker only (perspective accuracy limited far from it)."
            )
        src = detected[ref].astype(np.float32)
        dst = _centered_corners(length).astype(np.float32)
        n_used = 1
        image_to_mm = cv2.getPerspectiveTransform(src, dst).astype(np.float64)

    mm_to_image = np.linalg.inv(image_to_mm)

    # residual = RMS reprojection of all used marker corners into mm
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2).astype(np.float64),
                                    image_to_mm).reshape(-1, 2)
    target = dst.reshape(-1, 2).astype(np.float64)
    residual = float(np.sqrt(((proj - target) ** 2).sum(axis=1).mean()))

    # nominal scale from the reference marker's mean edge length in pixels
    rc = detected[ref]
    edge_px = float(np.mean([np.linalg.norm(rc[i] - rc[(i + 1) % 4]) for i in range(4)]))
    mm_per_px = length / edge_px if edge_px else float("nan")

    return Calibration(
        image_to_mm=image_to_mm,
        mm_to_image=mm_to_image,
        mm_per_px=mm_per_px,
        reference_id=ref,
        residual_mm=residual,
        detected_ids=sorted(detected),
        marker_length_mm=length,
        n_markers_used=n_used,
        warnings=warnings,
        detected_corners=detected,
    )


def transform_to_mm(points_px: np.ndarray, calib: Calibration) -> np.ndarray:
    """Map pixel points (N,2) to mm in the calibration frame."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, calib.image_to_mm).reshape(-1, 2)
