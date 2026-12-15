"""Calibration: ArUco fiducials → pixels-to-mm homography with perspective correction."""

from .aruco import (
    Calibration,
    CalibrationError,
    calibrate_from_image,
    detect_markers,
    transform_to_mm,
)
from .sheets import SheetSet, load_board, load_sheet_manifest, save_sheet_manifest
from .solver import SheetSolution, calibrate_multisheet, solve_sheets

__all__ = [
    "Calibration",
    "CalibrationError",
    "SheetSet",
    "SheetSolution",
    "calibrate_from_image",
    "calibrate_multisheet",
    "detect_markers",
    "load_board",
    "load_sheet_manifest",
    "save_sheet_manifest",
    "solve_sheets",
    "transform_to_mm",
]
