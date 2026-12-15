"""Capture: frame acquisition decoupled from the processing pipeline.

The processing pipeline consumes :class:`Frame` (BGR images); cameras are
swappable backends behind :class:`Camera`.
"""

from .base import Camera
from .frame import Frame
from .two_shot import (
    SanityReport,
    TwoShotResult,
    capture_two_shot,
    check_pair,
    estimate_shift_px,
    exposure_fractions,
)

# RealSenseCamera is intentionally NOT imported here so that importing this
# package never requires pyrealsense2. Import it explicitly when needed:
#     from plate2dxf.capture.realsense import RealSenseCamera

__all__ = [
    "Camera",
    "Frame",
    "SanityReport",
    "TwoShotResult",
    "capture_two_shot",
    "check_pair",
    "estimate_shift_px",
    "exposure_fractions",
]
