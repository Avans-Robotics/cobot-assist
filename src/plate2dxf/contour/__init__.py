"""Contour extraction + simplification (pixel mask → metric polylines)."""

from .extract import PlateContours, extract_contours

__all__ = ["PlateContours", "extract_contours"]
