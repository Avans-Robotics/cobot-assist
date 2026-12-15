"""Differencing: two-shot before/after → binary plate mask with holes punched."""

from .differencing import DiffResult, plate_mask_from_pair

__all__ = ["DiffResult", "plate_mask_from_pair"]
