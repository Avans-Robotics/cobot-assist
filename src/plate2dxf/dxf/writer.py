"""DXF export (Phase 4; R3.1–R3.6).

Writes the plate geometry as a 2D DXF (AutoCAD R2010), millimetres, with one closed
``LWPOLYLINE`` per contour: the outer outline on layer ``PLATE_OUTLINE`` and each hole
on layer ``PLATE_HOLES``. The coordinate origin is the ArUco reference fiducial (set
upstream by calibration, R3.5).

The internal metric frame is image-like (y down); CAD expects y up, so y is flipped on
write by default. A round-trip reader is provided to verify the written geometry.
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
import numpy as np

LAYER_OUTLINE = "PLATE_OUTLINE"
LAYER_HOLES = "PLATE_HOLES"


def _to_xy(points_mm: np.ndarray) -> list[tuple[float, float]]:
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 2).copy()
    pts[:, 1] = -pts[:, 1]  # image y points down, DXF y up
    return [(float(x), float(y)) for x, y in pts]


def write_dxf(
    path: str | Path,
    outline_mm: np.ndarray,
    holes_mm: list[np.ndarray] | None = None,
) -> Path:
    """Write outline + holes to a DXF file (mm, R2010). Returns the path."""
    if outline_mm is None or len(outline_mm) < 3:
        raise ValueError("write_dxf needs an outline polygon with at least 3 points")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM  # $INSUNITS = 4 (R3.2)
    if LAYER_OUTLINE not in doc.layers:
        doc.layers.add(LAYER_OUTLINE, color=5)   # blue
    if LAYER_HOLES not in doc.layers:
        doc.layers.add(LAYER_HOLES, color=1)     # red
    msp = doc.modelspace()

    msp.add_lwpolyline(_to_xy(outline_mm), close=True,
                       dxfattribs={"layer": LAYER_OUTLINE})
    for hole in (holes_mm or []):
        if hole is not None and len(hole) >= 3:
            msp.add_lwpolyline(_to_xy(hole), close=True,
                               dxfattribs={"layer": LAYER_HOLES})

    doc.saveas(path)
    return path


def read_dxf(path: str | Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Read a DXF written by :func:`write_dxf`; return (outlines, holes) as mm arrays.

    Y is un-flipped so geometry matches the internal metric frame again.
    """
    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    outlines, holes = [], []
    for poly in msp.query("LWPOLYLINE"):
        pts = np.array([(p[0], -p[1]) for p in poly.get_points("xy")], dtype=np.float64)
        if poly.dxf.layer == LAYER_OUTLINE:
            outlines.append(pts)
        elif poly.dxf.layer == LAYER_HOLES:
            holes.append(pts)
    return outlines, holes
