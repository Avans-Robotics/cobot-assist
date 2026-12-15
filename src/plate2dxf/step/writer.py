"""STEP export (R3.7).

Writes the plate as a single solid: the outline (with holes) extruded by a fixed,
operator-adjustable thickness. AP214, millimetres. X/Y match the DXF (origin at the
ArUco reference fiducial, y flipped to CAD's y-up); the plate bottom lies on the work
surface at z = 0 and the top face is at z = +thickness.

Faces stay polygons (the same simplified contour as the DXF, R3.6); holes are not fitted
to true circles.

OpenCASCADE (``cadquery-ocp``, the ``[step]`` extra) is heavy, so it is imported lazily:
the rest of the package works without it and :func:`step_available` lets callers grey
out STEP export instead of failing at click time.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np

DEFAULT_THICKNESS_MM = 10.0
STEP_MISSING_HINT = 'STEP export needs OpenCASCADE: pip install -e ".[step]"'


@functools.cache
def step_available() -> bool:
    """True when the OpenCASCADE bindings (``OCP``) import. A real import (~0.3 s, once)
    rather than a find_spec, so a broken install (e.g. a DLL load failure on Windows)
    also greys out STEP export instead of failing at click time."""
    try:
        import OCP  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means "not usable"
        return False
    return True


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _drop_degenerate(pts: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Remove zero-length edges and zero-width spikes (A -> B -> A backtracks), which
    OCP would otherwise keep as zero-area slits or fins in an otherwise valid solid."""
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        for i in range(len(pts)):
            prev, cur, nxt = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            a, b = cur - prev, nxt - cur
            cross = a[0] * b[1] - a[1] * b[0]
            if np.hypot(*a) < eps or (abs(cross) < eps * eps and np.dot(a, b) < 0):
                pts = np.delete(pts, i, axis=0)
                changed = True
                break
    return pts


def _ring(points_mm: np.ndarray, ccw: bool) -> np.ndarray | None:
    """Clean a contour: y-flip, drop degenerate vertices, force the winding.

    Returns None for a ring with no area left. Raises for a self-touching ring (a vertex
    visited twice), which OCP accepts in memory but writes as an invalid STEP solid.
    """
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 2).copy()
    pts[:, 1] = -pts[:, 1]
    pts = _drop_degenerate(pts)
    if len(pts) < 3 or abs(_signed_area(pts)) < 1e-6:
        return None
    if len(np.unique(np.round(pts, 6), axis=0)) < len(pts):
        raise ValueError("contour touches itself (a vertex is visited twice)")
    if (_signed_area(pts) > 0) != ccw:
        pts = pts[::-1]
    return pts


def write_step(
    path: str | Path,
    outline_mm: np.ndarray,
    holes_mm: list[np.ndarray] | None = None,
    *,
    thickness_mm: float = DEFAULT_THICKNESS_MM,
) -> Path:
    """Write outline + holes as an extruded solid to a STEP file. Returns the path."""
    if not step_available():
        raise RuntimeError(STEP_MISSING_HINT)
    outline = None if outline_mm is None else _ring(outline_mm, ccw=True)
    if outline is None:
        raise ValueError("write_step needs an outline polygon with a non-zero area")
    if not math.isfinite(thickness_mm) or thickness_mm <= 0:
        raise ValueError(f"thickness_mm must be a finite number > 0, got {thickness_mm}")
    holes = [_ring(h, ccw=False) for h in (holes_mm or [])
             if h is not None and len(h) >= 3]

    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.Message import Message, Message_Gravity
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    # OCP prints transfer statistics to stdout by default; keep only failures.
    for printer in Message.DefaultMessenger_s().Printers():
        printer.SetTraceLevel(Message_Gravity.Message_Fail)

    def wire(pts: np.ndarray):
        poly = BRepBuilderAPI_MakePolygon()
        for x, y in pts:
            poly.Add(gp_Pnt(float(x), float(y), 0.0))
        poly.Close()
        return poly.Wire()

    # On a +Z plane the outer boundary runs counter-clockwise and holes clockwise.
    plane = gp_Pln(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    face = BRepBuilderAPI_MakeFace(plane, wire(outline), True)
    for hole in holes:
        if hole is not None:   # None: zero-area hole, nothing to cut
            face.Add(wire(hole))
    solid = BRepPrimAPI_MakePrism(face.Face(), gp_Vec(0.0, 0.0, float(thickness_mm))).Shape()
    if not BRepCheck_Analyzer(solid).IsValid():
        raise RuntimeError("STEP export produced an invalid solid (self-intersecting contour?)")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()  # initialises the STEP statics set below
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer.Transfer(solid, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed: {path}")
    return path
