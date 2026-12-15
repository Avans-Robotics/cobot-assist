"""Contour extraction + simplification + straight-edge fitting (Phase 4).

Turns the binary plate mask into clean polylines: the outer outline and one polyline
per interior hole (R1.2, R1.4). Two stages of cleanup, both exploiting the project
assumption that plates are **straight-edged polygons** (arbitrary shape, no curves):

  1. Ramer–Douglas–Peucker (`approxPolyDP`) finds the polygon *structure* (corners),
     collapsing the pixel staircase into straight segments.
  2. **Straight-edge line fitting**: each edge's supporting contour pixels are fit with
     a robust line (Huber), and corners are recomputed as the **intersection of
     adjacent fitted lines**. This averages out staircase/shadow noise → sub-pixel,
     smoother, more accurate edges and crisp corners, instead of noisy RDP vertices.
     The max per-edge fit residual is reported as a straightness/quality signal.

A homography preserves straight lines and their intersections, so fitting is done in
pixels and the clean polygon is then mapped to mm (when calibrated).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..calib import Calibration, transform_to_mm


@dataclass
class PlateContours:
    outline_mm: np.ndarray | None              # (N,2) mm, or None if uncalibrated
    holes_mm: list[np.ndarray] = field(default_factory=list)
    outline_px: np.ndarray | None = None       # (N,2) px (cleaned; for overlays)
    holes_px: list[np.ndarray] = field(default_factory=list)
    edge_residual_px: float = 0.0              # max per-edge line-fit residual (straightness)


def _largest_external(contours, hierarchy):
    best_i, best_area = -1, -1.0
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] == -1:  # no parent => external
            area = cv2.contourArea(cnt)
            if area > best_area:
                best_i, best_area = i, area
    return best_i, (contours[best_i] if best_i >= 0 else None)


def _line_intersection(p1, d1, p2, d2):
    """Intersection of lines (p1 + t d1) and (p2 + s d2); None if near-parallel."""
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    t, _s = np.linalg.solve(a, np.asarray(p2, float) - np.asarray(p1, float))
    return np.asarray(p1, float) + t * np.asarray(d1, float)


PARALLEL_SIN = 0.05   # fitted edges closer than ~3 deg to parallel are not intersected
STUB_PX = 8.0   # RDP edges shorter than this are nicks, not plate edges (see _drop_stubs)


def _offset_polygon(poly: np.ndarray, d: float) -> np.ndarray:
    """Move every edge of a simple polygon ``d`` px outward (negative: inward) and
    intersect neighbouring edges again."""
    poly = np.asarray(poly, dtype=np.float64)
    n = len(poly)
    if n < 3 or d == 0:
        return poly
    x, y = poly[:, 0], poly[:, 1]
    ccw = (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0   # in image (y-down) coords
    lines = []
    for j in range(n):
        a, b = poly[j], poly[(j + 1) % n]
        u = (b - a) / max(np.linalg.norm(b - a), 1e-12)
        normal = np.array([u[1], -u[0]]) if ccw else np.array([-u[1], u[0]])  # outward
        lines.append((a + d * normal, u))
    out = []
    for j in range(n):
        inter = _line_intersection(*lines[(j - 1) % n], *lines[j])
        out.append(lines[j][0] if inter is None else inter)
    return np.array(out)


def _deviation(poly: list[np.ndarray], i: int) -> float:
    """Distance of vertex ``i`` from the line through its two neighbours."""
    n = len(poly)
    a, v, b = poly[(i - 1) % n], poly[i], poly[(i + 1) % n]
    ab = b - a
    return float(abs(ab[0] * (v - a)[1] - ab[1] * (v - a)[0]) / max(np.linalg.norm(ab), 1e-12))


def _drop_stubs(poly: np.ndarray, min_len: float = STUB_PX) -> np.ndarray:
    """Remove RDP vertices that bound an edge shorter than ``min_len`` px. A 1-px nick in
    the mask otherwise becomes a vertex, and the straight-edge fit keeps the stub edge
    as a chamfer at the corner (up to ~3 mm on a hole corner at 0.75 mm/px). Of the two
    vertices of the shortest edge, the one closer to the line through its neighbours
    goes."""
    poly = [np.asarray(v, dtype=np.float64) for v in poly]
    while len(poly) > 3:
        n = len(poly)
        lengths = [np.linalg.norm(poly[(j + 1) % n] - poly[j]) for j in range(n)]
        j = int(np.argmin(lengths))
        if lengths[j] >= min_len:
            break
        poly.pop(min((j, (j + 1) % n), key=lambda i: _deviation(poly, i)))
    return np.array(poly)


def _straighten(contour: np.ndarray, poly: np.ndarray,
                min_edge_pts: int = 8) -> tuple[np.ndarray, float]:
    """Refine an RDP polygon by fitting each edge as a line and intersecting them.

    Returns (clean_polygon, max_edge_residual_px). Falls back to the RDP vertex for
    edges with too few support points or near-parallel neighbours (robust to noise).
    A fitted edge shorter than ``STUB_PX`` (an RDP edge can shrink once its neighbours'
    lines are intersected) has its less significant vertex removed and is refitted.
    """
    poly = [np.asarray(v, dtype=np.float64) for v in _drop_stubs(poly)]
    while True:
        corners, residual = _fit_edges(contour, np.array(poly), min_edge_pts)
        n = len(corners)
        lengths = [np.linalg.norm(corners[(j + 1) % n] - corners[j]) for j in range(n)]
        j = int(np.argmin(lengths))
        if n <= 3 or lengths[j] >= STUB_PX:
            return corners, residual
        drop = min((j, (j + 1) % n), key=lambda i: _deviation(list(corners), i))
        poly.pop(drop)


def _fit_edges(contour: np.ndarray, poly: np.ndarray,
               min_edge_pts: int) -> tuple[np.ndarray, float]:
    n = len(poly)
    if n < 3:
        return poly, 0.0
    # index of each poly vertex within the original contour (RDP keeps contour points)
    idx = [int(np.argmin(np.linalg.norm(contour - v, axis=1))) for v in poly]

    lines: list[tuple] = []           # (point, unit_dir) per edge j: poly[j]->poly[j+1]
    residuals: list[float] = []
    for j in range(n):
        a, b = idx[j], idx[(j + 1) % n]
        if a <= b:
            pts = contour[a:b + 1]
        else:                          # wrap-around edge
            pts = np.vstack([contour[a:], contour[:b + 1]])
        # trim a few points near each corner to avoid contaminating the fit
        trim = min(2, len(pts) // 4)
        if trim:
            pts = pts[trim:len(pts) - trim]
        if len(pts) >= min_edge_pts:
            vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER,
                                         0, 0.01, 0.01).ravel()
            point = np.array([x0, y0])
            direction = np.array([vx, vy])
            d = (pts - point) @ np.array([-vy, vx])     # signed perpendicular distance
            residuals.append(float(np.mean(np.abs(d))))
        else:
            point = poly[j].astype(np.float64)
            direction = (poly[(j + 1) % n] - poly[j]).astype(np.float64)
            norm = np.linalg.norm(direction)
            direction = direction / norm if norm > 1e-9 else np.array([1.0, 0.0])
            residuals.append(0.0)
        lines.append((point, direction))

    corners = []
    for j in range(n):
        p_prev, d_prev = lines[(j - 1) % n]
        p_cur, d_cur = lines[j]
        # lines under ~3 deg apart (a nick between two parts of one straight edge, e.g. a
        # seam in a stitched mask) intersect far away: keep the RDP vertex instead
        sin_angle = abs(d_prev[0] * d_cur[1] - d_prev[1] * d_cur[0])
        inter = (None if sin_angle < PARALLEL_SIN
                 else _line_intersection(p_prev, d_prev, p_cur, d_cur))
        corners.append(poly[j].astype(np.float64) if inter is None else inter)
    return np.array(corners), (max(residuals) if residuals else 0.0)


def _process(contour_px: np.ndarray, eps_px: float, straighten: bool):
    """RDP-simplify a (dense) raw contour, then optionally straight-edge-fit it.

    When straightening, RDP is used only to find the corner *structure* with a
    perimeter-relative epsilon; accuracy then comes from fitting each edge's dense
    support points. Without straightening, RDP runs directly at the accuracy epsilon.
    """
    # approxPolyDP always keeps a closed contour's first point, and findContours starts at
    # the topmost-leftmost pixel, which on a slightly nicked edge is not a corner. Start
    # at the point farthest from the centroid instead: always a true corner.
    start = int(np.argmax(np.linalg.norm(contour_px - contour_px.mean(axis=0), axis=1)))
    contour_px = np.roll(contour_px, -start, axis=0)
    cnt = contour_px.astype(np.float32).reshape(-1, 1, 2)
    perim = cv2.arcLength(cnt, True)
    if straighten:
        struct_eps = max(3.0, 0.005 * perim)
        poly = cv2.approxPolyDP(cnt, struct_eps, closed=True).reshape(-1, 2).astype(np.float64)
        if len(poly) >= 3:
            return _straighten(contour_px.astype(np.float64), poly)
    poly = cv2.approxPolyDP(cnt, max(eps_px, 0.1), closed=True).reshape(-1, 2).astype(np.float64)
    return poly, 0.0


def extract_contours(
    mask: np.ndarray,
    calib: Calibration | None = None,
    *,
    simplify_mm: float = 0.3,
    simplify_px: float = 1.5,
    straighten: bool = True,
    min_hole_area_px: float = 50.0,
) -> PlateContours:
    """Extract the outer outline + hole contours from ``mask``, cleaned to straight edges.

    Geometry is returned in mm when ``calib`` is given (the cleaned pixel polygon is
    mapped through the homography), and always in pixels for overlays.
    """
    # CHAIN_APPROX_NONE keeps every boundary pixel, giving the straight-edge line fit
    # dense support points along each edge.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return PlateContours(outline_mm=None)

    outer_i, outer = _largest_external(contours, hierarchy)
    if outer is None:
        return PlateContours(outline_mm=None)

    eps_px = (simplify_mm / calib.mm_per_px) if calib is not None else simplify_px

    # findContours runs through the centres of the boundary plate pixels; the plate's
    # edge lies half a pixel further out (outline grows 0.5 px, holes shrink 0.5 px).
    outline_px, residual = _process(outer.reshape(-1, 2), eps_px, straighten)
    outline_px = _offset_polygon(outline_px, 0.5)
    holes_px: list[np.ndarray] = []
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] == outer_i and cv2.contourArea(cnt) >= min_hole_area_px:
            hole_poly, hole_res = _process(cnt.reshape(-1, 2), eps_px, straighten)
            holes_px.append(_offset_polygon(hole_poly, -0.5))
            residual = max(residual, hole_res)

    if calib is None:
        return PlateContours(outline_mm=None, holes_mm=[], outline_px=outline_px,
                             holes_px=holes_px, edge_residual_px=residual)

    outline_mm = transform_to_mm(outline_px, calib)
    holes_mm = [transform_to_mm(h, calib) for h in holes_px]
    return PlateContours(outline_mm=outline_mm, holes_mm=holes_mm, outline_px=outline_px,
                         holes_px=holes_px, edge_residual_px=residual)
