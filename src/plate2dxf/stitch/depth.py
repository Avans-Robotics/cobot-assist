"""Depth scan: the plate found by its height above the table (Phase 9a,
docs/depth-scan.md; R2.x without the empty shot).

Each shot is a depth image aligned to the colour image, plus the camera pose in the table
frame W (flange pose and hand-eye of the calibration, :func:`plate2dxf.cobot.handeye.
camera_to_table`). No empty scan, no typed height, no contrast needed:

  1. Level: the height at which the most area lies, at least ``min_height_mm`` above the
     table, is the plate top.
  2. Plane: a plane fitted to the largest connected patch at that level (the plate may lie
     a little tilted, and the calibration is never exact).
  3. Per shot every pixel votes where its ray crosses that plane: "plate" when its depth
     lies within ``tol_mm`` of the plane, "open" when it sees something lower through it,
     nothing without depth or with something above the plane. A point is plate when more
     shots say plate than open (a tie is open: a shot that is off cannot grow the plate).
  4. Outline and holes from that mask with the usual contour code; the plate top height is
     the plane at the plate's centre.

A patch without depth in any shot (glare, a dropout) is plate when plate lies within
``fill_mm`` on both sides of it, as a disc of 150 mm bridges that anyway; a hole the table
was seen through stays a hole whatever its size. A larger area nobody has depth for is kept
as a hole (the disc must not drop into something nobody saw); the warning names it.

Rejected, because the robot would sand a wrong plate: shots that disagree on a solid area
of more than ``max_disagree`` (default ``DISAGREE_REJECT``) of the plate (one shot's pose is
off); an area without
depth wider than ``fill_mm`` along the plate's edge while the table is seen elsewhere (glare:
the edge there is a guess); a plate top more than ``TILT_REJECT_MM`` higher at one end than
at the other; the table seen more than ``TABLE_REJECT_MM`` away from z = 0 (calibration or
depth scale off).
Warned: another raised area of plate size besides the plate.

Heights are in W, so they hold for the robot through the same calibration: the table frame
drops out of (camera -> W -> robot), what remains is the hand-eye and the depth itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..calib import Calibration
from ..contour import extract_contours
from ..pipeline import PipelineResult
from .sweep import EDGE_MARGIN_PX, MAX_CANVAS_PX, _largest_part, _warp

MIN_HEIGHT_MM = 20.0       # the plate top lies at least this far above the table
TOL_MM = 4.0               # depth within this of the plate plane is plate
GAP_MM = 8.0               # gaps in the plate narrower than this are closed, seen or not
FILL_MM = 30.0             # gaps without depth narrower than this are plate
MIN_AREA_MM2 = 100.0 * 100.0
MAX_RANGE_MM = 3000.0      # depth beyond this is ignored
TABLE_BAND_MM = 40.0       # depth this close to W's z = 0 is the table
TABLE_WARN_MM = 5.0        # the table seen further than this from z = 0: calibration is off
TABLE_REJECT_MM = 15.0     # ... further than this: rejected
TILT_WARN_MM = 5.0         # plate top height differing more than this across the plate
TILT_REJECT_MM = 15.0      # ... more than this: rejected (the robot works at one height)
# Solid area (wider than 7 mm) that one shot calls plate and another open, as a share of the
# plate. scripts/depth_tolerance.py: every passing case 1.1 % or less (noise, lost pixels,
# fattening, hand-eye errors); one shot 30 mm off or turned 5 deg 2.2 to 2.3 %
DISAGREE_REJECT = 0.015
LEVEL_STRIDE = 4           # level and plane use every 4th pixel
OPEN_SHARE = 0.1           # a hole with less "open" area than this was not seen through


@dataclass
class DepthShot:
    depth_mm: np.ndarray               # HxW, mm along the optical axis, 0 or nan = no data
    camera_to_w: np.ndarray            # 4x4 mm: camera (x right, y down, z forward) -> W
    image: np.ndarray | None = None    # BGR of the same view, for the plot


def _heights(shot: DepthShot, k: np.ndarray, up: int, max_range_mm: float = MAX_RANGE_MM):
    """Per pixel: x, y in W and the height above the table (nan without depth or beyond
    ``max_range_mm``)."""
    d = np.asarray(shot.depth_mm, np.float32)
    h, w = d.shape
    with np.errstate(invalid="ignore"):
        z = np.where(np.isfinite(d) & (d > 0) & (d <= max_range_mm), d, np.nan)
    xc = ((np.arange(w, dtype=np.float32) - k[0, 2]) / k[0, 0])[None, :] * z
    yc = ((np.arange(h, dtype=np.float32) - k[1, 2]) / k[1, 1])[:, None] * z
    m = np.asarray(shot.camera_to_w, np.float32)
    x, y, zw = (m[i, 0] * xc + m[i, 1] * yc + m[i, 2] * z + m[i, 3] for i in range(3))
    return x, y, up * zw, z


def _plane_to_image(k: np.ndarray, camera_to_w: np.ndarray, plane, up: int) -> np.ndarray:
    """Homography from W (x, y) on the plane height = a x + b y + c to image pixels."""
    a, b, c = plane
    w2c = np.linalg.inv(camera_to_w)
    on_plane = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [up * a, up * b, up * c]])
    return k @ (w2c[:3, :3] @ on_plane + np.outer(w2c[:3, 3], [0.0, 0.0, 1.0]))


def _fit_plane(x, y, h) -> np.ndarray:
    return np.linalg.lstsq(np.c_[x, y, np.ones(len(x))], h, rcond=None)[0]


def run_depth(shots: dict[str, DepthShot], k: np.ndarray, *, up: int = -1,
              min_height_mm: float = MIN_HEIGHT_MM, tol_mm: float = TOL_MM,
              gap_mm: float = GAP_MM, fill_mm: float = FILL_MM,
              canvas_mm_per_px: float = 1.0,
              simplify_mm: float = 0.5, straighten: bool = True,
              max_range_mm: float = MAX_RANGE_MM,
              max_disagree: float = DISAGREE_REJECT) -> PipelineResult:
    """Outline, holes and top height of the plate from depth shots (see the module text).

    ``k``: intrinsics of the images the depth is aligned to. ``up``: sign of W's z on the
    camera side (-1: z into the table, as the sweep calibration gives it). The result's
    ``debug`` has ``top_mm`` (plate top above the table at the plate's centre), ``tilt_mm``
    (its range over the plate), ``table_mm`` (where the table is seen, None if not),
    ``noise_mm`` (rms of the plate's depth about its plane), ``mosaic``, ``mask``,
    ``coverage``. ``max_range_mm``: depth further away is no depth (a lamp mirrored in a glossy
    plate reads deeper than the floor). ``max_disagree``: share of the plate the shots may
    disagree on before the geometry is rejected."""
    if not shots:
        raise ValueError("No depth shots.")
    if not (np.isfinite([min_height_mm, tol_mm, gap_mm, fill_mm]).all() and tol_mm > 0
            and gap_mm >= 0 and fill_mm >= 0):
        raise ValueError("min_height_mm, tol_mm, gap_mm and fill_mm must be numbers, tol_mm > 0")
    if not (np.isfinite([max_range_mm, max_disagree]).all() and max_range_mm > 0
            and 0 < max_disagree <= 1):
        raise ValueError("max_range_mm must be > 0 and max_disagree in (0, 1]")
    sizes = {np.asarray(q.depth_mm).shape[:2] for q in shots.values()}
    if len(sizes) != 1:
        raise ValueError(f"Depth images differ in size: {sorted(sizes)}")
    ih, iw = next(iter(sizes))
    names = list(shots)
    pts = {n: _heights(shots[n], k, up, max_range_mm) for n in names}
    warnings: list[str] = []
    debug: dict = {"top_mm": None, "tilt_mm": None, "table_mm": None, "noise_mm": None}

    def fail(msg: str) -> PipelineResult:
        return PipelineResult(ok=False, mask=np.zeros((1, 1), np.uint8), confidence=0.0,
                              calibration=None, outline_mm=None, warnings=[*warnings, msg],
                              debug=debug)

    # every 4th pixel; a pixel at depth z covers an area ~ z^2, so that is its weight
    s4 = (slice(None, None, LEVEL_STRIDE),) * 2
    xs, ys, hs, zs = (np.concatenate([pts[n][i][s4].ravel() for n in names]) for i in range(4))
    keep = np.isfinite(hs)
    xs, ys, hs, zs = xs[keep], ys[keep], hs[keep], zs[keep]
    if len(hs) < 1000:
        return fail("The shots have almost no depth: check the camera and its distance.")

    table = hs[np.abs(hs) <= TABLE_BAND_MM]
    if len(table) >= 1000:
        debug["table_mm"] = float(np.median(table))
        if abs(debug["table_mm"]) > TABLE_WARN_MM:
            warnings.append(f"The table is seen at {debug['table_mm']:+.0f} mm instead of 0: "
                            "the calibration is off by about that much.")
    else:
        warnings.append("The table is not seen in the depth: heights rest on the calibration.")

    # 1. level: most area in a 2 tol window, above min_height
    above = hs >= min_height_mm
    if above.sum() < 100:
        return fail(f"Nothing higher than {min_height_mm:g} mm above the table: no plate found.")
    bins = np.bincount((hs[above] - min_height_mm).astype(np.int64),
                       weights=zs[above].astype(np.float64) ** 2)
    win = 2 * int(np.ceil(tol_mm)) + 1
    level = min_height_mm + float(np.argmax(np.convolve(bins, np.ones(win), "same"))) + 0.5

    # canvas: where the views cross the plate level, in W
    flat = (0.0, 0.0, level)
    corners = np.array([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]], np.float64)
    homs = {n: _plane_to_image(k, shots[n].camera_to_w, flat, up) for n in names}
    reach = np.vstack([cv2.perspectiveTransform(corners.reshape(-1, 1, 2),
                                                np.linalg.inv(homs[n])).reshape(-1, 2)
                       for n in names])
    s = float(canvas_mm_per_px)
    x0, y0 = np.floor(reach.min(axis=0))
    cw, ch = (np.ceil((reach.max(axis=0) - [x0, y0]) / s) + 1).astype(int)
    if not np.isfinite(reach).all() or cw * ch > MAX_CANVAS_PX:
        raise ValueError(f"Merged canvas {cw}x{ch} px is too large: a shot looks along the "
                         "table instead of down at it.")
    canvas_from_mm = np.array([[1 / s, 0, -x0 / s], [0, 1 / s, -y0 / s], [0, 0, 1]])
    size = (int(cw), int(ch))

    def votes(plane, band: float):
        """Per canvas pixel: shots saying plate, shots saying open, and the maps used."""
        plate = np.zeros((ch, cw), np.uint8)
        through = np.zeros((ch, cw), np.uint8)
        maps = {}
        for n in names:
            x, y, h, _ = pts[n]
            with np.errstate(invalid="ignore"):
                r = h - (plane[0] * x + plane[1] * y + plane[2])
                is_plate, is_open = np.abs(r) <= band, r < -band
            m = canvas_from_mm @ np.linalg.inv(_plane_to_image(k, shots[n].camera_to_w,
                                                                plane, up))
            plate += _warp(is_plate.astype(np.uint8) * 255, m, size) >= 128
            through += _warp(is_open.astype(np.uint8) * 255, m, size) >= 128
            maps[n] = m
        return plate, through, maps

    # 2. plane through the largest patch at that level
    coarse, _, _ = votes(flat, 2 * tol_mm)
    patch = _largest_part(coarse > 0)
    if patch.sum() * s * s < MIN_AREA_MM2:
        return fail("No flat area of plate size above the table: no plate found.")
    ix = np.clip(((xs - x0) / s).astype(int), 0, cw - 1)
    iy = np.clip(((ys - y0) / s).astype(int), 0, ch - 1)
    sel = patch[iy, ix] & (np.abs(hs - level) <= 2 * tol_mm)
    plane = _fit_plane(xs[sel], ys[sel], hs[sel])
    res = hs[sel] - (plane[0] * xs[sel] + plane[1] * ys[sel] + plane[2])
    inl = np.abs(res) <= tol_mm
    if inl.sum() >= 100:
        plane = _fit_plane(xs[sel][inl], ys[sel][inl], hs[sel][inl])
        res = hs[sel][inl] - (plane[0] * xs[sel][inl] + plane[1] * ys[sel][inl] + plane[2])
    debug["noise_mm"] = float(np.sqrt(np.mean(res ** 2)))
    if debug["noise_mm"] > tol_mm / 2:
        warnings.append(f"Depth noise on the plate is {debug['noise_mm']:.1f} mm rms, much for "
                        f"a tolerance of {tol_mm:g} mm: edges and holes are rough.")

    # 3. votes on the fitted plane
    n_plate, n_open, maps = votes(plane, tol_mm)
    mask = (n_plate > n_open).astype(np.uint8)
    unseen = (n_plate == 0) & (n_open == 0)

    def close(m: np.ndarray, mm: float) -> np.ndarray:
        g = int(round(mm / s)) | 1                # odd: an even kernel shifts the mask a pixel
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))

    if gap_mm > 0:
        mask = close(mask, gap_mm)
    if fill_mm > 0:
        mask[(close(mask, fill_mm) > 0) & unseen] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = (_largest_part(mask > 0) * 255).astype(np.uint8)

    # coverage, and a mosaic for the plot from the most central shot per pixel
    border = np.zeros((ih, iw), np.uint8)
    border[1:-1, 1:-1] = 1
    centrality = cv2.distanceTransform(border, cv2.DIST_L2, 3)
    inner = ((centrality > EDGE_MARGIN_PX) * 255).astype(np.uint8)
    covered = np.zeros((ch, cw), bool)
    best = np.zeros((ch, cw), np.float32)
    mosaic = np.full((ch, cw, 3), 40, np.uint8)
    for n in names:
        covered |= _warp(inner, maps[n], size) >= 128
        if shots[n].image is not None:
            weight = _warp(centrality, maps[n], size)
            better = weight > best
            best[better] = weight[better]
            mosaic[better] = _warp(shots[n].image, maps[n], size)[better]
    if not best.any():                            # no colour: the mask itself
        mosaic[mask > 0] = 200

    cov = covered.astype(np.uint8)
    cov[[0, -1], :] = 0
    cov[:, [0, -1]] = 0
    edge = (cov > 0) & (cv2.erode(cov, np.ones((5, 5), np.uint8)) == 0)
    clipped = bool((mask > 0)[edge | (cov == 0)].any())
    if clipped:
        warnings.append("The plate reaches the edge of the area the poses cover, so part of "
                        "it is not seen; geometry rejected. Add or move poses.")
    small = (mask > 0).sum() * s * s < MIN_AREA_MM2
    if small:
        warnings.append("No flat area of plate size above the table: no plate found.")
    plate = mask > 0
    near = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
    contested = ((n_plate > 0) & (n_open > 0)).astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(round(7 / s)) | 1,) * 2)
    contested = cv2.morphologyEx(contested, cv2.MORPH_OPEN, k7) > 0   # not noise, not edges
    debug["disagreement"] = float(contested.sum() / max(plate.sum(), 1))
    disagree = debug["disagreement"] > max_disagree
    if disagree:
        warnings.append(f"The shots disagree on {100 * debug['disagreement']:.0f} % of the plate "
                        "(a shot taken while moving, or a robot pose that is off); geometry "
                        "rejected.")
    # a wide area without depth along the edge: where the edge runs there nobody saw
    blind = False
    if debug["table_mm"] is not None and fill_mm > 0:
        filled = np.zeros_like(mask)                 # holes inside are the hole rule's
        outer, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, outer, -1, 1, cv2.FILLED)
        gaps = (unseen & (cov > 0) & (filled == 0)).astype(np.uint8)
        width = cv2.distanceTransform(gaps, cv2.DIST_L2, 3)
        _, labels = cv2.connectedComponents(gaps, connectivity=8)
        for lab in np.unique(labels[near & (labels > 0)]):
            part = labels == lab
            if 2 * width[part].max() * s > fill_mm:
                y, x = np.argwhere(part & near).mean(axis=0)
                c = np.linalg.inv(canvas_from_mm) @ [x, y, 1.0]
                warnings.append(f"No depth next to the plate edge at x={c[0]:.0f} y={c[1]:.0f} "
                                "mm (glare, or something dark): the edge there is not seen; "
                                "geometry rejected.")
                blind = True
                break
    # something else of plate size standing up: the plate taken may be the wrong one
    raised = np.zeros((ch, cw), np.uint8)
    other = hs >= min_height_mm
    raised[iy[other], ix[other]] = 1
    raised = cv2.morphologyEx(raised, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    raised[cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0] = 0
    if raised.sum() * s * s >= MIN_AREA_MM2:
        warnings.append(f"Besides the plate, about {raised.sum() * s * s / 1e4:.0f} dm2 stands "
                        f"{min_height_mm:g} mm or more above the table: check that the right "
                        "plate was taken.")

    canvas_calib = Calibration(
        image_to_mm=np.linalg.inv(canvas_from_mm), mm_to_image=canvas_from_mm, mm_per_px=s,
        reference_id=-1, residual_mm=0.0, detected_ids=[], marker_length_mm=0.0,
        n_markers_used=0, warnings=[])
    contours = extract_contours(mask, canvas_calib, simplify_mm=simplify_mm,
                                straighten=straighten)
    ok = bool(contours.outline_mm is not None and not clipped and not small and not disagree
              and not blind)
    if contours.outline_mm is not None:
        lo, hi = contours.outline_mm.min(0), contours.outline_mm.max(0)
        cx, cy = (lo + hi) / 2
        debug["top_mm"] = float(plane[0] * cx + plane[1] * cy + plane[2])
        debug["tilt_mm"] = float(abs(plane[0]) * (hi[0] - lo[0]) + abs(plane[1]) * (hi[1] - lo[1]))
        if debug["tilt_mm"] > TILT_REJECT_MM:
            ok = False
            warnings.append(f"The plate top differs {debug['tilt_mm']:.0f} mm in height across "
                            "the plate: lay it level; geometry rejected.")
        elif debug["tilt_mm"] > TILT_WARN_MM:
            warnings.append(f"The plate top differs {debug['tilt_mm']:.0f} mm in height across "
                            "the plate (tilted plate, or the calibration is off).")
        if debug["table_mm"] is not None and abs(debug["table_mm"]) > TABLE_REJECT_MM:
            ok = False
            warnings.append("Heights do not hold: recalibrate, or check the depth scale; "
                            "geometry rejected.")
        for hole in contours.holes_px:
            inside = np.zeros((ch, cw), np.uint8)
            cv2.fillPoly(inside, [np.round(hole).astype(np.int32)], 1)
            if inside.any() and (n_open[inside > 0] > 0).mean() < OPEN_SHARE:
                c = canvas_calib.image_to_mm @ [*hole.mean(axis=0), 1.0]
                warnings.append(f"The hole at x={c[0]:.0f} y={c[1]:.0f} mm has no depth in it: "
                                "it is kept as a hole, check the plot.")
    debug |= {"mosaic": mosaic, "mask": mask, "coverage": cov * 255,
              "plane": [float(v) for v in plane]}
    return PipelineResult(
        ok=ok, mask=mask, confidence=1.0 if ok else 0.0, calibration=canvas_calib,
        outline_mm=contours.outline_mm, holes_mm=contours.holes_mm,
        outline_px=contours.outline_px, holes_px=contours.holes_px, warnings=warnings,
        debug=debug, edge_residual_px=contours.edge_residual_px)
