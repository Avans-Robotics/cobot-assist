"""Joint multi-sheet calibration solver (Phase 6b, reused by 6c).

Unknowns: one homography ``H_k`` per image (pixels -> plane mm in frame W) and one
rigid 2D placement ``T_b = (theta, tx, ty)`` per marker sheet (sheet-local mm -> W).
Observations: detected marker corners with known sheet-local positions from the
manifest (:mod:`plate2dxf.calib.sheets`). Residual per corner, in mm on the plane:
``H_k(p) - T_b(q)``.

Frame W (R3.5): origin at the centre of the reference marker (lowest id of the
reference sheet), axes aligned to the reference sheet, mm, y down. See
docs/sweep-design.md.

Robustness, in order: markers that disagree with the other markers of their sheet in
the same image are dropped first (exhaustive in-sheet consensus); the solve is seeded
from the best-seen sheet, not from the reference sheet, and grows along the strongest
image/sheet links; a Huber-loss joint refinement follows; markers still missing their
sheet by more than ``OUTLIER_PX`` (and ``OUTLIER_RATIO`` times the median marker) are
dropped once more. Dropping never removes the majority of an image's markers or leaves
an image with fewer than two: when that would be needed the calibration fails with
:class:`CalibrationError` instead.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from .aruco import (
    Calibration,
    CalibrationError,
    _duplicate_warning,
    detect_markers_with_duplicates,
)
from .sheets import SheetSet

HUBER_F_SCALE_PX = 1.0   # corners further off than this get linear (robust) weight
HUBER_WIDE_PX = 3.0      # first-stage scale (above clean corner errors at any mm/px)
SHEET_LOO_PX = 3.0       # in-sheet check: a marker missing its sheet-mates by more than this
SHEET_LOO_3_PX = 4.0     # ... when only 2 sheet-mates predict it (they extrapolate more)
OUTLIER_PX = 2.5         # a marker fitting worse than this after the joint fit is dropped,
OUTLIER_RATIO = 4.0      # ... if also this many times worse than the median marker
ALTERNATE_PASSES = 5     # homography / sheet-placement passes between the start and the fit
MISPRINT_TOL = 0.005     # a sheet measuring more than 0.5% off its manifest size is misprinted,
MISPRINT_PX = 1.0        # ... and more than 1 px off across its observed size (small sheets)
CULPRIT_MARGIN = 1.25    # ... and is named only if leaving it out fits this much better
MISPRINT_MIN_SHEETS = 4  # a single view needs this many sheets, spread out, to see a
MISPRINT_SPREAD = 0.15   # misprinted sheet reliably (3 spread sheets still miss 13 in 40)


@dataclass
class SheetSolution:
    image_to_plane: list[np.ndarray]    # per image: 3x3 homography px -> plane mm (frame W)
    sheet_poses: dict[int, np.ndarray]  # sheet id -> (theta, tx, ty): sheet-local mm -> W
    reference_sheet: int
    reference_marker: int               # lowest marker id on the reference sheet
    residual_rms_mm: float              # over all corners after refinement
    residual_max_mm: float
    per_image_rms_mm: list[float]
    markers_used: list[set[int]]        # per image
    warnings: list[str] = field(default_factory=list)
    # measured size of each sheet seen with >= 2 markers, 1.0 = as printed in the manifest
    # (diagnostic only, the solve keeps sheets rigid): catches a sheet printed off 100%
    sheet_scale: dict[int, float] = field(default_factory=dict)
    sheet_scale_tol: dict[int, float] = field(default_factory=dict)   # per sheet, see above
    misprint: str = ""                  # why sheet sizes look wrong ("" = they look right)


def sheet_to_plane(pose: np.ndarray, points_mm: np.ndarray) -> np.ndarray:
    """Apply a sheet placement (theta, tx, ty) to sheet-local points (N,2)."""
    theta, tx, ty = pose
    c, s = np.cos(theta), np.sin(theta)
    return np.asarray(points_mm, dtype=np.float64) @ np.array([[c, -s], [s, c]]).T + [tx, ty]


def _pose_matrix(pose) -> np.ndarray:
    theta, tx, ty = pose
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])


def _apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), h).reshape(-1, 2)


def _procrustes(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Rigid 2D (theta, tx, ty) minimising |R src + t - dst| (Kabsch), plus the scale a
    similarity fit would add (diagnostic)."""
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - sc, dst - dc
    theta = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    ra = sheet_to_plane((theta, 0.0, 0.0), a)
    scale = float((ra * b).sum() / (a * a).sum())
    t = dc - sheet_to_plane((theta, 0.0, 0.0), sc[None])[0]
    return np.array([theta, t[0], t[1]]), scale


def _hartley(pts: np.ndarray) -> np.ndarray:
    """Similarity moving the centroid to 0 with mean distance sqrt(2) (conditioning)."""
    c = pts.mean(axis=0)
    d = float(np.linalg.norm(pts - c, axis=1).mean())
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def solve_sheets(detections: list[dict[int, np.ndarray]], sheet_set: SheetSet,
                 reference_sheet: int | None = None) -> SheetSolution:
    """Jointly solve per-image homographies and sheet placements (Phase 6b/6c; R1.3, R3.5).

    ``detections``: per image ``{marker id: (4,2) px}`` (TL,TR,BR,BL). The default
    reference sheet is the lowest sheet id seen in any image. Raises
    :class:`CalibrationError` when no manifest marker is seen, corners are not finite,
    an image cannot be chained to the others through shared sheets, or bad markers
    cannot be told from good ones safely (see the module docstring).
    """
    owner = {m: b for b, layout in sheet_set.sheets.items() for m in layout}
    warnings: list[str] = []
    unknown = sorted({int(m) for det in detections for m in det if m not in owner})
    if unknown:
        warnings.append(f"Ignored marker ids not in the sheet manifest: {unknown}.")

    obs: dict[tuple[int, int], np.ndarray] = {}     # (image, marker) -> (4,2) px
    malformed: set[int] = set()
    for k, det in enumerate(detections):
        for m, corners in det.items():
            if m not in owner:
                continue
            c = np.asarray(corners, dtype=np.float64)
            if c.size != 8 or not np.isfinite(c).all():
                malformed.add(int(m))
                continue
            obs[(k, int(m))] = c.reshape(4, 2)
    if malformed:
        raise CalibrationError(
            f"Marker(s) {sorted(malformed)}: corners are not 4 finite (x, y) points.")
    if not obs:
        raise CalibrationError(
            "No marker of the sheet manifest detected; cannot establish scale (R2.2).")

    if reference_sheet is not None and int(reference_sheet) not in {owner[m] for _, m in obs}:
        raise CalibrationError(f"Reference sheet {reference_sheet} is not seen in any image.")

    dropped, split = _inconsistent_markers(obs, owner, sheet_set)
    _check_drops(obs, dropped)

    def solve_without(dropped, removed):
        kept = {key: c for key, c in obs.items()
                if key not in dropped and owner[key[1]] not in removed}
        kept_sheets = {owner[m] for _, m in kept}
        if not kept_sheets:
            raise CalibrationError("No sheet left to calibrate from.")
        ref = min(kept_sheets) if reference_sheet is None else int(reference_sheet)
        if ref not in kept_sheets:
            raise CalibrationError(
                f"Reference sheet {ref}: all its markers were rejected; check that it lies "
                "flat, is printed at 100% and is not printed twice.")
        return _solve(kept, len(detections), owner, sheet_set, ref)

    sol, marker_err = solve_without(dropped, [])
    # a marker is off when it misses by more than OUTLIER_PX and OUTLIER_RATIO times the
    # typical marker of this solve (clean worst case measured: 2.4 px, 2.7x the median)
    limit = max(OUTLIER_PX, OUTLIER_RATIO * float(np.median([e for _, e in marker_err.values()])))
    bad = {key: e_mm for key, (e_mm, e_px) in marker_err.items() if e_px > limit}
    if bad:
        dropped.update(bad)
        _check_drops(obs, dropped)
        sol, _ = solve_without(dropped, [])
    # A sheet printed off 100% bends the joint fit and makes good sheets look off too.
    # When any sheet looks off, solve once without each measured sheet and measure it
    # against that result. A sheet is named only if leaving it out makes all the others
    # agree and, when several do, it leaves a clearly better fit (residual at least
    # CULPRIT_MARGIN times lower than the next; the true culprit had the lowest residual
    # in 67 of 67 synthetic cases, next best >= 1.2x). Otherwise the disagreeing sheets
    # are listed, since one view can absorb a size error as perspective.
    tol = {b: max(MISPRINT_TOL, MISPRINT_PX / span)
           for b, span in _sheet_spans_px(obs, owner).items()}

    def off_size(sol):
        return {b: sc for b, sc in sol.sheet_scale.items() if abs(sc - 1.0) > tol[b]}

    measure = {key: c for key, c in obs.items() if owner[key[1]] not in sol.sheet_poses
               and (key not in dropped or key in bad)}
    sol.sheet_scale.update(_sheet_scales(sol.image_to_plane, measure, owner, sheet_set))
    off = off_size(sol)
    culprits = {}
    if off and len(sol.sheet_poses) > 1:
        for b in [b for b in sol.sheet_scale if b in sol.sheet_poses and b != reference_sheet]:
            try:
                without, _ = solve_without(dropped, [b])
            except CalibrationError:
                continue
            if off_size(without):
                continue
            mine = {key: c for key, c in obs.items() if owner[key[1]] == b and key not in dropped}
            scale = _sheet_scales(without.image_to_plane, mine, owner, sheet_set).get(b, 1.0)
            if abs(scale - 1.0) > tol[b]:
                culprits[b] = (scale, without)
    ranked = sorted(culprits, key=lambda b: culprits[b][1].residual_rms_mm)
    if len(ranked) > 1 and (culprits[ranked[1]][1].residual_rms_mm
                            >= CULPRIT_MARGIN * culprits[ranked[0]][1].residual_rms_mm):
        culprits = {ranked[0]: culprits[ranked[0]]}     # leaving it out fits clearly best
    if len(culprits) == 1:
        (b, (scale, sol)), = culprits.items()
        sol.sheet_scale[b] = scale
        sol.misprint = (f"Sheet {b} measures {scale:.1%} of its nominal size: reprint it at "
                        "100% (no 'fit to page').")
    elif off or culprits:
        sizes = {**off, **{b: sc for b, (sc, _) in culprits.items()}}
        listed = ", ".join(f"sheet {b} {sc:.1%}" for b, sc in sorted(sizes.items()))
        sol.misprint = (f"Sheet sizes disagree ({listed}); one of them is probably not "
                        "printed at 100%: check the 100 mm line on those pages.")
    sol.sheet_scale_tol = {b: tol[b] for b in sol.sheet_scale}
    ref = sol.reference_sheet
    for k, b in split:
        warnings.append(
            f"Ignored sheet {b} in image {k}: its markers disagree with each other (a marker "
            "partly covered or misdecoded, or the sheet printed twice or not flat?).")
    misfits = {key: e for key, e in dropped.items() if (key[0], owner[key[1]]) not in split}
    if misfits:
        listed = ", ".join(f"{m} (image {k}, {e:.1f} mm)" for (k, m), e in sorted(misfits.items()))
        warnings.append(
            f"Ignored marker(s) that do not fit their sheet: {listed}. Misdecoded, or the "
            "sheet is not flat / not printed at 100%?")
    rejected = sorted({owner[m] for _, m in obs if owner[m] < ref})
    if rejected:
        warnings.append(
            f"Frame origin is on sheet {ref} (marker {sol.reference_marker}): lower sheet(s) "
            f"{rejected} were seen but rejected.")
    if len({m for used in sol.markers_used for m in used if owner[m] == ref}) < 2:
        warnings.append(
            f"Reference sheet {ref} is seen through one marker only: the frame axes rest on "
            "that marker's orientation (a few tenths of a degree); show more of the sheet.")
    sol.warnings = warnings
    return sol


def _px_per_mm(px: np.ndarray, q: np.ndarray) -> float:
    """Local image scale of one marker: its mean edge length in px over that in mm."""
    def edge(c):
        return np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).mean()
    return float(edge(px) / edge(q))


def _leave_one_out_px(px: list[np.ndarray], q: list[np.ndarray]) -> np.ndarray:
    """Per marker: mean corner distance (px) from where the homography of the OTHER
    markers of the sheet puts it. Unlike a fit that includes the marker, this cannot
    absorb a displaced marker."""
    errs = []
    for m in range(len(px)):
        rest = [i for i in range(len(px)) if i != m]
        h, _ = cv2.findHomography(np.vstack([q[i] for i in rest]),
                                  np.vstack([px[i] for i in rest]), 0)
        errs.append(np.inf if h is None
                    else np.linalg.norm(_apply_h(h, q[m]) - px[m], axis=1).mean())
    return np.array(errs)


def _inconsistent_markers(obs, owner, sheet_set):
    """Markers that disagree with the other markers of their sheet in the same image.

    For every (image, sheet) seen through 3 or more markers, each marker is predicted
    from a homography of the others (leave one out); the worst one is dropped while it
    misses by more than ``SHEET_LOO_PX`` (``SHEET_LOO_3_PX`` with 3 markers left) and
    at least 4 markers remain. Three mutually inconsistent markers cannot name their bad
    one reliably, so then, as without a strict majority, the sheet is not trusted in that
    image: all its markers there are flagged and the (image, sheet) is returned in
    ``split``. Thresholds are in pixels because corner noise is (clean synthetic scenes
    at 0.5 to 1.25 mm/px: at most 1.5 px with 4 markers, 2.6 px with 3; a 5 px
    displacement scores >= 4.1 px).
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for k, m in sorted(obs):
        groups.setdefault((k, owner[m]), []).append(m)
    flagged: dict[tuple[int, int], float] = {}
    split: list[tuple[int, int]] = []
    for (k, b), ms in groups.items():
        left = list(ms)
        out: dict[int, float] = {}
        ambiguous = False
        while len(left) >= 3:
            px = [obs[(k, m)] for m in left]
            q = [sheet_set.sheets[b][m] for m in left]
            err = _leave_one_out_px(px, q)
            worst = int(np.argmax(err))
            if err[worst] <= (SHEET_LOO_PX if len(left) > 3 else SHEET_LOO_3_PX):
                break
            if len(left) == 3:
                # each marker is predicted from just 2 others, one of which may be the bad
                # one: the culprit cannot be told reliably (a partly covered marker scored
                # 2.3 px while a good sheet-mate scored 6.3 px), so the sheet is not used
                ambiguous = True
                break
            m = left.pop(worst)
            out[m] = float(min(err[worst], 1e6) / _px_per_mm(obs[(k, m)], sheet_set.sheets[b][m]))
        if not out and not ambiguous:
            continue
        if ambiguous or 2 * len(left) <= len(ms):
            split.append((k, b))
            flagged.update({(k, m): float("nan") for m in ms})
        else:
            flagged.update({(k, m): e for m, e in out.items()})
    return flagged, split


def _check_drops(obs, dropped) -> None:
    """Refuse to drop the majority of an image's markers or leave it with fewer than 2."""
    for k in sorted({k for k, _ in dropped}):
        n = sum(1 for kk, _ in obs if kk == k)
        gone = sorted(m for kk, m in dropped if kk == k)
        if 2 * len(gone) > n or n - len(gone) < 2:
            errs = ", ".join(f"{m} ({dropped[(k, m)]:.1f} mm)" for m in gone[:6]).replace(
                " (nan mm)", " (sheet split)") + (", ..." if len(gone) > 6 else "")
            raise CalibrationError(
                f"Image {k}: {len(gone)} of its {n} sheet markers do not fit their sheets "
                f"[{errs}], too many to tell the good markers from the bad. Check that the "
                "sheets lie flat, are printed at 100% and that no sheet is printed twice.")


def _solve(obs, n_img: int, owner, sheet_set: SheetSet, ref: int):
    """One initialise + refine pass over ``obs``; returns the solution in frame W and
    {(image, marker): (worst corner error mm, same in px)}."""
    keys = sorted(obs)
    img = np.repeat([k for k, _ in keys], 4)
    sheet = np.repeat([owner[m] for _, m in keys], 4)
    px = np.vstack([obs[key] for key in keys])
    q = np.vstack([sheet_set.sheets[owner[m]][m] for _, m in keys]).astype(np.float64)
    markers_used = [{m for kk, m in keys if kk == k} for k in range(n_img)]
    # local px/mm per marker, clamped around its image's median so a misdecoded quad of
    # odd size cannot take over the weighting (perspective varies it by ~+-20%)
    scale = np.array([_px_per_mm(obs[(k, m)], sheet_set.sheets[owner[m]][m]) for k, m in keys])
    key_img = np.array([k for k, _ in keys])
    for k in range(n_img):
        med = np.median(scale[key_img == k])
        scale[key_img == k] = np.clip(scale[key_img == k], med / 1.5, med * 1.5)
    px_per_mm = np.repeat(scale, 4)

    # --- initialise: grow from the best-seen sheet along the strongest links ----------
    # Edge (image, sheet) weighs its number of markers. The best-seen sheet is the gauge
    # (fixed pose) during the solve; the result is moved into frame W at the end, so a
    # barely seen reference sheet cannot spoil the start.
    weight = Counter((k, owner[m]) for k, m in keys)

    def view_h(k, b):                                     # px -> sheet-local mm
        rows = (img == k) & (sheet == b)
        return cv2.findHomography(px[rows], q[rows], 0)[0]

    def strongest(edges):
        return max(edges, key=lambda e: (weight[e], e[1] == ref, -e[0], -e[1]))

    poses: dict[int, np.ndarray] = {}
    homs: dict[int, np.ndarray] = {}
    while weight and not poses:
        k0, gauge = strongest(weight)
        h = view_h(k0, gauge)
        if h is None:
            del weight[(k0, gauge)]
            continue
        poses[gauge], homs[k0] = np.zeros(3), h
    while True:
        frontier = [e for e in weight if (e[0] in homs) != (e[1] in poses)]
        if not frontier:
            break
        k, b = strongest(frontier)
        rows = (img == k) & (sheet == b)
        if k in homs:
            poses[b], _ = _procrustes(q[rows], _apply_h(homs[k], px[rows]))
            continue
        h = view_h(k, b)
        if h is None:
            del weight[(k, b)]
            continue
        homs[k] = _pose_matrix(poses[b]) @ h

    unreachable = [k for k in range(n_img) if k not in homs]
    if unreachable:
        raise CalibrationError(
            f"Image(s) {unreachable} cannot be tied to the other images: no usable manifest "
            "marker visible or no chain of shared sheets.")
    if ref not in poses:
        raise CalibrationError(
            f"Reference sheet {ref} could not be placed (all its markers were rejected).")

    # A few alternating passes (each image's homography from all placed sheets, then each
    # sheet from all images) pull the tree start, extrapolated from single sheets, close
    # to the joint optimum before the nonlinear fit.
    for _ in range(ALTERNATE_PASSES):
        target = np.empty_like(q)
        for b in poses:
            target[sheet == b] = sheet_to_plane(poses[b], q[sheet == b])
        for k in range(n_img):
            h, _ = cv2.findHomography(px[img == k], target[img == k], 0)
            if h is not None:
                homs[k] = h
        mapped = np.empty_like(q)
        for k in range(n_img):
            mapped[img == k] = _apply_h(homs[k], px[img == k])
        for b in poses:
            if b != gauge:
                poses[b], _ = _procrustes(q[sheet == b], mapped[sheet == b])

    x, residual, refined_h, refined_poses = _refine(img, sheet, px, q, homs, poses, gauge,
                                                    px_per_mm)

    # --- move the gauge frame into frame W (origin at the reference marker centre) ----
    ref_marker = min(sheet_set.sheets[ref])
    ref_centre = sheet_set.sheets[ref][ref_marker].mean(axis=0)
    ref_pose_w = np.array([0.0, -ref_centre[0], -ref_centre[1]])
    to_w = _pose_matrix(ref_pose_w) @ np.linalg.inv(_pose_matrix(refined_poses[ref]))
    image_to_plane = [(to_w @ h) / (to_w @ h)[2, 2] for h in refined_h]
    sheet_poses = {}
    for b, pose in refined_poses.items():
        m = to_w @ _pose_matrix(pose)
        sheet_poses[b] = np.array([np.arctan2(m[1, 0], m[0, 0]), m[0, 2], m[1, 2]])
    sheet_poses[ref] = ref_pose_w

    err = np.linalg.norm(residual(x).reshape(-1, 2), axis=1)
    per_image = [float(np.sqrt((err[img == k] ** 2).mean())) for k in range(n_img)]
    worst_mm = err.reshape(-1, 4).max(axis=1)
    worst_px = (err * px_per_mm).reshape(-1, 4).max(axis=1)
    marker_err = {key: (float(a), float(b))
                  for key, a, b in zip(keys, worst_mm, worst_px, strict=True)}
    return SheetSolution(
        image_to_plane=image_to_plane,
        sheet_poses=dict(sorted(sheet_poses.items())),
        reference_sheet=ref,
        reference_marker=ref_marker,
        residual_rms_mm=float(np.sqrt((err ** 2).mean())),
        residual_max_mm=float(err.max()),
        per_image_rms_mm=per_image,
        markers_used=markers_used,
        sheet_scale=_sheet_scales(image_to_plane, obs, owner, sheet_set),
    ), marker_err


def _sheet_spans_px(obs, owner) -> dict[int, float]:
    """Observed size of each sheet: twice the rms distance of its corners from their
    centroid, in px, in the image that shows it largest."""
    groups: dict[tuple[int, int], list[np.ndarray]] = {}
    for (k, m), c in obs.items():
        groups.setdefault((k, owner[m]), []).append(c)
    spans: dict[int, float] = {}
    for (_, b), cs in groups.items():
        pts = np.vstack(cs)
        span = 2.0 * float(np.sqrt(((pts - pts.mean(axis=0)) ** 2).sum(axis=1).mean()))
        spans[b] = max(spans.get(b, 0.0), span)
    return spans


def _sheet_scales(image_to_plane, obs, owner, sheet_set) -> dict[int, float]:
    """Size of each sheet seen through >= 2 markers relative to the manifest, from a
    similarity fit of its layout to its mapped corners (diagnostic, Phase 6b)."""
    by_sheet: dict[int, list[tuple[int, int]]] = {}
    for k, m in sorted(obs):
        by_sheet.setdefault(owner[m], []).append((k, m))
    scales = {}
    for b, keys in by_sheet.items():
        if len({m for _, m in keys}) < 2:
            continue
        q = np.vstack([sheet_set.sheets[b][m] for _, m in keys])
        mapped = np.vstack([_apply_h(image_to_plane[k], obs[(k, m)]) for k, m in keys])
        scales[b] = _procrustes(q, mapped)[1]
    return scales


def _refine(img, sheet, px, q, homs, poses, gauge, px_per_mm):
    """Huber least squares over all homographies and the non-gauge sheet poses.

    Each corner's residual (mm on the plane) is weighted by its marker's px/mm so the
    robust fit works in pixels, where detector noise lives; views and markers of
    different scale are then weighed fairly and ``HUBER_F_SCALE_PX`` means the same at
    any mm/px. (A fixed 0.5 mm scale was 0.4 px at 1.25 mm/px and stalled the fit.)
    """
    n_img = len(homs)
    free = [b for b in sorted(poses) if b != gauge]
    free_idx = {b: i for i, b in enumerate(free)}
    norm_px = [_hartley(px[img == k]) for k in range(n_img)]
    norm_mm = [_hartley(_apply_h(homs[k], px[img == k])) for k in range(n_img)]
    x0 = []
    for k in range(n_img):
        g = norm_mm[k] @ homs[k] @ np.linalg.inv(norm_px[k])
        x0.append((g / g[2, 2]).ravel()[:8])
    x0 = np.concatenate(x0 + [poses[b] for b in free])

    ph = np.empty((len(px), 3))
    for k in range(n_img):
        rows = img == k
        ph[rows] = np.c_[px[rows], np.ones(rows.sum())] @ norm_px[k].T
    out_s = np.array([m[0, 0] for m in norm_mm])[img][:, None]
    out_t = np.array([m[:2, 2] for m in norm_mm])[img]
    sheet_row = np.array([free_idx.get(b, -1) for b in sheet])
    gauge_pose = poses[gauge]
    g_col = 8 * img                                       # first column of the image's H
    s_col = 8 * n_img + 3 * sheet_row                     # first column of the sheet's pose
    free_rows = sheet_row >= 0
    ex = 2 * np.arange(len(px))                           # x residual rows (y = ex + 1)

    def model(x: np.ndarray):
        g = np.c_[x[:8 * n_img].reshape(n_img, 8), np.ones(n_img)].reshape(n_img, 3, 3)
        u = np.einsum("nij,nj->ni", g[img], ph)
        pose = np.vstack([gauge_pose, x[8 * n_img:].reshape(-1, 3)])[sheet_row + 1]
        return u, np.cos(pose[:, 0]), np.sin(pose[:, 0]), pose

    def residual(x: np.ndarray) -> np.ndarray:
        u, c, s, pose = model(x)
        mapped = (u[:, :2] / u[:, 2:3] - out_t) / out_s
        target = np.c_[c * q[:, 0] - s * q[:, 1] + pose[:, 1],
                       s * q[:, 0] + c * q[:, 1] + pose[:, 2]]
        return (mapped - target).ravel()

    def jacobian(x: np.ndarray) -> np.ndarray:
        # Analytic, dense: each corner touches only its image's 8 and its sheet's 3
        # parameters. (jac_sparsity would force scipy's lsmr solver, which with the
        # Huber loss stalls for thousands of evaluations once residuals pass f_scale.)
        u, c, s, _ = model(x)
        w = 1.0 / (u[:, 2] * out_s[:, 0])
        jac = np.zeros((2 * len(px), len(x0)))
        for j in range(3):
            jac[ex, g_col + j] = ph[:, j] * w
            jac[ex + 1, g_col + 3 + j] = ph[:, j] * w
        for j in range(2):
            jac[ex, g_col + 6 + j] = -u[:, 0] / u[:, 2] * ph[:, j] * w
            jac[ex + 1, g_col + 6 + j] = -u[:, 1] / u[:, 2] * ph[:, j] * w
        fr, qx, qy = free_rows, q[:, 0], q[:, 1]
        jac[ex[fr], s_col[fr]] = (s * qx + c * qy)[fr]
        jac[ex[fr], s_col[fr] + 1] = -1.0
        jac[ex[fr] + 1, s_col[fr]] = (s * qy - c * qx)[fr]
        jac[ex[fr] + 1, s_col[fr] + 2] = -1.0
        return jac

    w = np.repeat(px_per_mm, 2)
    # A wide Huber first (clean corners stay in its quadratic zone, a garbage quad's pull is
    # bounded), then the tight one from there: started directly, the tight Huber fit
    # stalled in local minima 5-7 px off on clean scenes.
    x = x0
    for f_scale in (HUBER_WIDE_PX, HUBER_F_SCALE_PX):
        x = least_squares(lambda x: residual(x) * w, x, jac=lambda x: jacobian(x) * w[:, None],
                          loss="huber", f_scale=f_scale, x_scale="jac", method="trf").x
    refined_h = []
    for k in range(n_img):
        g = np.append(x[8 * k:8 * k + 8], 1.0).reshape(3, 3)
        refined_h.append(np.linalg.inv(norm_mm[k]) @ g @ norm_px[k])
    refined_poses = {gauge: gauge_pose}
    for b in free:
        refined_poses[b] = x[8 * n_img + 3 * free_idx[b]:8 * n_img + 3 * free_idx[b] + 3]
    return x, residual, refined_h, refined_poses


def _misprint_detectable(detected, sheet_set, sol, shape) -> bool:
    """One view tells a misprinted sheet from perspective reliably only with
    ``MISPRINT_MIN_SHEETS`` or more measured sheets spread over the image (the spread of
    their centres, along its narrowest direction, at least ``MISPRINT_SPREAD`` of the
    image's shorter side). Measured at 0.75 mm/px: a 97% sheet is caught in 0/40 views
    with 2 sheets, 24/40 with 3 and 38/40 with 4."""
    centres = [np.vstack([detected[m] for m in sheet_set.sheets[b] if m in detected]).mean(0)
               for b in sol.sheet_scale]
    if len(centres) < MISPRINT_MIN_SHEETS:
        return False
    minor = np.sqrt(max(np.linalg.eigvalsh(np.cov(np.array(centres).T))[0], 0.0))
    return bool(minor >= MISPRINT_SPREAD * min(shape[:2]))


def calibrate_multisheet(image: np.ndarray, sheet_set: SheetSet, *,
                         reference_sheet: int | None = None) -> Calibration:
    """Calibrate one image from several printed sheets (Phase 6b; R1.3, R3.5, R4.1).

    Sheets lying anywhere on the plane are solved for jointly, so markers spanning the
    plate correct perspective across it (known-limitations #1). Returns a regular
    :class:`Calibration` in frame W (origin at the reference marker centre).
    """
    detected, duplicates = detect_markers_with_duplicates(image, sheet_set.dictionary)
    sol = solve_sheets([detected], sheet_set, reference_sheet=reference_sheet)
    h = sol.image_to_plane[0]
    mm_to_image = np.linalg.inv(h)
    warnings = list(sol.warnings)
    if duplicates:
        warnings.insert(0, _duplicate_warning(duplicates))
    if len(sol.sheet_poses) == 1:
        warnings.append(
            "Only one marker sheet visible: perspective is constrained by one sheet only; "
            "place sheets spanning the plate for R4.1 accuracy.")
    if not sol.misprint and not _misprint_detectable(detected, sheet_set, sol, image.shape):
        warnings.append(
            "A misprinted sheet may go undetected from this view; verify the 100 mm line "
            "on each page.")

    # nominal scale: the reference marker's mean edge length in pixels (as projected)
    ref_layout = sheet_set.sheets[sol.reference_sheet][sol.reference_marker]
    ref_px = _apply_h(mm_to_image,
                      sheet_to_plane(sol.sheet_poses[sol.reference_sheet], ref_layout))
    edge_px = float(np.mean(np.linalg.norm(ref_px - np.roll(ref_px, -1, axis=0), axis=1)))

    return Calibration(
        image_to_mm=h,
        mm_to_image=mm_to_image,
        mm_per_px=sheet_set.marker_mm / edge_px,
        reference_id=sol.reference_marker,
        residual_mm=sol.residual_rms_mm,
        detected_ids=sorted(detected),
        marker_length_mm=float(sheet_set.marker_mm),
        n_markers_used=len(sol.markers_used[0]),
        warnings=warnings,
        detected_corners=detected,
        n_sheets=len(sol.sheet_poses),
        sheet_scale=sol.sheet_scale,
        misprint=sol.misprint,
    )
