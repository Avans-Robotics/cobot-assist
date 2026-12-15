"""Robot sweep: N fixed camera poses, one-time calibration, one merged plate (Phase 6c).

Workflow (docs/sweep-design.md):

  1. Once: marker sheets on the empty table, the robot visits its N poses, one photo per
     pose. :func:`calibrate_sweep` solves all photos jointly (the 6b solver) into one
     px -> mm mapping per pose in a common table frame W, plus the camera position per
     pose when the camera intrinsics are known.
  2. Per plate: the robot visits the same poses without the plate, then with it.
     :func:`run_sweep` diffs each pose, maps each pose's mask onto the table, corrects for
     the plate thickness, merges the poses and extracts the outline and holes in mm.

The robot repeats a pose to about 0.05 mm (UR10e), so the stored mapping stays valid as
long as the camera mount and the poses do not change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..calib import Calibration, CalibrationError, SheetSet, solve_sheets
from ..calib.aruco import detect_markers_with_duplicates
from ..calib.solver import sheet_to_plane
from ..contour import extract_contours
from ..diff import plate_mask_from_pair
from ..pipeline import PipelineResult

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
CALIB_REJECT_MM = 1.0          # calibration residual (rms) above this rejects the geometry
CALIB_WARN_MM = 0.5
EDGE_MARGIN_PX = 8             # a pose's pixels this close to its image border do not vote
MIN_BLOB_PX = 200              # changed blobs smaller than this in a pose are noise
MAX_CANVAS_PX = 60_000_000     # merged canvas size limit (memory)
# Reject when this share of what any pose calls plate is carved away by the others. Measured:
# good runs 0.001-0.047 (real and synthetic); one pose missing the plate 0.39-0.63, which
# otherwise came out as ok with a wrong outline (first real sweep, white paper on aluminium).
DISAGREE_REJECT = 0.15


@dataclass
class PoseCalibration:
    image_to_mm: np.ndarray            # 3x3 homography: pose image px -> table mm (frame W)
    camera_mm: np.ndarray | None       # camera (x, y, height above table) in W, mm


@dataclass
class SweepCalibration:
    poses: dict[str, PoseCalibration]
    image_size: tuple[int, int]        # (width, height) px
    marker_mm: float
    reference_marker: int              # frame W origin: centre of this marker (R3.5)
    residual_rms_mm: float
    per_pose_rms_mm: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    robot: dict | None = None          # table frame in the robot base (cobot.handeye), if solved


# --------------------------------------------------------------------------- files
def list_images(folder: str | Path) -> dict[str, Path]:
    """Image files in ``folder`` keyed by file stem (the pose name), sorted."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS}


def read_images(folder: str | Path) -> dict[str, np.ndarray]:
    out = {}
    for name, path in list_images(folder).items():
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        out[name] = img
    return out


def write_images(folder: str | Path, images: dict[str, np.ndarray]) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, img in images.items():
        cv2.imwrite(str(folder / f"{name}.png"), img)


def save_intrinsics(path: str | Path, k: np.ndarray, image_size: tuple[int, int]) -> Path:
    """``intrinsics.json`` (RealSense naming: fx, fy, ppx, ppy, width, height)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fx": float(k[0, 0]), "fy": float(k[1, 1]),
                                "ppx": float(k[0, 2]), "ppy": float(k[1, 2]),
                                "width": int(image_size[0]), "height": int(image_size[1])},
                               indent=2))
    return path


def load_intrinsics(path: str | Path) -> tuple[np.ndarray, tuple[int, int]]:
    d = json.loads(Path(path).read_text())
    try:
        k = np.array([[float(d["fx"]), 0.0, float(d["ppx"])],
                      [0.0, float(d["fy"]), float(d["ppy"])], [0.0, 0.0, 1.0]])
        size = (int(d["width"]), int(d["height"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: needs fx, fy, ppx, ppy, width, height") from exc
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError(f"{path}: focal lengths must be positive numbers")
    return k, size


def save_sweep_calibration(path: str | Path, calib: SweepCalibration) -> Path:
    data = {
        "version": 1,
        "image_size": list(calib.image_size),
        "marker_mm": calib.marker_mm,
        "reference_marker": calib.reference_marker,
        "residual_rms_mm": calib.residual_rms_mm,
        "warnings": calib.warnings,
        "robot": calib.robot,
        "poses": {name: {"image_to_mm": p.image_to_mm.tolist(),
                         "camera_mm": None if p.camera_mm is None else p.camera_mm.tolist(),
                         "rms_mm": calib.per_pose_rms_mm.get(name)}
                  for name, p in calib.poses.items()},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def load_sweep_calibration(path: str | Path) -> SweepCalibration:
    d = json.loads(Path(path).read_text())
    try:
        poses = {name: PoseCalibration(
            image_to_mm=np.asarray(p["image_to_mm"], float).reshape(3, 3),
            camera_mm=None if p["camera_mm"] is None else np.asarray(p["camera_mm"], float))
            for name, p in d["poses"].items()}
        return SweepCalibration(
            poses=poses, image_size=(int(d["image_size"][0]), int(d["image_size"][1])),
            marker_mm=float(d["marker_mm"]), reference_marker=int(d["reference_marker"]),
            residual_rms_mm=float(d["residual_rms_mm"]),
            per_pose_rms_mm={n: float(p["rms_mm"]) for n, p in d["poses"].items()
                             if p.get("rms_mm") is not None},
            warnings=list(d.get("warnings", [])), robot=d.get("robot"))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{path}: not a sweep calibration file") from exc


# --------------------------------------------------------------------- calibration
def camera_position(image_to_mm: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Camera centre (x, y, height above the table) in the table frame, from a pose's
    plane homography and the intrinsics K (planar pose decomposition)."""
    m = np.linalg.inv(k) @ np.linalg.inv(image_to_mm)      # ~ [r1 r2 t]
    m /= (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1])) / 2.0
    if m[2, 2] < 0:                                         # table in front of the camera
        m = -m
    r = np.column_stack([m[:, 0], m[:, 1], np.cross(m[:, 0], m[:, 1])])
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    c = -r.T @ m[:, 2]
    return np.array([c[0], c[1], abs(c[2])])


def _pnp_homography(detected, used, sol, sheet_set: SheetSet, k: np.ndarray) -> np.ndarray:
    """Refit one pose as a camera pose (6 unknowns, K known) instead of a free homography
    (8), against the marker positions the joint solve placed in frame W. A free homography
    from sheets near the image edges extrapolates into the middle of the view.
    ponytail: per pose only; a joint camera + sheet fit gave no clear gain on the demo."""
    ids = sorted(used)
    obj = np.vstack([sheet_to_plane(sol.sheet_poses[sheet_set.sheet_of(m)],
                                    sheet_set.sheets[sheet_set.sheet_of(m)][m]) for m in ids])
    ok, rvec, tvec = cv2.solvePnP(np.column_stack([obj, np.zeros(len(obj))]),
                                  np.vstack([detected[m] for m in ids]), k, None)
    if not ok:
        raise CalibrationError("Camera pose fit failed for a calibration image.")
    r = cv2.Rodrigues(rvec)[0]
    return np.linalg.inv(k @ np.column_stack([r[:, 0], r[:, 1], tvec.ravel()]))


def calibrate_sweep(images: dict[str, np.ndarray], sheet_set: SheetSet,
                    intrinsics: np.ndarray | None = None) -> SweepCalibration:
    """One-time sweep calibration: one photo per pose with marker sheets on the empty table.

    Every pose must see at least one sheet and the poses must be chained by shared sheets.
    Raises :class:`CalibrationError` when that fails or a sheet looks misprinted.
    """
    if not images:
        raise CalibrationError("No calibration images.")
    names = list(images)
    sizes = {img.shape[1::-1] for img in images.values()}
    if len(sizes) != 1:
        raise CalibrationError(f"Calibration images differ in size: {sorted(sizes)}")
    warnings: list[str] = []
    detections = []
    for name in names:
        detected, duplicates = detect_markers_with_duplicates(images[name], sheet_set.dictionary)
        if duplicates:
            warnings.append(f"{name}: marker id(s) {duplicates} seen more than once; ignored.")
        detections.append(detected)
    sol = solve_sheets(detections, sheet_set)
    if sol.misprint:
        raise CalibrationError(sol.misprint)
    warnings.extend(sol.warnings)
    if sol.residual_rms_mm > CALIB_WARN_MM:
        warnings.append(f"Calibration residual {sol.residual_rms_mm:.2f} mm is high: check "
                        "that the sheets lie flat and are printed at 100%.")
    homographies = list(sol.image_to_plane)
    if intrinsics is None:
        warnings.append("No camera intrinsics: plate thickness cannot be corrected and "
                        "the mapping between sheets is less accurate.")
    else:
        homographies = [_pnp_homography(det, used, sol, sheet_set, intrinsics)
                        for det, used in zip(detections, sol.markers_used, strict=True)]
    poses = {name: PoseCalibration(
        image_to_mm=h,
        camera_mm=None if intrinsics is None else camera_position(h, intrinsics))
        for name, h in zip(names, homographies, strict=True)}
    return SweepCalibration(
        poses=poses, image_size=next(iter(sizes)), marker_mm=float(sheet_set.marker_mm),
        reference_marker=sol.reference_marker, residual_rms_mm=sol.residual_rms_mm,
        per_pose_rms_mm=dict(zip(names, sol.per_image_rms_mm, strict=True)),
        warnings=warnings)


# ------------------------------------------------------------------------------ run
def _pose_mask(empty: np.ndarray, plate: np.ndarray, diff_kwargs: dict) -> np.ndarray:
    """Every changed pixel of one pose (the plate may be cut by the image border, or enter
    as several pieces, so the single-shot 'largest blob' rule does not apply here)."""
    clean = plate_mask_from_pair(empty, plate, **diff_kwargs).debug["clean"]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_BLOB_PX
    return (keep[labels] * 255).astype(np.uint8)


def _top_correction(camera_mm: np.ndarray, thickness_mm: float) -> np.ndarray:
    """Table-plane mm -> plate-top mm: points on the plate top seen through the table
    mapping lie too far from the camera nadir by h / (h - t); scale back about it."""
    cx, cy, h = camera_mm
    s = (h - thickness_mm) / h
    return np.array([[s, 0.0, cx * (1 - s)], [0.0, s, cy * (1 - s)], [0.0, 0.0, 1.0]])


def _warp(img, m, size, interp=cv2.INTER_LINEAR):
    return cv2.warpPerspective(img, m, size, flags=interp, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)


def _largest_part(mask: np.ndarray) -> np.ndarray:
    """The largest connected part of a mask: the plate; other parts are stray patches."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return np.zeros_like(mask, bool)
    return labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))


def _disagreement(claimed: np.ndarray, material: np.ndarray) -> float:
    """Share of what some pose calls plate that the merge carves off the plate itself.

    A blind or wrong pose cuts away area touching the plate. A patch off to the side (a pose
    fooled by changing light on the floor) is dropped by the merge and does no harm, so it does
    not count: on real shots such patches alone gave 17-30 % with a correct outline."""
    plate = _largest_part(material)
    if not plate.any():
        return float(claimed.any())
    _, labels = cv2.connectedComponents((claimed & ~plate).astype(np.uint8), connectivity=8)
    near = cv2.dilate(plate.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    touching = np.unique(labels[near & (labels > 0)])
    carved = int(np.isin(labels, touching).sum())
    return carved / max(carved + int(plate.sum()), 1)


def run_sweep(empty: dict[str, np.ndarray], plate: dict[str, np.ndarray],
              calib: SweepCalibration, *, thickness_mm: float = 0.0, base_mm: float = 0.0,
              canvas_mm_per_px: float = 0.5, simplify_mm: float = 0.3,
              straighten: bool = True, diff_kwargs: dict | None = None) -> PipelineResult:
    """Diff every pose, map it onto the table, merge, and extract the plate in mm.

    Thickness: a pose sees the plate's top face plus the cut edges facing the camera, so
    its mask ``O`` (mapped onto the table) is the solid's shadow along the camera rays.
    ``S_z`` maps table points to where their ray crosses height z; the footprint is the
    intersection of ``S_z(O)`` over all z from 0 to the thickness (sampled every canvas
    pixel of shift). Only the two ends (table and top) loses two corners of every hole
    seen at an angle. This assumes the cut edges look different from the table
    (otherwise near-side edges come out up to t*d/h too small).

    ``base_mm``: the plate's underside lies this high above the table (on pots, route B1,
    Phase 8d); z then runs from base to base + thickness. Treating the whole top height as
    thickness instead would carve the near side by up to d*base/h (tens of mm).

    No per-pose lighting/camera-moved check: the single-shot check reads the image border,
    which the plate covers in a sweep. ponytail: add a texture-based check if poses drift.

    Merge (visual hull): a canvas pixel is plate only if every pose that sees it says so.
    An oblique pose cannot see into two corners of a hole (it sees the hole wall there),
    but other poses see those corners from other sides. Pixels within ``EDGE_MARGIN_PX``
    of an image border do not count (the diff's morphology is unreliable there). The
    review mosaic takes each pixel from the most central pose, mapped at the plate top
    height so the plate lines up across poses.
    """
    if not np.isfinite(thickness_mm) or thickness_mm < 0:
        raise ValueError(f"thickness_mm must be >= 0, got {thickness_mm}")
    if not np.isfinite(base_mm) or base_mm < 0:
        raise ValueError(f"base_mm must be >= 0, got {base_mm}")
    warnings: list[str] = []
    names = [n for n in plate if n in calib.poses]
    missing_empty = [n for n in names if n not in empty]
    if missing_empty:
        raise ValueError(f"No empty shot for pose(s) {missing_empty}.")
    unknown = sorted(set(plate) - set(calib.poses))
    if unknown:
        warnings.append(f"Pose(s) {unknown} are not in the calibration; ignored.")
    skipped = sorted(set(calib.poses) - set(plate))
    if skipped:
        warnings.append(f"Calibrated pose(s) {skipped} have no plate shot.")
    if not names:
        raise ValueError("No plate shots match the calibrated poses.")
    for n in names:
        for img in (empty[n], plate[n]):
            if tuple(img.shape[1::-1]) != tuple(calib.image_size):
                raise ValueError(f"{n}: image size {img.shape[1::-1]} differs from the "
                                 f"calibration's {calib.image_size}.")
    correct = thickness_mm + base_mm > 0
    if correct and any(calib.poses[n].camera_mm is None for n in names):
        warnings.append("Calibration has no camera positions (no intrinsics): plate "
                        "thickness not corrected; edges away from the camera are too far out.")
        correct = False

    # canvas: the table area the poses cover, in frame W
    w, h = calib.image_size
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    reach = np.vstack([cv2.perspectiveTransform(corners.reshape(-1, 1, 2),
                                                calib.poses[n].image_to_mm).reshape(-1, 2)
                       for n in names])
    s = float(canvas_mm_per_px)
    x0, y0 = np.floor(reach.min(axis=0))
    cw, ch = (np.ceil((reach.max(axis=0) - [x0, y0]) / s) + 1).astype(int)
    if cw * ch > MAX_CANVAS_PX:
        raise ValueError(f"Merged canvas {cw}x{ch} px is too large; raise canvas_mm_per_px.")
    canvas_from_mm = np.array([[1 / s, 0, -x0 / s], [0, 1 / s, -y0 / s], [0, 0, 1]])
    size = (int(cw), int(ch))

    border = np.zeros((h, w), np.uint8)
    border[1:-1, 1:-1] = 1
    centrality = cv2.distanceTransform(border, cv2.DIST_L2, 3)
    inner = ((centrality > EDGE_MARGIN_PX) * 255).astype(np.uint8)
    best_w = np.zeros((ch, cw), np.float32)
    material = np.ones((ch, cw), bool)
    claimed = np.zeros((ch, cw), bool)  # some pose that sees the pixel says plate
    covered = np.zeros((ch, cw), bool)
    mosaic = np.zeros((ch, cw, 3), np.uint8)
    for n in names:
        mask = _pose_mask(empty[n], plate[n], diff_kwargs or {})
        to_canvas = canvas_from_mm @ calib.poses[n].image_to_mm
        maps = [to_canvas]
        if correct:
            cam = calib.poses[n].camera_mm
            img_mm = cv2.perspectiveTransform(corners.reshape(-1, 1, 2),
                                              calib.poses[n].image_to_mm).reshape(-1, 2)
            shift = np.linalg.norm(img_mm - cam[:2], axis=1).max() * thickness_mm / cam[2]
            zs = np.linspace(base_mm, base_mm + thickness_mm, int(np.ceil(shift / s)) + 1)
            maps = [canvas_from_mm @ _top_correction(cam, z) @ calib.poses[n].image_to_mm
                    for z in zs]
        tile = np.ones((ch, cw), bool)
        sees = np.ones((ch, cw), bool)
        for m in maps:
            tile &= _warp(mask, m, size) >= 128
            sees &= _warp(inner, m, size) >= 128
        material[sees] &= tile[sees]
        claimed[sees] |= tile[sees]
        covered |= sees
        weight = _warp(centrality, maps[-1], size)   # mosaic at the plate top height
        better = weight > best_w
        best_w[better] = weight[better]
        mosaic[better] = _warp(plate[n], maps[-1], size)[better]
    merged = ((material & covered) * 255).astype(np.uint8)
    claimed &= covered
    disagreement = _disagreement(claimed, material & covered)
    disagree = disagreement > DISAGREE_REJECT
    if disagree:
        warnings.append(f"The poses disagree on {100 * disagreement:.0f}% of what they see as "
                        "plate (too little contrast with the table, or something moved "
                        "between the empty and plate shots); geometry rejected.")

    # a plate that runs off the covered area would export a silently clipped outline
    covered = covered.astype(np.uint8)
    covered[[0, -1], :] = 0
    covered[:, [0, -1]] = 0
    edge = (covered > 0) & (cv2.erode(covered, np.ones((5, 5), np.uint8)) == 0)
    # the plate only: a floor patch seen by a single pose at the rim is no clipped plate
    clipped = bool(_largest_part(merged > 0)[edge].any())
    if clipped:
        warnings.append("The plate reaches the edge of the area the poses cover, so part of "
                        "it is not seen; geometry rejected. Add or move poses.")
    calib_ok = calib.residual_rms_mm <= CALIB_REJECT_MM
    if not calib_ok:
        warnings.append(f"Sweep calibration residual {calib.residual_rms_mm:.2f} mm exceeds "
                        f"{CALIB_REJECT_MM:.1f} mm; geometry rejected. Recalibrate.")

    image_to_mm = np.linalg.inv(canvas_from_mm)
    canvas_calib = Calibration(
        image_to_mm=image_to_mm, mm_to_image=canvas_from_mm, mm_per_px=s,
        reference_id=calib.reference_marker, residual_mm=calib.residual_rms_mm,
        detected_ids=[], marker_length_mm=calib.marker_mm, n_markers_used=0,
        warnings=list(calib.warnings))
    contours = extract_contours(merged, canvas_calib, simplify_mm=simplify_mm,
                                straighten=straighten)
    if not merged.any():
        warnings.append("No plate found in any pose.")
    ok = bool(merged.any() and contours.outline_mm is not None and not clipped and calib_ok
              and not disagree)
    return PipelineResult(
        ok=ok, mask=merged, confidence=1.0 - disagreement if ok else 0.0,
        calibration=canvas_calib, outline_mm=contours.outline_mm, holes_mm=contours.holes_mm,
        outline_px=contours.outline_px, holes_px=contours.holes_px, warnings=warnings,
        debug={"mosaic": mosaic, "mask": merged, "coverage": covered * 255,
               "disagreement": disagreement},
        edge_residual_px=contours.edge_residual_px)
