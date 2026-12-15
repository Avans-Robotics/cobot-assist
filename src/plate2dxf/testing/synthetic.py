"""Synthetic scene generator — the numeric-validation backbone.

There is no camera on the dev/CI host, so the whole pipeline is validated against
synthetic before/after scenes with *known ground truth in millimetres*:

  * an ``empty`` work-surface frame and a ``plate`` frame (two-shot, R2.4),
  * ArUco fiducials of known size at known world positions (R2.2, R1.3),
  * a plate of known outline + holes at a known metric pose,
  * holes rendered identically to the empty frame, so two-shot differencing sees
    them as "unchanged" interior regions (R1.2),
  * optional perspective tilt, lighting change, cast shadow, and noise to exercise
    robustness (R2.3, R2.6, K6).

The returned :class:`GroundTruth` carries the true geometry in mm, so a phase can
report achieved accuracy against the R4.1 targets (outline ±1 mm, holes ±0.5 mm).

Coordinate convention: a metric "world" plane in mm with x→right, y→down (matching
image pixels). ``world_to_px`` maps homogeneous world-mm to pixels; for the
fronto-parallel case it is a pure scale by ``1/mm_per_px``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..contour.extract import _offset_polygon

if TYPE_CHECKING:
    from ..calib.sheets import SheetSet


@dataclass
class GroundTruth:
    outline_mm: np.ndarray                       # (N, 2) outer outline, world mm
    holes_mm: list[np.ndarray]                   # list of (M, 2), world mm
    markers_mm: dict[int, np.ndarray]            # id -> (4, 2) corners TL,TR,BR,BL, world mm
    marker_length_mm: float
    mm_per_px: float
    image_size: tuple[int, int]                  # (width, height) px
    world_to_px: np.ndarray                      # 3x3 homography world-mm -> pixel
    reference_id: int = 0

    def project(self, points_mm: np.ndarray) -> np.ndarray:
        """Map world-mm points (N,2) to pixel coordinates (N,2)."""
        pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.world_to_px).reshape(-1, 2)


@dataclass
class SyntheticScene:
    empty: np.ndarray                            # BGR uint8
    plate: np.ndarray                            # BGR uint8
    truth: GroundTruth
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Geometry helpers (all in world mm)
# --------------------------------------------------------------------------- #
def rectangle_outline(width_mm: float, height_mm: float) -> np.ndarray:
    """Axis-aligned rectangle centred on the origin (mm), corners CW from top-left."""
    w, h = width_mm / 2.0, height_mm / 2.0
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]], dtype=np.float64)


def _transform(points: np.ndarray, center_mm, rotation_deg: float) -> np.ndarray:
    theta = np.radians(rotation_deg)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return points @ rot.T + np.asarray(center_mm, dtype=np.float64)


def _fill_poly(canvas: np.ndarray, points_mm: np.ndarray, world_to_px: np.ndarray,
               color, supersample: int = 4) -> None:
    """Fill a polygon so the filled pixels match its true area and position.

    cv2.fillPoly rounds vertices to whole pixels and fills every pixel it touches (half a
    pixel too much per side, and a half-pixel shift for edges on .5 positions). Here the
    polygon is rasterised ``supersample`` times finer over its bounding box, area-averaged
    back, and a pixel is filled when at least half of it is covered."""
    pts = cv2.perspectiveTransform(np.asarray(points_mm, np.float64).reshape(-1, 1, 2),
                                   world_to_px).reshape(-1, 2)
    h, w = canvas.shape[:2]
    x0, y0 = np.maximum(np.floor(pts.min(axis=0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(axis=0)).astype(int) + 2, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    s = supersample
    fine = np.zeros(((y1 - y0) * s, (x1 - x0) * s), np.uint8)
    # fine pixel f covers coarse pixel f // s; coarse x maps to fine (x - x0 + 0.5) * s - 0.5
    fine_pts = (pts - [x0, y0] + 0.5) * s - 0.5
    inset = _offset_polygon(fine_pts, -0.5)          # fillPoly's own half-pixel growth
    cv2.fillPoly(fine, [np.round(inset).astype(np.int32)], 255)
    cover = cv2.resize(fine.astype(np.float32) / 255.0, (x1 - x0, y1 - y0),
                       interpolation=cv2.INTER_AREA)
    region = canvas[y0:y1, x0:x1]
    region[cover >= 0.5 - 1e-6] = color   # an edge through pixel centres counts them in


def _aruco_dictionary(name: str):
    const = getattr(cv2.aruco, name, None)
    if const is None:
        raise ValueError(f"Unknown ArUco dictionary: {name!r}")
    return cv2.aruco.getPredefinedDictionary(const)


def _render_marker(canvas: np.ndarray, dictionary, marker_id: int,
                   world_corners_mm: np.ndarray, world_to_px: np.ndarray,
                   side_px: int = 240, quiet_frac: float = 0.18) -> None:
    """Warp an ArUco marker (with a white quiet zone) onto ``canvas`` in place."""
    bitmap = cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
    q = max(1, int(side_px * quiet_frac))
    padded = np.full((side_px + 2 * q, side_px + 2 * q), 255, dtype=np.uint8)
    padded[q:q + side_px, q:q + side_px] = bitmap
    padded_bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

    # Source corners = the marker's own corners inside the padded image (TL,TR,BR,BL).
    # The black border occupies pixels [q, q+side_px); its OUTER edge (what the ArUco
    # detector localises) is at the pixel boundary q-0.5 .. q+side_px-0.5, not the
    # pixel centres. Using the -0.5 edge convention takes the synthetic reprojection
    # error from ~0.7px down to ~0.17px, so ground truth is not polluted by a
    # half-pixel scale bias.
    e = 0.5
    src = np.array([[q - e, q - e], [q + side_px - e, q - e],
                    [q + side_px - e, q + side_px - e], [q - e, q + side_px - e]],
                   dtype=np.float32)
    # Destination corners stay sub-pixel: rounding them to whole pixels displaced each
    # marker by up to 0.5 px from its ground truth (~0.75 px rms corner error at
    # perspective 0.15), which dominated multi-sheet accuracy measurements.
    pts = np.asarray(world_corners_mm, dtype=np.float64).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, world_to_px).reshape(-1, 2).astype(np.float32)
    h = cv2.getPerspectiveTransform(src, dst)
    H, W = canvas.shape[:2]
    warped = cv2.warpPerspective(padded_bgr, h, (W, H), flags=cv2.INTER_LINEAR,
                                 borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full(padded.shape, 255, np.uint8), h, (W, H))
    canvas[mask > 0] = warped[mask > 0]


def _default_marker_centers(outline_mm: np.ndarray, marker_length_mm: float,
                            image_w_mm: float, image_h_mm: float) -> dict[int, tuple[float, float]]:
    """Four markers just outside the plate bounding box, clamped into the frame."""
    x0, y0 = outline_mm.min(axis=0)
    x1, y1 = outline_mm.max(axis=0)
    pad = marker_length_mm * 1.4
    half = marker_length_mm / 2.0 + marker_length_mm * 0.25

    def clamp(v, vmax):
        return float(min(max(v, half), vmax - half))

    corners = {
        0: (clamp(x0 - pad, image_w_mm), clamp(y0 - pad, image_h_mm)),  # reference: top-left
        1: (clamp(x1 + pad, image_w_mm), clamp(y0 - pad, image_h_mm)),
        2: (clamp(x1 + pad, image_w_mm), clamp(y1 + pad, image_h_mm)),
        3: (clamp(x0 - pad, image_w_mm), clamp(y1 + pad, image_h_mm)),
    }
    return corners


def make_scene(
    *,
    image_size: tuple[int, int] = (1280, 720),
    mm_per_px: float = 0.5,
    outline_mm: np.ndarray | None = None,
    holes_mm: list[np.ndarray] | None = None,
    plate_size_mm: tuple[float, float] = (200.0, 120.0),
    plate_center_mm: tuple[float, float] | None = None,
    plate_rotation_deg: float = 0.0,
    plate_color: tuple[int, int, int] = (238, 238, 238),
    background_color: tuple[int, int, int] = (110, 110, 110),
    marker_dict: str = "DICT_4X4_50",
    marker_length_mm: float = 40.0,
    marker_centers_mm: dict[int, tuple[float, float]] | None = None,
    marker_corners_mm: dict[int, np.ndarray] | None = None,
    perspective: float = 0.0,
    lighting_delta: float = 0.0,
    shadow: dict | None = None,
    noise_sigma: float = 0.0,
    seed: int = 0,
    markers_on_plate: bool = False,
    background_texture: float = 0.0,
) -> SyntheticScene:
    """Render a synthetic two-shot scene with known ground truth.

    See module docstring for the coordinate convention and the meaning of the
    robustness knobs (perspective/lighting/shadow/noise). ``marker_corners_mm``
    (id -> (4,2) world mm, TL,TR,BR,BL, possibly rotated, e.g. from
    :func:`place_sheets`) overrides ``marker_centers_mm``.
    """
    rng = np.random.default_rng(seed)
    width_px, height_px = image_size
    image_w_mm = width_px * mm_per_px
    image_h_mm = height_px * mm_per_px

    # --- world -> pixel homography (scale, then optional keystone perspective) ---
    s = 1.0 / mm_per_px
    base = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)
    if perspective:
        dx = perspective * width_px
        src = np.array([[0, 0], [width_px, 0], [width_px, height_px], [0, height_px]],
                       dtype=np.float32)
        dst = np.array([[dx, 0], [width_px - dx, 0], [width_px, height_px], [0, height_px]],
                       dtype=np.float32)
        tilt = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        world_to_px = tilt @ base
    else:
        world_to_px = base

    # --- plate geometry in world mm ---
    if plate_center_mm is None:
        plate_center_mm = (image_w_mm / 2.0, image_h_mm / 2.0)
    if outline_mm is None:
        outline_local = rectangle_outline(*plate_size_mm)
        outline_mm = _transform(outline_local, plate_center_mm, plate_rotation_deg)
    else:
        outline_mm = np.asarray(outline_mm, dtype=np.float64)
    holes_mm = [np.asarray(h, dtype=np.float64) for h in (holes_mm or [])]

    # --- marker layout ---
    dictionary = _aruco_dictionary(marker_dict)
    markers_mm: dict[int, np.ndarray] = {}
    if marker_corners_mm is not None:
        markers_mm = {int(m): np.asarray(c, dtype=np.float64).reshape(4, 2)
                      for m, c in marker_corners_mm.items()}
    else:
        if marker_centers_mm is None:
            marker_centers_mm = _default_marker_centers(outline_mm, marker_length_mm,
                                                        image_w_mm, image_h_mm)
        half = marker_length_mm / 2.0
        for mid, (cx, cy) in marker_centers_mm.items():
            markers_mm[mid] = np.array([[cx - half, cy - half], [cx + half, cy - half],
                                        [cx + half, cy + half], [cx - half, cy + half]],
                                       dtype=np.float64)

    # --- render the empty surface (background + markers) ---
    empty = np.full((height_px, width_px, 3), background_color, dtype=np.uint8)
    # Shared static surface texture (identical in both shots, so it cancels in the diff
    # but gives the camera-moved phase-correlation real features to lock onto — a real
    # work surface is textured; a perfectly flat synthetic one fools the move-check).
    if background_texture > 0:
        tex = rng.normal(0.0, background_texture, (height_px, width_px, 1))
        empty = np.clip(empty.astype(np.float32) + tex, 0.0, 255.0).astype(np.uint8)
    # subtle per-frame sensor noise so it is not perfectly flat
    if noise_sigma > 0:
        empty = _add_noise(empty, noise_sigma * 0.5, rng)
    # Markers on the work surface appear in BOTH frames (so differencing sees them as
    # unchanged); markers ON the plate appear only in the with-plate frame, so they are
    # part of the plate change and get included in the mask (R2.4, the operator's
    # markers-on-plate workflow).
    if not markers_on_plate:
        for mid, corners in markers_mm.items():
            _render_marker(empty, dictionary, mid, corners, world_to_px)

    # --- render the plate frame ---
    plate_img = empty.copy()

    # optional cast shadow (darken an offset silhouette, but not under the plate)
    if shadow:
        offset = np.asarray(shadow.get("offset_mm", (15.0, 15.0)), dtype=np.float64)
        strength = float(shadow.get("strength", 0.4))
        shadow_mask = np.zeros((height_px, width_px), np.uint8)
        _fill_poly(shadow_mask, outline_mm + offset, world_to_px, 255)
        plate_mask_pre = np.zeros((height_px, width_px), np.uint8)
        _fill_poly(plate_mask_pre, outline_mm, world_to_px, 255)
        shadow_only = (shadow_mask > 0) & (plate_mask_pre == 0)
        plate_img[shadow_only] = (plate_img[shadow_only] * (1.0 - strength)).astype(np.uint8)

    # fill the plate, then punch holes back to the empty content (=> "unchanged")
    _fill_poly(plate_img, outline_mm, world_to_px, plate_color)
    for hole in holes_mm:
        hole_mask = np.zeros((height_px, width_px), np.uint8)
        _fill_poly(hole_mask, hole, world_to_px, 255)
        plate_img[hole_mask > 0] = empty[hole_mask > 0]

    # re-draw markers in case the plate/shadow overlapped them (keep them crisp)
    for mid, corners in markers_mm.items():
        _render_marker(plate_img, dictionary, mid, corners, world_to_px)

    # optional global lighting change between shots
    if lighting_delta:
        plate_img = np.clip(plate_img.astype(np.float32) * (1.0 + lighting_delta),
                            0, 255).astype(np.uint8)

    # independent sensor noise per shot
    if noise_sigma > 0:
        plate_img = _add_noise(plate_img, noise_sigma, rng)

    truth = GroundTruth(
        outline_mm=outline_mm,
        holes_mm=holes_mm,
        markers_mm=markers_mm,
        marker_length_mm=marker_length_mm,
        mm_per_px=mm_per_px,
        image_size=image_size,
        world_to_px=world_to_px,
        reference_id=min(markers_mm) if markers_mm else 0,
    )
    return SyntheticScene(empty=empty, plate=plate_img, truth=truth,
                          meta={"marker_dict": marker_dict, "perspective": perspective})


def place_sheets(sheet_set: SheetSet,
                 placements: dict[int, tuple[float, float, float]]) -> dict[int, np.ndarray]:
    """Lay printed sheets on the world plane (Phase 6b test support).

    ``placements``: sheet id -> (theta_deg, tx, ty), rotating the sheet's own layout
    about its origin and then translating (mm). Returns marker id -> (4,2) world mm
    corners, ready for ``make_scene(marker_corners_mm=...)``.
    """
    out: dict[int, np.ndarray] = {}
    for sheet_id, (theta_deg, tx, ty) in placements.items():
        for mid, corners in sheet_set.sheets[sheet_id].items():
            out[mid] = _transform(np.asarray(corners, dtype=np.float64), (tx, ty), theta_deg)
    return out


def _add_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def l_shape_outline(width_mm: float, height_mm: float, notch_frac: float = 0.4) -> np.ndarray:
    """An L-shaped (straight-edged, concave) outline centred on the origin (mm).

    The top-right rectangular block (``notch_frac`` of each side) is removed, giving a
    6-vertex polygon — a non-rectangular case that still satisfies the straight-edge
    assumption.
    """
    w, h = width_mm / 2.0, height_mm / 2.0
    nx, ny = width_mm * notch_frac, height_mm * notch_frac
    return np.array([[-w, -h], [w - nx, -h], [w - nx, -h + ny], [w, -h + ny],
                     [w, h], [-w, h]], dtype=np.float64)


def _inside_by(poly: np.ndarray, x: float, y: float) -> float:
    """Signed distance (mm) from (x,y) to the polygon edge; +ve = inside."""
    contour = poly.astype(np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(x), float(y)), True)


def _random_holes(outline_mm: np.ndarray, rng: np.random.Generator,
                  max_holes: int = 2, clearance: float = 8.0) -> list[np.ndarray]:
    """0–``max_holes`` axis-aligned rectangular holes fully inside the plate."""
    x0, y0 = outline_mm.min(axis=0)
    x1, y1 = outline_mm.max(axis=0)
    holes: list[np.ndarray] = []
    for _ in range(int(rng.integers(0, max_holes + 1))):
        for _try in range(60):
            hw, hh = rng.uniform(15, 40), rng.uniform(15, 40)
            hx = rng.uniform(x0 + hw, x1 - hw)
            hy = rng.uniform(y0 + hh, y1 - hh)
            rect = rectangle_outline(hw, hh) + [hx, hy]
            if all(_inside_by(outline_mm, px, py) > clearance for px, py in rect):
                holes.append(rect)
                break
    return holes


def _place_markers_on_plate(outline_mm: np.ndarray, holes_mm: list[np.ndarray],
                            marker_mm: float, image_w_mm: float, image_h_mm: float,
                            n: int = 4, clearance: float = 10.0
                            ) -> dict[int, tuple[float, float]] | None:
    """Choose ``n`` marker centres on a grid of positions that sit fully ON the plate
    (clear of edges/holes), then farthest-point-select for spread so the markers span
    the plate and stay well separated (reliable ArUco detection). Works for rectangles
    and L-shapes. Returns id→(cx,cy) (ref id 0 = top-left-most), or None if it can't."""
    r = marker_mm / 2.0 * np.sqrt(2.0) + clearance   # circumscribe the square + margin
    min_sep = marker_mm * 1.2                         # keep quiet zones from colliding
    x0, y0 = outline_mm.min(axis=0)
    x1, y1 = outline_mm.max(axis=0)

    def valid(cx: float, cy: float) -> bool:
        if not (r <= cx <= image_w_mm - r and r <= cy <= image_h_mm - r):
            return False
        if _inside_by(outline_mm, cx, cy) < r:
            return False
        return all(_inside_by(h, cx, cy) <= -r for h in holes_mm)  # outside every hole

    step = max(marker_mm * 0.4, 6.0)
    xs = np.arange(x0 + r, x1 - r + 1e-6, step)
    ys = np.arange(y0 + r, y1 - r + 1e-6, step)
    cands = [(float(x), float(y)) for x in xs for y in ys if valid(x, y)]
    if len(cands) < n:
        return None

    pts = np.asarray(cands)
    chosen = [int(np.argmin(pts[:, 0] + pts[:, 1]))]  # top-left-most = reference
    while len(chosen) < n:  # greedy farthest-point => spanning, well-separated
        d = np.min(np.linalg.norm(pts[:, None, :] - pts[chosen][None, :, :], axis=2), axis=1)
        d[chosen] = -1.0
        j = int(np.argmax(d))
        if d[j] < min_sep:
            return None  # cannot place n markers far enough apart on this plate
        chosen.append(j)
    sel = pts[chosen][np.argsort(pts[chosen][:, 0] + pts[chosen][:, 1])]
    return {i: (float(sel[i, 0]), float(sel[i, 1])) for i in range(n)}


def make_random_scene(seed: int | None = None, *, image_size: tuple[int, int] = (1280, 720),
                      mm_per_px: float = 0.5, marker_length_mm: float = 50.0,
                      max_attempts: int = 40) -> SyntheticScene:
    """A randomised, mildly-realistic scene honouring the project assumptions: a flat,
    straight-edged plate (rectangle or L-shape), 0–2 holes, and markers placed ON the
    plate spanning it (clear of edges/holes), with slight perspective/lighting/noise.

    Used by the GUI's "Generate scene". Always returns a valid scene (rectangle
    fallback) so the demo never fails.
    """
    rng = np.random.default_rng(seed)
    img_w_mm, img_h_mm = image_size[0] * mm_per_px, image_size[1] * mm_per_px

    # Plate sizes are bounded so four well-separated markers always fit (reliable
    # detection) yet the rotated plate still fits the frame with a margin.
    for _ in range(max_attempts):
        w = rng.uniform(200.0, min(320.0, img_w_mm * 0.5))
        h = rng.uniform(160.0, min(175.0, img_h_mm * 0.5))
        if rng.random() < 0.5:
            local = rectangle_outline(w, h)
        else:
            local = l_shape_outline(w, h, notch_frac=rng.uniform(0.35, 0.45))
        # rotate about the origin, then place so the rotated bbox fits with a margin
        rotated = _transform(local, (0.0, 0.0), rng.uniform(-15, 15))
        hx = float(np.abs(rotated[:, 0]).max()) + marker_length_mm
        hy = float(np.abs(rotated[:, 1]).max()) + marker_length_mm
        if 2 * hx >= img_w_mm or 2 * hy >= img_h_mm:
            continue  # too large to fit with margin; resample
        outline = rotated + [rng.uniform(hx, img_w_mm - hx), rng.uniform(hy, img_h_mm - hy)]
        holes = _random_holes(outline, rng)
        centers = _place_markers_on_plate(outline, holes, marker_length_mm,
                                          img_w_mm, img_h_mm)
        if centers is None:
            continue
        return make_scene(
            image_size=image_size, mm_per_px=mm_per_px, outline_mm=outline,
            holes_mm=holes, marker_length_mm=marker_length_mm, marker_centers_mm=centers,
            markers_on_plate=True, background_texture=12.0,
            perspective=float(rng.uniform(0.0, 0.03)),
            lighting_delta=float(rng.uniform(-0.015, 0.015)),
            noise_sigma=float(rng.uniform(0.0, 1.0)), seed=int(rng.integers(0, 1_000_000)),
        )

    # Guaranteed fallback: a centred rectangle with one hole.
    outline = _transform(rectangle_outline(220, 160), (img_w_mm / 2, img_h_mm / 2), 0.0)
    holes = [rectangle_outline(40, 40) + [img_w_mm / 2, img_h_mm / 2]]
    centers = _place_markers_on_plate(outline, holes, marker_length_mm,
                                      img_w_mm, img_h_mm)
    return make_scene(image_size=image_size, mm_per_px=mm_per_px, outline_mm=outline,
                      holes_mm=holes, marker_length_mm=marker_length_mm,
                      marker_centers_mm=centers, markers_on_plate=True,
                      background_texture=12.0)
