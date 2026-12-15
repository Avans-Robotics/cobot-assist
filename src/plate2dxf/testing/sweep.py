"""Synthetic robot sweep (Phase 6c): a 3D table scene seen from N poses.

The camera sits on the robot and visits the same N poses three times: once with marker
sheets on the empty table (one-time calibration), once on the empty table and once with
the plate. Unlike :func:`plate2dxf.testing.synthetic.make_scene` the plate has a real
thickness: its top face is rendered at height ``base_mm + thickness_mm`` and the cut edges
(walls) facing the camera are drawn too, so the parallax correction is exercised. ``base_mm``
lifts the plate off the table (route B1: it lies on pots, Phase 8d).

World frame: mm, x right, y down, z into the table (table at z = 0, the plate top at
z = -thickness, the camera above the table at negative z).

:func:`render_depth` gives the depth image of the same scene (Phase 9a), with the defects of
a stereo depth camera as settings (:class:`DepthDefects`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..calib.sheets import SheetSet
from .synthetic import _add_noise, _aruco_dictionary, _fill_poly, _render_marker, place_sheets


@dataclass
class CameraPose:
    """Camera centre (x, y, height above the table) in world mm, plus small tilts (deg)."""

    x: float
    y: float
    height: float
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    yaw_deg: float = 0.0

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.x, self.y, -self.height])

    @property
    def rotation(self) -> np.ndarray:
        """World -> camera rotation (camera x right, y down, z = viewing direction)."""
        rv = np.radians([self.tilt_x_deg, self.tilt_y_deg, self.yaw_deg])
        return cv2.Rodrigues(rv)[0]


def plane_to_image(k: np.ndarray, pose: CameraPose, z: float = 0.0) -> np.ndarray:
    """Homography from world plane z = ``z`` (mm, x/y) to image pixels."""
    r = pose.rotation
    t = -r @ pose.centre
    return k @ np.column_stack([r[:, 0], r[:, 1], r[:, 2] * z + t])


@dataclass
class SweepTruth:
    outline_mm: np.ndarray                 # world mm
    holes_mm: list[np.ndarray]
    thickness_mm: float
    intrinsics: np.ndarray                 # 3x3 K
    poses: list[CameraPose]
    sheet_placements: dict[int, tuple[float, float, float]]   # sheet -> (deg, tx, ty)
    reference_marker_mm: np.ndarray        # world centre of the reference marker
    reference_deg: float                   # rotation of the reference sheet
    base_mm: float = 0.0                   # plate underside above the table (pots)

    def to_frame_w(self, points_mm: np.ndarray) -> np.ndarray:
        """World mm -> frame W (origin at the reference marker, axes of its sheet)."""
        t = np.radians(-self.reference_deg)
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return (np.asarray(points_mm, float) - self.reference_marker_mm) @ rot.T


@dataclass
class SyntheticSweep:
    names: list[str]                        # pose_00, pose_01, ...
    calib: list[np.ndarray]                 # sheets on the empty table, per pose
    empty: list[np.ndarray]
    plate: list[np.ndarray]
    sheet_set: SheetSet
    truth: SweepTruth
    meta: dict = field(default_factory=dict)


def intrinsics_matrix(image_size: tuple[int, int], hfov_deg: float) -> np.ndarray:
    w, h = image_size
    f = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])


def _table_texture(table_mm: tuple[float, float], tex_mm: float, rng) -> np.ndarray:
    """A smooth, slightly coloured table texture rasterised at ``tex_mm`` per pixel."""
    w, h = int(table_mm[0] / tex_mm) + 1, int(table_mm[1] / tex_mm) + 1
    noise = rng.normal(0.0, 1.0, (h, w, 3)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 4.0)
    noise *= 12.0 / max(float(noise.std()), 1e-6)
    return np.clip(np.float32([105, 112, 118]) + noise, 0, 255).astype(np.uint8)


def _sheet_page(layout: dict[int, np.ndarray], margin_mm: float = 25.0) -> np.ndarray:
    pts = np.vstack(list(layout.values()))
    (x0, y0), (x1, y1) = pts.min(axis=0) - margin_mm, pts.max(axis=0) + margin_mm
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _walls_and_top(image: np.ndarray, k: np.ndarray, pose: CameraPose, outline: np.ndarray,
                   holes: list[np.ndarray], thickness: float, plate_color, wall_color,
                   base: float = 0.0) -> None:
    """Draw the plate in place: walls first, then the top face (painter's order; a wall
    hidden by the solid is covered by the top face or lies under another wall)."""
    h0, ht = plane_to_image(k, pose, -base), plane_to_image(k, pose, -base - thickness)
    ident = np.eye(3)

    def project(h, pts):
        return cv2.perspectiveTransform(np.asarray(pts, float).reshape(-1, 1, 2),
                                        h).reshape(-1, 2)

    if thickness > 0:
        for ring in [outline, *holes]:
            bottom, top = project(h0, ring), project(ht, ring)
            for i in range(len(ring)):
                j = (i + 1) % len(ring)
                quad = np.array([bottom[i], bottom[j], top[j], top[i]])
                _fill_poly(image, quad, ident, wall_color)
    top_mask = np.zeros(image.shape[:2], np.uint8)
    _fill_poly(top_mask, outline, ht, 255)
    for hole in holes:
        hole_mask = np.zeros_like(top_mask)
        _fill_poly(hole_mask, hole, ht, 255)
        top_mask[hole_mask > 0] = 0
    image[top_mask > 0] = plate_color


def make_sweep(
    *,
    sheet_set: SheetSet,
    sheet_placements: dict[int, tuple[float, float, float]],
    outline_mm: np.ndarray,
    holes_mm: list[np.ndarray] | None = None,
    thickness_mm: float = 10.0,
    base_mm: float = 0.0,
    poses: list[CameraPose],
    image_size: tuple[int, int] = (1280, 720),
    hfov_deg: float = 69.0,
    table_mm: tuple[float, float] = (1200.0, 800.0),
    plate_color: tuple[int, int, int] = (225, 225, 228),
    wall_color: tuple[int, int, int] = (175, 178, 182),
    noise_sigma: float = 1.0,
    seed: int = 0,
) -> SyntheticSweep:
    """Render the calibration, empty and plate shots of a sweep with known ground truth.

    ``sheet_placements``: sheet id -> (theta_deg, tx, ty) as in
    :func:`~plate2dxf.testing.synthetic.place_sheets`; only these sheets are on the table
    during calibration. The reference sheet is the lowest placed sheet id.
    """
    rng = np.random.default_rng(seed)
    k = intrinsics_matrix(image_size, hfov_deg)
    tex_mm = 0.25
    texture = _table_texture(table_mm, tex_mm, rng)
    tex_to_world = np.diag([tex_mm, tex_mm, 1.0])
    outline = np.asarray(outline_mm, float)
    holes = [np.asarray(h, float) for h in (holes_mm or [])]
    markers = place_sheets(sheet_set, sheet_placements)
    pages = {b: place_sheets(SheetSet(sheet_set.dictionary, sheet_set.marker_mm,
                                      {b: {-1: _sheet_page(sheet_set.sheets[b])}}),
                             {b: sheet_placements[b]})[-1]
             for b in sheet_placements}
    dictionary = _aruco_dictionary(sheet_set.dictionary)
    w, h = image_size

    names, calib, empty, plate = [], [], [], []
    for i, pose in enumerate(poses):
        h0 = plane_to_image(k, pose, 0.0)
        table = cv2.warpPerspective(texture, h0 @ tex_to_world, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(60, 60, 60))
        cal = table.copy()
        for page in pages.values():
            _fill_poly(cal, page, h0, (245, 245, 245))
        for mid, corners in markers.items():
            _render_marker(cal, dictionary, mid, corners, h0)
        with_plate = table.copy()
        _walls_and_top(with_plate, k, pose, outline, holes, thickness_mm,
                       plate_color, wall_color, base_mm)
        names.append(f"pose_{i:02d}")
        calib.append(_add_noise(cal, noise_sigma, rng) if noise_sigma else cal)
        empty.append(_add_noise(table, noise_sigma, rng) if noise_sigma else table)
        plate.append(_add_noise(with_plate, noise_sigma, rng) if noise_sigma else with_plate)

    ref_sheet = min(sheet_placements)
    ref_marker = min(sheet_set.sheets[ref_sheet])
    truth = SweepTruth(
        outline_mm=outline, holes_mm=holes, thickness_mm=float(thickness_mm),
        base_mm=float(base_mm), intrinsics=k,
        poses=list(poses), sheet_placements=dict(sheet_placements),
        reference_marker_mm=markers[ref_marker].mean(axis=0),
        reference_deg=float(sheet_placements[ref_sheet][0]))
    return SyntheticSweep(names=names, calib=calib, empty=empty, plate=plate,
                          sheet_set=sheet_set, truth=truth)


def demo_sweep(*, thickness_mm: float = 10.0, seed: int = 0,
               image_size: tuple[int, int] = (1280, 720)) -> SyntheticSweep:
    """A 2x2 sweep, calibrated with 8 sheets, over a 900 x 520 mm plate with a cut-out
    corner, a chamfer and three holes: no single pose sees the whole plate. Used by the
    tests and the GUI demo."""
    from ..cli.make_markers import sheet_set as make_sheet_set

    sheets = make_sheet_set(8, 50.0, 2, 30.0, "DICT_4X4_50")
    outline = np.array([[150, 140], [800, 140], [800, 260], [1050, 260], [1050, 600],
                        [1000, 660], [150, 660]], float)
    holes = [np.array([[250, 220], [330, 220], [330, 300], [250, 300]], float),
             np.array([[560, 380], [640, 380], [640, 430], [560, 430]], float),
             np.array([[900, 500], [960, 500], [960, 560], [900, 560]], float)]
    # Sheets 0-3 sit where two neighbouring poses overlap (linking the poses), sheets 4-7
    # in the middle of each view (with only the overlap sheets, each view sees sheets near
    # its edges only and the mapping is off by up to 1.6 mm in the middle of the view).
    placements = {0: (0.0, 535.0, 30.0), 1: (4.0, 60.0, 330.0),
                  2: (-3.0, 1000.0, 330.0), 3: (2.0, 535.0, 630.0),
                  4: (5.0, 300.0, 180.0), 5: (-4.0, 760.0, 170.0),
                  6: (3.0, 300.0, 480.0), 7: (-2.0, 770.0, 470.0)}
    poses = [CameraPose(370, 250, 600, 1.5, -1.0, 0.5),
             CameraPose(830, 250, 610, -1.0, 1.0, -0.8),
             CameraPose(370, 550, 595, 0.8, 1.2, 0.3),
             CameraPose(830, 550, 605, -1.2, -0.7, 1.0)]
    return make_sweep(sheet_set=sheets, sheet_placements=placements, outline_mm=outline,
                      holes_mm=holes, thickness_mm=thickness_mm, poses=poses,
                      image_size=image_size, seed=seed)


# ------------------------------------------------------------------------- depth
@dataclass
class DepthDefects:
    """What a stereo depth camera does to the true depth; all off by default."""

    noise_mm: float = 0.0      # sigma at 500 mm; grows with the distance squared (stereo)
    dropout: float = 0.0       # share of the pixels lost, in blobs
    baseline_mm: float = 0.0   # stereo baseline: no depth in a band left of every raised edge
    fatten_px: int = 0         # near surfaces grow by this many pixels (block matching)
    scale: float = 1.0         # depth scale error: 1.01 reads 1 % too far
    unit_mm: float = 1.0       # the depth values are whole multiples of this


def _occluded(depth: np.ndarray, f_px: float, baseline_mm: float) -> np.ndarray:
    """Pixels of the (left) depth image the right imager does not see: a point at column u
    lands in the right image at u - f b / z, and is hidden when a pixel further right lands
    at or left of it (a nearer surface in between)."""
    u = np.arange(depth.shape[1], dtype=np.float32)[None, :]
    with np.errstate(divide="ignore"):
        ur = np.where(depth > 0, u - f_px * baseline_mm / depth, np.inf).astype(np.float32)
    right_min = np.minimum.accumulate(ur[:, ::-1], axis=1)[:, ::-1]
    hidden = np.zeros(depth.shape, bool)
    hidden[:, :-1] = right_min[:, 1:] <= ur[:, :-1]
    return hidden & (depth > 0)


def render_depth(k: np.ndarray, pose: CameraPose, image_size: tuple[int, int],
                 outline: np.ndarray | None = None, holes: list[np.ndarray] | None = None, *,
                 top_mm: float = 0.0, thickness_mm: float = 0.0,
                 pots: list[tuple[float, float, float]] | None = None,
                 defects: DepthDefects | None = None, seed: int = 0) -> np.ndarray:
    """Depth image (float32, mm along the optical axis, 0 = no data) of the table, the pots
    (``(x, y, diameter)``, as high as the plate's underside) and the plate (``outline`` None:
    no plate), from ``pose``. The plate and the pots are drawn as stacked slices, so their
    walls show too (2 mm steps for the plate, 10 mm for the pots)."""
    w, h = image_size
    r, c = pose.rotation, pose.centre
    kinv = np.linalg.inv(k)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    # world z of the ray direction whose camera z is 1: depth of world plane z0 = (z0 - c_z) / dz
    dz = sum(r[i, 2] * (kinv[i, 0] * u + kinv[i, 1] * v + kinv[i, 2]) for i in range(3))
    dz = np.where(dz > 1e-6, dz, np.nan)          # rays at or above the horizon hit nothing

    def level(height: float) -> np.ndarray:
        return ((-height - c[2]) / dz).astype(np.float32)

    depth = np.zeros((h, w), np.float32)

    def paint(rings_in: list[np.ndarray], rings_out: list[np.ndarray], height: float) -> None:
        mask = np.zeros((h, w), np.uint8)
        hom = plane_to_image(k, pose, -height)
        for ring in rings_in:
            _fill_poly(mask, ring, hom, 255)
        for ring in rings_out:
            cut = np.zeros_like(mask)
            _fill_poly(cut, ring, hom, 255)
            mask[cut > 0] = 0
        new = (mask > 0) & (depth == 0)
        depth[new] = level(height)[new]

    base = top_mm - thickness_mm
    if outline is not None:                       # highest slice first: nearest to the camera
        for z in np.linspace(top_mm, base, int(np.ceil(thickness_mm / 2.0)) + 1):
            paint([np.asarray(outline, float)], [np.asarray(q, float) for q in holes or []], z)
    for x, y, d in pots or []:
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.c_[x + d / 2 * np.cos(t), y + d / 2 * np.sin(t)]
        for z in np.linspace(base, 0.0, int(np.ceil(base / 10.0)) + 1):
            paint([ring], [], z)
    table = level(0.0)
    rest = (depth == 0) & np.isfinite(table)
    depth[rest] = table[rest]

    q = defects or DepthDefects()
    rng = np.random.default_rng(seed)
    if q.fatten_px > 0:                           # the nearest depth in the window wins
        far = np.where(depth > 0, depth, np.float32(1e9))
        n = 2 * q.fatten_px + 1
        depth = np.where(depth > 0, cv2.erode(far, np.ones((n, n), np.uint8)), 0)
    if q.baseline_mm > 0:
        depth[_occluded(depth, float(k[0, 0]), q.baseline_mm)] = 0
    if q.dropout > 0:
        blobs = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 6.0)
        depth[blobs > np.quantile(blobs, 1.0 - q.dropout)] = 0
    valid = depth > 0
    depth = depth * q.scale
    if q.noise_mm > 0:
        depth = depth + rng.normal(size=(h, w)).astype(np.float32) * q.noise_mm \
            * (depth / 500.0) ** 2
    depth = np.round(depth / q.unit_mm) * q.unit_mm
    return np.where(valid & (depth > 0), depth, 0).astype(np.float32)
