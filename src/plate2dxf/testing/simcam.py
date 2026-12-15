"""Simulated sweep camera for the scan server (Phase 8d).

Renders a synthetic sweep (:func:`plate2dxf.testing.sweep.make_sweep`) over one of the
:data:`~plate2dxf.testing.plates.PLATES` shapes lying on pots, and answers
``grab(kind, pose_name)`` with the calibration, empty or plate shot of that pose. The
poses form a grid that covers the plate at its top height; the marker sheets lie on
a grid over the plate area (calibration only), so every pose sees several and they chain.

Phase 9a: ``grab_depth`` gives the depth image of the same shot, and the camera sits on a
simulated robot (``table_to_base``, ``camera_in_flange``): :meth:`SimCamera.flange_pose` is
the flange pose the robot reports at a pose, so the hand-eye and the depth scan can be run.

Phase 9b: the simulated robot stands on a track along the shape's x axis. ``track_mm`` gives
the track position per pose (others stand at ``track_ref_mm``); the camera pose of a shot
stays what it is, the flange pose changes with the track. ``sheet_deg`` turns the reference
sheet, and frame W with it, away from the track.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..calib.sheets import SheetSet
from ..cobot.handeye import matrix_to_robot_pose, robot_pose_to_matrix
from .plates import PLATES
from .sweep import CameraPose, DepthDefects, make_sweep, render_depth

HFOV_DEG = 69.0               # D435 colour stream
MARGIN_MM = 80.0              # covered area beyond the plate, at the plate top
OVERLAP = 1.4                 # pose spacing <= OVERLAP * half view: neighbours overlap
SHEET_PITCH_MM = 250.0        # calibration sheets on a grid over the plate area
TILT_DEG = 1.5                # default tilt and yaw range of the poses
# depth like a D435 at about 0.7 m, as far as known before measuring one (Phase 9a)
SIM_DEPTH = DepthDefects(noise_mm=1.0, baseline_mm=50.0, fatten_px=1)


def _transform(rvec, t_mm) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = cv2.Rodrigues(np.asarray(rvec, float))[0], t_mm
    return m


# camera on the flange: 70 mm off the flange axis, looking along it, turned and a little tilted
CAMERA_IN_FLANGE = _transform([0.0, 0.0, math.pi / 2], [0.0, -70.0, 45.0]) \
    @ _transform([math.radians(6.0), 0.0, 0.0], [0.0, 0.0, 0.0])


class SimCamera:
    """``grab(kind, pose_name)`` -> BGR image of a simulated sweep. The plate's outline
    and holes are in frame W (:meth:`truth`); ``top_mm`` = pots + ``thickness_mm``."""

    def __init__(self, shape: str = "holes", top_mm: float = 110.0, thickness_mm: float = 10.0,
                 *, camera_mm: float = 800.0, image_size: tuple[int, int] = (1280, 720),
                 seed: int = 0, tilt_deg: float = TILT_DEG,
                 depth: DepthDefects | None = SIM_DEPTH,
                 pots: list[tuple[float, float, float]] | None = None, min_poses: int = 1,
                 sheet_deg: float = 0.0, track_mm: dict[str, float] | None = None,
                 track_ref_mm: float = 0.0):
        """``tilt_deg``: tilt range of the poses; above the default each pose still aims at
        its own spot on the plate and the yaw keeps the default range (a hand-eye needs poses
        that differ in rotation about two axes).
        ``depth``: None for a camera without depth. ``pots``: ``(x, y, diameter)`` in the
        shape's own coordinates, seen in the depth only. ``min_poses``: a plate that fits in
        fewer views gets extra poses aimed at its centre (a hand-eye needs three).
        ``sheet_deg``: rotation of the reference sheet, so of W, against the shape's axes.
        ``track_mm``: track position per pose name."""
        if shape not in PLATES:
            raise ValueError(f"unknown shape {shape!r}, one of {sorted(PLATES)}")
        if not 0 < thickness_mm <= top_mm < camera_mm - 200:
            raise ValueError("need 0 < thickness_mm <= top_mm < camera_mm - 200")
        from ..cli.make_markers import sheet_set as make_sheet_set

        outline, holes = PLATES[shape]
        w, h = image_size
        t = np.array([1.0, h / w]) * math.tan(math.radians(HFOV_DEG) / 2)
        half, half0 = t * (camera_mm - top_mm), t * camera_mm * 1.05  # at the top, table
        lo, hi = outline.min(0) - MARGIN_MM, outline.max(0) + MARGIN_MM
        n = np.maximum(np.ceil((hi - lo - 2 * half) / (OVERLAP * half)).astype(int) + 1, 1)
        xs, ys = (np.linspace(lo[i] + half[i], hi[i] - half[i], n[i]) if n[i] > 1
                  else np.array([(lo[i] + hi[i]) / 2]) for i in (0, 1))
        shift = half0 + 50 - [xs[0], ys[0]]          # first view starts 50 mm into the table
        sx, sy = (np.arange(lo[i] + 65, hi[i] - 64, SHEET_PITCH_MM) for i in (0, 1))
        spots = [(x, y) for y in sy for x in sx]
        sheets = make_sheet_set(len(spots), 50.0, 2, 30.0, "DICT_4X4_250")
        # a sheet spans 130 mm from its layout origin: centre it on the spot, small
        # rotations; sheet 0 (the reference) square to the shape axes: W is the shape frame
        # shifted by 55 mm (its first marker centre)
        place = {i: (float(sheet_deg) if i == 0 else float((i * 7) % 9 - 4),
                     x + shift[0] - 65.0, y + shift[1] - 65.0) for i, (x, y) in enumerate(spots)}
        rng = np.random.default_rng(seed)
        poses = [CameraPose(x + shift[0], y + shift[1], camera_mm + rng.uniform(-10, 10),
                            *rng.uniform(-tilt_deg, tilt_deg, 3)) for y in ys for x in xs]
        centre = (lo + hi) / 2 + shift
        poses += [CameraPose(*centre, camera_mm + rng.uniform(-10, 10),
                             *rng.uniform(-tilt_deg, tilt_deg, 3))
                  for _ in range(min_poses - len(poses))]
        if tilt_deg > TILT_DEG:
            for q in poses:                      # the optical axis still hits the pose's spot
                q.yaw_deg *= TILT_DEG / tilt_deg  # and the view stays square to the plate
                axis = q.rotation[2]
                q.x, q.y = np.array([q.x, q.y]) - axis[:2] * (q.height - top_mm) / axis[2]
        table = tuple(float(v) for v in np.array([xs[-1], ys[-1]]) + shift + half0 + 50)
        self.sweep = make_sweep(sheet_set=sheets, sheet_placements=place,
                                outline_mm=outline + shift, holes_mm=[q + shift for q in holes],
                                thickness_mm=thickness_mm, base_mm=top_mm - thickness_mm,
                                poses=poses, image_size=image_size, hfov_deg=HFOV_DEG,
                                table_mm=table, seed=seed)
        self.names: list[str] = self.sweep.names
        self.sheet_set: SheetSet = sheets
        self.top_mm, self.thickness_mm = float(top_mm), float(thickness_mm)
        self.depth_defects, self._seed = depth, seed
        self._pots = [(x + shift[0], y + shift[1], d) for x, y, d in pots or []]
        self._depth: dict[tuple[str, str], np.ndarray] = {}
        self.camera_in_flange = CAMERA_IN_FLANGE.copy()
        self.track_ref_mm, self.track_mm = float(track_ref_mm), dict(track_mm or {})
        # the table in front of the robot, 200 mm below its base, z down: the plate centre
        # lies 700 mm from the base axis (as scripts/ursim_b1.py lays it out)
        self.place_robot(0.7, -0.2)

    def place_robot(self, reach_y_m: float, table_z_m: float) -> None:
        """Stand the robot (with the track at ``track_ref_mm``) so that the plate centre lies
        ``reach_y_m`` in front of its base (base -y), the plate's x axis and the track along
        base x, and the table at base z ``table_z_m``."""
        o = self.sweep.truth.outline_mm
        c = (o.min(0) + o.max(0)) / 2
        self.world_to_base = robot_pose_to_matrix(
            [-c[0] / 1000, -reach_y_m + c[1] / 1000, table_z_m, math.pi, 0.0, 0.0])

    def _w_from_world(self) -> np.ndarray:
        tr = self.sweep.truth
        m = _transform([0.0, 0.0, math.radians(-tr.reference_deg)], [0.0, 0.0, 0.0])
        m[:3, 3] = -m[:3, :3] @ [*tr.reference_marker_mm, 0.0]
        return m

    @property
    def table_to_base(self) -> np.ndarray:
        """True 4x4 (mm): frame W -> robot base, with the track at ``track_ref_mm``."""
        return self.world_to_base @ np.linalg.inv(self._w_from_world())

    @table_to_base.setter
    def table_to_base(self, m) -> None:
        self.world_to_base = np.asarray(m, float) @ self._w_from_world()

    @property
    def track_dir_w(self) -> np.ndarray:
        """True direction of the track in W (unit, in the table plane): the shape's x axis."""
        return self._w_from_world()[:2, 0].copy()

    def grab(self, kind: str, pose_name: str) -> np.ndarray:
        shots = {"calib": self.sweep.calib, "empty": self.sweep.empty,
                 "plate": self.sweep.plate}[kind]
        if pose_name not in self.names:
            raise ValueError(f"no simulated pose {pose_name!r}, one of {self.names}")
        return shots[self.names.index(pose_name)].copy()

    def grab_depth(self, kind: str, pose_name: str) -> tuple[np.ndarray, float] | None:
        """Depth of the shot ``grab`` returns: (uint16 image, mm per unit); None without depth.
        The plate shows in a plate scan only; the pots and the table always."""
        if self.depth_defects is None:
            return None
        if pose_name not in self.names:
            raise ValueError(f"no simulated pose {pose_name!r}, one of {self.names}")
        key = ("plate" if kind == "plate" else "empty", pose_name)
        if key not in self._depth:
            tr, i = self.sweep.truth, self.names.index(pose_name)
            size = self.intrinsics()[1]
            plate = key[0] == "plate"
            self._depth[key] = render_depth(
                tr.intrinsics, tr.poses[i], size, tr.outline_mm if plate else None,
                tr.holes_mm, top_mm=self.top_mm, thickness_mm=self.thickness_mm,
                pots=self._pots, defects=self.depth_defects, seed=self._seed + i)
        unit = self.depth_defects.unit_mm
        return np.round(self._depth[key] / unit).astype(np.uint16), unit

    def camera_to_w(self, pose_name: str) -> np.ndarray:
        """True 4x4 (mm): camera frame -> frame W at a pose."""
        q = self.sweep.truth.poses[self.names.index(pose_name)]
        cam = np.eye(4)
        cam[:3, :3], cam[:3, 3] = q.rotation.T, q.centre
        return self._w_from_world() @ cam

    def track_at(self, pose_name: str) -> float:
        """Track position (mm) the robot stands at for a pose."""
        return float(self.track_mm.get(pose_name, self.track_ref_mm))

    def flange_pose(self, pose_name: str) -> list[float]:
        """The flange pose [x, y, z, rx, ry, rz] (m, rad) the simulated robot reports at a
        pose, from ``table_to_base``, ``camera_in_flange`` and the track position of the pose
        (the base has moved along the track, the camera is where the pose puts it)."""
        back = np.eye(4)
        back[:2, 3] = -self.track_dir_w * (self.track_at(pose_name) - self.track_ref_mm)
        return matrix_to_robot_pose(self.table_to_base @ back @ self.camera_to_w(pose_name)
                                    @ np.linalg.inv(self.camera_in_flange))

    def intrinsics(self) -> tuple[np.ndarray, tuple[int, int]]:
        img = self.sweep.calib[0]
        return self.sweep.truth.intrinsics.copy(), (img.shape[1], img.shape[0])

    def truth(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """True outline and holes in frame W, mm."""
        tr = self.sweep.truth
        return tr.to_frame_w(tr.outline_mm), [tr.to_frame_w(h) for h in tr.holes_mm]
