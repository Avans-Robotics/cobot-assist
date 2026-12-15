"""Table frame in the robot base frame, from the sweep calibration (Phase 8b, option B).

Each calibration photo gives the camera pose in the table frame W (its image -> table
homography plus the camera intrinsics); the robot logged the flange pose of the same shot.
``cv2.calibrateRobotWorldHandEye`` solves both unknowns at once: W in the base frame and
the camera on the flange. No extra operator step.

Robot poses are [x, y, z, rx, ry, rz] in m and rad (axis-angle); everything here is mm.
The robot frame is stored in sweep_calib.json as a plain dict:
``{"table_to_base": 4x4, "camera_in_flange": 4x4, "up": +-1, "residual_mm": {pose: mm}}``,
``up`` being the sign of W's z axis on the camera side of the table.

A robot on a track (Phase 9b): the base moves along the track, so ``table_to_base`` holds at
one track position, ``track_ref_mm``. Calibration shots at other track positions give the
track's direction in W: ``"track": {"dir": [ux, uy], "scale", "slope", "residual_mm"}``.
The direction is a unit vector in the table plane, pointing where the base goes when the
track position grows. ``scale`` (table mm per track mm, 1 when the track counts mm) and
``slope`` (mm of height per mm of track) are what the shots measured, for checking only:
both are too weakly measured over a few hundred mm to steer by, and scan and sanding use the
same model, so an error in them largely drops out.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

MAX_RESIDUAL_MM = 10.0  # calibrate warns above this camera position mismatch
# The hand-eye needs the flange to turn about two axes. Simulated (validator, 2026-11-10):
# poses within +-1.5 deg (second turn 0.8-1.3 deg) put the tool 23-27 mm off with a 2 mm fit;
# +-5 deg (4.3 deg) within 5 mm. The UR5e calibration of 2026-11-04 turned 10.7 deg.
MIN_TURN_DEG = 4.0


def turn_spread_deg(flange_poses) -> float:
    """How much the flange turns about its second-best axis over the poses (deg): the second
    singular value of the relative rotation vectors of all pose pairs, rms. Turning about one
    axis only leaves the camera's place on the flange partly unknown."""
    rots = [cv2.Rodrigues(np.asarray(p, float)[3:])[0] for p in flange_poses]
    pairs = [cv2.Rodrigues(a.T @ b)[0].ravel() for a, b in itertools.combinations(rots, 2)]
    if len(pairs) < 2:
        return 0.0
    s = np.linalg.svd(np.array(pairs), compute_uv=False)
    return float(np.degrees(s[1] / np.sqrt(len(pairs))))
TRACK_SAME_MM = 3.0     # track positions closer than this to the next are one position


def _t(r: np.ndarray, t) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, np.ravel(t)
    return m


def robot_pose_to_matrix(pose) -> np.ndarray:
    """[x, y, z, rx, ry, rz] (m, rad) -> 4x4 in mm."""
    p = np.asarray(pose, float)
    return _t(cv2.Rodrigues(p[3:])[0], p[:3] * 1000)


def matrix_to_robot_pose(m: np.ndarray) -> list[float]:
    """4x4 in mm -> [x, y, z, rx, ry, rz] (m, rad)."""
    return [*(m[:3, 3] / 1000).tolist(), *cv2.Rodrigues(m[:3, :3])[0].ravel().tolist()]


def table_to_camera(image_to_mm: np.ndarray, k: np.ndarray) -> np.ndarray:
    """4x4 (mm) mapping table points (z = 0 on the table) into the camera frame."""
    a = np.linalg.inv(k) @ np.linalg.inv(image_to_mm)  # ~ [r1 r2 t] up to scale
    a = a / (np.linalg.norm(a[:, 0]) * np.sign(a[2, 2]))  # |r1| = 1, table in front
    r = np.column_stack([a[:, 0], a[:, 1], np.cross(a[:, 0], a[:, 1])])
    u, _, vt = np.linalg.svd(r)
    return _t(u @ vt, a[:, 2])


def solve_robot_frame(image_to_mm: dict[str, np.ndarray], k: np.ndarray,
                      flange_poses: dict[str, list[float]],
                      track_mm: dict[str, float] | None = None) -> dict:
    """Hand-eye over the poses present in both inputs (at least 3, with some rotation).

    ``track_mm`` (track position per pose): the hand-eye uses the poses at the track position
    most of them share (at least 3), the others give the track direction."""
    names = sorted(set(image_to_mm) & set(flange_poses))
    track = {n: float((track_mm or {}).get(n, 0.0)) for n in names}
    groups: list[list[str]] = []          # sorted by position, a new group at a gap
    for n in sorted(names, key=lambda n: track[n]):
        if groups and track[n] - track[groups[-1][-1]] < TRACK_SAME_MM:
            groups[-1].append(n)
        else:
            groups.append([n])
    moved = []
    if len(groups) > 1:
        at_ref = max(groups, key=len)
        moved, names = [n for n in names if n not in at_ref], at_ref
    if len(names) < 3:
        raise ValueError(f"need 3+ poses with a robot pose at one track position, have "
                         f"{len(names)}")
    w2c = [table_to_camera(image_to_mm[n], k) for n in names]
    b2g = [np.linalg.inv(robot_pose_to_matrix(flange_poses[n])) for n in names]
    r_bw, t_bw, r_gc, t_gc = cv2.calibrateRobotWorldHandEye(
        [m[:3, :3] for m in w2c], [m[:3, 3] for m in w2c],
        [m[:3, :3] for m in b2g], [m[:3, 3] for m in b2g])
    base_to_table, flange_to_camera = _t(r_bw, t_bw), _t(r_gc, t_gc)  # wTb, cTg
    table_to_base = np.linalg.inv(base_to_table)
    residual = {}
    for n, w, b in zip(names, w2c, b2g, strict=True):
        predicted = flange_to_camera @ b @ table_to_base
        residual[n] = float(np.linalg.norm(np.linalg.inv(predicted)[:3, 3]
                                           - np.linalg.inv(w)[:3, 3]))
    camera_z = np.mean([np.linalg.inv(w)[2, 3] for w in w2c])
    frame = {"table_to_base": table_to_base.tolist(),
             "camera_in_flange": np.linalg.inv(flange_to_camera).tolist(),
             "up": 1 if camera_z > 0 else -1, "residual_mm": residual,
             "turn_deg": turn_spread_deg([flange_poses[n] for n in names]),
             "track_ref_mm": float(np.mean([track[n] for n in names]))}
    if moved:
        # where the camera was seen, minus where it would be with the track at the reference
        seen = np.array([np.linalg.inv(table_to_camera(image_to_mm[n], k))[:3, 3]
                         for n in moved])
        still = np.array([(base_to_table @ robot_pose_to_matrix(flange_poses[n])
                           @ np.linalg.inv(flange_to_camera))[:3, 3] for n in moved])
        dt = np.array([track[n] - frame["track_ref_mm"] for n in moved])
        per_mm = ((seen - still) * dt[:, None]).sum(axis=0) / (dt ** 2).sum()
        scale = float(np.linalg.norm(per_mm[:2]))
        if scale < 1e-6:
            raise ValueError("the track positions differ but the camera did not move")
        off = np.linalg.norm(seen - still - np.outer(dt, per_mm), axis=1)
        frame["track"] = {"dir": (per_mm[:2] / scale).tolist(), "scale": scale,
                          "slope": float(per_mm[2]),
                          "residual_mm": dict(zip(moved, off.tolist(), strict=True))}
    return frame


def track_shift(frame: dict, track_mm: float) -> np.ndarray:
    """4x4 (mm) in W: where the base has gone from its calibration position with the track at
    ``track_mm``. Raises ValueError when the track moved and its direction is not known."""
    m = np.eye(4)
    if "track_ref_mm" not in frame:      # a calibration from before the track was logged
        return m
    d = float(track_mm) - float(frame["track_ref_mm"])
    if "track" in frame:
        m[:2, 3] = np.asarray(frame["track"]["dir"], float) * d
    elif abs(d) > TRACK_SAME_MM:
        raise ValueError(f"the track stands at {track_mm:.0f} mm, the calibration was made at "
                         f"{frame['track_ref_mm']:.0f} mm: calibrate with shots at two track "
                         "positions")
    return m


def plan_frame(frame: dict | None) -> np.ndarray:
    """4x4: W -> the planning frame, W turned about z so that its x axis runs along the
    track (rows are track strokes). Identity without a track direction."""
    m = np.eye(4)
    if frame and "track" in frame:
        ux, uy = frame["track"]["dir"]
        m[:2, :2] = [[ux, uy], [-uy, ux]]
    return m


def camera_to_table(frame: dict, flange_pose, track_mm: float | None = None) -> np.ndarray:
    """4x4 (mm): camera frame -> table frame W, for a shot taken with the flange at
    ``flange_pose`` (Phase 9a: depth points into W; any pose, not only the calibrated ones)
    and the track at ``track_mm`` (None: where it stood during the calibration)."""
    m = (np.linalg.inv(np.asarray(frame["table_to_base"], float))
         @ robot_pose_to_matrix(flange_pose) @ np.asarray(frame["camera_in_flange"], float))
    return m if track_mm is None else track_shift(frame, track_mm) @ m
