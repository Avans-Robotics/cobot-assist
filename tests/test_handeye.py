"""The table frame in the robot base, solved from the calibration shots (hand-eye)."""

import cv2
import numpy as np
import pytest

from plate2dxf.cobot.handeye import (
    _t,
    matrix_to_robot_pose,
    robot_pose_to_matrix,
    solve_robot_frame,
)

K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])


def rot(rx, ry, rz):
    return cv2.Rodrigues(np.radians([rx, ry, rz]))[0]


# table frame W: z into the table, like a marker frame seen from above
TABLE_TO_BASE = _t(rot(180, 0, 30), [-410.0, -266.0, -5.0])
CAMERA_IN_FLANGE = _t(rot(0, 23.5, 10), [-23.5, 12.4, 38.7])


def synthetic_calibration(flange_poses):
    """image_to_mm per pose for a camera CAMERA_IN_FLANGE on the flange, table TABLE_TO_BASE."""
    out = {}
    for n, pose in flange_poses.items():
        w2c = np.linalg.inv(CAMERA_IN_FLANGE) @ np.linalg.inv(robot_pose_to_matrix(pose)) \
            @ TABLE_TO_BASE
        out[n] = np.linalg.inv(K @ w2c[:3][:, [0, 1, 3]])
    return out


def flange_looking_down(x, y, z, tilt):
    """Flange above the table, pointing roughly down, tilted about two axes."""
    return matrix_to_robot_pose(_t(rot(180 + tilt[0], tilt[1], tilt[2]), [x, y, z]))


FLANGE = {f"pose_{i:02d}": flange_looking_down(*p) for i, p in enumerate([
    (-150, 250, 560, (10, -5, 0)), (100, 300, 600, (-8, 6, 20)), (0, 150, 450, (5, 10, -15)),
    (-250, 100, 580, (-6, -8, 35)), (200, 120, 590, (12, 4, -30))])}


def test_robot_frame_is_recovered_from_the_calibration():
    frame = solve_robot_frame(synthetic_calibration(FLANGE), K, FLANGE)
    assert np.allclose(frame["table_to_base"], TABLE_TO_BASE, atol=1e-3)
    assert np.allclose(frame["camera_in_flange"], CAMERA_IN_FLANGE, atol=1e-3)
    assert max(frame["residual_mm"].values()) < 0.01
    assert frame["up"] == -1  # the cameras are on the -z side of W
    with pytest.raises(ValueError):
        solve_robot_frame(synthetic_calibration(FLANGE), K, dict(list(FLANGE.items())[:2]))
