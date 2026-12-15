"""The UR arm over RTDE for the robot sweep (Phase 8b, demo route A: the PC is in charge).

``ur_rtde`` is the optional ``[robot]`` extra and is only imported when a robot is opened.
Reading joints (``teach``) uses RTDE receive only, which also works in Local mode, so the
operator freedrives from the pendant as usual. Driving needs Remote Control ON: ur_rtde
uploads its control script to the robot.

poses.json (written by ``plate2dxf-sweep teach``): ``{"joints_rad": [[q0..q5], ...]}``, with
``"track_mm": [t0, ...]`` (one track position per pose) when taught with ``--track``.
"""

from __future__ import annotations

import contextlib
import json
import math
import socket
import struct
import time
from pathlib import Path

DEFAULT_SPEED = 0.25  # rad/s, moveJ joint speed
MIN_SPEED, MAX_SPEED = 0.01, 1.0  # rad/s; --speed is refused outside this
ACCEL = 0.5           # rad/s^2
AT_TARGET_RAD = 1e-3  # a move is done when every joint is this close to its target
STALL_S = 10.0        # a move fails when no joint moves for this long (speed slider at 0?)
MAX_JOINT_RAD = 2 * math.pi  # UR joint range is +-360 deg
SAFETY_OK = {1: "normal", 2: "reduced"}  # RTDE safety_mode values that allow motion
ROBOT_RUNNING = 7     # RTDE robot_mode: powered on, brakes released
ROBOT_MISSING_HINT = "robot control needs ur_rtde: pip install -e \".[robot]\""


class RobotError(RuntimeError):
    """The robot stopped, refused a move or is not in a state to move."""


def save_poses(path: str | Path, joints: list[list[float]],
               track_mm: list[float] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {"joints_rad": [list(map(float, q)) for q in joints]}
    if track_mm is not None:
        data["track_mm"] = [float(t) for t in track_mm]
    path.write_text(json.dumps(data, indent=2))
    return path


def load_poses(path: str | Path) -> list[list[float]]:
    data = json.loads(Path(path).read_text())
    joints = data.get("joints_rad") if isinstance(data, dict) else None
    if not joints:
        raise ValueError("no joints_rad list (write it with `plate2dxf-sweep teach`)")
    for i, q in enumerate(joints):
        if not (isinstance(q, list) and len(q) == 6
                and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        and abs(v) <= MAX_JOINT_RAD for v in q)):
            raise ValueError(f"pose {i}: need 6 joint angles in rad within +-2pi, got {q!r}")
    return [[float(v) for v in q] for q in joints]


def dashboard_stop(host: str, port: int = 29999) -> None:
    """Stop whatever program runs, paused ones included (dashboard server, port 29999).

    After a pause on the pendant the ur_rtde script stays paused, ``stopScript`` cannot end
    it, and the next ur_rtde connect then crashes the process (seen on URSim 5.11)."""
    with contextlib.suppress(OSError), socket.create_connection((host, port), timeout=3) as s:
        f = s.makefile("rw")
        f.readline()  # banner
        f.write("stop\n")
        f.flush()
        f.readline()


def flange_from_state(buf: bytes) -> tuple[list[float] | None, bytes]:
    """Flange pose [x, y, z, rx, ry, rz] (m, rad) from primary interface bytes: the last
    robot state package (type 16) with Cartesian info (sub-package 4: TCP pose and TCP
    offset, 12 doubles), and the unparsed rest. None while no such package is complete."""
    import numpy as np

    from .handeye import matrix_to_robot_pose, robot_pose_to_matrix

    pose = None
    while len(buf) >= 5:
        size, kind = struct.unpack(">iB", buf[:5])
        if size < 5:
            raise ValueError(f"bad package size {size}")
        if len(buf) < size:
            break
        pkt, buf = buf[5:size], buf[size:]
        while kind == 16 and len(pkt) >= 5:
            n, sub = struct.unpack(">iB", pkt[:5])
            if n < 5:
                break
            if sub == 4 and n >= 5 + 96 and len(pkt) >= 5 + 96:
                v = struct.unpack(">12d", pkt[5:5 + 96])
                pose = matrix_to_robot_pose(robot_pose_to_matrix(v[:6])
                                            @ np.linalg.inv(robot_pose_to_matrix(v[6:])))
            pkt = pkt[n:]
    if pose is not None and not any(pose[:3]):
        pose = None                              # all zero: no real robot state
    return pose, buf


def read_flange_pose(host: str, port: int = 30001, timeout_s: float = 3.0) -> list[float]:
    """The flange pose now, read from the primary interface: listening only, nothing is sent
    to the robot, and it works in Local mode. The TCP set on the pendant is taken out."""
    buf, end = b"", time.time() + timeout_s
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as s:
            while time.time() < end:
                buf += s.recv(65536)
                pose, buf = flange_from_state(buf)
                if pose is not None:
                    return pose
    except (OSError, ValueError) as exc:
        raise RobotError(f"no robot state from {host}:{port} ({exc})") from exc
    raise RobotError(f"no robot state from {host}:{port} within {timeout_s:g} s")


class URRobot:
    """A UR arm: read joints, and (with ``control``) move to joint targets with moveJ."""

    def __init__(self, host: str, control: bool = True):
        try:
            import rtde_control
            import rtde_receive
        except ImportError as exc:
            raise RobotError(ROBOT_MISSING_HINT) from exc
        try:  # ur_rtde itself waits minutes on an unreachable address
            socket.create_connection((host, 30004), timeout=3).close()
        except OSError as exc:
            raise RobotError(f"no RTDE at {host}:30004 ({exc})") from exc
        self._host = host
        self._rcv = rtde_receive.RTDEReceiveInterface(host)
        self._ctl = None
        if control:
            # ur_rtde's control connect segfaults on a stopped robot: refuse first
            try:
                self.check()
            except RobotError:
                self._rcv.disconnect()
                raise
            dashboard_stop(host)
            self._ctl = rtde_control.RTDEControlInterface(host)
            self._ctl.setTcp([0.0] * 6)  # poses we command and read are flange poses

    def joints(self) -> list[float]:
        return list(self._rcv.getActualQ())

    def flange_pose(self) -> list[float]:
        """Flange in the base frame, [x, y, z, rx, ry, rz] in m and rad (axis-angle):
        forward kinematics with a zero TCP, so the tool set on the pendant does not matter."""
        return list(self._ctl.getForwardKinematics(self.joints(), [0.0] * 6))

    def check(self) -> None:
        if self._rcv.isEmergencyStopped():
            raise RobotError("emergency stop")
        if self._rcv.isProtectiveStopped():
            raise RobotError("protective stop (unlock it on the pendant)")
        mode = self._rcv.getSafetyMode()
        if mode not in SAFETY_OK:
            raise RobotError(f"safety stop (RTDE safety mode {mode})")
        if self._rcv.getRobotMode() != ROBOT_RUNNING:
            raise RobotError("robot not running (power on and release the brakes)")
        if self._ctl is not None and not self._ctl.isProgramRunning():
            raise RobotError("robot control script is not running (stopped or paused on the "
                             "pendant, or Remote Control off?)")

    def move_to(self, q: list[float], speed: float = DEFAULT_SPEED) -> None:
        """moveJ to ``q`` and wait until there."""
        self._move(lambda: self._ctl.moveJ(list(q), speed, ACCEL, True),
                   lambda now_q: max(abs(a - b) for a, b in zip(now_q, q, strict=True))
                   < AT_TARGET_RAD, f"moveJ to {q}")

    def _move(self, start, arrived, what: str) -> None:
        """Start an asynchronous move and wait until ``arrived(joints)``. The poll lets a
        robot stop or Ctrl-C end it (Ctrl-C stops the arm); a blocking move ignores Ctrl-C.
        No fixed timeout (the pendant speed slider scales the move): only a stall fails."""
        self.check()
        if not start():
            raise RobotError(f"{what} refused")
        last_q, last_motion = self.joints(), time.monotonic()
        try:
            while True:
                time.sleep(0.05)
                self.check()
                now_q = self.joints()
                if self._ctl.getAsyncOperationProgress() < 0 and arrived(now_q):
                    return
                if max(abs(a - b) for a, b in zip(now_q, last_q, strict=True)) > 1e-5:
                    last_q, last_motion = now_q, time.monotonic()
                elif time.monotonic() - last_motion > STALL_S:
                    raise RobotError(f"robot not moving for {STALL_S:g} s "
                                     "(speed slider at 0?)")
        except BaseException:
            with contextlib.suppress(Exception):  # the script may already be gone
                self._ctl.stopJ(2.0)
            raise

    def close(self) -> None:
        with contextlib.suppress(Exception):
            if self._ctl is not None:
                self._ctl.stopScript()
                self._ctl.disconnect()
        if self._ctl is not None:
            dashboard_stop(self._host)
        with contextlib.suppress(Exception):
            self._rcv.disconnect()
