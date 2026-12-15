"""Robot sweep driven by the PC (Phase 8b): poses.json, URRobot.move_to, teach and capture."""

import json
import math
import socket
import threading

import numpy as np
import pytest

from plate2dxf.capture import Frame
from plate2dxf.cli import sweep as cli
from plate2dxf.cobot import robot as robot_mod
from plate2dxf.cobot.robot import RobotError, URRobot, dashboard_stop, load_poses, save_poses

Q0 = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
Q1 = [0.3, -1.4, 1.4, -1.6, -1.57, 0.2]


def test_poses_round_trip_and_bad_files_are_refused(tmp_path):
    path = save_poses(tmp_path / "poses.json", [Q0, Q1])
    assert load_poses(path) == [Q0, Q1]
    for bad in ({}, {"joints_rad": []}, {"joints_rad": [[0.0] * 5]},
                {"joints_rad": [[0.0] * 5 + [float("nan")]]}, [Q0],
                {"joints_rad": [[0.0] * 5 + [7.0]]}, {"joints_rad": [[True] + [0.0] * 5]}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_poses(path)


def test_dashboard_stop_sends_stop_and_ignores_a_dead_robot():
    srv = socket.create_server(("127.0.0.1", 0))
    port, got = srv.getsockname()[1], []

    def serve():
        conn, _ = srv.accept()
        with conn, conn.makefile("rw") as f:
            f.write("Connected: Universal Robots Dashboard Server\n")
            f.flush()
            got.append(f.readline())
            f.write("Stopped\n")
            f.flush()

    t = threading.Thread(target=serve)
    t.start()
    dashboard_stop("127.0.0.1", port)
    t.join(5)
    srv.close()
    assert got == ["stop\n"]
    dashboard_stop("127.0.0.1", port)  # nothing listening: no error


class FakeRTDE:
    """rtde_receive + rtde_control stand-in: an async moveJ that moves linearly and arrives
    after ``steps`` polls (``steps`` None: never moves)."""

    def __init__(self, steps=3, stop_at=None):
        self.q, self.target, self.left, self.steps = list(Q0), None, 0, steps
        self.stop_at, self.polls, self.stopped = stop_at, 0, False
        self.start = list(Q0)

    def getActualQ(self):
        return list(self.q)

    def isEmergencyStopped(self):
        return False

    def isProtectiveStopped(self):
        return self.stop_at is not None and self.polls >= self.stop_at

    def isProgramRunning(self):
        return True

    def getSafetyMode(self):
        return 3 if self.isProtectiveStopped() else 1

    def getRobotMode(self):
        return 7

    def moveJ(self, q, speed, accel, asynchronous):
        assert asynchronous and speed == 0.25 and accel == 0.5
        self.start, self.target, self.left = list(self.q), list(q), self.steps or 10**9
        return True

    def getAsyncOperationProgress(self):  # one poll of the move loop
        self.polls += 1
        if self.left > 0 and self.steps:
            self.left -= 1
            f = 1 - self.left / self.steps
            self.q = [a + f * (b - a) for a, b in zip(self.start, self.target, strict=True)]
        return 0 if self.left else -1

    def stopJ(self, a):
        self.stopped = True


def robot_on(fake):
    robot = URRobot.__new__(URRobot)
    robot._rcv = robot._ctl = fake
    return robot


def test_move_to_waits_until_there():
    fake = FakeRTDE()
    robot_on(fake).move_to(Q1, 0.25)
    assert fake.q == Q1 and not fake.stopped


def test_a_slow_move_finishes_and_a_stalled_one_fails(monkeypatch):
    """No fixed timeout: the speed slider may slow a move down; only a stall fails."""
    monkeypatch.setattr(robot_mod, "STALL_S", 0.2)
    fake = FakeRTDE(steps=20)  # 1 s, well over STALL_S
    robot_on(fake).move_to(Q1, 0.25)
    assert fake.q == pytest.approx(Q1)
    fake = FakeRTDE(steps=None)
    with pytest.raises(RobotError, match="not moving"):
        robot_on(fake).move_to(Q1, 0.25)
    assert fake.stopped


def test_control_is_not_connected_to_a_stopped_robot(monkeypatch):
    """ur_rtde's control connect segfaults on a protective-stopped robot: refuse before."""
    import sys
    import types

    fake, made = FakeRTDE(stop_at=0), []
    rcv = types.SimpleNamespace(RTDEReceiveInterface=lambda host: fake)
    ctl = types.SimpleNamespace(RTDEControlInterface=lambda host: made.append(host))
    monkeypatch.setitem(sys.modules, "rtde_receive", rcv)
    monkeypatch.setitem(sys.modules, "rtde_control", ctl)
    monkeypatch.setattr(robot_mod.socket, "create_connection",
                        lambda addr, timeout: types.SimpleNamespace(close=lambda: None))
    fake.disconnect = lambda: None
    with pytest.raises(RobotError, match="protective stop"):
        URRobot("1.2.3.4")
    assert made == []
    URRobot("1.2.3.4", control=False)  # teach only reads: allowed


def test_unreachable_robot_fails_fast():
    pytest.importorskip("rtde_control", reason="needs the robot extra (ur_rtde)")
    with pytest.raises(RobotError, match="no RTDE"):
        URRobot("192.0.2.1")  # TEST-NET: nothing answers


def test_protective_stop_during_a_move_stops_and_raises():
    fake = FakeRTDE(steps=100, stop_at=4)
    with pytest.raises(RobotError, match="protective stop"):
        robot_on(fake).move_to(Q1, 0.25)
    assert fake.stopped and fake.q != Q1


class FakeRobot:
    def __init__(self, fail_on_move=None):
        self.q, self.moves, self.fail_on_move, self.closed = list(Q0), [], fail_on_move, False

    def joints(self):
        return list(self.q)

    def flange_pose(self):
        return [0.1 * self.q[0], 0.2, 0.3, 0.0, 3.14, 0.0]

    def move_to(self, q, speed):
        if len(self.moves) == self.fail_on_move:
            raise RobotError("protective stop")
        self.moves.append((list(q), speed))
        self.q = list(q)

    def close(self):
        self.closed = True


class FakeCamera:
    def __init__(self):
        self.shots, self.closed = 0, False

    def capture(self):
        self.shots += 1
        return Frame(np.full((48, 64, 3), self.shots, np.uint8))

    def intrinsics(self):
        return np.array([[600.0, 0, 32], [0, 600.0, 24], [0, 0, 1]]), (64, 48)

    def close(self):
        self.closed = True


@pytest.fixture
def rig(monkeypatch):
    robot, cam, prompts = FakeRobot(), FakeCamera(), []
    monkeypatch.setattr(cli, "_open_robot", lambda host, control=True: robot)
    monkeypatch.setattr(cli, "_open_camera", lambda: cam)
    monkeypatch.setattr(cli, "SETTLE_S", 0.0)
    monkeypatch.setattr("builtins.input", lambda msg="": prompts.append(msg) or "")
    return robot, cam, prompts


def test_teach_records_joints_until_q(tmp_path, monkeypatch, rig):
    robot, _, _ = rig
    answers = iter(["", "", "q"])

    def answer(msg=""):
        robot.q = [len(msg) / 100] * 6  # a different pose per Enter
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    assert cli.main(["teach", str(tmp_path / "poses.json"), "--robot", "1.2.3.4"]) == 0
    poses = load_poses(tmp_path / "poses.json")
    assert len(poses) == 2 and robot.closed


def test_teach_with_track_asks_the_position_per_pose(tmp_path, monkeypatch, rig):
    """--track: after each Enter the track position is asked; Enter repeats the last, a
    non-number asks again."""
    import json

    answers = iter(["", "1000", "", "", "x", "1400", "q"])
    monkeypatch.setattr("builtins.input", lambda msg="": next(answers))
    assert cli.main(["teach", str(tmp_path / "poses.json"), "--robot", "1.2.3.4",
                     "--track"]) == 0
    data = json.loads((tmp_path / "poses.json").read_text())
    assert data["track_mm"] == [1000.0, 1000.0, 1400.0] and len(data["joints_rad"]) == 3
    assert len(load_poses(tmp_path / "poses.json")) == 3


def test_teach_keeps_the_poses_on_ctrl_c(tmp_path, monkeypatch, rig):
    answers = iter(["", ""])

    def answer(msg=""):
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt from None

    monkeypatch.setattr("builtins.input", answer)
    assert cli.main(["teach", str(tmp_path / "poses.json"), "--robot", "1.2.3.4"]) == 0
    assert len(load_poses(tmp_path / "poses.json")) == 2


def test_capture_run_drives_each_pose_twice_and_logs_robot_poses(tmp_path, rig):
    robot, cam, prompts = rig
    save_poses(tmp_path / "poses.json", [Q0, Q1])
    assert cli.main(["capture", "run", str(tmp_path / "run"), "--robot", "1.2.3.4",
                     "--poses", str(tmp_path / "poses.json"), "--speed", "0.1"]) == 0
    assert [q for q, _ in robot.moves] == [Q0, Q1, Q0, Q1]
    assert {s for _, s in robot.moves} == {0.1}
    assert cam.shots == 4 and cam.closed and robot.closed
    # Enter to go, place the plate, Enter to go: no move before the first Enter
    assert len(prompts) == 3 and "Enter to go" in prompts[0] and "Place the plate" in prompts[1]
    for sub in ("empty", "plate"):
        names = sorted(p.name for p in (tmp_path / "run" / sub).iterdir())
        assert names == ["pose_00.png", "pose_01.png", "robot_poses.json"]
        log = json.loads((tmp_path / "run" / sub / "robot_poses.json").read_text())
        assert log["pose_01"]["joints_rad"] == Q1 and len(log["pose_01"]["flange_pose"]) == 6


def test_capture_calib_with_robot_writes_intrinsics(tmp_path, rig):
    save_poses(tmp_path / "poses.json", [Q0])
    assert cli.main(["capture", "calib", str(tmp_path / "calib"), "--robot", "1.2.3.4",
                     "--poses", str(tmp_path / "poses.json")]) == 0
    assert (tmp_path / "calib" / "intrinsics.json").exists()
    assert (tmp_path / "calib" / "robot_poses.json").exists()


def test_robot_error_stops_the_capture(tmp_path, rig, capsys):
    robot, cam, _ = rig
    robot.fail_on_move = 1
    save_poses(tmp_path / "poses.json", [Q0, Q1])
    assert cli.main(["capture", "run", str(tmp_path / "run"), "--robot", "1.2.3.4",
                     "--poses", str(tmp_path / "poses.json")]) == 1
    assert "protective stop" in capsys.readouterr().out
    assert cam.shots == 1 and len(robot.moves) == 1 and robot.closed and cam.closed


def test_no_camera_is_found_before_the_robot_moves(tmp_path, monkeypatch, rig):
    robot, _, _ = rig

    def no_camera():
        raise ImportError("No module named 'pyrealsense2'")

    monkeypatch.setattr(cli, "_open_camera", no_camera)
    save_poses(tmp_path / "poses.json", [Q0])
    assert cli.main(["capture", "calib", str(tmp_path / "c"), "--robot", "1.2.3.4",
                     "--poses", str(tmp_path / "poses.json")]) == 1
    assert robot.moves == [] and robot.closed


def test_ctrl_c_during_a_pass_stops_with_a_message(tmp_path, rig, capsys):
    robot, cam, _ = rig

    def interrupted(q, speed):
        raise KeyboardInterrupt

    robot.move_to = interrupted
    save_poses(tmp_path / "poses.json", [Q0])
    assert cli.main(["capture", "calib", str(tmp_path / "c"), "--robot", "1.2.3.4",
                     "--poses", str(tmp_path / "poses.json")]) == 1
    assert "stopped: KeyboardInterrupt" in capsys.readouterr().out
    assert robot.closed and cam.closed


def test_capture_rejects_bad_robot_arguments(tmp_path, rig):
    save_poses(tmp_path / "poses.json", [Q0])
    base = ["capture", "run", str(tmp_path), "--robot", "1.2.3.4"]
    for extra in (["--poses", str(tmp_path / "missing.json")],
                  ["--poses", str(tmp_path / "poses.json"), "--speed", "0"],
                  ["--poses", str(tmp_path / "poses.json"), "--speed", "0.001"],
                  ["--poses", str(tmp_path / "poses.json"), "--speed", "nan"],
                  ["--poses", str(tmp_path / "poses.json"), "--speed", "2"]):
        with pytest.raises(SystemExit):
            cli.main(base + extra)
    with pytest.raises(SystemExit):  # a poses.json without --robot
        cli.main(["capture", "run", str(tmp_path), "--poses", str(tmp_path / "poses.json")])


def test_flange_pose_from_the_primary_interface_stream():
    """A robot state package with Cartesian info: TCP pose and TCP offset give the flange."""
    import struct

    from plate2dxf.cobot.robot import flange_from_state

    tcp = [0.4, -0.2, 0.3, math.pi, 0.0, 0.0]            # tool pointing down
    offset = [0.0, 0.0, 0.125, 0.0, 0.0, 0.0]            # 125 mm tool
    cart = struct.pack(">iB", 5 + 96, 4) + struct.pack(">12d", *tcp, *offset)
    other = struct.pack(">iB", 5 + 3, 0) + b"abc"
    state = struct.pack(">iB", 5 + len(other) + len(cart), 16) + other + cart
    version = struct.pack(">iB", 5 + 4, 20) + b"vers"
    pose, rest = flange_from_state(version + state + state[:7])
    assert rest == state[:7]
    assert pose == pytest.approx([0.4, -0.2, 0.425, math.pi, 0.0, 0.0], abs=1e-9)
    assert flange_from_state(version + state[:40]) == (None, state[:40])
    with pytest.raises(ValueError):
        flange_from_state(struct.pack(">iB", 2, 16))
    short = struct.pack(">iB", 5 + 96, 4) + b"\0" * 20           # says 96 bytes, has 20
    assert flange_from_state(struct.pack(">iB", 5 + len(short), 16) + short) == (None, b"")
    zero = struct.pack(">iB", 5 + 96, 4) + b"\0" * 96
    assert flange_from_state(struct.pack(">iB", 5 + len(zero), 16) + zero) == (None, b"")
