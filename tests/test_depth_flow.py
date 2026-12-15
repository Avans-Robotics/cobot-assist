"""Scan server with the depth method (Phase 9a): calibration, one plate sweep from the
simulated robot's flange poses, the plate top for the robot, the error paths."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from plate2dxf.cli import depth_report, scan_server
from plate2dxf.cobot import ScanService
from plate2dxf.cobot.coverage import SandParams, _sample
from plate2dxf.cobot.handeye import camera_to_table
from plate2dxf.dxf import read_dxf
from plate2dxf.stitch.depth import MAX_RANGE_MM
from plate2dxf.testing.simcam import SimCamera
from test_pipeline_e2e import boundary_deviation
from test_scan_flow import _centroid, _dist

TOP, THICK = 110.0, 10.0


@pytest.fixture(scope="module")
def cam():
    return SimCamera("holes", TOP, THICK, tilt_deg=10.0)


def _sweep(service: ScanService, cam: SimCamera, kind: str, names=None) -> None:
    assert service.begin_scan(kind) == "OK"
    for n in names or cam.names:
        assert service.capture(n, cam.flange_pose(n), 0) == "OK", service.last


@pytest.fixture(scope="module")
def flow(cam, tmp_path_factory):
    """Calibration and one plate sweep, depth method."""
    out = tmp_path_factory.mktemp("scans")
    service = ScanService(out, camera=cam, sheets=cam.sheet_set,
                          calib_path=out / "sweep_calib.json", method="depth")
    replies = {}
    for kind in ("calib", "plate"):
        _sweep(service, cam, kind)
        replies[kind] = service.process(THICK)
    return service, replies


def test_simulated_robot_and_camera_agree(cam):
    frame = {"table_to_base": cam.table_to_base, "camera_in_flange": cam.camera_in_flange}
    for n in cam.names:
        assert np.allclose(camera_to_table(frame, cam.flange_pose(n)), cam.camera_to_w(n),
                           atol=1e-6)
    depth, unit = cam.grab_depth("plate", "pose_00")
    assert depth.dtype == np.uint16 and depth.shape == (720, 1280) and unit == 1.0
    assert cam.grab_depth("empty", "pose_00")[0].max() > depth.min()
    assert SimCamera("small", 10, 10, depth=None).grab_depth("plate", "pose_00") is None


def test_hand_eye_finds_the_simulated_robot(flow, cam):
    """Measured: camera on the flange within 1.3 mm, table in the base within 0.8 mm."""
    service, replies = flow
    assert replies["calib"].startswith("OK calibrated 4 poses")
    frame = service.calib.robot
    off = np.asarray(frame["camera_in_flange"])[:3, 3] - cam.camera_in_flange[:3, 3]
    assert np.linalg.norm(off) < 3.0
    off = np.asarray(frame["table_to_base"])[:3, 3] - cam.table_to_base[:3, 3]
    assert np.linalg.norm(off) < 2.0
    assert len(service.table()) == 6


def test_plate_from_one_sweep_without_empty_scan_or_height(flow, cam):
    """Measured: 1002 x 602 mm for a 1000 x 600 plate, outline within 2.1 mm, hole centres
    2.5 mm, top 111.1 mm for 110; the path at least 9.7 mm from the true edges and holes
    (clearance 15, less the hole error and the 3 mm a blend may cut in, TOL_PX): the outer
    edge pass where it wraps the 50 mm hole 25 mm from the edge."""
    service, replies = flow
    r = replies["plate"]
    assert r.startswith("OK 100") and "(depth, table at +" in r and "3 holes" in r, r
    assert service.top() == pytest.approx(TOP, abs=2.5)
    assert f"at top {round(service.top(), 2):g} mm" in r
    result = service.out_dir / service.scan_id / "result"
    outlines, holes = read_dxf(result / "plate.dxf")
    truth, truth_holes = cam.truth()
    assert boundary_deviation(outlines[0], truth)[0] < 4.0
    errs = [min(np.linalg.norm(_centroid(h) - _centroid(t)) for h in holes) for t in truth_holes]
    assert max(errs) < 4.0
    c = SandParams().clearance_mm
    pts = np.vstack([_sample(q.pts, 1.0) for q in service.plan.segments if q.kind != "lift"])
    assert min(_dist(truth, p) for p in pts) > c - 6.0
    assert min(-_dist(h, p) for h in truth_holes for p in pts) > c - 6.0
    plan = json.loads((result / "plan.json").read_text())
    assert plan["params"]["top_mm"] == pytest.approx(service.top())
    assert abs(plan["params"]["table_mm"]) < 3 and plan["params"]["noise_mm"] < 3
    assert (result / "plot.png").exists() and (service.out_dir / "plot.png").exists()


def test_shots_are_saved_with_depth_and_intrinsics(flow, cam):
    service, _ = flow
    scan = service.out_dir / service.scan_id
    d = cv2.imread(str(scan / "pose_00.depth.png"), cv2.IMREAD_UNCHANGED)
    assert d.dtype == np.uint16 and d.shape == (720, 1280)
    rec = json.loads((scan / "poses.jsonl").read_text().splitlines()[0])
    assert rec["depth_unit_mm"] == 1.0
    k = json.loads((scan / "intrinsics.json").read_text())
    assert k["width"] == 1280 and k["fx"] == pytest.approx(cam.intrinsics()[0][0, 0])


def test_any_poses_will_do_and_empty_scans_are_not_needed(flow, cam):
    service, _ = flow
    _sweep(service, cam, "empty")
    assert service.process(THICK) == "OK 4 empty shots (not needed with depth)"
    # shots renamed and in another order: the flange pose places them, not the name
    assert service.begin_scan("plate") == "OK"
    for n in reversed(cam.names):
        img, depth = cam.grab("plate", n), cam.grab_depth("plate", n)
        service.camera = type("One", (), {"grab": lambda *a, i=img: i,
                                          "grab_depth": lambda *a, d=depth: d,
                                          "intrinsics": cam.intrinsics})()
        assert service.capture(f"shot_{n}", cam.flange_pose(n), 0) == "OK"
    service.camera = cam
    assert service.process(THICK).startswith("OK 100")
    assert service.n_waypoints() > 0 and service.top() == pytest.approx(TOP, abs=2.5)
    assert service.begin_scan("plate") == "OK" and service.top() == 0.0   # the plan is gone


def test_top_offset_shifts_the_measured_top(flow, cam):
    service, _ = flow
    _sweep(service, cam, "plate")
    assert service.process(THICK).startswith("OK")
    measured = service.top()
    service.top_offset_mm = -6.0
    try:
        _sweep(service, cam, "plate")
        reply = service.process(THICK)
    finally:
        service.top_offset_mm = 0.0
    assert service.top() == pytest.approx(measured - 6.0, abs=1e-6)
    assert "offset -6)" in reply


def test_max_depth_reaches_the_depth_scan(flow, cam):
    """The server passes its range to run_depth: one shorter than the plate drops all depth."""
    service, _ = flow
    service.max_depth_mm = 100.0
    try:
        _sweep(service, cam, "plate")
        reply = service.process(THICK)
    finally:
        service.max_depth_mm = MAX_RANGE_MM
    assert reply.startswith("ERROR The shots have almost no depth")


def test_markers_method_reports_the_typed_top(cam, tmp_path):
    service = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                          calib_path=tmp_path / "c.json")
    for kind in ("calib", "empty", "plate"):
        _sweep(service, cam, kind)
        reply = service.process(THICK, TOP - THICK)
    assert "at top 110 mm (pot 100 + 10)" in reply and service.top() == TOP


def test_depth_needs_a_robot_frame_depth_shots_and_a_plate(flow, cam, tmp_path):
    service, _ = flow
    bare = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                       calib_path=tmp_path / "c.json", method="depth")
    _sweep(bare, cam, "plate")
    assert bare.process(THICK).startswith("ERROR no robot frame")
    _sweep(bare, cam, "calib", cam.names[:2])    # two poses: no hand-eye
    assert "OK calibrated 2 poses" in bare.process(THICK)
    _sweep(bare, cam, "plate")
    assert bare.process(THICK).startswith("ERROR no robot frame")

    blind = SimCamera("small", 10, 10, depth=None)
    no_depth = ScanService(tmp_path / "n", camera=blind, sheets=blind.sheet_set,
                           calib_path=service.calib_path, method="depth")
    _sweep(no_depth, blind, "plate")
    assert no_depth.process(THICK) == \
        "ERROR no depth for shot pose_00: this camera needs --method markers"

    assert service.begin_scan("plate") == "OK"   # the table without the plate
    for n in cam.names:
        service.camera = type("Empty", (), {
            "grab": lambda *a, n=n: cam.grab("empty", n),
            "grab_depth": lambda *a, n=n: cam.grab_depth("empty", n),
            "intrinsics": cam.intrinsics})()
        assert service.capture(n, cam.flange_pose(n), 0) == "OK"
    service.camera = cam
    assert service.process(THICK).startswith("ERROR Nothing higher than 20 mm")
    assert service.n_waypoints() == 0 and service.top() == 0.0


def test_unknown_method_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown method"):
        ScanService(tmp_path, method="lidar")


@pytest.mark.parametrize("argv, msg", [
    (["--method", "lidar"], "invalid choice"),
    (["--depth-tol-mm", "0"], "--depth-tol-mm must be a number > 0"),
    (["--min-height-mm", "nan"], "--min-height-mm must be a number > 0"),
    (["--top-offset-mm", "80"], "--top-offset-mm must be a number within +-50"),
    (["--max-depth-mm", "0"], "--max-depth-mm must be a number > 0"),
    (["--max-disagree", "0"], "--max-disagree must be a percentage in (0, 100]"),
    (["--max-disagree", "150"], "--max-disagree must be a percentage in (0, 100]"),
])
def test_cli_checks_the_depth_options(tmp_path, capsys, argv, msg):
    with pytest.raises(SystemExit):
        scan_server.main(["--out", str(tmp_path), *argv])
    assert msg in capsys.readouterr().err


def test_small_plate_gets_enough_poses_for_the_hand_eye(tmp_path):
    """One view covers the 500 x 300 plate; three more aim at it for the hand-eye. Measured
    at 30 mm above the table: outline within 2.1 mm, top 30.8 mm."""
    assert len(SimCamera("small", 30, 10).names) == 1
    cam = SimCamera("small", 30, 10, tilt_deg=10.0, min_poses=4)
    assert len(cam.names) == 4
    service = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                          calib_path=tmp_path / "c.json", method="depth")
    for kind in ("calib", "plate"):
        _sweep(service, cam, kind)
        reply = service.process(THICK)
    assert reply.startswith("OK 50") and "1 holes" in reply, reply
    assert service.top() == pytest.approx(30, abs=2.5)
    outlines, _ = read_dxf(service.out_dir / service.scan_id / "result" / "plate.dxf")
    assert boundary_deviation(outlines[0], cam.truth()[0])[0] < 4.0

    # the same shots without robot or calibration: each alone, the table from its own depth.
    # Measured: 502 x 302 mm, top 29.7 to 30.2 mm, the 30 mm hole 26 to 29 mm
    rep = depth_report.report(service.out_dir / service.scan_id)
    assert rep["mode"] == "camera" and len(rep["shots"]) == 4
    for shot in rep["shots"].values():
        plate = shot["plate"]
        assert plate["ok"] and shot["depth_pct"] > 95
        assert plate["size_mm"] == pytest.approx([500, 300], abs=4)
        assert plate["top_mm"] == pytest.approx(30, abs=1.0)
        assert len(plate["holes"]) == 1
        assert plate["holes"][0]["size_mm"] == pytest.approx([30, 30], abs=5)
    pictures = service.out_dir / service.scan_id / "depth_report"
    assert (pictures / "plate_pose_00.jpg").exists() and (pictures / "pose_03.depth.jpg").exists()


def test_calibration_that_hardly_turns_the_wrist_is_refused_for_depth(tmp_path):
    """Poses within +-1.5 deg: a fit of 0.3 mm rms, yet the tool would land 23 mm off."""
    cam = SimCamera("holes", TOP, THICK, tilt_deg=1.5, min_poses=4)
    service = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                          calib_path=tmp_path / "c.json", method="depth")
    _sweep(service, cam, "calib")
    reply = service.process(THICK)
    assert reply.startswith("OK calibrated") and "turn the wrist too little" in reply
    _sweep(service, cam, "plate")
    reply = service.process(THICK)
    assert reply.startswith("ERROR the calibration poses turn the wrist too little (1.")
    assert len(reply) <= 200 and service.n_waypoints() == 0


def test_thin_plate_is_warned_about(flow, cam):
    service, _ = flow
    _sweep(service, cam, "plate")
    assert "within the depth tolerance" in service.process(5.0)
    _sweep(service, cam, "plate")
    assert "within the depth tolerance" not in service.process(THICK)


def test_plate_lying_on_the_table_is_refused_not_guessed(tmp_path):
    """10 mm above the table at 0.8 m the plate and the table are one level to this depth
    (2.5 mm rms): rejected with the reason. Such plates need --method markers."""
    cam = SimCamera("small", 10, 10, tilt_deg=10.0, min_poses=4)
    service = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                          calib_path=tmp_path / "c.json", method="depth", min_height_mm=5.0)
    for kind in ("calib", "plate"):
        _sweep(service, cam, kind)
        reply = service.process(THICK)
    assert reply.startswith("ERROR") and "Depth noise on the plate" in reply
    assert service.n_waypoints() == 0


def test_depth_report_of_a_robot_scan(flow, cam, capsys):
    """Merged as the server does, plus where each shot alone sees the table and the plate.
    Measured: table 0.9 to 1.3 mm, plate 110.9 to 111.2 mm, spread 0.4 and 0.3 mm."""
    service, _ = flow
    scan = next(p for p in sorted(service.out_dir.iterdir()) if p.name.startswith("plate-"))
    assert depth_report.main([str(scan), "--calib", str(service.calib_path)]) == 0
    rep = json.loads((scan / "depth_report" / "report.json").read_text())
    assert rep["mode"] == "robot" and rep["plate"]["ok"]
    assert rep["plate"]["size_mm"] == pytest.approx([1000, 600], abs=5)
    assert len(rep["plate"]["holes"]) == 3
    assert rep["table_spread_mm"] < 1.5 and rep["plate_spread_mm"] < 1.5
    for shot in rep["shots"].values():
        assert abs(shot["table_mm"]) < 3 and shot["plate_mm"] == pytest.approx(TOP, abs=3)
    assert (scan / "depth_report" / "plate_merged.jpg").exists()
    assert "pictures in" in capsys.readouterr().out


def test_depth_report_refuses_what_is_not_a_depth_scan(flow, tmp_path, capsys):
    service, _ = flow
    for argv in ([str(tmp_path)],
                 [str(next(p for p in service.out_dir.iterdir() if p.name.startswith("calib-"))),
                  "--calib", str(tmp_path / "none.json")]):
        with pytest.raises(SystemExit):
            depth_report.main(argv)
    assert "no poses.jsonl" in capsys.readouterr().err
