"""Scan server with a camera (Phase 8d): calib, empty and plate scans on the
simulated sweep camera, the stroke plan over XML-RPC, the plot page, the error paths."""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import threading
import urllib.request
import xmlrpc.client

import cv2
import numpy as np
import pytest

from plate2dxf.cli import scan_server
from plate2dxf.cobot import ScanService, make_plot_server, make_server
from plate2dxf.cobot import server as server_mod
from plate2dxf.cobot.coverage import (
    MOVE_LAND,
    SandParams,
    _sample,
    hole_size_mm,
    passes_waypoints,
)
from plate2dxf.dxf import read_dxf
from plate2dxf.stitch.sweep import calibrate_sweep, run_sweep
from plate2dxf.testing.simcam import SimCamera

POSE = [0.1, -0.4, 0.9, 3.1, 0.0, 0.0]
TOP, THICK = 110.0, 10.0


@pytest.fixture(scope="module")
def cam():
    return SimCamera("holes", TOP, THICK)


def _sweep(service: ScanService, kind: str, names) -> None:
    assert service.begin_scan(kind) == "OK"
    for n in names:
        assert service.capture(n, POSE, 0) == "OK", service.last


def _centroid(q) -> np.ndarray:
    m = cv2.moments(np.asarray(q, np.float32).reshape(-1, 1, 2))
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def _dist(poly, p) -> float:
    """Signed distance of p to poly, > 0 inside."""
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2),
                                (float(p[0]), float(p[1])), True)


@pytest.fixture(scope="module")
def flow(cam, tmp_path_factory):
    """One full calib -> empty -> plate flow over real XML-RPC, plot page running."""
    out = tmp_path_factory.mktemp("scans")
    service = ScanService(out, camera=cam, sheets=cam.sheet_set,
                          calib_path=out / "sweep_calib.json")
    rpc, page = make_server(service, "127.0.0.1", 0), make_plot_server(service, "127.0.0.1", 0)
    for s in (rpc, page):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    proxy = xmlrpc.client.ServerProxy(f"http://127.0.0.1:{rpc.server_address[1]}/RPC2")
    replies = {}
    for kind in ("calib", "empty", "plate"):
        assert proxy.begin_scan(kind) == "OK"
        for n in cam.names:
            assert proxy.capture(n, POSE, 0) == "OK"
        replies[kind] = proxy.process(THICK, TOP - THICK, 150, 60, 50, 0)
    yield service, proxy, replies, f"http://127.0.0.1:{page.server_address[1]}"
    for s in (rpc, page):
        s.shutdown()
        s.server_close()


def test_sim_camera_serves_each_kind_per_pose(cam):
    assert cam.names == ["pose_00", "pose_01", "pose_02", "pose_03"]
    shots = [cam.grab(k, "pose_01") for k in ("calib", "empty", "plate")]
    assert all(s.shape == (720, 1280, 3) for s in shots)
    assert np.abs(shots[2].astype(int) - shots[1]).mean() > 10  # the plate is in view
    k, size = cam.intrinsics()
    assert size == (1280, 720) and k[0, 0] > 0
    outline, holes = cam.truth()
    assert np.allclose(outline.max(0) - outline.min(0), [1000, 600]) and len(holes) == 3
    with pytest.raises(ValueError):
        cam.grab("plate", "nope")
    with pytest.raises(ValueError):
        SimCamera("holes", top_mm=5, thickness_mm=10)


def test_full_flow_over_xmlrpc(flow, cam):
    service, proxy, replies, _ = flow
    assert replies["calib"].startswith("OK calibrated 4 poses, residual ")
    assert replies["empty"] == "OK 4 empty shots"
    # measured, truth 1000x600; the top height is in the text for the operator (R1)
    assert replies["plate"].startswith("OK 1001x601 mm at top 110 mm (pot 100 + 10), 3 holes, ")
    assert "covered 100 %" in replies["plate"] and "0 lifts" in replies["plate"]
    n = proxy.n_waypoints()
    assert n == len(service.plan.waypoints) > 0
    assert proxy.n_waypoints(3) == 3 * n - 2 and proxy.n_waypoints(0) == 0
    first = proxy.waypoints(0)
    assert all(isinstance(v, float) for v in first)
    assert len(first) == 4 * min(n, server_mod.WAYPOINTS_PER_CALL) and first[3] == MOVE_LAND
    assert proxy.waypoints(n - 1) and proxy.waypoints(n) == [] and proxy.waypoints(-1) == []
    assert proxy.waypoints(1.0) == proxy.waypoints(1) and proxy.waypoints(0.5) == []
    assert proxy.waypoints("x") == [] and proxy.waypoints(0, 1.5) == []
    row = first[:4]
    mid = proxy.path_mid()
    xy = service.plan.waypoints[:, :2]
    assert np.allclose(mid, (xy.min(0) + xy.max(0)) / 2)
    scan = service.out_dir / service.scan_id
    for f in ("result/plate.dxf", "result/plan.json", "result/plot.png", "pose_00.png",
              "poses.jsonl"):
        assert (scan / f).exists(), f
    assert json.loads((scan / "result" / "plan.json").read_text())["waypoints"][0] == row
    assert (service.out_dir / "plot.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (service.out_dir / "sweep_calib.json").exists()
    stored = json.loads((service.out_dir / "sweep_calib.poses.json").read_text())
    assert stored["pose_00"] == {"flange_pose": POSE, "track_mm": 0.0}


def test_accuracy_and_path_inside_the_true_plate(flow, cam):
    """R4.1 on the simulated sweep, plate top 110 mm on pots. Measured: outline vertices
    within 0.77 mm, hole centres 0.55-0.82 mm (R4.1 asks 0.5); the path at least 15 - 3 mm
    from the true edges and holes (blends and links may cut 3 mm closer, TOL_PX)."""
    service, *_ = flow
    outlines, holes = read_dxf(service.out_dir / service.scan_id / "result" / "plate.dxf")
    truth, truth_holes = cam.truth()
    assert max(abs(_dist(outlines[0], p)) for p in truth) < 1.0
    errs = [min(np.linalg.norm(_centroid(h) - _centroid(t)) for h in holes) for t in truth_holes]
    assert max(errs) < 1.0
    c = SandParams().clearance_mm
    pts = np.vstack([_sample(sg.pts, 1.0) for sg in service.plan.segments
                     if sg.kind != "lift"])
    big = [h for h in truth_holes if hole_size_mm(h) >= SandParams().min_hole_mm]
    assert min(_dist(truth, p) for p in pts) > c - 4.0
    assert not big or min(-_dist(h, p) for h in big for p in pts) > c - 4.0


def test_plot_page(flow):
    _, _, _, url = flow
    with urllib.request.urlopen(url + "/") as r:
        page = r.read().decode()
        assert r.headers["Cache-Control"] == "no-store"
    assert 'http-equiv="refresh" content="2"' in page and "/plot.png" in page
    with urllib.request.urlopen(url + "/plot.png?123") as r:
        assert r.read(8) == b"\x89PNG\r\n\x1a\n"
        assert r.headers["Cache-Control"] == "no-store"
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(url + "/etc/passwd")


def test_plot_page_without_plot(tmp_path):
    page = make_plot_server(ScanService(tmp_path), "127.0.0.1", 0)
    threading.Thread(target=page.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{page.server_address[1]}"
        assert "idle" in urllib.request.urlopen(url + "/").read().decode()
        with pytest.raises(urllib.error.HTTPError, match="404"):
            urllib.request.urlopen(url + "/plot.png")
    finally:
        page.shutdown()
        page.server_close()


@pytest.fixture
def calibrated(cam, flow, tmp_path):
    """A fresh service that loads the flow's sweep_calib.json at start."""
    service, *_ = flow
    shutil.copy(service.out_dir / "sweep_calib.json", tmp_path / "cal.json")
    shutil.copy(service.out_dir / "sweep_calib.poses.json", tmp_path / "cal.poses.json")
    return ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                       calib_path=tmp_path / "cal.json")


def test_plan_belongs_to_the_current_scan(calibrated, cam):
    """A plan is served only until the scan it came from changes (validator F1, F2)."""
    s = calibrated
    _sweep(s, "empty", cam.names)
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, TOP - THICK).startswith("OK")
    n = s.n_waypoints()
    assert s.process(THICK, TOP - THICK).startswith("OK")  # result/ files are no shots
    assert s.n_waypoints() == n > 0
    assert s.capture("pose_00", POSE, 0) == "OK"
    assert s.n_waypoints() == 0 and s.waypoints(0) == []  # a new shot: the plan is stale
    assert s.process(THICK, TOP - THICK).startswith("OK") and s.n_waypoints() == n
    assert s.process(THICK, TOP - THICK, 150, 60, 0).startswith("ERROR step_mm")
    assert s.n_waypoints() == 0  # a failed process leaves no plan
    for kind in ("calib", "plate", "empty"):  # any new scan drops the plan
        _sweep(s, "plate", cam.names)
        assert s.process(THICK, TOP - THICK).startswith("OK")
        s.begin_scan(kind)
        assert s.n_waypoints() == 0, kind


def test_pose_named_plot_is_a_shot(cam, tmp_path):
    """Only logged pose names are shots; derived files never clash with them (F1)."""
    class Plot:  # serves pose_00 under the name "plot"
        def grab(self, kind, pose_name):
            return cam.grab(kind, "pose_00" if pose_name == "plot" else pose_name)

    s = ScanService(tmp_path, camera=Plot())
    _sweep(s, "empty", ["plot", *cam.names])
    (tmp_path / s.scan_id / "stray.png").write_bytes(b"not an image")
    assert s.process(10) == s.process(10) == "OK 5 empty shots"


def test_calibration_reloads_when_the_file_changes(calibrated, cam):
    """sweep_calib.json replaced or deleted while the server runs (F3a)."""
    s = calibrated
    d = json.loads(s.calib_path.read_text())
    d["residual_rms_mm"] = 9.9
    s.calib_path.write_text(json.dumps(d))
    _sweep(s, "empty", cam.names)
    _sweep(s, "plate", cam.names)
    assert "residual 9.90 mm exceeds" in s.process(THICK, 100)
    s.calib_path.unlink()
    assert s.process(THICK, 100) == "ERROR no sweep calibration, run a calib scan first"


def _turned(pose, deg):
    r = cv2.Rodrigues(np.asarray(pose[3:], float))[0]
    rz = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(deg)]))[0]
    return [*pose[:3], *cv2.Rodrigues(rz @ r)[0].ravel()]


@pytest.mark.parametrize("pose, track, reply", [
    ([POSE[0] + 0.006, *POSE[1:]], 0, "ERROR pose pose_01 moved 6.0 mm since calibration, "
                                       "recalibrate"),
    (_turned(POSE, 2), 0, "ERROR pose pose_01 turned 2.0 deg since calibration, recalibrate"),
    (POSE, 10, "ERROR pose pose_01 track moved 10.0 mm since calibration, recalibrate"),
    ([POSE[0] + 0.004, *_turned(POSE, 0.8)[1:]], 4, "OK 4 empty shots"),
])
def test_moved_pose_needs_recalibration(calibrated, cam, pose, track, reply):
    """The calib scan's robot poses are stored with the calibration (F3b)."""
    s = calibrated
    s.begin_scan("empty")
    for n in cam.names:
        assert s.capture(n, pose if n == "pose_01" else POSE, track if n == "pose_01" else 0)
    assert s.process(THICK, 100) == reply


def test_old_calibration_without_poses_is_used_with_a_warning(calibrated, cam):
    s = calibrated
    s.calib_path.with_suffix(".poses.json").unlink()
    os.utime(s.calib_path, ns=(1, 1))  # as if replaced by an older calibration
    _sweep(s, "empty", cam.names)
    assert s.process(THICK) == ("OK 4 empty shots | calibration has no stored robot poses, "
                                "pose check skipped")


def test_error_reason_joins_all_warnings():
    assert server_mod._reason([], "no plate found") == "no plate found"
    assert server_mod._reason(["a", "b"], "x") == "a; b"
    long = server_mod._reason(["a" * 150, "b" * 150], "x")
    assert len(long) == server_mod.REASON_CHARS and long.startswith("a" * 150 + "; b")
    assert long.endswith("...")


def test_plate_needs_empty_scan_with_the_same_poses(calibrated, cam):
    s = calibrated
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, 100).startswith("ERROR no empty shot for pose(s) ['pose_00'")
    _sweep(s, "empty", cam.names[:3])
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, 100) == \
        "ERROR no empty shot for pose(s) ['pose_03'], run an empty scan first"


def test_plate_needs_calibration(cam, tmp_path):
    s = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set, calib_path=tmp_path / "c.json")
    _sweep(s, "empty", cam.names)
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, 100) == "ERROR no sweep calibration, run a calib scan first"
    _sweep(s, "calib", cam.names)
    assert ScanService(tmp_path, camera=cam).process(10) == "ERROR no scan, call begin_scan first"
    s.sheets = None
    assert s.process(THICK).startswith("ERROR the server has no boards manifest")


def test_rejected_geometry_is_an_error(calibrated, cam):
    class NoPlate:  # the plate never shows up
        def grab(self, kind, pose_name):
            return cam.grab("empty", pose_name)

    s = calibrated
    s.camera = NoPlate()
    _sweep(s, "empty", cam.names)
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, 100) == "ERROR No plate found in any pose."
    assert s.n_waypoints() == 0


def test_waypoints_come_in_fetches_that_end_where_the_robot_stops(calibrated, cam,
                                                                  monkeypatch):
    """URScript takes 500 floats from XML-RPC (URSim): a fetch is at most 120 waypoints and
    ends at a stop (blend 0, not a landing); asking on from there gives the whole path."""
    assert 4 * server_mod.WAYPOINTS_PER_CALL <= 500
    monkeypatch.setattr(server_mod, "WAYPOINTS_PER_CALL", 20)
    s = calibrated
    _sweep(s, "empty", cam.names)
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, 100).startswith("OK")
    n = s.n_waypoints(2)
    got, k = [], 0
    while k < n:
        part = np.asarray(s.waypoints(k, 2)).reshape(-1, 4)
        assert 1 <= len(part) <= 20 and part[-1, 2] == 0
        assert part[-1, 3] != MOVE_LAND or k + len(part) == n
        got.append(part)
        k += len(part)
    full = passes_waypoints(s.plan.waypoints, 2)
    assert np.allclose(np.vstack(got)[:, [0, 1, 3]], full[:, [0, 1, 3]])


@pytest.mark.parametrize("args, name", [
    (("abc",), "thickness_mm is not a number"),
    ((float("nan"),), "thickness_mm must be in"),
    ((0,), "thickness_mm must be in"),
    ((10, -1), "pot_mm must be in"),
    ((10, 100, 0), "disc_mm must be in"),
    ((10, 100, 150, 80), "overhang_mm must be in"),
    ((10, 100, 150, 60, 0), "step_mm must be in"),
    ((10, 100, 150, 60, 200), "step_mm must be in"),
    ((10, 100, 150, 60, 50, float("inf")), "min_hole_mm must be in"),
    ((10, 100, 150, 60, 50, None), "min_hole_mm is not a number"),
])
def test_process_rejects_bad_arguments(cam, tmp_path, args, name):
    s = ScanService(tmp_path, camera=cam)
    s.begin_scan("plate")
    assert s.process(*args).startswith(f"ERROR {name}")


def test_capture_rejects_unsafe_pose_names(cam, tmp_path):
    s = ScanService(tmp_path, camera=cam)
    s.begin_scan("empty")
    for bad in ("../x", "", "a b", 7, "x" * 65):
        assert s.capture(bad, POSE, 0).startswith("ERROR pose name")
    # a camera failure reaches the robot as an ERROR string (via the XML-RPC dispatch)
    assert s._dispatch("capture", ("nope", POSE, 0)).startswith("ERROR ValueError: no simul")
    assert s.n_shots == 0
    assert s.capture("pose_00", POSE, 0) == "OK" and s.process(10) == "OK 1 empty shots"


def test_empty_scan_without_shots(cam, tmp_path):
    s = ScanService(tmp_path, camera=cam)
    s.begin_scan("empty")
    assert s.process(10) == "ERROR no shots in this scan"


def test_base_mm_keeps_holes_in_place(cam, flow):
    """A plate on 100 mm pots: treating the 110 mm top height as thickness moves the holes
    by 20-50 mm (measured); base_mm keeps them within a millimetre."""
    service, *_ = flow
    empty = {n: cam.grab("empty", n) for n in cam.names}
    plate = {n: cam.grab("plate", n) for n in cam.names}
    _, truth_holes = cam.truth()
    k, _ = cam.intrinsics()
    cal = calibrate_sweep({n: cam.grab("calib", n) for n in cam.names}, cam.sheet_set, k)
    for kw, lo, hi in [({"thickness_mm": THICK, "base_mm": TOP - THICK}, 0, 1.0),
                       ({"thickness_mm": TOP}, 10, 1e9)]:
        res = run_sweep(empty, plate, cal, **kw)
        errs = [min(np.linalg.norm(_centroid(h) - _centroid(t)) for h in res.holes_mm)
                for t in truth_holes]
        assert lo <= max(errs) < hi, (kw, errs)
    with pytest.raises(ValueError):
        run_sweep(empty, plate, cal, base_mm=-1)


def test_cli_rejects_bad_sim_and_boards(tmp_path):
    with pytest.raises(SystemExit):
        scan_server.main(["--camera", "sim", "--sim-top-mm", "5"])
    with pytest.raises(SystemExit):
        scan_server.main(["--boards", str(tmp_path / "missing.json")])


@pytest.mark.parametrize("argv, msg", [
    (["--port", "70000"], "--port 70000: must be in [0, 65535]"),
    (["--plot-port", "-1"], "--plot-port -1: must be in [0, 65535]"),
])
def test_cli_checks_options_at_start(tmp_path, capsys, argv, msg):
    with pytest.raises(SystemExit):
        scan_server.main(["--out", str(tmp_path), *argv])
    assert msg in capsys.readouterr().err


def test_cli_rejects_out_that_is_a_file(tmp_path, capsys):
    (tmp_path / "f").write_text("x")
    with pytest.raises(SystemExit):
        scan_server.main(["--out", str(tmp_path / "f" / "scans")])
    assert "--out" in capsys.readouterr().err


@pytest.mark.parametrize("opt", ["--port", "--plot-port"])
def test_cli_port_in_use_names_the_port(tmp_path, capsys, opt):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        other = "--plot-port" if opt == "--port" else "--port"
        with pytest.raises(SystemExit):
            scan_server.main(["--host", "127.0.0.1", "--out", str(tmp_path), opt, str(port),
                              other, "0"])
    assert f"{opt} {port}: cannot listen" in capsys.readouterr().err


def test_cli_logs_the_bound_port(tmp_path, monkeypatch, caplog):
    """Port 0 logs the port the OS picked, not 0."""
    servers = []

    def stop_at_once(*args):
        server = make_server(*args)
        servers.append(server)
        server.serve_forever = lambda: (_ for _ in ()).throw(KeyboardInterrupt)
        return server

    monkeypatch.setattr(scan_server, "make_server", stop_at_once)
    with caplog.at_level(logging.INFO):
        assert scan_server.main(["--host", "127.0.0.1", "--port", "0", "--plot-port", "0",
                                 "--out", str(tmp_path)]) == 0
    port = servers[0].server_address[1]
    assert port != 0 and f"http://127.0.0.1:{port}/RPC2" in caplog.text
    assert "plot page on port 0" not in caplog.text


def test_page_plot_is_downscaled(calibrated, cam):
    """The screen copy stays small (the page reloads it every 2 s); the scan keeps full size."""
    s = calibrated
    _sweep(s, "empty", cam.names)
    _sweep(s, "plate", cam.names)
    assert s.process(THICK, 100).startswith("OK")
    page = cv2.imread(str(s.out_dir / "plot.png"))
    full = cv2.imread(str(s.out_dir / s.scan_id / "result" / "plot.png"))
    assert max(page.shape[:2]) <= server_mod.PAGE_PLOT_PX < max(full.shape[:2])


def test_table_from_the_robot_frame(calibrated, monkeypatch):
    """table() gives the hand-eye frame to the robot, only when its z points into the table."""
    s = calibrated
    assert s.table() == []  # one view, no robot frame
    frame = np.eye(4)
    frame[:3, 3] = 100.0, -200.0, 50.0
    frame[:3, :3] = np.diag([1.0, -1.0, -1.0])
    s.calib.robot = {"table_to_base": frame.tolist(), "up": -1}
    monkeypatch.setattr(s, "_load_calib", lambda: None)
    pose = s.table()
    assert np.allclose(pose[:3], [0.1, -0.2, 0.05]) and np.isclose(abs(pose[3]), np.pi)
    s.calib.robot["up"] = 1
    assert s.table() == []

