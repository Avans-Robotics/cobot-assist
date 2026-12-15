"""Robot on a track (Phase 9b): the track direction from the calibration shots, rows along the
track, the Festo hooks of the robot program and the simulated Festo drive."""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pytest

from plate2dxf.cobot import ScanService
from plate2dxf.cobot.handeye import (
    camera_to_table,
    plan_frame,
    robot_pose_to_matrix,
    solve_robot_frame,
    track_shift,
)
from plate2dxf.cobot.ursim import with_hooks
from plate2dxf.dxf import read_dxf
from plate2dxf.stitch.sweep import calibrate_sweep
from plate2dxf.testing.simcam import SimCamera
from test_pipeline_e2e import boundary_deviation

REPO = Path(__file__).resolve().parents[1]
LIBRARY = REPO / "ur" / "plate2dxf_sand.script"
FESTO = REPO / "ur" / "plate2dxf_hooks_festo.script"
TOP, THICK, REF = 110.0, 10.0, 1000.0
MOVED = {"pose_04": REF + 400.0, "pose_05": REF - 400.0}


@pytest.fixture(scope="module")
def cam():
    """The reference sheet 30 deg off the track (as the sheets lay on 2026-11-04 at 45 deg)."""
    return SimCamera("holes", TOP, THICK, tilt_deg=10.0, min_poses=6, sheet_deg=30.0,
                     track_mm=MOVED, track_ref_mm=REF)


@pytest.fixture(scope="module")
def calib(cam):
    k = cam.intrinsics()[0]
    cal = calibrate_sweep({n: cam.grab("calib", n) for n in cam.names}, cam.sheet_set, k)
    return {n: q.image_to_mm for n, q in cal.poses.items()}, k


def _solve(cam, calib, track=None):
    h, k = calib
    return solve_robot_frame(h, k, {n: cam.flange_pose(n) for n in cam.names},
                             track or {n: cam.track_at(n) for n in cam.names})


def test_track_direction_from_shots_at_two_track_positions(cam, calib):
    """Measured: direction within 0.06 deg, scale 0.9998, fit 0.2 mm."""
    frame = _solve(cam, calib)
    assert frame["track_ref_mm"] == REF
    t = frame["track"]
    err = math.degrees(math.atan2(t["dir"][1], t["dir"][0])
                       - math.atan2(cam.track_dir_w[1], cam.track_dir_w[0]))
    assert abs(err) < 0.3 and t["scale"] == pytest.approx(1.0, abs=0.005)
    assert abs(t["slope"]) < 0.005 and max(t["residual_mm"].values()) < 1.0
    assert sorted(t["residual_mm"]) == sorted(MOVED)
    assert frame["turn_deg"] > 4   # from the four poses at the reference only
    for n in cam.names:            # every shot placed in W, moved or not
        m = camera_to_table(frame, cam.flange_pose(n), cam.track_at(n))
        assert np.linalg.norm(m[:3, 3] - cam.camera_to_w(n)[:3, 3]) < 2.0


def test_one_track_position_gives_no_direction_and_refuses_a_moved_shot(cam, calib):
    still = {n: 250.0 for n in cam.names}
    frame = _solve(cam, calib, still)
    assert "track" not in frame and frame["track_ref_mm"] == 250.0
    assert np.allclose(track_shift(frame, 250.4), np.eye(4))
    with pytest.raises(ValueError, match="the track stands at 400 mm"):
        track_shift(frame, 400.0)
    assert np.allclose(track_shift({"table_to_base": np.eye(4).tolist()}, 999), np.eye(4))
    spread = {n: 100.0 * i for i, n in enumerate(cam.names)}   # no three at one position
    with pytest.raises(ValueError, match="at one track position"):
        _solve(cam, calib, spread)


def test_plan_frame_turns_the_track_onto_x():
    m = plan_frame({"track": {"dir": [math.cos(0.5), math.sin(0.5)]}})
    assert m[:2, :2] @ [math.cos(0.5), math.sin(0.5)] == pytest.approx([1, 0])
    assert np.allclose(plan_frame(None), np.eye(4)) and np.allclose(plan_frame({}), np.eye(4))


@pytest.fixture(scope="module")
def flow(cam, tmp_path_factory):
    out = tmp_path_factory.mktemp("track")
    service = ScanService(out, camera=cam, sheets=cam.sheet_set,
                          calib_path=out / "sweep_calib.json", method="depth")
    replies = {}
    for kind in ("calib", "plate"):
        assert service.begin_scan(kind) == "OK"
        for n in cam.names:
            assert service.capture(n, cam.flange_pose(n), cam.track_at(n)) == "OK"
        replies[kind] = service.process(THICK, 0, 150, 60, 50, 0, 1)   # frame 1: table()
    return service, replies


def test_rows_run_along_the_track_and_the_dxf_stays_in_the_sheet_frame(flow, cam):
    """Measured: track at -30.1 deg to the sheet; outline in W within 2.6 mm."""
    service, replies = flow
    assert re.search(r"track at -30\.\d deg to the sheet, 1\.00\d mm per mm", replies["calib"])
    assert replies["plate"].startswith("OK 1002x602 mm") and "3 holes" in replies["plate"]
    outlines, _ = read_dxf(service.out_dir / service.scan_id / "result" / "plate.dxf")
    assert boundary_deviation(outlines[0], cam.truth()[0])[0] < 4.0
    table = np.asarray(robot_pose_to_matrix(service.table()))
    along = cam.table_to_base[:3, :3] @ [*cam.track_dir_w, 0.0]   # the true track in base
    assert table[:3, 0] @ along > math.cos(math.radians(0.3))
    assert service.track()[0] == REF and service.track()[1] == pytest.approx(1, abs=0.005)
    wp = np.asarray(service.waypoints(0)).reshape(-1, 4)         # the path, in table()
    assert service.n_waypoints() == len(wp) > 0
    mid = service.path_mid()
    assert abs(mid[0] - wp[:, 0].mean()) < 200 and abs(mid[1] - wp[:, 1].mean()) < 200


def test_a_taught_plane_program_gets_rows_in_the_sheet_frame(flow, cam):
    """frame 0 (no p2d_load_table): the rows follow the sheet's x, which is 30 deg off."""
    service, _ = flow
    assert service.begin_scan("plate") == "OK"
    for n in cam.names:
        assert service.capture(n, cam.flange_pose(n), cam.track_at(n)) == "OK"
    assert service.process(THICK).startswith("OK")
    assert service.n_waypoints() > 0
    assert service.plan.angle_deg not in (0.0, 90.0)   # rows follow the plate, 30 deg off W


def test_without_a_track_direction_the_frame_is_the_sheet(cam, tmp_path):
    service = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                          calib_path=tmp_path / "c.json", method="depth")
    assert service.track() == []
    for kind in ("calib", "plate"):
        assert service.begin_scan(kind) == "OK"
        for n in cam.names[:4]:
            assert service.capture(n, cam.flange_pose(n), cam.track_at(n)) == "OK"
        reply = service.process(THICK)
    assert "track at" not in service.calib_text and service.track() == [REF, 0.0]
    assert reply.startswith("OK")
    assert service.begin_scan("plate") == "OK"
    n = cam.names[4]                               # a shot with the track moved
    assert service.capture(n, cam.flange_pose(n), cam.track_at(n)) == "OK"
    assert service.process(THICK).startswith("ERROR the track stands at 1400 mm")


@pytest.mark.parametrize("factor, used", [(1.05, True), (1.5, False)])
def test_a_track_that_counts_wrong_is_warned_about_or_refused(cam, tmp_path, factor, used):
    service = ScanService(tmp_path, camera=cam, sheets=cam.sheet_set,
                          calib_path=tmp_path / "c.json", method="depth")
    assert service.begin_scan("calib") == "OK"
    for n in cam.names:   # the robot reports more track travel than there was
        t = REF + factor * (cam.track_at(n) - REF)
        assert service.capture(n, cam.flange_pose(n), t) == "OK"
    reply = service.process(THICK)
    assert "check the track position signal" in reply
    assert ("track at" in reply) == used and (service.track()[1] > 0) == used
    assert ("direction not used" in reply) != used


def test_track_positions_a_little_apart_are_one_position(cam, calib):
    """trackpos is whole mm: the same place may read 999, 1000 or 1001."""
    jitter = {n: cam.track_at(n) + d for n, d in zip(cam.names, [0, 1, -1, 0.6, 0, 0],
                                                       strict=True)}
    frame = _solve(cam, calib, jitter)
    assert sorted(frame["residual_mm"]) == cam.names[:4] and "track" in frame


# ------------------------------------------------------------------------ robot side
HOOKS = ("p2d_track_start", "p2d_track_move", "p2d_track_ready", "p2d_trackpos",
         "p2d_track_lag")


def _section(text: str) -> str:
    return re.search(r"^# --- track hooks.*?^# --- end of the track hooks ---\n", text,
                     re.M | re.S).group(0)


def test_festo_hooks_replace_the_simulated_ones():
    lib, festo = LIBRARY.read_text(), FESTO.read_text()
    for part in (_section(lib), festo):
        defined = set(re.findall(r"^def (p2d_track_\w+|p2d_trackpos)\(", part, re.M))
        assert defined == set(HOOKS), defined
    out = with_hooks(lib, festo)
    assert "p2d_sim_track_mm" not in _section(out) and "p2d_festo_thread" in out
    assert with_hooks(lib) == lib
    with pytest.raises(ValueError):
        with_hooks("no hooks here", festo)


def test_abort_stops_in_place_away_from_the_plate_and_lifts_in_the_table_frame():
    lib = LIBRARY.read_text()
    abort = lib[lib.index("def p2d_abort("):lib.index("# Wait until the track stands")]
    assert abort.index("if p2d_state == 0:") < abort.index("movel(")
    assert "get_actual_tcp_pose(), p[0, 0, -p2d_safe_mm" not in abort   # not along the tool
    assert "rel[2] - p2d_safe_mm / 1000" in abort                       # up in the table frame
    assert "frame = 1" in lib and "p2d_min_hole_mm, frame)" in lib


def test_festo_hooks_send_the_urcap_protocol():
    festo = FESTO.read_text()
    assert 'p2d_festo_port = 59898' in festo
    assert '"|Absolute|false"' in festo and 'modbus_get_signal_status("trackpos")' in festo
    assert "socket_read_byte_list(3" in festo
    # URScript evaluates both sides of "and": a question must not sit in a condition with others
    assert not re.search(r"and .*request_boolean_from_primary_client", festo)
    assert "—" not in festo
    assert 'p2d_festo_wait(15, "Enable")' in festo and "p2d_festo_home_wait()" in festo


def _fake_festo():
    spec = importlib.util.spec_from_file_location("fake_festo",
                                                  REPO / "sim" / "ursim" / "fake_festo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_simulated_drive_ramps_stops_on_target_and_reports_status():
    drive = _fake_festo().Drive(1000.0, accel=500.0, homed=True)
    drive.enabled, drive.target, drive.speed = True, 1300.0, 100.0
    assert drive.status() & (1 << 4) and not drive.status() & (1 << 2)
    t, top = 0.0, 0.0
    while drive.moving() and t < 10:
        drive.step(0.002)
        top, t = max(top, drive.v), t + 0.002
    assert drive.pos == pytest.approx(1300.0) and top == pytest.approx(100.0)
    assert t == pytest.approx(300 / 100 + 100 / 500, abs=0.05)   # cruise + one ramp
    assert drive.status() == (1 << 2) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 12)


def test_festo_ready_waits_for_the_track_not_only_the_answer():
    # the URCap's answer may come
    # while the track still runs, so ready also needs "trackpos" settled near the target
    festo = FESTO.read_text()
    move = festo[festo.index("def p2d_track_move("):festo.index("def p2d_track_ready(")]
    ready = festo[festo.index("def p2d_track_ready("):festo.index("def p2d_trackpos(")]
    assert "p2d_festo_target_mm = x_mm" in move and "p2d_festo_near_s = 0" in move
    assert "not p2d_festo_busy and p2d_festo_near_s >= p2d_festo_settle_s" in ready
    watch = festo[festo.index("thread p2d_festo_watch("):festo.index("def p2d_festo_wait(")]
    assert "p2d_festo_busy" not in watch   # the lag is measured while the track runs


def test_simulated_drive_can_answer_a_move_before_the_track_stops():
    import socket
    import threading

    mod = _fake_festo()
    drive = mod.Drive(1000.0, accel=500.0, homed=True)
    drive.enabled = True
    a, b = socket.socketpair()
    threading.Thread(target=mod.serve, args=(b, drive, True), daemon=True).start()
    a.settimeout(2.0)
    a.sendall(b"Move|1300000|40|Variable|Absolute|false\n")
    assert a.recv(3) == bytes([1, 0, 0]) and drive.moving()   # nothing stepped the drive yet
    a.close()


def test_real_test_program_with_track_positions_and_the_festo_library(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys

    poses = [{"q": [0, -90, 90, -90, -90, 0], "track_mm": 1000},
             {"q": [10, -90, 90, -90, -90, 0], "track_mm": 1400},
             {"q": [20, -80, 90, -90, -90, 5], "track_mm": 600.5}]
    (tmp_path / "poses.json").write_text(json.dumps(poses))
    out = tmp_path / "t.script"
    subprocess.run([sys.executable, str(REPO / "scripts" / "make_robot_program.py"),
                    str(tmp_path / "poses.json"), "--url", "http://pc:50000/RPC2",
                    "--out", str(out), "--track", "--track-range", "400", "3900",
                    "--tcp-mm", "125"], check=True,
                   capture_output=True)
    text = out.read_text()
    assert text.count("p2d_track_goto(1400.0, 100.0)") == 2       # calib and plate sweep
    assert text.count("p2d_track_goto(600.5, 100.0)") == 2
    assert text.index("p2d_track_start()") < text.index('p2d_begin("calib")')
    assert "global p2d_use_track = True" in text and "p2d_track_max_mm = 3900.0" in text
    lib = (tmp_path / "plate2dxf_sand.script").read_text()
    assert "p2d_festo_thread" in lib and "p2d_sim_track_mm" not in _section(lib)
    base = [sys.executable, str(REPO / "scripts" / "make_robot_program.py"),
            str(tmp_path / "poses.json"), "--url", "http://pc:50000/RPC2", "--out",
            str(tmp_path / "p.script")]
    no_track = subprocess.run(base, capture_output=True, text=True)
    assert no_track.returncode != 0 and "need --track" in no_track.stderr
    (tmp_path / "poses.json").write_text(json.dumps([poses[0]["q"], *poses[1:]]))
    mixed = subprocess.run([*base, "--track"], capture_output=True, text=True)
    assert mixed.returncode != 0 and "every pose a track_mm" in mixed.stderr


MIRKA = REPO / "ur" / "plate2dxf_hooks_mirka.script"


def test_mirka_hooks_replace_the_logging_ones_and_use_the_urcap():
    lib, mirka = LIBRARY.read_text(), MIRKA.read_text()
    out = with_hooks(lib, mirka=mirka)
    assert out.count("def p2d_mirka_on():") == 1 and "p2d_mirka_daemon" in out
    assert "127.0.0.1:40464" in mirka and 'send_start_tool("")' in mirka
    assert "send_stop_tool()" in mirka and "(p2d_mirka_rpm - 4000) / 6000" in mirka
    # the running flag the hooks read is defined before them
    assert out.index("p2d_mirka_running = False") < out.index("thread p2d_mirka_guard")
    with pytest.raises(ValueError, match="mirka hooks"):
        with_hooks("no hooks", mirka=mirka)


def test_library_sand_mode_safety_parts():
    lib = LIBRARY.read_text()
    for fn in ("def p2d_run_part(", "def p2d_check_part("):   # a lost plan stops, not crashes
        body = lib[lib.index(fn):lib.index("\nend\n", lib.index(fn))]
        assert "if m < 1:" in body
    run = lib[lib.index("def p2d_run_part("):lib.index("def p2d_sand_path(")]
    assert "p2d_fetch_path(k, passes)" in run and "p2d_rpc." not in run  # under the watchdog
    # one tool speed, the PC's blend; only computing between two movep keeps the blends
    assert "movep(p2d_pose_at(x, y, h, p2d_park_mm), a=p2d_acc, v=v, r=b)" in run
    assert "if b < 0.001:" in run              # a blend under 1 mm is a runtime error
    assert not any(x in run for x in ("sync()", "sleep(", "movel("))
    fetch = lib[lib.index("def p2d_fetch_path("):lib.index("def p2d_check(")]
    assert fetch.index("p2d_rpc_waiting = True") < fetch.index("p2d_rpc.waypoints(k, passes)")
    contact = lib[lib.index("def p2d_find_contact("):]
    assert "held >= 3" in contact and "t > 0.2" in contact
    fail = lib[lib.index("def p2d_fail("):lib.index("end\n", lib.index("def p2d_fail("))]
    assert "p2d_tool_off()" in fail                    # every halt stops the Mirka first
    land = lib[lib.index("def p2d_land("):lib.index("def p2d_lift(")]
    assert "p2d_trackpos()" in land and "t = p2d_park_mm" in land  # the track parks once
    order = [land.index(x) for x in ("zero_ftsensor()", "p2d_find_contact(",
                                     "if p2d_spin_land:")]
    assert order == sorted(order)                      # the touch first, Mirka off, both ways
    i = land.index("if p2d_spin_land:")
    spin, standing = land[i:land.index("    else:\n", i)], land[land.index("    else:\n", i):]
    assert standing.index("force_mode(") < standing.index("p2d_tool_on()")
    # spinning: Mirka on above the plate, then the diagonal down, then force mode
    order = [spin.index(x) for x in ("p2d_tool_on()", "movel(p2d_pose_at(x_mm, y_mm, h, t)",
                                     "force_mode(")]
    assert order == sorted(order) and "movel(p2d_pose_at(x0, y0, h + p2d_land_rise()" in spin
    lift = lib[lib.index("def p2d_lift("):lib.index("def p2d_run_part(")]
    assert lift.index("p2d_tool_off()") < lift.index("end_force_mode()")
    assert lift.index("end_force_mode()") < lift.index("movel(") < lift.rindex("p2d_tool_off()")
    assert "p2d_spin_land = False" in lib and "p2d_spin_lift = False" in lib   # off by default
    check = lib[lib.index("def p2d_check_path("):lib.index("def p2d_accept(")]
    assert check.index("global p2d_park_mm = p2d_track_for(mid[0])") < check.index(
        "p2d_check_part(")                             # reach checked where the track parks


def test_robot_program_reads_the_teach_file(tmp_path):
    """The file `plate2dxf-sweep teach` writes, with and without track positions."""
    import json
    import subprocess
    import sys

    from plate2dxf.cobot.robot import save_poses

    q = [[0.0, -1.57, 1.57, -1.57, -1.57, 0.0], [0.2, -1.5, 1.5, -1.6, -1.57, 0.1]]
    cmd = [sys.executable, str(REPO / "scripts" / "make_robot_program.py"),
           str(tmp_path / "poses.json"), "--url", "http://pc:50000/RPC2",
           "--out", str(tmp_path / "t.script")]
    save_poses(tmp_path / "poses.json", q)
    subprocess.run(cmd, check=True, capture_output=True)
    text = (tmp_path / "t.script").read_text()
    assert "movej([0.0, -1.57, 1.57, -1.57, -1.57, 0.0]" in text   # rad -> deg -> rad
    assert "p2d_track_goto" not in text
    save_poses(tmp_path / "poses.json", q, [1000.0, 1400.0])
    no_track = subprocess.run(cmd, capture_output=True, text=True)
    assert no_track.returncode != 0 and "need --track" in no_track.stderr
    subprocess.run([*cmd, "--track", "--tcp-mm", "125"], check=True, capture_output=True)
    assert "p2d_track_goto(1400.0, 100.0)" in (tmp_path / "t.script").read_text()
    (tmp_path / "poses.json").write_text(json.dumps({"joints_rad": q, "track_mm": [1.0]}))
    bad = subprocess.run(cmd, capture_output=True, text=True)
    assert bad.returncode != 0 and "not a poses file" in bad.stderr


def test_robot_program_for_a_full_sanding_cell(tmp_path):
    import json
    import subprocess
    import sys

    (tmp_path / "poses.json").write_text(json.dumps([[0, -90, 90, -90, -90, 0]] * 3))
    cmd = [sys.executable, str(REPO / "scripts" / "make_robot_program.py"),
           str(tmp_path / "poses.json"), "--url", "http://pc:50000/RPC2",
           "--out", str(tmp_path / "t.script")]
    for flags in (["--sand"], ["--mirka"], ["--sand", "--tcp-mm", "0"]):
        bad = subprocess.run([*cmd, *flags], capture_output=True, text=True)
        assert bad.returncode != 0 and "TCP" in bad.stderr, flags
    subprocess.run([*cmd, "--sand", "--tcp-mm", "125", "--mirka", "--vacuum-do", "4"],
                   check=True, capture_output=True)
    lib = (tmp_path / "plate2dxf_sand.script").read_text()
    assert "p2d_mirka_daemon" in lib and "p2d_festo_thread" not in lib
    text = (tmp_path / "t.script").read_text()
    assert "global p2d_sand = True" in text and "global p2d_spin_land = False" in text
    subprocess.run([*cmd, "--sand", "--tcp-mm", "125", "--spin-land", "--spin-lift"],
                   check=True, capture_output=True)
    text = (tmp_path / "t.script").read_text()
    assert "global p2d_spin_land = True" in text and "global p2d_spin_lift = True" in text


def _festo_pair(drive, **opt):
    """A connection to the simulated URCap's command handler (``serve``) over a socketpair."""
    import socket
    import threading

    mod = _fake_festo()
    mod.OPT.update(opt)
    a, b = socket.socketpair()
    threading.Thread(target=mod.serve, args=(b, drive), daemon=True).start()
    a.settimeout(2.0)
    return mod, a


def test_simulated_urcap_closes_without_an_answer_on_a_line_it_cannot_parse():
    # position and speed must be whole numbers and a line needs six fields: else the
    # connection closes without a status byte
    for line in (b"Move|1300000|46.51163|Variable|Absolute|false\n",
                 b"Move|1300000.5|40|Variable|Absolute|false\n",
                 b"Move|1300000|40|Variable|Absolute\n"):
        drive = _fake_festo().Drive(1000.0, accel=500.0, homed=True)
        drive.enabled = True
        _, a = _festo_pair(drive)
        a.sendall(line)
        assert a.recv(3) == b"" and not drive.moving()
        a.close()


def test_simulated_urcap_answers_a_true_line_at_once_and_clears_a_left_over_answer():
    drive = _fake_festo().Drive(1000.0, accel=500.0, homed=True)
    mod, a = _festo_pair(drive, stale=2)
    a.sendall(b"Get Position|0|0|Get|Absolute|true\n")
    assert a.recv(3) == bytes([1, 0, 0]) and mod.OPT["stale"] == 0
    a.sendall(b"Enable|100000|20|Enable|Absolute|false\n")
    assert a.recv(3) == bytes([1, 0, 0]) and drive.enabled
    a.close()
    # without the flush the left-over 2 answers the Enable
    _, a = _festo_pair(_fake_festo().Drive(1000.0, accel=500.0, homed=True), stale=2)
    a.sendall(b"Enable|100000|20|Enable|Absolute|false\n")
    assert a.recv(3) == bytes([2, 0, 0])
    a.close()


def test_simulated_urcap_times_out_an_enable_without_load_supply_and_a_long_homing():
    drive = _fake_festo().Drive(1000.0, accel=500.0, homed=True)
    drive.ready = False
    _, a = _festo_pair(drive, stale=0, enable_timeout=0.2)
    a.sendall(b"Enable|100000|20|Enable|Absolute|false\n")
    assert a.recv(3) == bytes([2, 0, 0]) and not drive.enabled
    assert not drive.status() & (1 << 12)
    a.close()
    drive = _fake_festo().Drive(1000.0, accel=500.0, homed=False)
    _, a = _festo_pair(drive, server_timeout=0.3)
    a.sendall(b"Home|100000|20|Home|Absolute|false\n")
    assert a.recv(3) == bytes([3, 0, 0]) and drive.homing   # the drive homes on
    a.close()
    _fake_festo().OPT.update(server_timeout=130.0)


def test_festo_client_stays_clear_of_the_urcap_failures():
    festo = FESTO.read_text()
    thread = festo[festo.index("thread p2d_festo_thread("):festo.index("# Once per control")]
    # a fresh connection per command, closed after its answer; refused: error 9
    assert thread.index("socket_close(") < thread.index("socket_open(") < \
        thread.index("socket_send_string(cmd")
    assert thread.count("socket_close(") == 2 and "p2d_festo_error = 9" in thread
    # only the flush sends a line with "true"; every command ends in "false", whole numbers
    assert festo.count("|true") == 1 and '"Get Position|0|0|Get|Absolute|true"' in festo
    send = festo[festo.index("def p2d_festo_send("):festo.index("def p2d_festo_put(")]
    assert "pct = floor(pct + 0.5)" in send and "floor(pos_mm * 1000 + 0.5)" in send
    assert "if p2d_festo_busy:" in send                     # never a second command
    # before anything moves: server, drive link and load supply checked, left-over cleared
    start = festo[festo.index("def p2d_track_start("):festo.index("def p2d_festo_home_wait(")]
    assert start.index("p2d_festo_preflight()") < start.index('p2d_festo_send("Enable"')
    pre = festo[festo.index("def p2d_festo_preflight("):festo.index("def p2d_festo_await_bit(")]
    assert pre.index("p2d_festo_flush()") < pre.index("sts == 0") < pre.index("[12]")
    assert festo.count('modbus_set_signal_update_frequency("trackpos", p2d_festo_hz)') == 1
    # homing waits on the drive's bits, past the URCap's 130 s answer 3, then flushes
    home = festo[festo.index("def p2d_festo_home_wait("):festo.index("# Start moving the track")]
    assert "p2d_festo_error == 3" in home and "b[7] and not b[4]" in home
    assert home.rstrip().endswith("p2d_festo_flush()\nend")
    # every failure names its cause and the fix without a restart
    why = festo[festo.index("def p2d_festo_why("):festo.index("def p2d_festo_check(")]
    assert why.count("p2d_festo_fix") == 3 and "Never Connect alone" in festo
    assert "p2d_abort(p2d_festo_why(e))" in festo
    # whole on the pendant: textmsg cuts at 255 characters, "plate2dxf: halt: " included
    fix = re.search(r'p2d_festo_fix = "([^"]*)"', festo).group(1)
    msgs = [m + fix for m in re.findall(r'str_cat\("([^"]*)", p2d_festo_fix\)', festo)]
    msgs += re.findall(r'(?:p2d_fail\(|return |await_bit\(8, 2, )"([^"]*)"', festo)
    assert len(msgs) >= 10 and max(len(m) for m in msgs) <= 255 - len("plate2dxf: halt: ")
