"""B1 robot program helpers (Phase 8e): program text, robot messages and the
logged tool path against the plan. The URSim run itself is scripts/ursim_b1.py."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from plate2dxf.cobot.coverage import blended_paths
from plate2dxf.cobot.ursim import (
    LANDING,
    LIFT_OFF,
    ON_PLATE,
    TRAVEL,
    configure,
    diagonals,
    distance_to_polylines,
    fetch_waypoints,
    follow_report,
    parse_messages,
    program,
    rotvec_matrix,
    table_points,
    urscript_value,
)

LIBRARY = Path(__file__).resolve().parents[1] / "ur" / "plate2dxf_sand.script"

# two pieces (x, y, blend, code): a U with two 20 mm blends, then a straight one
WPS = [[100, 100, 0, 0], [300, 100, 20, 1], [300, 200, 20, 1], [100, 200, 0, 1],
       [600, 100, 0, 0], [800, 100, 0, 1]]


def test_urscript_values():
    assert urscript_value(True) == "True"
    assert urscript_value(3) == "3"
    assert urscript_value(2.5) == "2.5"
    assert urscript_value("http://pc:50010/RPC2") == '"http://pc:50010/RPC2"'
    assert urscript_value((0, -0.5, 0.1, math.pi, 0, 0)) == \
        f"p[0.0, -0.5, 0.1, {math.pi!r}, 0.0, 0.0]"
    with pytest.raises(ValueError):
        urscript_value('say "hi"')
    with pytest.raises(ValueError):
        urscript_value([1, 2])


def test_configure_keeps_comments_and_rejects_unknown():
    lib = LIBRARY.read_text()
    out = configure(lib, p2d_url="http://h:1/RPC2", p2d_use_track=True,
                    p2d_table=(0.1, -0.2, -0.3, math.pi, 0, 0), p2d_arm_x_mm=555.0)
    assert re.search(r'^p2d_url = "http://h:1/RPC2"  # scan server on the PC$', out, re.M)
    assert re.search(r"^p2d_use_track = True +# True: the Festo track", out, re.M)
    assert re.search(r"^p2d_table = p\[0.1, -0.2, -0.3, 3.14159\d*, 0.0, 0.0\] +# table plane", out,
                     re.M)
    assert re.search(r"^p2d_arm_x_mm = 555.0 ", out, re.M)
    # only the configuration line changes, not later uses of the name
    assert out.count("p2d_use_track") == lib.count("p2d_use_track")
    assert len(out.splitlines()) == len(lib.splitlines())
    with pytest.raises(ValueError, match="p2d_nope"):
        configure(lib, p2d_nope=1)


def test_library_has_the_documented_calls():
    lib = LIBRARY.read_text()
    for name in ("p2d_track_move", "p2d_track_ready", "p2d_trackpos", "p2d_mirka_on",
                 "p2d_check_params", "p2d_track_wait", "p2d_abort",
                 "p2d_mirka_off", "p2d_begin", "p2d_capture", "p2d_process", "p2d_table_pose",
                 "p2d_check_path", "p2d_accept", "p2d_sand_path"):
        assert re.search(rf"^def {name}\(", lib, re.M), name
    assert "\u2014" not in lib  # no em-dashes
    # URScript: assignments to program variables inside functions need "global x = ..."
    assert not re.search(r"^\s+global \w+\s*$", lib, re.M)


def test_program_indents_library_and_body():
    text = program("p2d_test", "a = 1\n\ndef f():\n  return a\nend", 'textmsg("x")')
    assert text == ('def p2d_test():\n  a = 1\n\n  def f():\n    return a\n  end\n'
                    '  textmsg("x")\nend\n')
    with pytest.raises(ValueError):
        program("bad name", "", "")


def _msg(mtype: int, payload: bytes) -> bytes:
    body = struct.pack(">QbB", 0, -2, mtype) + payload
    return struct.pack(">iB", 5 + len(body), 20) + body


def test_parse_messages_as_seen_in_ursim():
    stream = (
        struct.pack(">iB", 9, 16) + b"\0" * 4          # robot state package: skipped
        + _msg(0, b"plate2dxf: done")
        + _msg(7, b"\0\0\0\0\0\0\0\0\x13PROGRAM_XXX_STOPPEDprobe")
        + _msg(9, b"\0\0\0\x01\0\0\0\x08\0\0\0\x09plate2dxfhello popup")
        + _msg(10, b"\0\0\0\x04\0\0\0\x07index_out_of_range_list:")
        + _msg(6, struct.pack(">iiiBI", 150, 0, 2, 0, 0))
    )
    tail = _msg(0, b"next")[:7]
    msgs, rest = parse_messages(stream + tail)
    assert msgs == [(0, "plate2dxf: done"), (7, "PROGRAM_XXX_STOPPEDprobe"),
                    (9, "plate2dxf: hello popup"), (10, "index_out_of_range_list:4:7"),
                    (6, "C150A0")]
    assert rest == tail
    assert parse_messages(rest + _msg(0, b"next")[7:]) == ([(0, "next")], b"")


def test_rotvec_and_table_points():
    assert np.allclose(rotvec_matrix([0, 0, math.pi / 2]) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(rotvec_matrix([0, 0, 0]), np.eye(3))
    # table z down (rotated pi about base x): table y = -base y, height = -table z
    table = [-0.5, -0.3, -0.2, math.pi, 0, 0]
    tcp = [[-0.4, -0.5, -0.07, math.pi, 0, 0], [-0.4, -0.5, -0.07, math.pi, 0, 0]]
    p = table_points(tcp, table, [1000.0, 1250.0], 1000.0)
    assert np.allclose(p, [[100, 200, -130], [350, 200, -130]])
    # p2d_track_dir -1: a larger trackpos moves the robot towards smaller table x
    p = table_points(tcp, table, [1000.0, 1250.0], 1000.0, track_dir=-1)
    assert np.allclose(p[:, 0], [100, -150])


def test_blended_paths_and_diagonals():
    paths = blended_paths(WPS)
    assert len(paths) == 2
    assert paths[0][0].tolist() == [100, 100] and paths[0][-1].tolist() == [100, 200]
    assert paths[1].tolist() == [[600, 100], [800, 100]]
    # the 90 degree corners are cut by an arc of radius 20: sqrt(2) * 20 - 20 from the corner
    d = distance_to_polylines([[300, 100], [300, 200]], [paths[0]])
    assert np.allclose(d, 20 * (math.sqrt(2) - 1), atol=0.2)
    assert np.allclose(paths[0][:, 0].max(), 300) and (paths[0][:, 1] >= 100).all()
    land, lift = diagonals(WPS, 50.0, 30.0, 130.0)
    assert [s.tolist() for s in land] == [[[50, 100, -160], [100, 100, -130]],
                                          [[550, 100, -160], [600, 100, -130]]]
    # piece 0 ends with a leg towards -x
    assert [s.tolist() for s in lift] == [[[100, 200, -130], [50, 200, -160]],
                                          [[800, 100, -130], [850, 100, -160]]]


def test_fetch_waypoints_joins_the_fetches():
    class Rpc:
        def n_waypoints(self, passes):
            return 5 * passes

        def waypoints(self, k, passes):
            return [float(k), 0.0, 1.0, 1.0] * min(2, 5 * passes - k)

    wp = fetch_waypoints(Rpc(), 2)
    assert wp.shape == (10, 4) and wp[:, 0].tolist() == [0, 0, 2, 2, 4, 4, 6, 6, 8, 8]


def test_distance_to_polylines():
    polys = [np.array([[0, 0], [10, 0]]), np.array([[20, 5]])]
    d = distance_to_polylines([[5, 3], [-4, 3], [20, 9], [12, 0]], polys)
    assert np.allclose(d, [3, 5, 4, 2])


def _even(path, step: float) -> np.ndarray:
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.r_[np.arange(0, d[-1], step), d[-1]]
    return np.c_[np.interp(t, d, path[:, 0]), np.interp(t, d, path[:, 1])]


def _fake_log(offset_y: float = 0.0, stall_s: float = 0.0):
    """A tool path that follows WPS at 130 mm height and 100 mm/s (1 mm per 10 ms sample),
    shifted by offset_y in y; stall_s: it stands that long halfway along the first piece."""
    work = 130.0
    pts, state = [], []
    land, lift = diagonals(WPS, 50.0, 30.0, work)
    for b, path in enumerate(blended_paths(WPS)):
        for a in np.linspace(0, 1, 20):
            pts.append(land[b][0] + a * (land[b][1] - land[b][0]))
            state.append(LANDING)
        on = _even(path, 1.0)
        if b == 0 and stall_s:
            i = len(on) // 2
            on = np.vstack([on[:i], np.repeat(on[i:i + 1], round(stall_s / 0.01), 0), on[i:]])
        for x, y in on:
            pts.append([x, y + offset_y, -work])
            state.append(ON_PLATE)
        pts.append(lift[b][1])
        state.append(LIFT_OFF)
        pts.append([0.0, 0.0, -400.0])
        state.append(TRAVEL)
    return np.arange(len(pts)) * 0.01, np.array(pts, float), np.array(state)


def test_follow_report_measures_deviation():
    t, pts, state = _fake_log()
    rep = follow_report(t, pts, state, WPS, work_h_mm=130.0, land_mm=math.hypot(50, 30),
                        land_deg=math.degrees(math.atan2(30, 50)), speed_mm_s=100.0)
    assert rep["on_plate"]["max_mm"] < 0.01
    assert rep["missed"]["max_mm"] < 2
    assert rep["landing"]["max_mm"] < 0.01 and rep["lift_off"]["max_mm"] < 0.01
    assert rep["height"]["max_mm"] < 0.01
    assert rep["pieces"] == 2
    assert rep["speed"]["in_band"] == 1 and 99 < rep["speed"]["median_mm_s"] < 101
    assert rep["stops"]["longest_s"] < 0.05

    t, pts, state = _fake_log(3.0)
    rep = follow_report(t, pts, state, WPS, work_h_mm=130.0, land_mm=58.3, land_deg=31.0)
    assert 2.9 < rep["on_plate"]["max_mm"] <= 3.0 + 1e-9
    assert "speed" not in rep


def test_follow_report_sees_a_stop_and_slow_speed():
    t, pts, state = _fake_log(stall_s=0.3)
    rep = follow_report(t, pts, state, WPS, work_h_mm=130.0, land_mm=60, land_deg=30,
                        speed_mm_s=100.0)
    assert rep["stops"]["n"] == 1 and 0.25 < rep["stops"]["longest_s"] < 0.35
    assert rep["on_plate"]["max_mm"] < 0.01 and rep["speed"]["in_band"] < 0.98
    t, pts, state = _fake_log()
    rep = follow_report(t, pts, state, WPS, work_h_mm=130.0, land_mm=60, land_deg=30,
                        speed_mm_s=130.0)               # 100 mm/s is 23 % slow
    assert rep["speed"]["in_band"] == 0


def test_follow_report_sees_a_skipped_piece():
    t, pts, state = _fake_log()
    keep = ~((state == ON_PLATE) & (pts[:, 1] > 190))   # never ran the y = 200 leg
    rep = follow_report(t[keep], pts[keep], state[keep], WPS, work_h_mm=130.0, land_mm=60,
                        land_deg=30)
    assert rep["missed"]["max_mm"] > 40


def test_hover_test_program():
    """The .urp for URSim holds both Script (File) nodes; the test runs on the bare flange."""
    import gzip
    import importlib.util
    import xml.etree.ElementTree as ET
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location("hover", scripts / "ursim_hover_test.py")
    hover = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hover)
    root = ET.fromstring(gzip.decompress(hover.urp("t", "lib < 1", "body & more")))
    nodes = root.findall(".//Script[@type='File']/cachedContents")
    assert [n.text for n in nodes] == ["lib < 1", "body & more"]
    test = hover.TEST_SCRIPT.read_text()
    assert 'global p2d_url = "http://192.168.1.10:50000/RPC2"' in test
    code = [ln for ln in test.splitlines() if not ln.startswith("#")]
    assert "set_tcp(p[0, 0, 0, 0, 0, 0])" in code
    assert not [ln for ln in code if ln.startswith("set_payload")]
    assert "global p2d_sand = False" in code and code[-1].startswith("halt")
    assert "p2d_keep_wrist()" in code
    lift = next(i for i, ln in enumerate(code) if ln.startswith("movel("))
    assert code.index("p2d_accept(p2d_test_result)") < lift  # nothing moves before Accept
    assert lift < code.index("p2d_sand_path(p2d_test_speed, p2d_test_force, p2d_test_passes)")


def test_robot_program_per_method():
    """scripts/make_robot_program.py: depth sweeps the plate once and asks no thickness; markers
    keeps the empty sweep and the thickness question."""
    import sys

    sys.path.insert(0, str(LIBRARY.parents[1] / "scripts"))
    from make_robot_program import program as real_program

    poses = [[0, -90, 90, -90, -90, 0], [10, -90, 90, -90, -90, 0], [20, -80, 90, -90, -90, 5]]
    depth = real_program(poses, "http://pc:50000/RPC2", 150, 250, 0)
    markers = real_program(poses, "http://pc:50000/RPC2", 150, 250, 0, method="markers")
    assert 'p2d_begin("empty")' not in depth and "Plate thickness" not in depth
    assert depth.count("p2d_capture(") == 6 and "Remove the sheets, place the plate" in depth
    assert 'p2d_begin("empty")' in markers and "Plate thickness" in markers
    assert markers.count("p2d_capture(") == 9
    skipped = real_program(poses, "http://pc:50000/RPC2", 150, 250, 0, True, (1,))
    assert 'p2d_begin("calib")' not in skipped and skipped.count("p2d_capture(") == 2
    lib = LIBRARY.read_text()
    assert "global p2d_top_mm = p2d_rpc.top()" in lib and "p2d_max_top_mm" in lib
    assert re.search(r"^p2d_lib_version = 4 ", lib, re.M)
    assert depth.index("if p2d_lib_version < 4:") < depth.index("p2d_begin(")
    assert depth.index("p2d_check_path(p2d_test_speed, p2d_test_force, p2d_test_passes)") < \
        depth.index("p2d_accept(") < depth.index("p2d_sand_path(p2d_test_speed, p2d_test_force, "
                                                 "p2d_test_passes)")
    assert "global p2d_sand = False" in depth and "set_tcp(p[0, 0, 0, 0, 0, 0])" in depth
    sand = real_program(poses, "http://pc:50000/RPC2", 20, 150, 0, sand=True, tcp_mm=125,
                        vacuum_do=4)
    assert "global p2d_sand = True" in sand and "set_tcp(p[0, 0, 0.125, 0, 0, 0])" in sand
    assert "global p2d_vacuum_do = 4" in sand and "Force (N), 5 to 30" in sand
    assert sand.index("p2d_vacuum_on()") < sand.index('p2d_begin("calib")')


def test_robot_program_asks_speed_and_force_before_anything_moves():
    """A speed over the limit used to be refused only after the scan. Speed, force and passes
    over the whole plate are asked first, again until within the library's limits (the same
    as p2d_check_params), before the TCP, the vacuum, the track and the first move."""
    import sys

    sys.path.insert(0, str(LIBRARY.parents[1] / "scripts"))
    from make_robot_program import program as real_program

    poses = [[0, -90, 90, -90, -90, 0], [10, -90, 90, -90, -90, 0], [20, -80, 90, -90, -90, 5]]
    speed = "while p2d_test_speed < 1 or p2d_test_speed > p2d_max_speed_mm_s:"
    force = "while p2d_test_force <= 0 or p2d_test_force > p2d_max_force_n:"
    passes = "while p2d_test_passes < 1 or p2d_test_passes > p2d_max_passes:"
    for kw in ({}, {"skip_calib": True}, {"method": "markers"},
               {"sand": True, "tcp_mm": 125, "vacuum_do": 4, "track_range": (350, 4055)}):
        text = real_program(poses, "http://pc:50000/RPC2", 20, 150, 0, **kw)
        moves = [text.index(x) for x in ("set_tcp(", "p2d_vacuum_on()", "p2d_track_start()",
                                         "movej(") if x in text]
        assert text.index(speed) < text.index(force) < text.index(passes) < min(moves)
    lib = LIBRARY.read_text()
    assert "if speed_mm_s < 1 or speed_mm_s > p2d_max_speed_mm_s:" in lib
    assert "if force_n <= 0 or force_n > p2d_max_force_n:" in lib
    assert "if passes < 1 or passes > p2d_max_passes or passes != floor(passes):" in lib
