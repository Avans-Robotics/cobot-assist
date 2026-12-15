"""URSim end to end of the B1 sanding program (Phase 8e, docs/robot-design.md).

Starts the scan server here with the simulated camera, powers on URSim and sends
ur/plate2dxf_sand.script with a test body: calib, empty and plate sweep (one taught pose
per simulated camera pose), process, path check, auto accept, then the sanding in hover
mode, without and with the (simulated) track. The TCP pose, the simulated track position
and the program state are logged over RTDE; the tool path in the table frame is compared
with the plan the server made.

    docker compose -f sim/ursim/docker-compose.yml up -d
    python scripts/ursim_b1.py --shape holes --modes notrack track
    python scripts/ursim_b1.py --shape holes --modes unreachable   # the path check halts
    python scripts/ursim_b1.py --modes negative   # fake plans and bad settings: checks halt
    python scripts/ursim_b1.py --method markers   # empty and plate sweep, taught table plane

--method depth (default, Phase 9a): the arm goes to the flange poses of the simulated
camera, the table frame comes from the hand-eye of the calib sweep (p2d_load_table) and the
plate from the depth of one sweep. The report then also holds the tool path against the true
plate ("true": calibration and scan errors included).

Track (Phase 9b), with the depth method: two of the calibration and scan poses stand at other
track positions, so the PC finds the track direction and plans in its frame;
--sheet-deg turns the reference sheet away from the track. Mode "festo" swaps in the Festo
hooks (ur/plate2dxf_hooks_festo.script) and starts sim/ursim/fake_festo.py inside the URSim
container (--container): the socket commands and the Modbus position of the track.

Sand mode (Phase 9c), arm only: URSim has no plate to touch, so mode "sand" declares contact
at the measured top (p2d_contact_sim_mm) and runs force mode with 0.001 N (nothing pushes
back); it checks the order: contact, Mirka on, path, Mirka off, lift-off. "nocontact" looks
for the plate without the simulated contact: the program must lift off and stop before the
Mirka starts. "stall": the PC stops answering a path fetch while the disc is on the plate
(fetches of 10 waypoints): the watchdog must stop the Mirka and the program. "sandtrack":
"sand" with the track parked by the program.

Needs the [robot] extra (ur_rtde). Prints one JSON report per mode; exit code 0 when
every mode passes (deviation on the plate <= --max-dev mm, no plan point missed by more,
tool speed on the plate within 20 % of --speed away from the planned stops, no standstill
on the plate longer than 0.2 s; for "unreachable": halted by the path check before any
landing; for the negative cases: halted with the expected text, tool not moved).
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from plate2dxf.cobot import ScanService, make_plot_server, make_server
from plate2dxf.cobot import server as server_mod
from plate2dxf.cobot.handeye import matrix_to_robot_pose, plan_frame
from plate2dxf.cobot.ursim import (
    LANDING,
    LIFT_OFF,
    configure,
    dashboard,
    fetch_waypoints,
    follow_report,
    parse_messages,
    power_on,
    program,
    send_program,
    table_points,
    urscript_value,
    with_hooks,
)
from plate2dxf.testing.simcam import SimCamera

REPO = Path(__file__).resolve().parents[1]
LIBRARY = REPO / "ur" / "plate2dxf_sand.script"
FESTO_HOOKS = REPO / "ur" / "plate2dxf_hooks_festo.script"
FAKE_FESTO = REPO / "sim" / "ursim" / "fake_festo.py"
TRACK_SHOT_MM = 300.0     # depth: two poses stand this far to either side of TRACK_REF_MM
SAND_Q = [1.57, -1.6, 1.6, -1.57, -1.57, 0.0]  # arm in front of the base: where it sands
TRACK_MODES = ("track", "festo", "sandtrack")
SAND_MODES = {"sand": 0.001, "sandtrack": 0.001, "nocontact": 20.0, "stall": 0.001}  # force, N
TOUCH_MM = 30.0           # p2d_touch_mm: sand mode works this far above the top in URSim
STALL_S = 8.0             # "stall": the PC answers a fetch this late (watchdog at 5 s)
STALL_CHUNK = 10          # "stall": waypoints per fetch, so the robot fetches on the plate
MAX_STOP_S = 0.2          # longest standstill on the plate
MIN_IN_BAND = 0.98        # share of the cruise time within 20 % of --speed
# festo mode: the signals the track's installation has, the simulated drive's true position (0.1 mm)
# on output float register REG + 1 for the log, and the drive made ready
FESTO_SETUP = f"""modbus_add_signal("127.0.0.1", 255, 200, 2, "trackpos", False)
modbus_add_signal("127.0.0.1", 255, 201, 2, "Track_STS_1", False)
modbus_add_signal("127.0.0.1", 255, 202, 2, "p2d_truepos", False)
modbus_set_signal_update_frequency("p2d_truepos", 125)
thread p2d_log_track():
  while True:
    write_output_float_register({40 + 1}, modbus_get_signal_status("p2d_truepos") / 10.0)
    sync()
  end
end
p2d_log_thread = run p2d_log_track()
sleep(0.5)
"""
POT_MM, THICKNESS_MM = 100.0, 10.0
TRACK_REF_MM = 1000.0     # simulated track: taught at 1000, range 0..2000
REG = 40                  # output registers: float = track mm, int = state
LAND_MM, LAND_DEG, HOVER_MM = 60.0, 30.0, 20.0


def table_pose(centre_mm, reach_y_m: float, z_m: float) -> list[float]:
    """p2d_table for URSim: table x along base x, z down (so y along -base y); the plate
    centre lands at base (0, -reach_y), the table surface at base z_m."""
    cx, cy = centre_mm
    return [-cx / 1000, -reach_y_m + cy / 1000, z_m, np.pi, 0.0, 0.0]


def scan_joints(n: int) -> list[list[float]]:
    """Joint positions above the table (-y), one per simulated camera pose (the images come
    by name). The first landing takes the inverse kinematics nearest to the last one, so
    they must be in the arm configuration used for sanding (base 1.57 faces -y)."""
    return [[1.57 + 0.8 * (i / max(n - 1, 1) - 0.5), -1.6, 1.6, -1.57, -1.57, 0.0]
            for i in range(n)]


def overrides(**values) -> str:
    """Assignment lines after the library, as Assignment nodes after the Script node do."""
    return "".join(f"{k} = {urscript_value(v)}\n" for k, v in values.items())


def body(cam: SimCamera, speed_mm_s: float, force_n: float, depth: bool = False,
         track: bool = False, passes: int = 1) -> str:
    """What the PolyScope programs plate2dxf_calib and plate2dxf_sand do, in one program.
    Markers: the images come by pose name, the arm visits any joints. Depth: the arm goes to
    the flange poses of the simulated camera, and the table comes from the PC. Depth with
    ``track``: every pose at its track position; afterwards the arm goes to where it sands
    and p2d_keep_wrist notes that place along the track."""
    names = cam.names
    lines = ["set_tcp(p[0, 0, 0.125, 0, 0, 0])  # Mirka TCP"]
    if track:
        lines.append("p2d_track_start()")
    if not depth:
        lines.append(f"p2d_check_params({speed_mm_s}, {force_n}, {passes})")
    for kind in ("calib", "plate") if depth else ("calib", "empty", "plate"):
        lines.append(f'p2d_begin("{kind}")')
        for name, q in zip(names, scan_joints(len(names)), strict=True):
            if depth:  # the flange pose as a TCP target, in the arm configuration of q
                flange = urscript_value(tuple(cam.flange_pose(name)))
                q = f"get_inverse_kin(pose_trans({flange}, get_tcp_offset()), qnear={q})"
                if track:
                    lines.append(f"p2d_track_goto({cam.track_at(name)}, 250.0)")
            lines += [f"movej({q}, a=1.4, v=1.05)", "sleep(0.3)", f'p2d_capture("{name}")']
        lines.append(f"result = p2d_process({THICKNESS_MM})")
        if depth and kind == "calib":
            lines += ["p2d_load_table()",
                      f"p2d_check_params({speed_mm_s}, {force_n}, {passes})"]
    if depth and track:
        lines += [f"p2d_track_goto({cam.track_ref_mm}, 250.0)", f"movej({SAND_Q}, a=1.4, v=1.05)",
                  "p2d_keep_wrist()"]
    lines += [f"p2d_check_path({speed_mm_s}, {force_n}, {passes})", "p2d_accept(result)",
              f"p2d_sand_path({speed_mm_s}, {force_n}, {passes})", 'textmsg("plate2dxf: done")']
    return "\n".join(lines) + "\n"


# Negative cases on a fake plan (waypoints x, y, blend, code), table at TEST_TABLE: each must
# halt with the expected text; all but the track timeout before anything moves.
TEST_TABLE = (500.0, 300.0)   # table centre in front of the base, see table_pose
GOOD = [[300, 300, 0, 0], [1100, 300, 20, 1], [1100, 350, 20, 1], [300, 350, 0, 1]]
FAR = [*GOOD[:2], [1700, 350, 0, 1]]  # only 1700 unreachable
TRACK = {"p2d_use_track": True, "p2d_track_ref_mm": TRACK_REF_MM, "p2d_arm_x_mm": 500.0,
         "p2d_track_max_mm": 2 * TRACK_REF_MM, "p2d_track_margin_s": -100.0}
NEGATIVE = {  # mode: (waypoints, assignments, speed, force, expected halt text, may move)
    "farpoint": (FAR, {}, 100.0, 20.0, "waypoint 2: cannot reach x=1700 y=350", False),
    "notable": (GOOD, {"p2d_table": (0, 0, 0, 0, 0, 0)}, 100.0, 20.0,
                "p2d_table is not set", False),
    "zup": (GOOD, {"p2d_table": "zup"}, 100.0, 20.0, "p2d_table z must point down", False),
    "speed": (GOOD, {}, 400.0, 20.0, "Speed 400 mm/s", False),
    "force": (GOOD, {}, 100.0, 60.0, "Force 60 N", False),
    "hover": (GOOD, {"p2d_hover_mm": 2.0}, 100.0, 20.0, "p2d_hover_mm must be at least 5",
              False),
    # a deadline already passed: the first track wait that is not over at once (on the
    # plate) aborts with a lift straight up in the table frame, then halts
    "tracktimeout": (GOOD, TRACK, 100.0, 20.0, "the track did not reach its target", True),
}


class Messages(threading.Thread):
    """Robot messages from the primary interface (port 30001), with arrival times."""

    def __init__(self, host: str):
        super().__init__(daemon=True)
        self.sock = socket.create_connection((host, 30001), timeout=1)
        self.items: list[tuple[float, int, str]] = []
        self.started, self.stopped = threading.Event(), threading.Event()

    def run(self):
        buf = b""
        while True:
            try:
                data = self.sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            msgs, buf = parse_messages(buf + data)
            for kind, text in msgs:
                self.items.append((time.time(), kind, text))
                if text.startswith("plate2dxf") or kind in (6, 10):
                    print(f"  robot: {text}", flush=True)
                if kind == 7 and text.startswith("PROGRAM_XXX_STARTED"):
                    self.started.set()
                if kind == 7 and text.startswith("PROGRAM_XXX_STOPPED"):
                    self.stopped.set()

    def first(self, prefix: str) -> float | None:
        return next((t for t, _, x in self.items if x.startswith(prefix)), None)


class Recorder(threading.Thread):
    """RTDE log: time, TCP pose, track position as the program reads it, program state,
    joints, and the simulated drive's true position (festo mode, else 0)."""

    def __init__(self, host: str, hz: float = 125.0):
        super().__init__(daemon=True)
        try:
            import rtde_receive
        except ImportError:
            raise SystemExit("needs ur_rtde: pip install -e \".[robot]\"") from None
        self.rtde = rtde_receive.RTDEReceiveInterface(
            host, hz, ["timestamp", "actual_TCP_pose", f"output_double_register_{REG}",
                       f"output_int_register_{REG}", "actual_q",
                       f"output_double_register_{REG + 1}"], False, True)
        self.rows: list[list[float]] = []
        self.done = threading.Event()

    def run(self):
        last = None
        while not self.done.is_set():
            ts = self.rtde.getTimestamp()
            if ts != last:
                last = ts
                self.rows.append([ts, *self.rtde.getActualTCPPose(),
                                  self.rtde.getOutputDoubleRegister(REG),
                                  self.rtde.getOutputIntRegister(REG),
                                  *self.rtde.getActualQ(),
                                  self.rtde.getOutputDoubleRegister(REG + 1)])
            time.sleep(0.002)


def _watch_dashboard(host: str, msgs: Messages) -> None:
    while not msgs.stopped.is_set():
        state = dashboard(host, "programState")[0]
        if state.startswith("PLAYING"):
            msgs.started.set()
        elif msgs.started.is_set() and state.startswith("STOPPED"):
            msgs.stopped.set()
        time.sleep(0.2)


def execute(text: str, args, send=None) -> dict:
    """Send a program (or ``send()`` starts it), log it until it stops: finished, halts, log
    samples, message times."""
    power_on(args.robot)
    msgs, rec = Messages(args.robot), Recorder(args.robot)
    msgs.start()
    started = time.time()
    send() if send else send_program(args.robot, text)
    if send:  # a program PolyScope runs sends no PROGRAM_XXX messages: ask the dashboard
        threading.Thread(target=_watch_dashboard, args=(args.robot, msgs), daemon=True).start()
    if not msgs.started.wait(10):
        raise SystemExit("the program did not start: see URControl.log in URSim")
    time.sleep(0.1)  # p2d_begin / p2d_check_path reset the state register first thing
    rec.start()
    finished = msgs.stopped.wait(args.timeout)
    rec.done.set()
    rec.join()
    msgs.sock.close()
    halts = [x for _, k, x in msgs.items
             if x.startswith("plate2dxf: halt") or k == 10 or (k == 6 and x != "C0A0")]
    return {"finished": finished, "halts": halts, "started": started, "msgs": msgs,
            "log": np.array(rec.rows, float).reshape(-1, 16)}


def start_fake_festo(container: str, start_mm: float, rate_hz: float,
                     early_done: bool = False, extra: str = "") -> None:
    """(Re)start the simulated Festo drive inside the URSim container; ``extra``: more
    options of sim/ursim/fake_festo.py ("none": no URCap command server at all)."""
    def run(*cmd):
        return subprocess.run(["docker", *cmd], check=False, capture_output=True, timeout=30)

    run("exec", container, "sh", "-c", "pkill -f '[f]ake_festo' ; true")
    if run("cp", str(FAKE_FESTO), f"{container}:/tmp/fake_festo.py").returncode:
        raise SystemExit(f"no URSim container {container!r} (--container)")
    if extra == "none":
        return
    run("exec", "-d", container, "sh", "-c",
        f"python3 /tmp/fake_festo.py --start-mm {start_mm} --rate {rate_hz} "
        f"{'--early-done ' if early_done else ''}{extra} "
        "> /tmp/fake_festo.log 2>&1")
    time.sleep(1.5)


def run_mode(mode: str, args, service: ScanService, cam: SimCamera) -> dict:
    outline, _ = cam.truth()
    centre = (outline.min(0) + outline.max(0)) / 2
    reach = args.reach_y + (0.45 if mode == "unreachable" else 0.0)
    depth = args.method == "depth" and mode != "unreachable"  # its scan poses are out of reach
    track = mode in TRACK_MODES
    sand = mode in SAND_MODES
    service.method = "depth" if depth else "markers"
    cam.place_robot(reach, args.table_z)  # the simulated robot stands here
    cam.track_mm = {cam.names[-2]: TRACK_REF_MM + TRACK_SHOT_MM,
                    cam.names[-1]: TRACK_REF_MM - TRACK_SHOT_MM} if depth and track else {}
    table = matrix_to_robot_pose(cam.table_to_base)  # W in the base (as table_pose gives it)
    lib = LIBRARY.read_text()
    if mode == "festo":
        lib = with_hooks(lib, FESTO_HOOKS.read_text())
        start_fake_festo(args.container, TRACK_REF_MM, args.festo_hz, args.festo_early_done,
                         args.festo_args)
    lib = configure(lib, p2d_track_min_mm=0.0,
                    p2d_track_max_mm=2 * TRACK_REF_MM, p2d_arm_x_mm=float(centre[0]),
                    p2d_pot_mm=POT_MM, p2d_land_mm=LAND_MM, p2d_land_deg=LAND_DEG,
                    p2d_hover_mm=HOVER_MM, p2d_sand=sand, p2d_auto_accept=True, p2d_reg=REG,
                    p2d_track_lag_s=args.track_lag if mode == "festo" else 0.0,
                    p2d_contact_sim_mm=-1.0 if mode == "nocontact" else TOUCH_MM,
                    p2d_spin_land=args.spin_land, p2d_spin_lift=args.spin_lift)
    # set after loading, as Assignment nodes would: the library must read them late
    late = overrides(p2d_url=args.pc_url, p2d_use_track=track,
                     p2d_track_ref_mm=TRACK_REF_MM, p2d_track_dir=args.track_dir,
                     **({} if depth else {"p2d_table": table}))  # depth: p2d_load_table
    if mode == "festo":
        late += FESTO_SETUP
    force = SAND_MODES.get(mode, 20.0)
    text = program(f"p2d_b1_{mode}", lib,
                   late + body(cam, args.speed, force, depth, track, args.passes))
    service.out_dir = args.out / mode
    fetch, chunk = service.waypoints, server_mod.WAYPOINTS_PER_CALL
    if mode == "stall":  # the sanding pass fetches from k > 0 (on the plate): the PC hangs
        seen = {}

        def slow_fetch(k, passes=1):
            seen[k] = seen.get(k, 0) + 1
            if k > 0 and seen[k] == 2:
                time.sleep(STALL_S)
            return fetch(k, passes)
        service.waypoints = slow_fetch
        server_mod.WAYPOINTS_PER_CALL = STALL_CHUNK
    try:
        run = execute(text, args)
    finally:
        service.waypoints = fetch
        server_mod.WAYPOINTS_PER_CALL = chunk
    log, msgs, started = run["log"], run["msgs"], run["started"]
    np.save(args.out / f"{mode}_log.npy", log)
    t_sand = msgs.first("plate2dxf: all waypoints reachable")
    t_done = msgs.first("plate2dxf: done")
    res = {"mode": mode, "shape": args.shape, "table": [round(v, 4) for v in table],
           "track_dir": args.track_dir, "finished": run["finished"], "halts": run["halts"],
           "program_s": round((t_done or time.time()) - started, 1),
           "scan_and_check_s": round(t_sand - started, 1) if t_sand else None,
           "result": service.last}
    if mode == "festo" and args.expect_halt:  # a URCap failure: named before anything moves
        h = run["halts"]
        moved = float(np.linalg.norm(log[:, 1:4] - log[0, 1:4], axis=1).max() * 1000) \
            if len(log) else 0.0
        res |= {"moved_mm": round(moved, 2)}
        res["ok"] = bool(run["finished"] and h and args.expect_halt in h[0] and moved < 1)
        return res
    if mode == "unreachable":
        h = run["halts"]
        res["ok"] = bool(run["finished"] and h and h[0].startswith("plate2dxf: halt: waypoint ")
                         and not (log[:, 8] == LANDING).any())
        return res
    if sand:
        order = [x for _, _, x in msgs.items if x.startswith(("plate2dxf: contact",
                 "plate2dxf: Mirka", "plate2dxf: halt", "plate2dxf: sanded"))]
        res["sand_events"] = order
        h = run["halts"]
        if mode == "nocontact":
            off = np.flatnonzero(log[:, 8] == LIFT_OFF)   # p2d_abort lifts in state 3
            lifted = (log[-1, 3] - log[off[0]:, 3].min()) * 1000 if len(off) else 0.0
            res["lifted_mm"] = round(float(lifted), 1)
            res["ok"] = bool(run["finished"] and h and "No contact" in h[0] and lifted > 90
                             and not any("Mirka on" in x for x in order))
            return res
        if mode == "stall":
            i_on = [i for i, x in enumerate(order) if "Mirka on" in x]
            res["ok"] = bool(run["finished"] and h and "did not answer" in h[-1]
                             and i_on and any("Mirka off" in x for x in order[i_on[-1]:]))
            return res
    wps = fetch_waypoints(service, args.passes)
    used = service.table() if depth else table  # the frame the program worked in
    if not len(wps) or len(used) != 6:
        return res | {"ok": False}
    # the track: where the drive really was (festo), else what the program read
    track_mm = log[:, 15] if mode == "festo" else log[:, 7]
    known = service.track() if depth else []  # the PC found the track: x along it, from ref
    ref, direction = (known[0], 1) if known else (TRACK_REF_MM, args.track_dir)
    pts = table_points(log[:, 1:7], used, track_mm, ref, direction)
    above = 0.0 if sand else HOVER_MM  # sand: the path runs where the disc touched
    rep = follow_report(log[:, 0], pts, log[:, 8], wps, work_h_mm=service.top() + above,
                        land_mm=LAND_MM, land_deg=LAND_DEG, speed_mm_s=args.speed)
    hz = round(len(log) / max(log[-1, 0] - log[0, 0], 1e-9), 1) if len(log) > 1 else 0
    res |= {"passes": args.passes, "waypoints": len(wps), "log_hz": hz} | rep
    if depth:  # the same path seen from the true table: calibration and scan errors show
        turned = plan_frame({"track": {"dir": cam.track_dir_w}} if known else None)
        true_table = matrix_to_robot_pose(cam.table_to_base @ np.linalg.inv(turned))
        true = follow_report(log[:, 0], table_points(log[:, 1:7], true_table, track_mm,
                                                     TRACK_REF_MM, direction),
                             log[:, 8], wps, work_h_mm=POT_MM + THICKNESS_MM + above,
                             land_mm=LAND_MM, land_deg=LAND_DEG)
        res["true"] = {k: true[k] for k in ("on_plate", "height")}
        res["top_mm"] = round(service.top(), 2)
        res["calibration"] = service.calib_text
    res["ok"] = bool(run["finished"] and t_done and not run["halts"]
                     and rep["on_plate"].get("max_mm", 1e9) <= args.max_dev
                     and rep["missed"].get("max_mm", 1e9) <= args.max_dev
                     and rep["speed"].get("in_band", 0) >= MIN_IN_BAND
                     and rep["stops"]["longest_s"] <= MAX_STOP_S)
    if sand:  # per piece: contact, Mirka on, ..., Mirka off; and every piece sanded
        ev = [x.split(": ", 1)[1].split(" ")[0] for x in res["sand_events"]]
        blocks = rep["pieces"]
        res["ok"] &= ev == ["contact", "Mirka", "Mirka"] * blocks + ["sanded"] and \
            all("on" in a and "off" in b for a, b in zip(res["sand_events"][1::3],
                                                       res["sand_events"][2::3], strict=False))
    return res


def run_negative(mode: str, args) -> dict:
    """A fake plan from a small XML-RPC server; the program must halt with the expected
    text, and (except the track timeout) before the tool moves."""
    wps, sets, speed, force, expected, may_move = NEGATIVE[mode]
    fake = ScanService(args.out / mode)
    fake.plan = SimpleNamespace(waypoints=np.array(wps, float))  # all the robot calls read
    srv = make_server(fake, "0.0.0.0", args.port + 1)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    table = table_pose(TEST_TABLE, args.reach_y, args.table_z)
    if sets.get("p2d_table") == "zup":
        sets = {**sets, "p2d_table": (*table[:3], 0.0, 0.0, 0.0)}  # z up: not into the table
    late = overrides(**{"p2d_url": f"http://host.docker.internal:{args.port + 1}/RPC2",
                        "p2d_table": table, "p2d_pot_mm": POT_MM, "p2d_sand": False, **sets})
    text = program(f"p2d_b1_{mode}", LIBRARY.read_text(), late + (
        f"set_tcp(p[0, 0, 0.125, 0, 0, 0])\np2d_top_mm = {POT_MM + THICKNESS_MM}\n"
        f"p2d_check_path({speed}, {force}, 1)\np2d_sand_path({speed}, {force}, 1)\n"
        'textmsg("plate2dxf: done")\n'))
    run = execute(text, args)
    srv.shutdown()
    srv.server_close()
    log = run["log"]
    np.save(args.out / f"{mode}_log.npy", log)
    aborted = np.flatnonzero(log[:, 8] == LIFT_OFF)  # p2d_abort lifts in state 3
    lifted = round(float(log[-1, 3] - log[aborted[0], 3]) * 1000, 1) if len(aborted) else 0.0
    moved = float(np.linalg.norm(log[:, 1:4] - log[0, 1:4], axis=1).max() * 1000) \
        if len(log) else 0.0
    h = run["halts"]
    return {"mode": mode, "expected": expected, "halts": h, "moved_mm": round(moved, 2),
            "abort_lift_mm": lifted,
            "ok": bool(run["finished"] and h and expected in h[0] and
                      (lifted > 90 if may_move else moved < 1))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--robot", default="localhost", help="URSim address")
    ap.add_argument("--port", type=int, default=50010, help="XML-RPC port of the scan server")
    ap.add_argument("--plot-port", type=int, default=8090)
    ap.add_argument("--pc-url", default=None,
                    help="server URL as seen from URSim (default host.docker.internal:PORT)")
    ap.add_argument("--shape", default="holes", help="simulated plate (plate2dxf.testing)")
    ap.add_argument("--modes", nargs="+", default=["notrack", "track"],
                    choices=["notrack", "track", "festo", *SAND_MODES, "unreachable", "negative",
                             *NEGATIVE])
    ap.add_argument("--sheet-deg", type=float, default=0.0,
                    help="reference sheet turned this far from the track (depth method)")
    ap.add_argument("--container", default="ursim-ursim-1",
                    help="URSim container, for the simulated Festo drive (mode festo)")
    ap.add_argument("--festo-hz", type=float, default=10.0,
                    help="how often the simulated drive writes its position (mode festo)")
    ap.add_argument("--spin-land", action="store_true", help="sand modes: p2d_spin_land")
    ap.add_argument("--spin-lift", action="store_true", help="sand modes: p2d_spin_lift")
    ap.add_argument("--festo-args", default="",
                    help='festo mode: more options of sim/ursim/fake_festo.py ("none": no '
                         'URCap command server), e.g. "--dead-link"')
    ap.add_argument("--expect-halt", default="",
                    help="festo mode: pass when the program halts with this text before "
                         "anything moves")
    ap.add_argument("--festo-early-done", action="store_true",
                    help="the simulated drive answers a Move when accepted (mode festo)")
    ap.add_argument("--track-lag", type=float, default=0.0,
                    help="p2d_track_lag_s in mode festo (beyond the measured lag), s")
    ap.add_argument("--track-dir", type=int, default=1, choices=[1, -1],
                    help="p2d_track_dir of the simulated track")
    ap.add_argument("--speed", type=float, default=100.0, help="sanding speed, mm/s")
    ap.add_argument("--passes", type=int, default=3, help="passes over the whole plate")
    ap.add_argument("--reach-y", type=float, default=0.7,
                    help="plate centre distance in front of the robot base, m")
    ap.add_argument("--table-z", type=float, default=-0.2,
                    help="table surface height in the robot base frame, m")
    ap.add_argument("--max-dev", type=float, default=2.0, help="pass limit, mm")
    ap.add_argument("--timeout", type=float, default=1500.0, help="per mode, s")
    ap.add_argument("--out", type=Path, default=None, help="scans and logs (default: temp)")
    ap.add_argument("--method", choices=["depth", "markers"], default="depth",
                    help="how the PC finds the plate, as plate2dxf-scan-server --method")
    args = ap.parse_args()
    args.pc_url = args.pc_url or f"http://host.docker.internal:{args.port}/RPC2"
    args.out = args.out or Path(tempfile.mkdtemp(prefix="ursim_b1_"))
    args.out.mkdir(parents=True, exist_ok=True)

    depth = args.method == "depth"  # the hand-eye needs four poses that differ in rotation
    cam = SimCamera(args.shape, POT_MM + THICKNESS_MM, THICKNESS_MM,
                    tilt_deg=10.0 if depth else 1.5, min_poses=6 if depth else 1,
                    sheet_deg=args.sheet_deg if depth else 0.0, track_ref_mm=TRACK_REF_MM)
    service = ScanService(args.out, camera=cam, sheets=cam.sheet_set,
                          calib_path=args.out / "sweep_calib.json")
    server = make_server(service, "0.0.0.0", args.port)
    plot = make_plot_server(service, "0.0.0.0", args.plot_port)
    for s in (server, plot):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"scan server on :{args.port}, plot page on :{args.plot_port}, out {args.out}",
          flush=True)
    ok = True
    modes = [m for mode in args.modes for m in (NEGATIVE if mode == "negative" else [mode])]
    for mode in modes:
        res = run_negative(mode, args) if mode in NEGATIVE else run_mode(mode, args, service,
                                                                          cam)
        ok &= res["ok"]
        print(json.dumps(res, indent=1), flush=True)
    server.shutdown()
    plot.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
