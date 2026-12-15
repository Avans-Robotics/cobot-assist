"""XML-RPC scan server: the robot program calls the PC (Phase 8a/8d,
docs/robot-design.md).

The UR controller calls this server with ``rpc_factory("xmlrpc",
"http://<pc-ip>:50000/RPC2")``. The robot stays in charge of motion; the PC grabs an image
per pose, runs the sweep pipeline and plans the sanding path (:mod:`.coverage`), which the
robot fetches as waypoints with ``waypoints(k, passes)``, WAYPOINTS_PER_CALL at a time.
Return values are plain strings or number lists so the URScript side stays simple.

``capture`` logs the reported flange pose and track position to
``<out>/<scan_id>/poses.jsonl`` and, with a camera, writes ``<pose_name>.png`` next to it,
plus ``<pose_name>.depth.png`` (16 bit) when the camera gives depth.
Without a camera (8a, URSim link tests) ``process`` only reports the shot count.

Two ways to find the plate (``method``): ``"markers"`` diffs a plate sweep against an empty
sweep from the calibrated poses (Phase 6c/8d); ``"depth"`` takes the plate's height from the
depth shots of one sweep, from any poses, and needs the robot frame of the calibration
(Phase 9a, :mod:`plate2dxf.stitch.depth`).

A robot on a track (Phase 9b): calibration shots at more than one track position give the
track's direction. A robot program that works in the PC's frame (``process(..., frame=1)``,
the library does it after ``p2d_load_table``) then gets its path in the planning frame (W
turned about z, :func:`~plate2dxf.cobot.handeye.plan_frame`); ``table()`` gives that frame
and ``track()`` the track position it holds at. A program with a taught plane (frame 0) gets
its path in W. The DXF stays in W.
A small web page (:func:`make_plot_server`) shows the latest plot for the operator.
"""

from __future__ import annotations

import html
import itertools
import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Protocol
from xmlrpc.server import SimpleXMLRPCRequestHandler, SimpleXMLRPCServer

import cv2
import numpy as np

from .. import __version__
from ..calib import CalibrationError, SheetSet
from ..step import step_available
from ..stitch.depth import (
    DISAGREE_REJECT,
    MAX_RANGE_MM,
    MIN_HEIGHT_MM,
    TOL_MM,
    DepthShot,
    run_depth,
)
from ..stitch.sweep import (
    calibrate_sweep,
    load_sweep_calibration,
    run_sweep,
    save_intrinsics,
    save_sweep_calibration,
)
from .coverage import (
    SandParams,
    chunk_end,
    draw_coverage,
    passes_waypoints,
    plan_coverage,
    sanding_map,
)
from .handeye import (
    MAX_RESIDUAL_MM,
    MIN_TURN_DEG,
    camera_to_table,
    matrix_to_robot_pose,
    plan_frame,
    solve_robot_frame,
)

DEFAULT_PORT = 50000
DEFAULT_PLOT_PORT = 8080
POSE_KEYS = ("x", "y", "z", "rx", "ry", "rz")
SCAN_KINDS = ("empty", "plate", "calib")
METHODS = ("markers", "depth")
CALLS = ("ping", "begin_scan", "capture", "process", "status", "n_waypoints", "waypoints",
         "path_mid", "table", "top", "track")
TRACK_SCALE_WARN = 0.02  # the track seen moving this much more or less than its position says
TRACK_SCALE_REJECT = 0.1  # ... this much: the direction is not used
PAGE_PLOT_PX = 1600  # longest side of the page's plot; full size stays in the scan folder
REQUEST_TIMEOUT_S = 10.0  # a stalled client is dropped after this, never blocks the robot
POSE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # becomes a file name
# URScript takes a float list of 500 from XML-RPC, 2000 kills the program (URSim 5.10.2):
# waypoints() gives 4 floats per waypoint
WAYPOINTS_PER_CALL = 120
MAX_PASSES = 20        # passes() asked beyond this are refused
REASON_CHARS = 200     # an ERROR reason fits the pendant popup
# a scan pose this far from its calibration pose invalidates the calibration (docs/robot-design.md)
MOVED_MM, MOVED_DEG = 5.0, 1.0

log = logging.getLogger(__name__)


def pose_to_list(pose) -> list[float]:
    """URScript pose -> [x, y, z, rx, ry, rz] (m, rad).

    URScript sends a pose as a struct with keys x..rz (verified in URSim, 8a); a plain
    6-element list is accepted too.
    """
    if isinstance(pose, dict):
        missing = [k for k in POSE_KEYS if k not in pose]
        if missing:
            raise ValueError(f"pose misses {missing}")
        values = [pose[k] for k in POSE_KEYS]
    elif isinstance(pose, (list, tuple)) and len(pose) == 6:
        values = list(pose)
    else:
        raise ValueError(f"not a pose: {pose!r}")
    values = [float(v) for v in values]
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"pose not finite: {values}")
    return values


class Camera(Protocol):
    """What the server needs from a camera. ``intrinsics() -> (K, (w, h))`` is optional;
    without it the sweep cannot correct the parallax of the plate top. So is
    ``grab_depth(kind, pose_name) -> (uint16 image, mm per unit) | None``: the depth of the
    shot ``grab`` just returned, aligned to it (needed for the depth method)."""

    def grab(self, kind: str, pose_name: str) -> np.ndarray: ...


def _number(name: str, value, lo: float, hi: float) -> float:
    """A finite number in [lo, hi] from the robot, else ValueError naming it."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not a number: {value!r}") from None
    if not (math.isfinite(v) and lo <= v <= hi):
        raise ValueError(f"{name} must be in [{lo:g}, {hi:g}], got {value!r}")
    return v


def _logged(scan_dir: Path) -> dict[str, dict]:
    """Last poses.jsonl record per pose name of a scan (a repeated name replaces its shot).
    Only these names are shots: other files in the scan folder never become poses."""
    path = scan_dir / "poses.jsonl"
    if not path.exists():
        return {}
    return {r["pose_name"]: r for r in map(json.loads, path.read_text().splitlines())}


def _shots(scan_dir: Path, names) -> dict[str, np.ndarray]:
    out = {}
    for n in names:
        img = cv2.imread(str(scan_dir / f"{n}.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"shot {n}.png missing in {scan_dir.name}")
        out[n] = img
    return out


def _moved(now: dict, ref: dict) -> str | None:
    """How a logged pose differs from its calibration pose beyond MOVED_MM / MOVED_DEG
    (flange position, flange rotation, track), or None."""
    a, b = np.asarray(now["flange_pose"], float), np.asarray(ref["flange_pose"], float)
    d = 1000 * float(np.linalg.norm(a[:3] - b[:3]))
    r = cv2.Rodrigues(a[3:])[0].T @ cv2.Rodrigues(b[3:])[0]
    deg = math.degrees(math.acos(min(max((np.trace(r) - 1) / 2, -1.0), 1.0)))
    track = abs(float(now["track_mm"]) - float(ref["track_mm"]))
    if d > MOVED_MM:
        return f"moved {d:.1f} mm"
    if deg > MOVED_DEG:
        return f"turned {deg:.1f} deg"
    if track > MOVED_MM:
        return f"track moved {track:.1f} mm"
    return None


def _turn_text(deg: float) -> str:
    return (f"the calibration poses turn the wrist too little ({deg:.1f} deg, "
            f"{MIN_TURN_DEG:g} needed): tilt the wrist both ways between poses, calibrate again")


def _reason(msgs, default: str) -> str:
    """All warnings in one ERROR reason, cut to REASON_CHARS."""
    text = "; ".join(msgs) or default
    return text if len(text) <= REASON_CHARS else text[:REASON_CHARS - 3] + "..."


class ScanService:
    """The calls exposed to URScript. Every call returns a string or number, never raises.

    ``camera`` None keeps the 8a behaviour (poses logged only). ``sheets`` (boards.json)
    and ``calib_path`` (sweep_calib.json, loaded if present and reloaded when it changes on
    disk) are needed for calib and plate scans. A calib scan also stores its robot poses in
    ``<calib_path stem>.poses.json``; later scans must repeat them (:data:`MOVED_MM`).
    Derived files go to ``<scan>/result/``. ``method``: see the module text; ``depth_tol_mm``,
    ``min_height_mm``, ``max_depth_mm`` (its ``max_range_mm``) and ``max_disagree`` are passed to
    :func:`~plate2dxf.stitch.depth.run_depth`.
    ``top_offset_mm`` is added to the plate top the depth gives: the one number to tune when
    the tool lands a little high or low on a real plate (depth scale, hand-eye)."""

    def __init__(self, out_dir: Path, *, camera: Camera | None = None,
                 sheets: SheetSet | None = None, calib_path: Path | None = None,
                 method: str = "markers", depth_tol_mm: float = TOL_MM,
                 min_height_mm: float = MIN_HEIGHT_MM,
                 top_offset_mm: float = 0.0, max_depth_mm: float = MAX_RANGE_MM,
                 max_disagree: float = DISAGREE_REJECT):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, one of {METHODS}")
        self.out_dir = Path(out_dir)
        self.camera, self.sheets = camera, sheets
        self.method, self.depth_tol_mm, self.min_height_mm = method, depth_tol_mm, min_height_mm
        self.max_depth_mm, self.max_disagree = max_depth_mm, max_disagree
        self.calib_text = ""  # reply of the last calib scan
        self._pc_frame = False  # the robot of the current process() works in table()
        self.top_offset_mm = float(top_offset_mm)
        self._top_mm = 0.0
        self.calib_path = None if calib_path is None else Path(calib_path)
        self.calib, self.calib_poses, self._calib_stamp = None, None, None
        self._load_calib()
        self.scan_id: str | None = None
        self.kind: str | None = None
        self.n_shots = 0
        self.last = "idle"
        self.plan = None
        self._empty_dir: Path | None = None  # latest empty scan: the plate scan diffs on it
        self._scan_no = itertools.count(1)
        # ponytail: one global lock around scan state, the robot makes one call at a time
        self._lock = threading.Lock()

    def _dispatch(self, method: str, params: tuple):
        """XML-RPC entry: only the public calls, and any failure becomes an ERROR string."""
        if method not in CALLS:
            raise ValueError(f"unknown call {method!r}")  # becomes an XML-RPC Fault
        try:
            return getattr(self, method)(*params)
        except Exception as exc:
            log.exception("%s failed", method)
            return self._set(f"ERROR {type(exc).__name__}: {exc}")

    def _set(self, msg: str) -> str:
        self.last = msg
        log.info(msg)
        return msg

    def ping(self) -> str:
        return f"plate2dxf {__version__}"

    def begin_scan(self, kind: str) -> str:
        with self._lock:
            if kind not in SCAN_KINDS:
                return self._set(f"ERROR unknown scan kind {kind!r}")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            scan_id = f"{kind}-{stamp}-{next(self._scan_no):03d}"
            (self.out_dir / scan_id).mkdir(parents=True, exist_ok=True)
            self.scan_id, self.kind, self.n_shots, self.plan = scan_id, kind, 0, None
            if kind == "empty":
                self._empty_dir = self.out_dir / scan_id
            self._set(f"scan {scan_id} started")
            return "OK"  # the robot does not need the id; "OK" keeps its check uniform

    def capture(self, pose_name: str, flange_pose, track_mm) -> str:
        with self._lock:
            self.plan = None  # a plan only belongs to the shots it was made from
            if self.scan_id is None:
                return self._set("ERROR no scan, call begin_scan first")
            try:
                pose = pose_to_list(flange_pose)
                track = float(track_mm)
                if not math.isfinite(track):
                    raise ValueError(f"track not finite: {track}")
            except (TypeError, ValueError) as exc:
                return self._set(f"ERROR {exc}")
            if self.camera is not None:
                if not isinstance(pose_name, str) or not POSE_NAME.fullmatch(pose_name):
                    return self._set(f"ERROR pose name {pose_name!r}: use 1-64 of A-Z a-z 0-9 _ -")
                scan_dir = self.out_dir / self.scan_id
                img = self.camera.grab(self.kind, pose_name)
                if not cv2.imwrite(str(scan_dir / f"{pose_name}.png"), img):
                    return self._set(f"ERROR could not write the image of {pose_name}")
                depth = self.camera.grab_depth(self.kind, pose_name) \
                    if hasattr(self.camera, "grab_depth") else None
                if depth is not None:
                    if not cv2.imwrite(str(scan_dir / f"{pose_name}.depth.png"), depth[0]):
                        return self._set(f"ERROR could not write the depth of {pose_name}")
                    if self.n_shots == 0 and hasattr(self.camera, "intrinsics"):
                        save_intrinsics(scan_dir / "intrinsics.json", *self.camera.intrinsics())
            record = {
                "pose_name": str(pose_name),
                "flange_pose": pose,
                "track_mm": track,
                "time": time.time(),
                "raw_pose": repr(flange_pose),
            }
            if self.camera is not None and depth is not None:
                record["depth_unit_mm"] = float(depth[1])
            with open(self.out_dir / self.scan_id / "poses.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            self.n_shots += 1
            self._set(f"capture {pose_name} pose={pose} track={track} mm")
            return "OK"

    def process(self, thickness_mm, pot_mm=0.0, disc_mm=150.0, overhang_mm=60.0,
                step_mm=50.0, min_hole_mm=0.0, frame=0) -> str:
        """Finish the current scan: calib -> sweep_calib.json; empty -> shot
        count; plate -> outline, holes, DXF/STEP, sanding path and plot.png. The plate top
        lies at pot_mm + thickness_mm above the table."""
        with self._lock:
            self.plan = None
            if self.scan_id is None:
                return self._set("ERROR no scan, call begin_scan first")
            try:
                t = _number("thickness_mm", thickness_mm, 0.1, 200)
                pot = _number("pot_mm", pot_mm, 0, 1000)
                disc = _number("disc_mm", disc_mm, 1, 500)
                params = SandParams(disc, _number("overhang_mm", overhang_mm, 0, disc / 2),
                                    _number("step_mm", step_mm, 1, disc),
                                    _number("min_hole_mm", min_hole_mm, 0, 10_000))
                self._pc_frame = _number("frame", frame, 0, 1) == 1
            except ValueError as exc:
                return self._set(f"ERROR {exc}")
            if self.camera is None:
                return self._set(f"ERROR no camera ({self.n_shots} shots, thickness {t:g} mm)")
            scan_dir = self.out_dir / self.scan_id
            logged = _logged(scan_dir)
            if not logged:
                return self._set("ERROR no shots in this scan")
            if self.kind == "calib":
                self.calib_text = self._calibrate(scan_dir, logged)
                return self._set(self.calib_text)
            try:
                self._load_calib()
            except (OSError, ValueError) as exc:
                return self._set(f"ERROR calibration file: {exc}")
            warn = []
            if self.method == "depth":  # any pose will do: the flange pose places each shot
                if self.kind == "empty":
                    return self._set(f"OK {len(logged)} empty shots (not needed with depth)")
                return self._set(self._plate_depth(scan_dir, logged, t, params))
            if self.calib is not None:
                if self.calib_poses is None:
                    warn = ["calibration has no stored robot poses, pose check skipped"]
                for n, rec in logged.items():
                    why = n in (self.calib_poses or {}) and _moved(rec, self.calib_poses[n])
                    if why:
                        return self._set(f"ERROR pose {n} {why} since calibration, recalibrate")
            if self.kind == "empty":
                return self._set(" | ".join([f"OK {len(logged)} empty shots", *warn]))
            return self._set(self._plate(scan_dir, logged, t, pot, params, warn))

    def _load_calib(self) -> None:
        """(Re)load sweep_calib.json and its poses when the file changed on disk; a deleted
        file drops the calibration."""
        p = self.calib_path
        st = None if p is None or not p.exists() else p.stat()
        stamp = None if st is None else (st.st_mtime_ns, st.st_size)
        if stamp == self._calib_stamp:
            return
        self.calib = None if stamp is None else load_sweep_calibration(p)
        q = None if p is None else p.with_suffix(".poses.json")
        self.calib_poses = json.loads(q.read_text()) if stamp and q.exists() else None
        self._calib_stamp = stamp

    def _calibrate(self, scan_dir: Path, logged: dict) -> str:
        if self.sheets is None or self.calib_path is None:
            return "ERROR the server has no boards manifest or calibration path"
        k = self.camera.intrinsics()[0] if hasattr(self.camera, "intrinsics") else None
        try:
            cal = calibrate_sweep(_shots(scan_dir, logged), self.sheets, k)
        except CalibrationError as exc:
            return f"ERROR calibration failed: {exc}"
        poses = {n: {"flange_pose": r["flange_pose"], "track_mm": r["track_mm"]}
                 for n, r in logged.items()}
        note: list[str] = []
        if k is not None and len(cal.poses) >= 3:  # table in the robot base: no plane to teach
            try:
                cal.robot = solve_robot_frame(
                    {n: q.image_to_mm for n, q in cal.poses.items()}, k,
                    {n: r["flange_pose"] for n, r in logged.items()},
                    {n: r["track_mm"] for n, r in logged.items()})
            except (ValueError, cv2.error) as exc:
                cal.warnings.append(f"robot frame not solved: {exc}")
            else:
                worst = max(cal.robot["residual_mm"].values())
                if worst > MAX_RESIDUAL_MM:
                    cal.warnings.append(f"robot frame fit off by {worst:.0f} mm: camera loose, "
                                        "or poses too alike (vary the wrist)")
                if cal.robot["turn_deg"] < MIN_TURN_DEG:
                    cal.warnings.append(_turn_text(cal.robot["turn_deg"]))
                track = cal.robot.get("track")
                if track:
                    deg = math.degrees(math.atan2(track["dir"][1], track["dir"][0]))
                    note.append(f"track at {deg:.1f} deg to the sheet, {track['scale']:.3f} mm "
                                "per mm")
                    off = max(track["residual_mm"].values())
                    if off > MAX_RESIDUAL_MM:
                        cal.warnings.append(f"track direction fit off by {off:.0f} mm")
                    if abs(track["scale"] - 1) > TRACK_SCALE_REJECT:
                        del cal.robot["track"]
                        note.pop()
                        cal.warnings.append(
                            f"the track moved {track['scale']:.3f} mm per mm of its position: "
                            "track direction not used; check the track position signal")
                    elif abs(track["scale"] - 1) > TRACK_SCALE_WARN:
                        cal.warnings.append(
                            f"the track moved {track['scale']:.3f} mm per mm of its position: "
                            "check the track position signal")
        self.calib_path.with_suffix(".poses.json").write_text(json.dumps(poses, indent=1))
        save_sweep_calibration(self.calib_path, cal)
        self._calib_stamp = None
        self._load_calib()
        return " | ".join([", ".join([f"OK calibrated {len(cal.poses)} poses, residual "
                                      f"{cal.residual_rms_mm:.2f} mm rms", *note]),
                           *cal.warnings])

    def _plate(self, scan_dir: Path, logged: dict, t: float, pot: float,
               params: SandParams, warn: list[str]) -> str:
        if self.calib is None:
            return "ERROR no sweep calibration, run a calib scan first"
        empty_names = _logged(self._empty_dir) if self._empty_dir is not None else {}
        missing = sorted(set(logged) - set(empty_names))
        if missing:
            return f"ERROR no empty shot for pose(s) {missing}, run an empty scan first"
        try:
            res = run_sweep(_shots(self._empty_dir, logged), _shots(scan_dir, logged),
                            self.calib, thickness_mm=t, base_mm=pot)
        except ValueError as exc:
            return f"ERROR {exc}"
        if not res.ok:
            return f"ERROR {_reason(res.warnings, 'no plate found')}"
        return self._finish(scan_dir, res, t, pot + t, f"(pot {pot:g} + {t:g})", params,
                            {"pot_mm": pot}, warn)

    def _plate_depth(self, scan_dir: Path, logged: dict, t: float, params: SandParams) -> str:
        """Plate from the depth shots of this scan (Phase 9a); t is only the STEP thickness."""
        frame = None if self.calib is None else self.calib.robot
        if not frame:
            return ("ERROR no robot frame: run a calib scan with 3 or more poses, varying the "
                    "wrist")
        if frame.get("turn_deg", MIN_TURN_DEG) < MIN_TURN_DEG:  # older files: not known
            return f"ERROR {_turn_text(frame['turn_deg'])}"
        if not hasattr(self.camera, "intrinsics"):
            return "ERROR the camera gives no intrinsics, use --method markers"
        k = self.camera.intrinsics()[0]
        shots = {}
        for n, rec in logged.items():
            d = cv2.imread(str(scan_dir / f"{n}.depth.png"), cv2.IMREAD_UNCHANGED)
            if d is None or "depth_unit_mm" not in rec:
                return f"ERROR no depth for shot {n}: this camera needs --method markers"
            try:
                pose = camera_to_table(frame, rec["flange_pose"], rec["track_mm"])
            except ValueError as exc:
                return f"ERROR {exc}"
            shots[n] = DepthShot(d.astype(np.float32) * rec["depth_unit_mm"], pose,
                                 cv2.imread(str(scan_dir / f"{n}.png"), cv2.IMREAD_COLOR))
        try:
            res = run_depth(shots, k, up=frame["up"], tol_mm=self.depth_tol_mm,
                            min_height_mm=self.min_height_mm, max_range_mm=self.max_depth_mm,
                            max_disagree=self.max_disagree)
        except ValueError as exc:
            return f"ERROR {exc}"
        if not res.ok:
            return f"ERROR {_reason(res.warnings, 'no plate found')}"
        warn = []
        worst = max(frame["residual_mm"].values())
        if worst > MAX_RESIDUAL_MM:
            warn.append(f"robot frame fit off by {worst:.0f} mm: heights are that uncertain")
        if t < 2 * self.depth_tol_mm:
            warn.append(f"a plate of {t:g} mm is within the depth tolerance of what it lies on: "
                        "supports sticking out past its edge would count as plate")
        table = res.debug["table_mm"]
        seen = "table not seen" if table is None else f"table at {table:+.0f}"
        if self.top_offset_mm:
            seen += f", offset {self.top_offset_mm:+g}"
        return self._finish(scan_dir, res, t, res.debug["top_mm"] + self.top_offset_mm,
                            f"(depth, {seen})", params,
                            {k: res.debug[k] for k in ("table_mm", "tilt_mm", "noise_mm")}, warn)

    def _finish(self, scan_dir: Path, res, t: float, top: float, how: str, params: SandParams,
                extra: dict, warn: list[str]) -> str:
        """DXF, STEP, sanding path and plot of a found plate; the reply text."""
        out = scan_dir / "result"
        out.mkdir(exist_ok=True)
        res.export_dxf(out / "plate.dxf")
        if step_available():
            res.export_step(out / "plate.step", t)
        # x along the track: plan in W turned to it (the DXF above stays in W)
        turn = plan_frame(None if self.calib is None or not self._pc_frame
                          else self.calib.robot)[:2, :2]
        outline, holes = res.outline_mm @ turn.T, [h @ turn.T for h in res.holes_mm]
        plan = plan_coverage(outline, holes, params)
        if not len(plan.waypoints):
            return f"ERROR {_reason(plan.warnings, 'no path')}"
        smap = sanding_map(plan, outline, holes, params)
        (out / "plan.json").write_text(json.dumps({
            "params": vars(params) | {"thickness_mm": t, "top_mm": top} | extra,
            "plan_frame_deg": math.degrees(math.atan2(turn[0, 1], turn[0, 0])),
            "row_deg": plan.angle_deg, "n_edges": plan.n_edges, "n_sections": plan.n_sections,
            "n_lifts": plan.n_lifts, "coverage": smap.coverage, "even": smap.uniform,
            "warnings": plan.warnings, "waypoints": plan.waypoints.tolist()}))
        back = np.eye(3)
        back[:2, :2] = turn.T                    # planning frame -> W -> mosaic pixels
        img = draw_coverage(res.debug["mosaic"].copy(), plan, outline, holes,
                            res.calibration.mm_to_image @ back)
        cv2.imwrite(str(out / "plot.png"), img)
        f = min(1.0, PAGE_PLOT_PX / max(img.shape[:2]))  # the page reloads it every 2 s
        tmp = self.out_dir / "plot.tmp.png"
        cv2.imwrite(str(tmp), cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        os.replace(tmp, self.out_dir / "plot.png")  # the page never reads a half-written file
        self.plan, self._top_mm = plan, float(top)
        w, h = outline.max(0) - outline.min(0)
        return " | ".join([f"OK {w:.0f}x{h:.0f} mm at top {round(top, 2):g} mm {how}, "
                           f"{len(res.holes_mm)} holes, {plan.n_edges} edge passes, "
                           f"{plan.n_sections} sections, {plan.n_lifts} lifts, "
                           f"{len(plan.waypoints)} waypoints, covered {100 * smap.coverage:.0f} "
                           f"%, even {100 * smap.uniform:.0f} %",
                           *warn, *res.warnings, *plan.warnings])

    def status(self) -> str:
        return self.last

    def table(self) -> list[float]:
        """The frame the rows are given in, in the robot base, as [x, y, z, rx, ry, rz] (m, rad):
        table frame W from the hand-eye of the last calib scan, turned about z so that x runs
        along the track when the calibration knows the track. It holds with the track at
        ``track()[0]``. [] without a hand-eye, or if its z axis does not point into the table."""
        with self._lock:
            self._load_calib()
            frame = None if self.calib is None else self.calib.robot
            if not frame or frame["up"] != -1:
                return []
            return matrix_to_robot_pose(np.asarray(frame["table_to_base"])
                                        @ np.linalg.inv(plan_frame(frame)))

    def track(self) -> list[float]:
        """``[ref_mm, scale]``: the track position ``table()`` holds at, and the table mm seen
        per mm of track position (1 when the track counts mm; a larger track position moves
        the robot towards larger x of ``table()``). Scale 0.0: the direction is not known, so
        ``table()`` holds only with the track at ``ref_mm``. [] without a hand-eye."""
        with self._lock:
            self._load_calib()
            frame = None if self.calib is None else self.calib.robot
            if not frame:
                return []
            ref = float(frame.get("track_ref_mm", 0.0))
            return [ref, float(frame["track"]["scale"]) if "track" in frame else 0.0]

    def top(self) -> float:
        """Plate top above the table (mm) of the current plan: measured (depth) or pot +
        thickness (markers); 0.0 without a plan."""
        return 0.0 if self.plan is None else self._top_mm

    def n_waypoints(self, passes=1) -> int:
        """How many waypoints the robot runs for ``passes`` passes; 0 without a plan or for a
        bad ``passes``."""
        wp = self._passes(passes)
        return 0 if wp is None else len(wp)

    def waypoints(self, k, passes=1) -> list[float]:
        """Waypoints from k of ``passes`` passes, at most WAYPOINTS_PER_CALL, ending where the
        robot stands still (:func:`~plate2dxf.cobot.coverage.chunk_end`; a fetch that has to
        end elsewhere gets blend 0 there), as ``[x, y, blend, code, x, y, blend, code, ...]``
        floats (mm, planning frame; code: see :data:`~plate2dxf.cobot.coverage.MOVE_LAND`);
        [] when k is out of range. The robot asks again from k + the count it got.
        ponytail: one robot client; a second client re-planning between the robot's check
        and sand passes would swap the path under it (fix: a plan id returned with it)."""
        wp = self._passes(passes)
        if wp is None or isinstance(k, bool) or not isinstance(k, (int, float)) \
                or not float(k).is_integer() or not 0 <= k < len(wp):
            return []
        part = wp[int(k):chunk_end(wp, int(k), WAYPOINTS_PER_CALL) + 1].copy()
        part[-1, 2] = 0.0
        return [float(v) for v in part.ravel()]

    def path_mid(self) -> list[float]:
        """[x, y] mm: the middle of the path's box (the track parks the arm over it); [] without
        a plan."""
        plan = self.plan
        if plan is None:
            return []
        xy = plan.waypoints[:, :2]
        return [float(v) for v in (xy.min(0) + xy.max(0)) / 2]

    def _passes(self, passes):
        plan = self.plan
        if plan is None or isinstance(passes, bool) or not isinstance(passes, (int, float)) \
                or not float(passes).is_integer() or not 1 <= passes <= MAX_PASSES:
            return None
        return passes_waypoints(plan.waypoints, int(passes))


class _Handler(SimpleXMLRPCRequestHandler):
    rpc_paths = ("/RPC2", "/")
    timeout = REQUEST_TIMEOUT_S

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        log.debug(format, *args)


class _Server(ThreadingMixIn, SimpleXMLRPCServer):
    """One thread per request: a slow or stalled client cannot hold up the robot's call."""

    daemon_threads = True


def make_server(service: ScanService, host: str = "0.0.0.0", port: int = DEFAULT_PORT):
    """Server bound to (host, port); port 0 picks a free port (tests)."""
    server = _Server(
        (host, port), requestHandler=_Handler, allow_none=True, logRequests=False
    )
    server.register_instance(service)
    return server


def make_plot_server(service: ScanService, host: str = "0.0.0.0", port: int = DEFAULT_PLOT_PORT):
    """Operator page: ``/`` shows the latest plot and status (reloads every 2 s), ``/plot.png``
    the plot itself, never cached. Port 0 picks a free port (tests).
    ponytail: the full-size plot (~5 MB) is reloaded every 2 s; fine for a browser on the PC
    itself, scale it down if the page is watched over a slow network."""

    class Page(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S

        def do_GET(self):  # noqa: N802 - stdlib name
            if self.path.split("?")[0] == "/plot.png":
                try:
                    body, kind = (service.out_dir / "plot.png").read_bytes(), "image/png"
                except FileNotFoundError:
                    return self.send_error(404, "no plot yet")
            elif self.path == "/":
                body = ('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" '
                        'content="2"><title>plate2dxf</title><body style="margin:0;'
                        'font:20px sans-serif"><p style="margin:8px">'
                        f"{html.escape(service.last)}</p><img src=\"/plot.png?{time.time():.0f}"
                        '" style="max-width:100%" alt="no plot yet">').encode()
                kind = "text/html; charset=utf-8"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature
            log.debug(format, *args)

    server = ThreadingHTTPServer((host, port), Page)
    server.daemon_threads = True
    return server
