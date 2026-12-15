"""Write the robot program (calibrate, scan, check, sand or hover) from recorded joint poses.

    python scripts/make_robot_program.py data/cell/poses.json --url http://<pc>:50000/RPC2 \
        --out data/cell/plate2dxf_test_real.script

poses.json is a list of joint lists in degrees, or the file `plate2dxf-sweep teach` writes
(``{"joints_rad": [...], "track_mm": [...]}``). The script goes under Robot Program, with
plate2dxf_sand.script in BeforeStart. Calibrates on the sheets, solves the table frame in the
robot base, sweeps the plate, plans, checks, asks Accept and hovers on the bare flange.

--method depth (default, server started without --method): one plate sweep, the plate top
comes from the depth. --method markers (server with --method markers): empty and plate
sweep, the operator types the thickness and --pot-mm gives the pot height.

Track (Phase 9b): an entry of poses.json may be ``{"q": [deg x6], "track_mm": x}``; the
track goes there before the arm moves. Shots at two or more track positions in the
calibration give the PC the track direction. --track (a Festo track) also writes
plate2dxf_sand.script with the Festo hooks next to --out, enables and homes the track first,
parks the track over the plate (p2d_use_track) within --track-range, and sands with the arm
where it stands after the last scan pose. Put that file in BeforeStart instead of the plain one.

    python scripts/make_robot_program.py data/cell/poses.json --url http://<pc>:50000/RPC2 \
        --out data/cell/plate2dxf_test_real.script --track --track-range 350 4055

Sanding (Phase 9c): --sand lands, finds the plate by touch and sands in force mode with the
force asked on the pendant; without it the tool hovers. --tcp-mm sets the TCP along the
flange axis (125 for a Mirka on our cell; 0 = bare flange, as for the camera tests). --mirka
swaps in the Mirka hooks (like --track, in plate2dxf_sand.script next to --out).
--vacuum-do N switches the vacuum pots on at the start. A cell with all of them:

    ... --track --mirka --tcp-mm 125 --vacuum-do 4 --hover-mm 20 --safe-mm 150 [--sand]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRACK_SCAN_MM_S = 100.0   # track speed between scan poses


def read_poses(data) -> list:
    """poses.json as entries for :func:`pose_entry`: a list as it is, or the teach file
    (joints in rad, optional track positions) turned into {"q": deg, "track_mm": t}."""
    if not isinstance(data, dict):
        return data
    joints, track = data["joints_rad"], data.get("track_mm")
    if track is not None and len(track) != len(joints):
        raise ValueError("track_mm and joints_rad differ in length")
    deg = [[math.degrees(v) for v in q] for q in joints]
    if track is None:
        return deg
    return [{"q": q, "track_mm": t} for q, t in zip(deg, track, strict=True)]


def pose_entry(p) -> tuple[list[float], float | None]:
    """A poses.json entry: a joint list in degrees, or {"q": [...], "track_mm": x}."""
    if isinstance(p, dict):
        q, t = p["q"], p.get("track_mm")
        return [float(v) for v in q], None if t is None else float(t)
    return [float(v) for v in p], None


def sweep(kind: str, poses: list, result: str, skip: tuple[int, ...] = ()) -> list[str]:
    lines = [f'p2d_begin("{kind}")']
    for i, p in enumerate(poses):
        if i in skip:  # keeps the numbers: a name stays tied to its calibration pose
            continue
        q, track = pose_entry(p)
        rad = [round(math.radians(v), 5) for v in q]
        if track is not None:
            lines.append(f"p2d_track_goto({track}, {TRACK_SCAN_MM_S})")
        lines += [f"movej({rad}, a=0.6, v=0.5)", "sleep(0.5)", f'p2d_capture("pose_{i:02d}")']
    return [*lines, f"{result} = p2d_process(p2d_test_thickness)"]


LIB_VERSION = 4          # p2d_lib_version the program needs


def program(poses: list, url: str, hover_mm: float, safe_mm: float,
            pot_mm: float, skip_calib: bool = False, skip: tuple[int, ...] = (),
            method: str = "depth", track_range: tuple[float, float] | None = None,
            sand: bool = False, tcp_mm: float = 0.0, vacuum_do: int = -1,
            spin_land: bool = False, spin_lift: bool = False) -> str:
    """``track_range`` (min, max mm): the track parks the arm over the plate (Festo hooks).
    ``sand``: force mode and the Mirka; ``tcp_mm``: TCP along the flange axis;
    ``vacuum_do`` >= 0: switch the vacuum pots on at the start. ``spin_land``/``spin_lift``:
    sand mode, the Mirka spins on the diagonal landing / lift-off."""
    depth = method == "depth"
    what = "Sanding test" if sand else "Camera test"
    tool = "bare flange as TCP" if not tcp_mm else f"TCP {tcp_mm:g} mm along the flange axis"
    force_q = "Force (N), 5 to 30" if sand else "Force (N), not used, enter 20"
    track = [] if track_range is None else [
        "global p2d_use_track = True",
        f"global p2d_track_min_mm = {float(track_range[0])}",
        f"global p2d_track_max_mm = {float(track_range[1])}",
        "p2d_track_start()"]
    remove = "Remove the sheets, place the plate" if depth else \
        "Remove the sheets, leave the surface empty"
    calib = ["p2d_connect()", "p2d_load_table()"] if skip_calib else [
        *sweep("calib", poses, "p2d_test_result"),
        "p2d_load_table()",
        "if not p2d_auto_accept:",
        '  popup(p2d_test_result, "Calibrated", blocking=True)',
        f'  popup("{remove}", "plate2dxf", blocking=True)',
        "end"]
    thickness = [] if depth else [  # depth: the top is measured, 10 mm is the STEP thickness
        '  p2d_test_thickness = request_float_from_primary_client("Plate thickness (mm)")']
    empty = [] if depth else [
        *sweep("empty", poses, "p2d_test_result", skip),
        "if not p2d_auto_accept:",
        '  popup("Place the plate, then Continue", "plate2dxf", blocking=True)',
        "end"]
    return "\n".join([
        f"# {what}, generated by scripts/make_robot_program.py. "
        f"{'Force mode and the Mirka' if sand else 'Hover only'}: {tool}.",
        "# Needs plate2dxf_sand.script of 2026-11-10 or later in BeforeStart (re-pick it there:",
        "# PolyScope keeps its own copy). An older one stops the program on p2d_lib_version.",
        f"if p2d_lib_version < {LIB_VERSION}:",
        '  popup("plate2dxf_sand.script in BeforeStart is too old: pick the new file again", '
        '"plate2dxf", error=True, blocking=True)',
        "  halt",
        "end",
        f"global p2d_test_thickness = {10.0 if depth else 1.0}",
        "global p2d_test_speed = 50.0",
        "global p2d_test_force = 20.0",
        "global p2d_test_passes = 1",
        'global p2d_test_result = ""',
        "# Asked first and again until within the library's limits: before anything moves.",
        "if not p2d_auto_accept:",
        *thickness,
        '  p2d_test_speed = request_float_from_primary_client("Speed (mm/s), start with 50")',
        "  while p2d_test_speed < 1 or p2d_test_speed > p2d_max_speed_mm_s:",
        "    p2d_test_speed = request_float_from_primary_client(str_cat("
        '"Speed (mm/s) not allowed: enter 1 to ", p2d_max_speed_mm_s))',
        "  end",
        f'  p2d_test_force = request_float_from_primary_client("{force_q}")',
        "  while p2d_test_force <= 0 or p2d_test_force > p2d_max_force_n:",
        "    p2d_test_force = request_float_from_primary_client(str_cat("
        '"Force (N) not allowed: enter more than 0, at most ", p2d_max_force_n))',
        "  end",
        "  p2d_test_passes = request_integer_from_primary_client(str_cat("
        '"Passes over the whole plate, 1 to ", p2d_max_passes))',
        "  while p2d_test_passes < 1 or p2d_test_passes > p2d_max_passes:",
        "    p2d_test_passes = request_integer_from_primary_client(str_cat("
        '"Passes not allowed: enter 1 to ", p2d_max_passes))',
        "  end",
        "end",
        f'global p2d_url = "{url}"',
        f"set_tcp(p[0, 0, {tcp_mm / 1000:g}, 0, 0, 0])",
        "sleep(0.2)",
        f"global p2d_sand = {sand}",
        f"global p2d_spin_land = {spin_land}",
        f"global p2d_spin_lift = {spin_lift}",
        f"global p2d_vacuum_do = {int(vacuum_do)}",
        "p2d_vacuum_on()",
        "global p2d_use_track = False",
        *track,
        f"global p2d_pot_mm = {pot_mm}",
        f"global p2d_hover_mm = {hover_mm}",
        f"global p2d_safe_mm = {safe_mm}",
        *calib,
        *empty,
        *sweep("plate", poses, "p2d_test_result", skip),
        "p2d_keep_wrist()",
        "p2d_check_path(p2d_test_speed, p2d_test_force, p2d_test_passes)",
        "p2d_accept(p2d_test_result)",
        "p2d_sand_path(p2d_test_speed, p2d_test_force, p2d_test_passes)",
        'textmsg("plate2dxf: done")',
        f'popup("{what} finished", "plate2dxf", blocking=False)',
        'halt  # one run, also when "Program loops forever" is ticked',
        ""])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("poses", type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hover-mm", type=float, default=150.0,
                    help="TCP (the bare flange without --tcp-mm) above the plate top")
    ap.add_argument("--safe-mm", type=float, default=250.0,
                    help="travel, TCP above the plate top")
    ap.add_argument("--pot-mm", type=float, default=0.0, help="markers method only")
    ap.add_argument("--method", choices=["depth", "markers"], default="depth",
                    help="as the scan server's --method")
    ap.add_argument("--skip-calib", action="store_true",
                    help="use the last calibration of the PC: same poses, robot on the same table")
    ap.add_argument("--skip-pose", type=int, action="append", default=[],
                    help="leave this pose out of the empty and plate sweeps; repeatable")
    ap.add_argument("--track", action="store_true",
                    help="the Festo track parks the arm over the plate; writes the "
                         "library with the Festo hooks next to --out")
    ap.add_argument("--track-range", type=float, nargs=2, default=(350.0, 4055.0),
                    metavar=("MIN", "MAX"), help="track range the park position may use, mm")
    ap.add_argument("--sand", action="store_true",
                    help="force mode and the Mirka (default: hover)")
    ap.add_argument("--mirka", action="store_true",
                    help="the Mirka hooks, in the library written next to --out")
    ap.add_argument("--tcp-mm", type=float, default=None,
                    help="TCP along the flange axis, mm, to the disc face (0: bare flange); "
                         "needed with --sand, --mirka and --track")
    ap.add_argument("--vacuum-do", type=int, default=-1,
                    help="digital output of the vacuum pots, on at the start (-1: none)")
    ap.add_argument("--spin-land", action="store_true",
                    help="sand mode: after the touch the Mirka starts and the spinning disc "
                         "lands on the diagonal (default: Mirka on standing on the plate)")
    ap.add_argument("--spin-lift", action="store_true",
                    help="sand mode: the Mirka spins on the diagonal lift-off, off at its top")
    a = ap.parse_args()
    try:
        poses = read_poses(json.loads(a.poses.read_text()))
    except (KeyError, ValueError, TypeError) as exc:
        ap.error(f"{a.poses}: not a poses file ({exc})")
    with_track = [pose_entry(p)[1] is not None for p in poses]
    if any(with_track) and not a.track:
        ap.error("poses with track_mm need --track (without it the program drives a simulated "
                 "track and reports wrong track positions)")
    if any(with_track) and not all(with_track):
        ap.error("give every pose a track_mm, or none")
    if (a.sand or a.mirka or a.track) and a.tcp_mm is None:
        ap.error("--sand, --mirka and --track need --tcp-mm: the TCP must be the disc face")
    if a.sand and not a.tcp_mm:
        ap.error("--sand needs the disc face as TCP, not the bare flange (--tcp-mm 0)")
    a.out.write_text(program(poses, a.url, a.hover_mm, a.safe_mm,
                             a.pot_mm, a.skip_calib, tuple(a.skip_pose), a.method,
                             tuple(a.track_range) if a.track else None, a.sand,
                             a.tcp_mm or 0.0,
                             a.vacuum_do, a.spin_land, a.spin_lift))
    print(f"wrote {a.out}")
    if a.track or a.mirka:
        import sys

        sys.path.insert(0, str(REPO / "src"))
        from plate2dxf.cobot.ursim import with_hooks

        def hooks(name, on):
            return (REPO / "ur" / name).read_text() if on else None

        lib = a.out.parent / "plate2dxf_sand.script"
        lib.write_text(with_hooks((REPO / "ur" / "plate2dxf_sand.script").read_text(),
                                  hooks("plate2dxf_hooks_festo.script", a.track),
                                  hooks("plate2dxf_hooks_mirka.script", a.mirka)))
        kinds = " and ".join(n for n, on in (("Festo", a.track), ("Mirka", a.mirka)) if on)
        print(f"wrote {lib} (with the {kinds} hooks): put it in BeforeStart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
