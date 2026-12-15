"""plate2dxf-sweep: the robot sweep, from the command line (Phase 6c).

Folders (images are matched by file name, one name per robot pose, e.g. pose_00.png):

    calib/                 one-time: marker sheets on the empty table, one photo per pose
      pose_00.png ...
      intrinsics.json      camera intrinsics (written by `capture`); enables the
                           thickness correction
    run/                   per plate
      empty/pose_00.png ...
      plate/pose_00.png ...

    With --robot, each shot folder also gets robot_poses.json: per pose the joints and
    the flange pose the photo was taken at.

Subcommands:
  demo       write a synthetic sweep (calib/, run/, boards.json) to try everything
  teach      freedrive the arm to each camera pose, Enter records it -> poses.json (8b)
  capture    take the photos with the D435; the robot drives to each pose (--robot), or
             a prompt asks to move it there
  calibrate  calib/ + boards.json -> sweep_calib.json (with robot_poses.json in calib/:
             also the table frame in the robot base)
  run        run/ + sweep_calib.json -> DXF (and STEP)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2

from ..calib import CalibrationError, load_sheet_manifest, save_sheet_manifest
from ..cobot.handeye import MAX_RESIDUAL_MM, solve_robot_frame
from ..cobot.robot import DEFAULT_SPEED, MAX_SPEED, MIN_SPEED, load_poses, save_poses
from ..step import DEFAULT_THICKNESS_MM, STEP_MISSING_HINT, step_available
from ..stitch.sweep import (
    calibrate_sweep,
    load_intrinsics,
    load_sweep_calibration,
    read_images,
    run_sweep,
    save_intrinsics,
    save_sweep_calibration,
    write_images,
)


def _demo(args) -> int:
    from ..testing.sweep import demo_sweep

    sw = demo_sweep(thickness_mm=args.thickness_mm)
    out = args.out_dir
    write_images(out / "calib", dict(zip(sw.names, sw.calib, strict=True)))
    save_intrinsics(out / "calib" / "intrinsics.json", sw.truth.intrinsics,
                    sw.calib[0].shape[1::-1])
    write_images(out / "run" / "empty", dict(zip(sw.names, sw.empty, strict=True)))
    write_images(out / "run" / "plate", dict(zip(sw.names, sw.plate, strict=True)))
    save_sheet_manifest(out / "boards.json", sw.sheet_set)
    print(f"[sweep] wrote a synthetic {len(sw.names)}-pose sweep ({args.thickness_mm:g} mm "
          f"plate) -> {out}/ (calib/, run/, boards.json)")
    return 0


def _open_camera():  # pragma: no cover - requires hardware; patched in tests
    from ..capture.realsense import RealSenseCamera

    return RealSenseCamera()


SETTLE_S = 0.5  # wait after a robot move before the photo


def _open_robot(host: str, control: bool = True):  # pragma: no cover - patched in tests
    from ..cobot.robot import URRobot

    return URRobot(host, control)


def _teach(args) -> int:
    print(f"[sweep] connecting to the robot at {args.robot} ...")
    try:
        robot = _open_robot(args.robot, control=False)
    except RuntimeError as exc:
        print(f"[sweep] cannot reach the robot at {args.robot}: {exc}")
        return 1
    joints, track = [], []
    try:  # saved after every pose, so Ctrl-C keeps what was taught
        print("Freedrive the arm to each camera pose. Enter records it, q finishes.")
        while input(f"pose_{len(joints):02d}: Enter = record, q = done ").strip().lower() != "q":
            joints.append(robot.joints())
            if args.track:
                track.append(_ask_track(track[-1] if track else None))
            save_poses(args.poses_file, joints, track if args.track else None)
            print("  joints (deg): " + ", ".join(f"{math.degrees(v):.1f}" for v in joints[-1])
                  + (f", track {track[-1]:g} mm" if args.track else ""))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        robot.close()
    if not joints:
        print("[sweep] no poses recorded, nothing written.")
        return 1
    print(f"[sweep] wrote {len(joints)} pose(s) -> {args.poses_file}")
    return 0


def _ask_track(last: float | None) -> float:
    """The track position of the pose just recorded, typed from the pendant (Installation >
    Fieldbus > Modbus, signal trackpos); Enter repeats the last one."""
    while True:
        hint = "" if last is None else f" [Enter: {last:g}]"
        text = input(f"  track position (mm) as the pendant shows it{hint}: ").strip()
        if not text and last is not None:
            return last
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if math.isfinite(value):
            return value
        print("  a number in mm, please")


def _capture(args, joints: list[list[float]] | None) -> int:
    """Manual (``joints`` None): a prompt per pose. Robot: drive to each pose, settle, shoot,
    after one "Enter to go" per pass; any robot error or Ctrl-C stops the arm and the capture."""
    out = args.out_dir
    n = args.poses if joints is None else len(joints)
    names = [f"pose_{i:02d}" for i in range(n)]
    robot = cam = None
    try:
        if joints is not None:
            print(f"[sweep] connecting to the robot at {args.robot} ...")
            robot = _open_robot(args.robot)
        cam = _open_camera()
        cam.intrinsics()  # starts the stream: no camera fails here, not after a move
    except Exception as exc:
        for dev in (cam, robot):
            if dev is not None:
                dev.close()
        print(f"[sweep] {exc}")
        return 1
    try:
        def shoot_all(folder: Path) -> None:
            if robot is None:
                for name in names:
                    input(f"Move the robot to {name}, then press Enter ")
                    write_images(folder, {name: cam.capture().image})
                return
            input(f"The robot drives to {n} pose(s) at {args.speed:g} rad/s. "
                  "Clear the cell, then press Enter to go ")
            record = {}
            for name, q in zip(names, joints, strict=True):
                print(f"  -> {name}")
                robot.move_to(q, args.speed)
                time.sleep(SETTLE_S)
                write_images(folder, {name: cam.capture().image})
                record[name] = {"joints_rad": robot.joints(), "flange_pose": robot.flange_pose()}
                (folder / "robot_poses.json").write_text(json.dumps(record, indent=2))

        if args.kind == "calib":
            print("Lay the marker sheets on the EMPTY table.")
            shoot_all(out)
            k, size = cam.intrinsics()
            save_intrinsics(out / "intrinsics.json", k, size)
        else:
            print("Table EMPTY (no plate).")
            shoot_all(out / "empty")
            input("Place the plate, then press Enter ")
            shoot_all(out / "plate")
    except (Exception, KeyboardInterrupt) as exc:
        if robot is None:
            raise
        print(f"[sweep] stopped: {str(exc) or type(exc).__name__}")
        return 1
    finally:
        cam.close()
        if robot is not None:
            robot.close()
    print(f"[sweep] wrote {n} {args.kind} pose(s) -> {out}/")
    return 0


def _calibrate(args, parser) -> int:
    try:
        sheets = load_sheet_manifest(args.board)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"--board: {exc}")
    intr_path = args.intrinsics or args.calib_dir / "intrinsics.json"
    k = None
    if intr_path.exists():
        try:
            k, _ = load_intrinsics(intr_path)
        except ValueError as exc:
            parser.error(f"--intrinsics: {exc}")
    elif args.intrinsics is not None:
        parser.error(f"--intrinsics: {intr_path} not found")
    images = read_images(args.calib_dir)
    if not images:
        parser.error(f"no images in {args.calib_dir}")
    try:
        cal = calibrate_sweep(images, sheets, k)
    except CalibrationError as exc:
        print(f"[sweep] calibration failed: {exc}")
        return 1
    robot_poses = args.calib_dir / "robot_poses.json"
    if robot_poses.exists() and k is not None:
        try:
            flange = {n: r["flange_pose"] for n, r in json.loads(robot_poses.read_text()).items()}
            cal.robot = solve_robot_frame({n: p.image_to_mm for n, p in cal.poses.items()},
                                          k, flange)
        except (ValueError, KeyError, TypeError, cv2.error) as exc:
            print(f"  ! robot frame not solved: {exc}")
        else:
            res = cal.robot["residual_mm"]
            print("  robot frame  : camera position fit " +
                  ", ".join(f"{n} {v:.1f}" for n, v in res.items()) + " mm")
            if max(res.values()) > MAX_RESIDUAL_MM:
                cal.warnings.append(f"Robot frame fit is off by up to {max(res.values()):.0f} mm "
                                    "(camera loose on the flange, or poses too alike?).")
                print(f"  ! {cal.warnings[-1]}")
    path = save_sweep_calibration(args.out, cal)
    print(f"  poses        : {', '.join(cal.poses)}")
    print(f"  residual_mm  : {cal.residual_rms_mm:.3f} rms")
    for name, pose in cal.poses.items():
        cam = "" if pose.camera_mm is None else \
            f"camera at x {pose.camera_mm[0]:.0f}, y {pose.camera_mm[1]:.0f}, " \
            f"{pose.camera_mm[2]:.0f} mm high"
        print(f"  {name:12s} : {cal.per_pose_rms_mm[name]:.3f} mm rms  {cam}")
    for warn in cal.warnings:
        print(f"  ! {warn}")
    print(f"[sweep] wrote calibration -> {path}")
    return 0


def _run(args, parser) -> int:
    if not math.isfinite(args.thickness_mm) or args.thickness_mm < 0:
        parser.error("--thickness-mm must be a finite number >= 0")
    if args.step:
        if not step_available():
            parser.error(STEP_MISSING_HINT)
        if args.thickness_mm <= 0:
            parser.error("--step needs --thickness-mm > 0")
        if args.out.suffix.lower() in (".step", ".stp"):
            parser.error("--out is the DXF path; the STEP is written next to it as .step")
    try:
        cal = load_sweep_calibration(args.calib)
    except (OSError, ValueError) as exc:
        parser.error(f"--calib: {exc}")
    try:
        result = run_sweep(read_images(args.run_dir / "empty"),
                           read_images(args.run_dir / "plate"), cal,
                           thickness_mm=args.thickness_mm, simplify_mm=args.simplify,
                           diff_kwargs={"normalize_illumination": False} if args.no_normalize
                           else None)
    except (OSError, ValueError) as exc:
        print(f"[sweep] run failed: {exc}")
        return 1
    n_out = 0 if result.outline_mm is None else len(result.outline_mm)
    print(f"  ok           : {result.ok}")
    print(f"  outline pts  : {n_out}   holes: {len(result.holes_mm)}")
    for warn in result.warnings:
        print(f"  ! {warn}")
    if args.overlay is not None:
        from ..review import draw_overlay

        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), draw_overlay(result.debug["mosaic"], result))
        print(f"[sweep] wrote overlay -> {args.overlay}")
    if not result.ok:
        print("[sweep] no valid geometry; DXF/STEP not written.")
        return 1
    if args.step:  # STEP first: if the solid is rejected, no half-finished job is left
        try:
            step = result.export_step(args.out.with_suffix(".step"), args.thickness_mm)
        except (RuntimeError, ValueError) as exc:
            print(f"[sweep] STEP export failed, nothing written: {exc}")
            return 1
        print(f"[sweep] wrote STEP ({args.thickness_mm:g} mm thick) -> {step}")
    print(f"[sweep] wrote DXF -> {result.export_dxf(args.out)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Robot sweep: N poses -> one plate DXF/STEP.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="write a synthetic sweep to try the other commands")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--thickness-mm", type=float, default=DEFAULT_THICKNESS_MM)

    p = sub.add_parser("teach", help="freedrive the arm to each pose, record -> poses.json")
    p.add_argument("poses_file", type=Path)
    p.add_argument("--robot", required=True, help="robot IP address")
    p.add_argument("--track", action="store_true",
                   help="also ask the track position of each pose (robot on a track)")

    p = sub.add_parser("capture", help="take the sweep photos with the D435")
    p.add_argument("kind", choices=["calib", "run"])
    p.add_argument("out_dir", type=Path)
    p.add_argument("--poses", required=True,
                   help="number of poses; with --robot the poses.json from `teach`")
    p.add_argument("--robot", default=None, help="robot IP address: the robot drives itself")
    p.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                   help=f"robot joint speed, rad/s (default {DEFAULT_SPEED:g}, max {MAX_SPEED:g})")

    p = sub.add_parser("calibrate", help="calib/ + boards.json -> sweep_calib.json")
    p.add_argument("calib_dir", type=Path)
    p.add_argument("--board", type=Path, required=True, help="boards.json sheet manifest")
    p.add_argument("--intrinsics", type=Path, default=None,
                   help="intrinsics.json (default: the one in calib_dir, if present)")
    p.add_argument("--out", type=Path, default=Path("data/sweep_calib.json"))

    p = sub.add_parser("run", help="run/ (empty/, plate/) + calibration -> DXF/STEP")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--calib", type=Path, required=True, help="sweep_calib.json")
    p.add_argument("--thickness-mm", type=float, default=DEFAULT_THICKNESS_MM,
                   help="plate thickness: corrects the parallax and extrudes the STEP "
                        f"(default {DEFAULT_THICKNESS_MM:g})")
    p.add_argument("--simplify", type=float, default=0.3, help="contour tolerance, mm")
    p.add_argument("--out", type=Path, default=Path("data/plate.dxf"))
    p.add_argument("--step", action="store_true", help="also write a STEP next to --out")
    p.add_argument("--overlay", type=Path, default=None,
                   help="save the stitched mosaic with the result drawn on it")
    p.add_argument("--no-normalize", action="store_true",
                   help="skip the empty->plate brightness fit; use it when the plate fills "
                        "most of each view (the fit then follows the plate, not the light). "
                        "The capture locks exposure for the whole sweep, so little is lost")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return _demo(args)
    if args.cmd == "teach":
        return _teach(args)
    if args.cmd == "capture":
        joints = None
        if args.robot is not None:
            if not MIN_SPEED <= args.speed <= MAX_SPEED:
                parser.error(f"--speed must be in [{MIN_SPEED:g}, {MAX_SPEED:g}] rad/s")
            try:
                joints = load_poses(args.poses)
            except (OSError, ValueError) as exc:
                parser.error(f"--poses: {exc}")
        else:
            try:
                args.poses = int(args.poses)
            except ValueError:
                parser.error("--poses: a number of poses (or poses.json together with --robot)")
            if args.poses < 1:
                parser.error("--poses must be >= 1")
        return _capture(args, joints)
    if args.cmd == "calibrate":
        return _calibrate(args, parser)
    return _run(args, parser)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
