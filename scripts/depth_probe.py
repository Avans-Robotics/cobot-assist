"""Take depth shots with the D435 by hand, for plate2dxf-depth-report (Phase 9a).

    python scripts/depth_probe.py --out data/depth_probe/white_100mm
    python scripts/depth_probe.py --out data/depth_probe/ur5e_100mm --robot <robot-ip>

Enter takes a shot, q ends. Each shot saves the colour image, the depth (median of five
frames) and, with --robot, the flange pose read from the robot's primary interface: listening
only, nothing is sent to the robot. Move the arm on the pendant between shots.

Then: plate2dxf-depth-report <out> [--calib <sweep_calib.json of this camera mounting>]

"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from plate2dxf.capture.realsense import RealSenseCamera
from plate2dxf.cobot.robot import read_flange_pose
from plate2dxf.stitch.sweep import save_intrinsics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="new folder for this set of shots")
    ap.add_argument("--robot", default=None, help="robot address: log the flange pose per shot")
    ap.add_argument("--frames", type=int, default=5, help="depth frames per shot (median)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cam = RealSenseCamera(depth=True, depth_frames=a.frames, lock_exposure=False)
    save_intrinsics(a.out / "intrinsics.json", *cam.intrinsics())
    print(f"D435 on USB {cam.usb or '?'} (on USB 2: colour 15 fps, depth 10 fps)")
    i = len((a.out / "poses.jsonl").read_text().splitlines()) \
        if (a.out / "poses.jsonl").exists() else 0
    try:
        while input(f"shot {i}: Enter to take it, q to end > ").strip().lower() != "q":
            name = f"pose_{i:02d}"
            pose = read_flange_pose(a.robot) if a.robot else None
            image = cam.capture().image
            depth, unit = cam.last_depth
            cv2.imwrite(str(a.out / f"{name}.png"), image)
            cv2.imwrite(str(a.out / f"{name}.depth.png"), depth)
            with open(a.out / "poses.jsonl", "a") as f:
                f.write(json.dumps({"pose_name": name, "flange_pose": pose, "track_mm": 0.0,
                                    "time": time.time(), "depth_unit_mm": unit}) + "\n")
            print(f"  {name}: depth in {100 * (depth > 0).mean():.0f} % of the pixels"
                  + (f", flange {[round(v, 4) for v in pose]}" if pose else ""))
            i += 1
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        cam.close()
    print(f"{i} shots in {a.out}; now: plate2dxf-depth-report {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
