"""two_shot — capture/produce an empty + with-plate pair and run sanity checks.

Development-plan Phase 1 deliverable (R2.4). Backends:
  * synthetic : generate a scene (no hardware) — for demos/validation.
  * file      : load --empty / --plate image paths (e.g. real sample photos).
  * realsense : interactive two-shot capture from a D435 (optional extra).

Saves ``empty.png`` + ``plate.png`` (with JSON sidecars) to --out-dir and prints
the :class:`SanityReport` (resolution match, camera-moved, lighting-changed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..capture import Frame, capture_two_shot, check_pair
from ..capture.two_shot import SanityReport, TwoShotResult


def _print_report(report: SanityReport) -> None:
    print("--- two-shot sanity (R2.6/R2.7) ---")
    print(f"  same_resolution : {report.same_resolution}")
    print(f"  camera_moved    : {report.camera_moved}  (shift {report.shift_px:.2f}px)")
    print(f"  lighting_changed: {report.lighting_changed}  "
          f"(delta {report.brightness_delta:.1f})")
    print(f"  OK              : {report.ok}")
    for note in report.notes:
        print(f"  ! {note}")


def _from_synthetic() -> TwoShotResult:
    from ..testing import make_scene
    scene = make_scene(plate_size_mm=(200, 120), seed=0)
    empty = Frame(scene.empty, source="synthetic")
    plate = Frame(scene.plate, source="synthetic")
    return TwoShotResult(empty=empty, plate=plate, sanity=check_pair(empty, plate))


def _from_files(empty_path: Path, plate_path: Path) -> TwoShotResult:
    empty = Frame.load(empty_path)
    plate = Frame.load(plate_path)
    return TwoShotResult(empty=empty, plate=plate, sanity=check_pair(empty, plate))


def _from_realsense() -> TwoShotResult:  # pragma: no cover - requires hardware
    from ..capture.realsense import RealSenseCamera
    with RealSenseCamera() as cam:
        return capture_two_shot(cam)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-shot capture + sanity checks.")
    parser.add_argument("--source", choices=["synthetic", "file", "realsense"],
                        default="synthetic")
    parser.add_argument("--empty", type=Path, help="empty-surface image (source=file)")
    parser.add_argument("--plate", type=Path, help="with-plate image (source=file)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/two_shot"))
    args = parser.parse_args(argv)

    if args.source == "file":
        if not (args.empty and args.plate):
            parser.error("source=file requires --empty and --plate")
        result = _from_files(args.empty, args.plate)
    elif args.source == "realsense":
        result = _from_realsense()
    else:
        result = _from_synthetic()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.empty.save(args.out_dir / "empty.png")
    result.plate.save(args.out_dir / "plate.png")
    print(f"[two_shot] saved pair to {args.out_dir}/")
    _print_report(result.sanity)
    return 0 if result.sanity.same_resolution else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
