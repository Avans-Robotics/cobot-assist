"""hello_camera: take one picture with the D435 and save it (camera and USB check).

Needs the camera and the ``[realsense]`` extra. Prints the USB version of the link: on
USB 2 the camera runs at a lower frame rate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Take one picture with the D435.")
    parser.add_argument("--out", type=Path, default=Path("data/hello_camera.png"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args(argv)

    from ..capture.realsense import RealSenseCamera  # lazy: pyrealsense2 is optional

    try:
        with RealSenseCamera(resolution=(args.width, args.height), lock_exposure=False) as cam:
            image = cam.capture().image
            usb = cam.usb
    except Exception as exc:  # noqa: BLE001 - no camera, no driver, no extra: one clear line
        raise SystemExit(f"no picture from the D435: {exc}") from exc
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), image):
        raise SystemExit(f"could not write {args.out}")
    print(f"D435 on USB {usb or '?'}, {image.shape[1]}x{image.shape[0]}, saved {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
