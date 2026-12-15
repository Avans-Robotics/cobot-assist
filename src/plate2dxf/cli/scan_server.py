"""plate2dxf-scan-server: XML-RPC server the UR robot program calls (Phase 8a/8d).

    plate2dxf-scan-server --out data/scans            # listen on 0.0.0.0:50000, log poses only
    plate2dxf-scan-server --camera d435 --boards boards.json   # real sweeps, plot on :8080
    plate2dxf-scan-server --camera d435 --boards boards.json --method markers   # no depth:
                                                      # empty and plate sweep, typed height
    plate2dxf-scan-server --camera sim --sim-shape u --sim-top-mm 110   # desk test
"""

from __future__ import annotations

import argparse
import logging
import math
import threading
from pathlib import Path

from ..calib import load_sheet_manifest
from ..cobot import DEFAULT_PLOT_PORT, DEFAULT_PORT, ScanService, make_plot_server, make_server
from ..cobot.server import METHODS
from ..stitch.depth import DISAGREE_REJECT, MAX_RANGE_MM, MIN_HEIGHT_MM, TOL_MM
from ..testing.plates import PLATES


class D435Sweep:  # pragma: no cover - requires hardware
    """The D435 as a sweep camera: colour, and with ``depth`` the depth stream too.

    Exposure locks on the first shot of a scan kind and holds until another kind except
    "plate" starts, so a plate scan shares the exposure of the empty scan before it."""

    def __init__(self, depth: bool = False):
        from ..capture.realsense import RealSenseCamera  # lazy: pyrealsense2 is optional

        self.cam, self._kind, self._usb_logged = RealSenseCamera(depth=depth), None, False

    def grab(self, kind: str, pose_name: str):
        if kind != self._kind and kind != "plate":
            self.cam.close()  # the next capture converges and locks on the new scene
        self._kind = kind
        image = self.cam.capture().image
        if not self._usb_logged:
            self._usb_logged = True
            logging.info("D435 on USB %s%s", self.cam.usb or "?", "" if (self.cam.usb or "3")
                         .startswith("3") else ": USB 2, colour 15 fps and depth 10 fps")
        return image

    def grab_depth(self, kind: str, pose_name: str):
        return self.cam.last_depth

    def intrinsics(self):
        return self.cam.intrinsics()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="XML-RPC scan server for the UR robot.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--out", type=Path, default=Path("data/scans"),
                        help="one folder per scan with poses.jsonl and the shots")
    parser.add_argument("--camera", choices=["none", "sim", "d435"], default="none",
                        help="none: log poses only (8a); sim: synthetic sweep; d435: RealSense")
    parser.add_argument("--calib", type=Path, default=None,
                        help="sweep_calib.json, written by a calib scan (default: in --out)")
    parser.add_argument("--boards", type=Path, default=None,
                        help="boards.json sheet manifest for calib scans (sim: its own)")
    parser.add_argument("--plot-port", type=int, default=DEFAULT_PLOT_PORT,
                        help="operator page with the latest plot")
    parser.add_argument("--sim-shape", choices=sorted(PLATES), default="holes")
    parser.add_argument("--sim-top-mm", type=float, default=110.0,
                        help="simulated plate top above the table (pots + thickness)")
    parser.add_argument("--sim-thickness-mm", type=float, default=10.0)
    parser.add_argument("--method", choices=METHODS, default="depth",
                        help="depth: the plate from its height in one sweep (default); markers: "
                             "empty and plate sweep from the calibrated poses, typed height")
    parser.add_argument("--depth-tol-mm", type=float, default=TOL_MM,
                        help="depth within this of the plate plane is plate")
    parser.add_argument("--min-height-mm", type=float, default=MIN_HEIGHT_MM,
                        help="depth: the plate top lies at least this far above the table")
    parser.add_argument("--top-offset-mm", type=float, default=0.0,
                        help="depth: added to the measured plate top (tune it when the tool "
                             "lands a little high or low on a real plate)")
    parser.add_argument("--max-depth-mm", type=float, default=MAX_RANGE_MM,
                        help="depth: readings further from the camera are dropped (set it short "
                             "of the floor: a lamp mirrored in a glossy plate reads deeper)")
    parser.add_argument("--max-disagree", type=float, default=100 * DISAGREE_REJECT,
                        metavar="PCT", help="depth: %% of the plate the shots may disagree on "
                                         "before the geometry is rejected")
    args = parser.parse_args(argv)
    for opt, port in (("--port", args.port), ("--plot-port", args.plot_port)):
        if not 0 <= port <= 65535:
            parser.error(f"{opt} {port}: must be in [0, 65535]")
    for opt, v in (("--depth-tol-mm", args.depth_tol_mm), ("--min-height-mm", args.min_height_mm)):
        if not (math.isfinite(v) and v > 0):
            parser.error(f"{opt} must be a number > 0")
    if not (math.isfinite(args.max_depth_mm) and args.max_depth_mm > 0):
        parser.error("--max-depth-mm must be a number > 0")
    if not (math.isfinite(args.max_disagree) and 0 < args.max_disagree <= 100):
        parser.error("--max-disagree must be a percentage in (0, 100]")
    if not (math.isfinite(args.top_offset_mm) and abs(args.top_offset_mm) <= 50):
        parser.error("--top-offset-mm must be a number within +-50")
    try:
        args.out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"--out {args.out}: not a folder or cannot be created ({exc})")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    camera = sheets = None
    if args.boards is not None:
        try:
            sheets = load_sheet_manifest(args.boards)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"--boards: {exc}")
    if args.camera == "sim":
        from ..testing.simcam import SimCamera

        try:
            # depth needs the hand-eye, and that needs poses that differ in rotation
            depth = args.method == "depth"
            camera = SimCamera(args.sim_shape, args.sim_top_mm, args.sim_thickness_mm,
                               tilt_deg=10.0 if depth else 1.5, min_poses=4 if depth else 1)
        except ValueError as exc:
            parser.error(str(exc))
        sheets = camera.sheet_set
        logging.info("simulated camera: %s plate, top %g mm, poses %s", args.sim_shape,
                     args.sim_top_mm, ", ".join(camera.names))
    elif args.camera == "d435":
        camera = D435Sweep(depth=args.method == "depth")
    try:
        service = ScanService(args.out, camera=camera, sheets=sheets,
                              calib_path=args.calib or args.out / "sweep_calib.json",
                              method=args.method, depth_tol_mm=args.depth_tol_mm,
                              min_height_mm=args.min_height_mm,
                              top_offset_mm=args.top_offset_mm,
                              max_depth_mm=args.max_depth_mm,
                              max_disagree=args.max_disagree / 100)
    except (OSError, ValueError) as exc:
        parser.error(f"--calib: {exc}")
    try:
        server = make_server(service, args.host, args.port)
    except OSError as exc:
        parser.error(f"--port {args.port}: cannot listen on {args.host} ({exc})")
    try:
        plot = make_plot_server(service, args.host, args.plot_port)
    except OSError as exc:
        server.server_close()
        parser.error(f"--plot-port {args.plot_port}: cannot listen on {args.host} ({exc})")
    threading.Thread(target=plot.serve_forever, daemon=True).start()
    logging.info("listening on http://%s:%d/RPC2, scans in %s, plot page on port %d, method %s",
                 args.host, server.server_address[1], args.out, plot.server_address[1],
                 args.method)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        plot.shutdown()
        plot.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
