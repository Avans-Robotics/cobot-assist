"""RealSense D435 capture backend (Phase 1; R2.1).

The production capture device. ``pyrealsense2`` is an optional extra and is
imported lazily, so importing this module never fails on machines without it.
Hardware-verified on a D435 (2026-05-29).

**Photometric consistency (critical for two-shot differencing).** The D435's
auto-exposure / auto-white-balance re-adjust between the empty and with-plate shots,
making the *whole frame* appear changed (R2.6b/R2.7). This backend **lets AE/AWB adapt
to the (empty) scene, then disables them to *freeze* the converged values** so both
shots share identical, scene-appropriate settings — correct in a dim room and in
bright sun alike. Two hardware facts drive the implementation:

  * the device **persists** the AE enable flag across sessions, so we must explicitly
    re-enable AE/AWB at start (a prior freeze would otherwise leave them off — the
    cause of an early sunlit overexposure);
  * the exposure option *read-back is stale while AE is on*, and frame metadata is
    unavailable on this platform, so we do **not** read a value — disabling AE simply
    holds whatever it had converged to.

**Two usage flows:**
  * **CLI / scripted two-shot** — just call :meth:`capture`; the first capture converges
    + freezes on the (empty) scene, the second reuses it.
  * **GUI live preview** — :meth:`start_preview` + :meth:`preview` stream with AE/AWB
    *on* (so the operator sees a well-exposed image while framing); the freeze is then
    triggered explicitly by :meth:`lock` at the moment the EMPTY frame is captured.

Disable the freeze entirely with ``lock_exposure=False``.

**Depth (Phase 9a).** With ``depth=True`` the depth stream runs too, aligned to the colour
image; every capture keeps the per-pixel median of a few depth frames in ``last_depth``
(uint16 image, mm per unit).
The D435 measures from about 0.2 m (848 x 480) or 0.28 m (1280 x 720) upwards.
"""

from __future__ import annotations

import numpy as np

from .base import Camera
from .frame import Frame

# D435 native RGB option used by default.
DEFAULT_RESOLUTION = (1280, 720)
# Depth stream: the D435's best depth mode, and the one with the shortest minimum distance.
DEPTH_RESOLUTION = (848, 480)
DEPTH_FRAMES = 5
# On a USB 2 link the D435 offers these resolutions only at lower rates (colour 1280x720 up
# to 15 fps, depth 848x480 up to 10 fps; measured 2026-12-07 through a 10 m active cable
# that links the camera at USB 2.1: 83 aligned pairs in 6 s). The robot stands still at
# every shot, so the rate does not matter.
USB2_FPS = (15, 10)


def stream_fps(usb: str | None, fps: int) -> tuple[int, int]:
    """(colour fps, depth fps) for a camera on USB ``usb`` ("3.2", "2.1", None = unknown)."""
    if usb is not None and usb.startswith("2"):
        return min(fps, USB2_FPS[0]), min(fps, USB2_FPS[1])
    return fps, fps


def _usb_of(rs, serial: str | None) -> str | None:  # pragma: no cover - requires hardware
    """USB type of the camera that will be opened, before opening it."""
    try:
        for dev in rs.context().query_devices():
            if serial is None or dev.get_info(rs.camera_info.serial_number) == serial:
                if dev.supports(rs.camera_info.usb_type_descriptor):
                    return dev.get_info(rs.camera_info.usb_type_descriptor)
                return None
    except Exception:  # noqa: BLE001 - the start reports a missing camera properly
        return None
    return None


def merge_depth(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of depth frames (uint16, 0 = no data), over the frames that have
    data; a pixel without data in half of the frames or more stays 0."""
    stack = np.stack([np.asarray(f) for f in frames]).astype(np.float32)
    valid = stack > 0
    stack[~valid] = np.nan
    enough = valid.sum(axis=0) * 2 > len(frames)
    stack[:, ~enough] = 0.0                      # no all-nan columns for nanmedian
    return np.where(enough, np.nanmedian(stack, axis=0), 0).round().astype(np.uint16)


def list_realsense_devices() -> list[dict[str, str]]:
    """Enumerate connected RealSense cameras as ``[{"serial", "name"}, …]``.

    Returns an empty list when ``pyrealsense2`` is not installed *or* no device is
    attached — it never raises — so the GUI can populate a camera dropdown (or show a
    "no camera" notice) without a try/except at the call site. Uses the cross-platform
    ``pyrealsense2`` context API, so it behaves identically on Linux and Windows.
    """
    try:
        import pyrealsense2 as rs
    except ImportError:
        return []
    try:  # pragma: no cover - requires the optional extra + (optionally) hardware
        devices = []
        for dev in rs.context().query_devices():
            devices.append({
                "serial": dev.get_info(rs.camera_info.serial_number),
                "name": dev.get_info(rs.camera_info.name),
            })
        return devices
    except Exception:  # noqa: BLE001 - driver/backend hiccup -> treat as "none"
        return []


class RealSenseCamera(Camera):
    """Intel RealSense D435 RGB capture via pyrealsense2 (locked exposure/WB)."""

    def __init__(self, resolution: tuple[int, int] = DEFAULT_RESOLUTION,
                 fps: int = 30, warmup_frames: int = 45, lock_exposure: bool = True,
                 serial: str | None = None, depth: bool = False,
                 depth_resolution: tuple[int, int] = DEPTH_RESOLUTION,
                 depth_frames: int = DEPTH_FRAMES):
        try:
            import pyrealsense2 as rs  # noqa: F401 - presence check
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "pyrealsense2 is not installed. Install the optional extra:\n"
                "    pip install -e \".[realsense]\"\n"
                "(or use image files / the synthetic generator without a camera)."
            ) from exc
        self._rs = rs
        self._resolution = resolution
        self._fps = fps
        self._warmup = warmup_frames
        self._lock_exposure = lock_exposure
        # Optional device serial — picks a specific unit when several are attached
        # (from list_realsense_devices()). None = the first device the driver offers.
        self._serial = serial
        self._depth, self._depth_resolution = depth, depth_resolution
        self._depth_frames = max(int(depth_frames), 1)
        self._align, self._depth_unit_mm = None, 1.0
        #: depth of the last capture, aligned to its image: (uint16, mm per unit), or None
        self.last_depth: tuple[np.ndarray, float] | None = None
        self.usb: str | None = None  # "3.2" or "2.1"; on USB 2 the frame rates drop (stream_fps)
        self._pipeline = None
        self._sensor = None
        self._align = None
        self._started = False
        self._locked_done = False
        self._locked: dict = {}

    # --------------------------------------------------------------- internals
    def _color_sensor(self, pipeline):  # pragma: no cover - requires hardware
        rs = self._rs
        dev = pipeline.get_active_profile().get_device()
        for sensor in dev.query_sensors():
            if sensor.get_info(rs.camera_info.name) == "RGB Camera":
                return sensor
        return None

    def _set_auto(self, sensor, enabled: bool) -> None:  # pragma: no cover - hardware
        """Enable/disable auto-exposure + auto-white-balance.

        Disabling holds (freezes) whatever values AE/AWB had converged to — that is how
        we keep the two shots photometrically identical without reading a (stale) value.
        """
        rs = self._rs
        value = 1.0 if enabled else 0.0
        try:
            if sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, value)
            if sensor.supports(rs.option.enable_auto_white_balance):
                sensor.set_option(rs.option.enable_auto_white_balance, value)
        except Exception as exc:  # noqa: BLE001 - best-effort
            self._locked["auto_error"] = str(exc)

    def _start_stream(self):  # pragma: no cover - requires hardware
        """Start streaming with AE/AWB enabled; does not freeze."""
        if self._started:
            return
        rs = self._rs
        width, height = self._resolution
        pipeline = rs.pipeline()
        config = rs.config()
        if self._serial is not None:
            config.enable_device(self._serial)
        self.usb = _usb_of(rs, self._serial)
        color_fps, depth_fps = stream_fps(self.usb, self._fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, color_fps)
        if self._depth:
            dw, dh = self._depth_resolution
            config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, depth_fps)
        try:
            profile = pipeline.start(config)
        except RuntimeError as exc:
            # Turn the terse "No device connected" (and similar) into a message the
            # operator can act on; the GUI surfaces this in a dialog rather than crashing.
            raise RuntimeError(
                f"Could not start the RealSense camera: {exc}. Check that a D435 is "
                "connected and not already in use by another application."
            ) from exc
        self._pipeline = pipeline
        dev = profile.get_device()
        if dev.supports(rs.camera_info.usb_type_descriptor):
            self.usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        if self._depth:
            self._align = rs.align(rs.stream.color)
            self._depth_unit_mm = 1000.0 * dev.first_depth_sensor().get_depth_scale()
        self._sensor = self._color_sensor(pipeline) if self._lock_exposure else None
        # (Re-)enable AE/AWB — the device persists this flag across sessions, so a
        # previous freeze could otherwise leave the camera stuck at a fixed exposure.
        if self._sensor is not None:
            self._set_auto(self._sensor, True)
        self._started = True

    def _grab(self, extra_meta: dict | None = None) -> Frame:  # pragma: no cover
        while self._pipeline.poll_for_frames():  # queued frames are old: the arm was still moving
            pass
        frames = self._pipeline.wait_for_frames()
        if self._depth:
            depths = []
            for i in range(self._depth_frames):
                if i:
                    frames = self._pipeline.wait_for_frames()
                frames = self._align.process(frames)
                d = frames.get_depth_frame()
                if not d:
                    raise RuntimeError("RealSense returned no depth frame")
                depths.append(np.asanyarray(d.get_data()).copy())
            self.last_depth = (merge_depth(depths), self._depth_unit_mm)
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("RealSense returned no color frame")
        image = np.asanyarray(color.get_data()).copy()
        meta = {"resolution": self._resolution, "fps": self._fps, "locked": dict(self._locked)}
        if extra_meta:
            meta.update(extra_meta)
        return Frame(image=image, source="realsense", meta=meta)

    # ----------------------------------------------------------- live preview
    def start_preview(self) -> None:  # pragma: no cover - requires hardware
        """Begin streaming with AE/AWB adapting, for the framing preview (no freeze)."""
        self._start_stream()
        if self._sensor is not None and not self._locked_done:
            self._set_auto(self._sensor, True)
        for _ in range(2):  # prime the stream
            self._pipeline.wait_for_frames()

    def preview(self) -> Frame:  # pragma: no cover - requires hardware
        """Grab one live frame (AE/AWB still adapting unless already locked)."""
        self._start_stream()
        return self._grab({"preview": True})

    # ----------------------------------------------------------------- lock
    def lock(self) -> None:  # pragma: no cover - requires hardware
        """Converge AE/AWB on the current (EMPTY) scene, then freeze for the session.

        Call this immediately before capturing the empty frame so the with-plate frame
        reuses the same scene-appropriate exposure. Idempotent.
        """
        self._start_stream()
        if not self._lock_exposure or self._locked_done:
            return
        if self._sensor is not None:
            self._set_auto(self._sensor, True)
            for _ in range(self._warmup):  # converge on the empty scene
                self._pipeline.wait_for_frames()
            self._set_auto(self._sensor, False)  # freeze
            for _ in range(5):  # settle past the auto->manual transition
                self._pipeline.wait_for_frames()
            self._locked["auto_exposure_frozen"] = True
        self._locked_done = True

    # ---------------------------------------------------------------- capture
    def capture(self) -> Frame:  # pragma: no cover - requires hardware
        """Grab a frame. If exposure locking is on and not yet locked, lock first — so a
        scripted two-shot (capture empty, then plate) freezes on the empty scene."""
        self._start_stream()
        if self._lock_exposure and not self._locked_done:
            self.lock()
        return self._grab()

    def intrinsics(self) -> tuple[np.ndarray, tuple[int, int]]:  # pragma: no cover
        """Factory intrinsics of the colour stream: (3x3 K, (width, height)). Distortion
        is ignored (the D435 colour stream reports it as zero)."""
        self._start_stream()
        rs = self._rs
        intr = (self._pipeline.get_active_profile().get_stream(rs.stream.color)
                .as_video_stream_profile().get_intrinsics())
        k = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]])
        return k, (int(intr.width), int(intr.height))

    def close(self) -> None:  # pragma: no cover - requires hardware
        if self._pipeline is not None:
            self._pipeline.stop()
        self._pipeline = None
        self._sensor = None
        self._started = False
        self._locked_done = False
