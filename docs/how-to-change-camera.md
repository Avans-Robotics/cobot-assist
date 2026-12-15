# How to change / add a camera

**Short answer: easy, by design.** Capture is decoupled from processing. The whole
pipeline (differencing → ArUco calibration → contour → DXF → review) operates on plain
**BGR `numpy` images** through one small abstraction, so swapping the camera touches only
a thin adapter. Nothing in `diff/`, `calib/`, `contour/`, `dxf/`, `pipeline.py` or
`review/` changes.

## The contract
A camera is any subclass of [`plate2dxf.capture.Camera`](../src/plate2dxf/capture/base.py)
that implements one method:

- `capture(self) -> Frame`: grab one frame and return a [`Frame`](../src/plate2dxf/capture/frame.py)
  whose `image` is an **`HxWx3` `uint8` BGR** array (OpenCV order). Optionally set
  `source` and `meta`.
- `close(self)`: release resources (optional; default no-op). `Camera` is also a
  context manager.

That's the entire interface. The existing backend is
[`RealSenseCamera`](../src/plate2dxf/capture/realsense.py). For the robot route a camera also has
to give depth: see `D435Sweep` in [`cli/scan_server.py`](../src/plate2dxf/cli/scan_server.py).

## Steps to add a new camera
For example the planned ~12 MP global-shutter sensor, an industrial GigE/USB3 (GenICam)
camera, or even a plain webcam.

1. **Write the adapter** `src/plate2dxf/capture/<name>.py`:

   ```python
   import numpy as np
   from .base import Camera
   from .frame import Frame

   class MyCamera(Camera):
       def __init__(self, ...):
           import some_sdk          # lazy import => stays an OPTIONAL dependency
           self._dev = some_sdk.open(...)
           # configure resolution; prefer fixed/known exposure (see "gotchas" below)

       def capture(self) -> Frame:
           arr = self._dev.grab()              # ndarray from the SDK
           bgr = to_bgr_uint8(arr)             # convert if it's RGB / 16-bit / mono
           return Frame(image=bgr, source="mycam", meta={"exposure_us": ...})

       def close(self) -> None:
           self._dev.stop()
   ```
   Lazy-import the SDK inside `__init__` (like `RealSenseCamera`) so importing the
   package never requires it on machines without that camera.

2. **Declare the SDK** as an optional extra in [`pyproject.toml`](../pyproject.toml):
   ```toml
   [project.optional-dependencies]
   mycam = ["some-sdk>=x.y"]
   ```
   Install with `pip install -e ".[dev,mycam]"`.

3. **Wire `--source`** in the capture CLI. In
   [`cli/two_shot.py`](../src/plate2dxf/cli/two_shot.py) add a `_from_mycam()` helper and
   `"mycam"` to the `--source` choices (≈4 lines), mirroring `_from_realsense`. (The
   `run_pipeline` CLI consumes *saved files*, so it needs no camera wiring.)

4. **Validate.** The synthetic scenes already exercise the *entire*
   pipeline on images independent of the camera, so accuracy is unaffected by the swap.
   The new backend's live-capture code can only be checked with the device: mark
   hardware-only paths `# pragma: no cover` (as `RealSenseCamera` does) and verify by
   capturing a real pair, then run that pair through `plate2dxf-run`.

## Two camera-specific things to get right
These are the only places a camera choice actually interacts with correctness.

- **Exposure/white-balance consistency between the two shots (R2.6b/R2.7).** Two-shot
  differencing assumes the empty and with-plate frames are photometrically identical.
  - *Auto-exposure camera (like the D435):* let auto-exposure/white-balance **converge
    on the empty scene during warm-up, then hold them fixed** for the with-plate shot.
    (On the D435 the auto-enable flag also *persists across sessions*, so re-enable it at
    start, see `RealSenseCamera`.)
  - *Machine-vision camera:* simplest case: just set a **fixed exposure/gain/white
    balance** and leave it; both shots match automatically.
- **Lens distortion.** ArUco calibration corrects *perspective* (a homography), **not
  radial/barrel distortion**. A good machine-vision lens is usually fine; a wide-angle,
  fisheye, or cheap webcam will bow straight edges and hurt accuracy. If so, **undistort
  each frame inside the adapter's `capture()`** so the rest of the pipeline still sees
  rectilinear images: calibrate intrinsics once with `cv2.calibrateCamera` on a
  checkerboard, then `cv2.undistort` per frame.

## What you do *not* need to change
- **Resolution / accuracy:** the metric scale comes from the ArUco markers, not a
  hard-coded pixel size: a higher-resolution sensor simply improves accuracy. No code
  change.
- **Markers:** still configured via `--marker-mm` / `--board`, dictionary via `--dict`.
- **Processing, DXF, review:** untouched: they only ever see BGR arrays.

