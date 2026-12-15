"""Non-Qt application controller for the Phase 7 GUI.

Holds all application state (source, captured frames, parameters, last result) and
orchestrates the proven pipeline (`run_pipeline`), review overlay, and export — with
**no Qt imports**, so it is fully unit-testable without a display. The Qt layer
(:mod:`plate2dxf.app.main_window`) only calls these methods and renders the results.

Sources (R2.4 / R2.5 / Phase 7):
  * ``file``      — operator loads an empty + with-plate image pair;
  * ``synthetic`` — generate a ground-truth scene (demo / validation, no hardware);
  * ``realsense`` — live two-shot capture from the D435 (lock exposure on the EMPTY
    shot, reuse for the plate shot — the validated photometric behaviour);
  * ``sweep``     — a robot sweep folder (empty/, plate/) plus its one-time calibration
    (Phase 6c); several shots are stitched into one plate;
  * ``sweep_demo`` — a synthetic robot sweep, calibrated in memory.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..calib import SheetSet, load_board
from ..capture import Camera
from ..pipeline import PipelineResult, run_pipeline
from ..review import draw_overlay, montage, save_debug
from ..step import DEFAULT_THICKNESS_MM
from ..stitch.sweep import (
    SweepCalibration,
    calibrate_sweep,
    load_intrinsics,
    load_sweep_calibration,
    read_images,
    run_sweep,
    save_sweep_calibration,
)

VALID_SOURCES = ("file", "synthetic", "realsense", "sweep", "sweep_demo")
SWEEP_SOURCES = ("sweep", "sweep_demo")


@dataclass
class PipelineParams:
    """Tunable pipeline inputs exposed in the GUI's Advanced panel."""

    marker_mm: float = 50.0
    dictionary: str = "DICT_4X4_50"
    board_path: Path | None = None
    simplify_mm: float = 0.3
    straighten: bool = True
    diff_thresh: int | None = None
    thickness_mm: float = DEFAULT_THICKNESS_MM   # sweep: parallax correction (and STEP)

    def load_board(self) -> SheetSet | dict[int, np.ndarray] | None:
        """Load the Board JSON: a ``boards.json`` sheet manifest (SheetSet, Phase 6b) or a
        one-board layout ({id: [[x,y]*4]} mm), or None when no file is set."""
        return None if self.board_path is None else load_board(self.board_path)


def _imread(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


class Controller:
    """Application state + orchestration (no Qt). One instance per app session."""

    def __init__(self, params: PipelineParams | None = None):
        self.params = params or PipelineParams()
        self.source: str = "file"
        self.camera: Camera | None = None
        self.empty: np.ndarray | None = None
        self.plate: np.ndarray | None = None
        self.result: PipelineResult | None = None
        # A known marker layout coming from the source itself (synthetic ground truth);
        # overrides params.load_board() when set.
        self._layout_override: dict[int, np.ndarray] | None = None
        self.sweep_empty: dict[str, np.ndarray] | None = None
        self.sweep_plate: dict[str, np.ndarray] | None = None
        self.sweep_calib: SweepCalibration | None = None

    # ------------------------------------------------------------------ sources
    @staticmethod
    def list_cameras() -> list[dict[str, str]]:
        """Connected RealSense cameras as ``[{"serial", "name"}, …]`` (empty if none /
        no ``pyrealsense2``). Drives the GUI's camera dropdown; never raises."""
        from ..capture.realsense import list_realsense_devices

        return list_realsense_devices()

    def set_source(self, source: str, **camera_kwargs) -> None:
        """Switch capture source; clears captured frames + result. ``realsense`` opens
        the camera lazily (kwargs forwarded to ``RealSenseCamera``)."""
        if source not in VALID_SOURCES:
            raise ValueError(f"Unknown source {source!r}; expected one of {VALID_SOURCES}")
        self._close_camera()
        self.source = source
        self.empty = self.plate = self.result = None
        self._layout_override = None
        self.sweep_empty = self.sweep_plate = self.sweep_calib = None
        if source == "realsense":
            from ..capture.realsense import RealSenseCamera
            self.camera = RealSenseCamera(**camera_kwargs)

    # ------------------------------------------------------------- file / load
    def load_empty(self, path: str | Path) -> None:
        self.empty = _imread(path)
        self.result = None

    def load_plate(self, path: str | Path) -> None:
        self.plate = _imread(path)
        self.result = None

    # ------------------------------------------------------------- synthetic
    def load_synthetic(self, seed: int | None = None) -> None:
        """Generate a random synthetic scene (markers ON the plate, spanning it, clear of
        edges/holes) and adopt its ground-truth layout so metric output works out of the
        box. ``seed=None`` => a new random scene each call; pass a seed for reproducibility."""
        from ..testing import make_random_scene

        scene = make_random_scene(seed=seed, marker_length_mm=self.params.marker_mm)
        self.empty, self.plate = scene.empty, scene.plate
        self._layout_override = scene.truth.markers_mm
        self.params.marker_mm = scene.truth.marker_length_mm
        self.result = None

    # ------------------------------------------------------------ robot sweep
    def load_sweep_run(self, folder: str | Path) -> None:
        """A sweep run folder with ``empty/`` and ``plate/`` (one image per pose)."""
        folder = Path(folder)
        empty, plate = read_images(folder / "empty"), read_images(folder / "plate")
        if not plate:
            raise FileNotFoundError(f"No plate images in {folder / 'plate'}")
        self.sweep_empty, self.sweep_plate, self.result = empty, plate, None

    def load_sweep_calibration(self, path: str | Path) -> None:
        self.sweep_calib = load_sweep_calibration(path)
        self.result = None

    def calibrate_sweep_folder(self, calib_dir: str | Path) -> Path:
        """One-time calibration from a folder of sheet photos (one per pose) and the Board
        JSON sheet manifest; uses ``intrinsics.json`` in the folder when present. Saves
        ``sweep_calib.json`` next to the folder and adopts it."""
        calib_dir = Path(calib_dir)
        sheets = self.params.load_board()
        if not isinstance(sheets, SheetSet):
            raise ValueError("Set the Board JSON (Advanced) to the boards.json sheet manifest.")
        intr = calib_dir / "intrinsics.json"
        k = load_intrinsics(intr)[0] if intr.exists() else None
        self.sweep_calib = calibrate_sweep(read_images(calib_dir), sheets, k)
        self.result = None
        return save_sweep_calibration(calib_dir.parent / "sweep_calib.json", self.sweep_calib)

    def load_sweep_demo(self) -> None:
        """A synthetic 4-pose sweep (plate thickness from the params), calibrated."""
        from ..testing.sweep import demo_sweep

        sw = demo_sweep(thickness_mm=self.params.thickness_mm)
        self.sweep_empty = dict(zip(sw.names, sw.empty, strict=True))
        self.sweep_plate = dict(zip(sw.names, sw.plate, strict=True))
        self.sweep_calib = calibrate_sweep(dict(zip(sw.names, sw.calib, strict=True)),
                                           sw.sheet_set, sw.truth.intrinsics)
        self.result = None

    def preview_image(self) -> np.ndarray | None:
        """What to show before a run: the plate (or empty) shot, or for a sweep all the
        plate shots side by side."""
        if self.source in SWEEP_SOURCES:
            return montage(list(self.sweep_plate.items())) if self.sweep_plate else None
        return self.plate if self.plate is not None else self.empty

    # ----------------------------------------------------------- live capture
    def supports_preview(self) -> bool:
        return self.camera is not None and hasattr(self.camera, "preview")

    def start_preview(self) -> None:
        if self.camera is not None and hasattr(self.camera, "start_preview"):
            self.camera.start_preview()

    def preview_frame(self) -> np.ndarray | None:
        """Latest live preview frame (AE/AWB still adapting), or None if unsupported."""
        if self.camera is not None and hasattr(self.camera, "preview"):
            return self.camera.preview().image
        return None

    def capture_empty(self) -> None:
        """Capture the EMPTY frame; lock exposure/WB here so the plate shot matches."""
        if self.camera is None:
            raise RuntimeError("No camera for the current source.")
        if hasattr(self.camera, "lock"):
            self.camera.lock()
        self.empty = self.camera.capture().image
        self.result = None

    def capture_plate(self) -> None:
        if self.camera is None:
            raise RuntimeError("No camera for the current source.")
        self.plate = self.camera.capture().image
        self.result = None

    # -------------------------------------------------------------------- run
    @property
    def has_pair(self) -> bool:
        if self.source in SWEEP_SOURCES:
            return bool(self.sweep_plate) and self.sweep_calib is not None
        return self.empty is not None and self.plate is not None

    def run(self) -> PipelineResult:
        """Run the full pipeline on the current pair. Raises if no pair is loaded."""
        if not self.has_pair:
            raise RuntimeError("Need both an empty and a with-plate image before running.")
        diff_kwargs = (
            {"diff_thresh": self.params.diff_thresh}
            if self.params.diff_thresh is not None else None
        )
        if self.source in SWEEP_SOURCES:
            self.result = run_sweep(self.sweep_empty, self.sweep_plate, self.sweep_calib,
                                    thickness_mm=self.params.thickness_mm,
                                    simplify_mm=self.params.simplify_mm,
                                    straighten=self.params.straighten, diff_kwargs=diff_kwargs)
            return self.result
        board = self._layout_override or self.params.load_board()
        sheets = board if isinstance(board, SheetSet) else None
        self.result = run_pipeline(
            self.empty, self.plate,
            marker_length_mm=self.params.marker_mm,
            dictionary=self.params.dictionary,
            marker_layout_mm=None if sheets else board,
            simplify_mm=self.params.simplify_mm,
            straighten=self.params.straighten,
            diff_kwargs=diff_kwargs,
            sheet_set=sheets,
        )
        if sheets and (sheets.marker_mm != self.params.marker_mm
                       or sheets.dictionary != self.params.dictionary):
            self.result.warnings.insert(0, (
                f"Board JSON is a sheet manifest: used its {sheets.marker_mm:g} mm markers "
                f"and {sheets.dictionary}; the Marker size / ArUco dictionary fields were "
                "ignored."))
        return self.result

    # ----------------------------------------------------------- review/export
    def overlay_image(self) -> np.ndarray | None:
        """The with-plate image with detected outline/holes + status drawn on it."""
        if self.result is None:
            return None
        base = self.result.debug.get("mosaic", self.plate)   # a sweep draws on its mosaic
        return None if base is None else draw_overlay(base, self.result)

    @property
    def can_export(self) -> bool:
        return self.result is not None and self.result.ok

    def export_dxf(self, path: str | Path) -> Path:
        """Export the metric DXF. Blocked unless calibration produced valid geometry."""
        if not self.can_export:
            raise RuntimeError("No metric geometry to export (no/!ok calibration).")
        return self.result.export_dxf(path)

    def export_step(self, path: str | Path, thickness_mm: float) -> Path:
        """Export the plate as an extruded STEP solid (R3.7). Same gate as the DXF."""
        if not self.can_export:
            raise RuntimeError("No metric geometry to export (no/!ok calibration).")
        return self.result.export_step(path, thickness_mm)

    def save_overlay(self, path: str | Path) -> Path:
        """Save the review overlay PNG — allowed even without metric geometry (QA)."""
        vis = self.overlay_image()
        if vis is None:
            raise RuntimeError("Run the pipeline before saving an overlay.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), vis)
        return path

    def save_debug(self, out_dir: str | Path) -> Path:
        """Save the diff debug stages + montage + overlay — allowed without markers (QA)."""
        if self.result is None:
            raise RuntimeError("Run the pipeline before saving debug output.")
        return save_debug(self.result, out_dir, source_image=self.plate)

    def save_inputs(self, out_dir: str | Path) -> dict[str, Path]:
        """Persist the captured empty/plate pair (for a reproducible job folder)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        if self.empty is not None:
            cv2.imwrite(str(out / "empty.png"), self.empty)
            written["empty"] = out / "empty.png"
        if self.plate is not None:
            cv2.imwrite(str(out / "plate.png"), self.plate)
            written["plate"] = out / "plate.png"
        return written

    def montage_image(self) -> np.ndarray | None:
        if self.result is None:
            return None
        tiles = [(k, v) for k, v in self.result.debug.items() if v is not None]
        vis = self.overlay_image()
        if vis is not None:
            tiles.append(("overlay", vis))
        return montage(tiles)

    # ----------------------------------------------------------------- misc
    @staticmethod
    def default_job_dir(root: str | Path = "data/jobs") -> Path:
        return Path(root) / time.strftime("%Y%m%d-%H%M%S")

    def reset_result(self) -> None:
        self.result = None

    def _close_camera(self) -> None:
        if self.camera is not None:
            try:
                self.camera.close()
            finally:
                self.camera = None

    def close(self) -> None:
        self._close_camera()
