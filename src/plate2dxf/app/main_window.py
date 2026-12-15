"""PySide6 main window for the Phase 7 GUI (hybrid layout).

A thin Qt shell over :class:`~plate2dxf.app.controller.Controller`: a capture strip
(empty → plate → run), a preview/overlay canvas, a status/warnings panel, and a
collapsible Advanced panel. All real work lives in the controller; this file only
renders state and forwards user actions. The pipeline runs on a worker thread so the
UI stays responsive (``use_thread=False`` runs it synchronously, for tests).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..step import DEFAULT_THICKNESS_MM, STEP_MISSING_HINT, step_available
from .controller import SWEEP_SOURCES, Controller

_SOURCES = [("Load images (file)", "file"),
            ("Synthetic demo", "synthetic"),
            ("Live D435", "realsense"),
            ("Robot sweep (folder)", "sweep"),
            ("Synthetic sweep demo", "sweep_demo")]
_DICTS = ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_5X5_50"]


def bgr_to_qimage(img: np.ndarray) -> QtGui.QImage:
    """Convert an HxWx3 BGR uint8 array to a detached QImage."""
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()


class ImageView(QtWidgets.QGraphicsView):
    """Image canvas with mouse-wheel zoom (to cursor), drag-to-pan, and double-click
    reset-to-fit. Keeps the current zoom/pan when the image is replaced (e.g. live
    preview frames or a re-run overlay); only the first image auto-fits."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(480, 360)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QtWidgets.QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHints(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QtGui.QColor("#202020"))
        self._has_image = False

    def set_image(self, img: np.ndarray | None) -> None:
        if img is None:
            self._item.setPixmap(QtGui.QPixmap())
            self._has_image = False
            return
        first = not self._has_image
        pix = QtGui.QPixmap.fromImage(bgr_to_qimage(img))
        self._item.setPixmap(pix)
        self._scene.setSceneRect(QtCore.QRectF(pix.rect()))
        self._has_image = True
        if first:
            self.fit()

    def fit(self) -> None:
        if self._has_image:
            self.fitInView(self._item, QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, factor: float) -> None:
        if self._has_image:
            self.scale(factor, factor)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802 (Qt API)
        self.zoom(1.25 if event.angleDelta().y() > 0 else 1 / 1.25)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        self.fit()
        super().mouseDoubleClickEvent(event)


class PipelineWorker(QtCore.QThread):
    """Runs ``controller.run()`` off the UI thread."""

    done = QtCore.Signal()
    failed = QtCore.Signal(str)

    def __init__(self, controller: Controller) -> None:
        super().__init__()
        self._controller = controller

    def run(self) -> None:
        try:
            self._controller.run()
            self.done.emit()
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            self.failed.emit(str(exc))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, controller: Controller | None = None, *, use_thread: bool = True) -> None:
        super().__init__()
        self.controller = controller or Controller()
        self._use_thread = use_thread
        self._worker: PipelineWorker | None = None
        self._montage_dialog: QtWidgets.QDialog | None = None
        self._montage_view: ImageView | None = None
        self.setWindowTitle("plate2dxf — plate to DXF")
        self.resize(1100, 720)

        self._build_ui()
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setInterval(40)
        self._preview_timer.timeout.connect(self._tick_preview)
        self._on_source_changed(0)

    # --------------------------------------------------------------- UI build
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # --- capture strip ---
        strip = QtWidgets.QHBoxLayout()
        strip.addWidget(QtWidgets.QLabel("Source:"))
        self.source_combo = QtWidgets.QComboBox()
        for label, _ in _SOURCES:
            self.source_combo.addItem(label)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        strip.addWidget(self.source_combo)
        strip.addSpacing(16)
        self.btn_empty = QtWidgets.QPushButton("① Empty")
        self.btn_plate = QtWidgets.QPushButton("② Plate")
        self.btn_run = QtWidgets.QPushButton("③ Run pipeline")
        self.btn_empty.clicked.connect(self.do_empty)
        self.btn_plate.clicked.connect(self.do_plate)
        self.btn_run.clicked.connect(self.run_pipeline)
        self.btn_calibrate = QtWidgets.QPushButton("Calibrate…")
        self.btn_calibrate.setToolTip(
            "One-time: pick the folder with one sheet photo per robot pose. Uses the Board "
            "JSON (boards.json) under Advanced; saves sweep_calib.json next to the folder.")
        self.btn_calibrate.clicked.connect(self._browse_calibrate)
        for b in (self.btn_empty, self.btn_plate, self.btn_calibrate, self.btn_run):
            strip.addWidget(b)
        strip.addStretch(1)
        root.addLayout(strip)

        # --- live-camera device row (only shown for the Live D435 source) ---
        self.device_row = QtWidgets.QWidget()
        dev = QtWidgets.QHBoxLayout(self.device_row)
        dev.setContentsMargins(0, 0, 0, 0)
        dev.addWidget(QtWidgets.QLabel("Camera:"))
        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.setMinimumWidth(260)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        dev.addWidget(self.device_combo)
        self.btn_rescan = QtWidgets.QPushButton("Rescan")
        self.btn_rescan.clicked.connect(self._rescan_devices)
        dev.addWidget(self.btn_rescan)
        dev.addStretch(1)
        self.device_row.setVisible(False)
        self._devices: list[dict[str, str]] = []
        root.addWidget(self.device_row)

        # --- centre: image view + status panel ---
        centre = QtWidgets.QHBoxLayout()
        self.view = ImageView()
        centre.addWidget(self.view, stretch=3)

        side = QtWidgets.QVBoxLayout()
        self.status_label = QtWidgets.QLabel("Load or capture an empty + plate pair, then Run.")
        self.status_label.setWordWrap(True)
        side.addWidget(self.status_label)
        side.addWidget(QtWidgets.QLabel("Warnings:"))
        self.warn_list = QtWidgets.QListWidget()
        side.addWidget(self.warn_list, stretch=1)
        centre.addLayout(side, stretch=2)
        root.addLayout(centre, stretch=1)

        # --- action bar ---
        actions = QtWidgets.QHBoxLayout()
        self.btn_export = QtWidgets.QPushButton("Accept → Export DXF")
        self.btn_overlay = QtWidgets.QPushButton("Save overlay")
        self.btn_view_montage = QtWidgets.QPushButton("View debug montage")
        self.btn_montage = QtWidgets.QPushButton("Save debug montage")
        self.btn_reject = QtWidgets.QPushButton("Reject / Retry")
        self.btn_export_step = QtWidgets.QPushButton("Export STEP")
        self.btn_export_both = QtWidgets.QPushButton("Export DXF + STEP")
        self.sp_thickness = QtWidgets.QDoubleSpinBox()
        self.sp_thickness.setRange(0.1, 500.0)
        self.sp_thickness.setSingleStep(0.5)
        self.sp_thickness.setSuffix(" mm")
        self.sp_thickness.setValue(DEFAULT_THICKNESS_MM)
        self.sp_thickness.setToolTip("Plate thickness: extrudes the STEP solid and, for a "
                                     "robot sweep, corrects the parallax")
        self.sp_thickness.valueChanged.connect(self._on_thickness_changed)
        self.step_hint = QtWidgets.QLabel(STEP_MISSING_HINT)
        self.step_hint.setStyleSheet("color: #b45309;")
        self.step_hint.setVisible(not step_available())
        self.btn_export.clicked.connect(self._browse_export)
        self.btn_export_step.clicked.connect(self._browse_export_step)
        self.btn_export_both.clicked.connect(self._browse_export_both)
        self.btn_overlay.clicked.connect(self._browse_overlay)
        self.btn_view_montage.clicked.connect(self.show_montage)
        self.btn_montage.clicked.connect(self._save_montage_dialog)
        self.btn_reject.clicked.connect(self.reject)
        for b in (self.btn_export, self.btn_export_step, self.btn_export_both):
            actions.addWidget(b)
        actions.addWidget(QtWidgets.QLabel("Thickness"))
        actions.addWidget(self.sp_thickness)
        for b in (self.btn_overlay, self.btn_view_montage, self.btn_montage,
                  self.btn_reject):
            actions.addWidget(b)
        actions.addStretch(1)
        root.addLayout(actions)
        root.addWidget(self.step_hint)

        # --- advanced (collapsible) ---
        self.advanced = QtWidgets.QGroupBox("Advanced")
        self.advanced.setCheckable(True)
        self.advanced.setChecked(False)
        form = QtWidgets.QFormLayout(self.advanced)
        p = self.controller.params
        self.sp_marker = QtWidgets.QDoubleSpinBox()
        self.sp_marker.setRange(1.0, 500.0)
        self.sp_marker.setSuffix(" mm")
        self.sp_marker.setValue(p.marker_mm)
        form.addRow("Marker size", self.sp_marker)
        self.cb_dict = QtWidgets.QComboBox()
        self.cb_dict.addItems(_DICTS)
        self.cb_dict.setCurrentText(p.dictionary)
        form.addRow("ArUco dictionary", self.cb_dict)
        board_row = QtWidgets.QHBoxLayout()
        self.le_board = QtWidgets.QLineEdit()
        self.le_board.setPlaceholderText("(none — single-marker fallback)")
        self.le_board.setToolTip(
            "One-board layout (board.json) or a sheet manifest (boards.json from "
            "make-markers --sheets): any of its sheets in view are solved jointly.")
        btn_board = QtWidgets.QPushButton("Browse…")
        btn_board.clicked.connect(self._browse_board)
        board_row.addWidget(self.le_board)
        board_row.addWidget(btn_board)
        board_widget = QtWidgets.QWidget()
        board_widget.setLayout(board_row)
        form.addRow("Board JSON", board_widget)
        self.chk_diff = QtWidgets.QCheckBox("override")
        self.sp_diff = QtWidgets.QSpinBox()
        self.sp_diff.setRange(1, 255)
        self.sp_diff.setValue(25)
        self.sp_diff.setEnabled(False)
        self.chk_diff.toggled.connect(self.sp_diff.setEnabled)
        diff_row = QtWidgets.QHBoxLayout()
        diff_row.addWidget(self.chk_diff)
        diff_row.addWidget(self.sp_diff)
        diff_widget = QtWidgets.QWidget()
        diff_widget.setLayout(diff_row)
        form.addRow("Diff threshold", diff_widget)
        self.sp_simplify = QtWidgets.QDoubleSpinBox()
        self.sp_simplify.setRange(0.0, 10.0)
        self.sp_simplify.setSingleStep(0.1)
        self.sp_simplify.setValue(p.simplify_mm)
        form.addRow("Simplify", self.sp_simplify)
        self.chk_straighten = QtWidgets.QCheckBox("straight-edge line fitting")
        self.chk_straighten.setChecked(p.straighten)
        form.addRow("", self.chk_straighten)
        root.addWidget(self.advanced)

    # ------------------------------------------------------------ source / UI
    def set_source(self, source: str) -> None:
        """Switch source (programmatic; used by tests and the combo)."""
        try:
            self.controller.set_source(source)
        except Exception as exc:  # noqa: BLE001 - e.g. no pyrealsense2 / no device
            QtWidgets.QMessageBox.warning(self, "Source unavailable", str(exc))
            return
        # keep the combo in sync when set_source is called programmatically
        idx = next((i for i, (_, s) in enumerate(_SOURCES) if s == source), None)
        if idx is not None and self.source_combo.currentIndex() != idx:
            self.source_combo.blockSignals(True)
            self.source_combo.setCurrentIndex(idx)
            self.source_combo.blockSignals(False)
        if source == "realsense":
            # scan for cameras, fill the dropdown, and only then try to stream — a
            # missing device shows an inline notice instead of crashing the GUI.
            self._refresh_devices()
            if self._devices:
                self._open_selected_device()
            else:
                self._preview_timer.stop()
        else:
            self._preview_timer.stop()
            self.device_row.setVisible(False)
            self._set_capture_enabled(True)
        self._update_strip_labels()
        self.refresh()

    def _on_source_changed(self, index: int) -> None:
        self.set_source(_SOURCES[index][1])

    # ----------------------------------------------------------- live cameras
    def _refresh_devices(self) -> None:
        """(Re)scan for connected RealSense cameras and repopulate the dropdown. Pure
        UI/state — does not open a device. Disables capture + shows a notice if none."""
        self._devices = self.controller.list_cameras()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for d in self._devices:
            self.device_combo.addItem(f"{d['name']} ({d['serial']})", d["serial"])
        self.device_combo.blockSignals(False)
        self.device_row.setVisible(True)
        if not self._devices:
            self.status_label.setText(
                "No RealSense camera detected — connect a D435 and press Rescan.")
            self._set_capture_enabled(False)
        else:
            self._set_capture_enabled(True)

    def _rescan_devices(self) -> None:
        """Rescan button: re-enumerate, then open the selected device if any appeared."""
        self._refresh_devices()
        if self._devices:
            self._open_selected_device()
        else:
            self._preview_timer.stop()
        self.refresh()

    def _open_selected_device(self) -> None:
        """Open the camera chosen in the dropdown (by serial) and start the preview."""
        index = self.device_combo.currentIndex()
        serial = self.device_combo.itemData(index) if index >= 0 else None
        try:
            self.controller.set_source("realsense", serial=serial)
        except Exception as exc:  # noqa: BLE001 - no pyrealsense2, etc.
            QtWidgets.QMessageBox.warning(self, "Source unavailable", str(exc))
            return
        self._update_strip_labels()
        self._start_live_preview()

    def _on_device_changed(self, index: int) -> None:
        if index >= 0:
            self._open_selected_device()
            self.refresh()

    def _start_live_preview(self) -> None:
        """Start the live preview, catching device errors so they surface as a dialog +
        inline notice rather than an uncaught traceback (the reported crash)."""
        try:
            self.controller.start_preview()
        except Exception as exc:  # noqa: BLE001 - "No device connected", USB error, …
            self._preview_timer.stop()
            self._set_capture_enabled(False)
            self.status_label.setText(f"Camera unavailable: {exc}")
            QtWidgets.QMessageBox.warning(self, "Camera unavailable", str(exc))
            return
        self._set_capture_enabled(True)
        self._preview_timer.start()

    def _set_capture_enabled(self, enabled: bool) -> None:
        self.btn_empty.setEnabled(enabled)
        self.btn_plate.setEnabled(enabled)

    def _update_strip_labels(self) -> None:
        src = self.controller.source
        self.btn_calibrate.setVisible(src == "sweep")
        if src == "sweep":
            self.btn_empty.setText("① Load sweep folder…")
            self.btn_plate.setText("② Load calibration…")
            self.btn_plate.setVisible(True)
        elif src == "sweep_demo":
            self.btn_empty.setText("① Generate sweep")
            self.btn_plate.setVisible(False)
        elif src == "file":
            self.btn_empty.setText("① Load empty…")
            self.btn_plate.setText("② Load plate…")
            self.btn_plate.setVisible(True)
        elif src == "synthetic":
            self.btn_empty.setText("① Generate scene")
            self.btn_plate.setVisible(False)
        else:  # realsense
            self.btn_empty.setText("① Capture empty")
            self.btn_plate.setText("② Capture plate")
            self.btn_plate.setVisible(True)

    # --------------------------------------------------------------- capture
    def do_empty(self) -> None:
        src = self.controller.source
        if src == "sweep":
            folder = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Open sweep run folder (with empty/ and plate/)")
            if not folder or not self._capture(lambda: self.controller.load_sweep_run(folder)):
                return
        elif src == "sweep_demo":
            self.controller.params.thickness_mm = self.sp_thickness.value()
            self.controller.load_sweep_demo()
        elif src == "file":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open empty-surface image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
            if not path:
                return
            self.controller.load_empty(path)
        elif src == "synthetic":
            self.controller.load_synthetic()
            self.sp_marker.setValue(self.controller.params.marker_mm)
        else:
            if not self._capture(self.controller.capture_empty):
                return
        self.refresh()

    def do_plate(self) -> None:
        src = self.controller.source
        if src == "sweep":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open sweep calibration", "", "Sweep calibration (*.json)")
            if not path or not self._capture(
                    lambda: self.controller.load_sweep_calibration(path)):
                return
        elif src == "file":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open with-plate image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
            if not path:
                return
            self.controller.load_plate(path)
        elif src == "realsense":
            if not self._capture(self.controller.capture_plate):
                return
        self.refresh()

    def calibrate_from(self, calib_dir: str | Path) -> Path | None:
        """Run the one-time sweep calibration on ``calib_dir`` (also used by tests)."""
        self._pull_params()
        try:
            path = self.controller.calibrate_sweep_folder(calib_dir)
        except Exception as exc:  # noqa: BLE001 - bad folder/manifest must not crash
            QtWidgets.QMessageBox.warning(self, "Calibration failed", str(exc))
            return None
        self.refresh()
        cal = self.controller.sweep_calib
        self.status_label.setText(
            f"Calibrated {len(cal.poses)} poses, residual {cal.residual_rms_mm:.2f} mm rms "
            f"-> {path}")
        for w in cal.warnings:
            self.warn_list.addItem(w)
        return path

    def _browse_calibrate(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Open calibration folder (one sheet photo per pose)")
        if folder:
            self.calibrate_from(folder)

    def _on_thickness_changed(self, value: float) -> None:
        """A sweep result depends on the thickness (parallax): drop it so a stale
        geometry is never exported."""
        self.controller.params.thickness_mm = value
        if self.controller.source in SWEEP_SOURCES and self.controller.result is not None:
            self.controller.reset_result()
            self.refresh()
            self.status_label.setText("Thickness changed: run again.")

    def _capture(self, fn) -> bool:
        """Run a camera capture, surfacing device errors as a dialog (returns False on
        failure) so an unplugged camera never crashes the GUI."""
        try:
            fn()
            return True
        except Exception as exc:  # noqa: BLE001 - device/USB errors must not crash
            QtWidgets.QMessageBox.warning(self, "Capture failed", str(exc))
            return False

    # ------------------------------------------------------------------- run
    def _pull_params(self) -> None:
        p = self.controller.params
        p.marker_mm = self.sp_marker.value()
        p.dictionary = self.cb_dict.currentText()
        p.board_path = Path(self.le_board.text()) if self.le_board.text().strip() else None
        p.diff_thresh = self.sp_diff.value() if self.chk_diff.isChecked() else None
        p.simplify_mm = self.sp_simplify.value()
        p.straighten = self.chk_straighten.isChecked()
        p.thickness_mm = self.sp_thickness.value()

    def run_pipeline(self) -> None:
        if not self.controller.has_pair:
            msg = ("Load a sweep folder and its calibration first."
                   if self.controller.source in SWEEP_SOURCES else
                   "Capture/load both an empty and a with-plate image first.")
            QtWidgets.QMessageBox.information(self, "Need a pair", msg)
            return
        self._pull_params()
        self._set_busy(True)
        self.status_label.setText("Running pipeline…")
        if self._use_thread:
            self._worker = PipelineWorker(self.controller)
            self._worker.done.connect(self._on_run_done)
            self._worker.failed.connect(self._on_run_failed)
            self._worker.start()
        else:
            try:
                self.controller.run()
                self._on_run_done()
            except Exception as exc:  # noqa: BLE001
                self._on_run_failed(str(exc))

    def _on_run_done(self) -> None:
        self._set_busy(False)
        self.refresh()

    def _on_run_failed(self, message: str) -> None:
        self._set_busy(False)
        self.refresh()                     # first, so it does not overwrite the message
        self.status_label.setText(f"Pipeline failed: {message}")

    def _set_busy(self, busy: bool) -> None:
        for b in (self.btn_empty, self.btn_plate, self.btn_calibrate, self.btn_run):
            b.setEnabled(not busy)

    # -------------------------------------------------------------- export/save
    def export_to(self, path: str | Path) -> Path:
        return self.controller.export_dxf(path)

    def export_step_to(self, path: str | Path) -> Path:
        return self.controller.export_step(path, self.sp_thickness.value())

    def export_both_to(self, path: str | Path) -> tuple[Path, Path]:
        """Write ``path`` as DXF and the same stem as ``.step``. STEP goes first so a
        rejected solid leaves no lone DXF behind."""
        path = Path(path)
        if path.suffix.lower() in (".step", ".stp"):
            raise ValueError("Choose the .dxf name; the STEP is written next to it.")
        step = self.export_step_to(path.with_suffix(".step"))
        return self.export_to(path), step

    def save_overlay_to(self, path: str | Path) -> Path:
        # Save the overlay together with the empty + plate pair (same folder), so a
        # saved review is a self-contained, reproducible job record.
        out = self.controller.save_overlay(path)
        self.controller.save_inputs(Path(path).parent)
        return out

    def save_debug_to(self, out_dir: str | Path) -> Path:
        return self.controller.save_debug(out_dir)

    def _browse_export(self) -> None:
        default = str(self.controller.default_job_dir() / "plate.dxf")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export DXF", default, "DXF (*.dxf)")
        if path:
            try:
                self.export_to(path)
                self.status_label.setText(f"Exported DXF → {path}")
            except Exception as exc:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))

    def _browse_export_step(self) -> None:
        default = str(self.controller.default_job_dir() / "plate.step")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export STEP", default, "STEP (*.step *.stp)")
        if path:
            try:
                self.export_step_to(path)
                self.status_label.setText(f"Exported STEP → {path}")
            except Exception as exc:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))

    def _browse_export_both(self) -> None:
        default = str(self.controller.default_job_dir() / "plate.dxf")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export DXF + STEP (same name, .step alongside)", default, "DXF (*.dxf)")
        if path:
            try:
                dxf, step = self.export_both_to(path)
                self.status_label.setText(f"Exported DXF + STEP → {dxf}, {step.name}")
            except Exception as exc:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))

    def _browse_overlay(self) -> None:
        default = str(self.controller.default_job_dir() / "overlay.png")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save overlay", default, "PNG (*.png)")
        if path:
            self.save_overlay_to(path)
            self.status_label.setText(
                f"Saved overlay + empty/plate images → {Path(path).parent}")

    def show_montage(self) -> None:
        """Open (or refresh) a non-modal popup with a zoomable debug-stage montage."""
        img = self.controller.montage_image()
        if img is None:
            return
        if self._montage_dialog is None:
            self._montage_dialog = QtWidgets.QDialog(self)
            self._montage_dialog.setWindowTitle(
                "Debug montage — empty · score · changed · shadow · clean · solid · mask · overlay")
            self._montage_dialog.resize(1000, 360)
            layout = QtWidgets.QVBoxLayout(self._montage_dialog)
            self._montage_view = ImageView()
            layout.addWidget(self._montage_view)
        self._montage_view.set_image(img)
        self._montage_dialog.show()
        self._montage_dialog.raise_()
        self._montage_view.fit()  # fit the whole strip; stays zoomable/pannable

    def _save_montage_dialog(self) -> None:
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Save debug montage into folder")
        if out:
            self.save_debug_to(out)
            self.status_label.setText(f"Saved debug stages + montage → {out}")

    def _browse_board(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open board layout or sheet manifest (boards.json)", "", "JSON (*.json)")
        if path:
            self.le_board.setText(path)

    def reject(self) -> None:
        self.controller.reset_result()
        self.refresh()

    # ----------------------------------------------------------------- render
    def _tick_preview(self) -> None:
        if self.controller.result is not None:
            return
        try:
            frame = self.controller.preview_frame()
        except Exception:  # noqa: BLE001 - never let preview crash the UI
            return
        if frame is not None:
            self.view.set_image(frame)

    def refresh(self) -> None:
        c = self.controller
        # choose what to show
        if c.result is not None:
            self.view.set_image(c.overlay_image())
        elif c.source == "realsense" and c.supports_preview():
            pass  # the preview timer drives the view
        else:
            self.view.set_image(c.preview_image())

        self._update_status()
        self._update_action_buttons()

    def _update_status(self) -> None:
        c = self.controller
        self.warn_list.clear()
        if c.result is None and c.source in SWEEP_SOURCES:
            poses = len(c.sweep_plate) if c.sweep_plate else 0
            cal = f"{len(c.sweep_calib.poses)} poses" if c.sweep_calib else "–"
            self.status_label.setText(f"sweep shots: {poses or '–'}   calibration: {cal}   "
                                      "— Run when both are ready.")
            return
        if c.result is None:
            empty = "✓" if c.empty is not None else "–"
            plate = "✓" if c.plate is not None else "–"
            self.status_label.setText(f"empty {empty}   plate {plate}   — Run when both are ready.")
            return
        r = c.result
        bits = [f"ok={r.ok}", f"confidence={r.confidence:.2f}", f"holes={len(r.holes_px)}"]
        if r.calibration is not None:
            bits.append(f"residual={r.calibration.residual_mm:.2f}mm")
            if c.source not in SWEEP_SOURCES:
                bits.append(f"markers={r.calibration.detected_ids}")
            if r.calibration.n_sheets:
                bits.append(f"sheets={r.calibration.n_sheets}")
        self.status_label.setText("   ".join(bits))
        for w in r.warnings:
            self.warn_list.addItem(w)
        if not r.ok:
            self.warn_list.addItem("→ DXF blocked (no valid metric calibration). "
                                   "Overlay/montage can still be saved for QA.")

    def _update_action_buttons(self) -> None:
        c = self.controller
        has_result = c.result is not None
        self.btn_export.setEnabled(c.can_export)
        # STEP needs the optional OpenCASCADE extra: grey the buttons out and say why.
        has_step = step_available()
        tip = "" if has_step else STEP_MISSING_HINT
        for b in (self.btn_export_step, self.btn_export_both):
            b.setEnabled(c.can_export and has_step)
            b.setToolTip(tip)
        self.step_hint.setVisible(not has_step)
        self.btn_overlay.setEnabled(has_result)
        self.btn_view_montage.setEnabled(has_result)
        self.btn_montage.setEnabled(has_result)
        self.btn_reject.setEnabled(has_result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 (Qt API)
        self._preview_timer.stop()
        if self._montage_dialog is not None:
            self._montage_dialog.close()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
        self.controller.close()
        super().closeEvent(event)
