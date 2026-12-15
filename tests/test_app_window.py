"""Offscreen (headless) pytest-qt tests for the Phase 7 GUI window.

QT_QPA_PLATFORM=offscreen is set in conftest.py, so these run with no display. They
exercise window logic/state (not pixel-perfect rendering); the visual check is the
screenshot in the milestone + a manual run.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets

from conftest import FakeCamera, no_marker_pair, sheets_on_plate_job
from plate2dxf.app import Controller
from plate2dxf.app.main_window import MainWindow, bgr_to_qimage


def test_synthetic_flow_enables_export(qtbot, tmp_path):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("synthetic")
    w.controller.load_synthetic(seed=0)   # seeded for a deterministic assertion
    w.refresh()
    w.run_pipeline()                      # synchronous
    assert "ok=True" in w.status_label.text()
    assert w.btn_export.isEnabled()
    assert w.btn_overlay.isEnabled()
    assert w.export_to(tmp_path / "plate.dxf").exists()


def test_generate_scene_button_creates_pair(qtbot):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("synthetic")
    w.do_empty()                          # the real "Generate scene" path (random)
    assert w.controller.has_pair


def test_source_switch_updates_capture_strip(qtbot):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("file")
    assert "Load" in w.btn_empty.text()
    assert w.btn_plate.isVisibleTo(w)
    w.set_source("synthetic")
    assert "Generate" in w.btn_empty.text()
    assert not w.btn_plate.isVisibleTo(w)


def test_camera_source_capture_via_fake(qtbot):
    gen = Controller()
    gen.set_source("synthetic")
    gen.load_synthetic(seed=0)

    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    # inject a fake camera instead of opening the real D435
    w.controller.source = "realsense"
    w.controller.camera = FakeCamera([gen.empty, gen.plate])
    w._update_strip_labels()
    assert "Capture" in w.btn_empty.text()

    w.do_empty()
    w.do_plate()
    assert w.controller.has_pair
    w.run_pipeline()
    assert w.controller.result is not None


def test_live_preview_failure_warns_and_does_not_crash(qtbot, monkeypatch):
    """Regression: selecting Live D435 with no camera connected must surface a warning,
    not an uncaught 'No device connected' traceback (the reported bug)."""

    class RaisingCamera(FakeCamera):
        def start_preview(self):
            raise RuntimeError("No device connected")

    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    warned = {}
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *a, **k: warned.setdefault("w", True))
    w.controller.source = "realsense"
    w.controller.camera = RaisingCamera([np.zeros((10, 10, 3), np.uint8)])

    w._start_live_preview()                  # the previously-unguarded call path

    assert warned.get("w") is True           # operator was told
    assert not w._preview_timer.isActive()   # timer stopped, no busy-loop on a dead cam
    assert not w.btn_empty.isEnabled()       # capture disabled until a camera works


def test_no_camera_shows_notice_and_disables_capture(qtbot, monkeypatch):
    monkeypatch.setattr(Controller, "list_cameras", staticmethod(lambda: []))
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w._refresh_devices()
    assert w.device_row.isVisibleTo(w)
    assert w.device_combo.count() == 0
    assert not w.btn_empty.isEnabled()
    assert "No RealSense" in w.status_label.text()


def test_device_dropdown_lists_cameras(qtbot, monkeypatch):
    fake = [{"serial": "123", "name": "Intel RealSense D435"},
            {"serial": "456", "name": "Intel RealSense D435"}]
    monkeypatch.setattr(Controller, "list_cameras", staticmethod(lambda: fake))
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w._refresh_devices()
    assert w.device_combo.count() == 2
    assert "123" in w.device_combo.itemText(0)
    assert w.device_combo.itemData(0) == "123"
    assert w.btn_empty.isEnabled()


def test_no_marker_blocks_export_but_allows_overlay(qtbot, tmp_path):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("file")
    w.controller.empty, w.controller.plate = no_marker_pair()
    w.run_pipeline()
    assert not w.btn_export.isEnabled()      # DXF blocked, no metric geometry
    assert w.btn_overlay.isEnabled()         # QA still allowed
    assert w.save_overlay_to(tmp_path / "overlay.png").exists()
    # saving the overlay also bundles the empty + plate pair (reproducible job record)
    assert (tmp_path / "empty.png").exists()
    assert (tmp_path / "plate.png").exists()


def test_view_montage_popup(qtbot):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("synthetic")
    w.show_montage()                       # no result yet -> no dialog
    assert w._montage_dialog is None
    assert not w.btn_view_montage.isEnabled()

    w.controller.load_synthetic(seed=0)
    w.refresh()
    w.run_pipeline()
    assert w.btn_view_montage.isEnabled()
    w.show_montage()                       # result present -> popup with the montage
    assert w._montage_dialog is not None
    assert w._montage_view is not None and w._montage_view._has_image


def test_reject_clears_result(qtbot):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("synthetic")
    w.controller.load_synthetic(seed=0)
    w.refresh()
    w.run_pipeline()
    assert w.btn_export.isEnabled()
    w.reject()
    assert w.controller.result is None
    assert not w.btn_export.isEnabled()


def test_run_without_pair_warns(qtbot, monkeypatch):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    seen = {}
    monkeypatch.setattr(QtWidgets.QMessageBox, "information",
                        lambda *a, **k: seen.setdefault("warned", True))
    w.set_source("file")  # no frames loaded
    w.run_pipeline()
    assert seen.get("warned") is True
    assert w.controller.result is None


def test_advanced_params_pulled(qtbot):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.sp_marker.setValue(42.0)
    w.chk_straighten.setChecked(False)
    w.chk_diff.setChecked(True)
    w.sp_diff.setValue(30)
    w.sp_simplify.setValue(0.7)
    w.cb_dict.setCurrentText("DICT_5X5_50")
    w._pull_params()
    p = w.controller.params
    assert p.marker_mm == 42.0
    assert p.straighten is False
    assert p.diff_thresh == 30
    assert abs(p.simplify_mm - 0.7) < 1e-9
    assert p.dictionary == "DICT_5X5_50"


def test_board_json_sheet_manifest_end_to_end(qtbot, tmp_path):
    """The first real multi-sheet test path: file pair + Board JSON = boards.json."""
    job = sheets_on_plate_job(tmp_path / "job")
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("file")
    w.controller.load_empty(job["empty"])
    w.controller.load_plate(job["plate"])
    w.le_board.setText(str(job["boards"]))
    w.run_pipeline()
    text = w.status_label.text()
    assert "ok=True" in text and "sheets=3" in text, text
    assert w.btn_export.isEnabled()
    assert w.export_to(tmp_path / "plate.dxf").exists()


def test_run_failure_message_stays_visible(qtbot, tmp_path):
    """A malformed Board JSON fails the run; the reason must not be overwritten by refresh."""
    bad = tmp_path / "boards.json"
    bad.write_text('{"marker_mm": 50, "sheets": {}}')
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("synthetic")
    w.controller.load_synthetic(seed=0)
    w.controller._layout_override = None          # use the Board JSON field, as for a file pair
    w.le_board.setText(str(bad))
    w.run_pipeline()
    text = w.status_label.text()
    assert text.startswith("Pipeline failed:") and "missing dictionary" in text, text


def test_bgr_to_qimage_dimensions():
    qi = bgr_to_qimage(np.zeros((10, 20, 3), np.uint8))
    assert qi.width() == 20 and qi.height() == 10


def test_image_view_zoom_and_reset(qtbot):
    from plate2dxf.app.main_window import ImageView

    v = ImageView()
    qtbot.addWidget(v)
    v.set_image(np.zeros((100, 200, 3), np.uint8))
    v.fit()
    t0 = v.transform().m11()
    v.zoom(2.0)
    assert v.transform().m11() > t0   # wheel-zoom scales the view
    v.fit()                           # double-click/reset path
    v.set_image(None)                 # clearing must not crash


def _ran_synthetic_window(qtbot):
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("synthetic")
    w.controller.load_synthetic(seed=0)
    w.refresh()
    w.run_pipeline()
    return w


def test_step_export_buttons_write_files(qtbot, tmp_path):
    pytest.importorskip("OCP")
    from test_step import read_step

    w = _ran_synthetic_window(qtbot)
    assert w.btn_export_step.isEnabled() and w.btn_export_both.isEnabled()
    assert not w.step_hint.isVisibleTo(w)
    w.sp_thickness.setValue(4.0)
    dxf, step = w.export_both_to(tmp_path / "both" / "plate.dxf")
    assert dxf.exists() and step == tmp_path / "both" / "plate.step" and step.exists()
    _, lo, hi, valid, _ = read_step(w.export_step_to(tmp_path / "only.step"))
    assert valid and hi[2] - lo[2] == pytest.approx(4.0, abs=1e-5)
    with pytest.raises(ValueError):
        w.export_both_to(tmp_path / "same.step")     # would overwrite the DXF with the STEP
    assert not (tmp_path / "same.step").exists()


def test_step_buttons_greyed_out_without_ocp(qtbot, monkeypatch):
    import plate2dxf.app.main_window as mw
    monkeypatch.setattr(mw, "step_available", lambda: False)

    w = _ran_synthetic_window(qtbot)
    assert w.btn_export.isEnabled()                      # DXF unaffected
    assert not w.btn_export_step.isEnabled()
    assert not w.btn_export_both.isEnabled()
    assert "pip install" in w.btn_export_step.toolTip()
    assert w.step_hint.isVisibleTo(w)


def test_sweep_demo_flow_and_thickness_change_drops_the_result(qtbot, tmp_path):
    """Synthetic sweep demo: generate, run, export; changing the thickness afterwards
    clears the result (it depends on the thickness) so a stale DXF cannot be exported."""
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("sweep_demo")
    assert not w.btn_plate.isVisible() and not w.btn_calibrate.isVisible()
    w.do_empty()
    assert "calibration: 4 poses" in w.status_label.text()
    w.run_pipeline()
    assert "ok=True" in w.status_label.text(), w.status_label.text()
    assert w.export_to(tmp_path / "plate.dxf").exists()
    w.sp_thickness.setValue(3.0)
    assert w.controller.result is None and not w.btn_export.isEnabled()
    assert "run again" in w.status_label.text()


def test_sweep_folder_calibrate_and_run(qtbot, tmp_path):
    from plate2dxf.cli import sweep as cli

    assert cli.main(["demo", str(tmp_path)]) == 0
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("sweep")
    assert w.btn_calibrate.isVisibleTo(w)
    w.controller.load_sweep_run(tmp_path / "run")
    w.le_board.setText(str(tmp_path / "boards.json"))
    path = w.calibrate_from(tmp_path / "calib")
    assert path == tmp_path / "sweep_calib.json" and path.exists()
    w.run_pipeline()
    assert "ok=True" in w.status_label.text(), w.status_label.text()
    assert w.controller.overlay_image() is not None


def test_sweep_calibration_without_a_sheet_manifest_warns(qtbot, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: shown.append(a[2]))
    w = MainWindow(Controller(), use_thread=False)
    qtbot.addWidget(w)
    w.set_source("sweep")
    assert w.calibrate_from(tmp_path) is None
    assert "boards.json" in shown[0]
