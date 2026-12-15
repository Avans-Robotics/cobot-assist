"""Tests for the non-Qt application controller (Phase 7). No display required."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import FakeCamera, area_centroid, no_marker_pair, sheets_on_plate_job
from plate2dxf.app import Controller, PipelineParams
from plate2dxf.calib import SheetSet, load_board
from plate2dxf.dxf import read_dxf


def test_synthetic_source_runs_and_exports(tmp_path):
    c = Controller()
    c.set_source("synthetic")
    c.load_synthetic(seed=0)
    assert c.has_pair
    r = c.run()
    assert r.ok and r.confidence > 0.5
    assert r.calibration is not None and r.calibration.residual_mm < 1.0
    assert c.can_export
    dxf = c.export_dxf(tmp_path / "plate.dxf")
    assert dxf.exists() and dxf.stat().st_size > 0
    assert c.overlay_image() is not None
    assert c.montage_image() is not None


def test_file_source_roundtrip(tmp_path):
    # produce a real pair via synthetic, save, reload through the file source
    gen = Controller()
    gen.set_source("synthetic")
    gen.load_synthetic(seed=0)
    inputs = gen.save_inputs(tmp_path)

    c = Controller(PipelineParams(marker_mm=gen.params.marker_mm))
    c.set_source("file")
    c.load_empty(inputs["empty"])
    c.load_plate(inputs["plate"])
    r = c.run()
    assert r is not None  # single-marker fallback (no board) still runs


def test_camera_source_locks_on_empty(tmp_path):
    gen = Controller()
    gen.set_source("synthetic")
    gen.load_synthetic(seed=1)

    cam = FakeCamera([gen.empty, gen.plate])
    c = Controller(PipelineParams(marker_mm=gen.params.marker_mm))
    c.source = "realsense"
    c.camera = cam
    assert c.supports_preview()
    assert c.preview_frame() is not None

    c.capture_empty()
    c.capture_plate()
    assert cam.lock_calls == 1  # exposure frozen exactly once, on the empty shot
    assert c.has_pair


def test_no_marker_pair_blocks_export_but_allows_qa(tmp_path):
    empty, plate = no_marker_pair()
    c = Controller()
    c.set_source("file")
    c.empty, c.plate = empty, plate
    r = c.run()
    assert not r.ok                 # no markers -> no metric geometry
    assert not c.can_export
    with pytest.raises(RuntimeError):
        c.export_dxf(tmp_path / "blocked.dxf")
    # QA artefacts are still available (the no-printer workflow)
    assert c.save_overlay(tmp_path / "overlay.png").exists()
    assert c.save_debug(tmp_path / "dbg").exists()


def test_board_params_load(tmp_path):
    board = {"0": [[0, 0], [40, 0], [40, 40], [0, 40]]}
    p = tmp_path / "board.json"
    p.write_text(json.dumps(board))
    params = PipelineParams(board_path=p)
    layout = params.load_board()
    assert set(layout) == {0}
    assert np.allclose(layout[0], load_board(p)[0])


def test_board_json_sheet_manifest_runs_multisheet(tmp_path):
    """Board JSON = boards.json (the real D435 test: 2-3 printed sheets on the plate)."""
    job = sheets_on_plate_job(tmp_path / "job")
    c = Controller(PipelineParams(board_path=job["boards"]))
    assert isinstance(c.params.load_board(), SheetSet)
    c.set_source("file")
    c.load_empty(job["empty"])
    c.load_plate(job["plate"])
    r = c.run()
    assert r.ok, r.warnings
    assert r.calibration.n_sheets == 3 and r.calibration.reference_id == 0
    assert r.calibration.residual_mm < 0.5
    assert not any("Board JSON is a sheet manifest" in w for w in r.warnings)
    outlines, holes = read_dxf(c.export_dxf(tmp_path / "plate.dxf"))
    assert len(outlines) == 1 and len(holes) == 1
    assert np.linalg.norm(area_centroid(holes[0]) - area_centroid(job["hole_w"])) < 0.5


def test_sheet_manifest_overrides_marker_fields_with_a_warning(tmp_path):
    job = sheets_on_plate_job(tmp_path / "job")
    c = Controller(PipelineParams(board_path=job["boards"], marker_mm=40.0))
    c.set_source("file")
    c.load_empty(job["empty"])
    c.load_plate(job["plate"])
    r = c.run()
    assert r.ok and r.calibration.marker_length_mm == 50.0
    assert "used its 50 mm markers and DICT_4X4_50" in r.warnings[0]


def test_reset_result_clears():
    c = Controller()
    c.set_source("synthetic")
    c.load_synthetic(seed=0)
    c.run()
    assert c.result is not None
    c.reset_result()
    assert c.result is None and not c.can_export
