"""Tests for make_markers: layout convention, JSON schema, and — most importantly —
that the generated board calibrates correctly through the project's real ArUco code.
"""

from __future__ import annotations

import numpy as np
import pytest

from plate2dxf.calib import calibrate_from_image, detect_markers, load_board, transform_to_mm
from plate2dxf.cli.make_markers import (
    board_layout,
    grid_centers,
    marker_square,
    marker_with_quiet_zone,
    render_sheet,
    save_board_json,
    save_marker_pngs,
)
from plate2dxf.testing import make_scene

IDS = [0, 1, 2, 3]
MM = 40.0
COLS = 2
GAP = 30.0


def test_layout_matches_synthetic_corner_convention():
    """board_layout must use the same TL,TR,BR,BL y-down corners as the renderer."""
    centers = grid_centers(IDS, MM, COLS, GAP)
    layout = board_layout(IDS, MM, COLS, GAP)
    scene = make_scene(marker_centers_mm=centers, marker_length_mm=MM)
    for mid in IDS:
        assert np.allclose(layout[mid], scene.truth.markers_mm[mid]), mid


def test_board_json_roundtrips_through_pipeline_loader(tmp_path):
    layout = board_layout(IDS, MM, COLS, GAP)
    path = save_board_json(tmp_path / "board.json", layout)
    loaded = load_board(path)  # the exact function --board uses
    assert sorted(loaded) == IDS
    for mid in IDS:
        assert loaded[mid].shape == (4, 2)
        assert np.allclose(loaded[mid], layout[mid])


def test_generated_board_calibrates_accurately(tmp_path):
    """End-to-end: render the layout into a scene, calibrate with the JSON, and
    check the recovered scale/geometry — the property that actually matters."""
    layout = board_layout(IDS, MM, COLS, GAP)
    save_board_json(tmp_path / "board.json", layout)
    board = load_board(tmp_path / "board.json")

    # place the same relative layout into a synthetic frame (offset on-screen)
    base = grid_centers(IDS, MM, COLS, GAP)
    centers = {mid: (cx + 180.0, cy + 120.0) for mid, (cx, cy) in base.items()}
    scene = make_scene(marker_centers_mm=centers, marker_length_mm=MM,
                       plate_size_mm=(60, 60), plate_center_mm=(420, 250))

    calib = calibrate_from_image(scene.plate, marker_length_mm=MM, marker_layout_mm=board)
    assert sorted(calib.detected_ids) == IDS
    assert calib.n_markers_used == len(IDS)
    assert calib.residual_mm < 0.2  # fronto-parallel: essentially exact

    # recover the marker-0→marker-1 centre distance (known = one grid step = MM + GAP)
    det = detect_markers(scene.plate)
    c0 = transform_to_mm(det[0].mean(axis=0)[None, :], calib)[0]
    c1 = transform_to_mm(det[1].mean(axis=0)[None, :], calib)[0]
    dist = float(np.linalg.norm(c1 - c0))
    assert abs(dist - (MM + GAP)) < 0.3, dist


def test_marker_png_is_detectable(tmp_path):
    paths = save_marker_pngs(tmp_path, [7], "DICT_4X4_50", side_px=480)
    assert paths[0].exists()
    import cv2

    img = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE)
    detected = detect_markers(img)
    assert 7 in detected


def test_quiet_zone_enables_detection_of_edge_marker():
    """A bare marker square touching the image border may fail to detect; the quiet
    zone is what makes a cut-out marker reliable."""
    square = marker_square("DICT_4X4_50", 3, 240)
    bordered = marker_with_quiet_zone(square, 60)
    assert 3 in detect_markers(bordered)


def test_render_sheet_exact_size():
    """The rendered sheet must place markers at their exact physical size: a marker's
    detected pixel width / image width must equal marker_mm / page_width."""
    mpl = pytest.importorskip("matplotlib")  # noqa: F841
    import tempfile
    from pathlib import Path

    import cv2

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "sheet.png"
        render_sheet(out, IDS, MM, cols=COLS, gap_mm=GAP, page_mm=(210.0, 297.0))
        img = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
        assert img is not None and img.size > 0
        det = detect_markers(img)
        assert set(det) == set(IDS)
        img_w = img.shape[1]
        for mid, corners in det.items():
            edge_px = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4])
                               for i in range(4)])
            measured_mm = edge_px / img_w * 210.0
            assert abs(measured_mm - MM) < 1.0, (mid, measured_mm)


# ---------------------------------------------------------------- Phase 6a sheets
def test_sheet_set_has_disjoint_id_ranges():
    from plate2dxf.cli.make_markers import sheet_set

    sset = sheet_set(3, 50.0, 2, 30.0, "DICT_4X4_50")
    assert {s: sorted(layout) for s, layout in sset.sheets.items()} == {
        0: [0, 1, 2, 3], 1: [4, 5, 6, 7], 2: [8, 9, 10, 11]}
    # every sheet has the same local layout as the single-board generator
    for layout in sset.sheets.values():
        ref = board_layout(sorted(layout), 50.0, 2, 30.0)
        assert all(np.allclose(layout[m], ref[m]) for m in layout)
    assert sset.sheet_of(6) == 1 and sset.sheet_of(49) is None


def test_sheet_set_rejects_more_sheets_than_the_dictionary_holds():
    from plate2dxf.cli.make_markers import sheet_set

    sheet_set(12, 50.0, 2, 30.0, "DICT_4X4_50")          # 48 ids: fits
    with pytest.raises(ValueError, match="DICT_4X4_250"):
        sheet_set(13, 50.0, 2, 30.0, "DICT_4X4_50")      # 52 ids: does not


def test_cli_sheets_writes_manifest_that_roundtrips(tmp_path):
    from plate2dxf.calib import load_sheet_manifest
    from plate2dxf.cli.make_markers import main

    assert main(["--sheets", "3", "--marker-mm", "40", "--out-dir", str(tmp_path),
                 "--no-pdf"]) == 0
    sset = load_sheet_manifest(tmp_path / "boards.json")
    assert sset.dictionary == "DICT_4X4_50" and sset.marker_mm == 40.0
    assert sorted(sset.sheets) == [0, 1, 2]
    assert np.allclose(sset.sheets[2][8], [[0, 0], [40, 0], [40, 40], [0, 40]])
    assert len(list(tmp_path.glob("marker_*.png"))) == 12


def test_cli_sheets_too_many_exits_with_error(tmp_path):
    from plate2dxf.cli.make_markers import main

    assert main(["--sheets", "13", "--out-dir", str(tmp_path), "--no-pdf"]) == 2
    assert not (tmp_path / "boards.json").exists()


def test_manifest_with_duplicate_ids_is_rejected(tmp_path):
    import json

    from plate2dxf.calib import load_sheet_manifest

    corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
    (tmp_path / "boards.json").write_text(json.dumps({
        "dictionary": "DICT_4X4_50", "marker_mm": 1.0,
        "sheets": {"0": {"ids": [0], "layout": {"0": corners}},
                   "1": {"ids": [0], "layout": {"0": corners}}}}))
    with pytest.raises(ValueError, match="more than one sheet"):
        load_sheet_manifest(tmp_path / "boards.json")


def test_sheets_pdf_has_one_page_per_sheet(tmp_path):
    pytest.importorskip("matplotlib")
    import re

    from plate2dxf.cli.make_markers import render_sheets

    pdf = render_sheets(tmp_path / "sheets.pdf", [[0, 1, 2, 3], [4, 5, 6, 7]], 50.0)
    assert len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes())) == 2


def test_two_sheets_in_one_image_are_grouped_by_manifest():
    from plate2dxf.cli.make_markers import sheet_set

    sset = sheet_set(2, 40.0, 2, 30.0, "DICT_4X4_50")
    centers = {}
    for s, offset in ((0, (60.0, 60.0)), (1, (400.0, 120.0))):
        for m, c in sset.sheets[s].items():
            cx, cy = np.asarray(c).mean(axis=0) + offset
            centers[m] = (float(cx), float(cy))
    scene = make_scene(marker_length_mm=40.0, marker_centers_mm=centers,
                       plate_center_mm=(320, 280), plate_size_mm=(120, 60))
    detected = detect_markers(scene.plate)
    assert sorted(detected) == list(range(8))
    assert {m: sset.sheet_of(m) for m in detected} == {m: m // 4 for m in range(8)}
