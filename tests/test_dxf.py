"""Tests for Phase 4 DXF export (R3.1–R3.6) with a round-trip check."""

from __future__ import annotations

import ezdxf
import numpy as np

from plate2dxf.dxf import LAYER_HOLES, LAYER_OUTLINE, read_dxf, write_dxf


def _rect(w, h, cx=0.0, cy=0.0):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], dtype=np.float64)


def test_dxf_layers_units_and_closed(tmp_path):
    outline = _rect(150, 100)
    hole = _rect(20, 20, cx=30, cy=10)
    path = write_dxf(tmp_path / "plate.dxf", outline, [hole])
    assert path.exists()

    doc = ezdxf.readfile(str(path))
    assert doc.units == ezdxf.units.MM  # R3.2 (INSUNITS = 4)
    polys = list(doc.modelspace().query("LWPOLYLINE"))
    assert len(polys) == 2
    layers = {p.dxf.layer for p in polys}
    assert layers == {LAYER_OUTLINE, LAYER_HOLES}
    assert all(p.closed for p in polys)  # R3.3 closed polylines


def test_dxf_roundtrip_geometry(tmp_path):
    outline = _rect(150, 100)
    hole = _rect(20, 20, cx=30, cy=10)
    path = write_dxf(tmp_path / "plate.dxf", outline, [hole])
    outlines, holes = read_dxf(path)
    assert len(outlines) == 1 and len(holes) == 1
    # read_dxf un-flips y, so geometry matches the input bounding boxes.
    out_span = outlines[0].max(axis=0) - outlines[0].min(axis=0)
    assert np.allclose(out_span, [150, 100], atol=1e-6)
    hole_center = holes[0].mean(axis=0)
    assert np.allclose(hole_center, [30, 10], atol=1e-6)


def test_write_requires_valid_outline(tmp_path):
    try:
        write_dxf(tmp_path / "x.dxf", np.array([[0, 0], [1, 1]]))
    except ValueError:
        return
    raise AssertionError("expected ValueError for a degenerate outline")
