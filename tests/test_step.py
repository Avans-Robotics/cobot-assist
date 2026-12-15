"""Tests for STEP export (R3.7): extruded solid, mm, DXF-matching frame, read back via OCP."""

from __future__ import annotations

import numpy as np
import pytest

from plate2dxf.cli import run_pipeline as cli
from plate2dxf.pipeline import run_pipeline
from plate2dxf.step import DEFAULT_THICKNESS_MM, write_step
from plate2dxf.step import writer as step_writer
from plate2dxf.testing import make_scene, rectangle_outline


def _rect(w, h, cx=0.0, cy=0.0):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], dtype=np.float64)


def _area(pts):
    x, y = np.asarray(pts, dtype=float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def read_step(path):
    """Read a STEP file back: (volume, (xmin, ymin, zmin), (xmax, ymax, zmax), valid, n_solids)."""
    pytest.importorskip("OCP")
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    reader.TransferRoots()
    shape = reader.OneShape()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    n_solids = 0
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        n_solids += 1
        explorer.Next()
    return (props.Mass(), (lo.X(), lo.Y(), lo.Z()), (hi.X(), hi.Y(), hi.Z()),
            BRepCheck_Analyzer(shape).IsValid(), n_solids)


def test_step_solid_volume_frame_and_units(tmp_path):
    pytest.importorskip("OCP")
    outline = _rect(150, 100, cx=75, cy=50)       # x 0..150, y 0..100 (image-like, y down)
    hole = _rect(20, 20, cx=30, cy=30)
    path = write_step(tmp_path / "plate.step", outline, [hole], thickness_mm=8.0)

    volume, lo, hi, valid, n_solids = read_step(path)
    assert valid and n_solids == 1
    assert volume == pytest.approx((150 * 100 - 20 * 20) * 8.0, rel=1e-9)
    # same X/Y as the DXF (y flipped to y-up), bottom on the surface at z=0
    assert np.allclose(lo, (0, -100, 0), atol=1e-5)
    assert np.allclose(hi, (150, 0, 8), atol=1e-5)

    text = path.read_text()
    assert "AUTOMOTIVE_DESIGN" in text                # AP214 schema
    assert "SI_UNIT(.MILLI.,.METRE.)" in text         # mm


def test_step_winding_and_closing_point_do_not_matter(tmp_path):
    pytest.importorskip("OCP")
    outline = _rect(100, 60)
    hole = _rect(10, 10)
    closed_cw_outline = np.vstack([outline[::-1], outline[::-1][:1]])
    results = [read_step(write_step(tmp_path / f"{i}.step", o, [h], thickness_mm=5.0))
               for i, (o, h) in enumerate([(outline, hole), (closed_cw_outline, hole[::-1])])]
    for volume, _, _, valid, n_solids in results:
        assert valid and n_solids == 1
        assert volume == pytest.approx((100 * 60 - 10 * 10) * 5.0, rel=1e-9)


def test_step_rejects_bad_input(tmp_path):
    pytest.importorskip("OCP")
    with pytest.raises(ValueError):
        write_step(tmp_path / "x.step", np.array([[0, 0], [1, 1]]))
    with pytest.raises(ValueError):
        write_step(tmp_path / "x.step", _rect(10, 10), thickness_mm=0)
    bowtie = np.array([[0, 0], [10, 10], [10, 0], [0, 20]], dtype=float)  # self-crossing
    with pytest.raises(RuntimeError, match="invalid solid"):
        write_step(tmp_path / "x.step", bowtie)


def _n_faces(path):
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    reader = STEPControl_Reader()
    reader.ReadFile(str(path))
    reader.TransferRoots()
    explorer, n = TopExp_Explorer(reader.OneShape(), TopAbs_FACE), 0
    while explorer.More():
        n += 1
        explorer.Next()
    return n


@pytest.mark.parametrize("thickness", [float("nan"), float("inf"), -1.0])
def test_step_rejects_non_finite_thickness(tmp_path, thickness):
    pytest.importorskip("OCP")
    with pytest.raises(ValueError, match="finite"):
        write_step(tmp_path / "x.step", _rect(10, 10), thickness_mm=thickness)


def test_step_drops_spikes_and_zero_area_holes(tmp_path):
    pytest.importorskip("OCP")
    # outline 100x60 with a zero-width spike up the middle of the top edge
    spiked = np.array([[0, 0], [50, 0], [50, -20], [50, 0], [100, 0], [100, 60], [0, 60]],
                      dtype=float)
    slit_hole = np.array([[10, 10], [20, 10], [10, 10]], dtype=float)
    path = write_step(tmp_path / "x.step", spiked, [slit_hole], thickness_mm=2.0)
    volume, _, _, valid, _ = read_step(path)
    assert valid and volume == pytest.approx(100 * 60 * 2.0, rel=1e-9)
    # 2 caps + 5 sides (the spike's base (50, 0) stays as a collinear vertex);
    # with the fin or the slit kept this was 9 / 8 faces
    assert _n_faces(path) == 7


def test_step_rejects_zero_area_and_self_touching_outline(tmp_path):
    pytest.importorskip("OCP")
    with pytest.raises(ValueError, match="non-zero area"):
        write_step(tmp_path / "x.step", np.array([[0, 0], [10, 0], [0, 0]], dtype=float))
    # two 10x10 squares touching at (10, 10): one ring visiting that corner twice
    pinched = np.array([[0, 0], [10, 0], [10, 10], [20, 10], [20, 20], [10, 20], [10, 10],
                        [0, 10]], dtype=float)
    with pytest.raises(ValueError, match="touches itself"):
        write_step(tmp_path / "x.step", pinched)
    assert not (tmp_path / "x.step").exists()


def test_step_missing_ocp_raises_install_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(step_writer, "step_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"pip install -e \"\.\[step\]\""):
        write_step(tmp_path / "x.step", _rect(10, 10))
    assert not (tmp_path / "x.step").exists()


def test_pipeline_step_matches_dxf_geometry_and_truth(tmp_path):
    pytest.importorskip("OCP")
    hole = rectangle_outline(40, 40) + [320.0, 150.0]
    scene = make_scene(plate_size_mm=(220, 150), plate_center_mm=(320, 180),
                       holes_mm=[hole], marker_length_mm=40.0, seed=0)
    result = run_pipeline(scene.empty, scene.plate, marker_length_mm=40.0,
                          marker_layout_mm=scene.truth.markers_mm)
    assert result.ok and len(result.holes_mm) == 1
    path = result.export_step(tmp_path / "plate.step")

    volume, lo, hi, valid, _ = read_step(path)
    assert valid
    net_area = _area(result.outline_mm) - sum(_area(h) for h in result.holes_mm)
    assert volume == pytest.approx(net_area * DEFAULT_THICKNESS_MM, rel=1e-6)
    truth = (220 * 150 - 40 * 40) * DEFAULT_THICKNESS_MM
    assert volume == pytest.approx(truth, rel=0.02)   # ±1 mm outline ~ ±2.4% area
    assert lo[2] == pytest.approx(0, abs=1e-5) and hi[2] == pytest.approx(10, abs=1e-5)


def test_cli_writes_step_next_to_dxf(tmp_path, capsys):
    pytest.importorskip("OCP")
    out = tmp_path / "job" / "plate.dxf"
    assert cli.main(["--out", str(out), "--step", "--thickness-mm", "6"]) == 0
    assert out.exists() and out.with_suffix(".step").exists()
    _, lo, hi, valid, _ = read_step(out.with_suffix(".step"))
    assert valid and hi[2] - lo[2] == pytest.approx(6, abs=1e-5)
    assert "wrote STEP (6 mm thick)" in capsys.readouterr().out


def test_cli_step_without_ocp_errors_before_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "step_available", lambda: False)
    with pytest.raises(SystemExit):
        cli.main(["--out", str(tmp_path / "plate.dxf"), "--step"])
    assert "pip install" in capsys.readouterr().err
    assert not (tmp_path / "plate.dxf").exists()


@pytest.mark.parametrize("extra", [["--thickness-mm", "nan"], ["--out", "p.step"]])
def test_cli_step_rejects_bad_thickness_and_step_out_path(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "step_available", lambda: True)
    with pytest.raises(SystemExit):
        cli.main(["--out", "plate.dxf", "--step", *extra])
    assert not list(tmp_path.iterdir())


def test_cli_step_failure_leaves_no_dxf(tmp_path, monkeypatch, capsys):
    from plate2dxf.pipeline import PipelineResult

    monkeypatch.setattr(cli, "step_available", lambda: True)

    def boom(self, path, thickness_mm):
        raise RuntimeError("STEP export produced an invalid solid")
    monkeypatch.setattr(PipelineResult, "export_step", boom)
    out = tmp_path / "plate.dxf"
    assert cli.main(["--out", str(out), "--step"]) == 1
    assert not out.exists()
    assert "nothing written" in capsys.readouterr().out
