"""Robot sweep (Phase 6c): one-time calibration of N poses, per-plate diff + merge."""

import numpy as np
import pytest

from conftest import area_centroid
from plate2dxf.calib import CalibrationError
from plate2dxf.stitch.sweep import (
    PoseCalibration,
    SweepCalibration,
    calibrate_sweep,
    load_sweep_calibration,
    run_sweep,
    save_sweep_calibration,
)
from plate2dxf.testing.sweep import demo_sweep, plane_to_image
from test_pipeline_e2e import boundary_deviation


@pytest.fixture(scope="module")
def sweep():
    sw = demo_sweep(thickness_mm=10.0)
    cal = calibrate_sweep(dict(zip(sw.names, sw.calib, strict=True)), sw.sheet_set,
                          sw.truth.intrinsics)
    return sw, cal


def _shots(sw, names=None):
    names = names or sw.names
    idx = [sw.names.index(n) for n in names]
    return ({n: sw.empty[i] for n, i in zip(names, idx, strict=True)},
            {n: sw.plate[i] for n, i in zip(names, idx, strict=True)})


def _errors(res, outline, holes):
    """(outline max deviation, worst hole centroid error) in mm."""
    out, _ = boundary_deviation(res.outline_mm, outline)
    hole = max(min(np.linalg.norm(area_centroid(h) - area_centroid(g)) for h in res.holes_mm)
               for g in holes)
    return out, hole


def test_sweep_stitches_a_plate_no_single_pose_sees(sweep):
    """Measured on the demo (10 mm plate, 4 poses, 8 sheets): outline 0.93 mm, hole
    centroids 0.46 / 0.47 / 0.74 mm. The calibration (ArUco corners, ~0.4 px rms on the
    synthetic renders) is the limit: with the true mapping see the next test."""
    sw, cal = sweep
    res = run_sweep(*_shots(sw), cal, thickness_mm=10.0)
    assert res.ok, res.warnings
    assert res.warnings == []
    assert len(res.outline_mm) == 7 and len(res.holes_mm) == 3
    tw = sw.truth.to_frame_w
    outline, hole = _errors(res, tw(sw.truth.outline_mm), [tw(h) for h in sw.truth.holes_mm])
    assert outline <= 1.0
    assert hole <= 0.8


def test_thickness_correction_and_merge_are_exact_with_the_true_mapping(sweep):
    """With the true per-pose mapping the merge + thickness correction is within 0.3 mm
    (outline 0.29, holes <= 0.22 measured); without the correction the 10 mm plate's far
    edges sit 4+ mm out."""
    sw, _ = sweep
    k = sw.truth.intrinsics
    cal = SweepCalibration(
        poses={n: PoseCalibration(np.linalg.inv(plane_to_image(k, p)),
                                  np.array([p.x, p.y, p.height]))
               for n, p in zip(sw.names, sw.truth.poses, strict=True)},
        image_size=(1280, 720), marker_mm=50.0, reference_marker=0, residual_rms_mm=0.0,
        per_pose_rms_mm={})
    truth = (sw.truth.outline_mm, sw.truth.holes_mm)
    outline, hole = _errors(run_sweep(*_shots(sw), cal, thickness_mm=10.0), *truth)
    assert outline <= 0.4 and hole <= 0.3
    outline, _ = _errors(run_sweep(*_shots(sw), cal, thickness_mm=0.0), *truth)
    assert outline > 3.0


def test_calibration_finds_the_camera_and_round_trips(sweep, tmp_path):
    sw, cal = sweep
    tw = sw.truth.to_frame_w
    for n, p in zip(sw.names, sw.truth.poses, strict=True):
        true = np.r_[tw([[p.x, p.y]])[0], p.height]
        assert np.abs(cal.poses[n].camera_mm - true).max() < 5.0
    assert cal.residual_rms_mm < 0.5
    back = load_sweep_calibration(save_sweep_calibration(tmp_path / "sweep_calib.json", cal))
    assert back.image_size == cal.image_size and back.reference_marker == cal.reference_marker
    for n in sw.names:
        assert np.allclose(back.poses[n].image_to_mm, cal.poses[n].image_to_mm)
        assert np.allclose(back.poses[n].camera_mm, cal.poses[n].camera_mm)


def test_plate_outside_the_covered_area_is_rejected(sweep):
    sw, cal = sweep
    res = run_sweep(*_shots(sw, sw.names[:3]), cal, thickness_mm=10.0)
    assert not res.ok
    assert any("edge of the area the poses cover" in w for w in res.warnings)
    assert any("have no plate shot" in w for w in res.warnings)


def test_without_intrinsics_thickness_is_not_corrected(sweep):
    sw, _ = sweep
    cal = calibrate_sweep(dict(zip(sw.names, sw.calib, strict=True)), sw.sheet_set)
    assert any("No camera intrinsics" in w for w in cal.warnings)
    res = run_sweep(*_shots(sw), cal, thickness_mm=10.0)
    assert any("thickness not corrected" in w for w in res.warnings)


def test_pose_without_sheets_fails_calibration(sweep):
    sw, _ = sweep
    images = dict(zip(sw.names, sw.calib, strict=True))
    images["pose_99"] = sw.empty[0]
    with pytest.raises(CalibrationError, match="cannot be tied"):
        calibrate_sweep(images, sw.sheet_set, sw.truth.intrinsics)


def test_bad_inputs_raise(sweep):
    sw, cal = sweep
    empty, plate = _shots(sw)
    with pytest.raises(ValueError, match="image size"):
        run_sweep(empty, {**plate, "pose_00": plate["pose_00"][:-2]}, cal)
    with pytest.raises(ValueError, match="No empty shot"):
        run_sweep({}, plate, cal)
    with pytest.raises(ValueError, match="thickness"):
        run_sweep(empty, plate, cal, thickness_mm=float("nan"))


# ----------------------------------------------------------------------------- CLI
def test_cli_demo_calibrate_run(tmp_path, capsys):
    from plate2dxf.cli import sweep as cli

    assert cli.main(["demo", str(tmp_path), "--thickness-mm", "10"]) == 0
    calib = tmp_path / "sweep_calib.json"
    assert cli.main(["calibrate", str(tmp_path / "calib"), "--board",
                     str(tmp_path / "boards.json"), "--out", str(calib)]) == 0
    out = tmp_path / "plate.dxf"
    assert cli.main(["run", str(tmp_path / "run"), "--calib", str(calib), "--thickness-mm",
                     "10", "--out", str(out), "--overlay", str(tmp_path / "o.png")]) == 0
    assert out.exists() and (tmp_path / "o.png").exists()
    text = capsys.readouterr().out
    assert "camera at" in text and "holes: 3" in text

    # without intrinsics the run still works, but warns that thickness is not corrected
    (tmp_path / "calib" / "intrinsics.json").unlink()
    assert cli.main(["calibrate", str(tmp_path / "calib"), "--board",
                     str(tmp_path / "boards.json"), "--out", str(calib)]) == 0
    assert cli.main(["run", str(tmp_path / "run"), "--calib", str(calib),
                     "--out", str(out)]) == 0
    assert "thickness not corrected" in capsys.readouterr().out


def test_cli_rejects_bad_arguments(tmp_path):
    from plate2dxf.cli import sweep as cli

    with pytest.raises(SystemExit):
        cli.main(["run", str(tmp_path), "--calib", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit):
        cli.main(["calibrate", str(tmp_path), "--board", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit):
        cli.main(["capture", "run", str(tmp_path), "--poses", "0"])


def test_cli_capture_prompts_per_pose(tmp_path, monkeypatch, sweep):
    """capture with a stand-in camera: N empty shots, a pause for the plate, N plate shots;
    a calib capture also stores the intrinsics."""
    from plate2dxf.capture import Frame
    from plate2dxf.cli import sweep as cli

    sw, _ = sweep
    shots = iter(sw.empty[:2] + sw.plate[:2] + sw.calib[:2])
    prompts = []

    class FakeCamera:
        def capture(self):
            return Frame(next(shots))

        def intrinsics(self):
            return sw.truth.intrinsics, (1280, 720)

        def close(self):
            pass

    monkeypatch.setattr(cli, "_open_camera", FakeCamera)
    monkeypatch.setattr("builtins.input", lambda msg="": prompts.append(msg))
    assert cli.main(["capture", "run", str(tmp_path / "run"), "--poses", "2"]) == 0
    assert cli.main(["capture", "calib", str(tmp_path / "calib"), "--poses", "2"]) == 0
    assert sorted(p.name for p in (tmp_path / "run" / "plate").iterdir()) == \
        ["pose_00.png", "pose_01.png"]
    assert (tmp_path / "calib" / "intrinsics.json").exists()
    assert len(prompts) == 7 and "Place the plate" in prompts[2]


def test_cli_run_no_normalize_reaches_the_diff(tmp_path, monkeypatch):
    """--no-normalize turns the brightness fit off: on the first real sweep (white paper
    filling most of each view, bright aluminium table) the fit squashed the table to paper
    grey (gains 0.41-0.76) and only the slat grooves remained as change."""
    from plate2dxf.cli import sweep as cli

    seen = []

    def fake_run(empty, plate, cal, **kw):
        seen.append(kw.get("diff_kwargs"))
        raise ValueError("stop here")

    assert cli.main(["demo", str(tmp_path)]) == 0
    assert cli.main(["calibrate", str(tmp_path / "calib"), "--board", str(tmp_path / "boards.json"),
                     "--out", str(tmp_path / "cal.json")]) == 0
    monkeypatch.setattr(cli, "run_sweep", fake_run)
    base = ["run", str(tmp_path / "run"), "--calib", str(tmp_path / "cal.json")]
    assert cli.main(base) == 1 and cli.main(base + ["--no-normalize"]) == 1
    assert seen == [None, {"normalize_illumination": False}]


def test_a_pose_that_misses_the_plate_is_rejected_not_carved(sweep):
    """The merge keeps only what every pose agrees on, so a pose that misses the plate
    (low contrast, something moved) carved it into a wrong outline that still came out ok.
    Disagreement measured: 0.001 on the demo, 0.39 with one pose blind."""
    sw, cal = sweep
    empty, plate = _shots(sw)
    good = run_sweep(empty, plate, cal, thickness_mm=10.0)
    assert good.ok and good.debug["disagreement"] < 0.01 and good.confidence > 0.99
    blind = sw.names[1]
    bad = run_sweep(empty, {**plate, blind: empty[blind]}, cal, thickness_mm=10.0)
    assert not bad.ok and bad.confidence == 0.0
    assert any("disagree" in w for w in bad.warnings), bad.warnings


def test_patch_off_the_plate_is_no_disagreement():
    """Light fooling one pose on the floor: dropped by the merge, not held against the plate.
    Area carved off the plate itself still counts."""
    from plate2dxf.stitch.sweep import _disagreement

    material = np.zeros((100, 100), bool)
    material[40:60, 40:60] = True
    floor = material.copy()
    floor[:20, :] = True  # far away, a third of what is claimed
    assert _disagreement(floor, material) == 0.0
    carved = material.copy()
    carved[40:60, 60:80] = True  # next to the plate: half of it is gone in the merge
    assert _disagreement(carved, material) == 0.5
    assert _disagreement(floor, np.zeros((100, 100), bool)) == 1.0


def test_clip_check_looks_at_the_plate_only(sweep, monkeypatch):
    """A stray patch reaching the rim of the covered area does not reject a plate inside it;
    a plate that really runs off still is."""
    sw, cal = sweep
    empty, plate = _shots(sw)
    import plate2dxf.stitch.sweep as mod

    real = mod._pose_mask

    def with_patch(e, p, kw):
        m = real(e, p, kw).copy()
        if e is empty[sw.names[0]]:
            m[:40, :40] = 255  # a corner of this one pose
        return m

    monkeypatch.setattr(mod, "_pose_mask", with_patch)
    r = run_sweep(empty, plate, cal, thickness_mm=10.0)
    assert not any("reaches the edge" in w for w in r.warnings), r.warnings

