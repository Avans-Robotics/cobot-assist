"""Depth scan (Phase 9a): the simulated depth image and the plate found by
its height, against known ground truth."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from conftest import area_centroid
from plate2dxf.stitch.depth import DepthShot, run_depth
from plate2dxf.testing.sweep import CameraPose, DepthDefects, intrinsics_matrix, render_depth
from test_pipeline_e2e import boundary_deviation

SIZE = (1280, 720)
K = intrinsics_matrix(SIZE, 69.0)
TOP, THICK = 110.0, 10.0
OUTLINE = np.array([[150, 140], [800, 140], [800, 260], [1050, 260], [1050, 600],
                    [1000, 660], [150, 660]], float)
HOLES = [np.array([[250, 220], [330, 220], [330, 300], [250, 300]], float),
         np.array([[560, 380], [640, 380], [640, 430], [560, 430]], float),
         np.array([[900, 500], [960, 500], [960, 560], [900, 560]], float)]
POSES = [CameraPose(370, 250, 700, 6, -5, 3), CameraPose(830, 250, 710, -5, 6, -8),
         CameraPose(370, 550, 695, 4, 7, 5), CameraPose(830, 550, 705, -7, -4, 10)]
# what a D435 is expected to do at this distance, before one was measured
D435 = DepthDefects(noise_mm=1.0, baseline_mm=50.0, fatten_px=2)
NADIR = CameraPose(600, 400, 1000)       # sees the whole plate


def camera_to_w(pose: CameraPose) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = pose.rotation.T, pose.centre
    return m


def scene(defects=None, poses=POSES, outline=OUTLINE, holes=HOLES, **kw) -> dict[str, DepthShot]:
    return {f"pose_{i:02d}": DepthShot(
        render_depth(K, p, SIZE, outline, holes, top_mm=TOP, thickness_mm=THICK,
                     defects=defects, seed=i, **kw), camera_to_w(p))
        for i, p in enumerate(poses)}


def errors(res, holes=HOLES):
    """(outline max deviation, worst hole centroid error) in mm."""
    out, _ = boundary_deviation(res.outline_mm, OUTLINE)
    hole = max(min(np.linalg.norm(area_centroid(h) - area_centroid(g)) for h in res.holes_mm)
               for g in holes)
    return out, hole


# ------------------------------------------------------------------ the simulated depth
def test_depth_is_the_distance_along_the_optical_axis():
    box = np.array([[400, 200], [700, 200], [700, 400], [400, 400]], float)
    cam = CameraPose(550, 300, 800)
    empty = render_depth(K, cam, SIZE)
    plate = render_depth(K, cam, SIZE, box, top_mm=TOP, thickness_mm=THICK)
    assert empty.shape == (720, 1280) and empty.dtype == np.float32
    assert np.allclose(empty, 800, atol=0.5)                 # a table square to the camera
    assert plate[360, 640] == pytest.approx(800 - TOP, abs=0.5)
    assert plate[20, 20] == pytest.approx(800, abs=0.5)
    tilted = render_depth(K, CameraPose(550, 300, 800, 10, 0, 0), SIZE)
    assert tilted[360, 640] == pytest.approx(800 / np.cos(np.radians(10)), abs=1)
    assert tilted[10, 640] != pytest.approx(tilted[700, 640], abs=50)


def test_stereo_shadow_lies_left_of_a_raised_edge_and_has_the_stereo_width():
    box = np.array([[400, 200], [700, 200], [700, 400], [400, 400]], float)
    d = render_depth(K, CameraPose(550, 300, 800), SIZE, box, top_mm=TOP, thickness_mm=THICK,
                     defects=DepthDefects(baseline_mm=50.0))
    row = d[360]
    gone = np.flatnonzero(row == 0)
    width = K[0, 0] * 50.0 * (1 / (800 - TOP) - 1 / 800)      # disparity step, 9.3 px
    assert abs(len(gone) - width) <= 1.5
    first_plate = np.flatnonzero(np.abs(row - (800 - TOP)) < 1)[0]
    assert gone.max() == first_plate - 1                      # the band ends at the edge
    assert (d[:, 900:] > 0).all()                             # nothing right of the plate


def test_defects_do_what_they_say():
    cam = CameraPose(550, 300, 800)
    box = np.array([[400, 200], [700, 200], [700, 400], [400, 400]], float)
    clean = render_depth(K, cam, SIZE, box, top_mm=TOP, thickness_mm=THICK)
    fat = render_depth(K, cam, SIZE, box, top_mm=TOP, thickness_mm=THICK,
                       defects=DepthDefects(fatten_px=3))
    near = lambda d: np.flatnonzero(np.abs(d[360] - (800 - TOP)) < 1)  # noqa: E731
    assert near(fat)[0] == near(clean)[0] - 3 and near(fat)[-1] == near(clean)[-1] + 3
    lost = render_depth(K, cam, SIZE, defects=DepthDefects(dropout=0.1))
    assert (lost == 0).mean() == pytest.approx(0.1, abs=0.01)
    noisy = render_depth(K, cam, SIZE, defects=DepthDefects(noise_mm=2.0, unit_mm=0.01))
    assert (noisy - 800).std() == pytest.approx(2.0 * (800 / 500) ** 2, rel=0.05)
    assert render_depth(K, cam, SIZE, defects=DepthDefects(scale=1.01))[0, 0] == \
        pytest.approx(808, abs=0.6)
    stepped = render_depth(K, CameraPose(550, 300, 800, 5, 0, 0), SIZE,
                           defects=DepthDefects(unit_mm=5.0))
    assert np.allclose(stepped % 5, 0)
    pots = render_depth(K, cam, SIZE, pots=[(550, 300, 80)], top_mm=TOP, thickness_mm=THICK)
    assert pots[360, 640] == pytest.approx(800 - (TOP - THICK), abs=0.5)   # a pot's top


# ------------------------------------------------------------------------- the plate
def test_plate_from_perfect_depth():
    """Measured: outline within 0.86 mm, hole centres 0.43 mm, top 110.0 mm."""
    res = run_depth(scene(), K)
    assert res.ok and not res.warnings
    out, hole = errors(res)
    assert out < 1.5 and hole < 1.0 and len(res.holes_mm) == 3
    assert res.debug["top_mm"] == pytest.approx(TOP, abs=0.3)
    assert res.debug["table_mm"] == pytest.approx(0, abs=0.3)
    assert res.debug["tilt_mm"] < 0.5
    assert res.debug["mosaic"].shape[:2] == res.mask.shape


def test_plate_from_depth_as_a_stereo_camera_gives_it():
    """Noise 1 mm at 0.5 m, a 50 mm baseline and 2 px of fattening. Measured: outline within
    2.1 mm, hole centres 0.8 mm, top 110.3 mm, depth noise on the plate 1.4 mm rms."""
    res = run_depth(scene(D435), K)
    assert res.ok and not res.warnings
    out, hole = errors(res)
    assert out < 3.5 and hole < 1.5 and len(res.holes_mm) == 3
    assert res.debug["top_mm"] == pytest.approx(TOP, abs=1.0)
    assert 1.0 < res.debug["noise_mm"] < 2.0


def test_one_shot_is_enough_and_colour_makes_the_mosaic():
    shots = scene(poses=[NADIR])
    image = np.full((720, 1280, 3), (10, 200, 30), np.uint8)
    shots["pose_00"].image = image
    res = run_depth(shots, K)
    assert res.ok and errors(res)[0] < 1.5
    inside = res.calibration.mm_to_image @ [600, 400, 1]
    assert tuple(res.debug["mosaic"][int(inside[1]), int(inside[0])]) == (10, 200, 30)


def test_a_plate_on_pots_keeps_its_holes_and_ignores_free_pots():
    """A pot under a hole stands one plate thickness lower than the top: still a hole. A pot
    next to the plate is not plate."""
    pots = [(290, 260, 80), (600, 405, 80), (1150, 150, 80), (60, 400, 80)]
    res = run_depth(scene(D435, pots=pots), K)
    assert res.ok and len(res.holes_mm) == 3
    out, hole = errors(res)
    assert out < 3.5 and hole < 1.5


def test_area_without_depth_inside_the_plate_is_a_hole_with_a_warning():
    shots = scene(poses=[NADIR])
    d = shots["pose_00"].depth_mm
    d[300:360, 500:560] = 0          # 60 px: about 57 mm, no depth at all: too large to fill
    d[420:425, 700:705] = 0          # 5 px: closed
    res = run_depth(shots, K)
    assert res.ok and len(res.holes_mm) == 4
    assert sum("has no depth in it" in w for w in res.warnings) == 1
    assert errors(res)[1] < 1.0      # the real holes are untouched, and not warned about


def test_small_patch_without_depth_is_plate_but_a_small_hole_seen_through_stays():
    """A 20 mm hole the table shows through is a hole; a 20 mm patch without depth is not.
    With 10 % of the pixels lost in blobs: still three holes, outline within 2.2 mm."""
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    small = np.c_[450 + 10 * np.cos(t), 500 + 10 * np.sin(t)]
    shots = scene(poses=[NADIR], holes=[*HOLES, small])
    d = shots["pose_00"].depth_mm
    d[200:221, 800:821] = 0          # 21 px: about 20 mm, on the plate
    res = run_depth(shots, K)
    assert res.ok and len(res.holes_mm) == 4 and not res.warnings
    assert errors(res, [*HOLES, small])[1] < 1.5
    assert len(run_depth(shots, K, fill_mm=0).holes_mm) == 5
    lossy = run_depth(scene(DepthDefects(noise_mm=1.0, baseline_mm=50.0, fatten_px=2,
                                         dropout=0.1)), K)
    assert lossy.ok and len(lossy.holes_mm) == 3 and errors(lossy)[0] < 3.5


def test_tilted_calibration_is_followed_and_reported():
    """All camera poses turned 1 degree about W's x axis: the plate plane is fitted, the
    outline holds, the height range over the plate and the table offset are reported."""
    turn = np.eye(4)
    turn[:3, :3] = cv2.Rodrigues(np.array([np.radians(1.0), 0.0, 0.0]))[0]
    shots = scene()
    for s in shots.values():
        s.camera_to_w = turn @ s.camera_to_w
    res = run_depth(shots, K)
    assert res.ok and errors(res)[0] < 4.0
    assert res.debug["tilt_mm"] == pytest.approx(520 * np.tan(np.radians(1.0)), abs=1.5)
    assert any("differs" in w for w in res.warnings)
    assert any("The table is seen at" in w for w in res.warnings)


def test_table_offset_is_reported():
    shots = scene()
    for s in shots.values():
        s.camera_to_w = s.camera_to_w.copy()
        s.camera_to_w[2, 3] -= 8.0   # camera believed 8 mm higher than it is
    res = run_depth(shots, K)
    assert res.ok and res.debug["table_mm"] == pytest.approx(8.0, abs=0.5)
    assert res.debug["top_mm"] == pytest.approx(TOP + 8.0, abs=0.5)
    assert any("The table is seen at +8 mm" in w for w in res.warnings)


def test_no_plate_no_depth_and_a_cut_off_plate_are_rejected():
    empty = run_depth(scene(outline=None), K)
    assert not empty.ok and "no plate found" in empty.warnings[-1]
    blind = {"p": DepthShot(np.zeros((720, 1280), np.float32), camera_to_w(NADIR))}
    res = run_depth(blind, K)
    assert not res.ok and "almost no depth" in res.warnings[-1]
    part = run_depth(scene(poses=POSES[:1]), K)   # one pose sees a corner of the plate
    assert not part.ok and any("reaches the edge" in w for w in part.warnings)
    low = run_depth(scene(), K, min_height_mm=150.0)
    assert not low.ok and "no plate found" in low.warnings[-1]


def test_table_out_of_sight_is_a_warning_only():
    shots = scene(poses=[NADIR])
    d = shots["pose_00"].depth_mm
    d[d > 950] = 0                   # a table that returns no depth (black cloth)
    res = run_depth(shots, K)
    assert res.ok and res.debug["table_mm"] is None
    assert any("table is not seen" in w for w in res.warnings)
    assert len(res.holes_mm) == 3 and errors(res)[0] < 1.5
    assert sum("has no depth in it" in w for w in res.warnings) == 3


def _shifted(shots, name, x=0.0, rz_deg=0.0):
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(rz_deg)]))[0]
    m[0, 3] = x
    shots[name].camera_to_w = shots[name].camera_to_w @ m
    return shots


@pytest.mark.parametrize("x, rz", [(30.0, 0.0), (60.0, 0.0), (0.0, 5.0)])
def test_one_shot_with_a_wrong_pose_is_rejected(x, rz):
    """Measured: a solid 2.0 to 2.3 % of the plate contested; good runs 1.1 % at most."""
    res = run_depth(_shifted(scene(D435), "pose_00", x, rz), K)
    assert not res.ok and res.debug["disagreement"] > 0.015
    assert any("The shots disagree" in w for w in res.warnings)


def test_noise_and_edge_bands_are_no_disagreement():
    res = run_depth(scene(DepthDefects(noise_mm=6.0, baseline_mm=50.0, fatten_px=4)), K)
    assert res.ok and res.debug["disagreement"] < 0.005


def test_a_tie_is_open_so_one_shot_cannot_grow_the_plate():
    """Two shots see the whole plate; one is 30 mm off: the plate does not grow past either."""
    two = [CameraPose(600, 400, 1000, 2, -2, 1), CameraPose(600, 400, 1010, -2, 2, -1)]
    res = run_depth(_shifted(scene(poses=two), "pose_00", 30.0), K)
    assert res.outline_mm[:, 0].max() < OUTLINE[:, 0].max() + 2
    assert res.outline_mm[:, 0].min() > OUTLINE[:, 0].min() - 2


def test_a_mirrored_lamp_beyond_max_range_is_no_depth():
    """A glossy plate mirrors a ceiling lamp: one shot reads 2.5 m there, deeper than the
    floor, and calls the plate open. Measured: 5.1 % contested, rejected;
    with max_range_mm 1500 that is no depth, the other shots keep the plate: outline 2.1 mm,
    hole centres 1.0 mm."""
    shots = scene(D435)
    shots["pose_00"].depth_mm[460:540, 300:1000] = 2500.0
    assert not run_depth(shots, K).ok
    res = run_depth(shots, K, max_range_mm=1500)
    assert res.ok and not res.warnings and len(res.holes_mm) == 3
    out, hole = errors(res)
    assert out < 3.5 and hole < 1.5


def test_max_disagree_lets_a_larger_disagreement_through():
    shots = _shifted(scene(D435), "pose_00", 30.0)
    assert not run_depth(shots, K).ok
    assert run_depth(shots, K, max_disagree=0.05).ok


def _glare(shots, box):
    """No depth where the plate top lies inside box (x0, y0, x1, y1 in W), in every shot."""
    x0, y0, x1, y1 = box
    for s in shots.values():
        w2c = np.linalg.inv(s.camera_to_w)
        hom = K @ np.column_stack([w2c[:3, 0], w2c[:3, 1], w2c[:3, 2] * -TOP + w2c[:3, 3]])
        q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float).reshape(-1, 1, 2)
        spot = np.zeros(s.depth_mm.shape, np.uint8)
        cv2.fillPoly(spot, [np.round(cv2.perspectiveTransform(q, hom).reshape(-1, 2))
                            .astype(np.int32)], 1)
        s.depth_mm[spot > 0] = 0
    return shots


@pytest.mark.parametrize("box", [(650, 140, 950, 290), (480, 100, 540, 700)])
def test_no_depth_along_the_edge_is_rejected(box):
    """A bite out of the edge, a stripe across: the outline there would be a guess."""
    res = run_depth(_glare(scene(D435), box), K)
    assert not res.ok and any("No depth next to the plate edge" in w for w in res.warnings)


def test_a_small_spot_without_depth_on_the_edge_is_fine():
    res = run_depth(_glare(scene(D435), (440, 130, 460, 150)), K)
    assert res.ok and errors(res)[0] < 3.5


def test_steep_plate_and_heights_that_do_not_hold_are_rejected():
    turn = np.eye(4)
    turn[:3, :3] = cv2.Rodrigues(np.array([np.radians(3.0), 0.0, 0.0]))[0]   # 27 mm over 520
    steep = scene()
    for s in steep.values():
        s.camera_to_w = turn @ s.camera_to_w
    res = run_depth(steep, K)
    assert not res.ok and any("lay it level" in w for w in res.warnings)
    low = scene()
    for s in low.values():
        s.camera_to_w = s.camera_to_w.copy()
        s.camera_to_w[2, 3] -= 20.0
    res = run_depth(low, K)
    assert not res.ok and any("Heights do not hold" in w for w in res.warnings)


def test_another_raised_object_is_reported():
    """The plate wins by area; a box of 300 x 200 mm next to it is named in a warning."""
    box = np.array([[1150, 200], [1350, 200], [1350, 500], [1150, 500]], float)
    shots = scene(poses=[CameraPose(750, 400, 1300)])
    other = render_depth(K, CameraPose(750, 400, 1300), SIZE, box, top_mm=60, thickness_mm=60)
    d = shots["pose_00"].depth_mm
    d[:] = np.where((other > 0) & (other < d), other, d)
    res = run_depth(shots, K)
    assert res.ok and res.debug["top_mm"] == pytest.approx(TOP, abs=0.5)
    assert any("Besides the plate, about 6 dm2" in w for w in res.warnings)
    assert not any("Besides" in w for w in run_depth(scene(D435), K).warnings)


def test_bad_inputs_raise():
    with pytest.raises(ValueError, match="No depth shots"):
        run_depth({}, K)
    shots = scene(poses=POSES[:2])
    with pytest.raises(ValueError, match="tol_mm"):
        run_depth(shots, K, tol_mm=0)
    for bad in ({"max_range_mm": 0}, {"max_disagree": 0}, {"max_disagree": 1.5}):
        with pytest.raises(ValueError, match="max_range_mm must be > 0"):
            run_depth(shots, K, **bad)
    shots["pose_01"].depth_mm = shots["pose_01"].depth_mm[:100]
    with pytest.raises(ValueError, match="differ in size"):
        run_depth(shots, K)


# --------------------------------------------------------------------- real camera side
def test_merge_depth_takes_the_median_of_the_frames_with_data():
    from plate2dxf.capture.realsense import merge_depth

    frames = [np.array([[500, 0, 700, 0]], np.uint16), np.array([[504, 0, 0, 0]], np.uint16),
              np.array([[900, 0, 702, 30]], np.uint16), np.array([[502, 0, 0, 0]], np.uint16),
              np.array([[501, 0, 704, 0]], np.uint16)]
    out = merge_depth(frames)
    assert out.dtype == np.uint16
    assert out.tolist() == [[502, 0, 702, 0]]   # outlier dropped; data in 3 of 5; 0 and 1 of 5
    assert merge_depth(frames[:1]).tolist() == [[500, 0, 700, 0]]
