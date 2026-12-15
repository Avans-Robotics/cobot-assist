"""Coverage path planner (cobot/coverage.py): edge passes, zigzag sections, links, lifts,
smoothness, sanding map."""

import numpy as np
import pytest

from plate2dxf.cobot import coverage
from plate2dxf.cobot.coverage import SandParams, plan_coverage, sanding_map
from plate2dxf.testing.plates import EXAMPLES, PLATES, box, circle

P = SandParams(min_hole_mm=50)


def _max_turn_deg(pts) -> float:
    d = np.diff(pts, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-6]
    a = np.arctan2(d[:, 1], d[:, 0])
    return float(np.degrees(np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi)).max())


def test_rectangle_is_an_edge_pass_and_one_smooth_zigzag_across_the_track():
    o, h = PLATES["rect"]
    plan = plan_coverage(o, h, P)
    assert (plan.n_edges, plan.n_sections, plan.n_lifts, plan.angle_deg) == (1, 1, 0, 90.0)
    assert sorted(s.kind for s in plan.segments) == ["edge", "link", "sand"]
    for s in plan.segments:
        if s.kind != "link":
            assert _max_turn_deg(s.pts) < 20    # rounded corners: no stop for the arm
    edge = next(s for s in plan.segments if s.kind == "edge")
    # a closed loop: it ends where it started, up to the halves of the blend at the joint
    assert np.linalg.norm(edge.pts[0] - edge.pts[-1]) < P.step_mm / 2
    m = sanding_map(plan, o, h, P)
    assert m.coverage > 0.999 and m.uniform > 0.93


def test_the_edge_pass_lifts_the_edges_to_the_middle():
    o, h = PLATES["rect"]
    with_edge = sanding_map(plan_coverage(o, h, P), o, h, P)
    mat = with_edge.material.astype(np.uint8)
    strip = mat.astype(bool) & (coverage.cv2.distanceTransform(mat, coverage.cv2.DIST_L2, 5)
                                * with_edge.grid.res < 60)  # the outer 60 mm
    assert strip.sum() > 1000 and np.median(with_edge.amount[strip]) > 0.85


def test_u_plate_is_one_section_with_rows_across():
    o, h = PLATES["u"]
    plan = plan_coverage(o, h, P)
    assert (plan.n_sections, plan.n_lifts) == (1, 0)
    assert abs(plan.angle_deg - 90) < 1


def test_turns_follow_a_slanted_edge_inside_the_free_area():
    o, h = EXAMPLES["5_round_cutout_slanted_edge"]
    plan = plan_coverage(o, h, P)
    assert plan.n_sections == 1
    g, free = coverage._free(o, h, P, 1.0)
    loose = coverage.cv2.dilate(free, np.ones((2 * coverage.TOL_PX + 1,) * 2, np.uint8))
    assert all(g.inside(loose, s.pts) for s in plan.segments)


def test_big_hole_gives_sections_joined_on_the_plate():
    o, h = box(0, 0, 1000, 600), [circle(500, 300, 220), circle(850, 150, 30)]
    plan = plan_coverage(o, h, P)
    assert plan.n_sections > 1 and plan.n_lifts == 0
    assert plan.n_edges == 2                                # outline and the big hole only
    kinds = [s.kind for s in plan.segments]
    assert kinds[0] in ("sand", "edge")
    assert kinds.count("link") == plan.n_sections + plan.n_edges - 1
    # a link starts where the section before it ended and ends where the next one starts
    for a, link, b in zip(plan.segments[::2], plan.segments[1::2], plan.segments[2::2],
                           strict=False):
        assert np.allclose(link.pts[0], a.pts[-1]) and np.allclose(link.pts[-1], b.pts[0])


def test_narrow_neck_needs_a_lift():
    o, h = EXAMPLES["7_dumbbell_narrow_neck"]
    plan = plan_coverage(o, h, P)
    assert (plan.n_edges, plan.n_sections, plan.n_lifts) == (2, 2, 1)


def test_exact_order_is_never_worse_than_greedy(monkeypatch):
    o, h = EXAMPLES["2_rect_big_and_small_holes"]
    g, free, ok, secs, loops = coverage._pieces(o, h, P, 1.0, 90.0)
    links = coverage._Links(free, g, ok)
    exact, order = coverage._order(loops + secs, links)
    assert sorted(i for i, _ in order) == list(range(len(loops + secs)))
    monkeypatch.setattr(coverage, "EXACT_ORDER_MAX", 0)
    greedy, _ = coverage._order(loops + secs, links)
    assert exact <= greedy + 1e-6


def test_overhang_raises_the_pressure_at_the_edge():
    o = box(0, 0, 600, 600)
    plan = plan_coverage(o, [], P)
    m = sanding_map(plan, o, [], P)
    assert m.coverage > 0.999
    # a lone straight pass along an edge sands the edge strip more than its own middle line
    edge = plan_coverage(o, [], SandParams(step_mm=600), angles_deg=[90])
    em = sanding_map(edge, o, [], SandParams(step_mm=600))
    assert em.amount[em.material].max() > 1.2


def test_bad_input_raises():
    with pytest.raises(ValueError):
        plan_coverage([[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        plan_coverage(box(0, 0, 100, 100), res_mm=2)


def test_waypoints_for_the_robot():
    o, h = EXAMPLES["7_dumbbell_narrow_neck"]
    plan = plan_coverage(o, h, P)
    wp = plan.waypoints
    codes = wp[:, 3].astype(int)
    assert codes[0] == coverage.MOVE_LAND and (codes == coverage.MOVE_LAND).sum() == 2  # 1 lift
    assert set(codes) <= {coverage.MOVE_LAND, coverage.MOVE_SAND, coverage.MOVE_LINK}
    seg = np.linalg.norm(np.diff(wp[:, :2], axis=0), axis=1)
    assert seg.min() >= coverage.MIN_MOVE_MM
    # blends: never past BLEND_SHARE of either neighbouring move, 0 at the ends of a pad-down
    # stretch (land, lift) and > 0 everywhere else (no stop)
    r = wp[:, 2]
    assert (r[1:] <= coverage.BLEND_SHARE * seg + 1e-9).all()
    assert (r[:-1] <= coverage.BLEND_SHARE * seg + 1e-9).all()
    ends = np.r_[np.flatnonzero(codes == coverage.MOVE_LAND), np.flatnonzero(codes == 0)[1:] - 1,
                 len(wp) - 1]
    assert (r[ends] == 0).all()
    inner = np.setdiff1d(np.arange(len(wp)), ends)
    assert (r[inner] > 0).all()


def test_passes_go_forward_then_backward_without_a_join():
    wp = np.array([[0, 0, 0, 0], [100, 0, 20, 1], [100, 50, 20, 1], [0, 50, 0, 1],   # piece
                   [300, 0, 0, 0], [400, 0, 0, 2]], float)                            # lift
    one = coverage.passes_waypoints(wp, 1)
    assert np.array_equal(one, wp)
    three = coverage.passes_waypoints(wp, 3)
    assert len(three) == 3 * len(wp) - 2
    back = three[len(wp):2 * len(wp) - 1]
    assert np.array_equal(back[:, :3], wp[-2::-1, :3])          # the same points, backward
    # backward the lift-off and landing stay between the same two points
    assert list(back[:, 3]) == [2, 0, 1, 1, 1]
    assert np.array_equal(three[2 * len(wp) - 1:], wp[1:])      # pass 3 forward again
    assert len(coverage.passes_waypoints(wp, 0)) == 0


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_blend_is_one_the_robot_takes(name):
    """URSim 5.10: movep with a blend under 1 mm is a runtime error (the program stops with
    the Mirka on). Every inner waypoint of a pad-down stretch blends by MIN_BLEND_MM or more,
    and its legs are long enough for that."""
    outline, holes = EXAMPLES[name]
    wp = plan_coverage(outline, holes, SandParams(min_hole_mm=50)).waypoints
    starts = [*np.flatnonzero(wp[:, 3] == coverage.MOVE_LAND), len(wp)]
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        assert wp[a, 2] == 0 and wp[b - 1, 2] == 0
        assert (wp[a + 1:b - 1, 2] >= coverage.MIN_BLEND_MM).all()
        assert (np.linalg.norm(np.diff(wp[a:b, :2], axis=0), axis=1)
                >= coverage.MIN_SEG_MM - 1e-9).all()
