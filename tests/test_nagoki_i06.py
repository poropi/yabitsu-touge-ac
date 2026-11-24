from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from yabitsu import ailine, nagoki_i06, nagoki_i06_checks as checks, nagoki_start
from yabitsu.nagoki_surface import surface
from tests.test_meshgen import _straight


def ramp(a, b, lift=0.):
    p = np.array([[a, -2., .06 * a + lift], [b, -2., .06 * b + lift],
                  [b, 2., .06 * b + lift], [a, 2., .06 * a + lift]])
    return p[[[0, 1, 2], [0, 2, 3]]]


def test_continuous_grade_keeps_raw_delta_but_passes_step_limit():
    path = LineString([(0., 0.), (10., 0.)])
    profile = checks.drive_profile(path, surface([ramp(0, 4.27), ramp(4.27, 10)]))
    assert profile["adjacent_delta_m"] == pytest.approx(.006)
    assert profile["step_m"] < 1e-6
    assert profile["roughness_4m_m"] < 1e-6
    assert profile["hole_length_m"] == 0


def test_ten_metre_wave_exceeds_road_acceleration_limit():
    distance = np.arange(0., 100.1, checks.PITCH)
    heights = 100. + .04 * distance + .015 * np.sin(2 * np.pi * distance / 10)
    assert checks.vertical_acceleration(heights, 60).max() > 1.
    assert checks.vertical_acceleration(100. + .04 * distance, 60).max() < 1e-7


def test_twenty_five_metre_wave_exceeds_design_error_limit():
    distance = np.arange(0., 150.1, checks.PITCH)
    error = .015 * np.sin(2 * np.pi * distance / 25)
    assert abs(checks.design_wave(error)[300:-300]).max() > .005


def test_grading_influence_fades_from_the_drivable_polygon():
    region = box(-48, -5, 22, 5)
    xy = np.array([[-48., 0.], [22., 0.], [37., 0.], [52., 0.], [-78., 0.], [0., 35.]])
    np.testing.assert_allclose(nagoki_i06.grade_weight(region, xy), [1., 1., .5, 0., 0., 0.])


def test_step_and_hole_between_tenth_metre_samples_are_distinguished():
    path = LineString([(0., 0.), (10., 0.)])
    step = checks.drive_profile(path, surface([ramp(0, 4.27), ramp(4.27, 10, .015)]))
    assert step["step_m"] == pytest.approx(.015)
    assert step["hole_length_m"] == 0
    gap = checks.drive_profile(path, surface([ramp(0, 4.24), ramp(4.27, 10)]))
    assert gap["missing_samples"] == 0
    assert gap["hole_length_m"] == pytest.approx(.03)


def test_collision_check_finds_vertical_wall_and_ignores_overhead_fixture():
    road = surface([ramp(0, 10)])
    body = box(2, -1.1, 8, 1.1)
    wall = np.array([[[5., -2., .3], [5., 2., .3], [5., 0., 1.]]])
    overhead = wall + [0, 0, 4.]
    outside = wall + [5., 0, 0]
    assert checks.obstructing_walls(np.concatenate([wall, overhead, outside]), body, road) == 1


def test_cut_surface_splits_vertical_curb_at_driveway_edges():
    curb = np.array([[[0., 0., 0., 0.], [10., 0., 0., 10.], [10., 0., .15, 10.]]])
    remaining = nagoki_start.cut_surface(curb, box(3., -1., 7., 1.))
    ends = (remaining[..., 0].min(1) >= 7. - 1e-8) | (remaining[..., 0].max(1) <= 3. + 1e-8)
    assert ends.all() and len(remaining) > 1
    assert abs(remaining[..., 0] - remaining[..., 3]).max() < 1e-8
    assert remaining[..., 0].min() == 0 and remaining[..., 0].max() == 10


def test_lane_profile_detects_sway_gap_and_two_bands():
    axis = LineString([(0., 0.), (10., 0.)])
    paint = unary_union([box(0., .19, 4., .29), box(5., .19, 10., .29), box(6., -.35, 8., -.25)])
    result = checks.line_profile(axis, paint, .1, 9.9)
    assert result["worst_offset_m"] == pytest.approx(.30)
    assert result["max_gap_m"] > .8
    assert result["double_samples"] >= 9


def test_surface_clearance_uses_the_upper_support_and_exposes_missing_floor():
    low = ramp(0., 5.)
    top = ramp(0., 5., .05)
    render = ramp(0., 5., .058)
    result = checks.surface_clearance(render, surface([low, top]))
    assert result["min_m"] == pytest.approx(.008)
    assert result["max_m"] == pytest.approx(.008)
    assert checks.surface_clearance(render, surface([ramp(0., 1.)]))["unsupported"] > 0


def test_ai_regrading_preserves_search_grid_and_xy(tmp_path):
    path = tmp_path / "fast_lane.ai"
    sec = _straight()
    ailine.write_fast_lane(path, sec, 1)
    before = path.read_bytes()
    original = ailine.read_fast_lane(path)
    region = box(-1., -2., 3.5, 2.)
    grade = SimpleNamespace(model=SimpleNamespace(region=region))
    road = surface([ramp(-1., 4., 100.)])
    after = nagoki_i06.regrade_ai(before, grade, road)
    tail = 20 + len(sec.s) * (ailine.POINT.itemsize + 72)
    assert before[tail:] == after[tail:]
    path.write_bytes(after)
    measured = ailine.read_fast_lane(path)
    np.testing.assert_array_equal(measured["pos"][:, [0, 2]], original["pos"][:, [0, 2]])
    np.testing.assert_array_equal(measured["pos"][4:, 1], original["pos"][4:, 1])
    assert measured["pos"][2, 1] == pytest.approx(100.12)
    assert measured["extra"]["forward"][1, 1] > 0


def test_fit_arrows_preserves_shape_and_leaves_clear_arrows_unchanged():
    placed = np.array([[[2., .01, 0.], [4., .50, 0.], [4., .10, 0.]],
                       [[7., 1.10, 0.], [9., 1.50, 0.], [9., 1.10, 0.]]])
    axis = LineString([(0., 0.), (10., 0.)])
    separator = box(0., -.10, 10., .10)
    moved = nagoki_i06.fit_arrows(placed, separator, box(0., -3., 10., 3.), [axis])
    np.testing.assert_array_equal(placed[1], moved[1])
    np.testing.assert_allclose(np.diff(placed[0], axis=0), np.diff(moved[0], axis=0))
    assert nagoki_start.footprint(moved).disjoint(separator)
