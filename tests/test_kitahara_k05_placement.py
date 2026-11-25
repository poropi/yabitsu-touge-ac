import numpy as np
from shapely.geometry import box

from yabitsu.kitahara_k05_placement import low_projections, signed_clearance


def test_clearance_changes_sign_across_road_edge():
    assert np.allclose(signed_clearance(box(0, 0, 2, 2), [[1, 1], [3, 1], [2, 1]]), [-1, 1, 0])


def test_road_clearance_crops_overhead_arm_but_keeps_low_pole():
    triangle = np.array([[0, 0, 0], [0, 0, 6], [6, 0, 6]])
    shape, = low_projections(triangle[None, :, :], np.array([0.]), low=.08, high=4.7)
    assert shape.bounds[0] == 0
    assert 4.69 < shape.bounds[2] < 4.71
