import numpy as np
import pytest
from shapely.geometry import Polygon

from yabitsu.kominoge_split import calibrated_edge, road_height, taper
from yabitsu.kominoge_stage import clip_triangles


def test_edge_returns_exact_section_width_at_join():
    s = np.arange(0., 30.)
    measured = np.array([[5., 2.], [15., 2.], [23., 2.]])
    result = calibrated_edge(s, measured, np.full(len(s), 3.5), (0, 29))
    assert result[0] == result[-1] == 3.5
    assert result[15] == 2.
    assert np.all(np.diff(result[:16]) <= 0.)
    assert np.all(np.diff(result[16:]) >= 0.)


def test_road_height_interpolates_grade_and_crossfall():
    assert road_height(10.25, 2., .04, .01) == pytest.approx(10.31)
    assert road_height(10.25, -2., -.04, .01) == pytest.approx(10.31)
    assert taper(np.array([0, .5, 1])).tolist() == [0, .5, 1]


def test_clipping_preserves_unaffected_triangle_and_vertex_records():
    # Intersection bisects the first triangle. The second is beyond the edit polygon.
    xy = np.array([[0, 0], [4, 0], [0, 4], [5, 0], [6, 0], [5, 1]], dtype="f4")
    vertices = np.zeros((len(xy), 11), dtype="f4")
    vertices[:, 0], vertices[:, 2] = xy[:, 0], -xy[:, 1]
    vertices[:, 1] = 2 * xy[:, 0] + 3 * xy[:, 1]
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype="u2")
    cut = Polygon([(-1, -1), (2, -1), (2, 6), (-1, 6)])
    updated, remaining, report = clip_triangles(vertices, faces, cut)
    assert updated[:len(vertices)].tobytes() == vertices.tobytes()
    assert remaining[0].tobytes() == faces[1].tobytes()
    assert report["untouched_triangles"] == 1
    assert report["clipped_triangles"] == 1
    assert updated[-1, 1] == pytest.approx(2 * updated[-1, 0] - 3 * updated[-1, 2])
