import numpy as np
from yabitsu.minoge_m06_audit import surface_stats, terrain_kind


def plane(x0, x1, height):
    vertices = np.array([[x, y, height(x, y)] for x, y in
                         [(x0, 0.), (x1, 0.), (x1, 1.), (x0, 1.)]])
    return vertices[[[0, 1, 2], [0, 2, 3]]]


def test_yard_uses_triangle_gradient_in_both_directions():
    result = surface_stats(plane(0., 1., lambda x, y: .08*x + .08*y))
    np.testing.assert_allclose(result["maximum_grade"], np.hypot(.08, .08))
    assert result["area_above_ten_percent_m2"] == 1.


def test_level_triangles_with_a_step_fail_half_meter_test():
    triangles = np.concatenate([plane(0., 1., lambda x, y: 0.),
                                plane(1., 2., lambda x, y: .12)])
    result = surface_stats(triangles)
    assert result["maximum_grade"] == 0.
    assert result["maximum_difference_0p5m"] == .12


def test_trees_hidden_barriers_and_seats_do_not_count_as_soil():
    for name in ("1WALL_m05_south_access_limit", "hk_m04_copse_001", "1GRASS_m04_seat_H20_top_0"):
        assert terrain_kind(name) is None
    assert terrain_kind("1ROAD_s1_gutterL_023") == "gutter"
    assert terrain_kind("1ROAD_m06_yard_00") == "yard"


def test_outside_steep_foundation_cannot_be_fixed_by_a_vertical_shift():
    from shapely.geometry import box
    from yabitsu.minoge_m06_audit import outside_height_constraint

    boundary = box(-2., -2., 0., 2.)
    sites = np.array([[-1., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    result = outside_height_constraint(sites, lambda xy: .5*xy[:, 0], boundary)
    assert result["outside_points"] == result["finite_points"] == 2
    np.testing.assert_allclose(result["impossible_by_m"], .35)


def test_a_shared_vertex_step_is_detected_without_a_slope():
    mesh = np.concatenate([plane(0., 1., lambda x, y: 0.),
                           plane(1., 2., lambda x, y: .09)])
    result = surface_stats(mesh)
    np.testing.assert_allclose(result["worst_common_vertex_height_jump_m"], .09)


def test_outside_face_comparison_counts_identical_duplicate_faces():
    from yabitsu.minoge_m06_boundary import difference

    left = np.array([b"A", b"A", b"B"], dtype="V1")
    right = np.array([b"A", b"B", b"C"], dtype="V1")
    assert difference([left], [right]) == (1, 1)


def test_soil_above_a_building_floor_counts_only_the_overlapping_area():
    from yabitsu.minoge_m06_audit import terrain_above

    mesh = plane(0., 1., lambda x, y: x)
    np.testing.assert_allclose(terrain_above(mesh, .6).area, .4)


def test_survey_photo_occluded_by_a_vertical_wall_is_marked_reference_only(tmp_path):
    from yabitsu.minoge_m06_slopes import PhotoViews

    wall = np.array([[[-1., 2., 0.], [1., 2., 0.], [0., 2., 2.5]]])
    pos = np.array([0., 0., 1.])
    photo = (tmp_path/"reference.jpg", pos, np.array([0., 1., 0.]), 90.)
    views = PhotoViews([photo], wall)
    assert "遮蔽（周辺の参考写真）" in views.choose(np.array([0., 4., 1.]))[-1]
    assert "遮蔽なし" in views.choose(np.array([0., 1., 1.]))[-1]


def test_contact_publication_keeps_layout_fields_and_uses_kn5_measurements(tmp_path):
    import csv
    from yabitsu.minoge_m06_audit import publish_contacts

    inputs = []
    actual = []
    for i in range(153):
        inputs.append({"id": str(i), "maximum_float_m": .01, "maximum_embedding_m": .02,
                       "contact_points": 4, "missing_ground": 0, "road_collision": False})
        actual.append({"id": str(i), "maximum_float_m": .25, "maximum_embedding_m": .12,
                       "support_points": 10, "missing_floor": 2})
    with (tmp_path/"m06_contact_layout.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,inputs[0])
        writer.writeheader()
        writer.writerows(inputs)
    publish_contacts(tmp_path,actual)
    with (tmp_path/"m06_contact.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 153
    assert rows[0]["road_collision"] == "False"
    assert rows[0]["maximum_float_m"] == "0.25"
    assert rows[0]["layout_maximum_float_m"] == "0.01"
    assert rows[0]["contact_points"] == "10"
    assert rows[0]["missing_ground"] == "2"
