import numpy as np

from yabitsu.kitahara_k04_layout import fit_height, rigid_transform, obsolete_overlay


def test_alignment_moves_shape_without_scaling():
    points = np.array([[0., 0., 0.], [3., 0., 0.], [0., 2., 1.]])
    result = rigid_transform(points, [0, 0, 0], [1, 2, 3], np.pi / 2)
    np.testing.assert_allclose(result, [[1, 2, 3], [1, 5, 3], [-1, 2, 4]], atol=1e-8)


def test_contact_reports_incompatible_ground():
    target, err = fit_height([0., 0.], [301.1, 301.2])
    assert 301.10 <= target <= 301.15
    assert np.all((-.10 - 1e-9 <= err) & (err <= .05 + 1e-9))
    _, err = fit_height([0., 0.], [301.1, 301.5])
    assert np.any((err < -.1) | (err > .05))


def test_removal_leaves_driving_ground_and_plants():
    assert obsolete_overlay("1WALL_k02_right_between_bridges_back")
    assert obsolete_overlay("hk_k02_second_sidewalk_outer_bars_k02_bridge_steel")
    assert obsolete_overlay("k02_intersection_green_mesh_back")
    assert not obsolete_overlay("1ROAD_k02_right_walk_0")
    assert not obsolete_overlay("1GRASS_k02_wall_bank_3")
    assert not obsolete_overlay("k02_plants_11_k02_bark")
