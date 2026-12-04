
import numpy as np
from scipy.spatial import cKDTree

from yabitsu.plants_std_p12_g1 import Tree
from yabitsu.plants_std_p13 import adjust_tree


def sample():
    root = np.array([5., 2., 10.])
    tree = Tree("near_sugi_a", root, np.eye(3), 1, 0., 0)
    route = np.array([[x, 0.] for x in range(11)])
    return tree, route, cKDTree(route)


def test_adjust_tree_reduces_width_first_and_keeps_height():
    tree, route, index = sample()
    result, method = adjust_tree(tree, lambda t: [] if t.transform[0, 0] <= .81 else ["road"],
                                 lambda xy: np.full(len(xy), 99.), route, index)
    assert method == "width"
    np.testing.assert_array_equal(result.root, tree.root)
    assert .55 <= result.transform[0, 0] <= .81
    assert result.transform[2, 2] == tree.transform[2, 2]


def test_adjust_tree_moves_outwards_on_terrain_then_tries_both_changes():
    tree, route, index = sample()
    for limit, expected in ((1., "shift"), (.75, "width_and_shift")):
        def conflicts(t):
            return [] if t.root[1] >= 3.2 and t.transform[0, 0] <= limit else ["road"]

        result, method = adjust_tree(tree, conflicts, lambda xy: 9. + xy[:, 1], route, index)
        assert method == expected
        assert np.linalg.norm(result.root[:2] - tree.root[:2]) <= 1.5
        assert result.root[2] == 9. + result.root[1]
        assert result.transform[2, 2] == tree.transform[2, 2]
        assert result.transform[0, 0] >= .55
