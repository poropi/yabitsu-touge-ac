import numpy as np
import shapely
from shapely.geometry import box

from yabitsu import kn5_patch
from yabitsu.forest_light import CATALOG, load_assets
from yabitsu.kitahara_k02_plants import (
    _inside_triangles, forest_probability, lake_windows, prune_legacy, stock_trees,
)
from yabitsu.minoge_m02_ground import FORMAL


def test_plant_transition_increases_to_full_replacement_at_site():
    station = np.array([29420, 29443, 29458, 29473, 29488, 29503])
    probability = forest_probability(station, np.full(len(station), 9.))
    assert np.array_equal(probability[[0, 1, -1]], [0., 0., 1.])
    assert np.all(np.diff(probability[1:]) > 0.)
    assert forest_probability(np.array([29630, 29630]), np.array([4., 100.])).tolist() == [1., 0.]


def test_lake_windows_follow_the_photos_and_exclude_the_next_headland():
    first, second = lake_windows()
    for polygon, clear, tree in (
        (first, (1320., 9783.), (1314., 9823.)),
        (second, (1237., 9920.), (1244., 9895.)),
    ):
        assert shapely.contains_xy(polygon, *clear)
        assert not shapely.contains_xy(polygon, *tree)


def test_stock_near_batches_preserve_complete_index_runs():
    models, _ = load_assets(CATALOG)
    expected = ["near_sugi_b", "near_broadleaf_a", "near_hinoki_a"]
    vertices, faces, offset = [], [], 0
    for i, name in enumerate(expected):
        model = models[name]
        block = np.zeros((len(model.verts), 11), dtype="<f4")
        block[:, :3] = model.verts[:, [0, 2, 1]] * [1, 1, -1]
        block[:, 0] += 20 * i
        block[:, 6:8] = model.uvs
        vertices.append(block)
        faces.append(model.faces + offset)
        offset += len(block)
    roots, owners, names = stock_trees(np.concatenate(vertices), np.concatenate(faces), models, "near")
    assert names == ["near_sugi", "near_broadleaf", "near_hinoki"]
    assert np.allclose(roots[:, :2], [[0., 0.], [20., 0.], [40., 0.]], atol=.03)
    assert np.bincount(owners).tolist() == [244, 240, 244]


def test_boundary_tree_is_kept_whole_in_legacy_kn5():
    path = FORMAL / "yabitsu_s5.kn5"
    with kn5_patch.open_flat(path) as flat:
        node = flat.nodes["TREES_s1_239"]
        vertices, faces = node.mesh(flat.data)
        center = kn5_patch.world_vertices(vertices[:8]).mean(0)
        x, y = center[:2]
        choose = lambda centers: np.linalg.norm(centers[:, :2] - center[:2], axis=1) < .01
        assert prune_legacy(flat, node, box(x - .2, y - .2, x + .2, y + .2), choose)[1]["removed"] == 0
        edit, stats = prune_legacy(flat, node, box(x - 8, y - 8, x + 8, y + 8), choose)
        assert stats["removed"] == 4
        assert stats["retained"] == len(faces) - 4
        assert edit


def test_triangle_footprints_preserve_an_outside_cutout_and_vertical_faces():
    scope = box(-2, -2, 2, 2).difference(box(-.5, -.5, .5, .5))
    triangles = np.array([
        [[-1.5, -1.], [1.5, -1.], [0., 1.5]],
        [[1., 1.], [1., 1.], [1.5, 1.]],
        [[-1., 0.], [-1., 0.], [1., 0.]],
    ])
    assert _inside_triangles(scope, triangles).tolist() == [False, True, False]
