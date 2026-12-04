import numpy as np
import shapely
import pytest

from yabitsu import kn5, kn5_patch
from yabitsu.plants_std_geometry import blade_roots, fit, projection_hits
from yabitsu.plants_std_kn5_patch import patch_with_tables, texture_record


def test_radial_grass_blocks_recover_centres_when_stems_are_missing():
    angles = np.array([0.2, 2.4, 3.1, .5, 2., 4.2])
    directions = np.c_[np.cos(angles), np.sin(angles)]
    origin = np.repeat([[5., 10.], [5.2, 10.1]], 3, axis=0)
    base = origin + .08 * directions
    vertices = np.zeros((6, 5, 3))
    vertices[:, :2, :2] = base[:, None]
    vertices[:, 4, :2] = base + .5 * directions
    blocks = list(blade_roots(vertices))
    assert [(i, j) for i, j, _ in blocks] == [(0, 3), (3, 6)]
    np.testing.assert_allclose([root for _, _, root in blocks], origin[::3], atol=1e-6)


def test_fit_keeps_top_height_and_root_after_rotation():
    verts = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 3.], [-1., 1., 3.]])
    normal = np.tile([0., 0., 1.], (4, 1))
    xyz, n = fit(verts, normal, np.zeros(3), np.array([100., 200., 300.]),
                 np.array([2., 3.]), 6., .4)
    assert xyz[:, 2].max() == 306.
    np.testing.assert_allclose(np.ptp(xyz, axis=0), [2., 3., 6.])
    np.testing.assert_allclose(n, normal)


def test_clearance_catches_crossing_without_inside_vertices_and_vertical_cards():
    road = shapely.box(-.1, -.1, .1, .1)
    crossing = [[-1, 0, 3], [1, 0, 3], [-1, 1, 3]]
    vertical = [[-1, 0, 1], [1, 0, 1], [1, 0, 3]]
    outside = [[1, 1, 0], [2, 1, 0], [1, 2, 0]]
    assert projection_hits(np.array([crossing, vertical, outside]), road).tolist() == [True, True, False]


def test_append_tables_keeps_original_collision_vertices_and_untouched_bytes(tmp_path):
    root = kn5._Out()
    root.raw(b"sc6969")
    root.pack("iii", 5, 0, 0)
    root.pack("i", kn5.NODE_BASE)
    root.string("fixture")
    root.pack("i?", 2, True)
    root.pack("16f", *np.eye(4).ravel())
    pos = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
    n = pos.copy()
    for name in ("1WALL_plant", "keep"):
        kn5._write_mesh(root, name, pos, n, pos[:, :2], n, np.array([[0, 1, 2]]), 0, True)
    source, dest = (tmp_path / name for name in ("before.kn5", "after.kn5"))
    source.write_bytes(root.b.getvalue())
    with kn5_patch.open_flat(source) as flat:
        old = flat.nodes["1WALL_plant"]
        _, faces = old.mesh(flat.data)
        invisible = kn5_patch.invisible_mesh(flat, old, faces, old.name)
        patch_with_tables(flat, dest, {old.name: invisible}, {}, [texture_record("plants_fixture.dds", b"test")], [])
        with kn5_patch.open_flat(dest) as actual:
            assert actual.textures == ["plants_fixture.dds"]
            assert actual.raw(actual.nodes["keep"]) == flat.raw(flat.nodes["keep"])
            np.testing.assert_array_equal(actual.nodes[old.name].mesh(actual.data)[0], old.mesh(flat.data)[0])
            assert not actual.data[actual.nodes[old.name].end - 1]


def test_target_name_and_material_guard():
    from types import SimpleNamespace
    from yabitsu.plants_std_minoge import targets

    names = ["m04_approved_224", "m04_approved_225", "m07_plaza_hedge", "m07_plaza_picket",
             "1ROAD_m07_nio_lane_00", "m07_nio_verge_shrubs_0", "1GRASS_m08_h08_garden_0",
             "m08_h08_garden_tree_1_back", "m12_north_corner_m07_plaza_tree_twig",
             "hk_m12_board_m12_board_housing"]
    flat = SimpleNamespace(nodes={name: SimpleNamespace(name=name, sphere=(0, 0, 0, 1), material=i)
                                  for i, name in enumerate(names)},
                           diffuse_textures=["m04_img_12.dds", "m04_material_082.dds", *["other.dds"] * 8])
    expected = {"m03": [names[0]], "m10": [names[2]], "m11": [names[5]],
                "m12": [names[7]], "m19": [names[8]]}
    assert {k: v for k, v in targets(flat).items() if v} == expected


def test_catalog_uses_all_approved_faces_without_taking_other_groups():
    from yabitsu import config
    from yabitsu.plants_std_minoge import IDS, approved_models

    asset = config.PROJECT_ROOT / "assets/landmarks/plants_std"
    if not (asset / "export/models.json").is_file():
        pytest.skip("承認済みの蓑毛素材がありません")
    models = approved_models(asset)
    assert set(models) == set(IDS)
    for key, (entry, plants) in models.items():
        with np.load(asset / "export" / entry["npz"]) as npz:
            assert sum(len(p.faces) for p in plants) == len(npz["faces"]), key
        for p in plants:
            assert np.isfinite(p.xyz).all() and np.isfinite(p.normals).all(), key
            assert all(t.is_file() for t in set(p.textures)), key


def test_trial_does_not_edit_protected_nodes_or_incomplete_shrubs():
    from scripts.plants_p10_build import FINAL, FORMAL, MODEL
    from yabitsu.plants_std_minoge import targets

    path = FINAL / "yabitsu" / MODEL
    if not path.is_file():
        pytest.skip("蓑毛の試し版がありません")
    with kn5_patch.open_flat(FORMAL / MODEL) as before, kn5_patch.open_flat(path) as after:
        old, new = before.inventory(), after.inventory()
        allowed = {name for names in targets(before).values() for name in names}
        unaffected = old.keys() - allowed
        assert all(new.get(name) == old[name] for name in unaffected)
        # The M04 garden atlas includes mesh batches for grass and for
        # a separate, partially obstructed line of clipped shrubs.
        for name in ("m04_approved_224", "m04_approved_235", "m04_approved_235_back"):
            assert new[name] == old[name]
        assert sum(n.index_count for n in after.nodes.values()) <= 1.15 * sum(
            n.index_count for n in before.nodes.values())
