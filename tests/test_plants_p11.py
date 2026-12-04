import numpy as np

from yabitsu.plants_std_clearance import ClearanceSurface


def test_sloped_road_checks_clearance_only_where_the_leaf_overlaps():
    pavement = ClearanceSurface(np.array([[[0., 0., 0.], [2., 0., 1.], [0., 2., 0.]]]))
    triangles = np.array([
        [[-1., .25, 3.7], [1., .25, 6.5], [1., .9, 6.5]],
        [[-1., .25, 4.3], [1., .25, 4.3], [1., .9, 6.5]],
        [[-1., .25, 3.7], [1., .25, 4.9], [1., .25, 7.]],
        [[0., .25, 4.501], [1., .25, 5.001], [1., .9, 5.001]],
    ])
    assert pavement.conflicts(triangles, 4.5).tolist() == [1, 2]


def test_checks_triangle_crossing_road_without_vertices_inside():
    pavement = ClearanceSurface(np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]))
    triangles = np.array([[[-1., .25, 4.49], [2., .25, 4.49], [-1., .5, 4.49]]])
    assert pavement.conflicts(triangles, 4.5).tolist() == [0]


def test_keeps_complete_known_p06_source_span_counts():
    from scripts.plants_p11_build import ASSET, FORMAL, MODEL
    from yabitsu import kn5_patch
    from yabitsu.plants_std_minoge import approved_models
    from yabitsu.plants_std_p11 import P06, targets

    with kn5_patch.open_flat(FORMAL / MODEL) as original:
        picked = targets(original)
        assert "m04_approved_086" in picked["m03"]
        assert "m04_approved_082" in picked["m03"]
        assert "m08_central_notice_hedge_m02_concrete" not in picked["m13"]
        for key, (entry, (plant,)) in approved_models(ASSET, P06).items():
            assert len(plant.faces) == entry["triangles"]
            assert sum(span["end"] - span["first"] for span in entry["source_face_spans"]) == entry["before_triangles"]
            assert all(span["node"] in picked["m03"] for span in entry["source_face_spans"]), key


def test_packaged_course_retains_only_hidden_target_nodes():
    import pytest

    from scripts.plants_p11_build import FINAL, FORMAL, MODEL
    from yabitsu import kn5_patch
    from yabitsu.plants_std_p11 import P06, targets

    produced = FINAL / "yabitsu" / MODEL
    if not produced.is_file():
        pytest.skip("試し版を書き出したあとに検証します")
    with kn5_patch.open_flat(FORMAL / MODEL) as old, kn5_patch.open_flat(produced) as trial:
        target = {n for group in targets(old).values() for n in group}
        for name, old_node in old.nodes.items():
            if name not in target:
                assert trial.raw(trial.nodes[name]) == old.raw(old_node)
            elif name in trial.nodes:
                assert name.startswith("1WALL_")
                new_node = trial.nodes[name]
                assert not trial.data[new_node.end - 1]
                for a, b in zip(old_node.mesh(old.data), new_node.mesh(trial.data), strict=True):
                    np.testing.assert_array_equal(a, b)
        for p06 in P06:
            assert any(n.startswith(f"plants_{p06}_") for n in trial.nodes)
        assert sum(n.index_count for n in trial.nodes.values()) <= 1.15 * sum(
            n.index_count for n in old.nodes.values())


def test_clearance_on_individual_mesh_matches_a_batch_even_for_thin_road_surfaces():
    surface = ClearanceSurface(np.array([[[0., 0., 0.], [1., 0., 0.], [1., .0001, 0.]]]))
    low = [[.7, -.1, 2.], [.7, .1, 2.], [.7, .1, 3.]]
    far = [[3., 1., 6.], [3., 2., 6.], [3., 2., 7.]]
    assert surface.conflicts(np.array([low]), 4.5).tolist() == [0]
    assert surface.conflicts(np.array([far, low]), 4.5).tolist() == [1]
