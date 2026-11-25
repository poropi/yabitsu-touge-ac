import numpy as np
import pytest

from yabitsu.kitahara_k02_infra import bridge_vertices, feet, retaining_profile


class StraightRoad:
    def at(self, s, lateral=0.):
        return np.c_[np.atleast_1d(s), np.broadcast_to(lateral, np.shape(np.atleast_1d(s)))]

    def coordinates(self, points):
        return np.asarray(points).T

    def edges(self, s, side):
        return self.at(s, np.asarray(side) * 3.5)

    def width(self, s, side):
        return np.full_like(s, 3.5, dtype=float)

    def z(self, points):
        return np.asarray(points)[:, 0] / 100


def test_relocating_a_bridge_preserves_local_height_and_reanchors_both_sides():
    spec = {"old_s_m": [10., 70.], "s_m": [11., 68.],
            "existing_rail_target_offset_m": [-4.98, 3.98]}
    world = np.array([[10., -4.1, .1], [70., -4.1, 1.7], [70., 4.1, 1.7]])
    transformed, turn = bridge_vertices(StraightRoad(), spec, world, kind="rail", raise_right=.125)
    np.testing.assert_allclose(transformed, [[11., -4.98, .235], [68., -4.98, 1.805], [68., 3.98, 1.68]])
    np.testing.assert_allclose(turn, 0.)


def test_wall_profile_matches_roadside_gutter_and_setback():
    row = {"side": -1, "edge_extra_m": 1.5, "floor_delta_m": .125, "batter": .35,
           "profile_s_height_m": [[10., .1], [20., 2.1]]}
    toe, top = retaining_profile(StraightRoad(), row, np.array([10., 15., 20.]))
    np.testing.assert_allclose(toe, [[10., -5., .225], [15., -5., .275], [20., -5., .325]])
    np.testing.assert_allclose(top, [[10., -5.035, .325], [15., -5.385, 1.375], [20., -5.735, 2.425]])


def test_feet_use_ground_ring_and_reject_an_unbounded_station():
    def ground(x, y):
        return 300. + .1 * x

    base, report = feet(np.array([[0., 0.], [1., 0.]]), .15, ground)
    np.testing.assert_allclose(base[:, 2], [299.965, 300.065])
    assert report["contact_count"] == 2
    assert report["maximum_burial_m"] == pytest.approx(.05)
    with pytest.raises(ValueError, match="接地の高さ"):
        feet(np.array([[0., 0.]]), .15, lambda x, y: np.full_like(x, np.nan))


def test_cable_trim_retains_both_faces_before_scope():
    from yabitsu import kn5_patch
    from yabitsu.kitahara_k02_infra import CABLE_JOIN_M, _keep_cabling
    from yabitsu.kitahara_k02_scene import FORMAL, Layout

    path = FORMAL / "yabitsu_mountain_dress.kn5"
    if not path.is_file():
        import pytest
        pytest.skip("Mac 基準コースが必要")
    layout = Layout()
    with kn5_patch.open_flat(path) as source:
        name = "mt_wires_044"
        node = source.nodes[name]
        vertices, faces = node.mesh(source.data)
        xyz = kn5_patch.world_vertices(vertices)
        stations, _ = layout.coordinates(xyz[:, :2])
        edits = {}
        _keep_cabling(source, edits, layout, name)
        offset = node.indices_at - node.start
        size = int.from_bytes(edits[name][offset - 4:offset], "little")
        retained = np.frombuffer(edits[name], "<u2", size, offset).reshape(-1, 3)
        same_as_source = faces[(stations[faces] <= CABLE_JOIN_M).all(1)]
        assert np.array_equal(retained, same_as_source)
        assert np.count_nonzero((stations[faces] < 29503).all(1)) > 100
        assert len(retained) < len(faces)
