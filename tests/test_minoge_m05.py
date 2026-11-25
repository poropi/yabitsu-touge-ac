from types import SimpleNamespace

import numpy as np
from shapely.geometry import box

from yabitsu import minoge_m04_placement as placement


def test_m05_bus_grade_limit():
    # The old apron allowed almost seven degrees of crossfall.
    surface = SimpleNamespace(finished=lambda points: 319 + .12 * points[:, 0])
    bus = SimpleNamespace(sites=lambda: np.array([
        [-1., -2., 0.], [1., -2., 0.], [-1., 2., 0.], [1., 2., 0.],
    ]))
    layout = SimpleNamespace(features={"bus_candidate": [[0., 0.]]}, spec={"bus_heading_deg": 272.})
    with np.testing.assert_raises_regex(ValueError, "バス.*勾配"):
        placement.fit_bus(bus, layout, surface, max_grade=.045)


def test_m05_yard_keeps_lane_edge_and_raises_interior():
    from yabitsu.minoge_m05_ground import YardSurface

    coords = np.array([[5., 0.], [5., 12.], [6., 6.], [14., 2.], [14., 10.]])
    yard = box(3.5, -3., 16., 16.)
    ground = SimpleNamespace(
        yard=yard, yard_z=lambda xy: 317 + .05 * xy[:, 1],
        verge=lambda xy: 318 + .05 * xy[:, 1],
        road_z=lambda xy: 318 + .05 * xy[:, 1],
        layout=SimpleNamespace(
            coordinates=lambda xy: (xy[:, 1], xy[:, 0]),
            width=lambda s, side: np.full(len(s), 2.9),
            at=lambda s, lateral: np.c_[lateral, s],
        ),
    )
    surface = YardSurface(ground, coords, np.full(len(coords), 319.2))
    assert surface([[3.5, 1.]])[0] == 318.05
    assert 319.1 < surface([[11., 6.]])[0] < 319.4


def test_m05_synthetic_foundations_have_an_explicit_limit():
    from yabitsu.minoge_m05_ground import footing_limit

    assert footing_limit("terminal_toilet") == 0.
    assert footing_limit("m03_g_fork_privet") == 0.
    assert footing_limit("m03_H21") > .3


def test_m05_kn5_dummy_preserves_horizontal_position_and_heading():
    import struct

    from yabitsu.minoge_m05_driving import with_height

    matrix = np.eye(4, dtype="<f4")
    matrix[3, :3] = [800., 319., 1340.]
    raw = b"AC_PIT_3" + matrix.tobytes()
    updated = with_height(raw, 319.75)
    assert updated[:-12] == raw[:-12]
    assert updated[-8:] == raw[-8:]
    assert struct.unpack("<f", updated[-12:-8]) == (319.75,)


def test_m05_bridge_fits_longitudinal_slope_without_roll():
    part = SimpleNamespace(
        key="bridge_ne", anchor=np.zeros(3), source_root=np.zeros(3),
        rotation=np.eye(3), delta=np.zeros(3),
    )
    original = np.c_[np.linspace(-7., 7., 31), np.full(31, 5.), np.zeros(31)]
    part.sites = lambda: original @ part.rotation.T + part.delta
    road = SimpleNamespace(road_z=lambda xy: .024 * xy[:, 0] + .035 * xy[:, 1])

    placement.bridge_level(part, road)

    assert part.rotation[2, 2] > .999
    assert abs(part.rotation[2, 1]) < 1e-9
    toes = part.sites()
    np.testing.assert_allclose(toes[:, 2], road.road_z(toes[:, :2]) - .008, atol=.0001)


def test_m05_tree_roots_handle_previously_removed_faces(tmp_path):
    from yabitsu import kn5, kn5_patch
    from yabitsu.kominoge_stage import roots_inside
    from yabitsu.manifest import Manifest

    manifest = Manifest(tmp_path)
    manifest.add_material("wood", color=[.4, .3, .2])
    vertices = [[0, 0, 0], [1, 0, 0], [0, 0, 2], [100, 100, 100]]
    manifest.add_mesh("trees", "trees", vertices, [[0, 1, 2]], np.zeros((4, 2)), "wood")
    source = kn5.write_from_manifest(manifest.save(), "trees", tmp_path / "trees.kn5")

    with kn5_patch.open_flat(source) as flat:
        edits, _ = roots_inside(flat, box(-2, -2, 3, 3))

    assert edits == {"trees": b""}
