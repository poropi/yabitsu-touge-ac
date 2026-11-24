import numpy as np
import pytest

from yabitsu import nagoki_poles
from yabitsu.nagoki_surface import SurfaceStack, surface


def test_wire_deformation_carries_both_attachment_offsets():
    nodes = {
        "A": {"xy": [0., 0.], "base_z": 0., "arm_heading": 90.},
        "B": {"xy": [0., 10.], "base_z": 1., "arm_heading": 270.},
    }
    span = {"from": "A", "to": "B", "count": 2, "spacing": .5, "from_height": 5.,
            "to_height": 6., "sag": .5}
    paths = np.asarray(nagoki_poles.distribution_paths(span, nodes))
    moves = np.array([[0., 0., .4], [0., 0., -.2]])
    changed = nagoki_poles.deform_paths(paths, np.eye(2), np.zeros(2), moves)
    np.testing.assert_allclose(changed[:, 0] - paths[:, 0], np.tile(moves[0], (2, 1)))
    np.testing.assert_allclose(changed[:, -1] - paths[:, -1], np.tile(moves[1], (2, 1)))
    assert changed[0, 1, 2] == pytest.approx(paths[0, 1, 2] + .1)
    np.testing.assert_allclose(changed[:, 0, 0], changed[:, -1, 0])


def test_wall_intersection_ignores_only_the_intentional_terminal():
    wall = np.array([[[2., -1., 0.], [2., 1., 0.], [2., 0., 10.]]])
    walls = nagoki_poles.BuildingFaces({"house": wall})
    points = np.array([[0., 0., 2.], [3., 0., 2.]])
    assert walls.first_hit(points) == pytest.approx((0, 2 / 3))
    assert walls.first_hit(points * [2 / 3, 1, 1]) is None


def test_wire_readback_rejects_a_displaced_exported_endpoint():
    ground = SurfaceStack(surface([np.array([[[-1., -1., 0.], [4., -1., 0.], [0., 4., 0.]]])]))
    wire = np.array([[0., 0., 1.], [0., 0., 1.02], [2., 0., 1.]])
    mesh = {"nagoki_140_wire_L01_color": (wire.copy(), np.array([[0, 1, 2]]))}
    marker = {"wire_L01": {"vertices": wire.tolist(), "paths": [[[0., 0., 1.01], [2., 0., 1.]]]}}
    assert nagoki_poles.check_wires(mesh, ground, marker)["wires"] == 1
    mesh[next(iter(mesh))][0][0, 2] += .1
    with pytest.raises(ValueError, match="架線の頂点"):
        nagoki_poles.check_wires(mesh, ground, marker)
