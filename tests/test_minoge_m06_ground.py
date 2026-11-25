import numpy as np
from scipy.sparse import csr_matrix
from shapely.geometry import Point

from yabitsu.minoge_m02_ground import Layout
from yabitsu.minoge_m06_gardens import retained_north_verge
from yabitsu.minoge_m06_ground import relax_steep_banks


def test_local_grading_eases_free_bank_without_moving_fixed_endpoints():
    # The middle level divides a one metre rise across three horizontal metres.
    # The initial one-metre approach is much too steep. Both final slopes may
    # be made gentler than 1:2 without changing either end of the transect.
    gradient = csr_matrix([[1.0], [0.0], [-0.5], [0.0]])
    offset = np.array([[0.0, 0.0], [0.5, 0.0]])
    level = relax_steep_banks(gradient, offset, np.ones(2), np.array([0.75]), np.array([0.012]))
    gradients = (gradient @ level).reshape(2, 2) + offset
    assert np.max(np.linalg.norm(gradients, axis=1)) < 0.5
    np.testing.assert_allclose(gradients[0, 0] + 2 * gradients[1, 0], 1.0)


def test_north_verge_keeps_the_two_photographed_ground_hits_but_excludes_occupied_land():
    # M02 ray hits between the gutter and the east wall, from road views 15/16.
    before_wall = Point(751.5784, -1308.1281)
    along_wall = Point(738.8122, -1303.2906)
    layout = Layout()
    footprint = Point(layout.at([175.0], -4.8)[0]).buffer(0.3)
    retained = retained_north_verge(layout, footprint)
    assert retained.contains(before_wall)
    assert retained.contains(along_wall)
    assert retained.disjoint(footprint)
    assert not retained.covers(Point(layout.at([175.0], 0.0)[0]))
