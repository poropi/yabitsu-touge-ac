import numpy as np

from yabitsu.kitahara_k02_scene import Layout, START, paint_stations, terrain_edit
from yabitsu.kominoge_t04_placement import Height


def test_station_coordinates_use_full_track_distance():
    layout = Layout()
    stations = np.array([29503., 29653., 29758., 29882.])
    offsets = np.array([3.9, -5.2, -2.0, 4.0])
    actual, lateral = layout.coordinates(layout.at(stations, offsets))
    np.testing.assert_allclose(actual, stations, atol=.15)
    np.testing.assert_allclose(lateral, offsets, atol=.015)


def test_green_is_only_in_the_physical_right_lane():
    layout = Layout()
    for a, b, low, high in paint_stations(layout.spec)["green"]:
        assert 29725 <= a < b <= 29814
        assert -3.5 < low < high < 0


def test_terrain_edit_retains_raw_records_before_scope():
    layout = Layout()
    at = layout.at([START - 12, START - 2, START + 6, START + 7, START + 8], 8.)
    verts = np.zeros((5, 11), dtype="<f4")
    verts[:, 0] = at[:, 0]
    verts[:, 2] = -at[:, 1]
    verts[:, 1] = 302
    faces = np.array([[0, 1, 2], [2, 3, 4]], dtype="<u2")
    after = terrain_edit(verts, faces, layout, lambda xy, z: z + 1)
    assert after[:3].tobytes() == verts[:3].tobytes()
    assert after[3:, 1].tolist() == [303., 303.]


def test_course_route_entry_references_formal_road():
    from yabitsu.kitahara_k02_scene import FORMAL, Surfaces
    if not (FORMAL / "yabitsu_s5.kn5").is_file():
        import pytest
        pytest.skip("Mac 基準コースが必要")
    layout = Layout()
    surface = Surfaces(FORMAL, layout)
    assert isinstance(surface.road, Height)
    height = surface.road(layout.at([29521., 29653., 29825., 29875.]))
    assert np.isfinite(height).all()
    assert (np.abs(height - layout.z(layout.at([29521., 29653., 29825., 29875.]))) < .06).all()
