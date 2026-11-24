
import numpy as np
from shapely.geometry import Polygon

from yabitsu import kominoge_surround


def test_house_face_signatures_ignore_winding_and_elevation():
    source = np.array([[[1., 2., 3.], [2., 4., 5.], [3., 6., 7.]]], dtype="<f4")
    rotated = source[:, ::-1, :].copy()
    rotated[:, :, 1] += 22
    np.testing.assert_array_equal(
        kominoge_surround._face_signature(source),
        kominoge_surround._face_signature(rotated),
    )
    rotated[:, 0, 0] += 0.01
    assert not np.array_equal(
        kominoge_surround._face_signature(source),
        kominoge_surround._face_signature(rotated),
    )


def test_rail_has_grounded_posts_and_roadside_contact_surface():
    line = np.array([[1., 0.], [1., 5.], [.8, 10.]])
    ground = lambda x, y: 10 + .05 * y
    items = {mesh[0]: mesh for mesh in kominoge_surround._guardrail(line, ground)}
    assert set(items) == {"t02_guardrail_beam", "t02_guardrail_posts", "1WALL_t02_guardrail"}
    assert items["t02_guardrail_posts"][1][:, 2].min() < ground(*line[0])
    assert items["t02_guardrail_beam"][1][:, 2].min() > ground(*line[0]) + .40
    assert items["1WALL_t02_guardrail"][-1] is False
    assert items["t02_guardrail_posts"][1][:, 0].max() > line[:, 0].max()


def test_crop_rows_respect_measured_parcel():
    parcel = Polygon([(0, 0), (5, 0), (4, 8), (1, 7)])
    strips = kominoge_surround._crop_strips(parcel)
    assert 0.2 * parcel.area < strips.area < 0.8 * parcel.area
    assert parcel.buffer(1e-9).covers(strips)
