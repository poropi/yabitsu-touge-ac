"""Regression coverage for the new downhill markings."""
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon, box

from yabitsu.kominoge_t02b_roadside import road_paint


def test_paint_uses_the_local_road_when_distant_road_has_the_same_northing():
    centerline = SimpleNamespace(
        x=np.array([400., 400., 0., 0., 0., 0., 400.]),
        y=np.array([-50., -48., -53., -51., -49., -47., -45.]),
        heading=np.full(7, np.pi / 2),
    )
    split = SimpleNamespace(
        drive_section=lambda direction: centerline,
        end_rows=(2, 5),
        carriageway=box(-1.6, -54., 1.6, -46.),
        hatches=[],
        red=Polygon(),
        ground=SimpleNamespace(z=lambda x, y: np.zeros_like(x)),
    )
    survey = {"down_mid.png": {"速": [-50., 2.]}, "down_far.png": {}}

    (_, (vertices, _, uv), glyph), = road_paint(split, survey)

    assert glyph == "速"
    assert vertices[:, 0].min() >= -1.
    assert vertices[:, 0].max() <= 1.
    # The top of the glyph is farther downhill, toward decreasing northing.
    assert vertices[uv[:, 1] > .9, 1].max() < -50.
