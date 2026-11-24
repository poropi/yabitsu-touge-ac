import numpy as np
import pytest

from yabitsu import town_ground as tg
from yabitsu.crosssection import GUTTER_WIDTH, surface_height
from tests.test_meshgen import _straight


class _Dem:
    """標高（ローカル座標で直接）。unproject を恒等にして使う。"""
    def __init__(self, f):
        self.f = f

    def sample(self, x, y):
        return self.f(np.asarray(x, float), np.asarray(y, float))


IDENT = lambda x, y: (x, y)


def _ground(f, sec=None, **kw):
    sec = sec or _straight()   # 道は x=0〜200、y=0、高さ 100、幅 6
    return sec, tg.build(sec, _Dem(f), (100.0, 0.0), radius=60.0, unproject=IDENT, **kw)


def test_ground_equals_road_surface_on_main_road():
    sec, g = _ground(lambda x, y: np.full_like(x, 95.0))
    for lat in np.linspace(-3.0, 3.0, 13):
        for s in (70.0, 100.0, 130.0):
            i = int(s)
            want = surface_height(lat, sec.z[i], sec.slope[i], sec.crown[i])
            assert float(g.z(s, lat)) == pytest.approx(want, abs=0.01)


def test_ground_blends_to_smoothed_dem():
    sec, g = _ground(lambda x, y: np.full_like(x, 95.0), blend_m=8.0)
    edge = sec.hw_left[100] + GUTTER_WIDTH
    assert float(g.z(100.0, edge + 8.5)) == pytest.approx(95.0, abs=0.01)
    assert float(g.z(100.0, -(edge + 20.0))) == pytest.approx(95.0, abs=0.01)
    mid = float(g.z(100.0, edge + 4.0))
    assert 95.0 < mid < float(sec.edge_z(1)[100])


def test_ground_is_smooth():
    rng = np.random.default_rng(1)
    bumps = rng.normal(0, 1.5, (200, 200))
    f = lambda x, y: 95.0 + bumps[np.clip(np.round(y).astype(int) + 100, 0, 199), np.clip(np.round(x).astype(int), 0, 199)]
    sec, g = _ground(f)
    ys = np.arange(15.0, 50.0)
    z = g.z(np.full_like(ys, 100.0), ys)
    assert np.abs(np.diff(z)).max() <= 0.25


def test_save_load_roundtrip(tmp_path):
    sec, g = _ground(lambda x, y: np.full_like(x, 95.0))
    g.save(tmp_path / "g.npz")
    h = tg.TownGround.load(tmp_path / "g.npz")
    assert np.array_equal(h.Z, g.Z) and float(h.z(100.0, 30.0)) == float(g.z(100.0, 30.0))


def test_oblique_road_has_no_step_from_switching_section_rows():
    sec = _straight()
    angle = .61
    sec.x = sec.s * np.cos(angle)
    sec.y = sec.s * np.sin(angle)
    sec.heading = np.full(sec.n, angle)
    sec.z = 100 + .06 * sec.s
    sec.slope = .01 + .0001 * sec.s
    sec.crown = .01 + .0001 * sec.s
    sec.hw_left = 3 + .005 * sec.s
    ground = tg.build(sec, _Dem(lambda x, y: np.full_like(x, 100.0)),
                      (sec.x[100], sec.y[100]), radius=50, unproject=IDENT)
    s = np.linspace(65, 135, 701)
    for lat in (-1.5, 1.5):
        x = s * np.cos(angle) - lat * np.sin(angle)
        y = s * np.sin(angle) + lat * np.cos(angle)
        expected = surface_height(lat, 100 + .06 * s, .01 + .0001 * s, .01 + .0001 * s)
        assert np.max(abs(ground.z(x, y) - expected)) < .001
