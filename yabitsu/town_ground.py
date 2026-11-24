"""町の範囲（名古木交差点のまわり）の地面の高さ。町の道・歩道・建物・地形は、すべてこの高さにそろえる。

地理院の標高を 1m 格子で取ってなめらかにし（家や塀の段差を消す）、本線の路面の範囲（側溝の外側の縁まで）では
本線の路面の高さそのもの、そこから blend_m の間でなめらかに地面へ移す。本線の帯と町の路面が境目で段差なくつながる。"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import config, geo
from .crosssection import GUTTER_WIDTH, smoothstep, surface_height
from .terrain import fill_nan_nearest

CELL = 1.0


@dataclass
class TownGround:
    xs: np.ndarray
    ys: np.ndarray
    Z: np.ndarray  # [len(ys), len(xs)]

    def z(self, x, y):
        """双一次補間（範囲の外は端の値）。"""
        x = np.asarray(x, float); y = np.asarray(y, float)
        fx = np.clip((x - self.xs[0]) / CELL, 0, len(self.xs) - 1.000001)
        fy = np.clip((y - self.ys[0]) / CELL, 0, len(self.ys) - 1.000001)
        i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - i, fy - j
        Z = self.Z
        return (Z[j, i] * (1 - tx) * (1 - ty) + Z[j, i + 1] * tx * (1 - ty)
                + Z[j + 1, i] * (1 - tx) * ty + Z[j + 1, i + 1] * tx * ty)

    def save(self, path):
        np.savez_compressed(path, xs=self.xs, ys=self.ys, Z=self.Z)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            return cls(d["xs"], d["ys"], d["Z"])


class SectionFrame:
    """Project onto a road strip described by surveyed transverse sections."""

    def __init__(self, station, xy, heading):
        self.station = station
        self.xy = xy
        self.tangent = np.column_stack((np.cos(heading), np.sin(heading)))
        self.heading = np.unwrap(heading)
        self.tree = cKDTree(self.xy)

    def frame(self, xy):
        n = len(self.station)
        idx = self.tree.query(xy)[1]
        along = np.sum((xy - self.xy[idx]) * self.tangent[idx], axis=1)
        first = np.clip(idx - (along < 0), 0, n - 2)
        last = first + 1
        a = np.sum((xy - self.xy[first]) * self.tangent[first], axis=1)
        b = np.sum((xy - self.xy[last]) * self.tangent[last], axis=1)
        fraction = np.divide(a, a - b, out=np.zeros_like(a), where=a - b > 1e-6)
        t = np.clip(fraction, 0, 1)
        station = self.station[first] + t * (self.station[last] - self.station[first])
        center = self.xy[first] + t[:, None] * (self.xy[last] - self.xy[first])
        heading = self.heading[first] + t * (self.heading[last] - self.heading[first])
        dx, dy = (xy - center).T
        lateral = -dx * np.sin(heading) + dy * np.cos(heading)
        endpoint = np.where((first == 0) & (a < 0), a, 0.) + np.where((last == n - 1) & (b > 0), b, 0.)
        return station, lateral, endpoint


class RoadProfile(SectionFrame):
    def __init__(self, sec):
        self.sec = sec
        super().__init__(sec.s, np.column_stack((sec.x, sec.y)), sec.heading)

    def surface(self, station, lateral, endpoint=0.):
        sec = self.sec
        def at(values):
            return np.interp(station, sec.s, values)

        width = np.where(lateral >= 0, at(sec.hw_left), at(sec.hw_right))
        end_grade = np.where(np.asarray(endpoint) < 0, (sec.z[1] - sec.z[0]) / (sec.s[1] - sec.s[0]),
                             (sec.z[-1] - sec.z[-2]) / (sec.s[-1] - sec.s[-2]))
        height = surface_height(np.clip(lateral, -width, width), at(sec.z) + endpoint * end_grade,
                                at(sec.slope), at(sec.crown))
        return height, width


def build(sec, sampler, center_xy, radius=config.TOWN_RADIUS_M + 30.0, sigma_m=5.0, blend_m=8.0,
          unproject=geo.from_local):
    cx, cy = center_xy
    xs = np.arange(np.floor((cx - radius) / CELL) * CELL, cx + radius + CELL, CELL)
    ys = np.arange(np.floor((cy - radius) / CELL) * CELL, cy + radius + CELL, CELL)
    X, Y = np.meshgrid(xs, ys)
    dem = np.asarray(sampler.sample(*unproject(X.ravel(), Y.ravel())), float).reshape(X.shape)
    dem = gaussian_filter(fill_nan_nearest(dem), sigma_m / CELL, mode="nearest")
    profile = RoadProfile(sec)
    s, lat, endpoint = profile.frame(np.column_stack((X.ravel(), Y.ravel())))
    road, width = profile.surface(s, lat, endpoint)
    e = np.hypot(np.maximum(np.abs(lat) - width - GUTTER_WIDTH, 0), endpoint)
    w = smoothstep(np.clip(e / blend_m, 0., 1.))
    Z = (1 - w) * road + w * dem.ravel()
    return TownGround(xs, ys, Z.reshape(X.shape))
