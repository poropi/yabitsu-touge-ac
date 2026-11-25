"""K04の路面を読み、車道と道路設備の位置関係を測る。"""
from functools import cached_property

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from . import geo, kn5, kn5_patch
from .kitahara_k02_infra import _mesh_payload, contact_result
from .kitahara_k02_scene import MODEL, START, Surfaces
from .kitahara_k04_ground import nodes
from .kitahara_k04_layout import NEW_MODEL, fit_height
from .kominoge_t04_placement import Height


def signed_clearance(road, xy):
    points = shapely.points(xy)
    distance = shapely.distance(points, road.boundary)
    return np.where(shapely.contains(road, points), -distance, distance)


def low_projections(triangles, reference_z, *, low=.06, high=4.7):
    """道路面より上で車高の範囲にある三角形の平面投影。"""
    for vertices, height in zip(triangles, reference_z, strict=True):
        clipped = list(vertices)
        for limit, sign in ((height + low, 1), (height + high, -1)):
            out = []
            for a, b in zip(clipped, clipped[1:] + clipped[:1]):
                u, v = (a[2] - limit) * sign, (b[2] - limit) * sign
                if u >= 0:
                    out.append(a)
                if (u >= 0) != (v >= 0):
                    out.append(a + (b - a) * u / (u - v))
            clipped = out
        if clipped:
            yield shapely.multipoints(np.asarray(clipped)[:, :2]).convex_hull


class Placement:
    def __init__(self, track, layout):
        self.track = track
        self.layout = layout
        self.surface = Surfaces(track, layout)
        route = np.asarray(layout.alignment["junction"]["road64_curve_latlon"])
        self.branch = LineString(np.column_stack(geo.to_local(*route.T)))
        # The original white line is at +3.18 m before the bridge section
        # ends, and tapers to the junction road's standard width.
        left = lambda s: np.interp(s, [29683.89, 29700.9], [3.18, 3.33])
        approach = layout.ribbon(START, 29908, -3.33, left, step=.35)
        # At the junction the through-road follows its own surveyed outer edges.
        branch = self.branch.buffer(3.25, cap_style="flat")
        self.carriageway = approach.union(branch)
        self.protected = layout.ribbon(29819., 29833., -3.35, 3.35)

    @cached_property
    def additional_ground(self):
        surfaces = []
        for file, prefixes in (
            (MODEL, ("1ROAD_k02_right_walk_0", "1ROAD_k02_left_drain", "1GRASS_k02_left_verge",
                     "1GRASS_k02_wall_bank", "k02_route64_drain")),
            (NEW_MODEL, ("1GRASS_k04_", "k04_sawmill_gravel", "k04_route64_walk")),
        ):
            surfaces.extend(v[f] for _, v, f, _ in nodes(self.track / file, lambda n: n.startswith(prefixes)))
        return Height(np.concatenate(surfaces))

    def floor(self, x, y):
        xy = np.column_stack((np.atleast_1d(x), np.atleast_1d(y)))
        return np.fmax(self.additional_ground(xy), self.surface.ground_z(*xy.T))

    def violations(self, xyz, faces):
        tri = xyz[faces]
        lower, upper = np.asarray(self.carriageway.bounds).reshape(2, 2)
        near = np.all(tri[:, :, :2].min(1) < upper, axis=1)
        near &= np.all(tri[:, :, :2].max(1) > lower, axis=1)
        tri = tri[near]
        if not len(tri):
            return 0
        mid = tri[:, :, :2].mean(1)
        # Route 64 and the approach meet at different heights on the bend.
        base = self.surface.road_z(mid)
        near = (tri[:, :, 2].max(1) > base + .06) & (tri[:, :, 2].min(1) < base + 4.7)
        # 1 cm avoids counting the dividing edge shared by road and footway.
        interior = self.carriageway.buffer(-.01)
        near &= shapely.intersects_xy(self.carriageway.buffer(1.8), *mid.T)
        return sum(x.intersects(interior) for x in low_projections(tri[near], base[near]))

    def at(self, xy):
        s, d = self.layout.coordinates(xy)
        lat, lon = geo.from_local(*xy)
        return {"全線距離m": round(float(s[0]), 3), "横位置m": round(float(d[0]), 3),
                "緯度": float(lat), "経度": float(lon)}

    def move(self, flat, names, delta, *, feet=None):
        """形・向きと組内の相対位置を保持したまま、足元を地表に合わせる。"""
        parts = [(flat.nodes[n], *flat.nodes[n].mesh(flat.data)) for n in names]
        if feet is None:
            points = np.concatenate([kn5_patch.world_vertices(v)[np.unique(faces)] for _, v, faces in parts])
            feet = points[points[:, 2] < points[:, 2].min() + .009]
        xy = feet[:, :2] + delta
        ground = self.floor(*xy.T)
        height, _ = fit_height(feet[:, 2], ground)
        world_delta = np.r_[delta, height] @ kn5.C.T
        result = {}
        for node, v, f in parts:
            moved = v.copy()
            moved[:, :3] += world_delta
            result[node.name] = _mesh_payload(flat, node, f, moved)
        return result, contact_result(ground[:, None], feet[:, 2] + height, xy)

    def translation(self, flat, names, side, shift):
        points = np.concatenate([kn5_patch.world_vertices(flat.nodes[n].mesh(flat.data)[0]) for n in names])
        near = points[points[:, 2] < points[:, 2].min() + .015].mean(0)
        s, d = (x[0] for x in self.layout.coordinates(near[:2]))
        target = self.layout.at(s + shift[0], d + side * shift[1])[0]
        return target - near[:2]
