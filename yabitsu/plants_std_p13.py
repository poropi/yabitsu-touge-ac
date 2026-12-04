"""Restore the P12 roadside trees against the saved course surfaces."""
from dataclasses import replace

import numpy as np
import shapely

from .plants_std_clearance import CLEARANCE, MARGIN


def nearest_on_route(point, route, index):
    _, near = index.query(point, k=4)
    starts = np.unique(np.clip(np.r_[near - 1, near], 0, len(route) - 2))
    a, b = route[starts], route[starts + 1]
    edge = b - a
    u = np.clip(np.einsum("ij,ij->i", point - a, edge) / np.sum(edge**2, axis=1), 0., 1.)
    projected = a + u[:, None] * edge
    return projected[np.argmin(np.sum((projected - point)**2, axis=1))]


def adjust_tree(tree, conflicts, ground, route, index, *, local_road=None):
    """Try width, then ground-following outward shifts, then both."""
    widths = np.arange(99, 54, -1) / 100

    def narrow(item, width):
        return replace(item, transform=tree.transform * [width, width, 1.])

    for width in widths:
        candidate = narrow(tree, width)
        if not conflicts(candidate):
            return candidate, "width"

    def road_edge(point):
        if local_road is None:
            return nearest_on_route(point, route, index)
        line = shapely.shortest_line(local_road, shapely.Point(point))
        return shapely.get_coordinates(line)[0]

    origin = tree.root[:2]
    outward = origin - road_edge(origin)
    distance = np.linalg.norm(outward)
    outward /= distance
    lateral = outward[::-1] * [-1, 1]
    angles = np.deg2rad([0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75])
    directions = np.cos(angles[:, None]) * outward + np.sin(angles[:, None]) * lateral
    lengths = np.arange(1, 16) / 10
    xy = origin + (lengths[:, None, None] * directions).reshape(-1, 2)
    candidates = np.c_[xy, ground(xy)]
    shifted = []
    for root in candidates[np.isfinite(candidates[:, 2])]:
        if np.linalg.norm(root[:2] - road_edge(root[:2])) <= distance:
            continue
        candidate = replace(tree, root=root)
        if not conflicts(candidate):
            return candidate, "shift"
        shifted.append(candidate)

    # For each position, screen the widths at 0.05 intervals, then recover
    # the widest clearance within the preceding interval.
    for position in shifted:
        for i in range(4, len(widths), 5):
            candidate = narrow(position, widths[i])
            if not conflicts(candidate):
                for width in widths[i - 4:i]:
                    wider = narrow(position, width)
                    if not conflicts(wider):
                        return wider, "width_and_shift"
                return candidate, "width_and_shift"
    return None, "removed"


class RoadsideClearance:
    def __init__(self, road, buildings):
        self.road = road
        self.buildings = buildings
        self.paving = road.region.buffer(MARGIN)
        self.roofs = buildings.region.buffer(MARGIN)
        shapely.prepare(self.paving)
        shapely.prepare(self.roofs)

    def __call__(self, tri, root):
        reasons = []
        feet = tri[(tri[:, :, 2] <= root[2] + .08).any(1)]
        base = shapely.convex_hull(shapely.multipoints(feet[:, :, :2]))
        if shapely.intersects_xy(self.paving, *root[:2]) or shapely.intersects(self.paving, base).any():
            reasons.append("pavement_root")
        elif len(self.road.conflicts(tri, CLEARANCE + MARGIN)):
            reasons.append("pavement_low")
        if shapely.intersects_xy(self.roofs, *root[:2]) or shapely.intersects(self.roofs, base).any():
            reasons.append("building_root_under_cover")
        elif len(self.buildings.conflicts(tri, MARGIN)):
            reasons.append("building_branch")
        return reasons
