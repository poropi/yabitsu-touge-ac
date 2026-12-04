"""蓑毛の植生と舗装面の立体的な離隔を検査する。"""
import re

import numpy as np
import shapely

from . import kn5_patch
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t04_placement import Height
from .plants_std_geometry import GARDEN_PLATFORM, PAVED, projection_hits, triangles


CLEARANCE = 4.5
# A small margin keeps vertices rounded to KN5 float32 on the same side.
MARGIN = .002
BUILDING = re.compile(r"(?:^bld_|_hkr_|(?:^|_)roof(?:_|$)|warehouse_shed|^m04_approved_|^1WALL_m04_approved_)")
BUILDING_FINISH = re.compile(r"roof|siding|plaster|facade|corrugated|wall_board")
PAVEMENT = re.compile(r"sidewalk|pavement|parking|concrete_bridge|bridge_deck|yard_concrete")


def below_plane(triangle, distances):
    """Clip in 3D first so the projected result also works for vertical leaves."""
    below = distances <= 0.
    tips = list(triangle[below, :2])
    for i, j in ((0, 1), (1, 2), (2, 0)):
        if below[i] != below[j]:
            t = distances[i] / (distances[i] - distances[j])
            tips.append(triangle[i, :2] + (triangle[j, :2] - triangle[i, :2]) * t)
    return shapely.convex_hull(shapely.multipoints(tips))


class ClearanceSurface:
    """Test the complete overlap against each road triangle's sloped plane."""
    def __init__(self, xyz):
        a, b, c = xyz.transpose(1, 0, 2)
        ab, ac = b - a, c - a
        n = np.cross(ab, ac)
        valid = np.abs(n[:, 2]) > 1e-8
        self.a = a[valid]
        self.slope = -n[valid, :2] / n[valid, 2, None]
        self.shapes = shapely.polygons(xyz[valid, :, :2])
        self.index = shapely.STRtree(self.shapes)
        self.region = shapely.union_all(self.shapes)
        self.bounds = tuple(shapely.total_bounds(self.shapes))

    def overlaps(self, triangles):
        if not len(triangles):
            return np.array([], dtype=int), np.array([], dtype=int)
        near = np.flatnonzero(in_bbox(triangles[:, :, :2], self.bounds))
        if not len(near):
            return near, near
        xy = triangles[near, :, :2]
        bounds = np.r_[xy.min((0, 1)), xy.max((0, 1))]
        if not len(self.index.query(shapely.box(*bounds))):
            return near[:0], near[:0]
        shapes = shapely.convex_hull(shapely.multipoints(xy))
        i, j = self.index.query(shapes, predicate="intersects")
        return near[i], j

    def conflicts(self, triangles, clearance, pairs=None):
        i, j = self.overlaps(triangles) if pairs is None else pairs
        if not len(i):
            return np.empty(0, int)
        xyz = triangles[i]
        plane_z = self.a[j, 2, None] + np.einsum("ijk,ik->ij", xyz[:, :, :2] - self.a[j, None, :2], self.slope[j])
        heights = xyz[:, :, 2] - plane_z - clearance
        wholly = (heights <= 0.).all(1)
        crossed = np.flatnonzero((heights <= 0.).any(1) & ~wholly)
        below = [k for k in crossed if self.shapes[j[k]].intersects(below_plane(xyz[k], heights[k]))]
        return np.unique(np.r_[i[wholly], i[np.asarray(below, dtype=int)]])


class Site:
    def __init__(self, track, model, files, bounds, target_names):
        floor, road, paving, roofs = [], [], [], []
        self.surface_names = {"ground": [], "road": [], "paving": [], "building": []}
        for file in (model, *[f for f in files if f in (
                "yabitsu_main.kn5", "yabitsu_mountain_dress.kn5", "yabitsu_visual_updates.kn5")]):
            with kn5_patch.open_flat(track / file) as flat:
                for name, node in flat.nodes.items():
                    if (not node.sphere or name.endswith("_back") or (file == model and name in target_names)
                            or not circle_hits(node.sphere, bounds) or not flat.data[node.end - 1]):
                        continue
                    material = flat.materials[node.material]
                    surface = name.startswith(("1GRASS_", "1ROAD_")) or name == GARDEN_PLATFORM
                    lane = name.startswith("1ROAD_")
                    paved = (bool(surface and PAVED.search(name)) or bool(PAVEMENT.search(name))
                             or name.startswith(("m08_h08_gravel_", "m08_h08_entrance_")))
                    roof = bool(BUILDING.search(name) and (
                        "roof" in name or BUILDING_FINISH.search(material)
                        or "_hkr_" in name or "warehouse_shed" in name
                        or name.startswith("1WALL_m04_approved_")))
                    roof = roof and name not in {GARDEN_PLATFORM, "1WALL_m04_approved_230"}
                    if not (surface or paved or roof):
                        continue
                    xyz = triangles(flat, node)
                    xyz = xyz[in_bbox(xyz[:, :, :2], bounds)]
                    if not len(xyz):
                        continue
                    for key, bucket, include in (("ground", floor, surface and not lane and not paved),
                                                  ("road", road, lane), ("paving", paving, paved),
                                                  ("building", roofs, roof)):
                        if include:
                            selected = xyz
                            if key == "building" and name.startswith("1WALL_m04_approved_"):
                                selected = xyz[xyz[:, :, 2].mean(1) > xyz[:, :, 2].min() + .32]
                            if not len(selected):
                                continue
                            bucket.append(selected)
                            self.surface_names[key].append(f"{file}/{name}")
        self.ground = Height(np.concatenate(floor))
        self.pavement = ClearanceSurface(np.concatenate([*road, *paving]))
        self.buildings = ClearanceSurface(np.concatenate(roofs))
        self.protected = shapely.union_all([self.pavement.region, self.buildings.region])
        shapely.prepare(self.protected)
        self.root_exclusion = self.protected.buffer(MARGIN)
        shapely.prepare(self.root_exclusion)

    def clear_roots(self, xy):
        # Exact root point, with room for the float32 quantization of the model.
        return ~shapely.intersects(self.root_exclusion, shapely.points(xy))

    def conflicts(self, xyz, faces):
        tris = xyz[faces]
        # A canopy over a roof is fine. Below the roof, keep the entire branch
        # outside the footprint so no leaf can emerge through exterior walls.
        return self.pavement.conflicts(tris, CLEARANCE), self.buildings.conflicts(tris, 0.)

    def feet_conflict(self, tris, root):
        feet = tris[(tris[:, :, 2] <= root[2] + .08).any(1)]
        return projection_hits(feet, self.protected).any()

    def blocked(self, xyz, faces, root=None):
        tris = xyz[faces]
        return (bool(root is not None and self.feet_conflict(tris, root))
                or bool(len(self.pavement.conflicts(tris, CLEARANCE + MARGIN)))
                or bool(len(self.buildings.conflicts(tris, MARGIN))))
