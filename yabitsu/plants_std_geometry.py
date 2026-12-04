"""P10 の株元、配置変換、既存メッシュとの離隔検査。"""
import re

import numpy as np
import shapely

from . import kn5_patch
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t04_placement import Height, footprints


def blade_roots(stems):
    """Recover a radial tuft even where the old export omitted unsupported blades."""
    base = stems[:, :2, :2].mean(1)
    direction = stems[:, 4, :2] - base
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-10)
    normals = direction[:, [1, 0]] * [-1, 1]
    start = 0
    while start < len(stems):
        chosen = None
        for end in range(min(len(stems), start + 11), start + 1, -1):
            a = normals[start:end]
            b = base[start:end]
            rhs = np.einsum("ij,ij->i", a, b)
            root, _, rank, _ = np.linalg.lstsq(a, rhs, rcond=None)
            radial = np.einsum("ij,ij->i", b - root, direction[start:end])
            if (rank == 2 and np.max(np.abs(a @ root - rhs)) < .0006
                    and np.all((radial >= .014) & (radial <= .121))):
                chosen = end, root
                break
        if chosen is None:
            yield start, start + 1, None
            start += 1
        else:
            end, root = chosen
            yield start, end, root
            start = end


def fit(vertices, normals, root, destination, width, height, yaw):
    co, si = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[co, si, 0.], [-si, co, 0.], [0., 0., 1.]])
    rotated = (vertices - root) @ rotation
    scale = np.r_[width / np.maximum(np.ptp(rotated[:, :2], axis=0), 1e-8),
                  height / max(rotated[:, 2].max(), 1e-8)]
    new_normals = (normals @ rotation) / scale
    new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1, keepdims=True), 1e-8)
    return rotated * scale + destination, new_normals


def projection_hits(triangles, region):
    xy = triangles[:, :, :2]
    indices = np.flatnonzero(in_bbox(xy, region.bounds))
    result = np.zeros(len(triangles), bool)
    if len(indices):
        shape = shapely.convex_hull(shapely.multipoints(xy[indices]))
        result[indices] = shapely.intersects(region, shape)
    return result


def triangles(flat, node):
    vertices, faces = node.mesh(flat.data)
    return kn5_patch.world_vertices(vertices)[faces]


PAVED = re.compile(r"parking|walk|forecourt|drive|shed_court|apron|stone_entry|gate_step|m02_concrete_bridge")
GARDEN_PLATFORM = "1WALL_m04_approved_225"
ROOF = re.compile(r"(?:bld_.*roof|_hkr_|_roof(?:_|$)|warehouse_shed|m04_approved)")


class Site:
    def __init__(self, track, model, files, bounds, target_names):
        ground, road, paving, roofs = [], [], [], []
        self.surface_names = {"ground": [], "road": [], "paving": [], "building": []}
        for file in (model, *[name for name in files if name in
                              ("yabitsu_main.kn5", "yabitsu_mountain_dress.kn5", "yabitsu_visual_updates.kn5")]):
            with kn5_patch.open_flat(track / file) as flat:
                for name, node in flat.nodes.items():
                    if (not node.sphere or name.endswith("_back") or name in target_names
                            or not circle_hits(node.sphere, bounds) or not flat.data[node.end - 1]):
                        continue
                    material = flat.materials[node.material]
                    surface = name.startswith(("1GRASS_", "1ROAD_")) or name == GARDEN_PLATFORM
                    lane = name.startswith("1ROAD_")
                    paved = bool(surface and PAVED.search(name)) or name.startswith(
                        ("m02_parking_gravel_", "LINES_m02_concrete_bridge_", "m08_h08_gravel_", "m08_h08_entrance_"))
                    roof = bool(ROOF.search(name) and (
                        "roof" in name or "roof" in material or "_hkr_" in name
                        or "warehouse_shed" in name or name.startswith("1WALL_m04_approved_")))
                    roof = roof and name not in {GARDEN_PLATFORM, "1WALL_m04_approved_230"}
                    if not (surface or paved or roof):
                        continue
                    xyz = triangles(flat, node)
                    xyz = xyz[in_bbox(xyz[:, :, :2], bounds)]
                    if not len(xyz):
                        continue
                    for key, bucket, include in (("ground", ground, surface), ("road", road, lane),
                                                  ("paving", paving, paved), ("building", roofs, roof)):
                        if include:
                            bucket.append(xyz)
                            self.surface_names[key].append(f"{file}/{name}")
        self.ground = Height(np.concatenate(ground))
        self.road = Height(np.concatenate(road))
        self.regions = {key: footprints(np.concatenate(parts)).buffer(-.001)
                        for key, parts in (("road", road), ("paving", paving), ("building", roofs)) if parts}
        for region in self.regions.values():
            shapely.prepare(region)

    def conflicts(self, vertices, faces):
        return {key for key, region in self.regions.items()
                if projection_hits(vertices[faces], region).any()}
