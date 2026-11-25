"""蓑毛4281 m。現地で交会したH35の軒と低い物置の片流れ屋根を配置する。"""
import json

import numpy as np
from shapely.geometry import Polygon

from .house_kit import Parts
from .minoge_m02_ground import WORK
from .minoge_m06_audit import source_placements
from .minoge_m07_stage import transform_parts
from .minoge_m11_south import ground_height

BASE = WORK / "build_m11.final"

# 600×400換算。m110_leftとside_03_Lの軒角をそれぞれの撮影位置から交会。
# 南西・南東・北東・北西の順。東側の軒先が低い。
SHED_ROOF = np.array([
    [865.593, -1441.886, 309.251],
    [866.637, -1441.593, 309.084],
    [865.442, -1438.534, 309.044],
    [864.333, -1438.994, 309.241],
])


def low_shed(manifest, group, floor):
    parts = Parts()
    uv = [(0., 0.), (0., 1.), (2., 1.), (2., 0.)]
    # 錆色の波板と軒先の白い縁は承認住宅で既に使っている材質。
    parts.quad("m04_material_131", SHED_ROOF, uv)
    soffit = SHED_ROOF - [0., 0., .035]
    parts.quad("m04_material_143", soffit[::-1], uv)
    # 西から見た南端にも道路から見た長辺にも淡い灰緑の壁が見える。
    walls = soffit.copy()
    center = walls[:, :2].mean(0)
    walls[:, :2] = center + (walls[:, :2] - center) * [.84, .915]
    feet = []
    for i in range(4):
        j = (i + 1) % 4
        parts.quad("m04_material_144", [soffit[i], soffit[j], SHED_ROOF[j], SHED_ROOF[i]], uv)
        upper = np.linspace(walls[i], walls[j], 1 + int(np.ceil(np.linalg.norm(walls[i]-walls[j])/.4)))
        bottom = upper.copy()
        bottom[:, 2] = floor(bottom[:, :2]) - .009
        if not np.isfinite(bottom).all() or np.any(upper[:, 2] <= bottom[:, 2]):
            raise ValueError("H35前の低い物置と庭の高さを照合できません")
        feet.extend(bottom[:-1].tolist())
        for a, b, c, d in zip(bottom[:-1], bottom[1:], upper[1:], upper[:-1]):
            parts.quad("m04_material_143", [a, b, c, d], uv)
    for name, vertices, faces, texcoords, material, _ in parts.items("m12_warehouse_shed", "m04_material_143"):
        manifest.add_mesh(group, name, vertices, faces, texcoords, material)
    return {"id": "m12_warehouse_low_shed", "xyz": feet}


def apply(track, layout, manifest, group):
    objects = source_placements(json.loads((BASE / "m11_placement.json").read_text()))
    house = objects["m03_H35"]
    # 4組の独立した南東・北東軒角の水平推定差。高さは家の底面全域が
    # 既存の地面に10 cm以上埋まらず、5 cm以上浮かない範囲に留める。
    shift = np.array([-.36, -.35, -.085])
    transform = {house.key: (np.eye(3), shift)}
    transform_parts(track, objects, transform)
    transform_parts(track, objects, transform, night=True)
    floor = ground_height(track, layout)
    contact = low_shed(manifest, group, floor)
    clearance = Polygon(SHED_ROOF[:, :2]).distance(
        Polygon(np.asarray(house.shape.convex_hull.exterior.coords) + shift[:2]))
    if clearance <= 0:
        raise ValueError("H35と手前の物置の屋根が重なっています")
    return {
        "placement_shifts": {house.key: shift.tolist()},
        "contacts": [contact],
        "warehouse_main_roof_m": [8.8, 8.0],
        "aerial_roof_estimate_m": [8.7, 7.5],
        "source_eave_height_above_base_m": 3.64,
        "photo_eave_estimate_enu_z_m": [311.25, 311.46],
        "low_shed_roof_enu_m": SHED_ROOF.tolist(),
        "low_shed_roof_rays_separation_m": [.021, .016, .024, .037],
        "roof_clearance_m": float(clearance),
    }
