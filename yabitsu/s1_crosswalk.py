"""Place the four saved S1 crosswalk signs against the staged course surfaces."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
from shapely import Point, polygons, union_all

from . import config, kn5, s1_passive_assets as passive, s1_roadside as roadside
from . import s1_signal_uehara as legacy, s1_signals as signals

SOURCE = config.PROJECT_ROOT / "assets/landmarks/s1_crosswalk_sign_2100"
SITE = SimpleNamespace(
    key="crosswalk", prefix="s1_crosswalk_2100_", triangles=1936, lamps=0, crossings={},
    placements={"H": (5.34925, -2.10894, 0.), "W": (-3.275, -3.0, 0.),
                "E": (-2.2143, 18.6515, 0.), "R": (10.82, 8.05, 0.)},
)
COUNTY_CROSSING = "LINES_track_pave_017"
BRANCH = "1ROAD_side_stub_001"


def prepare(work, track, files, *, overrides=None):
    source_export = work / SITE.key
    layout = roadside.read_json(SOURCE / "layout.json")
    model = passive.read_model(SOURCE, source_export, SITE.triangles)
    shafts, raw_parts = Counter(), set()
    for part, _ in model:
        pole, name = part["pole"], part["name"]
        raw_parts.add((pole, name))
        if name == f"支柱_{pole}":
            part["material"] = "poles"
            shafts[pole] += 1
        else:
            part["material"] = part["id"]
    if shafts != dict.fromkeys("HWER", 1) or len(raw_parts) != 53:
        raise ValueError("横断歩道の標識の制作元が柱4本・部品53個と一致しません")
    layout, patches, poses = signals.setup(SITE, model, track, files, overrides=overrides, layout=layout)
    batches = {}
    for part, corners in model:
        name = SITE.prefix + part["id"]
        if part["material"] == "poles":
            name = "1WALL_" + name
        batches.setdefault(name, []).append((part, corners, poses[part["pole"]]))
    return source_export, batches, layout, patches, poses


def enqueue(manifest, work, batches):
    for name, parts in sorted(batches.items()):
        passive.material(manifest, work, name, parts[0][0], SITE.prefix + "atlas")
        corners = [np.concatenate((pose.world(src[..., :3]), src[..., 3:5], src[..., 5:8] @ pose.frame), axis=-1)
                   for _, src, pose in parts]
        unique, remap = np.unique(np.concatenate(corners).reshape(-1, 8), axis=0, return_inverse=True)
        manifest.add_mesh(roadside.GROUP, name, unique[:, :3], remap.reshape(-1, 3),
                          unique[:, 3:5], name, normals=unique[:, 5:8] @ kn5.C.T)


def inspect(flat, batches, layout, patches, poses):
    report = signals.inspect(SITE, flat, batches, layout, patches, poses)
    stripes = legacy.paint_polygons(patches, COUNTY_CROSSING)
    if stripes.geom_type != "MultiPolygon" or len(stripes.geoms) != 7:
        raise ValueError("県道の横断帯7本が見つかりません")
    branch = union_all([union_all(polygons(p.triangles[..., :2])) for p in patches if p.node == BRANCH])
    paint_on_branch = []
    for patch in patches:
        if patch.node.startswith("LINES_"):
            paint = union_all(polygons(patch.triangles[..., :2]))
            if paint.intersection(branch).area > .01:
                paint_on_branch.append(patch.node)
    if branch.is_empty or paint_on_branch:
        raise ValueError(f"枝道の横断歩道を再確認してください: {paint_on_branch}")
    for pole in report["poles"]:
        point = Point(pole["xy_m"])
        pole["county_crosswalk_distance_m"] = float(stripes.distance(point))
        pole["branch_road_distance_m"] = float(branch.distance(point))
        key = pole["id"]
        if key == "E" and (not pole["ground_source"].endswith("/1ROAD_track_sidewalk_047")
                           or pole["delta_xy_m"] > 3.):
            raise ValueError("E: 撮影推定位置に近い県道脇の歩道にありません")
        if key == "R" and not .05 <= pole["branch_road_distance_m"] <= .70:
            raise ValueError(f"{key}: 枝道の道ばたにありません")
        if key == "H" and not all(row["over_road"] and "/1ROAD_s1_" in row["over_road"]
                                  for row in pole["fixtures"]):
            raise ValueError("腕先の標識面が県道上にありません")
    return {**report, "boards": sum(len(p["fixtures"]) for p in report["poles"]),
            "county_crosswalk": COUNTY_CROSSING, "white_stripes": len(stripes.geoms),
            "branch_road": BRANCH, "branch_paint_meshes": paint_on_branch,
            "placement_reason": ("枝道に横断帯がない。北側は撮影推定位置に近い県道脇の歩道、"
                                 "南側は最寄りの枝道外縁に設置")}
