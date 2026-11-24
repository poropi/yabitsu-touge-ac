"""Build and read back the white-lily bus stop meshes in the S1 roadside KN5."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import re

import numpy as np
from PIL import Image
import shapely
import shapely.affinity
from shapely.ops import nearest_points

from . import config, kn5, kn5_patch
from .manifest import Manifest
from . import s1_passive_assets as passive
from .nagoki_surface import SurfaceStack, paint_clearance, plane, surface
from .s1_roadside import (
    FILENAME, GROUP, Stop, highest_ground, read_ground, read_json, station_frame, support_heights,
)

ASSET = config.PROJECT_ROOT / "assets/landmarks/s1_bus_stop"
BAKED = config.DATA_PROCESSED / "landmarks/s1_bus_stop"
MAX_FLOAT_M = .15
MAX_BURIAL_M = .20
MAX_ROAD_DELTA_M = .30
SEARCH_RADIUS_M = 12.
LOD = (0., 0.)
POSITION_TOLERANCE_M = .001
LATERAL_STEP_M = .01
MATERIALS = ("bus_print", "bus_metal", "bus_concrete", "bus_paper")
PART_TRIANGLES = (276, 96, 20, 4)
TEXTURE_SIZES = {
    "bus_print": ("s1_bus_print", (1024, 1024)),
    "bus_metal": ("s1_bus_metal", (4, 4)),
    "bus_concrete": ("s1_bus_concrete", (256, 256)),
    "bus_paper": ("s1_bus_paper", (4, 4)),
}
BUS_NODE = re.compile(r"^s1_(s3_|osm_).+_bus_(print|metal|concrete|paper|rect_mat_\d+)$")
RECT = ASSET.with_name("s1_bus_stop_rect")
RECT_ATLAS = "s1_bus_rect_uehara_atlas"


@dataclass(frozen=True)
class Placement:
    stop: Stop
    front: np.ndarray
    z: float
    old_xy: np.ndarray | None = None
    lat_m: float | None = None
    surface_kind: str | None = None
    placement_status: str = "survey"
    reason: str = ""

    @property
    def frame(self):
        east, north = self.front
        return np.array([[-north, east], [-east, -north]])

    @property
    def origin(self):
        return np.r_[self.stop.xy, self.z]


def candidate_intervals(polygons, center, outward, extent):
    """Intersect paved surfaces with the measured station, merging triangle seams."""
    section = shapely.LineString([center, center + extent * outward])
    for kind, polygon in polygons.items():
        cross = polygon.intersection(section)
        for part in shapely.get_parts(cross):
            if not part.is_empty and part.geom_type == "LineString":
                limits = (shapely.get_coordinates(part) - center) @ outward
                yield kind, max(0., float(limits.min())), float(limits.max())


def find_stop(stop, center, tangent, ground, corners, extent):
    survey = stop.survey
    side = np.sign(survey.lat_m)
    outward = side * np.array([-tangent[1], tangent[0]])
    target = abs(survey.lat_m)
    front = -side * tangent
    seed = Placement(replace(stop, xy=center), front, 0., stop.xy)
    local_base, _ = world_mesh(corners, replace(seed, stop=replace(stop, xy=np.zeros(2))))
    bottom = underside(local_base)
    footprint = shapely.union_all(shapely.polygons(bottom[..., :2]))
    stack = ground_stack(ground)
    by_source = {p.source: p.surface_kind for p in ground}
    paved = [p for p in ground if not p.wall]
    try:
        _, target_source = highest_ground(paved, center + target * outward)
        target_kind = by_source[target_source]
    except ValueError:
        target_source, target_kind = None, "missing"
    rejected = {}
    polygons = {}
    for kind in ("sidewalk", "shoulder", "gutter"):
        parts = [upward(p.triangles) for p in ground if p.surface_kind == kind]
        if parts:
            polygons[kind] = shapely.union_all(shapely.polygons(np.concatenate(parts)[..., :2]))
    intervals = list(candidate_intervals(polygons, center, outward, extent))
    attempts = []

    def evaluate(kind, distance, status, reason):
        xy = center + distance * outward
        p = replace(seed, stop=replace(stop, xy=xy), lat_m=float(side * distance),
                    surface_kind=kind, placement_status=status, reason=reason)
        # Search and verify the same geometry precision as the saved KN5.
        move_xy = np.r_[xy, 0.]
        plan = shapely.affinity.translate(footprint, *xy)
        if kind != "gutter" and plan.difference(polygons[kind]).area > 1e-6:
            raise ValueError("台座の裾が指定の舗装面からはみ出します")
        cells = list(stack.coverage(plan))
        if not cells:
            raise ValueError("台座の下に接地面がありません")
        _, source = highest_ground(paved, xy)
        if by_source[source] != kind:
            raise ValueError(f"台座中心の露出面は {by_source[source]}（{source}）")
        z = min(float(plane(tri, shapely.get_coordinates(cell)).min()) for cell, tri in cells)
        base = (local_base + move_xy + [0., 0., z]).astype("<f4").astype(float)
        contact = verify_contact(stop.key, base, xy, ground, support=stack)
        return replace(p, z=z), contact

    # Exact target and geometric edge bounds are included in the 1 cm search.
    for kind, lo, hi in intervals:
        mid = (lo + hi) / 2
        if kind == survey.surface and survey.edge != "any":
            a, b = (lo, mid) if survey.edge == "road" else (mid, hi)
            attempts.append((0, kind, a, b, "survey"))
            attempts.append((1, kind, lo, hi, "edge_alternative"))
        elif kind == survey.surface:
            attempts.append((0, kind, lo, hi, "survey"))
        else:
            attempts.append((2, kind, lo, hi, "surface_alternative"))

    candidate_rows = []
    for priority, kind, lo, hi, status in attempts:
        for distance in np.unique(np.r_[lo, hi, np.clip(target, lo, hi),
                                        np.arange(lo, hi, LATERAL_STEP_M)]):
            candidate_rows.append((priority, abs(distance - target), distance, kind, status))
    checked = set()
    for _, shift, distance, kind, status in sorted(candidate_rows):
        if (distance, kind) in checked:
            continue
        checked.add((distance, kind))
        if status == "surface_alternative":
            reason = f"希望する面 {survey.surface} に同じ測点で設置できない"
        elif status == "edge_alternative":
            reason = f"{survey.surface} の指定側 {survey.edge} に設置できない"
        elif shift < 1e-8:
            reason = "調査位置のまま"
        elif target_kind != kind:
            reason = f"調査点の露出面は {target_kind}。指定の面へ移動"
        else:
            reason = "指定側と台座の接地を満たす位置へ移動"
        try:
            p, contact = evaluate(kind, distance, status, reason)
        except ValueError as e:
            rejected.setdefault(kind, str(e))
            continue
        return p, {
            "target_surface_source": target_source, "target_surface_kind": target_kind,
            "surface_intervals_m": intervals, "closest_rejection_by_surface": rejected,
            "chosen_contact_before_write": contact,
        }
    return None, {
        "target_surface_source": target_source, "target_surface_kind": target_kind,
        "surface_intervals_m": intervals, "closest_rejection_by_surface": rejected,
        "reason": "同じ測点・同じ側の舗装面で接地条件をすべて満たす候補がありません",
        "closest_candidate_lat_m": float(side * min(candidate_rows)[2]) if candidate_rows else None,
    }


def place_stops(track, files, stops, section, variants, *, overrides=None):
    if len(stops) != 19 or len({stop.key for stop in stops}) != 19:
        raise ValueError("バス停の設置地点は19か所必要です")
    frames = [station_frame(section, stop.survey.s_m) for stop in stops]
    extents = [max(12., abs(stop.survey.lat_m) + 2.) for stop in stops]
    patches = read_ground(track, files, [center for center, _ in frames],
                          radius=max(extents) + 1., overrides=overrides)
    placements, searches = [], {}
    for stop, (center, tangent), ground, extent in zip(stops, frames, patches, extents, strict=True):
        # A shape swap keeps the J04 origin and yaw. The original plinth
        # determines its position but the replacement post verifies its own foot.
        corners = variants["white_lily"][stop.name]["bus_concrete"]
        p, searches[stop.key] = find_stop(stop, center, tangent, ground, corners, extent)
        if p is not None:
            placements.append(p)
        else:
            searches[stop.key].update({"s_m": stop.survey.s_m, "target_lat_m": stop.survey.lat_m,
                                       "placement_status": "no_candidate"})
    return placements, searches


def read_white_lily():
    spec = read_json(ASSET / "asset.json")
    index = read_json(BAKED / "index.json")
    if set(index["materials"]) != set(MATERIALS):
        raise ValueError("白百合型の材質名が不一致")
    for path, expected in index["sources"].items():
        if sha256((config.PROJECT_ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"制作元がベイク時と異なります。再ベイクしてください: {path}")
    atlas = {stop["name"]: stop for stop in spec["atlas"]["stops"]}
    oranges = set(spec["atlas"]["side_plaque_stops"])
    variants = {}
    if len(atlas) != 13 or set(atlas) != set(index["variants"]) or not oranges <= set(atlas):
        raise ValueError("白百合型の13名称の対応表が不一致")
    for name, file in index["variants"].items():
        raw = (BAKED / file).read_bytes()
        if sha256(raw).hexdigest() != index["sha256"][file]:
            raise ValueError(f"ベイクデータの SHA-256 が不一致: {file}")
        with np.load(BytesIO(raw)) as source:
            corners, part, mat = source["corners"], source["part"], source["material"]
        expected = PART_TRIANGLES if name in oranges else PART_TRIANGLES[:3]
        if tuple(np.bincount(part)) != expected or set(mat) != set(MATERIALS) or not np.isfinite(corners).all():
            raise ValueError(f"{name}: 三角形、材質または頂点が不正です")
        variants[name] = {m: corners[mat == m] for m in MATERIALS}
    return spec, index, variants


def read_rect(work):
    spec = read_json(RECT / "asset.json")
    parts = passive.read_model(RECT, work, spec["mesh_triangles"])
    if len({part["name"] for part, _ in parts}) != spec["meshes"]:
        raise ValueError("角型バス停の制作元が部品数と一致しません")
    materials, corners_by_material = {}, {}
    for part, corners in parts:
        name = "bus_rect_" + part["id"]
        if part["name"] == "舗装から立つ角支柱":
            spec["support_material"] = name
        materials[name] = part
        corners_by_material.setdefault(name, []).append(corners[..., [0, 1, 2, 5, 6, 7, 3, 4]])
    if "support_material" not in spec:
        raise ValueError("角型バス停の接地用の支柱がありません")
    return spec, materials, {"上原入口": {m: np.concatenate(chunks) for m, chunks in corners_by_material.items()}}


def world_mesh(corners, placement):
    positions = corners[..., :3].copy()
    positions[..., :2] = positions[..., :2] @ placement.frame
    positions += placement.origin
    normals = corners[..., 3:6].copy()
    normals[..., :2] = normals[..., :2] @ placement.frame
    return positions, normals


def mesh_name(placement, material):
    return f"s1_{placement.stop.key}_{material}"


def enqueue_bus_stops(manifest, index, variants, placements, lod_out):
    for mat, settings in index["materials"].items():
        stem, size = TEXTURE_SIZES[mat]
        texture = stem + ".png"
        path = manifest.root / texture
        if source := settings.get("texture"):
            path.write_bytes((ASSET / source).read_bytes())
        else:
            rgb = tuple(round(c * 255) for c in settings["color"])
            Image.new("RGBA", size, (*rgb, 255)).save(path)
        manifest.add_material(mat, texture=texture)
    enqueue_meshes(manifest, variants, placements, lod_out)


def enqueue_meshes(manifest, variants, placements, lod_out):
    for pos in placements:
        for mat, corners in variants[pos.stop.shape][pos.stop.name].items():
            verts, normals = world_mesh(corners, pos)
            packed = np.concatenate([verts, normals, corners[..., 6:8]], axis=2).reshape(-1, 8)
            unique, inv = np.unique(packed, axis=0, return_inverse=True)
            manifest.add_mesh(GROUP, mesh_name(pos, mat), unique[:, :3], inv.reshape(-1, 3), unique[:, 6:8], mat,
                              normals=unique[:, 3:6] @ kn5.C.T, lod_out=lod_out)


def _validate_name(stop, xyz, uv, placement, spec):
    local = xyz - placement.origin
    local[..., :2] = local[..., :2] @ placement.frame.T
    y = local[..., 1]
    heights = local[..., 2].mean(1)
    atlas = {item["name"]: item for item in spec["atlas"]["stops"]}
    for is_back, sign in ((False, -1), (True, 1)):
        head = ((abs(y - sign * .039) < .0006).all(1)) & (heights > 1.887)
        head_xyz, head_uv = local[head], uv[head]
        if len(head_xyz) < 10 or not np.any(heights[head] >= 2.14):
            raise ValueError(f"{stop.key}: 表裏の名称面が欠けています")
        n = np.cross(head_xyz[:, 1] - head_xyz[:, 0], head_xyz[:, 2] - head_xyz[:, 0])
        if not (n[:, 1] * sign > 0).all():
            raise ValueError(f"{stop.key}: 名称面が裏返っています")
        tile = atlas[stop.name]
        selected = np.repeat(np.asarray(tile["uv_min"])[None, :], len(head_xyz), axis=0)
        if is_back and stop.name in {"落合入口", "小蓑毛", "才戸入口"}:
            selected[heights[head] < 2.14] = atlas["中丸橋"]["uv_min"]
        s = .5 + head_xyz[..., 0] * -sign / spec["dimensions_m"]["head_print_width"]
        t = (head_xyz[..., 2] - 1.887) / (2.452 - 1.887)
        expected = selected[:, None, :] + np.stack([s, t], axis=2) * (248 / 1024)
        if np.max(abs(head_uv - expected)) > .00025:
            raise ValueError(f"{stop.key}: 名称のUVが対応表と一致しません")


def upward(triangles):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return triangles[cross[:, 2] > 1e-9]


def underside(base):
    cross = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
    return base[(cross[:, 2] < -1e-9) & (base[:, :, 2].max(1) <= base[..., 2].min() + .034)]


def ground_stack(patches):
    return SurfaceStack(surface([upward(p.triangles) for p in patches if not p.wall]))


def wall_plan_above(triangle, z):
    """Project the section of a wall triangle above the bottom of the base."""
    points = []
    for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
        if a[2] > z:
            points.append(a[:2])
        if (a[2] > z) != (b[2] > z):
            points.append(a[:2] + (b[:2] - a[:2]) * ((z - a[2]) / (b[2] - a[2])))
    return shapely.MultiPoint(points).convex_hull


def verify_contact(key, base, center, patches, *, support=None):
    bottom = underside(base)
    if not len(bottom):
        raise ValueError(f"{key}: 台座の裾を検査できません")
    bottom_z = float(bottom[..., 2].min())
    plan = shapely.union_all(shapely.polygons(bottom[..., :2]))
    center_point = shapely.Point(center)
    road = []
    walls = []
    for patch in patches:
        if patch.wall:
            for tri in patch.triangles:
                if tri[:, 2].max() > bottom_z:
                    hit = wall_plan_above(tri, bottom_z)
                    if not hit.is_empty:
                        walls.append((float(plan.distance(hit)), patch.source))
        if patch.carriageway:
            for tri in upward(patch.triangles):
                poly = shapely.Polygon(tri[:, :2])
                if plan.intersection(poly).area > 1e-8:
                    raise ValueError(f"{key}: 台座が車道に重なる: {patch.source}")
                _, nearest = nearest_points(center_point, poly)
                road.append((float(center_point.distance(nearest)), -float(plane(tri, [nearest.x, nearest.y])),
                             patch.source))
    wall_gap, wall_source = min(walls, default=(None, None))
    if wall_gap == 0:
        raise ValueError(f"{key}: 台座の範囲に底より高い擁壁があります: {wall_source}")
    if not road:
        raise ValueError(f"{key}: 最寄りの車道が見つかりません")
    road_xy_gap, neg_road_z, road_source = min(road)
    road_delta = bottom_z + neg_road_z
    if abs(road_delta) > MAX_ROAD_DELTA_M:
        raise ValueError(f"{key}: 車道との高さの差 {road_delta:+.3f} m: {road_source}")

    ground = [p for p in patches if not p.wall]
    contact = paint_clearance(bottom, support if support is not None else ground_stack(ground))
    if contact["unsupported_m2"] > 1e-6:
        raise ValueError(f"{key}: 台座の下に接地面がありません: {contact['unsupported_m2']:.6f} m²")
    if contact["max_m"] > MAX_FLOAT_M:
        raise ValueError(f"{key}: 台座の裾の浮き {contact['max_m']:.3f} m")
    if contact["min_m"] < -MAX_BURIAL_M:
        raise ValueError(f"{key}: 台座の埋まり {-contact['min_m']:.3f} m")
    ground_z, source = highest_ground(ground, center)
    center_z = support_heights(bottom, center, upward=False)
    if not len(center_z):
        raise ValueError(f"{key}: 台座の実座標の中心を検査できません")
    return {
        "base_bottom_z_m": bottom_z,
        "ground_z_m": ground_z,
        "ground_source": source,
        "center_clearance_m": float(center_z.min() - ground_z),
        "footprint_clearance_min_m": contact["min_m"],
        "footprint_clearance_max_m": contact["max_m"],
        "footprint_samples": contact["vertices"],
        "footprint_m2": float(plan.area),
        "unsupported_m2": contact["unsupported_m2"],
        "carriageway_overlap_m2": 0.,
        "nearest_road_source": road_source,
        "nearest_road_z_m": -neg_road_z,
        "nearest_road_xy_m": road_xy_gap,
        "base_minus_road_m": road_delta,
        "nearest_wall_above_bottom_source": wall_source,
        "nearest_wall_above_bottom_xy_m": wall_gap,
    }


def verify_asset(path, specs, variants, placements, track, files, *, overrides=None):
    loaded = kn5.read_kn5(path)
    root = loaded["root"]
    if root["name"] != GROUP or root["cls"] != kn5.NODE_BASE or not np.array_equal(root["matrix"], np.eye(4)):
        raise ValueError("S1 roadside KN5 のルート変換が不正です")
    expected_names = {mesh_name(p, m) for p in placements for m in variants[p.stop.shape][p.stop.name]}
    names = Counter(n["name"] for n in root["children"] if BUS_NODE.fullmatch(n["name"]))
    if names != dict.fromkeys(expected_names, 1):
        raise ValueError("S1 roadside KN5 のバス停部品が不正です")
    nodes = {n["name"]: n for n in root["children"] if n["name"] in expected_names}
    materials = loaded["materials"]
    by_name = {m["name"]: m for m in materials if m["name"] in MATERIALS}
    if Counter(m["name"] for m in materials if m["name"] in MATERIALS) != dict.fromkeys(MATERIALS, 1):
        raise ValueError("S1 roadside KN5 のバス停材質が不正です")
    for name, mat in by_name.items():
        stem, size = TEXTURE_SIZES[name]
        texture = stem + ".dds"
        if (mat["shader"] != "ksPerPixel" or mat["props"].get("ksEmissive") != 0
                or mat["textures"] != [("txDiffuse", 0, texture)] or texture not in loaded["textures"]):
            raise ValueError(f"KN5 の材質・テクスチャが不正です: {name}")
        with Image.open(BytesIO(loaded["textures"][texture])) as img:
            if img.size != size:
                raise ValueError(f"絵の大きさが不一致: {texture}")

    # Recover centers from the read-back pole mesh via the baked midpoint.
    # Spatial terrain queries are performed again at the written positions.
    centers = []
    for p in placements:
        center_mat = specs[p.stop.shape].get("support_material", "bus_metal")
        node = nodes[mesh_name(p, center_mat)]
        xy = kn5_patch.world_vertices(node["vertices"])[node["indices"], :2].mean(0, dtype=np.float64)
        source = variants[p.stop.shape][p.stop.name][center_mat][..., :2].mean(axis=(0, 1), dtype=np.float64)
        centers.append(xy - source @ p.frame)
    grounds = read_ground(track, files, centers, radius=SEARCH_RADIUS_M, overrides=overrides)
    rows = []
    for p, center, ground in zip(placements, centers, grounds, strict=True):
        triangles = {}
        errors = [0., 0., 0.]
        for mat, source in variants[p.stop.shape][p.stop.name].items():
            name = mesh_name(p, mat)
            node = nodes[name]
            if (node["cls"] != kn5.NODE_MESH or node["children"] or not node["active"] or not node["visible"]
                    or not node["renderable"] or node["transparent"] or node["lod"] != LOD
                    or name[0].isdigit() or materials[node["material"]]["name"] != mat):
                raise ValueError(f"新標識のノード設定が不正です: {name}")
            fac = node["indices"].reshape(-1, 3)
            pos = kn5_patch.world_vertices(node["vertices"])[fac]
            uv = node["vertices"][:, 6:8][fac] * [1, -1] + [0, 1]
            expected, normals = world_mesh(source, p)
            if expected.shape != pos.shape:
                raise ValueError(f"新標識の三角形数が不一致: {name}")
            part_errors = [np.max(abs(pos - expected)), np.max(abs(uv - source[..., 6:8])),
                           np.max(abs(node["vertices"][:, 3:6][fac] - normals @ kn5.C.T))]
            errors = np.maximum(errors, part_errors)
            if any(a > b for a, b in zip(part_errors, (POSITION_TOLERANCE_M, 1e-6, 1e-6), strict=True)):
                raise ValueError(f"新標識の頂点・法線または UV が不一致: {name}")
            if (np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1) <= 1e-8).any():
                raise ValueError(f"新標識の三角形が退化しています: {name}")
            if mat == "bus_print" and p.stop.shape == "white_lily":
                _validate_name(p.stop, pos, uv, p, specs[p.stop.shape])
            triangles[mat] = pos
        support_mat = specs[p.stop.shape].get("support_material", "bus_concrete")
        rows.append({
            "id": p.stop.key, "stop": p.stop.name, "xy_m": center.tolist(),
            "old_xy_m": p.old_xy.tolist(), "survey_source": p.stop.survey.source,
            "survey_s_m": p.stop.survey.s_m, "survey_lat_m": p.stop.survey.lat_m,
            "placed_s_m": p.stop.survey.s_m, "placed_lat_m": p.lat_m,
            "lateral_shift_m": p.lat_m - p.stop.survey.lat_m, "shape": p.stop.shape,
            "requested_surface_kind": p.stop.survey.surface, "requested_edge": p.stop.survey.edge,
            "surface_kind": p.surface_kind, "placement_status": p.placement_status, "reason": p.reason,
            "front_bearing_deg": float(np.degrees(np.arctan2(*p.front)) % 360),
            "triangles": sum(map(len, triangles.values())),
            **verify_contact(p.stop.key, triangles[support_mat], center, ground),
        })
        if p.stop.shape == "rect":
            rows[-1].update({
                "position_origin_m": p.origin.tolist(), "max_vertex_error_m": errors[0],
                "max_uv_error": errors[1], "max_normal_error": errors[2],
                "support_mesh": mesh_name(p, support_mat),
                "max_height_m": max(t[..., 2].max() for t in triangles.values()) - p.z,
            })
    return loaded, rows


def build_asset(workdir, output, track, files, stops, road, *, overrides=None, enqueue=None):
    """Build a replacement independently of the old sign meshes."""
    shapes = {stop.shape for stop in stops}
    if shapes - {"white_lily", "rect"}:
        raise ValueError(f"未登録のバス停形状: {shapes - {'white_lily', 'rect'}}")
    original, index, white_lily = read_white_lily()
    specs, variants = {"white_lily": original}, {"white_lily": white_lily}
    rect_export = workdir / "bus_rect"
    if "rect" in shapes:
        specs["rect"], rect_mats, variants["rect"] = read_rect(rect_export)
    placements, searches = place_stops(track, files, stops, road, variants, overrides=overrides)
    manifest = Manifest(workdir / "manifest")
    enqueue_bus_stops(manifest, index, variants, [p for p in placements if p.stop.shape == "white_lily"], LOD[1])
    if enqueue is not None:
        enqueue(manifest)
    if "rect" in shapes:
        for name, part in rect_mats.items():
            passive.material(manifest, rect_export, name, part, RECT_ATLAS)
        enqueue_meshes(manifest, variants, [p for p in placements if p.stop.shape == "rect"], LOD[1])
    path = kn5.write_from_manifest(manifest.save(), GROUP, output)
    loaded, rows = verify_asset(path, specs, variants, placements, track, files, overrides=overrides)
    for row in rows:
        row.update(searches[row["id"]])
    rows.extend({"id": stop.key, "stop": stop.name, **searches[stop.key]}
                for stop in stops if searches[stop.key].get("placement_status") == "no_candidate")
    return path, loaded, rows
