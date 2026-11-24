"""小蓑毛の鳥居の周囲。既存の建物を部品ごとに照合し、測った家・畑・林・柵を配置する。"""
from collections import Counter, defaultdict
from zlib import crc32

import json
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString, Polygon

from . import (buildings, config, crosssection, dress_mountain, environment_night,
               facades, forest_light, house_kit, kn5, kn5_patch, meshgen, nagoki,
               start_lot, town)


# 地理院の建物外周線から以前に作った家。東の林・畑を2024/2025年撮影の写真で照合。
REMOVED_HOUSES = {
    "g1059_m2257": (1018, "林と畑の境", ["west_pass", "down_mid", "down_far"]),
    "g1065_m2261": (474, "林と畑の境", ["west_pass", "down_mid", "down_far"]),
    "g1068_m2270": (1400, "畑の黒い畝", ["west_pass", "up_near", "down_mid"]),
    "g1054_m2268": (950, "畑", ["west_pass", "up_near", "down_mid"]),
    "g1053_m2276": (362, "畑", ["west_pass", "up_near", "down_mid"]),
}
# 屋根材の色・形はユーザー写真と地上写真からの推定。旧ノード側の面数は照合用。
MOVED_HOUSES = {
    "g1057_m2296": (1728, "house_se_dark", "#4A4A4A", "gable"),
    "g1069_m2298": (1554, "house_se_orange", "#B57A4A", "hip"),
    "g1011_m2302": (2420, "house_sw_blue", "#3A5A8C", "hip"),
}
WINDOW_MATERIALS = {"hk_win_silver", "hk_win_bronze"}
TREE_MATERIAL = "yabitsu_treelight_61"
SOURCE_BUILDINGS = config.DATA_MANUAL / "track_buildings.json"


def _source_houses():
    old_ids = REMOVED_HOUSES.keys() | MOVED_HOUSES.keys()
    houses = {b.id: b for b in buildings.load(SOURCE_BUILDINGS) if b.id in old_ids}
    if houses.keys() != old_ids:
        raise ValueError("小蓑毛の対象家屋が元データに揃っていません")
    sec = crosssection.Section.load_json(config.DATA_PROCESSED / "track_section.json")
    _, _, road_line, road_xy = house_kit.split([], sec)
    avoid = shapely.union_all([start_lot.road_formation(sec, 0.0, float(sec.s[-1])).buffer(1.0),
                               *(split.area().buffer(0.5) for split in nagoki.load_splits(sec))])
    source = {}
    for building_id, house in houses.items():
        parts, _ = house_kit.house_meshes([house], lambda x, y: np.zeros_like(x), road_xy,
                                         near_line=road_line, avoid=avoid)
        source[building_id] = parts
    return houses, road_xy, source


def _face_signature(corners):
    """AC 座標の X/Z だけを用いる指紋。共有ノードの面順、高さ、法線には依存しない。"""
    corners = np.asarray(corners, dtype="<f4")
    x = corners[:, :, 0].view("<u4").astype("<u8")
    z = corners[:, :, 2].view("<u4").astype("<u8")
    return np.sort((x << 32) | z, axis=1).view("V24").ravel()


def _house_signatures(source):
    owned = defaultdict(list)
    for building_id, parts in source.items():
        parts_by_material = defaultdict(list)
        for _, verts, faces, _, material, _ in parts:
            xyz = (verts @ kn5.C.T).astype("<f4")
            parts_by_material[material].append(_face_signature(xyz[kn5._triangles(faces)]))
        for material, signatures in parts_by_material.items():
            owned[material].append((building_id, np.concatenate(signatures)))
    return owned


def _indices_edit(flat, node, faces, keep):
    """元の頂点・UV・法線と、残す三角形の16-bitインデックスをそのまま保存する。"""
    payload = kn5_patch.indices_payload(flat, node, faces[keep])
    if payload:
        head = node.indices_at - node.start
        if payload[:head - 4] != flat.data[node.start:node.indices_at - 4]:
            raise ValueError(f"{node.name}: 残した頂点またはヘッダが変わりました")
        size = faces[keep].nbytes
        if payload[head:head + size] != faces[keep].tobytes():
            raise ValueError(f"{node.name}: 対象外の三角形が変わりました")
    return payload, {"triangles_preserved": int(keep.sum()), "vertices_bytes_preserved": node.vertex_count * 44 if payload else 0}


def _relocated_houses(houses, road_xy, features, ground_z):
    meshes, report = [], {}
    for building_id, (_, key, roof, kind) in MOVED_HOUSES.items():
        old = houses[building_id]
        roof_polygon = Polygon(features[key]).buffer(0)
        c, length, width, angle = house_kit.rect_of(roof_polygon, road_xy)
        roof_fill = roof_polygon.area / (length * width)
        if roof_fill < .9:
            # 張り出しのある屋根は外接四角形の角まで塞がず、主屋を重心へ合わせる。
            c = np.asarray(roof_polygon.centroid.coords[0])
            length, width = np.sqrt(roof_fill) * np.array([length, width])
        # 写真は軒先まで。キットは壁線から軒を約0.6 mずつ出す。
        rect = c, length - 1.1, width - 1.2, angle
        parts, palette = house_kit.house_parts(
            building_id, roof_polygon, ground_z, road_xy, storeys=old.storeys, near=True,
            wall=old.wall, roof=roof, roof_type=kind, rect=rect, clad=facades.cladding_of(old),
        )
        for name, *mesh in parts:
            prefix = "1WALL_" if name.startswith("1WALL_") else ""
            meshes.append((f"{prefix}t02_{name.removeprefix(prefix)}", *mesh))
        roof_v = next(v for _, v, _, _, m, _ in parts if m == palette["roof"])
        outline = shapely.MultiPoint(roof_v[:, :2]).convex_hull
        old_center = np.array(old.footprint.centroid.coords[0])
        report[building_id] = {
            "feature": key, "old_xy_m": old_center.tolist(), "roof_center_xy_m": c.tolist(),
            "delta_m": float(np.linalg.norm(c - old_center)),
            "bearing_deg": float((90.0 - np.degrees(angle)) % 180.0),
            "roof_color": roof, "roof_type": kind,
            "roof_bounds_xy_m": np.r_[roof_v[:, :2].min(0), roof_v[:, :2].max(0)].tolist(),
            "roof_center_error_m": float(np.linalg.norm((roof_v[:, :2].max(0) + roof_v[:, :2].min(0)) / 2 - c)),
            "roof_overlap_ratio": float(outline.intersection(roof_polygon).area / outline.union(roof_polygon).area),
        }
    return meshes, report


def house_edits(flat, features, ground_z):
    """正式版の対象家屋だけから三角形を外し、新しい3棟の部品と照合結果を返す。"""
    houses, road_xy, source = _source_houses()
    signatures = _house_signatures(source)
    counts, edits, preserved = Counter(), {}, {}
    for node in flat.nodes.values():
        if "_c3_m8_hk_" not in node.name:
            continue
        material = flat.materials[node.material]
        if material not in signatures:
            continue
        vertices, faces = node.mesh(flat.data)
        actual = _face_signature(vertices[faces])
        remove = np.zeros(len(faces), dtype=bool)
        for building_id, expected in signatures[material]:
            selected = np.isin(actual, expected)
            if np.any(remove & selected):
                raise ValueError(f"{node.name}: 家の面が別の家に重複して照合されました")
            counts[building_id] += int(selected.sum())
            remove |= selected
        if remove.any():
            edits[node.name], preserved[node.name] = _indices_edit(flat, node, faces, ~remove)
    expected_counts = {name: info[0] for name, info in (REMOVED_HOUSES | MOVED_HOUSES).items()}
    if counts != expected_counts:
        raise ValueError(f"正式版の家の面数が照合値と一致しません: {dict(counts)}")
    meshes, moves = _relocated_houses(houses, road_xy, features, ground_z)
    return edits, meshes, {
        "removed_houses": {
            key: {"triangles": count, "land": land, "street_view": views,
                  "footprint": list(houses[key].footprint.exterior.coords)}
            for key, (count, land, views) in REMOVED_HOUSES.items()
        },
        "relocated_houses": {
            key: {"triangles_removed": counts[key], **placement} for key, placement in moves.items()
        },
        "shared_nodes": preserved,
    }


def _window_quad(q):
    c = q.mean(0)
    return c + (q - c) * .84 + environment_night._normal(q) * .012


def _house_windows(parts):
    for name, verts, faces, uv, material, _ in parts:
        if material not in WINDOW_MATERIALS:
            continue
        for face in faces:
            yield name, verts[face], uv[face]


def window_edits(flat, house_meshes):
    """既存の夜窓を家の面と同じ位置で照合し、移設先の窓ガラスに夜用の面を置く。"""
    _, _, old_parts = _source_houses()
    owner = {}
    for house_id, parts in old_parts.items():
        for _, q, _ in _house_windows(parts):
            key = np.round(_window_quad(q)[:, :2].mean(0), 3).tobytes()
            if key in owner and owner[key] != house_id:
                raise ValueError("別の家の窓が同じ位置です")
            owner[key] = house_id
    node = flat.nodes["env_window_hk_c3_m8"]
    v, faces = node.mesh(flat.data)
    if len(v) % 4:
        raise ValueError("夜窓の頂点数が4の倍数ではありません")
    xyz = kn5_patch.world_vertices(v).reshape(-1, 4, 3)
    # 正式版で丸められた頂点なので、0.3 mm 以下の同じ窓中心も照合する。
    points = np.array([np.frombuffer(key, dtype=float) for key in owner])
    by_index = list(owner.values())
    centers = xyz[:, :, :2].mean(1)
    distance = np.linalg.norm(centers[:, None] - points[None], axis=2)
    nearest = distance.argmin(1)
    remove = distance[np.arange(len(centers)), nearest] < .001
    counts = Counter(by_index[i] for i in nearest[remove])
    keep = ~remove[faces[:, 0] // 4]
    if np.any(faces // 4 != (faces[:, :1] // 4)):
        raise ValueError("夜窓の三角形が複数窓にまたがっています")
    edit, preserved = _indices_edit(flat, node, faces, keep)
    settings = json.loads((config.DATA_MANUAL / "environment_lights.json").read_text(encoding="utf-8"))
    quads = []
    for name, q, uv in _house_windows(house_meshes):
        u0, v0 = uv.min(0)
        if v0 < .49 and int(round(u0 * 4)) in (1, 2, 3):
            continue
        if np.ptp(q[:, 2]) < .6:
            continue
        key = f"{name}_{q.mean(0).tolist()}".encode()
        rng = np.random.default_rng(crc32(key) ^ settings["seed"])
        if rng.random() < settings.get("kit_window_share", .08):
            quads.append(_window_quad(q))
    # 元の環境用 KN5 と同じ両面の窓。材質値・夜間設定は共有する。
    meshes = []
    if quads:
        vertices = np.concatenate(quads)
        triangles = np.concatenate([np.array([[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]]) + 4 * k
                                    for k in range(len(quads))])
        meshes.append(("env_window_t02", vertices, triangles, np.zeros((len(vertices), 2)), "env_window", True))
    return {node.name: edit} if remove.any() else {}, meshes, {
        "removed_windows": dict(counts), "new_windows": len(quads), "shared_node": preserved,
    }


def _guardrail(line, ground_z):
    points = np.asarray(line, float)
    if points[0, 1] > points[-1, 1]:
        points = points[::-1]
    rail = LineString(points)
    n = max(2, int(np.ceil(rail.length / .6)) + 1)
    s = np.linspace(0, rail.length, n)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(rail, s))
    tangent = np.gradient(xy, axis=0)
    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    z = ground_z(*xy.T)
    offset, beam_height = np.asarray(dress_mountain.BEAM).T
    end_flare = .14 * np.maximum(0, 1.0 - np.minimum(s, s[-1] - s) / .65) ** 2
    beam = meshgen.ribbon(*xy.T, heading, -end_flare[:, None] - offset,
                          z[:, None] + beam_height, s, u_scale=.5, v_scale=16.0, flip=True)
    yield ("t02_guardrail_beam", *beam, "guardrail", True)
    count = max(2, int(round((rail.length - 1.0) / 4.0)) + 1)
    posts = []
    for at in np.linspace(.5, max(.5, rail.length - .5), count):
        x, y = shapely.get_coordinates(shapely.line_interpolate_point(rail, at))[0]
        h = np.interp(at, s, np.unwrap(heading))
        x += np.sin(h) * (dress_mountain.POST_R + .02)
        y -= np.cos(h) * (dress_mountain.POST_R + .02)
        base = ground_z(np.array([x]), np.array([y]))[0]
        posts.append(dress_mountain.cylinder((x, y, base - .3), dress_mountain.POST_R,
                                             dress_mountain.POST_TOP + .3))
    yield ("t02_guardrail_posts", *start_lot._merge(posts), "guardrail", True)
    contact_height = z[:, None] + [-.25, .95]
    contact = meshgen.ribbon(*xy.T, heading, -np.c_[end_flare, end_flare], contact_height, s, flip=True)
    yield ("1WALL_t02_guardrail", *contact, "guardrail", False)


def _crop_strips(parcel):
    """畝を、実際の区画の長辺方向に並べる。畝の外周は畑の中に収める。"""
    if parcel.is_empty or parcel.area < .01:
        return Polygon()
    rect = np.array(parcel.minimum_rotated_rectangle.exterior.coords)[:4]
    first, second = rect[1] - rect[0], rect[2] - rect[1]
    vector = first if np.linalg.norm(first) >= np.linalg.norm(second) else second
    u = vector / np.linalg.norm(vector)
    v = np.array([-u[1], u[0]])
    bottom, top = np.min(rect @ v), np.max(rect @ v)
    left, right = np.min(rect @ u), np.max(rect @ u)
    stripes = []
    for row in np.arange(bottom + .37, top, .73):
        points = np.array([left * u + row * v, right * u + row * v])
        stripes.append(LineString(points).buffer(.20, cap_style="flat"))
    return shapely.union_all(stripes).intersection(parcel.buffer(-.16))


def _field_meshes(fields, parcels, ground_z, side):
    base_material = "t02_field_soil" if side == "east" else "t02_field_meadow"
    for k, field in enumerate(town.grid_drape(fields, ground_z, .035, cell=1.25, uv_scale=2.0)):
        yield (f"t02_field_{side}_{k}", *field, base_material, True)
    for k, (parcel, material) in enumerate(parcels):
        plot = parcel.intersection(fields)
        if side == "west":
            for j, soil in enumerate(town.grid_drape(plot, ground_z, .075, cell=1., uv_scale=1.8)):
                yield (f"t02_field_west_soil_{j}", *soil, "t02_field_soil", True)
        for j, row in enumerate(town.grid_drape(_crop_strips(plot), ground_z, .11, cell=.65, uv_scale=.75)):
            yield (f"t02_crops_{side}_{k}_{j}", *row, material, True)


def _local_tree(name, model, x, y, ground, height, yaw, *, crown_only=False):
    c, s = np.cos(yaw), np.sin(yaw)
    matrix = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    verts = model.verts @ matrix.T * (height / model.height) + [x, y, ground]
    face = model.faces
    if crown_only:
        face = face[np.all(model.verts[face, 2] > model.height * .27, axis=1)]
    uv = np.c_[model.uvs[:, 0], 1.0 - model.uvs[:, 1]]
    return name, *meshgen.compact(verts, face, uv), TREE_MATERIAL, True


def _tree_roots(path, bounds, models):
    """既存木のUV配列で個体の区切りを復元し、植え足しに使う根元を読む。"""
    low = np.asarray(bounds[:2]) - 4.
    high = np.asarray(bounds[2:]) + 4.
    uv_of = [(name.split("_", 1)[0], m, m.uvs.astype("<f4")) for name, m in models.items()]
    roots = []
    with kn5_patch.open_flat(path) as flat:
        for node in flat.nodes.values():
            if not node.name.startswith(("treelight_near_", "treelight_far_")):
                continue
            x, _, ac_z, radius = node.sphere
            center = np.array([x, -ac_z])
            if np.any(center + radius < low) or np.any(center - radius > high):
                continue
            vertices, _ = node.mesh(flat.data)
            candidates = [(m, uv) for tag, m, uv in uv_of if node.name.startswith(f"treelight_{tag}_")]
            cursor = 0
            while cursor < len(vertices):
                for model, uv in candidates:
                    segment = vertices[cursor:cursor + len(uv)]
                    if np.array_equal(segment[:, 6:8], uv):
                        break
                else:
                    raise ValueError(f"{node.name}: 植木の部品をUVで特定できません")
                points = segment[model.verts[:, 2] == model.verts[:, 2].min(), :3]
                root = (points[:, [0, 2]] * [1., -1.]).mean(0)
                if np.all((low <= root) & (root <= high)):
                    roots.append(root)
                cursor += len(segment)
    return np.asarray(roots).reshape(-1, 2)


def _wood_meshes(woods, ground_z, existing_tree_kn5):
    if woods.is_empty:
        return
    models, _ = forest_light.load_assets(forest_light.CATALOG)
    rng = np.random.default_rng(3414)
    x0, y0, x1, y1 = woods.bounds
    xx, yy = np.meshgrid(np.arange(x0 + 1., x1, 4.6), np.arange(y0 + 1., y1, 4.6))
    points = np.column_stack((xx.ravel(), yy.ravel()))
    points += rng.uniform(-1., 1., points.shape)
    points = points[shapely.contains_xy(woods, *points.T)]
    if existing_tree_kn5 is not None:
        roots = _tree_roots(existing_tree_kn5, woods.bounds, models)
        if len(roots):
            distance = np.linalg.norm(points[:, None] - roots[None], axis=2)
            points = points[distance.min(1) > 3.2]
    culms = house_kit.Parts()
    for i, (x, y) in enumerate(points):
        ground = ground_z(np.array([x]), np.array([y]))[0]
        is_bamboo = (i % 4 == 0) or ((i % 3 == 0) and x < x0 + 10.)
        height = rng.uniform(5.8, 8.4) if is_bamboo else rng.uniform(7.8, 12.2)
        key = "near_broadleaf_b" if i % 2 else "near_broadleaf_a"
        model = models[key]
        if is_bamboo:
            for tip in rng.uniform(-.9, .9, (6, 2)):
                foot = tip * .48 + [x, y]
                base = ground_z(np.array([foot[0]]), np.array([foot[1]]))[0]
                culms.cyl("t02_bamboo_stem", [*foot, base - .12],
                          [x + tip[0], y + tip[1], ground + height * rng.uniform(.77, .91)],
                          rng.uniform(.021, .037), seg=5)
        yield _local_tree(f"t02_woods_{i:03d}", model, x, y, ground, height,
                          rng.uniform(0., 2. * np.pi), crown_only=is_bamboo)
    yield from culms.items("t02_bamboo", "")


def surround_meshes(features, ground_z, *, exclude=None, existing_tree_kn5=None):
    """地面の高さを引数に受けて周囲を生成する。各座標はコースのローカル XY。"""
    occupied = [Polygon(features[key]).buffer(.5) for _, key, _, _ in MOVED_HOUSES.values()]
    if exclude is not None:
        occupied.append(exclude)
    occupied = shapely.union_all(occupied)
    fields = {}
    for side in ("east", "west"):
        fields[side] = Polygon(features[f"fields_{side}"]).buffer(0).difference(occupied)
        bed_key = f"crop_beds_{side}"
        bed_material = "t02_field_mulch" if side == "east" else "t02_field_crop"
        parcels = [(Polygon(features[bed_key]).buffer(0), bed_material)]
        if side == "east":
            parcels.append((Polygon(features["crop_beds_east_near_road"]).buffer(0), "t02_field_crop"))
        yield from _field_meshes(fields[side], parcels, ground_z, side)
    woods = Polygon(features["woods_east"]).buffer(0).difference(occupied.union(fields["east"]))
    yield from _wood_meshes(woods, ground_z, existing_tree_kn5)
    yield from _guardrail(features["guardrail_ne"], ground_z)


def texture_images():
    """周囲で追加した材質の絵。写真を貼り付けず、既存の屋根模様と手続き模様を使う。"""
    from . import textures

    return {
        "hkr_B57A4A": facades.roof_image("#B57A4A"),
        "t02_field_soil": Image.fromarray(textures._gray(256, 3414, .35, .115, (1.04, .85, .61), coarse=22)),
        "t02_field_crop": Image.fromarray(textures._gray(128, 3415, .43, .20, (.66, 1.02, .38), coarse=18)),
        "t02_field_meadow": Image.fromarray(textures._gray(256, 3416, .42, .13, (.73, .86, .49), coarse=26)),
        "t02_field_mulch": Image.fromarray(textures._gray(128, 3417, .265, .065, (1., .96, .86), coarse=22)),
        "t02_bamboo_stem": Image.new("RGB", (4, 4), (102, 118, 56)),
    }
