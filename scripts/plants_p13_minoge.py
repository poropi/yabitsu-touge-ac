"""Place P07's bridge vegetation and replace the seven affected roof mesh parts."""
from collections import defaultdict
import math

import numpy as np
from PIL import Image
import shapely
from scipy.spatial import cKDTree

from scripts.plants_p11_build import verify_materials
from scripts.plants_p13_build import MINOGE, P07_ASSET, P12, STAGE, WORK, YABU_MATERIAL, YABU_TEXTURE, read_json
from yabitsu import kn5, kn5_patch
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import Layout
from yabitsu.minoge_m06_audit import read_surfaces
from yabitsu.plants_std_geometry import projection_hits
from yabitsu.plants_std_kn5_patch import material_record, mesh_record, patch_with_tables, texture_record
from scripts.plants_p12_build import MATERIAL_SETTING

ROOF_ORIGIN = np.array([768.88626, -1305.20302, 324.26244])
ROOF_ROTATION = math.radians(-.8)
ROOF_PARTS = {"board": (50, 4), "dark": (51, 12), "edge": (52, 752), "lichen": (55, 80),
              "roof": (56, 344), "trim": (59, 80), "wood": (60, 72)}
RAFTER_MATERIAL = "p13_niomon_rafter_end"
RAFTER_TEXTURE = RAFTER_MATERIAL + ".dds"


def transform(corners, root, angle, scale):
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    xyz = (corners[:, :3] * scale) @ rotation + root
    normal = (corners[:, 3:6] / scale) @ rotation
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return xyz, normal, corners[:, 6:]


def encoded_pose(name, corners, faces, material, root, angle, scale):
    xyz, normal, uv = transform(corners, root, angle, scale)
    payload = mesh_record(name, xyz, normal, uv, faces, material)
    return payload, xyz.astype("<f4").astype(float)[faces]


def roof_edits(flat, arrays):
    edits, collision, audit, materials = {}, {}, {}, {}
    for label, (number, count) in ROOF_PARTS.items():
        name = f"1WALL_m04_approved_{number:03}"
        node = flat.nodes[name]
        vertices, faces = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(vertices)
        old, _, _ = transform(arrays[f"before/{label}/corners"], ROOF_ORIGIN, ROOF_ROTATION, 1.)
        source = old[arrays[f"before/{label}/faces"]]
        gap, matched = cKDTree(source.mean(axis=1)).query(xyz[faces].mean(axis=1))
        affected = gap < .0003
        if affected.sum() != count or len(np.unique(matched[affected])) != count:
            raise ValueError(f"旧屋根面の1対1対応が取れません: {name}")
        # Compare the three vertices independently of the exported start corner.
        wanted = source[matched[affected]]
        distance = np.linalg.norm(xyz[faces[affected], None, :] - wanted[:, None, :, :], axis=-1)
        if np.max(distance.min(axis=2)) > .0003:
            raise ValueError(f"旧屋根の頂点が合いません: {name}")
        edits[name] = kn5_patch.indices_payload(flat, node, faces[~affected])
        hidden = f"1WALL_p13_niomon_original_{label}"
        collision[hidden] = kn5_patch.invisible_mesh(flat, node, faces[affected], hidden)
        audit[label] = {"node": name, "old_roof_faces": count, "retained_other_faces": int((~affected).sum()),
                        "collision_node": hidden, "max_vertex_error_m": float(distance.min(axis=2).max())}
        materials[label] = node.material
    return edits, collision, audit, materials


def rafter_records(flat, wood):
    rgb_linear = np.array(read_json(STAGE / "p07_roof_palette.json")["light"][:3])
    rgb_srgb = np.where(rgb_linear < .0031308, 12.92 * rgb_linear, 1.055 * rgb_linear ** (1/2.4) - .055)
    color = tuple(np.rint(rgb_srgb * 255).astype(int))
    tex = texture_record(RAFTER_TEXTURE, kn5.dds_bytes(Image.new("RGBA", (4, 4), (*color, 255))))
    start, end = flat.material_ranges[wood]
    raw = kn5._In(flat.data[start:end])
    raw.string()
    material = kn5._Out()
    material.string(RAFTER_MATERIAL)
    donor = flat.diffuse_textures[wood].encode("ascii")
    replacement = kn5._Out()
    replacement.string(RAFTER_TEXTURE)
    suffix = raw.d[raw.p:]
    if not suffix.endswith(donor) or flat.normal_textures[wood] is not None:
        raise ValueError("垂木の既存木材質を複製できません")
    material.raw(suffix[:-len(donor) - 4])
    material.raw(replacement.b.getvalue())
    return tex, material.b.getvalue(), color


def build_minoge():
    targets = read_json(P07_ASSET / "p07_bridge_targets.json")["instances"]
    models = read_json(WORK / "p11_audit.json")["models"]
    hosts = {(key, row["id"]): row for key, group in models.items() for row in group["accepted"]}
    source = P12 / MINOGE
    temporary = STAGE / (MINOGE + ".new")
    layout_surfaces, _ = read_surfaces(P12, Layout())
    road = shapely.union_all(shapely.polygons(layout_surfaces["road"][:, :, :2]))
    gutter = shapely.union_all(shapely.polygons(layout_surfaces["gutter"][:, :, :2]))
    shapely.prepare(road)
    shapely.prepare(gutter)

    with kn5_patch.open_flat(source) as flat, np.load(STAGE / "p07_geometry.npz") as arrays:
        edits, additions, details, mats = roof_edits(flat, arrays)
        rafter_tex, rafter_mat, rafter_color = rafter_records(flat, mats["wood"])
        mats["light"] = len(flat.materials)
        with Image.open(P07_ASSET / "kuzu_susuki.png") as atlas:
            foliage = kn5.dds_bytes(atlas, alpha_ref=.3, pixel_format="DXT5")
        records = [rafter_tex, texture_record(YABU_TEXTURE, foliage)]
        material_records = [rafter_mat, material_record(YABU_MATERIAL, YABU_TEXTURE,
                                                        {**kn5.MATERIAL_PROPS, **MATERIAL_SETTING})]
        expected, placements = {}, []
        for label, material in mats.items():
            name = "p13_niomon_roof_" + label
            faces = arrays[f"after/{label}/faces"]
            additions[name], expected[name] = encoded_pose(name, arrays[f"after/{label}/corners"], faces,
                                                            material, ROOF_ORIGIN, ROOF_ROTATION, 1.)
        roof_count = sum(len(x) for x in expected.values())
        if roof_count != 2324:
            raise ValueError(f"P07屋根の面数が合いません: {roof_count}")
        for i, row in enumerate(targets):
            root = row["root"]
            if "audit_model" in row:
                host = hosts[row["audit_model"], row["id"]]
                if (host["root"], host["approved_model"], host["approved_individual"]) != (
                        root, row["approved_model"], row["approved_individual"]):
                    raise ValueError(f"P11 の宿主が合いません: {row['id']}")
                root = host["root"]
            prefix = row["object"] + "/P07_kuzu_susuki"
            faces = arrays[prefix + "/faces"]
            name = f"p13_minoge_bridge_yabu_{i:02}"
            additions[name], expected[name] = encoded_pose(name, arrays[prefix + "/corners"], faces,
                                                            len(flat.materials) + 1, root,
                                                            row["rotation_z"], np.array(row["scale"]))
            placements.append(dict(row, node=name, triangles=len(faces)))
        if sum(x["triangles"] for x in placements) != 39160:
            raise ValueError("P07 の追加面数が合いません")

        patch_with_tables(flat, temporary, edits, additions, records, material_records)
        with kn5_patch.open_flat(temporary) as saved:
            gutter_count = 0
            for name, wanted in expected.items():
                vertices, faces = saved.nodes[name].mesh(saved.data)
                actual = kn5_patch.world_vertices(vertices)[faces]
                np.testing.assert_array_equal(actual, wanted)
                if name.startswith("p13_minoge_bridge_"):
                    if projection_hits(actual, road).any():
                        raise ValueError(f"車道に重なるつる・草があります: {name}")
                    gutter_count += int(projection_hits(actual, gutter).sum())
            for group in details.values():
                old = flat.nodes[group["node"]]
                new = saved.nodes[group["collision_node"]]
                old_vertices, old_faces = old.mesh(flat.data)
                vertices, faces = new.mesh(saved.data)
                if group["node"] in saved.nodes:
                    _, retained = saved.nodes[group["node"]].mesh(saved.data)
                else:
                    retained = faces[:0]
                assert not saved.data[new.end - 1]
                np.testing.assert_array_equal(vertices, old_vertices)
                np.testing.assert_array_equal(np.unique(np.r_[faces, retained], axis=0),
                                              np.unique(old_faces, axis=0))
                assert len(faces) + len(retained) == len(old_faces)
            materials = verify_materials(saved, len(flat.materials) + 1, [YABU_MATERIAL])
            total_before, total_after = [sum(n.index_count // 3 for n in f.nodes.values()) for f in (flat, saved)]
            if total_after > total_before * 1.15:
                raise ValueError(f"面数の上限を超えました: {total_before} → {total_after}")
        temporary.replace(STAGE / MINOGE)
        audit = {"triangles_before": total_before, "triangles_after": total_after,
                 "unchanged_nodes": len(flat.nodes) - len(edits), "roof_faces_before": 1344,
                 "roof_faces_after": roof_count, "roof_original_collision_faces": 1344,
                 "roof_parts": details, "rafter_end_srgb": [int(c) for c in rafter_color], "vegetation_material": materials,
                 "bridge_faces": 39160, "bridge_road_overlap_faces": 0, "bridge_gutter_overlap_faces": gutter_count,
                 "placements": placements}
        write_json(WORK / "p13_minoge_audit.json", audit)
        print(total_before, "→", total_after, "bridge", len(placements), "roof", roof_count,
              "gutter overlap", gutter_count, flush=True)
