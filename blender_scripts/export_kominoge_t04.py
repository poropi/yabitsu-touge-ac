"""Export reviewed Kominoge triangles, UVs, normals and packed artwork for T04."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import bpy
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/landmarks"
TORII_IDS = {"鳥居": "torii", "西灯籠": "lantern_west", "東灯籠": "lantern_east", "北東の石碑": "stele"}


def digest(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def snapshot(path, *, all_scenes=False):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    result = {"objects": {}, "images": {}}
    objects = bpy.data.objects if all_scenes else bpy.context.scene.objects
    for obj in sorted(objects, key=lambda item: item.name):
        info = {"matrix": [list(row) for row in obj.matrix_world], "type": obj.type}
        if obj.type == "MESH":
            mesh = obj.data
            info.update(vertices=digest(np.array([tuple(v.co) for v in mesh.vertices])),
                        faces=digest(np.array([i for f in mesh.polygons for i in (*f.vertices, -1)])),
                        uv={layer.name: digest(np.array([tuple(e.uv) for e in layer.data]))
                            for layer in mesh.uv_layers},
                        materials=[slot.material.name for slot in obj.material_slots],
                        surface=digest(np.array([p.material_index for p in mesh.polygons])))
        result["objects"][obj.name] = info
    for image in bpy.data.images:
        if image.packed_file:
            result["images"][image.name] = {"sha256": sha256(image.packed_file.data).hexdigest(),
                                            "size": list(image.size)}
    return result


def compare_save(output):
    import importlib

    module = importlib.import_module("kominoge_around")
    original = module.ASSET / "kominoge_around.blend"
    before = snapshot(original)
    # Redirect only the blend save. Model and texture inputs still use their reviewed paths.
    module.ASSET = output
    (output / "layout.json").write_bytes(original.with_name("layout.json").read_bytes())
    module.make()
    after = snapshot(output / original.name)
    if before != after:
        changes = {k: sorted(n for n in before[k].keys() | after[k].keys()
                             if before[k].get(n) != after[k].get(n)) for k in before}
        raise ValueError(f"保存前後の差: {changes}")
    (output / "blend_save_check.json").write_text(json.dumps(
        {"objects": len(before["objects"]), "meshes": sum(v["type"] == "MESH" for v in before["objects"].values()),
         "packed_images": len(before["images"]), "equal": True}, indent=2) + "\n")


def material_info(mat, output, images, prefix="t04", *, image_scope="", procedural=False):
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")

    def picture(node):
        image = node.image
        identity = image_scope + image.name
        if identity not in images:
            if not image.packed_file:
                raise ValueError(f"封入画像がありません: {image.name}")
            name = f"{prefix}_img_{len(images):02d}.png"
            (output / name).write_bytes(image.packed_file.data)
            images[identity] = {"filename": name, "source": Path(image.filepath).name, "size": list(image.size)}
        return images[identity]["filename"]

    base = bsdf.inputs["Base Color"]
    alpha = bsdf.inputs["Alpha"]
    cutoff = .30
    if alpha.is_linked and alpha.links[0].from_node.type == "MATH":
        cutoff = alpha.links[0].from_node.inputs[1].default_value
    normal = bsdf.inputs["Normal"]
    detail = None
    if normal.is_linked:
        node = normal.links[0].from_node
        source = node.inputs["Color" if node.type == "NORMAL_MAP" else "Height"].links[0].from_node
        if not procedural or source.type == "TEX_IMAGE":
            detail = {"texture": picture(source), "kind": node.type, "strength": node.inputs["Strength"].default_value}
        if detail and node.type == "BUMP":
            detail["distance"] = node.inputs["Distance"].default_value
    color_node = base.links[0].from_node if base.is_linked else None
    texture = picture(color_node) if color_node and (not procedural or color_node.type == "TEX_IMAGE") else None
    return {"source": mat.name, "color": list(base.default_value[:3]),
            "texture": texture,
            **({"procedural_color": True} if color_node and texture is None else {}),
            "alpha_cutoff": cutoff if alpha.is_linked else None, "opacity": alpha.default_value,
            "detail": detail}


def export(output):
    records, materials, arrays, images = [], {}, {}, {}
    for asset in ("kominoge_torii", "kominoge_around"):
        bpy.ops.wm.open_mainfile(filepath=str(ASSETS / asset / f"{asset}.blend"))
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in sorted(bpy.context.scene.objects, key=lambda item: item.name):
            if obj.type != "MESH":
                continue
            identity = obj.get("object_id") or TORII_IDS[obj.users_collection[0].name]
            ev = obj.evaluated_get(graph)
            mesh = ev.to_mesh()
            mesh.calc_loop_triangles()
            v = np.array([tuple(ev.matrix_world @ p.co) for p in mesh.vertices])
            n = np.array([tuple(ev.matrix_world.to_3x3() @ p.vector) for p in mesh.corner_normals])
            uv = np.array([tuple(l.uv) for l in mesh.uv_layers.active.data])
            by_mat = defaultdict(list)
            for tri in mesh.loop_triangles:
                by_mat[tri.material_index].append(tri)
            for slot, triangles in sorted(by_mat.items()):
                mat = obj.material_slots[slot].material
                if mat.name not in materials:
                    materials[mat.name] = material_info(mat, output, images)
                loops = np.array([tuple(t.loops) for t in triangles])
                faces = np.array([tuple(t.vertices) for t in triangles])
                data = np.concatenate([v[faces], uv[loops], n[loops]], axis=2).reshape(-1, 8)
                unique, indices = np.unique(data, axis=0, return_inverse=True)
                key = f"part_{len(records):03d}"
                arrays[key] = unique
                arrays[key + "_faces"] = indices.reshape(-1, 3)
                records.append({"key": key, "id": identity, "object": obj.name, "material": mat.name})
            ev.to_mesh_clear()
    np.savez_compressed(output / "parts.npz", **arrays)
    (output / "parts.json").write_text(json.dumps(
        {"parts": records, "materials": materials, "images": list(images.values())},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    output = Path(args[0]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (compare_save if len(args) == 2 and args[1] == "--check-save" else export)(output)
