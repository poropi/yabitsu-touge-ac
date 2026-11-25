"""承認済みの2つのBlendを、組み込み用の頂点・面・画像に取り出す。"""
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_kominoge_t04 import ASSETS, material_info, snapshot


def root(obj):
    while obj.parent is not None:
        obj = obj.parent
    return obj


def save_check(path, output):
    before = snapshot(path, all_scenes=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True, relative_remap=False)
    after = snapshot(output, all_scenes=True)
    if before != after:
        raise ValueError(f"画像・形状・配置を保持できませんでした: {path}")
    return {"objects": len(before["objects"]), "packed_images": len(before["images"])}


def export(output):
    records, materials, images, arrays, roots, saves = [], {}, {}, {}, {}, {}
    for asset, prefix in (("minoge_bus", "m01"), ("minoge_around", "m03")):
        path = ASSETS / asset / f"{asset}.blend"
        with TemporaryDirectory(dir=output) as scratch:
            saves[asset] = save_check(path, Path(scratch) / path.name)
        bpy.ops.wm.open_mainfile(filepath=str(path))
        for scene in sorted(bpy.data.scenes, key=lambda s: s.name):
            with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
                graph = bpy.context.evaluated_depsgraph_get()
                for obj in sorted(scene.objects, key=lambda o: o.name):
                    if obj.type != "MESH":
                        continue
                    owner = root(obj)
                    identity = obj.get("object_id") or owner.name
                    roots[identity] = {"enu": list(owner.matrix_world.translation), "asset": prefix}
                    ev = obj.evaluated_get(graph)
                    mesh = ev.to_mesh()
                    mesh.calc_loop_triangles()
                    xyz = np.array([tuple(ev.matrix_world @ v.co) for v in mesh.vertices])
                    normal_matrix = ev.matrix_world.to_3x3().inverted().transposed()
                    normals = np.array([tuple((normal_matrix @ n.vector).normalized()) for n in mesh.corner_normals])
                    uv = np.array([tuple(v.uv) for v in mesh.uv_layers.active.data])
                    slots = defaultdict(list)
                    for tri in mesh.loop_triangles:
                        slots[tri.material_index].append(tri)
                    for slot, triangles in sorted(slots.items()):
                        mat = obj.material_slots[slot].material
                        key = f"{prefix}:{mat.name}"
                        if key not in materials:
                            materials[key] = material_info(mat, output, images, "m04", image_scope=prefix, procedural=True)
                        corner = np.array([tuple(t.loops) for t in triangles])
                        vertex = np.array([tuple(t.vertices) for t in triangles])
                        raw = np.concatenate([xyz[vertex], uv[corner], normals[corner]], axis=2).reshape(-1, 8)
                        unique, inverse = np.unique(raw, axis=0, return_inverse=True)
                        part = f"part_{len(records):04d}"
                        arrays[part], arrays[part + "_faces"] = unique, inverse.reshape(-1, 3)
                        records.append({"key": part, "id": identity, "object": obj.name, "material": key})
                    ev.to_mesh_clear()
    np.savez_compressed(output / "parts.npz", **arrays)
    (output / "parts.json").write_text(json.dumps(
        {"parts": records, "materials": materials, "images": list(images.values()),
         "roots": roots, "save_check": saves}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    destination = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    export(destination)
