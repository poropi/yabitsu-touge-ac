"""K01・K03の配置と材質を、保存済みのBlenderから読み出す。"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender_scripts"))
from export_kominoge_t04 import material_info
from kitahara_goal import Kit
import kitahara_goal_walls as walls
from mathutils import Vector


def export(output, profiles):
    records, materials, images, arrays, roots = [], {}, {}, {}, {}
    for family in ("goal", "around"):
        asset = ROOT / "assets/landmarks" / f"kitahara_{family}"
        rows = json.loads((asset / "layout.json").read_text())["objects"]
        bpy.ops.wm.open_mainfile(filepath=str(asset / f"kitahara_{family}.blend"))
        bpy.context.preferences.filepaths.file_preview_type = "NONE"
        ids = {r["id"] for r in rows if r.get("placed", True)}
        by_root = {r.get("root", r["id"]): r["id"] for r in rows if r["id"] in ids}
        if family == "goal" and profiles:
            kit = Kit()
            originals = set(profiles)
            by_root = {key: val for key, val in by_root.items() if val not in originals}
            cache = {}
            for ident, spec in profiles.items():
                root = bpy.data.objects.new("K04_" + ident, None)
                bpy.context.scene.collection.objects.link(root)
                kit.current = root
                by_root[root.name] = ident
                style = spec["style"]
                mats = {
                    "face": bpy.data.materials[f"北原・谷積み {style}"],
                    "cap": bpy.data.materials["北原・天端コンクリート"],
                    "drain": bpy.data.materials["北原・水抜きの薄いふち"],
                    "inside": bpy.data.materials["北原・水抜きの奥"],
                }
                walls.BATTER = spec["batter"]
                points = [(Vector(p[:2]), p[2], p[3]) for p in spec["line"]]
                root.location = spec["origin"]
                walls.wall(kit, ident, points, spec["side"], mats, cache,
                           drains=ident not in {"wall_west_entry", "wall_west_after", "wall_west_between"})
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in sorted(bpy.context.scene.objects, key=lambda ob: ob.name):
            owner = obj
            while owner.parent is not None:
                owner = owner.parent
            if obj.type != "MESH" or owner.name not in by_root:
                continue
            ident = by_root[owner.name]
            roots[ident] = list(owner.matrix_world.translation)
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            mesh.calc_loop_triangles()
            xyz = np.array([tuple(evaluated.matrix_world @ v.co) for v in mesh.vertices])
            normal_matrix = evaluated.matrix_world.to_3x3().inverted().transposed()
            normals = np.array([tuple((normal_matrix @ n.vector).normalized()) for n in mesh.corner_normals])
            layer = mesh.uv_layers.active
            uv = np.array([tuple(v.uv) for v in layer.data]) if layer else np.zeros((len(mesh.loops), 2))
            slots = defaultdict(list)
            for tri in mesh.loop_triangles:
                slots[tri.material_index].append(tri)
            for slot, triangles in sorted(slots.items()):
                mat = evaluated.material_slots[slot].material
                key = f"{family}:{mat.name}"
                if key not in materials:
                    materials[key] = material_info(mat, output, images, "k04", image_scope=family, procedural=True)
                corner = np.array([tuple(t.loops) for t in triangles])
                vertex = np.array([tuple(t.vertices) for t in triangles])
                if evaluated.matrix_world.to_3x3().determinant() < 0:
                    corner = corner[:, ::-1]
                    vertex = vertex[:, ::-1]
                raw = np.concatenate([xyz[vertex], uv[corner], normals[corner]], axis=2).reshape(-1, 8)
                unique, inverse = np.unique(raw, axis=0, return_inverse=True)
                part = f"part_{len(records):04}"
                arrays[part], arrays[part + "_faces"] = unique, inverse.reshape(-1, 3)
                records.append({"key": part, "id": ident, "name": obj.name, "material": key})
            evaluated.to_mesh_clear()
        if ids - roots.keys():
            raise ValueError(f"書き出せなかった配置: {ids - roots.keys()}")
    np.savez_compressed(output / "parts.npz", **arrays)
    (output / "parts.json").write_text(json.dumps(
        {"parts": records, "materials": materials, "roots": roots}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    destination = Path(args[0]).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    export(destination, json.loads(Path(args[1]).read_text()) if len(args) > 1 else {})
