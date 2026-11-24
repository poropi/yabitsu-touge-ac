"""Read the accepted blend and export the 13 UV variants without saving a blend."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/landmarks/s1_bus_stop"
AUTHORING = ROOT / "blender_scripts/s1_bus_stop.py"
MATERIALS = {
    "自作面板・掲示（非発光）": "bus_print",
    "巻縁・銀色金属": "bus_metal",
    "台座・露出骨材": "bus_concrete",
    "案内札の裏": "bus_paper",
}
PARTS = ("コンクリート台", "首掛けの案内札", "側面ポイント表示")


def srgb(value):
    return 12.92 * value if value <= .0031308 else 1.055 * value ** (1 / 2.4) - .055


def bake(out):
    spec = json.loads((ASSET / "asset.json").read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(ASSET / spec["source"]))
    api = runpy.run_path(str(AUTHORING))
    objects = [bpy.data.objects[name] for name in (api["FACE_NAME"], *PARTS)]
    out.mkdir(parents=True, exist_ok=True)
    materials = {}
    for original, name in MATERIALS.items():
        mat = bpy.data.materials[original]
        bsdf = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        if bsdf.inputs["Emission Strength"].default_value:
            raise ValueError(f"{original}: emission is enabled")
        link = bsdf.inputs["Base Color"].links
        if link:
            img = link[0].from_node.image
            source = ASSET / Path(img.filepath).name
            if bytes(img.packed_file.data) != source.read_bytes():
                raise ValueError(f"{source}: the blend and external image differ")
            materials[name] = {"texture": source.name}
        else:
            materials[name] = {"color": [srgb(float(c)) for c in bsdf.inputs["Base Color"].default_value[:3]]}
    variants = {}
    for stop in spec["atlas"]["stops"]:
        name, index = stop["name"], stop["tile_index"]
        api["set_stop"](name)
        bpy.context.view_layer.update()
        parts = []
        for part, obj in enumerate(objects):
            if obj.hide_render:
                continue
            mesh = obj.data
            mesh.calc_loop_triangles()
            uvs = mesh.uv_layers.active.data
            normal_matrix = obj.matrix_world.to_3x3().inverted().transposed()
            for tri in mesh.loop_triangles:
                material = MATERIALS[mesh.materials[tri.material_index].name]
                corners = []
                for loop in tri.loops:
                    pos = obj.matrix_world @ mesh.vertices[mesh.loops[loop].vertex_index].co
                    normal = (normal_matrix @ mesh.corner_normals[loop].vector).normalized()
                    corners.append([*pos, *normal, *uvs[loop].uv])
                parts.append((part, material, corners))
        suffix = f"{index:02d}.npz"
        np.savez_compressed(out / suffix, part=np.array([row[0] for row in parts]),
                            material=np.array([row[1] for row in parts]),
                            corners=np.array([row[2] for row in parts], dtype=np.float64))
        variants[name] = suffix
    inputs = (Path(__file__), AUTHORING, ASSET / spec["source"], ASSET / "asset.json",
              *(ASSET / mat["texture"] for mat in materials.values() if mat.get("texture")))
    manifest = {"sources": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in inputs},
                "materials": materials, "variants": variants,
                "sha256": {file: sha256((out / file).read_bytes()).hexdigest() for file in variants.values()}}
    (out / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"白百合型: {len(variants)} 種、元画像 {sum('texture' in m for m in materials.values())} 枚")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    bake(parser.parse_args(sys.argv[sys.argv.index("--") + 1:]).out)
