"""Export only the P07 meshes used by the trial, with original corner UVs and normals."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def extract(obj, prefix, arrays, materials):
    mesh = obj.data
    mesh.calc_loop_triangles()
    xyz = np.array([tuple(v.co) for v in mesh.vertices])
    normals = np.array([tuple(n.vector) for n in mesh.corner_normals])
    uv = np.array([tuple(v.uv) for v in mesh.uv_layers.active.data])
    slots = np.array([t.material_index for t in mesh.loop_triangles])
    vertices = np.array([tuple(t.vertices) for t in mesh.loop_triangles])
    loops = np.array([tuple(t.loops) for t in mesh.loop_triangles])
    for slot in np.unique(slots):
        triangles = slots == slot
        material = mesh.materials[slot]
        name = material.name.removeprefix("蓑毛石 ")
        corner_data = np.concatenate((xyz[vertices[triangles]], normals[loops[triangles]],
                                      uv[loops[triangles]]), axis=-1)
        corners, indices = np.unique(corner_data.reshape(-1, 8), axis=0, return_inverse=True)
        key = prefix + "/" + name
        arrays[key + "/corners"] = corners
        arrays[key + "/faces"] = indices.reshape(-1, 3)
        materials[name] = list(material.diffuse_color)


def main():
    source, gate, destination = map(Path, sys.argv[sys.argv.index("--") + 1:])
    instances = json.loads((source / "p07_bridge_targets.json").read_text())["instances"]
    arrays, palettes = {}, {}
    bpy.ops.wm.open_mainfile(filepath=str(source / "p07_bridge_yabu.blend"))
    for name in sorted({row["object"] for row in instances}):
        extract(bpy.data.objects[name], name, arrays, {})
    for edition, path in (("before", gate / "minoge_bus_before_p07.blend"),
                          ("after", gate / "minoge_bus.blend")):
        bpy.ops.wm.open_mainfile(filepath=str(path))
        roof = bpy.data.objects["仁王門・反りのある鉄板葺の入母屋"]
        if roof.parent.name != "dainichi_gate":
            raise ValueError("仁王門の制作元を特定できません")
        extract(roof, edition, arrays, palettes)
    np.savez(destination / "p07_geometry.npz", **arrays)
    (destination / "p07_roof_palette.json").write_text(json.dumps(palettes, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
