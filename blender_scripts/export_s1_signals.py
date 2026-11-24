"""Read unmodified signal parts from the currently open, approved Blender model."""
import json
from pathlib import Path
import re
import sys

import bpy
import numpy as np

out = Path(sys.argv[sys.argv.index("--") + 1])
root, = (c for c in bpy.context.scene.collection.children if c.name.startswith("01 "))
parts = {}
batches = {}
for pole in sorted(root.children, key=lambda c: c.name):
    pole_id = pole.name.split()[-1]
    for obj in sorted(pole.objects, key=lambda ob: ob.name):
        data = obj.data
        data.calc_loop_triangles()
        lamp = re.fullmatch(r"lamp_(.+)_(V\d|P\d)(?:_walk)?_(green|yellow|red)", obj.name)
        if lamp:
            material = "lamp_" + "_".join(lamp.groups())
        elif obj.name == f"柱_{pole_id}":
            material = "poles"
        else:
            material = {
                "亜鉛めっき鋼管": "steel",
                "淡い灰白の灯器外箱": "case",
                "取付金具": "hardware",
                "窓のパッキン": "rubber",
                "灰色の制御箱": "control",
                "庇の外板と内側": "hood",
                "自作原画・警戒帯と巻看板": "print",
                "自作原画・歩行者自転車専用": "print",
            }[data.materials[0].name]
        uv_layer = data.uv_layers.active
        normal_matrix = obj.matrix_world.to_3x3()
        key = f"part_{len(parts):03}"
        parts[key] = {"pole": pole_id, "name": obj.name, "material": material}
        batches[key] = np.asarray([
            [(* (obj.matrix_world @ data.vertices[data.loops[i].vertex_index].co),
              *(uv_layer.data[i].uv if uv_layer else (0., 0.)),
              *(normal_matrix @ data.corner_normals[i].vector).normalized()) for i in tri.loops]
            for tri in data.loop_triangles
        ])
np.savez_compressed(out / "geometry.npz", **batches)
(out / "parts.json").write_text(json.dumps(parts, ensure_ascii=False), encoding="utf-8")
