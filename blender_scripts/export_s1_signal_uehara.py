"""Export placed G01 loop triangles with exact UVs and smooth corner normals."""
import json
import os
from pathlib import Path
import re
import runpy
import sys

import bpy
import numpy as np

work, builder = map(Path, sys.argv[sys.argv.index("--") + 1:])
os.environ["UEHARA_LAYOUT"] = str(work / "layout.json")
os.environ["UEHARA_BLEND"] = str(work / "placed.blend")
runpy.run_path(str(builder))
root = bpy.data.collections["01 上原入口の信号"]
batches = {}
materials = {}
feet = {}
for pole in root.children:
    pole_id = pole.name.split()[-1]
    for obj in pole.objects:
        data = obj.data
        data.calc_loop_triangles()
        source_material = data.materials[0]
        lamp = re.fullmatch(r"lamp_(.+)_(V\d|P\d)(?:_walk)?_(green|yellow|red)", obj.name)
        if lamp:
            name = "s1_uehara_lamp_" + "_".join(lamp.groups())
            materials[name] = {"atlas": True}
        elif obj.name == f"柱_{pole_id}":
            name = "1WALL_s1_uehara_poles"
            materials[name] = {"color": [149, 154, 156]}
            feet[pole_id] = np.asarray([
                [tuple(data.vertices[i].co) for i in tri.vertices] for tri in data.loop_triangles
            ], dtype=np.float64)
        else:
            palette = {
                "亜鉛めっき鋼管": ("steel", [149, 154, 156]),
                "淡い灰白の灯器外箱": ("case", [222, 223, 216]),
                "取付金具": ("hardware", [131, 136, 134]),
                "窓のパッキン": ("rubber", [50, 56, 57]),
                "灰色の制御箱": ("control", [176, 180, 187]),
                "庇の外板と内側": ("hood", [197, 201, 197]),
                "自作原画・警戒帯と巻看板": ("print", None),
            }
            key, color = palette[source_material.name]
            name = "s1_uehara_" + key
            materials[name] = {"color": color} if color else {"atlas": True}
        uv_layer = data.uv_layers.active
        corners = []
        for tri in data.loop_triangles:
            corners.append([(
                *data.vertices[data.loops[loop].vertex_index].co,
                *(uv_layer.data[loop].uv if uv_layer else (0., 0.)),
                *data.corner_normals[loop].vector,
            ) for loop in tri.loops])
        batches.setdefault(name, []).extend(corners)
np.savez_compressed(work / "geometry.npz", **{name: np.asarray(tris) for name, tris in batches.items()})
np.savez_compressed(work / "pole_triangles.npz", **feet)
(work / "materials.json").write_text(json.dumps(materials), encoding="utf-8")
