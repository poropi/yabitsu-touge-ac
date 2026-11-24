"""Export triangle corners and packed diffuse artwork from an S1 source blend."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import bpy
import numpy as np


out = Path(sys.argv[sys.argv.index("--") + 1])
root, = (c for c in bpy.context.scene.collection.children if c.name.startswith("01 "))
parts, batches, materials = {}, {}, {}
groups = [(c.name.split()[0], c.objects) for c in sorted(root.children, key=lambda c: c.name)]
for pole, objects in groups or [(None, root.objects)]:
    for obj in sorted(objects, key=lambda item: item.name):
        mesh = obj.data
        mesh.calc_loop_triangles()
        uv = mesh.uv_layers.active
        world = obj.matrix_world
        normal_matrix = world.to_3x3().inverted().transposed()
        by_material = defaultdict(list)
        for tri in mesh.loop_triangles:
            by_material[tri.material_index].append([
                (*(world @ mesh.vertices[mesh.loops[i].vertex_index].co),
                 *(uv.data[i].uv if uv else (0., 0.)),
                 *(normal_matrix @ mesh.corner_normals[i].vector).normalized())
                for i in tri.loops
            ])
        for index, corners in by_material.items():
            mat = mesh.materials[index]
            if mat.name not in materials:
                shader, = (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                diffuse = shader.inputs["Base Color"]
                material = {"id": f"mat_{len(materials):02d}"}
                if diffuse.is_linked:
                    image = diffuse.links[0].from_node.image
                    filename = Path(image.filepath).name
                    (out / filename).write_bytes(image.packed_file.data)
                    material["texture"] = filename
                else:
                    color = diffuse.default_value[:3]
                    material["color"] = [12.92*c if c < .0031308 else 1.055*c**(1/2.4)-.055 for c in color]
                materials[mat.name] = material
            key = f"part_{len(parts):03d}"
            parts[key] = {"pole": pole, "name": obj.name, **materials[mat.name]}
            batches[key] = np.asarray(corners)

np.savez_compressed(out / "geometry.npz", **batches)
(out / "parts.json").write_text(json.dumps(parts, ensure_ascii=False), encoding="utf-8")
