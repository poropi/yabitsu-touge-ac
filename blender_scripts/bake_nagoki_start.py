"""Export the reviewed Blender collections, retaining source UVs for supplied artwork."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/landmarks"
OUTPUT = ROOT / "data/processed/landmarks"
SPEC = ROOT / "data/manual/s3_nagoki_start.json"


def srgb(value):
    value = max(0, min(1, value))
    return 12.92 * value if value < .0031308 else 1.055 * value ** (1 / 2.4) - .055


def export_objects(collections):
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in sorted({obj for col in collections for obj in col.all_objects}, key=lambda o: o.name):
        if obj.type not in {"MESH", "CURVE", "FONT", "SURFACE"} or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        if mesh.loop_triangles:
            vs = np.array([tuple(evaluated.matrix_world @ v.co) for v in mesh.vertices])
            fs = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
            ls = np.array([tuple(t.loops) for t in mesh.loop_triangles], dtype=np.int32)
            uv = (np.array([tuple(l.uv) for l in mesh.uv_layers.active.data])[ls]
                  if mesh.uv_layers.active else np.zeros((*fs.shape, 2)))
            slots = [slot.material for slot in evaluated.material_slots]
            mid = np.array([t.material_index for t in mesh.loop_triangles])
            yield obj, vs, fs, uv, [(slots[i], mid == i) for i in np.unique(mid)]
        evaluated.to_mesh_clear()


def artwork(image, source, destination):
    path = source / "artwork" / Path(bpy.path.abspath(image.filepath)).name
    if path.is_file():
        shutil.copyfile(path, destination)
    elif image.packed_file:
        destination.write_bytes(image.packed_file.data)
    else:
        raise FileNotFoundError(path)


def bake_color(material, triangles, destination):
    """Bake Base Color alone, to a new UV atlas in the evaluated local-world geometry."""
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    mesh = bpy.data.meshes.new("I01 bake mesh")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("I01 bake object", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = material.copy()
    mesh.materials.append(mat)
    tree = mat.node_tree
    output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    base = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"]
    emit = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(base.links[0].from_socket, emit.inputs["Color"])
    tree.links.new(emit.outputs[0], output.inputs["Surface"])
    image = bpy.data.images.new("I01 bake color", 512, 512, alpha=False)
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    tree.nodes.active = target
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=.008)
    bpy.ops.object.mode_set(mode="OBJECT")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    bpy.ops.object.bake(type="EMIT", margin=3)
    image.filepath_raw = str(destination)
    image.file_format = "PNG"
    image.save()
    uv = np.array([tuple(loop.uv) for loop in mesh.uv_layers.active.data]).reshape(-1, 3, 2)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(image)
    return uv


def export(key, settings):
    asset = f"nagoki_start_{key}"
    source = ASSETS / asset
    bpy.ops.wm.open_mainfile(filepath=str(source / f"{asset}.blend"))
    collections = [col for col in bpy.context.scene.collection.children
                   if any(col.name.startswith(name) for name in settings["collections"])]
    if not collections:
        raise ValueError(asset)
    parts, batches = [], {}
    for obj, v, f, uv, materials in export_objects(collections):
        group = obj.users_collection[0].name
        for material, mask in materials:
            name = f"{asset}_{len(batches):03d}"
            batch = batches.setdefault(material.name, {"name": name, "material": material, "parts": []})
            triangles = v[f[mask]]
            valid = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                           triangles[:, 2] - triangles[:, 0]), axis=1) > 1e-9
            if not valid.any():
                continue
            part = {"object": obj.name, "collection": group, "material": batch["name"],
                    "triangles": triangles[valid], "uv": uv[mask][valid]}
            batch["parts"].append(part)
            parts.append(part)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dest = OUTPUT / asset
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix=f".{asset}-") as temporary:
        dst = Path(temporary)
        textures = {}
        for batch in batches.values():
            mat, name, rows = batch["material"], batch["name"], batch["parts"]
            if not rows:
                continue
            node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            base = node.inputs["Base Color"]
            images = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
            lamp = rows[0]["object"].startswith("lamp_")
            spec = {"source": mat.name, "color": [srgb(c) for c in base.default_value[:3]],
                    "texture": None, "alpha": bool(node.inputs["Alpha"].is_linked), "lamp": lamp,
                    "two_sided": bool(mat.get("two_sided")) or any(
                        token in mat.name for token in ("のぼり", "青布", "旗布", "羽型"))}
            if key == "pole":
                spec["two_sided"] = mat.name in {
                    "磁器と取付軸", "架線の黒い被覆", "遠景の裸線", "鉄塔の山形鋼",
                    "溶融亜鉛の金具", "くすんだ金具",
                }
                if mat.name == "磁器と取付軸":
                    spec["alpha_ref"] = .45
            if lamp:
                spec["color"] = [.10, .12, .13]
                if images:
                    artwork(images[0], source, dst / f"{name}_art.png")
                    spec["lamp_art"] = f"{name}_art.png"
            elif images:
                # Source signs and painted atlases retain their original pixels and UVs.
                image = base.links[0].from_node.image if base.is_linked and base.links[0].from_node.type == "TEX_IMAGE" else images[0]
                artwork(image, source, dst / f"{name}.png")
                spec["texture"] = f"{name}.png"
            elif base.is_linked:
                # The visor shader uses front/back facing, which a UV bake cannot encode.
                if mat.get("two_sided"):
                    spec["color"] = [.33, .35, .35]
                else:
                    uv = bake_color(mat, np.concatenate([row["triangles"] for row in rows]), dst / f"{name}.png")
                    pos = 0
                    for row in rows:
                        count = len(row["triangles"])
                        row["uv"] = uv[pos:pos + count]
                        pos += count
                    spec["texture"] = f"{name}.png"
            textures[name] = spec
        for i, part in enumerate(parts):
            packed = np.c_[part.pop("triangles").reshape(-1, 3), part.pop("uv").reshape(-1, 2)]
            values, ids = np.unique(packed, axis=0, return_inverse=True)
            fname = f"part_{i:04d}"
            np.savez_compressed(dst / f"{fname}.npz", v=values[:, :3],
                                uv=values[:, 3:], f=ids.reshape(-1, 3))
            part["name"] = fname
        sources = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(source.rglob("*")) if p.is_file() and p.suffix in {".blend", ".json", ".png", ".jpg"}}
        (dst / "index.json").write_text(json.dumps({"parts": parts, "materials": textures, "sources": sources},
                                                   ensure_ascii=False, indent=2) + "\n")
        dest.mkdir(exist_ok=True)
        for p in sorted(dst.iterdir(), key=lambda p: p.name == "index.json"):
            os.replace(p, dest / p.name)
    print(f"{asset}: {len(parts)} parts / {len(textures)} materials", flush=True)


if __name__ == "__main__":
    assets = json.loads(SPEC.read_text())["assets"]
    requested = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else list(assets)
    for key in requested:
        export(key, assets[key])
