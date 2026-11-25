"""北原のKN5から読み出した形と材質を、Blenderでまとめて描く。"""
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_scripts"))
from render_s1_roadside import material


def mesh(name, xyz, faces, uv, normals, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(xyz.tolist(), [], faces.tolist())
    data.update()
    data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    layer = data.uv_layers.new()
    layer.uv.foreach_set("vector", np.ascontiguousarray(uv[faces].ravel(), dtype="f4"))
    data.normals_split_custom_set_from_vertices(normals.tolist())
    data.materials.append(mat)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)


def load_model(scene_path, spec):
    mats = {}
    with np.load(scene_path / "scene.npz") as data:
        for key, name, meta in spec["meshes"]:
            lookup = meta["name"], meta["texture"]
            if lookup not in mats:
                mat = material(meta["name"], (.5, .5, .5), scene_path / meta["texture"])
                tree = mat.node_tree
                tex = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
                bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
                if meta["alpha"]:
                    threshold = tree.nodes.new("ShaderNodeMath")
                    threshold.operation = "GREATER_THAN"
                    threshold.inputs[1].default_value = meta.get("alpha_ref", .30)
                    tree.links.new(tex.outputs["Alpha"], threshold.inputs[0])
                    tree.links.new(threshold.outputs[0], bsdf.inputs["Alpha"])
                elif meta.get("blend"):
                    tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                mats[lookup] = mat
            mesh(name, data[key + "_xyz"], data[key + "_faces"],
                 data[key + "_uv"], data[key + "_normals"], mats[lookup])


def sun(name, energy, vector, *, color=(1,1,1), shadows=True):
    data = bpy.data.lights.new(name, "SUN")
    data.energy = energy
    data.angle = math.radians(7)
    data.color = color
    data.use_shadow = shadows
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.rotation_euler = Vector(vector).to_track_quat("-Z", "Y").to_euler()


def setup(scene, spec):
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = spec["samples"]
    scene.render.resolution_x, scene.render.resolution_y = spec["view_size"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 18
    scene.view_settings.view_transform = "AgX"
    scene.world = bpy.data.worlds.new("昼の空")
    background = scene.world.node_tree.nodes["Background"]
    sky = scene.world.node_tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "HOSEK_WILKIE"
    sky.sun_direction = (.42, -.29, .87)
    sky.turbidity = 2.65
    palette = scene.world.node_tree.nodes.new("ShaderNodeMixRGB")
    palette.inputs[0].default_value = .27
    palette.inputs[1].default_value = (.22, .43, .72, 1.)
    scene.world.node_tree.links.new(sky.outputs["Color"], palette.inputs[2])
    scene.world.node_tree.links.new(palette.outputs[0], background.inputs["Color"])
    background.inputs[1].default_value = .88
    sun("太陽", 2.3, (-.42, .29, -.87))
    sun("日陰の補助光", .88, (.49, -.39, -.78), color=(.70, .82, 1.), shadows=False)

    camera = bpy.data.cameras.new("撮影位置")
    camera.sensor_fit = "HORIZONTAL"
    camera.clip_start = .05
    camera.clip_end = 16000
    view = bpy.data.objects.new("撮影位置", camera)
    scene.collection.objects.link(view)
    scene.camera = view
    return view


def main(source, output):
    spec = json.loads((source / "scene.json").read_text(encoding="utf-8"))
    started = perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    view = setup(scene, spec)
    load_model(source, spec)
    print(f"読み込み {len(spec['meshes'])} 部品・{perf_counter()-started:.2f} 秒", flush=True)

    for shot in spec["views"].values():
        scene.render.resolution_x, scene.render.resolution_y = shot["image_size"]
        view.data.lens = view.data.sensor_width / (2 * math.tan(math.radians(shot["fov"]) / 2))
        view.location = shot["position"]
        view.rotation_euler = Vector(shot["aim"]).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(output / shot["filename"])
        bpy.ops.render.render(write_still=True)

    view.data.type = "ORTHO"
    view.data.ortho_scale = spec["top"]["width_m"]
    view.data.clip_end = 1600
    scene.render.resolution_x = scene.render.resolution_y = spec["top"]["pixels"]
    view.location = 0, 0, 800
    view.rotation_euler = 0, 0, 0
    scene.render.filepath = str(output / "top.png")
    bpy.ops.render.render(write_still=True)
    print(f"描画 {len(spec['views'])+1} 枚・{perf_counter()-started:.2f} 秒", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[sys.argv.index("--") + 1:]))
