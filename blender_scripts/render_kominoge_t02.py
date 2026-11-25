"""Blender headless renderer for the actual KN5 meshes extracted by the T02 preview."""
import json
from pathlib import Path
import math
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_s1_roadside import material, mesh

source, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
spec = json.loads((source / "scene.json").read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = spec.get("samples", 16)
scene.render.resolution_x, scene.render.resolution_y = spec.get("view_size", [900, 600])
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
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
sun_data = bpy.data.lights.new("太陽", "SUN")
sun_data.energy = 2.3
sun_data.angle = math.radians(7)
sun = bpy.data.objects.new("太陽", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = Vector((-.42, .29, -.87)).to_track_quat("-Z", "Y").to_euler()
fill_data = bpy.data.lights.new("日陰の補助光", "SUN")
fill_data.energy = .88
fill_data.color = (.70, .82, 1.)
fill_data.use_shadow = False
fill = bpy.data.objects.new("日陰の補助光", fill_data)
scene.collection.objects.link(fill)
fill.rotation_euler = Vector((.49, -.39, -.78)).to_track_quat("-Z", "Y").to_euler()

cam = bpy.data.cameras.new("写真の視点")
cam.sensor_fit = "HORIZONTAL"
cam.clip_end = 40000
view = bpy.data.objects.new("写真の視点", cam)
scene.collection.objects.link(view)
scene.camera = view

mats = {}
with np.load(source / "scene.npz") as data:
    for key, name, meta in spec["meshes"]:
        lookup = meta["name"], meta["texture"]
        if lookup not in mats:
            mat = material(meta["name"], (.5, .5, .5), source / meta["texture"])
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
            if "normal_texture" in meta:
                detail = tree.nodes.new("ShaderNodeTexImage")
                detail.image = bpy.data.images.load(str(source / meta["normal_texture"]), check_existing=True)
                detail.image.colorspace_settings.name = "Non-Color"
                normal = tree.nodes.new("ShaderNodeNormalMap")
                tree.links.new(detail.outputs["Color"], normal.inputs["Color"])
                tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
            mats[lookup] = mat
        mesh(name, data[key + "_xyz"], data[key + "_faces"], mats[lookup],
             data[key + "_uv"], data[key + "_normals"])

for shot in spec["views"].values():
    cam.lens = cam.sensor_width / (2 * math.tan(math.radians(shot["fov"]) / 2))
    view.location = shot["position"]
    forward = Vector(shot["aim"])
    if "camera_up" in shot:
        up = Vector(shot["camera_up"])
        right = forward.cross(up).normalized()
        view.rotation_euler = Matrix([right, right.cross(forward), -forward]).transposed().to_euler()
    else:
        view.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(output / shot["filename"])
    bpy.ops.render.render(write_still=True)

cam.type = "ORTHO"
cam.ortho_scale = spec["top_size_m"]
scene.render.resolution_x = scene.render.resolution_y = 1562
view.location = 0, 0, 90
view.rotation_euler = 0, 0, 0
scene.render.filepath = str(output / "top.png")
bpy.ops.render.render(write_still=True)

for detail in spec.get("top_details", []):
    view.location.x, view.location.y = detail["offset_xy_m"]
    cam.ortho_scale = detail["width_m"]
    scene.render.resolution_x = scene.render.resolution_y = detail["pixels"]
    scene.render.filepath = str(output / detail["filename"])
    bpy.ops.render.render(write_still=True)
