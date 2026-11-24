"""Render textured S1 signal excerpts from calibrated camera views."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils import Quaternion
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_s1_roadside import material, mesh

source, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
spec = json.loads((source / "scene.json").read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = spec.get("samples", 16)
scene.cycles.use_denoising = True
scene.render.resolution_x = 1500
scene.render.resolution_y = 1000
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("昼の空")
world.use_nodes = True
background = world.node_tree.nodes["Background"]
background.inputs[0].default_value = (.48, .63, .84, 1)
background.inputs[1].default_value = .65
scene.world = world
sun_data = bpy.data.lights.new("太陽", "SUN")
sun_data.energy = 2.2
sun_data.angle = math.radians(9)
sun = bpy.data.objects.new("太陽", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = Vector((-.35, .34, -.87)).to_track_quat("-Z", "Y").to_euler()
camera_data = bpy.data.cameras.new("写真の視点")
camera_data.sensor_fit = "HORIZONTAL"
camera_data.clip_end = 112
camera = bpy.data.objects.new("写真の視点", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera

mats = {}
lamps = {}
with np.load(source / "scene.npz") as data:
    for key, name, meta in spec["meshes"]:
        lookup = meta["name"], meta["texture"]
        if lookup not in mats:
            mat = material(meta["name"], (.5, .5, .5), source / meta["texture"])
            tree = mat.node_tree
            tex = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
            bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
            if meta["alpha"]:
                tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            if name.startswith(("s1_uehara_lamp_", "s1_fujidana_lamp_")):
                coords = tree.nodes.new("ShaderNodeTexCoord")
                offset = tree.nodes.new("ShaderNodeVectorMath")
                offset.operation = "ADD"
                tree.links.new(coords.outputs["UV"], offset.inputs[0])
                tree.links.new(offset.outputs[0], tex.inputs["Vector"])
                tree.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
                group, _, color = name.split("_lamp_", 1)[1].rsplit("_", 2)
                lamps[name] = group, color, offset.inputs[1], bsdf.inputs["Emission Strength"]
            mats[lookup] = mat
        mesh(name, data[key + "_xyz"], data[key + "_faces"], mats[lookup],
             data[key + "_uv"], data[key + "_normals"])

prefix = spec.get("output_prefix", "j02_signal1")
for shot, view in spec["views"].items():
    camera_data.lens = view["focal_px_half"] * camera_data.sensor_width / 750
    camera.location = view["position"]
    rotation = Vector(view["aim"]).to_track_quat("-Z", "Y")
    camera.rotation_euler = (rotation @ Quaternion((0, 0, 1), math.radians(view.get("roll_deg", 0)))).to_euler()
    for group, color, uv_offset, emission in lamps.values():
        active = view["phase"][group] == color
        uv_offset.default_value = (0, .25 if active else 0, 0)
        emission.default_value = 1.35 if active else 0
    scene.render.filepath = str(output / view.get("filename", f"{prefix}_{shot[5:]}.png"))
    bpy.ops.render.render(write_still=True)

camera_data.type = "ORTHO"
camera_data.ortho_scale = spec.get("ortho_scale", 1500 / 16.4)
if spec.get("square_top"):
    scene.render.resolution_x = scene.render.resolution_y = 720
    scene.cycles.samples = min(scene.cycles.samples, 4)
camera.location = 0, 0, 75
camera.rotation_euler = 0, 0, 0
scene.render.filepath = str(output / f"{prefix}_top.png")
bpy.ops.render.render(write_still=True)
