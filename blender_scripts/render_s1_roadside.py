"""Draw exact KN5 mesh cuts with decoded sign textures and simplified ground materials."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np


def material(name, color, texture=None):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = .85
    if texture:
        tex_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex_node.image = bpy.data.images.load(str(texture), check_existing=True)
        mat.node_tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def ground_color(name, node):
    if "line_white" in name or "paint_white" in name:
        return .56, .53, .46
    if "line_orange" in name or "line_yellow" in name:
        return .61, .27, .035
    if "ground" in name or "grass" in name:
        return .13, .17, .09
    if node.startswith("1WALL_"):
        return .28, .26, .23
    if "gutter" in node:
        return .22, .21, .19
    if "sidewalk" in node:
        return .32, .29, .25
    if "asphalt" in name or "road" in name:
        return .12, .13, .14
    return .25, .25, .23


def mesh(name, vertices, faces, mat, uv=None, normals=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices.tolist(), [], faces.tolist())
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    if uv is not None:
        layer = data.uv_layers.new().data
        for loop in data.loops:
            layer[loop.index].uv = uv[loop.vertex_index].tolist()
    if normals is not None:
        for face in data.polygons:
            face.use_smooth = True
        data.normals_split_custom_set_from_vertices(normals.tolist())


def render(source, out, view):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1500
    scene.render.resolution_y = view["height"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (.48, .63, .84, 1)
    background.inputs[1].default_value = .48
    scene.world = world

    light_data = bpy.data.lights.new("Sun", "SUN")
    light_data.energy = 2.0
    light_data.angle = math.radians(16)
    light = bpy.data.objects.new("Sun", light_data)
    scene.collection.objects.link(light)
    light.rotation_euler = Vector((.45, .35, -.85)).to_track_quat("-Z", "Y").to_euler()
    cam_data = bpy.data.cameras.new("Street View")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.lens = cam_data.sensor_width / (2 * math.tan(math.radians(view["fov"]) / 2))
    cam_data.clip_end = 58
    camera = bpy.data.objects.new("Street View", cam_data)
    scene.collection.objects.link(camera)
    camera.rotation_euler = Vector(view["aim"]).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    colors = {(name, node): material(node, ground_color(name, node))
              for _, name, node in view["ground"]}
    signs = {name: material(name, (.5, .5, .5), source / file) for name, file in view["materials"].items()}
    with np.load(source / f"{view['shot']}.npz") as data:
        for key, name, node in view["ground"]:
            points, inv = np.unique(data[key].reshape(-1, 3), axis=0, return_inverse=True)
            mesh(node, points, inv.reshape(-1, 3), colors[name, node])
        for key, name in view["signs"]:
            mesh(key, data[key + "_verts"], data[key + "_faces"], signs[name],
                 data[key + "_uv"], data[key + "_normals"])
    scene.render.filepath = str(out / view["output"])
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    source, out = map(Path, sys.argv[sys.argv.index("--") + 1:])
    for file in sorted(source.glob("*.json")):
        render(source, out, json.loads(file.read_text(encoding="utf-8")))
