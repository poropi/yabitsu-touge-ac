"""Blender 背景モード。比較カメラの中央 2048 px だけを原寸でレンダーする。"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

manifest = Path(sys.argv[sys.argv.index('--') + 1])
work = manifest.parent
version = manifest.stem
jobs = json.loads(manifest.read_text())
params = sys.argv[sys.argv.index('--') + 2:]
view_mode = params[0] if params else 'all'
selected_models = set(params[1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 2
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 1
scene.cycles.transparent_max_bounces = 64
scene.render.threads_mode = 'FIXED'
scene.render.threads = 8
scene.render.resolution_x, scene.render.resolution_y = 5120, 1440
scene.render.resolution_percentage = 100
scene.render.use_border = scene.render.use_crop_to_border = True
scene.render.border_min_x, scene.render.border_max_x = .3, .7
scene.render.image_settings.color_mode = 'RGB'
scene.render.image_settings.compression = 22
scene.view_settings.view_transform = 'Standard'
scene.world = bpy.data.worlds.new('薄曇りの空')
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get('Background')
bg.inputs[0].default_value = (.59, .69, .79, 1)

cam = bpy.data.cameras.new('運転席')
eye = bpy.data.objects.new('視点', cam)
scene.collection.objects.link(eye)
scene.camera = eye
cam.sensor_fit = 'VERTICAL'
cam.sensor_height = 24
cam.lens = cam.sensor_height / (2 * math.tan(math.radians(43)/2))
cam.clip_start = .05
focal_px = 1440 * cam.lens / cam.sensor_height
textures = {}


def leaf_material(path):
    if path in textures:
        return textures[path]
    mat = bpy.data.materials.new(Path(path).parent.name + '/' + Path(path).stem)
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    nodes.clear()
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.image.alpha_mode = 'STRAIGHT'
    tex.interpolation = 'Linear'
    geom = nodes.new('ShaderNodeNewGeometry')
    light = nodes.new('ShaderNodeVectorMath')
    light.operation = 'DOT_PRODUCT'
    light.inputs[1].default_value = (.53, -.32, .785)
    link(geom.outputs['Normal'], light.inputs[0])
    diffuse = nodes.new('ShaderNodeMath')
    diffuse.operation = 'MAXIMUM'
    link(light.outputs['Value'], diffuse.inputs[0])
    diffuse.inputs[1].default_value = 0
    lit = nodes.new('ShaderNodeMath')
    lit.operation = 'MULTIPLY_ADD'
    lit.inputs[1].default_value, lit.inputs[2].default_value = .35, .45
    link(diffuse.outputs[0], lit.inputs[0])
    opaque = nodes.new('ShaderNodeEmission')
    link(tex.outputs['Color'], opaque.inputs['Color'])
    link(lit.outputs[0], opaque.inputs['Strength'])
    threshold = nodes.new('ShaderNodeMath')
    threshold.operation = 'GREATER_THAN'
    threshold.inputs[1].default_value = .3
    link(tex.outputs['Alpha'], threshold.inputs[0])
    visible = nodes.new('ShaderNodeMath')
    visible.operation = 'GREATER_THAN'
    link(threshold.outputs[0], visible.inputs[0])
    link(geom.outputs['Backfacing'], visible.inputs[1])
    mix = nodes.new('ShaderNodeMixShader')
    link(visible.outputs[0], mix.inputs[0])
    link(nodes.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[1])
    link(opaque.outputs[0], mix.inputs[2])
    link(mix.outputs[0], nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])
    textures[path] = mat
    return mat


bpy.ops.mesh.primitive_plane_add(size=500, location=(0, 0, -.02))
ground = bpy.data.materials.new('地面')
ground.use_nodes = True
gn = ground.node_tree.nodes
em = gn.new('ShaderNodeEmission')
em.inputs['Color'].default_value = (.115, .126, .096, 1)
ground.node_tree.links.new(em.outputs[0], gn.get('Material Output').inputs[0])
bpy.context.object.data.materials.append(ground)


def levels_at_faces(vertices, uvs, faces, atlas_size, maximum):
    # 各面の重心で透視投影の微分を取り、画面の1画素を覆うテクセル数を測る。
    # 斜めの板は長軸側の密度を最大8:1の異方性と仮定して縮小版を選ぶ。
    m = np.array(eye.matrix_world.inverted())
    pos = (vertices @ m[:3, :3].T + m[:3, 3])[faces]
    center = pos.mean(axis=1)
    depth = np.maximum(.05, -center[:, 2])
    edges = pos[:, 1:] - pos[:, :1]
    ds = (edges[:, :, :2] + center[:, None, :2] * edges[:, :, 2:3] /
          depth[:, None, None]) * focal_px / depth[:, None, None]
    tri_uv = uvs[faces]
    duv = tri_uv[:, 1:] - tri_uv[:, :1]
    gradients = np.linalg.pinv(ds, rcond=1e-7) @ (duv * atlas_size)
    singular = np.linalg.svd(gradients, compute_uv=False)
    density = np.maximum(singular[:, 1], singular[:, 0] / 8)
    return np.clip(np.rint(np.log2(np.maximum(1., density))), 0, maximum).astype(int)


for job in jobs:
    r = job['record']
    key = r['name']
    if selected_models and key not in selected_models:
        continue
    data = np.load(job['npz'])
    verts, uv, faces = (data[k] for k in ('verts', 'uvs', 'faces'))
    normals = data['normals_blender'] if 'normals_blender' in data else np.tile([0, 0, 1.], (len(verts), 1))
    materials, specs = [], {}
    for tex, paths in job['mips'].items():
        offset = len(materials)
        materials.extend(leaf_material(path) for path in paths)
        image = bpy.data.images.load(paths[0], check_existing=True)
        specs[tex] = offset, np.array(image.size), len(paths)-1
    tri = verts[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    # すべての版で旧モデルの高さと同じ狙いに固定。近距離は下枝を見上げる。
    heights = {'near_sugi_a':22, 'near_sugi_b':20.4, 'near_hinoki_a':16,
               'near_hinoki_b':17.3, 'near_broadleaf_a':19.94, 'near_broadleaf_b':18.83}
    for distance, horizontal in [(d, False) for d in (3, 6, 10, 25)] + [(d, True) for d in (3, 6, 10)]:
        if view_mode == 'level' and not horizontal:
            continue
        eye.location = (.96 * distance, -.28 * distance, 1.2)
        h = heights[key]
        pitch = (.5*(math.atan2(h-1.2, distance)+math.atan2(-1.2, distance)) if distance == 25
                 else math.atan2(h * {3:.36, 6:.41, 10:.43}[distance] - 1.2, distance))
        if distance == 25 and 'broadleaf' in key:
            # 手前に張る広葉樹の枝先は、幹の真上より大きな仰角になる。
            pitch = math.radians(22.6 if key.endswith('_a') else 20.0)
        if horizontal:
            # 幹から道路側へ出た枝の付け根付近を3版で共通の基準点とする。
            # 3版の樹冠が重なる位置を選び、目の前の板が測定窓を占めるのを避ける。
            depth, side, height_fraction = {
                'near_sugi_a': (.70, -1.17, .490), 'near_sugi_b': (.70, 1.57, .520),
                'near_hinoki_a': (.38, -1.17, .435), 'near_hinoki_b': (.32, .35, .535),
                'near_broadleaf_a': (2.4, -3., .80), 'near_broadleaf_b': (4.5, 1., .56)
            }[key]
            target = Vector((.96*depth + .28*side, -.28*depth + .96*side, h*height_fraction))
            eye.location = target + Vector((.96 * distance, -.28 * distance, 0))
            pitch = 0.
        direction = Vector((-.96 * math.cos(pitch), .28 * math.cos(pitch), math.sin(pitch)))
        eye.rotation_euler = direction.to_track_quat('-Z','Y').to_euler()
        bpy.context.view_layer.update()
        indices = np.zeros(len(faces), np.int32)
        for part in r['parts']:
            sl = slice(part['face_start'], part['face_end'])
            offset, size, maximum = specs[part.get('texture', r['texture'])]
            indices[sl] = offset + levels_at_faces(verts, uv, faces[sl], size, maximum)
        # 同じ位置に表裏の面がある。ゲームのラスタライザと同様に裏面は
        # レイを飛ばす前に除外し、Cycles が先に裏面を拾って表まで飛び越すのを防ぐ。
        keep = np.einsum('ij,ij->i', face_normals, np.array(eye.location) - tri[:, 0]) > 0
        mesh = bpy.data.meshes.new(key)
        mesh.from_pydata(verts.tolist(), [], faces[keep].tolist())
        # NPZは左下原点。KN5の (u,1-v) をBlenderの左下原点に戻した値を使う。
        mesh.uv_layers.new().data.foreach_set('uv', np.ascontiguousarray(uv[faces[keep]], np.float32).ravel())
        mesh.polygons.foreach_set('use_smooth', np.ones(keep.sum(), bool))
        mesh.normals_split_custom_set_from_vertices(normals.tolist())
        for material in materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set('material_index', np.ascontiguousarray(indices[keep]))
        obj = bpy.data.objects.new(key, mesh)
        scene.collection.objects.link(obj)
        mesh.update()
        suffix = '_level' if horizontal else ''
        scene.render.filepath = str(work / f'{version}_{key}_{distance}{suffix}.png')
        if horizontal:
            meta = {'eye': list(eye.location), 'world': [list(row) for row in eye.matrix_world],
                    'target': list(target), 'focal_px': focal_px, 'indices': indices.tolist(),
                    'keep': keep.tolist(), 'paths': [path for paths in job['mips'].values() for path in paths]}
            (work / f'{version}_{key}_{distance}_rays.json').write_text(json.dumps(meta))
        print(f'{key} {distance}m material counts {np.unique(indices[keep], return_counts=True)}', flush=True)
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
