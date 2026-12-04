"""刈り込んだ生け垣の元を作る（写真の低木 searsia_lucida の小枝を箱に詰めて刈り込む）。
blender -b --python blender_scripts/plant_hedge_build.py -- <出力glb> [長さ 幅 高さ]
出来た glb を plant_cardbake.py（normal_mode=box）で板に焼き付ける。
"""
import bpy, sys, math, random
import numpy as np
from mathutils import Vector, Euler

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]
L, Wd, Ht = (float(x) for x in (argv[1:4] if len(argv) >= 4 else (2.0, 0.8, 1.0)))
random.seed(3)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="data/raw/polyhaven_models/searsia_lucida/searsia_lucida_2k.gltf")
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name[:17] in
       ("searsia_lucida_d_", "searsia_lucida_e_", "searsia_lucida_f_", "searsia_lucida_g_")]
for o in list(bpy.data.objects):
    if o not in src:
        bpy.data.objects.remove(o, do_unlink=True)
for o in src:
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    c = np.array([v.co for v in o.data.vertices])
    o.data.transform(__import__("mathutils").Matrix.Translation(Vector((-c[:, 0].mean(), -c[:, 1].mean(), -c[:, 2].min()))))
    o.location = (0, 0, 0)
    o.hide_set(True); o.hide_render = True

# 箱の中に小枝を詰める（葉を小さく見せるため 0.55〜0.8 倍）
copies = []
n = int(L * Wd * Ht * 70)
for i in range(n):
    s = random.choice(src)
    o = s.copy(); o.data = s.data  # 形は共有
    bpy.context.scene.collection.objects.link(o)
    o.hide_set(False); o.hide_render = False
    k = random.uniform(0.55, 0.8)
    o.scale = (k, k, k)
    o.rotation_euler = Euler((random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6), random.uniform(0, 6.28)))
    o.location = (random.uniform(-L / 2, L / 2), random.uniform(-Wd / 2, Wd / 2), random.uniform(-0.3, Ht - 0.5))
    copies.append(o)
bpy.ops.object.select_all(action="DESELECT")
for o in copies:
    o.select_set(True)
bpy.context.view_layer.objects.active = copies[0]
bpy.ops.object.make_single_user(object=True, obdata=True)
bpy.ops.object.convert(target="MESH")
bpy.ops.object.join()
h = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# 刈り込み：角を丸めた箱（超楕円）の外の面を消す
me = h.data
import bmesh
bm = bmesh.new(); bm.from_mesh(me)
hx, hy = L / 2, Wd / 2
dead = []
for f in bm.faces:
    c = f.calc_center_median()
    px = abs(c.x) / hx; py = abs(c.y) / hy; pz = c.z / Ht
    top = max(0.0, (c.z - (Ht - 0.25)) / 0.25)  # 上の縁は丸く
    if (px ** 6 + py ** 6) ** (1 / 6) > 1.0 - 0.15 * top ** 2 or c.z > Ht or c.z < 0.02:
        dead.append(f)
bmesh.ops.delete(bm, geom=dead, context="FACES")
bm.to_mesh(me); bm.free()
h.name = "hedge"
print("hedge tris", sum(len(p.vertices) - 2 for p in me.polygons))
bpy.ops.object.select_all(action="DESELECT"); h.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT, use_selection=True, export_format="GLB")
