"""標準の草木：元の素材と変換後を並べて描く（確認用）。
blender -b --python blender_scripts/plant_preview.py -- <設定JSON> <変換フォルダ> <出力PNG>
"""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index("--") + 1:]
CFG = json.load(open(argv[0])); F = argv[1]; OUTP = argv[2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CFG["gltf"])
keep = set(CFG["objects"])
for o in list(bpy.data.objects):
    if o.type != "MESH" or o.name not in keep:
        bpy.data.objects.remove(o, do_unlink=True)
orig = list(bpy.data.objects)
meta = json.load(open(os.path.join(F, "cards.json")))
H = meta["H"]; R = meta["crown_r"]
# 元の素材を根元中心・同じ高さにそろえる
bpy.ops.object.select_all(action="DESELECT")
for o in orig: o.select_set(True)
bpy.context.view_layer.objects.active = orig[0]
if len(orig) > 1: bpy.ops.object.join()
o0 = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
c = np.array([v.co for v in o0.data.vertices])
bxy = c[c[:, 2] < c[:, 2].min() + 0.3][:, :2].mean(0)
o0.location = (-bxy[0], -bxy[1], -c[:, 2].min())
bpy.ops.object.transform_apply(location=True)
if CFG.get("height_m"):
    s = CFG["height_m"] / o0.dimensions.z; o0.scale = (s, s, s); bpy.ops.object.transform_apply(scale=True)
gap = 2.6 * R + 1.0
o0.location.x = -gap / 2

def mat_img(name, path, alpha):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    b = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(b.outputs[0], out.inputs[0])
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(path)
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.85
    if alpha:
        g = nt.nodes.new("ShaderNodeMath"); g.operation = "GREATER_THAN"; g.inputs[1].default_value = 0.3
        nt.links.new(t.outputs["Alpha"], g.inputs[0]); nt.links.new(g.outputs[0], b.inputs["Alpha"])
    m.use_backface_culling = False
    return m

def build(npz, mat, name):
    d = np.load(npz); v = d["verts"]; f = d["faces"]; uv = d["uvs"]
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], f.tolist())
    ul = me.uv_layers.new(); li = np.array([l.vertex_index for l in me.loops])
    ul.data.foreach_set("uv", uv[li].ravel())
    me.normals_split_custom_set_from_vertices(d["normals_blender"].tolist())
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    ob.location.x = gap / 2
    return ob

build(os.path.join(F, "cards.npz"), mat_img("cards", os.path.join(F, "atlas.png"), True), "cards")
for w in json.load(open(os.path.join(F, "wood.json"))):
    build(os.path.join(F, w["file"]), mat_img(w["file"], w["texture"], False), w["file"])

sc = bpy.context.scene; sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 1600, 900
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree
bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
wo = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(bg.outputs[0], wo.inputs[0]); bg.inputs[0].default_value = (0.62, 0.72, 0.85, 1); bg.inputs[1].default_value = 1.0
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 4.0; so = bpy.data.objects.new("sun", sun)
sc.collection.objects.link(so); so.rotation_euler = (math.radians(40), 0, math.radians(30))
gm = bpy.data.meshes.new("g"); gm.from_pydata([(-80, -80, 0), (80, -80, 0), (80, 80, 0), (-80, 80, 0)], [], [(0, 1, 2, 3)])
gmat = bpy.data.materials.new("gm"); gmat.use_nodes = True; gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.25, 0.27, 0.2, 1)
gm.materials.append(gmat); g = bpy.data.objects.new("g", gm); sc.collection.objects.link(g)
cam = bpy.data.cameras.new("c"); cam.lens = 30; co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
base, ext = os.path.splitext(OUTP)
for i, ang in enumerate((0, 90)):
    dist = max(gap + 2 * R, H) * 1.25
    a = math.radians(ang)
    tgt = Vector((0, 0, H * 0.5))
    if ang == 0:
        co.location = Vector((0, -dist, 1.2))
    else:
        co.location = Vector((dist * 0.9, -dist * 0.35, 1.2))
    co.rotation_euler = (tgt - co.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{base}_{i}{ext}"
    bpy.ops.render.render(write_still=True)
