"""写真から作られた草木（Poly Haven, CC0）を、ゲームで使える重さの「標準の草木」に変換する。

やり方（板への焼き付け）:
  1. 葉（と細い枝）を 1 m 前後のかたまりに分ける（k-means）。
  2. かたまりごとに、木の外側を向いた板を 1 枚立てる。
  3. その板の向きから、板の厚みの範囲だけを正射影で撮り、写真の色（光を当てない色）とアルファを焼き付ける。
     木の内側ほど少し暗くする（葉の重なりの影の代わり）。
  4. 幹は形を残して三角形を減らし、元の樹皮の写真をそのまま使う。

使い方:
  blender -b --python blender_scripts/plant_cardbake.py -- <設定JSON> <出力フォルダ>
設定 JSON: {"name": "bl_small", "gltf": "...", "objects": ["tree_small_02_LOD0"], "card_m": 0.6,
            "atlas": 2048, "trunk_tris": 1200, "branch_tris": 1500, "height_m": null}
"""
import bpy, bmesh, sys, os, json, math, random
import numpy as np
from mathutils import Vector, Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
CFG = json.load(open(argv[0]))
OUT = argv[1]
os.makedirs(OUT, exist_ok=True)
TILES = os.path.join(OUT, "_tiles")
os.makedirs(TILES, exist_ok=True)
rng = np.random.default_rng(7)

# ---------------- 読み込み ----------------
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CFG["gltf"])
keep = set(CFG["objects"])
for o in list(bpy.data.objects):
    if o.type == "MESH" and o.name not in keep:
        bpy.data.objects.remove(o, do_unlink=True)
for o in list(bpy.data.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o, do_unlink=True)
objs = [o for o in bpy.data.objects]
bpy.ops.object.select_all(action="DESELECT")
for o in objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
if len(objs) > 1:
    bpy.ops.object.join()
src = bpy.context.view_layer.objects.active
# 原点を根元の中心へ、向きと大きさを確定
bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
me = src.data
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
mw = np.array(src.matrix_world)
co = co @ mw[:3, :3].T + mw[:3, 3]
base_xy = co[co[:, 2] < co[:, 2].min() + 0.3][:, :2].mean(0)
src.location = (src.location.x - base_xy[0], src.location.y - base_xy[1], src.location.z - co[:, 2].min())
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
if CFG.get("height_m"):
    h0 = src.dimensions.z
    s = CFG["height_m"] / h0
    src.scale = (s, s, s)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

# 材質で 3 つに分ける（葉 / 細い枝 / 幹）
def kind(mat_name):
    n = mat_name.lower()
    if "lea" in n:
        return "leaves"
    if "branch" in n or "twig" in n:
        return "branches"
    return "trunk"

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.separate(type="MATERIAL")
bpy.ops.object.mode_set(mode="OBJECT")
parts = {"leaves": [], "branches": [], "trunk": []}
for o in bpy.data.objects:
    if o.type == "MESH":
        parts[kind(o.data.materials[0].name)].append(o)
print("parts", {k: [o.name for o in v] for k, v in parts.items()})

def verts_of(objs_):
    out = []
    for o in objs_:
        c = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", c)
        out.append(c.reshape(-1, 3))
    return np.vstack(out) if out else np.zeros((0, 3), np.float32)

leafp = verts_of(parts["leaves"])
H = float(max(verts_of(sum(parts.values(), []))[:, 2].max(), 0.1))
crown_lo, crown_hi = np.percentile(leafp[:, 2], [1, 99])
crown_c = np.array([*np.median(leafp[:, :2], 0), (crown_lo + crown_hi) / 2])
rad = np.hypot(leafp[:, 0] - crown_c[0], leafp[:, 1] - crown_c[1])
crown_r = float(np.percentile(rad, 98))
print("H", H, "crown", crown_lo, crown_hi, "r", crown_r)

# ---------------- かたまり分け ----------------
card_m = CFG.get("card_m", max(0.5, H * 0.12))
sample = leafp[rng.choice(len(leafp), min(len(leafp), 80000), replace=False)]
area = (2 * crown_r) * (crown_hi - crown_lo)
K = int(np.clip(CFG.get("k_factor", 2.6) * area / card_m ** 2, 24, CFG.get("k_max", 320)))
cent = sample[rng.choice(len(sample), K, replace=False)].copy()
for it in range(20):
    d = ((sample[:, None, :] - cent[None, :, :]) ** 2).sum(2) if len(sample) * K < 2e7 else None
    if d is None:
        lab = np.empty(len(sample), int)
        for i in range(0, len(sample), 4000):
            lab[i:i + 4000] = ((sample[i:i + 4000, None, :] - cent[None]) ** 2).sum(2).argmin(1)
    else:
        lab = d.argmin(1)
    for k in range(K):
        m = lab == k
        if m.any():
            cent[k] = sample[m].mean(0)
print("K", K)

# ---------------- 焼き付け用の材質（光を当てない写真の色＋アルファ） ----------------
def add_shade_attr(o):
    me = o.data
    c = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", c); c = c.reshape(-1, 3)
    r = np.hypot(c[:, 0] - crown_c[0], c[:, 1] - crown_c[1]) / max(crown_r, 1e-3)
    h = (c[:, 2] - crown_lo) / max(crown_hi - crown_lo, 1e-3)
    s = np.clip(0.50 + 0.38 * np.clip(r, 0, 1) ** 0.8 + 0.18 * np.clip(h, 0, 1), 0.45, 1.06)
    a = me.color_attributes.new("shade", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.repeat(s, 4).astype(np.float32) * np.tile([1, 1, 1, 0], len(s)) + np.tile([0, 0, 0, 1], len(s)))

def flat_material(mat):
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    col_src = bsdf.inputs["Base Color"].links[0].from_socket if bsdf.inputs["Base Color"].links else None
    a_src = bsdf.inputs["Alpha"].links[0].from_socket if bsdf.inputs["Alpha"].links else None
    em = nt.nodes.new("ShaderNodeEmission")
    sh = nt.nodes.new("ShaderNodeVertexColor"); sh.layer_name = "shade"
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    if col_src:
        nt.links.new(col_src, mul.inputs[6])
    else:
        mul.inputs[6].default_value = bsdf.inputs["Base Color"].default_value
    nt.links.new(sh.outputs["Color"], mul.inputs[7])
    nt.links.new(mul.outputs[2], em.inputs["Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    if a_src:
        gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5
        nt.links.new(a_src, gt.inputs[0]); nt.links.new(gt.outputs[0], mix.inputs[0])
    else:
        mix.inputs[0].default_value = 1.0
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    mat.use_backface_culling = False

for o in parts["leaves"] + parts["branches"]:
    add_shade_attr(o)
    for m in o.data.materials:
        flat_material(m)
for o in parts["trunk"]:
    o.hide_render = True

sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.render.film_transparent = True
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
try:
    sc.eevee.taa_render_samples = 8
except Exception:
    pass
w = bpy.data.worlds.new("w"); sc.world = w
cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"
co_ = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co_); sc.camera = co_

# ---------------- 板の向き・大きさを決めて撮る ----------------
ppm = None
cards = []
UP = np.array([0, 0, 1.0])
for k in range(K):
    pts = sample[lab == k]
    if len(pts) < 20:
        continue
    c = pts.mean(0)
    out_h = c[:2] - crown_c[:2]
    rh = np.linalg.norm(out_h) / max(crown_r, 1e-3)
    hz = (c[2] - crown_c[2]) / max((crown_hi - crown_lo) / 2, 1e-3)
    if np.linalg.norm(out_h) < 1e-3:
        out_h = rng.normal(size=2)
    out_h = out_h / np.linalg.norm(out_h)
    # 外向き（水平）を主に、上の方は少し上へ傾ける。少しゆらす。
    base_ang = rng.uniform(-0.35, 0.35)
    # 1 つのかたまりに向きの違う板を 3 枚（外向き・左右に 60°）。どこから見ても正面に近い板がある。
    box_n = None
    if CFG.get("normal_mode") == "box":
        # 生け垣：いちばん近い面（側面・端・上面）の外向き
        lo_b, hi_b = sample.min(0), sample.max(0)
        mid_b, half_b = (lo_b + hi_b) / 2, (hi_b - lo_b) / 2
        q = (c - mid_b) / np.maximum(half_b, 1e-3)
        q[2] = max(q[2], 0) * 1.15
        ax = int(np.argmax(np.abs(q)))
        box_n = np.zeros(3); box_n[ax] = 1.0 if q[ax] >= 0 else -1.0
        base_ang = rng.uniform(-0.15, 0.15)
    for k_ang in CFG.get("card_angles", [0.0, 60.0, -60.0]):
        ang = base_ang + math.radians(k_ang)
        if box_n is not None:
            n = box_n + np.array([0, 0, 0.15])
        else:
            n = np.array([out_h[0], out_h[1], np.clip(hz, -0.3, 1.0) * 0.55])
        ca, sa = math.cos(ang), math.sin(ang)
        n[:2] = [ca * n[0] - sa * n[1], sa * n[0] + ca * n[1]]
        n /= np.linalg.norm(n)
        up = UP - n * (UP @ n)
        if np.linalg.norm(up) < 1e-3:
            up = np.array([1.0, 0, 0])
        up /= np.linalg.norm(up)
        right = np.cross(up, n)
        rel = pts - c
        x, y, z = rel @ right, rel @ up, rel @ n
        x0, x1 = np.percentile(x, [1, 99]); y0, y1 = np.percentile(y, [1, 99]); z0, z1 = np.percentile(z, [1, 99])
        mx = 0.12 * max(x1 - x0, y1 - y0) + 0.05
        x0 -= mx; x1 += mx; y0 -= mx; y1 += mx
        cards.append(dict(c=c, n=n, up=up, right=right, x0=x0, x1=x1, y0=y0, y1=y1,
                          zd=(z0 - 0.1 - (z1 - z0) * 0.1, z1 + 0.1 + (z1 - z0) * 0.1)))

ATL = CFG.get("atlas", 2048)
area_m = sum((cd["x1"] - cd["x0"]) * (cd["y1"] - cd["y0"]) for cd in cards)
ppm = math.sqrt(0.80 * ATL * ATL / area_m)
print("cards", len(cards), "ppm", ppm)

for i, cd in enumerate(cards):
    wm, hm = cd["x1"] - cd["x0"], cd["y1"] - cd["y0"]
    wp, hp = max(8, int(round(wm * ppm))), max(8, int(round(hm * ppm)))
    cd["wp"], cd["hp"] = wp, hp
    sc.render.resolution_x, sc.render.resolution_y = wp, hp
    cam.ortho_scale = max(wm, hm)
    ctr = cd["c"] + cd["right"] * (cd["x0"] + cd["x1"]) / 2 + cd["up"] * (cd["y0"] + cd["y1"]) / 2
    D = 60.0
    loc = ctr + cd["n"] * D
    co_.location = Vector(loc)
    rot = Matrix((Vector(cd["right"]), Vector(cd["up"]), Vector(cd["n"]))).transposed()
    co_.rotation_euler = rot.to_euler()
    cam.clip_start = D - cd["zd"][1]
    cam.clip_end = D - cd["zd"][0]
    sc.render.filepath = os.path.join(TILES, f"{i:04d}.png")
    bpy.ops.render.render(write_still=True)

json.dump(dict(name=CFG["name"], H=H, crown_c=crown_c.tolist(), crown_r=crown_r,
               crown_lo=float(crown_lo), crown_hi=float(crown_hi), ppm=ppm, atlas=ATL,
               cards=[{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cd.items()} for cd in cards]),
          open(os.path.join(OUT, "cards.json"), "w"))

# ---------------- 幹と枝：形を残して軽くする ----------------
def export_mesh(o, target, path):
    tris0 = sum(len(p.vertices) - 2 for p in o.data.polygons)
    if tris0 > target:
        m = o.modifiers.new("dec", "DECIMATE"); m.decimate_type = "COLLAPSE"; m.ratio = target / tris0
        m.use_collapse_triangulate = True
    t = o.modifiers.new("tri", "TRIANGULATE")
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg); me = ev.to_mesh()
    me.calc_loop_triangles()
    nl = len(me.loops)
    lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
    vc = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", vc); vc = vc.reshape(-1, 3)
    uv = np.empty(nl * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    try:
        ln = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get("vector", ln); ln = ln.reshape(-1, 3)
    except Exception:
        ln = np.zeros((nl, 3), np.float32); ln[:, 2] = 1
    tri = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tri); tri = tri.reshape(-1, 3)
    # 角ごとの (頂点, UV) を 1 頂点にまとめる
    key = np.round(np.c_[lv, uv * 4096], 0)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    verts = vc[lv[first]]; uvs = uv[first]; nrm = ln[first]
    faces = inv[tri]
    mat = o.data.materials[0]
    tex = None
    imgs = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
    pick = [i for i in imgs if "diff" in i.name.lower() or "diff" in i.filepath.lower()] or imgs
    if pick:
        tex = bpy.path.abspath(pick[0].filepath)
    np.savez_compressed(path, verts=verts, uvs=uvs, faces=faces, normals_blender=nrm)
    ev.to_mesh_clear()
    print("wood", o.name, tris0, "->", len(faces), tex)
    return dict(file=os.path.basename(path), tris=int(len(faces)), texture=tex, material=mat.name)

wood = []
for o in (parts["trunk"] if CFG.get("trunk_tris", 1) > 0 else []):
    o.hide_render = False
    wood.append(export_mesh(o, CFG.get("trunk_tris", 1200), os.path.join(OUT, f"wood_trunk_{len(wood)}.npz")))
if CFG.get("branch_tris", 0) > 0:
    for o in parts["branches"]:
        wood.append(export_mesh(o, CFG["branch_tris"], os.path.join(OUT, f"wood_branch_{len(wood)}.npz")))
json.dump(wood, open(os.path.join(OUT, "wood.json"), "w"))
print("done", CFG["name"])
