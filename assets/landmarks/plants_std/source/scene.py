"""blender -b --factory-startup --python-exit-code 1 --python scene.py -- <描画先>"""
import json
import math
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

ASSET=Path(__file__).resolve().parents[1]
ROOT=ASSET.parents[2]
OUT=Path(sys.argv[sys.argv.index("--")+1]).resolve()
OUT.mkdir(parents=True,exist_ok=True)
index=json.loads((ASSET/"export/models.json").read_text())
rec=index["models"][0]
sample=ROOT/"export/plants_std/ref/before_samples"
sc=bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.context.preferences.filepaths.save_version=0


def material(name,path,alpha,clip=False):
    m=bpy.data.materials.new(name)
    nt=m.node_tree
    shader=nt.nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value=.93
    shader.inputs["Specular IOR Level"].default_value=.20
    img=bpy.data.images.load(str(path),check_existing=True)
    it=nt.nodes.new("ShaderNodeTexImage")
    it.image=img
    nt.links.new(it.outputs["Color"],shader.inputs["Base Color"])
    if alpha:
        port=it.outputs["Alpha"]
        if clip:
            threshold=nt.nodes.new("ShaderNodeMath")
            threshold.operation="GREATER_THAN"
            threshold.inputs[1].default_value=.30
            nt.links.new(port,threshold.inputs[0])
            port=threshold.outputs[0]
        nt.links.new(port,shader.inputs["Alpha"])
    if clip:
        # 葉裏への透過光と、樹冠内の拡散光。樹皮は通常の不透明材質。
        tc=nt.nodes.new("ShaderNodeTexCoord")
        sep=nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["UV"],sep.inputs[0])
        u=nt.nodes.new("ShaderNodeMath"); u.operation="GREATER_THAN"; u.inputs[1].default_value=.5
        v=nt.nodes.new("ShaderNodeMath"); v.operation="LESS_THAN"; v.inputs[1].default_value=.25
        nt.links.new(sep.outputs["X"],u.inputs[0]); nt.links.new(sep.outputs["Y"],v.inputs[0])
        bark=nt.nodes.new("ShaderNodeMath"); bark.operation="MULTIPLY"
        nt.links.new(u.outputs[0],bark.inputs[0]); nt.links.new(v.outputs[0],bark.inputs[1])
        leaf=nt.nodes.new("ShaderNodeMath"); leaf.operation="SUBTRACT"; leaf.inputs[0].default_value=1
        nt.links.new(bark.outputs[0],leaf.inputs[1])
        bounce=nt.nodes.new("ShaderNodeVectorMath")
        bounce.operation="ADD"
        bounce.inputs[1].default_value=(.0023,.0048,.0012)
        nt.links.new(it.outputs["Color"],bounce.inputs[0])
        nt.links.new(bounce.outputs[0],shader.inputs["Emission Color"])
        strength=nt.nodes.new("ShaderNodeMath"); strength.operation="MULTIPLY"; strength.inputs[1].default_value=1.80
        nt.links.new(leaf.outputs[0],strength.inputs[0]); nt.links.new(strength.outputs[0],shader.inputs["Emission Strength"])
        # 薄い葉に太陽の光が当たったとき裏まで回る。樹皮と空白では有効にしない。
        amount=nt.nodes.new("ShaderNodeMath"); amount.operation="MULTIPLY"
        nt.links.new(leaf.outputs[0],amount.inputs[0]); nt.links.new(port,amount.inputs[1])
        weight=nt.nodes.new("ShaderNodeMath"); weight.operation="MULTIPLY"; weight.inputs[1].default_value=.32
        nt.links.new(amount.outputs[0],weight.inputs[0])
        translucent=nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(it.outputs["Color"],translucent.inputs["Color"])
        mix=nt.nodes.new("ShaderNodeMixShader"); nt.links.new(weight.outputs[0],mix.inputs[0])
        nt.links.new(shader.outputs[0],mix.inputs[1]); nt.links.new(translucent.outputs[0],mix.inputs[2])
        # 葉は拡散反射を主体にする。空を鏡面反射した灰色が板状に残るのを避ける。
        spec=nt.nodes.new("ShaderNodeMath")
        spec.operation="MULTIPLY"
        spec.inputs[1].default_value=.20
        nt.links.new(bark.outputs[0],spec.inputs[0])
        nt.links.new(spec.outputs[0],shader.inputs["Specular IOR Level"])
        # 横から見た投影層はカットアウトの閾値を上げて間引く。
        # 残った葉は不透明で、透けた枝の残像を作らない。
        geo=nt.nodes.new("ShaderNodeNewGeometry")
        dot=nt.nodes.new("ShaderNodeVectorMath")
        dot.operation="DOT_PRODUCT"
        nt.links.new(geo.outputs["True Normal"],dot.inputs[0])
        nt.links.new(geo.outputs["Incoming"],dot.inputs[1])
        absolute=nt.nodes.new("ShaderNodeMath")
        absolute.operation="ABSOLUTE"
        nt.links.new(dot.outputs["Value"],absolute.inputs[0])
        fade=nt.nodes.new("ShaderNodeMapRange")
        fade.inputs["From Min"].default_value=.38
        fade.inputs["From Max"].default_value=.72
        fade.inputs["To Min"].default_value=.29
        nt.links.new(absolute.outputs[0],fade.inputs["Value"])
        coverage=nt.nodes.new("ShaderNodeMath")
        coverage.operation="MAXIMUM"
        nt.links.new(bark.outputs[0],coverage.inputs[0])
        nt.links.new(fade.outputs["Result"],coverage.inputs[1])
        alpha=nt.nodes.new("ShaderNodeMath")
        alpha.operation="MULTIPLY"
        nt.links.new(coverage.outputs[0],alpha.inputs[0])
        nt.links.new(it.outputs["Alpha"],alpha.inputs[1])
        nt.links.new(alpha.outputs[0],threshold.inputs[0])
        nt.links.new(mix.outputs[0],nt.nodes.get("Material Output").inputs["Surface"])
    m.use_backface_culling=False
    return m


def geometry(name,verts,faces,uv=None,mat=None,normals=None):
    me=bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(),[],faces.tolist())
    if uv is not None:
        layer=me.uv_layers.new()
        vi=np.empty(len(me.loops),np.int32)
        me.loops.foreach_get("vertex_index",vi)
        layer.data.foreach_set("uv",np.array(uv[vi],np.float32).ravel())
    if normals is not None:
        for poly in me.polygons:
            poly.use_smooth=True
        me.normals_split_custom_set_from_vertices(normals.tolist())
    if mat:
        me.materials.append(mat)
    ob=bpy.data.objects.new(name,me)
    sc.collection.objects.link(ob)
    return ob


mat=material("夏の広葉樹・葉と樹皮",ASSET/"broadleaf_summer.png",True,True)
geom=np.load(ASSET/"export/m01.npz")
after=[]
for i,tree in enumerate(rec["individuals"]):
    faces=geom["faces"][tree["start"]:tree["end"]]
    used, inv=np.unique(faces,return_inverse=True)
    root=np.array(tree["root"])
    obj=geometry(f"M1_{i+1:02}",geom["verts"][used]-root,inv.reshape(-1,3),
                 geom["uvs"][used],mat,geom["normals_blender"][used])
    obj.location=root
    after.append(obj)
for area in bpy.context.screen.areas:
    if area.type=="VIEW_3D":
        sp=area.spaces.active
        sp.shading.color_type="TEXTURE"
        sp.shading.type="MATERIAL"
        sp.region_3d.view_distance=33
        sp.region_3d.view_location=(0,0,5)
        sp.region_3d.view_rotation=Vector((-1,1,-.25)).to_track_quat("-Z","Y")
bpy.data.images["broadleaf_summer.png"].filepath="//broadleaf_summer.png"
bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/"m01.blend"),relative_remap=False)

origin=np.array(index["sample_origin_blender"])
before=[]
data=np.load(sample/"m01.npz")
parts=json.loads((sample/"meta.json").read_text())[0]
assert parts["id"]=="m01"
for i,part in enumerate(parts["parts"]):
    verts,faces=data[f"v{i}"],data[f"f{i}"]
    used,inv=np.unique(faces,return_inverse=True)
    v=verts[used]
    pos=v[:,[0,2,1]]*[1.,-1.,1.]-origin
    uv=np.c_[v[:,6],1-v[:,7]]
    oldmat=material(part["tex"],sample/part["tex"],part["alpha"])
    before.append(geometry("前_"+str(i),pos,inv.reshape(-1,3),uv,oldmat))

# 切り出しに元の地形は入っていない。全ての根元を通る同じ無地の地面を敷く。
roots=np.array([p["root"] for p in rec["individuals"] if p["bark"]])
zfit=np.linalg.lstsq(np.c_[roots[:,:2],np.ones(len(roots))],roots[:,2],rcond=None)[0]
def outside_height(xy):
    return float(np.clip(np.r_[xy,1.]@zfit,-1.8,4.2))
direction=np.array([.535,-.845])
direction /= np.linalg.norm(direction)
target=roots[:,:2].mean(0)
def eye_at(d):
    xy=roots[:,:2]-target
    along=xy@direction
    cross=np.sum(xy*xy,axis=1)-along*along
    t=max(along[cross<d*d]+np.sqrt(d*d-cross[cross<d*d]))
    return target+t*direction
eyes=[eye_at(d) for d in (9.,25.)]
ground=list(roots)
for xy in [*eyes,*[np.array([x,y]) for x in (-150,0,150) for y in (-150,0,150) if x or y]]:
    ground.append(np.r_[xy,outside_height(xy)])
ground=np.array(ground)
verts,_,faces,orig,_,_=delaunay_2d_cdt([Vector(v[:2]) for v in ground],[],[],0,.00001,True)
ground_points=np.array([[*v,ground[idx[0],2]-.012] for v,idx in zip(verts,orig)])
floor=geometry("比較用の地面",ground_points,np.array(faces))
gm=bpy.data.materials.new("無彩色の地面")
gb=gm.node_tree.nodes.get("Principled BSDF")
gb.inputs["Base Color"].default_value=(.205,.207,.19,1)
gb.inputs["Roughness"].default_value=.98
for polygon in floor.data.polygons:
    polygon.use_smooth=True
floor.data.materials.append(gm)
sc.render.engine="CYCLES"
sc.cycles.samples=14
sc.cycles.use_denoising=True
sc.cycles.transparent_max_bounces=32
sc.cycles.max_bounces=4
# 透明な葉面を通る光を含む共通照明。
world=sc.world
world.node_tree.nodes["Background"].inputs[0].default_value=(.77,.84,.94,1)
world.node_tree.nodes["Background"].inputs[1].default_value=.8
sun=bpy.data.lights.new("午後の拡散光","SUN")
sun.energy=2.7
sun.angle=math.radians(9)
so=bpy.data.objects.new("光",sun)
sc.collection.objects.link(so)
so.rotation_euler=Vector((-.56,.36,-.77)).to_track_quat("-Z","Y").to_euler()
cam=bpy.data.cameras.new("共通カメラ")
cam.lens=21
co=bpy.data.objects.new("カメラ",cam)
sc.collection.objects.link(co)
sc.camera=co
sc.view_settings.view_transform="AgX"
sc.render.resolution_x=1240
sc.render.resolution_y=800
sc.render.resolution_percentage=100
sc.render.image_settings.file_format="PNG"
sc.render.threads_mode="FIXED"
sc.render.threads=8
for tag,d,xy in zip(["near","far"],(9.,25.),eyes):
    co.location=(*xy,outside_height(xy)-.012+1.2)
    aim=np.r_[target,6.75 if tag=="near" else 5.7]
    co.rotation_euler=(Vector(aim)-co.location).to_track_quat("-Z","Y").to_euler()
    for side in ["before","after"]:
        for group, hide in [(before,side=="after"),(after,side=="before")]:
            for ob in group:
                ob.hide_render=hide
        # 高密度な透過葉でノイズ除去が葉模様をつぶさないよう、後の標本数を増やす。
        sc.cycles.samples = 48 if side=="after" else 14
        sc.render.filepath=str(OUT/f"{tag}_{side}.png")
        bpy.ops.render.render(write_still=True)
    print("比較カメラ",tag,list(co.location),"最近幹まで",min(np.linalg.norm(roots[:,:2]-xy,axis=1)))
