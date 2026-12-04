"""blender -b --python-exit-code 1 --python build_samples.py -- {build|render} NN ..."""
import bpy
import json
import math
import sys
from pathlib import Path
from mathutils import Vector

KIT=Path(__file__).resolve().parent
ROOT=KIT.parents[2]
WORK=ROOT/"export/s1_ground/work/g02"
sys.path.insert(0,str(KIT))
from flora import add_flora

TITLES=["家・建物の敷地","畑・家庭菜園","田んぼ","刈った草地・土手","雑草の空き地・斜面",
        "竹やぶ","林・林床","砂利・土の駐車場","舗装・石畳の広場","石垣上の草木と水路"]
REFS=[[(700,"L"),(2000,"L"),(4100,"L")],[(3100,"R"),(1400,"R"),(2900,"R")],
      [(2100,"L")],[(1400,"L"),(500,"L")],[(3800,"L"),(3500,"L"),(1400,"L")],
      [(400,"L"),(1500,"L")],[(3900,"L"),(0,"L"),(100,"L")],
      [(1200,"L"),(1800,"R"),(2900,"R")],[(2100,"R")],[(500,"L"),(1300,"L"),(3700,"R")]]
BOUNDS=(0,16,-20,44)
def ease(t):
    t=min(1,max(0,t))
    return t*t*(3-2*t)

def ground_height(cat,x,y):
    wave=(math.sin(x*.82+y*.36)*.018+math.cos(y*.57-x*.42)*.012)*min(1,x)
    if cat==2:
        return -.065+.155*(.5+.5*math.cos((x-.45)*2*math.pi/.9))**1.45+wave*.55
    if cat==3:
        bank=min(x-1.01,abs(y-12)-.43)
        return -.16+.34*(1-ease((bank+.14)/.45)) - .18*(1-ease(x/.37))+wave*.14
    if cat in (4,5,6,7):
        slope={4:.20,5:.31,6:.16,7:.16}[cat]
        return slope*min(x,7.7)+wave*2.7+.072*math.sin(x*.48+y*.17)*min(x,1)
    if cat==8:
        center=2.92+1.07*math.sin((y-12)*.115)+.24*math.sin(y*.37)
        distance=min(abs(x-center+.74),abs(x-center-.74))
        return wave*.58-.032*(1-ease((distance-.1)/.28))
    if cat==10:
        top=1.05+.10*math.sin(y*.34)+.055*math.cos(.54*y)
        if x<=1.8:
            return -.235
        if x<=2.8:
            return -.235+(top+.235)*(x-1.8)
        return top+min((x-2.8)*.13,.62)+wave
    return wave*(.12 if cat==9 else .62)

def link(obj,collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)

def mesh_obj(name,verts,faces,uvs,collection):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    uv=mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv",[c for f in faces for i in f for c in uvs[i]])
    obj=bpy.data.objects.new(name,mesh)
    collection.objects.link(obj)
    return obj

def spec_for(cat,key):
    base=dict(ksAmbient=.48,ksDiffuse=.62,ksSpecular=.025,ksSpecularEXP=16.)
    if key=="ground":
        slots=dict(txDiffuse=f"parcel_{cat:02}_color",txNormal=f"parcel_{cat:02}_normal",
                   txMaps="ground_maps",txDetail=f"micro_{cat:02}_color",txNormalDetail=f"micro_{cat:02}_normal")
        props=dict(base,useDetail=1.,detailUVMultiplier=8.,detailNormalBlend=.48,
                   fresnelC=0.,fresnelEXP=5.,fresnelMaxLevel=0.)
        shader="ksPerPixelMultiMap_NMDetail"
    elif cat==6 and key in ("foliage","bamboo_solids"):
        slots=dict(txDiffuse="bamboo_edge_color")
        props=dict(base,ksAlphaRef=.30)
        shader="ksPerPixelAT"
    elif key=="foliage":
        slots=dict(txDiffuse="houselot_foliage_color" if cat==1 else "foliage_color")
        props=dict(base,ksAlphaRef=.30)
        shader="ksPerPixelAT"
    else:
        slots=dict(txDiffuse=key+"_color",txNormal=key+"_normal")
        props=base
        shader="ksPerPixelNM"
    return dict(shader=shader,properties=props,textures={k:f"textures/{v}.dds" for k,v in slots.items()},
                alpha_test=shader=="ksPerPixelAT",two_sided=key=="foliage")

def make_material(cat,key):
    name=f"G02_{cat:02}_ground" if key=="ground" else f"G02_{key}"
    if cat in (1,6) and key=="foliage": name=f"G02_{cat:02}_foliage"
    existing=bpy.data.materials.get(name)
    if existing:
        return existing
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    spec=spec_for(cat,key)
    mat["ac_spec"]=json.dumps(spec)
    nodes=mat.node_tree.nodes
    wire=mat.node_tree.links.new
    bs=next(n for n in nodes if n.type=="BSDF_PRINCIPLED")
    bs.inputs["Roughness"].default_value=.87 if key!="foliage" else .78
    bs.inputs["Specular IOR Level"].default_value=.16
    uv=nodes.new("ShaderNodeTexCoord").outputs["UV"]
    def vec(op,a,b=None):
        n=nodes.new("ShaderNodeVectorMath")
        n.operation=op
        wire(a,n.inputs[0])
        if isinstance(b,tuple):
            n.inputs[1].default_value=b
        elif b is not None:
            wire(b,n.inputs[1])
        return n.outputs[0]
    def tex(slot,mapping,raw=False):
        n=nodes.new("ShaderNodeTexImage")
        p=KIT/spec["textures"][slot]
        img=bpy.data.images.load(str(p),check_existing=True)
        if raw:
            img.colorspace_settings.name="Non-Color"
        if key=="ground":
            img.alpha_mode="CHANNEL_PACKED"
        img.filepath="//"+spec["textures"][slot]
        n.image=img
        n.label=slot
        wire(mapping,n.inputs[0])
        return n
    def normal(node):
        n=vec("MULTIPLY",node.outputs[0],(1,-1,1))
        return vec("ADD",n,(0,1,0))
    color=tex("txDiffuse",uv)
    tint=color.outputs["Color"]
    if spec["alpha_test"]:
        test=nodes.new("ShaderNodeMath")
        test.operation="GREATER_THAN"
        test.inputs[1].default_value=.30
        wire(color.outputs["Alpha"],test.inputs[0])
        opacity=test.outputs[0]
        if key=="bamboo_solids":
            geometry=nodes.new("ShaderNodeNewGeometry")
            front=nodes.new("ShaderNodeMath")
            front.operation="SUBTRACT"
            wire(opacity,front.inputs[0])
            wire(geometry.outputs["Backfacing"],front.inputs[1])
            front.use_clamp=True
            opacity=front.outputs[0]
        wire(opacity,bs.inputs["Alpha"])
    else:
        normal_rgb=normal(tex("txNormal",uv,True))
        if key=="ground":
            fine_uv=vec("MULTIPLY",uv,(8,8,8))
            fine=tex("txDetail",fine_uv)
            mult=nodes.new("ShaderNodeMixRGB")
            mult.blend_type="MULTIPLY"
            mask=nodes.new("ShaderNodeMath")
            mask.operation="SUBTRACT"
            mask.inputs[0].default_value=1
            wire(color.outputs["Alpha"],mask.inputs[1])
            wire(mask.outputs[0],mult.inputs[0])
            wire(tint,mult.inputs[1])
            wire(fine.outputs[0],mult.inputs[2])
            tint=mult.outputs[0]
            detail=normal(tex("txNormalDetail",fine_uv,True))
            perturb=vec("SUBTRACT",detail,(.5,.5,1))
            amplitude=.48*(1-102/255)
            normal_rgb=vec("ADD",normal_rgb,vec("MULTIPLY",perturb,(amplitude,)*3))
            maps=tex("txMaps",uv,True)
            wire(maps.outputs[0],bs.inputs["Specular IOR Level"])
        n=nodes.new("ShaderNodeNormalMap")
        wire(normal_rgb,n.inputs["Color"])
        wire(n.outputs[0],bs.inputs["Normal"])
    wire(tint,bs.inputs["Base Color"])
    return mat

def positions(lo,hi,step,extras=()):
    values={lo,hi}
    values.update(round(lo+k*step,5) for k in range(1,math.ceil((hi-lo)/step)))
    values.update(t for t in extras if lo<t<hi)
    return sorted(values)

def land(cat,game):
    def grid(name,xs,ys,mat,wall=False):
        vs=[(x,y,ground_height(cat,x,y)) for y in ys for x in xs]
        uv=[(y/1.9,z/1.9) if wall else (x/16,(y+20)/64) for x,y,z in vs]
        w=len(xs)
        fs=[(i,i+1,i+w+1,i+w) for j in range(len(ys)-1) for k in range(w-1) for i in [j*w+k]]
        o=mesh_obj(name,vs,fs,uv,game)
        o.data.materials.append(make_material(cat,mat))
        for f in o.data.polygons: f.use_smooth=not wall
    if cat==10:
        ys=positions(-20,44,.64)
        from channel import build_channel
        build_channel(game,make_material,mesh_obj,ground_height)
        grid("G02_10_bank",positions(2.8,16,.8),ys,"ground")
    elif cat==8:
        # 轍の曲がりを列の配置で追い、平らな砂利面の分割を減らす。
        verts=[]
        ys=positions(-20,44,.75)
        for y in ys:
            center=2.92+1.07*math.sin((y-12)*.115)+.24*math.sin(y*.37)
            xs=[0]+[center+offset for offset in (-1.12,-.91,-.74,-.57,-.36,.36,.57,.74,.91,1.12)]+[6.1,9.3,12.6,16]
            verts.extend((x,y,ground_height(cat,x,y)) for x in xs)
        w=len(xs)
        fs=[(i,i+1,i+w+1,i+w) for j in range(len(ys)-1) for k in range(w-1) for i in [j*w+k]]
        ob=mesh_obj("G02_08_surface",verts,fs,[(x/16,(y+20)/64) for x,y,z in verts],game)
        ob.data.materials.append(make_material(cat,"ground"))
        for face in ob.data.polygons: face.use_smooth=True
    else:
        sx={1:2,2:.1125,3:.68,4:.8,5:.8,6:1,7:1,8:.16,9:4}[cat]
        sy={1:2,2:2,3:1,4:1.4,5:1.4,6:1.4,7:1.4,8:.75,9:4}[cat]
        xs=positions(0,16,sx,(.15,.37,.87,1.01,1.15,1.32) if cat==3 else ())
        ys=positions(-20,44,sy,(11.25,11.45,11.6,12.4,12.55,12.75) if cat==3 else ())
        grid(f"G02_{cat:02}_surface",xs,ys,"ground")

def settings(sc):
    sc.render.engine="CYCLES"
    sc.cycles.samples=8
    sc.cycles.use_denoising=True
    sc.render.threads_mode="FIXED"
    sc.render.threads=7
    sc.render.image_settings.file_format="JPEG"
    sc.render.image_settings.quality=94
    sc.view_settings.view_transform="AgX"
    sc.world=bpy.data.worlds.new("Daylight")
    sc.world.use_nodes=True
    tree=sc.world.node_tree
    bg=next(n for n in tree.nodes if n.type=="BACKGROUND")
    bg.inputs[0].default_value=(.58,.69,.86,1)
    bg.inputs[1].default_value=.78

def environment(cat,context):
    # 位置の基準になる路肩と試験台。GAME コレクションだけがKN5出力対象。
    verts=[(-8,-20,0),(0,-20,0),(0,44,0),(-8,44,0)]
    road=mesh_obj("Road datum",verts,[(0,1,2,3)],[(x/2,y/2) for x,y,z in verts],context)
    road.data.materials.append(make_material(cat,"asphalt"))
    light=bpy.data.lights.new("Sun","SUN")
    light.energy=3.1
    light.angle=math.radians(7)
    o=bpy.data.objects.new("Sun",light)
    context.objects.link(o)
    o.rotation_euler=Vector((.54,.42,-.80)).to_track_quat("-Z","Y").to_euler()
    # 遠方を無彩色の台で受ける。試験区画の実際の境界を隠さない。
    size=1800
    vs=[(-size,-size,-.75),(size,-size,-.75),(size,size,-.75),(-size,size,-.75)]
    floor=mesh_obj("Studio surround",vs,[(0,1,2,3)],[(0,0),(1,0),(1,1),(0,1)],context)
    m=bpy.data.materials.new("Studio grey"); m.diffuse_color=(.25,.27,.25,1)
    floor.data.materials.append(m)

def cameras(sc,cat,context):
    rows=[]
    side=REFS[cat-1][0][1]
    direction=1 if side=="R" else -1
    y0=(-8.0 if direction==1 else 27.8)
    if cat==1: y0=41.0  # 土間を経て奥の芝庭を見る。低い視点でも手前の株が照準に掛からない。
    if cat==3: y0=15.95
    if cat==10: y0=26.2
    for h in (1.2,2.4):
        for a in (43.,67.7):
            for field in ("near","far"):
                if field=="near":
                    dx,dy=(2.52,2.72)
                else:
                    dx,dy=(6.65,29.25)
                x0=-1.60 if cat==7 and field=="far" else -.82
                tx,ty=x0+dx,y0+dy*direction
                tz=ground_height(cat,tx,ty)
                if field=="far" and cat in (2,3,5):
                    tz+= {2:.21,3:.38,5:.27}[cat]
                if cat==10 and field=="far":
                    tx=1.36
                    tz=ground_height(cat,tx,ty)
                if cat==10 and field=="near":
                    tx=1.29
                    tz=ground_height(cat,tx,ty)
                if cat==6:
                    if field=="near":
                        x0=-2.25
                        tx,ty,tz=.95,y0-1.90,.32
                    else:
                        x0=-3.25
                        tx,ty,tz=1.1,y0-28.,.28
                name=f'{field}_h{round(h*10):02d}_v{round(a*10):03d}'
                data=bpy.data.cameras.new(name)
                data.sensor_fit="HORIZONTAL"
                data.lens=32/(2*math.tan(math.radians(50)))
                data.sensor_width=32
                cam=bpy.data.objects.new(name,data)
                context.objects.link(cam)
                cam.location=(x0,y0,h)
                cam.rotation_euler=(Vector((tx,ty,tz))-cam.location).to_track_quat("-Z","Y").to_euler()
                # 双方の水平画角を100°に固定し、縦画角を変える。
                aspect=math.tan(math.radians(50))/math.tan(math.radians(a/2))
                w=1152
                rh=round(w/aspect)
                rows.append(dict(camera=name,height_m=h,hfov_deg=100.,vfov_deg=a,range=field,
                                 width=w,height=rh,aspect=aspect,
                                 camera_xyz=list(cam.location),aim_xyz=[tx,ty,tz],
                                 horizontal_distance_m=math.hypot(tx-x0,ty-y0)))
    return rows

def activate(sc,row):
    sc.camera=bpy.data.objects[row["camera"]]
    sc.render.resolution_percentage=100
    sc.render.resolution_x=row["width"]
    sc.render.resolution_y=row["height"]
    correction=row["aspect"]*row["height"]/row["width"]
    sc.render.pixel_aspect_x=max(1,correction)
    sc.render.pixel_aspect_y=max(1,1/correction)

def build(cat):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.unit_settings.system="METRIC"
    bpy.context.preferences.filepaths.save_version=0
    settings(sc)
    game=bpy.data.collections.new("GAME")
    ctx=bpy.data.collections.new("STUDIO")
    for coll in (game,ctx): sc.collection.children.link(coll)
    land(cat,game)
    if cat==1:
        from houselot_plants import make_shrubs
        shrubs = [tuple(s.values()) for s in json.loads((KIT/"houselot_sample.json").read_text())]
        plant = make_shrubs(shrubs,lambda x,y:ground_height(cat,x,y),lambda k:make_material(cat,k))
    elif cat==6:
        from bamboo_edge import bamboo_edge
        plant=bamboo_edge(lambda x,y:ground_height(cat,x,y),lambda k:make_material(cat,k),BOUNDS)
        sc.cycles.transparent_max_bounces=32
    else:
        plant=add_flora(cat,lambda x,y:ground_height(cat,x,y),lambda k:make_material(cat,k),BOUNDS)
    if plant: link(plant,game)
    environment(cat,ctx)
    cams=cameras(sc,cat,ctx)
    activate(sc,cams[2])
    sc["g02_cameras"]=json.dumps(cams)
    for mat in bpy.data.materials:
        if not mat.node_tree: continue
        # リンクの深さごとに列を置き、保存した制作元で材質をたどれるようにする。
        tree=mat.node_tree
        depth={}
        def visit(node,level):
            if depth.get(node,-1)>=level: return
            depth[node]=level
            for inp in node.inputs:
                for edge in inp.links: visit(edge.from_node,level+1)
        for node in tree.nodes:
            if node.type=="OUTPUT_MATERIAL": visit(node,0)
        rows={}
        for node,level in depth.items():
            i=rows.get(level,0)
            node.location=(-level*245,-i*340)
            rows[level]=i+1
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                area.spaces.active.region_3d.view_perspective="CAMERA"
    bpy.ops.wm.save_as_mainfile(filepath=str(KIT/f"sample_{cat:02}.blend"),relative_remap=False,compress=True)

def render(cat,filter_view):
    bpy.ops.wm.open_mainfile(filepath=str(KIT/f"sample_{cat:02}.blend"))
    sc=bpy.context.scene
    # OIIO の DDS 実読込をここで強制。欠損/読めない画像をピンクで納品しない。
    for im in bpy.data.images:
        if im.source=="FILE":
            assert im.filepath.endswith(".dds") and Path(bpy.path.abspath(im.filepath)).is_file(), im.filepath
            assert im.size[0]>0 and len(im.pixels)>0,im.name
    pref=bpy.context.preferences.addons["cycles"].preferences
    try:
        pref.compute_device_type="METAL"
        pref.refresh_devices()
        for d in pref.devices: d.use=d.type=="METAL"
        if any(d.use for d in pref.devices): sc.cycles.device="GPU"
    except TypeError:
        pass
    count={}
    for ob in bpy.data.collections["GAME"].objects:
        ob.data.calc_loop_triangles()
        count[ob.name]=len(ob.data.loop_triangles)
    mats={m.name:json.loads(m["ac_spec"]) for ob in bpy.data.collections["GAME"].objects for m in ob.data.materials}
    cams=json.loads(sc["g02_cameras"])
    info=dict(id=cat,title=TITLES[cat-1],bounds_m=list(BOUNDS),references=REFS[cat-1],mesh_triangles=count,
              materials=mats,cameras=cams,source=f"sample_{cat:02}.blend")
    WORK.mkdir(parents=True,exist_ok=True)
    (WORK/f"sample_{cat:02}.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    from mip_preview import embedded_mips
    table=embedded_mips(WORK/"embedded_mips")
    (WORK/f"mips_{cat:02}.json").write_text(json.dumps(table,indent=2))
    sc.render.use_persistent_data=True
    for row in cams:
        if filter_view=="far" and row["range"]!="far": continue
        if filter_view not in (None,"far") and row["camera"]!=filter_view: continue
        activate(sc,row)
        sc.render.filepath=str(WORK/f'{cat:02}_{row["camera"]}.jpg')
        bpy.ops.render.render(write_still=True)
        print("G02 RENDER",cat,row["camera"],flush=True)
        if row["camera"]=="far_h24_v430":
            # 物理カメラと画角を固定し、中央の一部分にのみ多くの画素を割り当てる。
            sc.render.resolution_x*=4
            sc.render.resolution_y*=4
            sc.render.use_border=True
            sc.render.use_crop_to_border=True
            sc.render.border_min_x=.40
            sc.render.border_max_x=.60
            sc.render.border_min_y=.38
            sc.render.border_max_y=.61
            sc.render.filepath=str(WORK/f"{cat:02}_far_detail.jpg")
            bpy.ops.render.render(write_still=True)
            sc.render.use_border=False
            sc.render.use_crop_to_border=False

if __name__=="__main__":
    args=sys.argv[sys.argv.index("--")+1:]
    for cat in map(int,args[1].split(",")):
        if args[0]=="build": build(cat)
        else: render(cat,args[2] if len(args)>2 else None)
