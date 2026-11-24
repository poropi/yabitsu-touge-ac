"""上原入口・上り側の角型標柱。実行方法は同梱の asset.json を参照。"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/landmarks/s1_bus_stop_rect"
COMPARE = ROOT / "export/compare/s1_signals_bus/obj01_busstop"
WORK = COMPARE / "work"
PHOTOS = COMPARE.parent / "obj03_busstop_pos/sv"
ATLAS = "uehara_rect_atlas.png"
BLEND = ASSET / "s1_bus_stop_rect.blend"
GROUP = "01 上原入口・角型標柱"
W, DEPTH, H = .387, .091, 2.184
PRINT_W = .355
PRINT_LOW, PRINT_HIGH = .626, 2.143
# 左上原点のアトラス。周囲は各区画の端色を延長する。
TILES = {"表": (4, 4, 456, 1020), "裏": (468, 4, 920, 1020),
         "札": (932, 4, 1020, 252), "札裏": (932, 264, 1020, 512), "側": (932, 524, 1020, 1020)}
# 同じ矩形・同じ縦画角で、実写と保存モデルを切り出す。
CARDS = [
    ("上りから見た表", 1, (166,420,402,868)),
    ("下りから見た裏", 2, (953,466,1103,750)),
    ("表の路線図と掲示", 1, (216,435,354,745)),
    ("裏の行先表示と掲示枠", 2, (984,475,1073,673)),
    ("上りからの遠景", 0, (551,481,682,625)),
    ("下りからの遠景", 3, (796,492,910,617)),
]


def make_art():
    import random
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(ROOT / "blender_scripts"))
    from s1_bus_stop import lettering, type_marks

    atlas = Image.new("RGB", (1024,1024), "#babbb2")
    def store_tile(name, im):
        x,y,r,b = TILES[name]
        tile = im.resize((r-x,b-y),Image.Resampling.LANCZOS)
        atlas.paste(Image.fromarray(np.pad(np.asarray(tile), ((4,4),(4,4),(0,0)), mode="edge")), (x-4,y-4))

    for reverse in (False, True):
        # 400pxは版面幅。画素を実物の位置関係に合わせて描いてからUV区画へ縮小。
        im = Image.new("RGB",(400,1700),"#dfd191")
        d = ImageDraw.Draw(im)
        ink = "#27281e"
        rng = random.Random(904 + reverse)
        lettering(im,"神 奈 中",(90,10,220,35),40,ink,6)
        lettering(im,"うえばら いりぐち",(42,59,316,30),27,ink,5)
        lettering(im,"上原入口",(9,98,382,90),100,ink,5)
        lettering(im,"UEBARA-IRIGUCHI",(22,202,356,33),34,ink,5)
        lettering(im,"次は",(109,249,78,32),28,"#ac4b3b",6)
        lettering(im,"藤棚",(203,249,84,32),28,"#345888",6)
        if reverse:
            d.rectangle((51,302,349,354), fill="#ceba78")
            for i,word in enumerate(("蓑　毛","ヤビツ峠")):
                yy=382+83*i
                d.rectangle((32,yy+5,62,yy+22),fill="#686646")
                type_marks(d,(66,yy+7,38,16),3,rng,ink)
                d.line((38,yy+31,98,yy+31),fill=("#477750","#547293")[i],width=4)
                lettering(im,word,(120,yy-4,243,44),45,ink,6)
        else:
            for i in range(5):
                yy=305+46*i
                d.rectangle((27,yy,373,yy+31),outline="#9c9167",width=2)
                if i:
                    d.line((199,yy-13,199,yy-1),fill="#4d7191",width=5)
                if i==4:
                    lettering(im,"ヤビツ峠",(102,yy,198,28),26,ink,5)
                else:
                    shade="#ac5b46" if i==0 else "#5a5841"
                    locations=((125,166,209),(132,238),(132,245),(137,235))[i]
                    for k in locations:
                        d.rectangle((k,yy+6,k+12,yy+19),fill=shade)
                        type_marks(d,(k+2,yy+19,27,7),2,rng,shade)
                if 0<i<4:
                    d.line((296,yy+28,296,yy+47),fill="#658153",width=5)
        d.rectangle((0,647,399,1314), fill="#c6cdd0")
        for yy in (637,1293):
            d.rectangle((0,yy,399,yy+27),fill="#aab0ae")
            d.line((0,yy,400,yy),fill="#767c78",width=4)
            d.line((0,yy+4,400,yy+4),fill="#e7e7db",width=4)
            d.line((0,yy+26,400,yy+26),fill="#747c7a",width=3)
            if not reverse:
                d.rounded_rectangle((54,yy+3,280,yy+23),5,fill="#d7bb52" if yy==637 else "#344f99")
                type_marks(d,(70,yy+8,192,8),2,rng,"#705e31" if yy==637 else "#d2d6e6")
            for xx in (18,380):
                d.ellipse((xx-2,yy+13,xx+2,yy+17),fill="#626a69")
        if not reverse:
            d.rectangle((51,1000,333,1277), fill="#c0c3c3")
            d.rectangle((55,1005,330,1260), fill="#eeece6",outline="#c1bfaf",width=2)
            type_marks(d,(66,1015,244,21),3,rng,"#82847c")
            d.rectangle((62,1047,190,1118),fill="#e8c839")
            d.rectangle((70,1061,100,1103),fill="#ce5842")
            type_marks(d,(111,1060,66,41),5,rng,"#797054")
            for yy in (1051,1100,1154):
                d.rectangle((200,yy,319,yy+11),fill="#d5b856")
                type_marks(d,(201,yy+17,110,19),3,rng,"#97938d")
            for j,c in enumerate(("#547796","#9e6e78","#768a7b")):
                d.rectangle((67+38*j,1162,84+38*j,1188),fill=c)
            type_marks(d,(72,1211,243,35),4,rng,"#868681")
            d.rectangle((0,1321,399,1699),fill="#d8c990")
            type_marks(d,(48,1345,292,23),3,rng,"#625c49")
            for j in range(4):
                xx=15+92*j
                d.rectangle((xx,1404,xx+91,1615),outline="#9f977c",width=2)
                for row in range(6-j%3):
                    type_marks(d,(xx+5,1414+30*row,76,14),3,rng,"#807961")
            type_marks(d,(88,1640,224,16),3,rng,"#68664f")
        else:
            type_marks(d,(147,1340,109,24),3,rng,"#696347")
        # 紙の淡い退色と縁の影。写真の画素は使用しない。
        a=np.asarray(im,dtype=float)
        y,x=np.indices(a.shape[:2])
        tint=1.3*np.cos(x/89+y/270)-4*np.exp(-np.minimum(x,399-x)/6)
        tint+=np.random.default_rng(81+reverse).normal(0,1.25,x.shape)
        store_tile("裏" if reverse else "表",Image.fromarray(np.uint8(np.clip(a+tint[:,:,None],0,255))))
    paper=Image.new("RGB",(140,206),"#e2e3df")
    d=ImageDraw.Draw(paper)
    d.rectangle((8,8,131,194),outline="#b9bdb8",width=2)
    for j in range(4):
        x=13+j*29
        d.rectangle((x,22,x+26,34),fill=("#c9b7ac","#bacab6","#b6c3c8","#c5b6bf")[j])
        for row in range(13):
            yy=37+11*row
            d.line((x,yy,x+25,yy),fill="#acb6b7")
            type_marks(d,(x+1,yy+2,22,4),1,random.Random(8*row+j),"#9a9d99")
    store_tile("札",paper)
    store_tile("札裏",Image.new("RGB",(100,200),"#dbd9cf"))
    side=Image.new("RGB",(94,1520),"#cbc9be")
    d=ImageDraw.Draw(side)
    for x,c in ((2,"#969991"),(5,"#dddcd1"),(87,"#b2b1a9"),(91,"#e4e1d5")):
        d.line((x,0,x,1519),fill=c,width=2)
    for y in (23,588,1167,1496):
        for x in (14,78):
            d.ellipse((x-3,y-3,x+3,y+3),fill="#777a75")
            d.line((x-1,y+1,x+1,y+1),fill="#cccdc3")
    store_tile("側",side)
    atlas.save(ASSET/ATLAS)


def material(name, srgb, metallic=0, rough=.55):
    import bpy
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    linear=[((c/255+.055)/1.055)**2.4 for c in srgb]
    m.diffuse_color=(*linear,1)
    shader=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value=(*linear,1)
    shader.inputs["Metallic"].default_value=metallic
    shader.inputs["Roughness"].default_value=rough
    return m


def mesh(name,rows,faces,mats,indices=None):
    import bpy
    data=bpy.data.meshes.new(name)
    data.from_pydata(rows,[],faces)
    data.update()
    obj=bpy.data.objects.new(name,data)
    bpy.data.collections[GROUP].objects.link(obj)
    for m in mats:
        data.materials.append(m)
    if indices is not None:
        for poly,idx in zip(data.polygons,indices,strict=True):
            poly.material_index=idx
    return obj


def set_uv(layer,poly,coords,tile):
    x,y,r,b=TILES[tile]
    for i,(s,t) in zip(poly.loop_indices,coords,strict=True):
        layer.data[i].uv=((x+s*(r-x))/1024, 1-(y+t*(b-y))/1024)


def body(art,metal,edge,side_mat):
    # 8点の断面を積む。表裏の印刷面は銀のリップより1.5mm奥に入る。
    levels=[(.536,.028,.032),(.595,W/2,.043),(.614,W/2,.0455),
            (PRINT_LOW,W/2,.0455),(PRINT_HIGH,W/2,.0455),(2.168,W/2,.0455),
            (2.175,W/2-.004,.043),(H,.128,.031)]
    verts=[]; faces=[]; indices=[]; printed={}
    for z,w,d in levels:
        rim=min(.016,w*.18)
        span=w-rim
        verts.extend([(x,y,z) for x,y in [(-w,-d+.004),(-span,-d),(span,-d),(w,-d+.004),
                                          (w,d-.004),(span,d),(-span,d),(-w,d-.004)]])
    for level in range(len(levels)-1):
        for j in range(8):
            a=level*8+j; b=level*8+(j+1)%8
            if level==3 and j in (1,5):
                order=[a,b,b+8,a+8]
                ring=[]
                for v in order:
                    x,y,z=verts[v]
                    ring.append(len(verts))
                    verts.append((math.copysign(PRINT_W/2-.0015,x),y-math.copysign(.0015,y),z+(.001 if z==PRINT_LOW else -.001)))
                for k in range(4):
                    n=(k+1)%4
                    faces.append((order[k],order[n],ring[n],ring[k]))
                    indices.append(2)
                printed[len(faces)]="表" if j==1 else "裏"
                faces.append(ring)
                indices.append(1)
            else:
                faces.append((a,b,b+8,a+8))
                if level==3 and j in (3,7):
                    printed[len(faces)-1]="側"
                    indices.append(3)
                else:
                    indices.append(2 if level==5 else 0)
    # 中心扇形にして、同一直線上の稜点を含む断面にも面積を持たせる。
    for level,down in ((0,True),(len(levels)-1,False)):
        idx=len(verts)
        verts.append((0,0,levels[level][0]))
        for j in range(8):
            a=level*8+j; b=level*8+(j+1)%8
            faces.append((idx,b,a) if down else (idx,a,b))
            indices.append(0)
    obj=mesh("角型本体・両面の表示と巻縁",verts,faces,[metal,art,edge,side_mat],indices)
    uv=obj.data.uv_layers.new(name="UVMap")
    for i,tile in printed.items():
        set_uv(uv,obj.data.polygons[i],[(0,1),(1,1),(1,0),(0,0)],tile)
    return obj


def rectangular_tube(name,w,d,bevel,z0,z1,mat):
    # 面取りされた角支柱。地上部分を閉じたソリッドで表す。
    x,y=w/2,d/2
    outline=[(-x+bevel,-y),(x-bevel,-y),(x,-y+bevel),(x,y-bevel),
             (x-bevel,y),(-x+bevel,y),(-x,y-bevel),(-x,-y+bevel)]
    verts=[(a,b,z) for z in (z0,z1) for a,b in outline]
    faces=[tuple(reversed(range(8))),tuple(range(8,16))]
    faces.extend((i,(i+1)%8,(i+1)%8+8,i+8) for i in range(8))
    return mesh(name,verts,faces,[mat])


def notice(art,metal):
    # 路線図側だけに吊るした薄い札。下の角が支柱から離れ、裏からも白い紙端が見える。
    profile=[(.157,-.057,.095),(.296,-.039,.090),(.434,-.030,.085)]
    verts=[(x,y+dy,z) for dy in (0,.0025) for z,y,w in profile for x in (-w,w)]
    faces=[]; indices=[]; mapping={}
    for k in (0,1):
        j=2*k
        faces.extend([(j,j+1,j+3,j+2),(j+7,j+6,j+8,j+9)])
        t0=(.434-profile[k][0])/.277
        t1=(.434-profile[k+1][0])/.277
        for i,tile in enumerate(("札","札裏")):
            mapping[2*k+i]=(tile,[(0,t0),(1,t0),(1,t1),(0,t1)])
        indices.extend((0,0))
    for a,b in [(0,1),(1,3),(3,5),(5,4),(4,2),(2,0)]:
        faces.append((b,a,a+6,b+6))
        indices.append(1)
    obj=mesh("支柱の時刻表札",verts,faces,[art,metal],indices)
    obj.rotation_euler.z=math.radians(19)
    uv=obj.data.uv_layers.new(name="UVMap")
    for i,(tile,coords) in mapping.items():
        set_uv(uv,obj.data.polygons[i],coords,tile)


def build():
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.unit_settings.system="METRIC"
    group=bpy.data.collections.new(GROUP)
    scene.collection.children.link(group)
    metal=material("銀灰色のアルミ外枠",(189,190,186),.38,.43)
    edge=material("アルミの継ぎ目",(154,157,153),.36,.47)
    pole=material("角支柱の亜鉛色",(131,132,123),.52,.53)
    tan=material("札を留める帯金",(156,145,117),.35,.58)
    green=material("緑の留め帯",(63,109,73),.10,.60)
    art=material("上原入口・自作印刷（非発光）",(218,207,148),0,.62)
    texture=art.node_tree.nodes.new("ShaderNodeTexImage")
    tex=bpy.data.images.load(str(ASSET/ATLAS))
    tex.pack()
    tex.filepath="//"+ATLAS
    texture.image=tex
    art.node_tree.nodes.active=texture
    bsdf=next(n for n in art.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    art.node_tree.links.new(texture.outputs["Color"],bsdf.inputs["Base Color"])
    side_mat=art.copy()
    side_mat.name="側板・筋と留めねじ"
    side_shader=next(n for n in side_mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    side_shader.inputs["Metallic"].default_value=.18
    side_shader.inputs["Roughness"].default_value=.50
    obj=body(art,metal,edge,side_mat)
    rectangular_tube("舗装から立つ角支柱",.048,.043,.003,0,.55,pole)
    rectangular_tube("支柱上端の留め金",.055,.049,.004,.422,.533,tan)
    rectangular_tube("緑の留め帯",.057,.052,.004,.442,.468,green)
    rectangular_tube("札上端の固定帯",.060,.064,.004,.418,.439,edge)
    tab=rectangular_tube("裏側の縦の留め金",.038,.009,.002,.257,.430,tan)
    tab.location.y=.022
    notice(art,metal)
    for screen in bpy.data.screens:
        for a in screen.areas:
            if a.type=="VIEW_3D":
                sp=a.spaces.active
                sp.shading.color_type="TEXTURE"
                sp.overlay.show_overlays=False
                sp.region_3d.view_distance=3.85
                sp.region_3d.view_location=(0,0,H/2)
                sp.region_3d.view_rotation=Vector((-.36,1,-.08)).to_track_quat('-Z','Y')
    bpy.context.view_layer.objects.active=obj
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),relative_remap=False)


def photos_render():
    import bpy
    from mathutils import Vector, Matrix
    fit=json.loads((WORK/"b02_fit.json").read_text())
    scene=bpy.context.scene
    scene.render.engine="CYCLES"
    scene.cycles.samples=12
    scene.cycles.use_denoising=True
    scene.view_settings.view_transform="Standard"
    scene.render.film_transparent=True
    scene.render.image_settings.color_mode="RGBA"
    scene.render.image_settings.file_format="PNG"
    world=bpy.data.worlds.new("昼光")
    scene.world=world
    world.use_nodes=True
    bg=next(n for n in world.node_tree.nodes if n.type=="BACKGROUND")
    bg.inputs[0].default_value=(.80,.85,.98,1)
    bg.inputs[1].default_value=.56
    sun=bpy.data.lights.new("日差し","SUN")
    sun.energy=2.05
    sun.angle=math.radians(3)
    sun.color=(1,.958,.85)
    ob=bpy.data.objects.new("日差し",sun)
    scene.collection.objects.link(ob)
    ob.rotation_euler=Vector((.50,1,-1.3)).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new("照合カメラ")
    camera=bpy.data.objects.new("照合カメラ",data)
    scene.collection.objects.link(camera)
    scene.camera=camera
    data.sensor_fit="HORIZONTAL"
    data.sensor_width=32
    local=Matrix.Rotation(-math.radians(fit["rotation_deg"]),3,'Z')
    scene.render.resolution_percentage=100
    for i,(_,vi,box) in enumerate(CARDS):
        view=fit["views"][vi]
        camera.location=local @ Vector(view["camera_ENU"])
        h=math.radians(view["heading"])
        p=math.radians(2)
        direction=Vector((math.sin(h)*math.cos(p),math.cos(h)*math.cos(p),math.sin(p)))
        camera.rotation_euler=(local @ direction).to_track_quat('-Z','Y').to_euler()
        x,y,r,b=box
        w=r-x
        data.lens=32*651.6127/w
        data.shift_x=((x+r)/2-750)/w
        data.shift_y=(500-(y+b)/2)/w
        # 整数倍で透視と切り出しを維持し、拡大しても文字を確認できる解像度を確保する。
        scale=math.ceil(480/(b-y)) if i<4 else 2
        scene.render.resolution_x=w*scale
        scene.render.resolution_y=(b-y)*scale
        scene.render.filepath=str(WORK/f"b02_render_{i}.png")
        bpy.ops.render.render(write_still=True)


def compare():
    from PIL import Image, ImageDraw, ImageFont
    fit=json.loads((WORK/"b02_fit.json").read_text())
    image=Image.new("RGB",(1224,1514),"#f5f3ec")
    d=ImageDraw.Draw(image)
    def label(x,y,txt,size,color="#263634",weight=5):
        path=f"/System/Library/Fonts/ヒラギノ角ゴシック W{weight}.ttc"
        d.text((x,y),txt,font=ImageFont.truetype(path,size),fill=color,anchor='lt')
    label(26,21,"上原入口　上り側の角型標柱",32,weight=6)
    label(27,70,"2025年7月の写真と単体モデル　｜　各組は同じ撮影位置・向き・切り出し範囲",16)
    for i,(title,vi,box) in enumerate(CARDS):
        col,row=i%2,i//2
        top=(114,645,1182)[row]
        left=24+col*600
        d.line((left,top,left+574,top),fill="#758680",width=1)
        label(left,top+12,title,21,weight=6)
        view=fit["views"][vi]
        label(left,top+43,"実写　"+view["photo"][4:-4],14)
        label(left+292,top+43,"Blender",14)
        photo=Image.open(PHOTOS/view['photo']).convert("RGB").crop(box)
        model=Image.open(WORK/f"b02_render_{i}.png").convert("RGBA")
        max_h=(443,445,239)[row]
        height=min(max_h,round(282*photo.height/photo.width))
        width=round(photo.width*height/photo.height)
        target=(width,height)
        for j,source in enumerate((photo,model)):
            xx=left+j*292
            yy=top+67
            d.rectangle((xx,yy,xx+281,yy+max_h-1),fill="#ddded7")
            piece=source.resize(target,Image.Resampling.LANCZOS)
            at=(xx+(282-width)//2,yy+(max_h-height)//2)
            image.paste(piece,at,piece if j else None)
    label(26,1490,"写真 © Google Street View　　モデルの印刷は自作。掲示の細字は線と色面で近似。",14)
    image.save(COMPARE/"busstop_rect_compare.jpg",quality=94,subsampling=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("art","build","render","compare"))
    argv=sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
    op=parser.parse_args(argv).operation
    {"art":make_art,"build":build,"render":photos_render,"compare":compare}[op]()
