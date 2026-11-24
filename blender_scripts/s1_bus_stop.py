"""神奈中の白百合型標柱。実行例と UV の仕様は制作元の asset.json を参照。"""
import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/landmarks/s1_bus_stop"
COMPARE = ROOT / "export/compare/s1_signals_bus/obj01_busstop"
SCRIPT = Path(__file__).resolve()
ATLAS = "bus_stop_atlas.png"
STONE = "concrete.png"
NAMES = "落合入口 名古木 上原台 上原入口 藤棚 東中学校前 中丸橋 久保 才戸入口 小蓑毛 鳥居前 青年橋 蓑毛中".split()
KANA = "おちあいいりぐち ながぬき うえばらだい うえばらいりぐち ふじだな ひがしちゅうがっこうまえ なかまるばし くぼ さいといりぐち こみのげ とりいまえ せいねんばし みのげなか".split()
H = 2.46
HEAD_BASE = 1.887
WHITE_BASE = 1.20
PRINT_END = .805
FACE_WIDTH = .388
FACE_DEPTH = .039
FACE_NAME = "白百合型・両面表示と銀の巻縁"
ORANGE_STOPS = {"中丸橋", "青年橋", "名古木"}


def font(size, weight=6):
    from PIL import ImageFont
    return ImageFont.truetype(f"/System/Library/Fonts/ヒラギノ角ゴシック W{weight}.ttc", size)


def lettering(canvas, text, box, size, color, weight=6):
    """縦横比を保ち、長い停留所名だけ指定幅に長体で収める。"""
    from PIL import Image, ImageDraw
    face = font(size, weight)
    bounds = face.getbbox(text)
    ink = Image.new("RGBA", (bounds[2]-bounds[0], bounds[3]-bounds[1]))
    ImageDraw.Draw(ink).text((-bounds[0], -bounds[1]), text, font=face, fill=color)
    x, y, w, h = box
    ink = ink.resize((min(w, ink.width), min(h, ink.height)), Image.Resampling.LANCZOS)
    canvas.paste(ink, (x+(w-ink.width)//2, y+(h-ink.height)//2), ink)


def type_marks(draw, box, rows, rng, ink):
    """判別できない細字の代わりに、長短の活字の塊を配置する。"""
    x, y, w, h = box
    for row in range(rows):
        left = x
        yy = y + row*h/rows
        while left < x+w-4:
            length = min(rng.randint(3, 13), x+w-left)
            draw.rectangle((left, yy, left+length, yy+1.7), fill=ink)
            left += length+rng.randint(2, 6)


def head_art(index):
    from PIL import Image, ImageDraw
    ink = "#302f27"
    im = Image.new("RGB", (388, 565), "#e8d397")
    d = ImageDraw.Draw(im)
    for c, x, y, angle in [('神', 65, 29, 27), ('奈', 166, 11, 0), ('中', 244, 29, -27)]:
        from PIL import Image as PILImage
        g = PILImage.new("RGBA", (56, 56))
        lettering(g, c, (0, 0, 56, 56), 40, ink, 5)
        g = g.rotate(angle, PILImage.Resampling.BICUBIC, expand=True)
        im.paste(g, (x, y), g)
    lettering(im, KANA[index], (23, 109, 342, 34), 31, ink, 5)
    lettering(im, NAMES[index], (13, 151, 362, 82), 81, ink, 6)
    next_stop = (NAMES + ["蓑毛"])[index+1]
    previous = (["末広小学校前"] + NAMES)[index]
    lettering(im, "次は", (13, 243, 60, 27), 24, "#9b4530", 5)
    if index==0:
        lettering(im, previous, (77, 242, 266, 28), 25, "#374344", 5)
        lettering(im, "下宿 経由　秦野駅", (24, 280, 340, 29), 25, ink)
    else:
        lettering(im, next_stop+"（ヤビツ峠方面）", (74, 242, 302, 28), 24, "#374344", 5)
        lettering(im, previous+"（秦野駅方面）", (66, 272, 310, 26), 22, "#374344", 5)
    if NAMES[index] in {"小蓑毛", "落合入口", "才戸入口"}:
        # 赤い現在地と縦につながる略図。読み取れない中間のラベルを字に似た線にする。
        labels=([NAMES[index], None, "秦野駅"] if index==0 else
                ["ヤビツ峠", "蓑　毛", NAMES[index], None, None, "秦野駅"])
        for i, label in enumerate(labels):
            y=326+i*39
            d.rectangle((47,y,342,y+29), outline="#ab9c72", width=2)
            if i:
                d.line((193,y-10,193,y), fill="#807858", width=3)
            if label:
                color="#9e4935" if label==NAMES[index] else ink
                lettering(im,label,(59,y+1,271,27),24,color,5)
            else:
                type_marks(d,(142,y+9,103,12),3,random.Random(i),"#81785b")
    else:
        for i, (code, dest) in enumerate([("秦20", "蓑　毛"), ("秦21", "ヤビツ峠"), ("秦20・21", "下宿 経由　秦野駅")]):
            y = 322+i*46
            lettering(im, code, (12, y, 81, 30), 24, ink)
            d.line((18, y+32, 89, y+32), fill=("#367457", "#436584", "#63554d")[i], width=4)
            lettering(im, dest, (105, y, 272, 32), 30, ink)
    return im


def timetable(reverse):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (388, 1082), "#e1e0d9")
    d = ImageDraw.Draw(im)
    rng = random.Random(302 + reverse)
    d.rectangle((0, 0, 387, 17), fill="#a5a79e")
    d.line((0, 2, 387, 2), fill="#ededdf", width=3)
    if not reverse:
        d.rectangle((54, 21, 334, 45), fill="#d9c34f")
        lettering(im, "神奈川中央交通", (68, 24, 250, 19), 17, "#494333", 5)
    # 空きの大きい白地。写真で時刻表が見えるのは中央掲示枠の下半分。
    d.rectangle((11, 364, 376, 648), fill="#eeeae1", outline="#aaa99e", width=3)
    for i, shade in enumerate(["#aec5cb", "#d0b7b7", "#afc4b5"]):
        x = 19+i*118
        d.rectangle((x, 389, x+111, 412), fill=shade)
        for j in range(10):
            y = 414+j*22
            d.line((x, y, x+111, y), fill="#a9a9a2", width=2)
            type_marks(d, (x+2, y+3, 104, 9), 2, rng, "#747670")
        for j in range(4):
            d.line((x+j*30, 412, x+j*30, 633), fill="#b5b5ad")
    if not reverse:
        d.rectangle((20, 374, 350, 525), fill="#eae5db", outline="#aeaca0", width=2)
        d.rectangle((30, 387, 187, 442), fill="#e5c748")
        d.rectangle((41, 397, 65, 429), fill="#c55744")
        type_marks(d, (72, 400, 101, 29), 4, rng, "#504631")
        d.rectangle((203, 394, 338, 425), fill="#d9ce86")
        type_marks(d, (212, 401, 120, 16), 2, rng, "#555145")
        d.rectangle((35, 462, 67, 501), fill="#486593")
        type_marks(d, (79, 454, 252, 46), 5, rng, "#737471")
    else:
        type_marks(d, (23, 371, 332, 14), 2, rng, "#595e58")
        d.rectangle((13, 396, 374, 560), fill="#ebe9de")
        type_marks(d, (25, 409, 336, 60), 4, rng, "#45483e")
        type_marks(d, (30, 489, 324, 54), 5, rng, "#68695e")
    d.rectangle((0, 648, 387, 668), fill="#9a9c95")
    d.rectangle((0, 666, 387, 1081), fill="#deded1" if reverse else "#e2cb8e")
    if not reverse:
        d.rectangle((0, 666, 387, 687), fill="#a74032")
        lettering(im, "神奈川中央交通", (39, 702, 311, 31), 28, "#484236", 5)
        for col in range(2):
            type_marks(d, (45+col*157, 752, 143, 102), 8, rng, "#82785e")
        type_marks(d, (98, 883, 188, 31), 3, rng, "#726952")
    else:
        lettering(im, "神奈川中央交通", (55, 690, 278, 30), 22, "#565950", 4)
    return im


def details_art():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (256, 256), "#c3c3b9")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 126, 251), fill="#edece5")
    d.rectangle((5, 7, 121, 243), outline="#938f82", width=2)
    for r in range(14):
        y = 20+r*15
        d.line((10, y, 116, y), fill="#a7b0ac")
        type_marks(d, (16, y+4, 93, 6), 1, random.Random(r), "#77857f")
    for x in [21, 47, 72, 92]:
        d.line((x, 17, x, 227), fill="#b9a7a2")
    d.rectangle((135, 2, 189, 251), fill="#ce7b5e", outline="#ece2d0", width=3)
    for i, c in enumerate("ポイント"):
        lettering(im, c, (140, 17+i*57, 45, 47), 41, "#f2e6c8", 5)
    # 側板の帯の境と、表裏のチャンネルを留める一対の小ねじ。
    d.rectangle((197, 0, 255, 255), fill="#c8c8c0")
    for x in [202, 249]:
        d.line((x, 0, x, 255), fill="#a3a49b", width=2)
    for y in [7, 139]:
        d.line((197, y, 255, y), fill="#8e908a", width=2)
        for x in [209, 242]:
            d.ellipse((x-2, y+4, x+2, y+8), fill="#73766e")
    d.rectangle((197,156,255,255), fill="#a9aaa1")
    for x in (201,246):
        d.line((x,156,x,255),fill="#868983",width=2)
    d.rectangle((197,209,255,213),fill="#647b65")
    return im


def draw_art():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    atlas = Image.new("RGB", (1024, 1024))
    for i, im in enumerate([head_art(i) for i in range(13)]+[timetable(False), timetable(True), details_art()]):
        if i<15:
            # 印刷板の端の日焼けと細かい地色のむら。文字の輪郭は維持する。
            arr=np.asarray(im,dtype=float)
            h,w=arr.shape[:2]
            y,x=np.mgrid[:h,:w]
            patina=np.random.default_rng(200+i).normal(0,1.25,(h,w))
            patina += 1.6*np.sin(x/51+y/83)-8*np.exp(-np.minimum(x,w-1-x)/7)
            im=Image.fromarray(np.uint8(np.clip(arr+patina[:,:,None],0,255)))
        tile = im.resize((248, 248), Image.Resampling.LANCZOS)
        # 4 px の余白には縁を延ばし、縮小時の隣の停留所の色漏れを抑える。
        padded = np.pad(np.asarray(tile), ((4,4),(4,4),(0,0)), mode="edge")
        atlas.paste(Image.fromarray(padded), (i%4*256, i//4*256))
    atlas.save(ASSET/ATLAS)
    rng = np.random.default_rng(46)
    def noise(n):
        low = Image.fromarray(rng.integers(0, 255, (n,n), dtype=np.uint8))
        return (np.asarray(low.resize((256,256), Image.Resampling.BICUBIC), dtype=float)-128)/64
    tone = noise(5)*3 + noise(16)*3 + noise(45)*3 + rng.normal(0, 6, (256,256))
    stone = Image.fromarray(np.uint8(np.clip(np.array([148,147,143])+tone[:,:,None], 0, 255)))
    d = ImageDraw.Draw(stone)
    for _ in range(4400):
        x,y = rng.integers(0,256,2)
        radius = rng.choice([1,1,1,2,2,3])
        color = int(np.clip(stone.getpixel((x,y))[0]+rng.integers(-16,17), 0, 252))
        d.ellipse((x,y,x+radius,y+rng.choice([1,1,2,3])), fill=(color+3,color+2,color-2))
    stone.filter(ImageFilter.GaussianBlur(.22)).save(ASSET/STONE)


def uv(tile, s, t):
    """s は左から、t は上から。PNG と Blender の原点差をここだけで扱う。"""
    return ((tile%4*256+4+s*248)/1024, 1-(tile//4*256+4+t*248)/1024)


def material(name, color, roughness, metal=0, texture=None):
    import bpy
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = roughness
    if texture:
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(ASSET/texture), check_existing=True)
        node.image.filepath = "//"+texture
        m.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
        if texture == STONE:
            bump = m.node_tree.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = .22
            bump.inputs["Distance"].default_value = .004
            m.node_tree.links.new(node.outputs["Color"], bump.inputs["Height"])
            m.node_tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def mesh_object(name, verts, faces, mats, indices, uvs, group):
    import bpy
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    group.objects.link(obj)
    for mat in mats:
        mesh.materials.append(mat)
    layer = mesh.uv_layers.new(name="UVMap")
    for poly, index, coords in zip(mesh.polygons, indices, uvs, strict=True):
        poly.material_index = index
        if coords:
            for loop, point in zip(poly.loop_indices, coords, strict=True):
                layer.data[loop].uv = point
    return obj


def build_body(group, print_mat, silver):
    # (高さ, 外半幅, 面板半幅)。円頭を同心円とし、くびれでは縁を滑らかに絞る。
    rows = [(z,w,iw,z) for z,w,iw in [
        (.435,.035,.023), (PRINT_END,.043,.031), (.861,.061,.048),
        (.935,.115,.101), (1.005,.168,.152), (1.062,.194,.180), (1.12,.204,.194),
        (WHITE_BASE,.204,.194), (HEAD_BASE,.204,.194), (2.14,.204,.194), (2.245,.204,.194)]]
    for i in range(1,8):
        a = i*math.pi/14
        rows.append((2.245+.215*math.sin(a), .204*math.cos(a),
                     .194*math.cos(a), 2.245+.207*math.sin(a)))
    verts, faces, indices, uvs = [], [], [], []
    def addface(v, material_index, coords=None):
        faces.append(v)
        indices.append(material_index)
        uvs.append(coords)
    def rings(depth, inset):
        result = []
        for z,w,iw,iz in rows:
            radius, height = (iw,iz) if inset else (w,z)
            pair = []
            for x in ([-radius,radius] if radius > .00001 else [0]):
                pair.append(len(verts))
                verts.append((x,depth,height))
            result.append(pair)
        return result
    def perimeter(r):
        return [row[0] for row in reversed(r)] + [row[-1] for row in r[:-1]]
    outs = []
    for reverse, sign in enumerate([-1,1]):
        outer = perimeter(rings(sign*.043, False))
        inside = rings(sign*FACE_DEPTH, True)
        inner = perimeter(inside)
        outs.append(outer)
        for i in range(len(outer)):
            j=(i+1)%len(outer)
            face=[outer[i],outer[j],inner[j],inner[i]]
            addface(face[::-1] if reverse else face, 1)
        for row, (lo, hi) in enumerate(zip(inside,inside[1:])):
            face = lo + hi[::-1]
            if reverse:
                face.reverse()
            z = rows[row][0]
            if z < PRINT_END-.0001:
                addface(face,0,[uv(15,(226+verts[k][0]*(-1 if reverse else 1)*600)/256,
                                        (157+(PRINT_END-verts[k][2])/(PRINT_END-.435)*97)/256) for k in face])
                continue
            head = z>=HEAD_BASE-.0001
            tile = 6 if head else 13+reverse
            ztop, zbottom = ((2.452, HEAD_BASE) if head else (HEAD_BASE, PRINT_END))
            coords = [uv(tile, .5 + verts[k][0]*(-1 if reverse else 1)/FACE_WIDTH,
                         (ztop-verts[k][2])/(ztop-zbottom)) for k in face]
            addface(face,0,coords)
    for i in range(len(outs[0])):
        j=(i+1)%len(outs[0])
        face=[outs[0][j],outs[0][i],outs[1][i],outs[1][j]]
        z1,z2=verts[face[0]][2],verts[face[1]][2]
        if max(z1,z2)<=PRINT_END+.0001 and abs(z1-z2)>.01:
            coords=[uv(15,(200 if verts[k][1]<0 else 252)/256,
                       (157+(PRINT_END-verts[k][2])/(PRINT_END-.435)*97)/256) for k in face]
            addface(face,0,coords)
        elif abs(z2-z1)>.24 and abs(verts[face[0]][0])>.19:
            coords=[uv(15,(199 if verts[k][1]<0 else 253)/256,
                       3/256 if verts[k][2]>min(z1,z2)+.0001 else 150/256) for k in face]
            addface(face,0,coords)
        else:
            addface(face,1)
    body = mesh_object(FACE_NAME,verts,faces,[print_mat,silver],indices,uvs,group)
    # 周囲の細帯だけ円弧に沿って滑らかにする。表示面と縁の稜線を立てる。
    outside = set(outs[0]+outs[1])
    for edge in body.data.edges:
        a,b = (verts[v] for v in edge.vertices)
        if a[1] == b[1] and all(v in outside for v in edge.vertices):
            edge.use_edge_sharp=True
    for poly in body.data.polygons:
        if all(v in outside for v in poly.vertices) and poly.center.z>2.24:
            poly.use_smooth=True
    return body


def build_base(group, stone):
    # 角の欠けた四角い裾、途中の稜線、傾いた肩。小蓑毛の見える二側面を基準とする。
    outline=[(-.258,-.178),(-.213,-.228),(-.083,-.241),(.209,-.216),
             (.257,-.168),(.232,.198),(.165,.227),(-.151,.228),
             (-.225,.197),(-.251,.133)]
    rng=random.Random(312)
    verts,faces,uvs=[],[],[]
    n=len(outline)
    for level,(factor,z) in enumerate([(.97,0),(1,.048),(.97,.135),(.48,.421),(.42,.458)]):
        for x,y in outline:
            jitter = 0 if level==0 else rng.uniform(-.005,.005) if level>=3 else rng.uniform(-.013,.013)
            # 割れた裾では接地線が一部だけ欠け、斜面は片側が先に折れる。
            toe = .033 if level==0 and x==-.083 else 0
            shoulder = .045*math.sin(11*x+5*y) if level==2 else 0
            verts.append((factor*x+rng.uniform(-.008,.008), factor*y+rng.uniform(-.008,.008), z+jitter+toe+shoulder))
    faces.append(list(reversed(range(n))))
    uvs.append([(verts[k][0]*2,verts[k][1]*2) for k in faces[-1]])
    for level in range(4):
        for i in range(n):
            j=(i+1)%n
            a,b=level*n+i,level*n+j
            face=[a,b,b+n,a+n]
            faces.append(face)
            # 周囲の弧長を引き継ぎ、隣り合うコンクリートの面の粒をつなぐ。
            start=sum(math.dist(outline[k],outline[(k+1)%n]) for k in range(i))
            end=start+math.dist(outline[i],outline[j])
            uvs.append([(u*2.4,verts[k][2]*2.4) for u,k in zip((start,end,end,start),face)])
    faces.append(list(range(4*n,5*n)))
    uvs.append([(verts[k][0]*2,verts[k][1]*2) for k in faces[-1]])
    return mesh_object("コンクリート台",verts,faces,[stone],[0]*len(faces),uvs,group)


def build_notices(group, print_mat, metal):
    # 案内札は一枚。頭の折り返しから背後へ白い帯を垂らす。
    # 紙の表裏を同じ図柄にしないよう、裏は無地の薄い灰色に割り当てる。
    paper_back=material("案内札の裏",(.58,.60,.56),.76)
    verts=[]
    faces=[]
    uvs=[]
    front=[(-.103,-.143,.504),(.103,-.143,.504),(.103,-.025,.784),(-.103,-.025,.784)]
    for offset in [0,.0015]:
        verts.extend((x,y+offset,z) for x,y,z in front)
    faces.extend([[0,1,2,3],[7,6,5,4]])
    uvs.extend([[uv(15,s/256,t/256) for s,t in [(2,249),(125,249),(125,1),(2,1)]],None])
    for side in [-1,1]:
        first=len(verts)
        for y,z in [(-.025,.784),(.024,.792),(.080,.745),(.115,.656),(.132,.490)]:
            center=side*.095
            verts.extend([(center-.007,y,z),(center+.007,y,z)])
        for k in range(first,first+8,2):
            faces.append([k,k+1,k+3,k+2])
            uvs.append(None)
    mesh_object("首掛けの案内札",verts,faces,[print_mat,paper_back,metal],[0,1]+[2]*8,uvs,group)
    verts,faces,uvs=[],[],[]
    for sign in [-1,1]:
        face=[]
        for y,z in [(-.042,1.91),(.042,1.91),(.042,2.24),(-.042,2.24)]:
            face.append(len(verts))
            verts.append((.206*sign,y*sign,z))
        faces.append(face)
        uvs.append([uv(15,s/256,t/256) for s,t in [(136,249),(188,249),(188,2),(136,2)]])
    mesh_object("側面ポイント表示",verts,faces,[print_mat],[0,0],uvs,group)


def set_stop(name):
    """既存の面板 UV を指定停留所の絶対区画に移す。連続切替でずれを累積させない。"""
    import bpy
    body=bpy.data.objects[FACE_NAME]
    mesh=body.data
    layer=mesh.uv_layers.active.data
    for p in mesh.polygons:
        if p.material_index or abs(p.normal.y)<.99 or p.center.z<HEAD_BASE:
            continue
        for loop in p.loop_indices:
            v=mesh.vertices[mesh.loops[loop].vertex_index].co
            s=.5+v.x*(1 if p.normal.y<0 else -1)/FACE_WIDTH
            tile=NAMES.index(name)
            # 裏面の案内は小蓑毛の写真で読める行先の並び。名前と次停留所は個別区画。
            if p.normal.y>0 and p.center.z<2.14 and name in {"落合入口","小蓑毛","才戸入口"}:
                tile=NAMES.index("中丸橋")
            layer[loop].uv=uv(tile, s, (2.452-v.z)/(2.452-HEAD_BASE))
    body["停留所名"]=name
    paper=bpy.data.objects["首掛けの案内札"]
    paper.rotation_euler.z=math.radians(-30 if name=="落合入口" else 29)
    plaque=bpy.data.objects["側面ポイント表示"]
    plaque.hide_render=plaque.hide_viewport=name not in ORANGE_STOPS


def build(name):
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.unit_settings.system="METRIC"
    group=bpy.data.collections.new("白百合型バス停")
    scene.collection.children.link(group)
    panel=material("自作面板・掲示（非発光）",(.75,.71,.55),.53,texture=ATLAS)
    metal=material("巻縁・銀色金属",(.61,.63,.62),.37,.48)
    stone=material("台座・露出骨材",(.24,.23,.20),.93,texture=STONE)
    body=build_body(group,panel,metal)
    build_base(group,stone)
    build_notices(group,panel,metal)
    set_stop(name)
    for img in bpy.data.images:
        if img.source=="FILE":
            # 未保存シーンの // はプロジェクトのパスを指さないので、絶対パスで格納してから相対化。
            filename=Path(img.filepath).name
            img.filepath=str(ASSET/filename)
            img.pack()
            img.filepath="//"+filename
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                space=area.spaces.active
                space.shading.color_type="TEXTURE"
                space.overlay.show_overlays=False
                space.region_3d.view_distance=4.9
                space.region_3d.view_location=(0,0,1.23)
                space.region_3d.view_rotation=Vector((-.34,1,-.09)).to_track_quat('-Z','Y')
    bpy.context.view_layer.objects.active=body
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/"s1_bus_stop.blend"), relative_remap=False)


# 写真上の頭頂と足側の対応点。各対は同じ縮尺で切り出す。
# 中丸橋の2本は首（地上 .76 m）、ほかは台座の接地中心が下側の対応点。
VIEWS = [
    dict(key="bridge", stop="中丸橋", photo="bus13_n", bounds=(191,211,695,915),
         yaw=57, pitch=7, anchors=[((400,244),(422,980),.76),((508,264),(522,914),.76)]),
    dict(key="front", stop="落合入口", photo="bus02_n", bounds=(944,452,1195,803),
         yaw=17, pitch=8, anchors=[((1061,480),(1049,777),0)]),
    dict(key="rear", stop="小蓑毛", photo="bus16_f", bounds=(553,400,875,850),
         yaw=156, pitch=8, anchors=[((713,424),(720,813),0)]),
    dict(key="foot", stop="小蓑毛", photo="bus16_f", bounds=(650,654,783,840),
         yaw=156, pitch=15, anchors=[((713,424),(720,813),0)]),
]


def make_renders(directory):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    scene=bpy.context.scene
    scene.render.engine="CYCLES"
    scene.cycles.samples=10
    scene.cycles.use_denoising=True
    scene.view_settings.view_transform="Standard"
    scene.render.film_transparent=True
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGBA"
    scene.render.resolution_x=450
    scene.render.resolution_y=1450
    scene.render.resolution_percentage=100
    world=bpy.data.worlds.new("撮影用天空")
    scene.world=world
    world.use_nodes=True
    world.node_tree.nodes.get("Background").inputs[0].default_value=(.79,.84,.90,1)
    world.node_tree.nodes.get("Background").inputs[1].default_value=.39
    def area_light(name,position,power,size):
        data=bpy.data.lights.new(name,"AREA")
        data.energy=power
        data.shape="DISK"
        data.size=size
        obj=bpy.data.objects.new(name,data)
        scene.collection.objects.link(obj)
        obj.location=position
        obj.rotation_euler=(Vector((0,0,1.2))-obj.location).to_track_quat('-Z','Y').to_euler()
        return obj
    key_light=area_light("撮影用主光",(2,-3,5),205,2)
    area_light("輪郭光",(-2,3,5),65,3)
    camera=bpy.data.objects.new("照合用レンズ",bpy.data.cameras.new("照合"))
    scene.collection.objects.link(camera)
    scene.camera=camera
    camera.data.type="ORTHO"
    camera.data.ortho_scale=2.66
    projections={}
    for item in VIEWS:
        set_stop(item["stop"])
        yaw,pitch=map(math.radians,(item["yaw"],item["pitch"]))
        direction=Vector((math.sin(yaw)*math.cos(pitch),-math.cos(yaw)*math.cos(pitch),math.sin(pitch)))
        center=Vector((0,0,1.23))
        camera.location=center+6*direction
        camera.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
        key_light.location=(-2,-3 if item["yaw"]<90 else 2,5)
        key_light.rotation_euler=(center-key_light.location).to_track_quat('-Z','Y').to_euler()
        bpy.context.view_layer.update()
        def project(z):
            co=world_to_camera_view(scene,camera,Vector((0,0,z)))
            return (co.x*scene.render.resolution_x,(1-co.y)*scene.render.resolution_y)
        projections[item["key"]]=[project(H),project(item["anchors"][0][2])]
        scene.render.filepath=str(directory/(item["key"]+".png"))
        bpy.ops.render.render(write_still=True)
    (directory/"projection.json").write_text(json.dumps(projections))


def compose(directory):
    from PIL import Image, ImageDraw, ImageFilter
    D=Image.Resampling
    projections=json.loads((directory/"projection.json").read_text())
    canvas=Image.new("RGB",(1680,1480),"#f2f0e9")
    draw=ImageDraw.Draw(canvas)
    ink="#202f2e"
    draw.rectangle((40,34,46,115),fill="#a65c3d")
    draw.text((65,28),"神奈川中央交通の白百合型標柱",font=font(46),fill=ink)
    draw.text((67,91),"S1  名古木 → 蓑毛   ／   ストリートビューと単体モデルの形状照合",font=font(20,4),fill="#4e605c")
    draw.text((1628,53),"ヤビツ峠   /   B01",anchor="ra",font=font(22,5),fill=ink)
    labels=[("中丸橋","右斜めから見た丸頭と側板"),("落合入口","正面寄りの全形"),
            ("小蓑毛","裏側の時刻表と白い下段"),("小蓑毛","首掛けの案内札と台座")]
    w,h=378,528
    for i,view in enumerate(VIEWS):
        x=44+(i%2)*814
        y=144+(i//2)*633
        foot=view["key"]=="foot"
        draw.line((x,y,x+780,y),fill="#b8c0b8",width=2)
        draw.text((x,y+12),labels[i][0],font=font(28),fill=ink)
        draw.text((x+780,y+19),labels[i][1],anchor="ra",font=font(19,4),fill="#445954")
        a,b,c,e=view["bounds"]
        if foot:
            # 足元だけの組は両方を同じ密度で中央に置く。
            scale=w/(c-a)
            fh=round((e-b)*scale)
            offset=(h-fh)//2
        else:
            fh=h
            scale=h/(e-b)
            offset=0
        dim=(w,fh)
        field=Image.open(COMPARE/"sv"/(view["photo"]+".png")).crop((a,b,c,e)).resize(dim,D.LANCZOS)
        paper=Image.new("RGBA",dim,"#e2e3dc")
        dr=ImageDraw.Draw(paper)
        for r in range(fh):
            mix=r/fh
            dr.line((0,r,w,r), fill=(int(231-14*mix),int(232-12*mix),int(226-12*mix),255))
        # カメラから投影した二点と写真の二点から相似変換を求める。縦横独立の引き伸ばしはしない。
        obj=Image.open(directory/(view["key"]+".png")).convert("RGBA")
        p,q=[complex(*xy) for xy in projections[view["key"]]]
        for top,low,z in reversed(view["anchors"]):
            u,v=[complex((pt[0]-a)*scale,(pt[1]-b)*scale) for pt in (top,low)]
            factor=(v-u)/(q-p)
            origin=u-factor*p
            inv=1/factor
            trans=-origin*inv
            art=obj.transform(dim,Image.Transform.AFFINE,
                              (inv.real,-inv.imag,trans.real,inv.imag,inv.real,trans.imag),D.BICUBIC)
            if z==0:
                sh=Image.new("RGBA",dim)
                sd=ImageDraw.Draw(sh)
                hw=abs(factor)*116
                sd.ellipse((v.real-hw,v.imag-hw*.13,v.real+hw,v.imag+hw*.25),fill=(40,43,38,53))
                paper.alpha_composite(sh.filter(ImageFilter.GaussianBlur(max(1,hw*.09))))
            paper.alpha_composite(art)
        for j,(pic,label) in enumerate([(field,"現地写真"),(paper,"Blender モデル")]):
            xx=x+j*402
            yy=y+60
            draw.rectangle((xx,yy,xx+w-1,yy+h-1),fill="#dedfd9")
            canvas.paste(pic.convert("RGB"),(xx,yy+offset))
            draw.text((xx,yy+h+9),label,font=font(17,5),fill=ink)
        draw.text((x+w,y+60+h+9),"© Google",anchor="ra",font=font(15,4),fill="#52615a")
    draw.line((44,1428,1636,1428),fill="#b8c0b8",width=2)
    draw.text((44,1440),"写真　Google ストリートビュー（秦野市・2025年7月）　　｜　　面板・掲示・コンクリートの絵は自作",font=font(17,4),fill="#52615a")
    canvas.save(COMPARE/"busstop_compare.jpg",quality=94,subsampling=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stop",choices=NAMES,default="中丸橋")
    parser.add_argument("--draw-art",action="store_true")
    parser.add_argument("--compare",action="store_true")
    parser.add_argument("--compose",type=Path,metavar="RENDER_DIR")
    if "--" in sys.argv:
        arguments=sys.argv[sys.argv.index("--")+1:]
    elif Path(sys.argv[0]).name.lower().startswith("blender"):
        arguments=[]
    else:
        arguments=sys.argv[1:]
    args=parser.parse_args(arguments)
    if args.draw_art:
        draw_art()
    elif args.compose:
        compose(args.compose)
    elif args.compare:
        # 読み戻した blend からのみ描画。撮影機材・写真を制作元へ保存しない。
        import bpy
        if Path(bpy.data.filepath).resolve()!=ASSET/"s1_bus_stop.blend":
            raise ValueError("比較には保存済みの s1_bus_stop.blend を開いてください")
        with tempfile.TemporaryDirectory(dir=ASSET) as tmp:
            make_renders(Path(tmp))
            subprocess.run([str(ROOT/".venv/bin/python"),str(SCRIPT),"--compose",tmp],check=True)
    else:
        if not all((ASSET/name).is_file() for name in [ATLAS,STONE]):
            subprocess.run([str(ROOT/".venv/bin/python"),str(SCRIPT),"--draw-art"],check=True)
        build(args.stop)


if __name__=="__main__":
    main()
