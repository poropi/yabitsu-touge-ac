"""名古木・県道70号側の事務所。プロジェクトのルートから Blender -b で実行。
--render を付けると、保存の後、比較用カメラから作業フォルダへ描画する。
寸法はメートル。原点は県道側の北西角、Xは南、Yは東の敷地奥。
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/nagoki_start_office'
REF = ROOT / 'export/compare/nagoki/start/obj01_office'
WORK = REF / 'work'
SCENE = bpy.context.scene


def collection(name, parent):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c


def mesh(name, verts, faces, material, coll, uv=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.materials.append(material)
    data.update()
    obj = bpy.data.objects.new(name, data)
    coll.objects.link(obj)
    if uv is not None:
        layer = data.uv_layers.new()
        for loop in data.loops:
            layer.data[loop.index].uv = uv[loop.vertex_index]
    return obj


def shell(name, bottom, top, material, coll):
    n = len(bottom)
    faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))]
    faces += [(i, (i+1)%n, (i+1)%n+n, i+n) for i in range(n)]
    return mesh(name, list(bottom)+list(top), faces, material, coll)


def box(name, center, dims, material, coll, angle=0):
    x, y, z = dims
    base = [(-x/2,-y/2), (x/2,-y/2), (x/2,y/2), (-x/2,y/2)]
    def corners(h):
        return [(center[0]+a*math.cos(angle)-b*math.sin(angle),
                 center[1]+a*math.sin(angle)+b*math.cos(angle), center[2]+h) for a,b in base]
    return shell(name, corners(-z/2), corners(z/2), material, coll)


def rod(name, a, b, radius, material, coll, segments=8):
    a,b = Vector(a),Vector(b)
    axis=(b-a).normalized()
    u=axis.cross(Vector((1,0,0)) if abs(axis.x)<.8 else Vector((0,1,0))).normalized()
    v=axis.cross(u)
    ring=[radius*(u*math.cos(2*math.pi*i/segments)+v*math.sin(2*math.pi*i/segments))
          for i in range(segments)]
    return shell(name,[a+r for r in ring],[b+r for r in ring],material,coll)


def material(name, rgb, rough=.55, metal=0):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*rgb,1)
    mat.use_nodes=True
    s=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    s.inputs['Base Color'].default_value=(*rgb,1)
    s.inputs['Metallic'].default_value=metal
    s.inputs['Roughness'].default_value=rough
    return mat


def shader(mat):
    nodes=mat.node_tree.nodes
    return nodes,mat.node_tree.links.new,next(n for n in nodes if n.type=='BSDF_PRINCIPLED')


def ribbed(name, rgb, axis, pitch, depth):
    mat=material(name,rgb,.55,.12)
    n,link,s=shader(mat)
    co=n.new('ShaderNodeTexCoord')
    separate=n.new('ShaderNodeSeparateXYZ')
    link(co.outputs['Object'],separate.inputs[0])
    freq=n.new('ShaderNodeMath'); freq.operation='MULTIPLY'
    link(separate.outputs[axis],freq.inputs[0]); freq.inputs[1].default_value=1/pitch
    frac=n.new('ShaderNodeMath'); frac.operation='FRACT'; link(freq.outputs[0],frac.inputs[0])
    ramp=n.new('ShaderNodeValToRGB'); ramp.color_ramp.interpolation='LINEAR'
    r=ramp.color_ramp; r.elements[0].color=(.82,.82,.82,1)
    r.elements[1].color=(.82,.82,.82,1)
    for pos,value in ((.08,.70),(.17,1),(.87,1),(.94,.82)):
        el=r.elements.new(pos); el.color=(value,value,value,1)
    link(frac.outputs[0],ramp.inputs[0])
    mix=n.new('ShaderNodeMixRGB'); mix.blend_type='MULTIPLY'
    mix.inputs[0].default_value=1; mix.inputs[1].default_value=(*rgb,1)
    link(ramp.outputs[0],mix.inputs[2]); link(mix.outputs[0],s.inputs['Base Color'])
    bump=n.new('ShaderNodeBump'); bump.inputs['Strength'].default_value=.38
    bump.inputs['Distance'].default_value=depth
    link(ramp.outputs[0],bump.inputs['Height']); link(bump.outputs[0],s.inputs['Normal'])
    return mat


def image_mat(filename):
    img=bpy.data.images.load(str(ASSET/'artwork'/filename),check_existing=True)
    mat=material(filename,(.8,.8,.8),.72)
    n,link,s=shader(mat)
    tex=n.new('ShaderNodeTexImage'); tex.image=img; tex.extension='EXTEND'
    link(tex.outputs['Color'],s.inputs['Base Color'])
    img.pack()
    return mat


def glazing_print(filename):
    # 制作元で描いた、開口越しの室内と風景の映り込み。
    mat=image_mat(filename)
    _,_,bsdf=shader(mat)
    bsdf.inputs['Roughness'].default_value=.34
    bsdf.inputs['Specular IOR Level'].default_value=.24
    return mat


def window_glass():
    mat=material('ガラス・空の色と低い位置の映り込み',(.17,.24,.29),.22,.18)
    n,link,s=shader(mat)
    co=n.new('ShaderNodeTexCoord')
    sep=n.new('ShaderNodeSeparateXYZ'); link(co.outputs['Object'],sep.inputs[0])
    noise=n.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value=1.25
    noise.inputs['Detail'].default_value=3; link(co.outputs['Object'],noise.inputs[0])
    add=n.new('ShaderNodeMath'); add.operation='MULTIPLY_ADD'
    link(noise.outputs['Fac'],add.inputs[0]); add.inputs[1].default_value=1.4
    link(sep.outputs['Z'],add.inputs[2])
    norm=n.new('ShaderNodeMath'); norm.operation='MULTIPLY'; norm.inputs[1].default_value=.14
    link(add.outputs[0],norm.inputs[0])
    ramp=n.new('ShaderNodeValToRGB'); r=ramp.color_ramp
    r.elements[0].color=(.037,.063,.058,1); r.elements[1].color=(.23,.32,.39,1)
    for pos,col in ((.30,(.075,.105,.106,1)),(.48,(.14,.19,.21,1)),(.70,(.10,.16,.20,1))):
        r.elements.new(pos).color=col
    link(norm.outputs[0],ramp.inputs[0]); link(ramp.outputs[0],s.inputs['Base Color'])
    return mat


def setup():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    global MODEL, BODY, OPENINGS, ROOF, SIGN, FLAGS, FENCE, STUDIO
    MODEL=collection('01 事務所と敷地付属物',SCENE.collection)
    BODY=collection('外壁と基礎',MODEL); OPENINGS=collection('窓・玄関・庇',MODEL)
    ROOF=collection('屋根',MODEL); SIGN=collection('角の看板',MODEL)
    FLAGS=collection('のぼり',MODEL); FENCE=collection('道路境界の柵・縁',MODEL)
    STUDIO=collection('90 確認用カメラ・照明',SCENE.collection)
    global WHITE, AL, TRIM, RUBBER, CONCRETE, GLASS, FROST, METAL_X, METAL_Y, ROOFING
    WHITE=material('白い焼付け塗装',(.80,.81,.79),.47,.12)
    AL=material('窓枠・淡いステン色',(.42,.42,.385),.36,.42)
    TRIM=material('折り返しと水切り',(.61,.64,.62),.48,.22)
    RUBBER=material('ガラスの押し縁・目地',(.075,.079,.068),.66)
    CONCRETE=material('基礎コンクリート',(.35,.36,.33),.84)
    GLASS=window_glass()
    FROST=material('下階の淡いブラインド',(.36,.43,.45),.44,.1)
    METAL_X=ribbed('白い角波・県道と背面',(.79,.81,.80),'X',.087,.009)
    METAL_Y=ribbed('白い角波・側面',(.77,.79,.78),'Y',.087,.009)
    ROOFING=ribbed('青灰色の金属屋根',(.085,.138,.22),'Y',.35,.025)
    SCENE.unit_settings.system='METRIC'
    SCENE.unit_settings.scale_length=1

# 透かしのある壁を、表裏と開口の見込みを持つ一枚の板として作る。
def perforated_wall(name, mapping, height, left, right, holes, thickness, mat):
    zs=sorted({0.,height,*[z for a,b,lo,hi in holes for z in (lo,hi)]})
    stations=sorted({a for a,b,lo,hi in holes}|{b for a,b,lo,hi in holes})
    verts=[]; ids={}; faces=[]; boundaries={}
    def index(p):
        if p not in ids:
            ids[p]=len(verts); verts.append(mapping(*p))
        return ids[p]
    for zl,zh in zip(zs,zs[1:]):
        low=[left(zl),*stations,right(zl)]; high=[left(zh),*stations,right(zh)]
        for k in range(len(low)-1):
            u=(low[k]+low[k+1]+high[k]+high[k+1])/4
            if any(a<u<b and lo<(zh+zl)/2<hi for a,b,lo,hi in holes):
                continue
            outline=[(low[k],zl),(low[k+1],zl),(high[k+1],zh),(high[k],zh)]
            faces.append([index((u,z,0)) for u,z in outline])
            faces.append([index((u,z,thickness)) for u,z in reversed(outline)])
            for i,p in enumerate(outline):
                q=outline[(i+1)%4]; key=tuple(sorted((p,q)))
                if key in boundaries:
                    del boundaries[key]
                else:
                    boundaries[key]=(p,q)
    for p,q in boundaries.values():
        faces.append([index((*p,0)),index((*p,thickness)),index((*q,thickness)),index((*q,0))])
    result=mesh(name,verts,faces,mat,BODY)
    result.data.materials.append(TRIM)
    for side in list(result.data.polygons)[len(faces)-len(boundaries):]:
        side.material_index=1
    return result


def fenestration(name, mapping, lo, hi, bottom, top, cols, transom, blind=False, door=False, print_name=None):
    # mapping(u,z,d) の d は外から内。外側の押縁と奥に入ったガラスを分ける。
    def slab(label,u1,u2,z1,z2,d1,d2,mat):
        face=[mapping(u1,z1,d1),mapping(u2,z1,d1),mapping(u2,z2,d1),mapping(u1,z2,d1)]
        back=[mapping(u1,z1,d2),mapping(u2,z1,d2),mapping(u2,z2,d2),mapping(u1,z2,d2)]
        return shell(name+label,face,back,mat,OPENINGS)
    slab(' 奥のガラス',lo,hi,bottom,top,.092,.115,FROST if blind else GLASS)
    if print_name:
        pane=lambda u,z,d:mapping(u,z,.089+d)
        panel(name+' ガラス越し',pane,lo,hi,bottom,top,glazing_print(print_name),OPENINGS)
    # 押縁がガラスの外周に落とす影。
    for i in range(cols+1):
        u=lo+(hi-lo)*i/cols
        a=max(lo,u-.035); b=min(hi,u+.035)
        slab(' 縦枠',a,b,bottom,top,.025,.108,AL)
        if i<cols:
            slab(' ゴム',b,b+.013,bottom,top,.075,.09,RUBBER)
    for z in [bottom,top]+([transom] if transom else []):
        slab(' 横枠',lo,hi,max(bottom,z-.035),min(top,z+.035),.022,.108,AL)
    slab(' 白い水切り',lo-.018,hi+.018,bottom-.027,bottom+.012,-.022,.105,TRIM)
    if blind:
        # ほぼ閉じた淡いブラインド。目立つ下の数本のみ立体化する。
        for i in range(3):
            z=bottom+.14+i*.055
            slab(' ブラインド裾',lo+.05,hi-.05,z,z+.013,.081,.088,AL)
    if door:
        for u in ((lo+hi)/2-.105,(lo+hi)/2+.105):
            rod('玄関 引き手',mapping(u,1.00,-.033),mapping(u,1.50,-.033),.014,AL,OPENINGS)


def front_lights():
    lamp=material('灯具の乳白カバー',(.94,.93,.83),.34)
    for x in (2.15,2.74,5.33,7.97):
        rod('壁灯 金具',(x,0,6.52),(x,-.14,6.57),.035,TRIM,OPENINGS)
        rod('壁灯 本体',(x,-.13,6.54),(x,-.17,6.64),.053,WHITE,OPENINGS)
        rod('壁灯 乳白部',(x,-.17,6.63),(x,-.174,6.654),.046,lamp,OPENINGS)


def office():
    south=9.286; depth=13.577; mid=7.29; upper=7.77
    west=lambda u,z,d:(u,d,z)
    mainfront=lambda u,z,d:(9.62-d,u,z)
    # 見込みの内側に本体を置き、道路からの見返しでは白い袖壁を残す。
    core=box('事務所本体 高い棟',(south/2,mid/2,3.54),(south-.12,mid-.40,6.84),METAL_Y,BODY)
    core.data.materials.append(METAL_X)
    for face in core.data.polygons:
        if abs(face.normal.y)>.5: face.material_index=1
    # 国道側は窓面のさらに奥へ下げ、側面のガラスが本体に埋まらないようにする。
    for v in core.data.vertices:
        if v.co.x>south/2: v.co.x -= .27
    core.data.update()
    lower_core=box('事務所本体 低い棟',(south/2,(depth+mid)/2,2.22),(south-.46,depth-mid,4.25),METAL_X,BODY)
    box('基礎 高い棟',(south/2,mid/2,.065),(south-.05,mid-.08,.30),CONCRETE,BODY)
    box('基礎 低い棟',(4.80,(depth+mid)/2,.065),(9.66,depth-mid-.09,.30),CONCRETE,BODY)
    holes=[(x1,x2,z1,z2) for x1,x2 in ((1.69,3.97),(6.14,8.45))
           for z1,z2 in ((.68,2.96),(3.63,6.15))]
    edge=lambda z:south+1.51*z/upper
    perforated_wall('県道側 白い袖壁',west,upper,lambda z:0.06,edge,holes,.19,METAL_X)
    for i,(a,b,lo,hi) in enumerate(holes):
        fenestration('県道窓 '+str(i+1),west,a,b,lo,hi,3,hi-.56,blind=(i==2),print_name=f'glass_w{i+1}.png')
    for z in (3.39,6.52):
        box('県道外壁 横継ぎ',((edge(z)+.06)/2,-.004,z),(edge(z)-.06,.008,.014),TRIM,BODY)
    box('屋根 西の笠木',((edge(upper)+.06)/2,.095,upper),(edge(upper)-.06+.065,.27,.084),TRIM,ROOF)
    front_lights()
    # 国道側。玄関の上に四列の窓、東寄りに二列の縦長窓が上下に並ぶ。
    charcoal=ribbed('玄関まわりの炭灰色角波',(.115,.13,.135),'Y',.055,.007)
    high_end=7.77
    east_west=lambda u,z,d:(u,mid-d,z)
    eh=[(1.4,3.3,4.10,6.10),(5.6,7.3,4.10,6.10)]  # 低い翼の上から見える東壁の窓
    perforated_wall('東の白い袖壁',east_west,high_end,lambda z:0.06,
                    lambda z:south+1.50*z/high_end,eh,.18,METAL_X)
    for opening in eh:
        fenestration('東側 上階窓',east_west,*opening,2,5.56)
    box('屋根 中央の笠木',((south+1.50+.06)/2,mid-.088,high_end),(south+1.50,.26,.084),TRIM,ROOF)
    garage=[(1.22,4.45,.17,2.47),(1.29,4.40,3.70,6.13),(5.62,7.05,.61,2.95),(5.62,7.05,3.70,6.13)]
    perforated_wall('玄関 炭灰色の国道面',mainfront,7.16,lambda z:.19,lambda z:mid-.04,
                    garage,.17,charcoal)
    for i,(a,b,lo,hi) in enumerate(garage):
        fenestration('玄関' if i==0 else '国道窓 '+str(i),mainfront,a,b,lo,hi,
                     3 if i==0 else 4 if i==1 else 2, None if i==0 else hi-.53,
                     blind=i in (2,3),door=i==0,print_name=f'glass_s{i+1}.png')
    box('玄関 庇',(10.63,2.85,3.30),(2.07,3.37,.43),METAL_Y,OPENINGS)
    box('玄関 庇の水切り',(10.64,2.85,3.54),(2.10,3.44,.07),TRIM,OPENINGS)
    for y in (1.79,3.93):
        rod('玄関 丸柱',(11.05,y,.14),(11.05,y,3.10),.105,WHITE,OPENINGS,16)
        rod('玄関 柱の根巻',(11.05,y,.14),(11.05,y,.23),.13,TRIM,OPENINGS,16)
    box('玄関 一段の踏み面',(10.37,2.80,.083),(2.25,5.20,.166),CONCRETE,OPENINGS)
    # 西の高い棟の緩い屋根勾配。後部は航空写真に見える二つ目の青灰色の屋根。
    def deck(name,y1,y2,h1,h2):
        bottom=[(.12,y1,h1-.12),(9.66,y1,h1-.12),(9.66,y2,h2-.12),(.12,y2,h2-.12)]
        return shell(name,bottom,[(a,b,c+.12) for a,b,c in bottom],ROOFING,ROOF)
    deck('屋根 高い棟',.16,mid-.15,7.47,7.42)
    deck('屋根 低い棟',mid,depth,4.61,4.54)
    def sloped_strip(name,x,y1,y2,h1,h2,high,mat,coll):
        pts=[(x-.06,y1,h1-high),(x+.06,y1,h1-high),(x+.06,y2,h2-high),(x-.06,y2,h2-high)]
        return shell(name,pts,[(a,b,c+high) for a,b,c in pts],mat,coll)
    sloped_strip('屋根 玄関上の白い鼻隠し',9.68,.18,mid-.10,7.47,7.42,.48,METAL_Y,ROOF)
    sloped_strip('屋根 北側の見切り',.07,.18,mid-.12,7.47,7.42,.60,WHITE,ROOF)
    # 低い翼の国道面。2025年7月の黒い社名板、張り出した施工例の幕。
    wx=9.54
    box('玄関横 低い翼の正面',(wx,(mid+depth)/2,2.24),(.22,depth-mid,4.46),METAL_Y,BODY)
    # 低い棟の本体の正面を下屋の引っ込んだ壁に合わせる。
    for v in lower_core.data.vertices:
        if v.co.x>south/2: v.co.x=wx-.14
    lower_core.data.update()
    for y in (mid+1.45,depth-1.32):
        fenestration('低い翼 窓',lambda u,z,d:(wx+.12-d,u,z),y-.80,y+.80,.38,2.42,2,1.97,blind=True)
    facade=lambda y,z,d:(wx+.21-d,y,z)
    panel('玄関横の社名板',facade,mid+.05,depth-.03,3.02,4.43,image_mat('fascia.png'),OPENINGS)
    banner=lambda y,z,d:(wx+.23+.13*(2.73-z)-d,y,z)
    panel('玄関横の施工例幕',banner,mid+.11,depth-.08,.40,2.73,image_mat('front_awning.png'),OPENINGS)
    for y in (mid+.1,mid+(depth-mid)/2,depth-.08):
        rod('施工例幕の支え',banner(y,.23,0),banner(y,2.77,0),.024,AL,OPENINGS)
    sloped_strip('屋根 低い翼の白い水切り',wx+.11,mid,depth,4.70,4.65,.25,WHITE,ROOF)
    box('低い翼 東端の水切り',(4.83,depth,4.54),(9.70,.10,.16),TRIM,ROOF)
    box('低い翼 東端の外壁',(4.84,depth-.052,2.35),(9.64,.09,4.50),METAL_X,BODY)
    box('北側 高い棟の上端',(.12,mid/2,6.99),(.10,mid-.32,.86),METAL_Y,BODY)
    box('高い棟 北の立上がり',(.11,mid/2,7.44),(.12,mid-.30,.07),TRIM,ROOF)
    box('低い翼 北の立上がり',(.07,(mid+depth)/2,4.48),(.13,depth-mid,.26),TRIM,ROOF)
    # 東側の高い窓の外に見える室外機。
    box('東壁 室外機',(8.65,mid+.17,5.17),(.80,.38,.55),TRIM,BODY)
    for z in (4.99,5.07,5.15,5.23,5.31):
        box('室外機 横桟',(8.65,mid+.367,z),(.64,.018,.016),AL,BODY)


def panel(name, mapping, a,b,lo,hi,mat,coll):
    return mesh(name,[mapping(a,lo,0),mapping(b,lo,0),mapping(b,hi,0),mapping(a,hi,0)],
                [(0,1,2,3)],mat,coll,[(0,0),(1,0),(1,1),(0,1)])


def billboard():
    left=Vector((17.50,-14.70,0)); right=Vector((22.84,-13.22,0))
    u=(right-left).normalized(); v=Vector((-u.y,u.x,0))
    length=(right-left).length; angle=math.atan2(u.y,u.x)
    def loc(s,z,d=0):
        p=left+u*s+v*d; return (p.x,p.y,z)
    def block(name,s,z,d,w,h,t,mat):
        return box(name,loc(s,z,d),(w,t,h),mat,SIGN,angle)
    masonry=ribbed('看板台・割肌の縦筋',(.175,.177,.165),'X',.072,.025)
    # aの三つの外角を台上面へ投影する。道路境界は看板と平行ではなく角で折れる。
    corners=[(16.08,-14.28),(19.52,-15.70),(24.56,-12.08),
             (24.42,-10.98),(22.18,-12.27),(16.16,-13.43)]
    shell('角看板 割肌の台座',[(x,y,-1.02) for x,y in corners],
          [(x,y,-.45) for x,y in corners],masonry,SIGN)
    granite=material('台の縁の笠石',(.26,.27,.24),.83)
    shell('角看板 台座の上面',[(x,y,-.45) for x,y in corners],
          [(x,y,-.415) for x,y in corners],granite,SIGN)
    joint=material('目地モルタル',(.093,.098,.088),.86)
    for idx,p in enumerate(corners):
        q=corners[(idx+1)%len(corners)]
        v2=Vector((q[0]-p[0],q[1]-p[1]))
        a2=math.atan2(v2.y,v2.x)
        n2=Vector((v2.y,-v2.x)).normalized()*.005
        mid=Vector(p)+v2*.5+n2
        box('台座 水平目地',(*mid,-.726),(v2.length,.012,.013),joint,SIGN,a2)
        for row in range(2):
            count=round(v2.length/.43)
            for n in range(1,count):
                pt=Vector(p)+v2*((n-.5*row)/count)+n2
                box('台座 縦目地',(*pt,-.587-.276*row),(.011,.014,.251),joint,SIGN,a2)
    steel=material('看板脇の細枠・亜鉛と赤さび',(.31,.23,.16),.76,.18)
    start=Vector((22.84,-13.22,0));end=Vector((24.27,-12.08,0))
    for h,r in ((3.73,.032),(2.40,.010),(-.31,.029)):
        rod('角看板 脇の細枠',start+Vector((0,0,h)),end+Vector((0,0,h)),r,steel,SIGN)
    for p in (start+(end-start)*.57,end):
        rod('角看板 脇の縦材',p+Vector((0,0,-.40)),p+Vector((0,0,3.73)),.010,steel,SIGN)
    for s in (0,length):
        block('角看板 白い角支柱',s,1.68,0,.23,4.23,.27,WHITE)
    block('角看板 本板',length/2,2.24,0,length-.14,3.12,.17,TRIM)
    board=image_mat('board.png'); strip=image_mat('consultation.png')
    for side in (-1,1):
        # 両方向の通行に対して文字が正立する両面看板。
        def face(s,z,d):
            return loc(s if side==-1 else length-s,z,side*(.094+d))
        panel('角看板 原画',face,.12,length-.12,.69,3.79,board,SIGN)
        panel('角看板 比較相談会',face,.74,length-.73,-.06,.41,strip,SIGN)
    block('角看板 相談会帯の背板',length/2,.174,0,length-1.46,.474,.14,TRIM)
    for s in (.82,length/2,length-.80):
        block('角看板 帯の脚',s,-.20,0,.065,.48,.09,AL)
    for s in (.42,length/2,length-.42):
        rod('角看板 照明の腕',loc(s,3.66,-.12),loc(s,3.96,-.37),.024,AL,SIGN)
        rod('角看板 投光器',loc(s,3.99,-.37),loc(s,3.90,-.30),.072,WHITE,SIGN)


def fence():
    points=[Vector(p) for p in ((-.35,-5.14,.91),(2.19,-6.65,.70),
                                (4.78,-8.19,.48),(7.34,-9.71,.23))]
    # cでは4本目より南にも同じパネルの残りが見え、その先は駐車場の出入口。
    end=points[-1]+(points[-1]-points[-2])*.29
    points.append(end)
    for idx,(start,finish) in enumerate(zip(points,points[1:])):
        step=finish-start; span=step.xy.length
        perp=Vector((-step.y/span,step.x/span,0))
        low=[start+perp*.085,finish+perp*.085,finish-perp*.085,start-perp*.085]
        shell('境界の低い縁',[(p.x,p.y,p.z-.19) for p in low],[(p.x,p.y,p.z+.005) for p in low],CONCRETE,FENCE)
        for z,r in ((.10,.019),(1.05,.027)):
            rod('白柵 横桟',start+Vector((0,0,z)),finish+Vector((0,0,z)),r,WHITE,FENCE,10)
        count=round(span/.157)
        for i in range(1,count):
            p=start+step*i/count
            rod('白柵 縦格子',p+Vector((0,0,.11)),p+Vector((0,0,1.045)),.012,WHITE,FENCE)
    for p in points:
        rod('白柵 支柱',p,p+Vector((0,0,1.08)),.038,WHITE,FENCE,10)


def flying_flags():
    art=image_mat('flag.png')
    purple=image_mat('teardrop.png')
    settings=[(-.16,-5.06,.90,3.63,.57,-.52), (2.41,-6.77,.68,3.57,.55,-.61),
              (4.84,-8.17,.46,3.18,.62,-.39), (7.32,-9.70,.21,2.83,.57,-.52)]
    for index,(x,y,floor,top,width,sweep) in enumerate(settings):
        h=(1.58,1.66,1.59,1.80)[index]
        foot=[(-.35,-5.14),(2.19,-6.65),(4.78,-8.19),(7.34,-9.71)][index]
        def shaft(z):
            t=(z-floor)/(top+.10-floor)
            return (foot[0]+(x-foot[0])*t,foot[1]+(y-foot[1])*t,z)
        rod('のぼり 白い竿',shaft(floor+.015),shaft(top+.10),.018,TRIM,FLAGS,10)
        for height in (.34,.95):
            z=floor+height
            rod('のぼり 柵との固定金具',(foot[0]-.04,foot[1],z),shaft(z+.007),.019,WHITE,FLAGS)
        vx,vy=math.cos(sweep),math.sin(sweep)
        def cloth(s,t):
            depth=(.062*math.sin(s*7+index+t*2)+.043*math.sin(t*9+index))*s
            gust=(.10*math.sin(3.6*t+index)+(.11 if index%2==0 else -.12))*(1-t)
            px,py,_=shaft(top-(1-t)*h)
            return (px-vx*width*s+gust,py-vy*width*s+depth,top-(1-t)*h-.045*s+.035*math.sin(4*s+index)*(1-t))
        rod('のぼり 横棒',(x+.065*vx,y+.065*vy,top+.035),
            (x-vx*(width+.065),y-vy*(width+.065),top+.018),.010,TRIM,FLAGS)
        coords=[]; uv=[]; faces=[]
        for j in range(8):
            for i in range(7):
                s=i/6;t=j/7
                coords.append(cloth(s,t));uv.append((s,t))
                if i and j:
                    k=j*7+i;faces.append((k-8,k-7,k,k-1))
        flag=mesh('のぼり 青布 '+str(index+1),coords,faces,art,FLAGS,uv)
        for face in flag.data.polygons:
            face.use_smooth=True
        for t in (.07,.49,.91):
            p=cloth(.0,t);rod('のぼり 白い留め輪',shaft(p[2]),(p[0]-.045,p[1],p[2]+.016),.014,WHITE,FLAGS)
        for s in (.20,.7):
            p=cloth(s,1); rod('のぼり 吊り輪',p,(p[0],p[1],top+.024),.013,WHITE,FLAGS)
    teardrops(purple)


def teardrops(mat):
    # 細い尾と丸い頭を実輪郭にする。布が裏返る向きも同一の絵でつながる。
    n,link,s=shader(mat)
    tex=next(k for k in n if k.type=='TEX_IMAGE')
    link(tex.outputs['Alpha'],s.inputs['Alpha'])
    for i,(x,y,z,dx,dy) in enumerate(((16.92,-14.41,-.415,-.39,.07),
                                       (23.52,-12.60,-.415,-.03,.13),(16.85,13.92,-.03,.38,-.42))):
        base=Vector((x,y,z))
        box('羽型のぼり 重り',base+Vector((0,0,.07)),(.31,.27,.14),WHITE,FLAGS)
        v=Vector((.92,.39,0)) if i<2 else Vector((.22,.98,0))
        def curve(t):
            return base+Vector((dx*t*t,dy*t*t,.14+1.85*t))
        for j in range(5):
            rod('羽型のぼり しなり竿',curve(j/5),curve((j+1)/5),.013,TRIM,FLAGS)
        coords=[]; uv=[]; faces=[]
        for j in range(13):
            t=j/12
            p=curve(.22+.78*t)
            for k in range(2):
                coords.append(p+v*(.49*k));uv.append((k,t))
            if j:
                k=j*2; faces.append((k-2,k-1,k+1,k))
        mesh('羽型のぼり 葡萄色',coords,faces,mat,FLAGS,uv)


CAMERAS={
 'a':(23.884,-27.541,.43,55,5,75),'b':(2.361,-14.890,1.98,85,5,75),
 'c':(2.361,-14.890,1.98,125,5,75),'d':(32.403,13.085,2.347,344,4,50),
 'e':(-5.985,-9.954,2.633,125,4,68),'f':(25.874,24.496,2.730,319,4,56),
 'h':(2.361,-14.890,1.98,86,-1,22),'k':(32.403,13.085,2.347,351,0,15),
 'g':(23.884,-27.541,.43,69,4,28),'j':(38.885,2.297,1.896,0,2,47),
}


def studio():
    scene=SCENE
    scene.render.engine='CYCLES'
    scene.cycles.samples=7; scene.cycles.use_denoising=True
    scene.cycles.max_bounces=3; scene.render.threads_mode='AUTO'
    scene.view_settings.view_transform='Standard'
    scene.world=bpy.data.worlds.new('撮影スタジオ')
    scene.world.use_nodes=True
    bg=next(n for n in scene.world.node_tree.nodes if n.type=='BACKGROUND')
    bg.inputs[0].default_value=(.78,.85,.97,1);bg.inputs[1].default_value=.72
    # 背景と照明を別に調整し、白い袖壁の輪郭を明るい空から読み取れるようにする。
    world=scene.world.node_tree
    sky=world.nodes.new('ShaderNodeBackground'); co=world.nodes.new('ShaderNodeTexCoord')
    sep=world.nodes.new('ShaderNodeSeparateXYZ'); world.links.new(co.outputs['Generated'],sep.inputs[0])
    ramp=world.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=(.39,.59,.82,1)
    ramp.color_ramp.elements[1].position=.6
    ramp.color_ramp.elements[1].color=(.16,.36,.70,1)
    world.links.new(sep.outputs['Z'],ramp.inputs[0]);world.links.new(ramp.outputs[0],sky.inputs[0])
    mix=world.nodes.new('ShaderNodeMixShader');lp=world.nodes.new('ShaderNodeLightPath')
    world.links.new(lp.outputs['Is Camera Ray'],mix.inputs[0])
    world.links.new(bg.outputs[0],mix.inputs[1]);world.links.new(sky.outputs[0],mix.inputs[2])
    output=next(n for n in world.nodes if n.type=='OUTPUT_WORLD')
    world.links.new(mix.outputs[0],output.inputs['Surface'])
    sun=bpy.data.lights.new('午後の光','SUN'); sun.energy=2.45; sun.angle=.07
    obj=bpy.data.objects.new('確認用 太陽',sun);STUDIO.objects.link(obj)
    obj.rotation_euler=Vector((-.47,.39,-.81)).to_track_quat('-Z','Y').to_euler()
    groundmat=material('確認用の無地の台',(.245,.24,.221),.96)
    # 比較撮影専用の台。建物地盤と看板足元の高さ差をつなぐ。
    xs=(-150,-12,0,9,13,18,25,150); ys=(-150,-16,-11,-5,0,15,150)
    def ground(x,y):
        s=min(1,max(0,(13-x)/14))
        roadside=max(0,min(1,(-y-1)/4))
        drop=max(0,min(1,(x-13)/5))*max(0,min(1,(-y+1)/10))
        return -.035+.78*s*roadside-drop*.98
    verts=[(x,y,ground(x,y)) for y in ys for x in xs]
    faces=[]
    for j in range(len(ys)-1):
        for i in range(len(xs)-1):
            k=j*len(xs)+i;faces.append((k,k+1,k+1+len(xs),k+len(xs)))
    stage=mesh('確認用 無地の撮影台',verts,faces,groundmat,STUDIO)
    stage.hide_select=True
    stage.hide_set(True)  # 通常の編集画面では撮影台を隠し、モデルだけを見せる。
    for key,(x,y,z,h,p,fov) in CAMERAS.items():
        data=bpy.data.cameras.new(key); data.sensor_fit='VERTICAL';data.sensor_height=24
        data.lens=12/math.tan(math.radians(fov)/2)
        cam=bpy.data.objects.new('照合 '+key,data);STUDIO.objects.link(cam)
        yaw=math.radians(h-85.17273628); pitch=math.radians(p)
        cam.location=(x,y,z);cam.rotation_euler=Vector((math.sin(yaw)*math.cos(pitch),
               math.cos(yaw)*math.cos(pitch),math.sin(pitch))).to_track_quat('-Z','Y').to_euler()
    scene.camera=bpy.data.objects['照合 b']
    scene.render.resolution_x=1500;scene.render.resolution_y=1000
    scene.render.resolution_percentage=100; scene.render.image_settings.file_format='PNG'
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d
            reg.view_distance=34;reg.view_location=(9,0,2.7)
            reg.view_rotation=Vector((-.65,.55,-.32)).to_track_quat('-Z','Y')
            area.spaces.active.shading.color_type='MATERIAL'
    return stage


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--render',action='store_true')
    p.add_argument('--views',default='a,b,c,d,e,f,g,h,j,k')
    p.add_argument('--scale',type=int,default=100)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    setup();office();billboard();fence();flying_flags();studio()
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'nagoki_start_office.blend'),compress=True)
    if args.render:
        SCENE.render.resolution_percentage=args.scale
        for key in args.views.split(','):
            SCENE.camera=bpy.data.objects['照合 '+key]
            SCENE.render.filepath=str(WORK/('render_'+key+'.png'))
            bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    main()
