"""名古木店の制作元を再構成する。-b --python このファイル -- [--render a,b,c,top]"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/nagoki_start_seven'
WORK = ROOT / 'export/compare/nagoki/start/obj02_seven/work'
INFO = json.loads((ASSET / 'asset.json').read_text())
PLAN = INFO['layout_m']
bpy.ops.wm.read_factory_settings(use_empty=True)
SCENE = bpy.context.scene
SCENE.unit_settings.system = 'METRIC'
SCENE.unit_settings.length_unit = 'METERS'

def collection(name, parent):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c

MODEL = collection('01 名古木店と敷地', SCENE.collection)
STORE = collection('店舗', MODEL)
DETAIL = collection('店頭設備', MODEL)
SIGNS = collection('独立看板', MODEL)
LOT = collection('駐車場', MODEL)
BORDER = collection('道路境界', MODEL)
STUDIO = collection('確認撮影のみ', SCENE.collection)

def linear(hexcolor):
    def channel(i):
        s = int(hexcolor[i:i+2], 16) / 255
        return s / 12.92 if s <= .04045 else ((s+.055)/1.055)**2.4
    return (*[channel(i) for i in (0,2,4)], 1)

def material(name, color, rough=.65, metal=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = linear(color)
    m.use_nodes = True
    shader = next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value = m.diffuse_color
    shader.inputs['Roughness'].default_value = rough
    shader.inputs['Metallic'].default_value = metal
    return m

def nodes(m):
    tree = m.node_tree
    return tree.nodes.new, tree.links.new, next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')

def mottled(name, dark, light, scale, grit=0):
    m = material(name, light)
    new, link, shader = nodes(m)
    coords = new('ShaderNodeNewGeometry')
    noise = new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = scale
    noise.inputs['Detail'].default_value = 3
    link(coords.outputs['Position'], noise.inputs[0])
    ramp = new('ShaderNodeValToRGB')
    for e,c,pos in zip(ramp.color_ramp.elements,(dark,light),(.22,.78)):
        e.position=pos; e.color=linear(c)
    link(noise.outputs['Fac'],ramp.inputs[0])
    link(ramp.outputs[0],shader.inputs['Base Color'])
    if grit:
        fine = new('ShaderNodeTexNoise')
        fine.inputs['Scale'].default_value=160
        link(coords.outputs['Position'],fine.inputs[0])
        bump = new('ShaderNodeBump')
        bump.inputs['Distance'].default_value=.003
        bump.inputs['Strength'].default_value=grit
        link(fine.outputs[0],bump.inputs['Height'])
        link(bump.outputs[0],shader.inputs['Normal'])
    return m

def brickwork():
    m=material('淡い杏色の外装タイル','c9987f')
    new,link,s=nodes(m)
    pos=new('ShaderNodeNewGeometry');sep=new('ShaderNodeSeparateXYZ');link(pos.outputs['Position'],sep.inputs[0])
    plus=new('ShaderNodeMath');plus.operation='ADD'
    link(sep.outputs[0],plus.inputs[0]);link(sep.outputs[1],plus.inputs[1])
    vec=new('ShaderNodeCombineXYZ');link(plus.outputs[0],vec.inputs[0]);link(sep.outputs[2],vec.inputs[1])
    br=new('ShaderNodeTexBrick')
    for key,val in [('Color1','ffe8ce'),('Color2','f3d3b8'),('Mortar','b79d8d')]:
        br.inputs[key].default_value=linear(val)
    for key,val in [('Scale',1),('Mortar Size',.0045),('Mortar Smooth',.65),('Brick Width',.207),('Row Height',.082)]:
        br.inputs[key].default_value=val
    link(vec.outputs[0],br.inputs['Vector']);link(br.outputs['Color'],s.inputs['Base Color'])
    return m

def artwork(file,rough=.43):
    m=material('原画 '+file,'e5e2d8',rough)
    new,link,s=nodes(m);im=new('ShaderNodeTexImage')
    im.image=bpy.data.images.load(str(ASSET/'artwork'/file),check_existing=True)
    link(im.outputs['Color'],s.inputs['Base Color'])
    if file in ['compact.png','hedge_sprig.png']:link(im.outputs['Alpha'],s.inputs['Alpha'])
    return m

white=material('乳白の看板ケース','efece5',.39)
trim=material('アルミの縁','c8c8bf',.38,.35)
bronze=material('窓のブロンズ枠','5c4d3c',.41,.32)
ivory=material('柵の焼付塗装','e6e5d9',.51,.12)
dark=material('ゴムと灯具の下地','373b3b')
tile=brickwork()
side=mottled('灰白色の側壁','bcb8af','d1cfc5',.65)
roofmat=mottled('灰色の折板屋根','a8afad','b3b9b7',.65)
concrete=mottled('打設コンクリート','a6a192','c3c0b0',3,.22)
asphalt=mottled('舗装・細かな骨材','afa899','bdb6a8',.48,.8)
new,link,sh=nodes(asphalt)
base_col=sh.inputs['Base Color'].links[0].from_socket
grain=new('ShaderNodeTexNoise');grain.inputs['Scale'].default_value=82;grain.inputs['Detail'].default_value=2
link(new('ShaderNodeNewGeometry').outputs['Position'],grain.inputs['Vector'])
grain_ramp=new('ShaderNodeValToRGB')
for e,c,p in zip(grain_ramp.color_ramp.elements,('58544e','f8f8ee'),(.27,.69)):
    e.position=p;e.color=linear(c)
link(grain.outputs['Fac'],grain_ramp.inputs[0])
mul=new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=.29
link(base_col,mul.inputs[1]);link(grain_ramp.outputs[0],mul.inputs[2]);link(mul.outputs[0],sh.inputs['Base Color'])
paint=mottled('路面の白ペイント','dfded0','fffdf3',20)
vermilion=material('朱橙のポリウレタン','ed5b35',.45)
reflect=material('ポール反射帯','d9dad2',.30,.18)
grass=mottled('植え込みの葉','405029','687e41',3)
ART={p.name:artwork(p.name,.24 if 'glazing' in p.name else .43) for p in sorted((ASSET/'artwork').iterdir()) if p.suffix.lower() in {'.png','.jpg'}}

# 一つの設備を部材ごとに積み上げ、同名の部材は一つにまとめる。
class Parts:
    def __init__(self,name,coll):
        self.name,self.coll=name,coll
        self.vertices=[];self.faces=[];self.materials=[];self.indices=[];self.uv=[]
    def add(self,coords,faces,mat,uv=None):
        offset=len(self.vertices);self.vertices.extend(tuple(v) for v in coords)
        if mat not in self.materials:self.materials.append(mat)
        idx=self.materials.index(mat)
        for face in faces:
            self.faces.append(tuple(offset+i for i in face));self.indices.append(idx)
            self.uv.append(tuple(uv[i] for i in face) if uv else None)
    def finish(self):
        mesh=bpy.data.meshes.new(self.name);mesh.from_pydata(self.vertices,[],self.faces);mesh.update()
        for m in self.materials:mesh.materials.append(m)
        mesh.polygons.foreach_set('material_index',self.indices)
        if any(u is not None for u in self.uv):
            data=mesh.uv_layers.new().data
            for poly,coords in zip(mesh.polygons,self.uv):
                if coords:
                    for i,pt in zip(poly.loop_indices,coords):data[i].uv=pt
        obj=bpy.data.objects.new(self.name,mesh);self.coll.objects.link(obj)
        return obj

parts={}
def part(name,c):
    if (name,c) not in parts:parts[name,c]=Parts(name,c)
    return parts[name,c]

def box(group,center,dimensions,mat,angle=0):
    x,y,z=center
    w,d,h=(s*.5 for s in dimensions)
    co,si=math.cos(angle),math.sin(angle)
    verts=[(x+a*co-b*si,y+a*si+b*co,z+c) for c in (-h,h) for a,b in [(-w,-d),(w,-d),(w,d),(-w,d)]]
    group.add(verts,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat)

def rod(group,a,b,r,mat,n=8,r2=None):
    a,b=Vector(a),Vector(b);v=(b-a).normalized()
    tangent=v.cross(Vector((0,0,1)) if abs(v.z)<.8 else Vector((0,1,0))).normalized()
    bitangent=v.cross(tangent)
    ring=[tangent*math.cos(2*math.pi*i/n)+bitangent*math.sin(2*math.pi*i/n) for i in range(n)]
    coords=[a+q*r for q in ring]+[b+q*(r if r2 is None else r2) for q in ring]
    faces=[tuple(reversed(range(n))),tuple(range(n,n*2))]
    faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
    group.add(coords,faces,mat)

def pipe(group,path,r,mat,sides=7):
    # 一続きの曲がり鋼管を輪切りの断面でつなぎ、中に隠れる継ぎ目を作らない。
    pts=[Vector(p) for p in path]
    axis=(pts[-1]-pts[0]).cross(Vector((0,0,1))).normalized()
    vertices=[]
    for i,p in enumerate(pts):
        tangent=(pts[min(i+1,len(pts)-1)]-pts[max(0,i-1)]).normalized()
        normal=tangent.cross(axis).normalized()
        vertices.extend(p+r*(axis*math.cos(j*math.tau/sides)+normal*math.sin(j*math.tau/sides)) for j in range(sides))
    faces=[tuple(reversed(range(sides)))]
    for i in range(len(pts)-1):
        for j in range(sides):
            k=i*sides+j;nextj=i*sides+(j+1)%sides
            faces.append((k,nextj,nextj+sides,k+sides))
    faces.append(tuple(range(len(vertices)-sides,len(vertices))))
    group.add(vertices,faces,mat)

def panel(group,left,right,bottom,top,mat,uv=(0,0,1,1)):
    a,b,c,d=uv
    verts=[(*left,bottom),(*right,bottom),(*right,top),(*left,top)]
    group.add(verts,[(0,1,2,3)],mat,[(a,b),(c,b),(c,d),(a,d)])

def disk(group,x,y,z,r,h,mat,n=12):
    rod(group,(x,y,z),(x,y,z+h),r,mat,n)

def ground(x,y):
    # 基準は店舗南西角の地盤。写真から復元した路面の緩い傾斜。
    g=PLAN['grade']
    south=min(1,max(0,-y/6))
    east=min(1,max(0,(x-21)/8))
    return g[0]*x*(south+east*(1-south))+g[1]*min(0,y)+east*.037*max(0,y)

def surface(group,points,mat,dz=0):
    verts=[(x,y,ground(x,y)+dz) for x,y in points]
    # 上面の向きを統一。
    area=sum(x*v-u*y for (x,y),(u,v) in zip(points,points[1:]+points[:1]))
    group.add(verts,[tuple(range(len(verts))) if area>0 else tuple(reversed(range(len(verts))))],mat)

def paving_line(group,a,b,width,mat=paint,dz=.014):
    u=Vector(b)-Vector(a);n=Vector((-u.y,u.x)).normalized()*(width/2)
    surface(group,[Vector(a)-n,Vector(b)-n,Vector(b)+n,Vector(a)+n],mat,dz)

def Urail(group,a,b,z,r,mat):
    # 店頭にある角丸の鋼管。角に短い円弧を入れる。
    a,b=Vector(a),Vector(b);v=(b-a).normalized();L=(b-a).length;R=.13
    coords=[(0,0),(0,z-R)]
    for j in range(1,6):
        t=math.pi/2*j/5;coords.append((R*(1-math.cos(t)),z-R+R*math.sin(t)))
    coords.append((L-R,z))
    for j in range(1,6):
        t=math.pi/2*j/5;coords.append((L-R+R*math.sin(t),z-R+R*math.cos(t)))
    coords.append((L,0))
    path=[(*list(a+v*s),ground(*list(a+v*s))+.12+h) for s,h in coords]
    pipe(group,path,r,mat)

def store():
    W,D=PLAN['store_size'][:2];H=PLAN['store_size'][2]
    s=PLAN['fascia_start'];front=PLAN['fascia_front'];bt=PLAN['fascia_bottom'];glass=front+.56
    main=part('店舗本体 奥行と屋根高',STORE)
    box(main,((W+s+.02)/2,(D+glass)/2,(H-.12)/2),(W-s-.02,D-glass,H-.12),side)
    brick=part('タイルの左袖と窓台',STORE)
    box(brick,((s+.02)/2,(D+.02)/2,(H-.10)/2),(s+.02,D-.02,H-.10),tile)
    box(brick,((W+s)/2,glass-.016,.233),(W-s,.042,.466),tile)
    box(brick,((W+s)/2,glass-.06,.39),(W-s,.09,.08),bronze)
    frames=part('ガラス正面 桟と自動扉',STORE)
    display=part('ガラス越しの陳列と映り込み',STORE)
    glassMat=ART['shop_glazing.jpg']
    panel(display,(s,glass-.031),(W-.1,glass-.031),.45,bt+.04,glassMat)
    # 東面の折返しは、開口1区画で終わり、その奥は灰白色の外壁。
    panel(display,(W+.012,glass+.05),(W+.012,3.0),.33,bt,glassMat,(.84,.04,1,.98))
    jambs=PLAN['window_stations']
    transom=bt-.69
    for i,(a,b) in enumerate(zip(jambs,jambs[1:])):
        if i in PLAN['brick_piers']:
            box(brick,(a,glass-.035,(bt+.1)/2),(.19,.12,bt-.1),tile)
        else:box(frames,(a,glass-.055,(bt+.44)/2),(.063,.085,bt-.44),bronze)
        box(frames,((a+b)/2,glass-.057,transom),(b-a,.074,.064),bronze)
        box(frames,((a+b)/2,glass-.061,.48),(b-a,.075,.058),bronze)
        if not (a<PLAN['door_center']<b):
            box(frames,((a+b)/2,glass-.061,(bt+transom)/2),(.052,.074,bt-transom),bronze)
    for yy in [glass+.09,2.97]:
        box(frames,(W+.028,yy,(bt+.32)/2),(.06,.061,bt-.32),bronze)
    door=PLAN['door_center'];dw=1.88
    panel(display,(door-dw/2,glass-.082),(door+dw/2,glass-.082),.10,transom,glassMat,(.53,.02,.64,.76))
    for xx in [door-dw/2,door,door+dw/2]:
        box(frames,(xx,glass-.097,(.13+transom)/2),(.043,.064,transom-.13),bronze)
    for z in [.16,1.04,transom]:
        box(frames,(door,glass-.103,z),(dw,.065,.043),trim)
    for z in [.38,.48]:
        box(frames,(W+.039,1.67,z),(.054,2.63,.044),bronze)
    box(brick,(W+.014,1.68,.21),(.029,2.64,.42),tile)
    box(brick,(W+.022,2.91,(bt+.36)/2),(.057,.14,bt-.36),tile)
    # ガラスの半透明風の腰帯。読めない小さな店名は反復しない。
    for a,b in zip(jambs,jambs[1:]):
        if b < door-dw/2 or a > door+dw/2:
            panel(display,(a+.08,glass-.10),(b-.08,glass-.10),1.01,1.12,ART['glass_strip.png'])
    panel(display,(W+.049,glass+.09),(W+.049,2.88),1.01,1.12,ART['glass_strip.png'])
    # 東端のガラス前に下ろした明るいブラインド。
    for y0,y1 in [(glass+.08,2.83)]:
        panel(display,(W+.037,y0),(W+.037,y1),.48,bt-.06,ART['shop_glazing.jpg'],(.80,.00,.97,1.00))
    fascia=part('ひさし 白い幕板と三色帯',STORE)
    east=part('ひさし 東面の折り返し',STORE)
    def band(z,height,depth,mat):
        edge=front-depth/2
        box(fascia,((s+W+.06)/2,edge,z),(W+.06-s,depth,height),mat)
        box(east,(W+.06+depth/2,(3.0+front-depth)/2,z),(depth,3.0-front+depth,height),mat)
    box(fascia,((s+W)/2,(glass+front)/2,(H+bt)/2),(W-s,glass-front,H-bt),white)
    band((H+bt)/2,H-bt,.042,white)
    bz=bt+.12
    stripe_cols=[('赤えんじ','a52239'),('濃い緑','007e61'),('だいだい','d99d86')]
    for (title,col),offset,sw in zip(stripe_cols,(.015,.24,.48),(.099,.145,.095)):
        band(bz+offset,sw,.066,material('看板帯 '+title,col,.38))
    band(bz+.64,.068,.101,trim);band(bt+.018,.052,.076,trim)
    for x in [s+1.62*j for j in range(1,12) if s+1.62*j<W]:
        box(fascia,(x,front-.069,(bt+bz+.66)/2),(.016,.012,bz+.66-bt),white)
    logo=PLAN['logo_x'];lz=bz+.27
    panel(fascia,(logo-.64,front-.084),(logo+.64,front-.084),lz-.34,lz+.34,ART['fascia.png'])
    roof=part('平屋根と周囲の水切り',STORE)
    box(roof,(W/2,D/2,H-.023),(W+.08,D+.04,.088),roofmat)
    for x in [0,W]:
        box(roof,(x,D/2,H+.005),(.09,D+.13,.105),trim)
    for y in [front,D]:
        box(roof,(W/2,y,H+.014),(W+.12,.10,.08),trim)
    for x in [1+1.15*j for j in range(17)]:
        box(roof,(x,D/2,H+.028),(.024,D-.28,.024),roofmat)
    for y in [3.5,5.3,7.2,9.1]:
        box(roof,(W+.003,y,H/2),(.019,.021,H-.16),concrete)
    wall=part('東側の窓 灯具と室外機',STORE)
    box(wall,(W+.04,7.44,2.405),(.09,.99,.60),trim)
    box(wall,(W+.095,7.44,2.405),(.033,.88,.51),dark)
    for y in [4.3,5.9,6.8]:
        box(wall,(W+.089,y,3.02),(.17,.19,.23),dark)
        box(wall,(W+.14,y,3.00),(.09,.105,.13),white)
    for x,y in [(W+.28,8.94),(.71,D+.25),(2.40,D+.25)]:
        box(wall,(x,y,.37),(.45,.83,.64),white)
        if x>W:
            rod(wall,(x+.226,y,.37),(x+.233,y,.37),.235,dark,24)
            for k in range(6):
                box(wall,(x+.239,y,.195+k*.065),(.014,.32,.013),trim)
    for y in [9.88]:
        rod(wall,(W+.09,y,.1),(W+.09,y,H-.04),.044,trim)
    for x in [.25,W-.38]:
        gr=part('軒下の白いカメラと灯り',DETAIL)
        yy=.016 if x<1 else glass-.06
        rod(gr,(x,yy,2.94 if x<1 else 2.57),(x,yy-.19,2.86 if x<1 else 2.49),.035,trim)
        rod(gr,(x,yy-.16,2.89 if x<1 else 2.52),(x-.07,yy-.28,2.80 if x<1 else 2.43),.055,white)
    box(wall,(W+.055,8.77,2.83),(.12,.43,.20),trim)
    for a,b in [((W+.09,8.78,2.94),(W+.09,8.83,3.13)),((W+.09,8.83,3.13),(W+.09,9.35,3.14))]:
        rod(wall,a,b,.017,dark,6)
    store_details(s,glass,W,bt,door)

def store_details(s,y,W,bt,door):
    foot=part('店先の段と保護柵',DETAIL)
    box(foot,(W/2,y-.29,.059),(W,.93,.122),concrete)
    for x,width in [(1.16,1.42),(4.02,1.45),(6.88,1.46),(9.75,1.44),(20.12,.85)]:
        Urail(foot,(x-width/2,y-.79),(x+width/2,y-.79),.62,.035,trim)
    phone=part('緑の公衆電話とケース',DETAIL)
    x=s+.08; yy=y-.53
    box(phone,(x,yy,.58),(.13,.13,.94),bronze)
    box(phone,(x,yy,1.15),(.52,.39,.16),trim)
    box(phone,(x,yy+.1,1.53),(.51,.14,.66),dark)
    box(phone,(x,yy-.007,1.46),(.285,.20,.37),material('公衆電話 緑','719f43'))
    rod(phone,(x-.103,yy-.132,1.35),(x-.103,yy-.132,1.64),.033,grass)
    box(phone,(x+.045,yy-.116,1.54),(.12,.013,.074),dark)
    for xx in [x-.25,x+.25]:box(phone,(xx,yy,1.53),(.026,.40,.69),trim)
    box(phone,(x,yy,1.90),(.56,.45,.06),white)
    notes=part('壁の案内と入口の横幕',DETAIL)
    panel(notes,(.10,.002),(1.72,.002),.68,1.56,ART['notice.png'])
    panel(notes,(2.07,-.003),(2.65,-.003),.47,1.82,ART['bank_guide.png'])
    bx=PLAN['logo_x'];panel(notes,(bx-1.90,y-.22),(bx+1.90,y-.22),bt-.59,bt-.025,ART['banner.png'])

def signs():
    high=part('高看板 単柱と根巻き',SIGNS)
    low=part('駐車案内 二本脚',SIGNS)
    faces=part('高看板 両面の企業名とサービス',SIGNS)
    guide=part('駐車案内 両面の矢印',SIGNS)
    def board(gr,center,az,w,th,bottom,height,front_file,back_file):
        normal=Vector((math.sin(math.radians(az)),math.cos(math.radians(az))))
        across=Vector((-normal.y,normal.x))
        angle=math.atan2(across.y,across.x);c=Vector(center)
        box(gr,(*c,bottom+height/2),(w,th,height),trim,angle)
        for sign,file in [(1,front_file),(-1,back_file)]:
            point=c+normal*(th/2+.007)*sign
            l=point-across*(w/2-.035)*sign;r=point+across*(w/2-.035)*sign
            panel(gr,l,r,bottom+.031,bottom+height-.031,ART[file])
        for i in [-1,1]:
            p=c+across*i*w/2
            box(gr,(*p,bottom+height/2),(.045,th+.024,height+.024),white,angle)
            for t in (.11,.48,.9):
                a=Vector((*p,bottom+t*height))
                u=Vector((*across,0))*i
                rod(gr,a+u*.022,a+u*.033,.023,trim,8)
    center=PLAN['high_sign']['center'];x,y=center;z=ground(x,y)
    disk(high,x,y,z,.37,.24,concrete,22)
    rod(high,(x,y,z+.19),(x,y,z+3.15),.181,ivory,20,.174)
    rod(high,(x,y,z+3.11),(x,y,z+7.79),.139,ivory,20,.127)
    for zz in (.245,3.11):disk(high,x,y,z+zz,.183,.03,trim,20)
    h=PLAN['high_sign'];board(faces,center,h['azimuth'],h['width'],h['depth'],z+h['lower'],h['height'],'tower.png','tower_west.png')
    q=PLAN['low_sign'];left,right=[Vector(p) for p in q['posts']]
    c=(left+right)/2;z=ground(*c);angle=math.atan2((right-left).y,(right-left).x)
    for p in [left,right]:
        base=ground(*p)
        box(low,(*p,base+.024),(.225,.22,.045),concrete,angle)
        box(low,(*p,(base+z+q['top'])/2),(.079,.124,z+q['top']-base),trim,angle)
    board(guide,c,q['azimuth'],(right-left).length-.09,q['depth'],z+q['lower'],q['top']-q['lower'],'parking_right.png','parking_left.png')

def parking_row(row):
    start,end=Vector(row['first']),Vector(row['last'])
    direction=Vector(row['toward_aisle']).normalized()
    across=Vector((-direction.y,direction.x))
    n=row['intervals'];length=row['length'];gap=row.get('hoop',.54)
    marks=part('駐車白線 '+row['name'],LOT)
    # 区画を分ける二重線。通路側は丸く閉じ、道路側は開く。
    for i in range(n+1):
        base=start.lerp(end,i/n);head=base+direction*(length-gap/2)
        for sign in [-1,1]:
            a=base+sign*across*gap/2;b=head+sign*across*gap/2
            paving_line(marks,a,b,.109)
        outer=gap/2+.055;inner=gap/2-.055
        for j in range(12):
            t=math.pi*j/12;u=math.pi*(j+1)/12
            def arc(at,r):return head+(math.cos(at)*across+math.sin(at)*direction)*r
            surface(marks,[arc(t,inner),arc(t,outer),arc(u,outer),arc(u,inner)],paint,.014)
        if i<n and row['name']!='店頭' and (row['name']!='国道沿い' or i>=4):
            stops=part('車止め '+row['name'],LOT)
            mid=start.lerp(end,(i+.5)/n)+direction*.52
            for sign in [-1,1]:
                p=mid+sign*across*.62;z=ground(*p)+.012
                # 斜面の付いた、長さ60cmのコンクリートブロック。
                contours=[]
                for h,half,halfwidth in [(0,.305,.091),(.105,.267,.052),(.125,.245,.042)]:
                    contours.extend([(*list(p+across*a+direction*b),z+h) for a,b in [(-half,-halfwidth),(half,-halfwidth),(half,halfwidth),(-half,halfwidth)]])
                faces=[(0,3,2,1),(8,9,10,11)]
                for k in [0,4]:
                    for m in range(4):faces.append((k+m,k+(m+1)%4,k+4+(m+1)%4,k+4+m))
                stops.add(contours,faces,concrete)

def stop_mark(item):
    # 運転者側から読めるよう、文字の上側を出入口へ向ける。
    center=Vector(item['center']);az=math.radians(item['exit_bearing'])
    forward=Vector((math.sin(az),math.cos(az)));right=Vector((forward.y,-forward.x))
    marks=part('路面の停止線とSTOP',LOT)
    p=center+forward*1.04
    paving_line(marks,p-right*item['width']/2,p+right*item['width']/2,.32)
    # 透明部に舗装が見えるように、文字自体を平面の輪郭として置く。
    data=bpy.data.curves.new('STOP 路面塗装','FONT');data.body='STOP';data.align_x='CENTER';data.align_y='CENTER'
    data.resolution_u=6
    obj=bpy.data.objects.new('路面文字 STOP '+item['name'],data);LOT.objects.link(obj);data.materials.append(paint)
    bpy.context.view_layer.update()
    w,h=obj.dimensions.x,obj.dimensions.y
    # 文字を平面に変換してから、舗装の勾配を頂点へ直接反映する。
    deps=bpy.context.evaluated_depsgraph_get()
    mesh=bpy.data.meshes.new_from_object(obj.evaluated_get(deps))
    old=obj;obj=bpy.data.objects.new(old.name+' 塗装',mesh);LOT.objects.link(obj)
    for v in mesh.vertices:
        pt=center+right*(v.co.x*item['text_width']/w)+forward*(v.co.y*1.04/h)
        v.co=(*pt,ground(*pt)+.019)
    bpy.data.objects.remove(old,do_unlink=True)

def barrier(run):
    start,end=Vector(run['start']),Vector(run['end'])
    v=end-start;n=run['spans'];height=run['height'];wave=run['style']=='wave'
    gr=part('波形の白柵' if wave else '縦格子の白柵',BORDER)
    zoff=run.get('base_height',0)
    def point(t,z):
        p=start+t*v
        return (*p,ground(*p)+zoff+z)
    for i in range(n+1):
        if i==0 and run.get('shared_start'):
            continue
        p=point(i/n,0);q=point(i/n,height+.035)
        rod(gr,p,q,.032,ivory,10);disk(gr,q[0],q[1],q[2],.033,.012,trim,10)
    for h in ([.24,height] if wave else [.103,height]):
        rod(gr,point(0,h),point(1,h),.022,ivory,8)
    for i in range(n):
        if wave:
            path=[point((i+j/12)/n,.25+(height-.38)*math.sin(math.pi*j/12)) for j in range(13)]
            pipe(gr,path,.014,ivory,6)
        else:
            count=max(2,round(v.length/n/.149))
            for j in range(1,count):
                t=(i+j/count)/n
                rod(gr,point(t,.115),point(t,height-.008),.012,ivory,6)
    if not wave:
        # 擁壁の上の格子。敷地と道路の側面に見える小段を分ける。
        curb=part('県道側の低い境界壁',BORDER);u=v.normalized();perp=Vector((-u.y,u.x))*.105
        a,b,c,d=start-perp,end-perp,end+perp,start+perp
        coords=[(*p,ground(*p)+zoff+dz) for dz in [-.48,.015] for p in [a,b,c,d]]
        curb.add(coords,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],concrete)

def borders():
    for run in PLAN['fences']:barrier(run)
    post=part('だいだいのポールと反射帯',BORDER)
    for x,y in PLAN['bollards']:
        z=ground(x,y)+.007
        profile=[(0,.128),(.024,.128),(.028,.094),(.082,.050),(.55,.0425),(.591,.0423),(.66,.0415),(.701,.041),(.75,.040),(.791,.0395),(.805,.039)]
        n=10
        rings=[[(x+r*math.cos(j*math.tau/n),y+r*math.sin(j*math.tau/n),z+h) for j in range(n)] for h,r in profile]
        post.add(rings[0],[tuple(reversed(range(n)))],vermilion)
        for j in range(len(rings)-1):
            post.add(rings[j]+rings[j+1],[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],reflect if j in (4,6,8) else vermilion)
        post.add(rings[-1],[tuple(range(n))],vermilion)
    rng=random.Random(246);gr=part('国道側の角の植え込み',BORDER);bounds=PLAN['planting']
    surface(gr,[Vector(p) for p in bounds],grass,.14)
    c=sum((Vector(p) for p in bounds),Vector((0,0)))/len(bounds)
    for a,b in zip(bounds,bounds[1:]+bounds[:1]):
        a,b=Vector(a),Vector(b);v=b-a;count=math.ceil(v.length/.47)
        rod(gr,(*a,ground(*a)+.07),(*b,ground(*b)+.07),.084,concrete,5)
        for j in range(count):
            edge=a.lerp(b,(j+.4)/count)
            for k in range(2):
                p=edge.lerp(c,rng.uniform(.03,.49) if k==0 else rng.uniform(.5,1))
                r=rng.uniform(.38,.76);z=ground(*p)+.14;h=rng.uniform(.25,.45)
                rings=[(*list(p+Vector((math.cos(t*math.tau/7)*r,math.sin(t*math.tau/7)*r))),z+.08*rng.random()) for t in range(7)]
                top=[((x+p.x)/2,(y+p.y)/2,z+h+rng.uniform(-.09,.03)) for x,y,_ in rings]
                coords=rings+top+[(p.x,p.y,z+h+.015)]
                skin=ART['hedge_leaves.jpg']
                for t in range(7):
                    nxt=(t+1)%7;u=rng.uniform(.0,.38);v=rng.uniform(.0,.38)
                    gr.add([rings[t],rings[nxt],top[nxt],top[t]],[(0,1,2,3)],skin,[(u,v),(u+.36,v),(u+.35,v+.36),(u,v+.36)])
                    gr.add([top[t],top[nxt],coords[-1]],[(0,1,2)],skin,[(u,v),(u+.34,v),(u+.16,v+.26)])
                for sprig in range(4):
                    direction=rng.random()*math.tau
                    offset=Vector((math.cos(direction),math.sin(direction)))*rng.uniform(.12,.52)
                    sidevec=Vector((-math.sin(direction),math.cos(direction)))*rng.uniform(.09,.15)
                    bottom=p+offset
                    panel(gr,bottom-sidevec,bottom+sidevec,z+h-.12,z+h+rng.uniform(.02,.13),ART['hedge_sprig.png'])

def lot():
    from mathutils.geometry import delaunay_2d_cdt
    perimeter=[Vector(p) for p in PLAN['perimeter']]
    # 外周を固定し、緩い勾配の変わる店前・県道側の面を分割する。
    grid=[Vector((x,y)) for x in range(-16,40,2) for y in range(-28,13,2)]
    verts,edges,faces,*_=delaunay_2d_cdt(perimeter+grid,[],[list(range(len(perimeter)))],2,.00001)
    lot_mesh=part('走行面 駐車場舗装',LOT)
    for ids in faces:
        surface(lot_mesh,[verts[i] for i in ids],asphalt)
    apron=part('国道沿いの歩道と縁石',BORDER)
    kerb=material('歩道縁のコンクリート','a59d8c')
    footway=mottled('歩道の細粒舗装','858075','aca89c',2,.4)
    inner=[(-15.5,-27),(-1.9,-26.2),(5.5,-25.9),(14,-24.9),(19.85,-23.77),(24,-22.9)]
    outer=[(-15.6,-27.6),(-1.75,-27.83),(5.31,-27.62),(13.81,-26.60),(20.04,-25.47),(24.58,-24.35)]
    for n in range(len(inner)-1):
        pts=[inner[n],inner[n+1],outer[n+1],outer[n]]
        apron.add([(*p,ground(*p)+(.003 if j<2 else -.035)) for j,p in enumerate(pts)],[(0,3,2,1)],footway)
        if n:
            paving_line(apron,Vector(outer[n]),Vector(outer[n+1]),.19,kerb,-.029)
    # 県道の縁と駐車場の間で歩道が下がる。入口で段差が切れる。
    a,b=Vector((33.96,-1.67)),Vector((37.97,6.85))
    v=(b-a).normalized();outside=Vector((v.y,-v.x))
    quad=[a,b,b+1.22*outside,a+1.22*outside]
    coords=[(*q,ground(*q)-.30) for q in quad]
    apron.add(coords,[(0,3,2,1)],footway)
    # 交差点の隅から県道入口までの歩道。端と路面が離れないように縁の立ち上がりを付ける。
    inside=[Vector(v) for v in [(24,-22.9),(24.52,-20.96),(26.31,-17.53),(28.97,-12.29),(33.96,-1.67)]]
    outside_pts=[Vector((24.58,-24.35))]+[p+outside*1.50 for p in inside[1:]]
    for i in range(len(inside)-1):
        a,b=inside[i:i+2];c,d=outside_pts[i+1],outside_pts[i]
        za,zb=ground(*a),ground(*b);zc,zd=ground(*c)-.09,ground(*d)-.09
        apron.add([(*a,za+.004),(*b,zb+.004),(*c,zc),(*d,zd)],[(0,3,2,1)],footway)
        apron.add([(*d,zd-.39),(*c,zc-.39),(*c,zc),(*d,zd)],[(0,1,2,3)],kerb)
    # 敷地の境界面。薄い舗装の下に空が見えないよう土留めを閉じる。
    outline=PLAN['perimeter']
    for a,b in zip(outline,outline[1:]+outline[:1]):
        za,zb=ground(*a),ground(*b)
        apron.add([(*a,za-.45),(*b,zb-.45),(*b,zb),(*a,za)],[(0,1,2,3)],kerb)
    for i,(a,b) in enumerate(zip(outer,outer[1:])):
        za,zb=ground(*a),ground(*b)
        apron.add([(*a,za-.40),(*b,zb-.40),(*b,zb-.035),(*a,za-.035)],[(0,1,2,3)],kerb)
    # 交差点側の小型車枠の表記。
    center=Vector((25.48,-12.42));fore=Vector((.91,-.42));right=Vector((fore.y,-fore.x))
    corners=[center+right*x+fore*y for x,y in [(-.53,-.48),(.53,-.48),(.53,.48),(-.53,.48)]]
    part('路面の軽表示',LOT).add([(*u,ground(*u)+.020) for u in corners],[(0,1,2,3)],ART['compact.png'],[(0,0),(1,0),(1,1),(0,1)])
    for row in PLAN['rows']:parking_row(row)
    for stop in PLAN['stop']:stop_mark(stop)
    hatch=part('店頭西端の斜線',LOT)
    amber=material('区画の薄い橙塗料','dfac78')
    for a,b in PLAN['hatching']:paving_line(hatch,Vector(a),Vector(b),.10,amber)
    for j in range(6):
        y=-1.5-.83*j
        paving_line(hatch,Vector((12.1,y)),Vector((13.35,y-.48)),.10)
    for x in [12.07,13.40]:
        paving_line(hatch,Vector((x,-1.47)),Vector((x,-6.17)),.11)
    # 敷地内の鋳鉄の蓋、入口の排水溝
    iron=material('鉄蓋','565951')
    gr=part('排水溝と点検蓋',LOT)
    for x,y in [(5.2,-19.4),(15.7,-9.1),(-5.2,-14.5)]:
        disk(gr,x,y,ground(x,y)+.006,.28,.005,iron,18)
    for s in PLAN['stop']:
        c=Vector(s['center']);h=math.radians(s['exit_bearing']);axis=Vector((math.cos(h),-math.sin(h)))
        p=c+Vector((math.sin(h),math.cos(h)))*1.56+axis*1.6
        paving_line(gr,p-axis*.42,p+axis*.42,.31,iron,.013)
        for k in range(11):
            q=p+axis*(-.39+k*.075);perp=Vector((-axis.y,axis.x))
            paving_line(gr,q-.135*perp,q+.135*perp,.024,concrete,.018)

def studio():
    world=bpy.data.worlds.new('日中の比較用照明');SCENE.world=world;world.use_nodes=True
    new=world.node_tree.nodes.new;link=world.node_tree.links.new
    base=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND')
    base.inputs[0].default_value=(.84,.89,1,1);base.inputs[1].default_value=.63
    sky=new('ShaderNodeBackground');tex=new('ShaderNodeTexCoord');sep=new('ShaderNodeSeparateXYZ');link(tex.outputs['Generated'],sep.inputs[0])
    ramp=new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.57,.72,.87,1)
    ramp.color_ramp.elements[1].position=.70;ramp.color_ramp.elements[1].color=(.16,.36,.74,1)
    link(sep.outputs[2],ramp.inputs[0]);link(ramp.outputs[0],sky.inputs[0])
    mx=new('ShaderNodeMixShader');lightpath=new('ShaderNodeLightPath');link(lightpath.outputs['Is Camera Ray'],mx.inputs[0])
    link(base.outputs[0],mx.inputs[1]);link(sky.outputs[0],mx.inputs[2])
    out=next(n for n in world.node_tree.nodes if n.type=='OUTPUT_WORLD');link(mx.outputs[0],out.inputs[0])
    sun=bpy.data.lights.new('夏の太陽','SUN');sun.energy=2.5;sun.angle=.037
    lamp=bpy.data.objects.new('撮影用の日光',sun);STUDIO.objects.link(lamp)
    lamp.rotation_euler=Vector((.42,.38,-.89)).to_track_quat('-Z','Y').to_euler()
    # 道や周辺建物は撮影台に含めない。中立色の地平だけ置く。
    stage=Parts('比較撮影用の地面',STUDIO)
    coord=[-350,-75,-35,-28,-24,-18,-12,-6,0,6,12,18,24,30,36,42,48,65,350]
    def stage_z(x,y):
        xx=min(42,max(-28,x));yy=min(13,max(-30,y))
        # 県道の格子柵の下だけ低い。開口を挟んで段差を連続的につなぐ。
        lower=min(1,max(0,(x-31)/4))*min(1,max(0,(y+2)/4))
        return ground(xx,yy)-.060-.29*lower
    verts=[(x,y,stage_z(x,y)) for y in coord for x in coord]
    n=len(coord)
    faces=[(j*n+i,j*n+i+1,(j+1)*n+i+1,(j+1)*n+i) for j in range(n-1) for i in range(n-1)]
    stage.add(verts,faces,material('比較用の地面','a7a59b'))
    ground_obj=stage.finish();ground_obj.hide_set(True)
    for v in INFO['views']:
        camera=bpy.data.cameras.new(v['key']);camera.sensor_fit='VERTICAL';camera.sensor_height=24
        camera.lens=12/math.tan(math.radians(v['vfov'])/2);camera.clip_end=700
        cam=bpy.data.objects.new('比較 '+v['key'],camera);STUDIO.objects.link(cam);cam.location=v['xyz_m']
        h=math.radians(v['heading']);t=math.radians(v['t']-90)
        cam.rotation_euler=Vector((math.sin(h)*math.cos(t),math.cos(h)*math.cos(t),math.sin(t))).to_track_quat('-Z','Y').to_euler()
    a=INFO['aerial']
    camera=bpy.data.cameras.new('真上・空中写真と同縮尺');camera.type='ORTHO';camera.ortho_scale=a['width_m']
    cam=bpy.data.objects.new('比較 top',camera);STUDIO.objects.link(cam)
    cam.location=(*a['center_xy'],65);cam.rotation_euler=(0,0,math.radians(a['rotation_deg']))
    SCENE.camera=bpy.data.objects['比較 n']
    SCENE.render.engine='CYCLES';SCENE.cycles.samples=8;SCENE.cycles.use_denoising=True;SCENE.cycles.max_bounces=3
    SCENE.view_settings.view_transform='Standard';SCENE.render.resolution_percentage=100
    SCENE.render.resolution_x=1500;SCENE.render.resolution_y=1000
    SCENE.render.image_settings.file_format='PNG'
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d;reg.view_location=(9,-7,1.5);reg.view_distance=60
            reg.view_rotation=Vector((-.32,.79,-.39)).to_track_quat('-Z','Y')
            area.spaces.active.shading.color_type='MATERIAL'
            area.spaces.active.overlay.show_extras=False
    return ground_obj

def render(keys,scale):
    stage=bpy.data.objects['比較撮影用の地面']
    for key in keys:
        SCENE.camera=bpy.data.objects['比較 '+key]
        top=key=='top'
        stage.hide_render=top
        SCENE.render.film_transparent=top
        SCENE.render.resolution_x,SCENE.render.resolution_y=INFO['aerial']['render_px'] if top else (1500,1000)
        SCENE.render.resolution_percentage=scale
        SCENE.render.filepath=str(WORK/(('render_' if scale==100 else 'draft_')+key+'.png'))
        bpy.ops.render.render(write_still=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--render',default='')
    parser.add_argument('--scale',type=int,default=100)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    store();lot();signs();borders()
    for group in parts.values():group.finish()
    studio()
    for im in bpy.data.images:
        if im.source=='FILE':
            im.pack();im.filepath='//artwork/'+Path(im.filepath).name
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'nagoki_start_seven.blend'),compress=True)
    if args.render:render(args.render.split(','),args.scale)

if __name__=='__main__':main()
