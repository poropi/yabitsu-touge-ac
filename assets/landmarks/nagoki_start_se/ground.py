"""名古木南東角の歩道と植栽。単位m。真東X・真北Y。カメラや周囲のシーンは変更しない。"""
from pathlib import Path
import math
import json
import random
import bpy
from mathutils import Vector

BASE = Path(__file__).resolve().parent
COL = bpy.data.collections.new('O05 地表')
bpy.context.scene.collection.children.link(COL)
RNG = random.Random(246)
GG = json.loads((BASE/'ground.json').read_text())
geometry = {}
materials = {}
def grade(x,y):
    station=(x+5)*.795+(y+4.4)*.606
    return .02227*(x-3)+.05791*(y-6)-.51938+.28*min(1,max(0,(-station-4)/8))
def side(s,n):
    return (-5+.795*s+.606*n, -4.4+.606*s-.795*n)
def material(name,color,variation=0,frequency=5):
    m=bpy.data.materials.new('O05 '+name); m.diffuse_color=(*color,1)
    bs=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=.85
    if variation:
        nt=m.node_tree; coord=nt.nodes.new('ShaderNodeTexCoord')
        noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=frequency;noise.inputs['Detail'].default_value=3.7
        nt.links.new(coord.outputs['Object'],noise.inputs['Vector'])
        colors=nt.nodes.new('ShaderNodeValToRGB'); colors.color_ramp.elements[0].position=.22;colors.color_ramp.elements[1].position=.79
        colors.color_ramp.elements[0].color=(*(v*(1-variation) for v in color),1)
        colors.color_ramp.elements[1].color=(*(min(1,v*(1+variation)) for v in color),1)
        nt.links.new(noise.outputs['Fac'],colors.inputs['Fac']);nt.links.new(colors.outputs['Color'],bs.inputs['Base Color'])
        bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.008
        nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    materials[name]=m
    return name
CURB=material('縁石',(.315,.303,.266),.32,13)
PAV=material('歩道の舗装',(.154,.146,.129),.32,31)
ROAD=material('側道のアスファルト',(.188,.180,.161),.30,41)
RED=material('赤褐色の路側舗装',(.36,.166,.144),.32,34)
GRASS=material('短い草と土',(.158,.162,.055),.82,7)
STEM=material('枝',(.075,.047,.025))
LEAF=[material(n,c,.80,27) for n,c in [('黄緑の刈込',(.21,.265,.055)),('緑の刈込',(.115,.185,.041)),('濃い刈込',(.073,.136,.032))]]
SILVER=material('波形柵の金属',(.48,.49,.46))
WHITE=material('白い塗装',(.79,.80,.77),.13,55)
POST=material('車止めの金属',(.46,.46,.47),.2,11)
ORANGE=material('反射帯',(.78,.13,.052))
YELLOW=material('点字ブロック',(.62,.43,.19),.25,30)
DARK=material('排水溝',(.053,.048,.04))
STRIPE=material('側道の白い塗料',(.82,.79,.70),.22,25)
def append(name,verts,faces,mat):
    vs,fs,ms,inds=geometry.setdefault(name,([],[],[],[])); off=len(vs); vs.extend(verts)
    if mat not in ms:ms.append(mat)
    mi=ms.index(mat)
    for f in faces:fs.append(tuple(off+i for i in f));inds.append(mi)
def pad(name,points,top,thick,mat):
    """平らな凸または凹の外周を、道路と同じ勾配で押し出す。"""
    pts=list(points); n=len(pts)
    area=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(pts,pts[1:]+pts[:1]))
    if area<0:pts.reverse()
    lo=[(x,y,grade(x,y)+top-thick) for x,y in pts];hi=[(x,y,z+thick) for x,y,z in lo]
    append(name,lo+hi,[tuple(reversed(range(n))),tuple(range(n,n*2))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],mat)
def surface(name,pts,z,mat):
    if sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(pts,pts[1:]+pts[:1]))<0:pts=list(reversed(pts))
    append(name,[(x,y,grade(x,y)+z) for x,y in pts],[tuple(range(len(pts)))],mat)
def strip(name,a,b,width,z,thick,mat):
    a,b=Vector(a),Vector(b);v=(b-a).normalized();nr=Vector((-v.y,v.x))*width/2
    pad(name,[a+nr,a-nr,b-nr,b+nr],z,thick,mat)
def sidequad(sa,sb,na,nb):
    return [side(sa,na),side(sb,na),side(sb,nb),side(sa,nb)]
def tube(name,a,b,r,mat,n=6):
    a,b=Vector(a),Vector(b); axis=(b-a).normalized();temp=Vector((0,0,1)) if abs(axis.z)<.92 else Vector((1,0,0))
    e=axis.cross(temp).normalized(); f=axis.cross(e)
    offs=[r*(e*math.cos(2*math.pi*i/n)+f*math.sin(2*math.pi*i/n)) for i in range(n)]
    append(name,[tuple(p+d) for p in (a,b) for d in offs],[tuple(reversed(range(n))),tuple(range(n,n*2))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],mat)
def above(p,z):return (*p,grade(*p)+z)
island=GG['island']['xy_m']
ISLAND_PAV=material('島の濃色の舗装',(.078,.075,.066),.47,66)
pad('島の歩道',island,.116,.15,ISLAND_PAV)
for ix,(a,b) in enumerate(zip(island,island[1:]+island[:1])):
    # 取付口は低い縁石、ふつうの歩道部分は天端が高い。
    strip('島の縁石',a,b,.15,.125 if ix not in (7,8,9,15,16) else .118,.16,CURB)
# AG・ALで道標の細い柱は色の異なる舗装補修跡の中央に立つ。
PATCH=material('舗装の補修跡',(.144,.136,.112),.46,38)
surface('小案内の舗装補修跡',[(-2.98,4.41),(-2.22,3.91),(-1.81,4.58),(-2.60,5.01)],.119,PATCH)
pad('温浴案内の脚元',[(-2.86,6.06),(-2.11,5.75),(-1.55,6.50),(-2.32,6.84)],.212,.096,CURB)
iron=material('歩道の鉄蓋',(.143,.096,.063),.52,54)
surface('歩道の丸い鉄蓋',[(-2.01+.33*math.cos(math.tau*j/18),.55+.33*math.sin(math.tau*j/18)) for j in range(18)],.121,iron)
# 西面は道標の後ろを歩ける舗装。土との境はAK・AHから拾った実際の斜線に沿わせる。
SOIL=material('草の間の赤土',(.204,.144,.085),.56,20)
PAVER=material('脚元の敷石',(.255,.242,.201),.43,18)
def bed_z(x,y):
    west=1.528-.700*(y-5)
    offset=(x-west)*.819
    edge_z=-.334+.082*(y-5)
    base=grade(x,y)+.19
    weight=max(0,1-abs(offset)/2.7)*max(0,min(1,(11-y)/2))
    return base+(edge_z-base)*weight
garden=GG['island_garden']['xy_m']
# ear clipping permits the slight indentations without a surface rising outside the soil edge.
from mathutils.geometry import tessellate_polygon
verts=[(x,y,bed_z(x,y)) for x,y in garden]
flat=[Vector((x,y,0)) for x,y in garden]
tris=tessellate_polygon([flat])
append('島の植え込み',verts,[tuple(tri) for tri in tris],SOIL)
for a,b in zip(garden,garden[1:]+garden[:1]):
    append('島の植え込み',[(*a,grade(*a)+.104),(*b,grade(*b)+.104),(*b,bed_z(*b)),(*a,bed_z(*a))],[(0,1,2,3)],SOIL)
edge_y=[2.17,2.35,3,4.5,5.5,7,8.8,9.19]
edge_xy=[(1.528-.700*(y-5),y) for y in edge_y]
for i,(a,b) in enumerate(zip(edge_xy,edge_xy[1:])):
    ao=(a[0]-1.15,a[1]);bo=(b[0]-1.15,b[1])
    append('島の西側歩行面',[(*ao,grade(*ao)+.119),(*a,bed_z(*a)-.004),(*b,bed_z(*b)-.004),(*bo,grade(*bo)+.119)],[(0,1,2),(0,2,3)],ISLAND_PAV)
    # 舗装縁の見切りは薄く、写真で見える継ぎ目に沿って幅を絞る。
    aa=(a[0]+.052,a[1]);bb=(b[0]+.052,b[1])
    append('土との見切り',[(*a,bed_z(*a)+.004),(*aa,bed_z(*aa)+.004),(*bb,bed_z(*bb)+.004),(*b,bed_z(*b)+.004)],[(0,1,2),(0,2,3)],CURB)
# 看板の三本脚周辺では土の頂部を上げ、脚元の四角い敷石に納める。
rim=[(1.16,5.67),(2.50,4.87),(4.42,5.03),(5.0,6.48),(4.19,8.35),(2.82,8.74),(.98,7.23)]
append('島の植え込み',[(*p,bed_z(*p)+.012) for p in rim]+[(2.84,6.85,-.03)],[(i,(i+1)%len(rim),len(rim)) for i in range(len(rim))],SOIL)
for x,y in [(3.055,8.10),(1.599,6.057),(4.11,5.90)]:
    u,v=.48,.43
    pts=[(x-u,y-v),(x+u,y-v),(x+u,y+v),(x-u,y+v)]
    low=[(*p,min(bed_z(*p)-.02,-.18)) for p in pts]
    hi=[(*p,-.105) for p in pts]
    append('丸太柱の敷石',low+hi,[(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],PAVER)
# 細く反り返る葉を自作した原画を、折れた面に三方向から配して株を作る。
lf=material('夏の下草',(.13,.21,.035));lm=materials[lf];nt=lm.node_tree
lb=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED');lt=nt.nodes.new('ShaderNodeTexImage')
lt.image=bpy.data.images.load(str(BASE/'artwork'/'ground_leaf_clumps.png'),check_existing=True);lt.image.pack()
nt.links.new(lt.outputs['Color'],lb.inputs['Base Color']);nt.links.new(lt.outputs['Alpha'],lb.inputs['Alpha']);lm.surface_render_method='DITHERED'
leaf_verts=[];leaf_faces=[];leaf_uv=[]
clusters=[(*p,.57 if j in (0,1,3,5,7) else .44,.41 if j in (0,1,3,5,7) else .28) for j,p in enumerate(GG['western_planting']['clumps_xy_m'])]
clusters += [(3.1,4.13,.38,.23),(3.60,3.32,.34,.20),(3.88,2.92,.33,.17),(4.27,2.89,.31,.16),(2.54,4.87,.38,.23),(3.31,4.53,.48,.29),(4.04,3.44,.37,.24)]
for index,(x,y,r,h) in enumerate(clusters):
    center=Vector((x,y,bed_z(x,y)+.014))
    for j in range(3):
        theta=j*math.pi/3+RNG.uniform(-.25,.25);dr=Vector((math.cos(theta),math.sin(theta),0));normal=Vector((-dr.y,dr.x,0))
        w=r*RNG.uniform(.81,1.09);ht=h*RNG.uniform(.88,1.12)
        pivot=center+normal*RNG.uniform(-.04,.04);tile=(index+j)%3
        low=[pivot-w*dr,pivot+.04*normal,pivot+w*dr]
        high=[p+Vector((0,0,ht))+(p-pivot)*.15 for p in low]
        offset=len(leaf_verts);leaf_verts+=low+high
        for col in (0,1):
            leaf_faces.append(tuple(offset+i for i in (col,col+1,col+4,col+3)))
            left=(tile+.5*col)/3;right=(tile+.5*(col+1))/3
            leaf_uv.append([(left,.002),(right,.002),(right,.998),(left,.998)])
mesh=bpy.data.meshes.new('島の西側の下草');mesh.from_pydata(leaf_verts,[],leaf_faces);mesh.update()
uv=mesh.uv_layers.new(name='UVMap')
for f,coords in zip(mesh.polygons,leaf_uv):
    for idx,coord in zip(f.loop_indices,coords):uv.data[idx].uv=coord
obj=bpy.data.objects.new('島の西側の下草',mesh);COL.objects.link(obj);mesh.materials.append(lm)
for s0,s1 in [(-18,-12),(-12,-4),(-4,35.55),(35.55,48)]:
    pad('側道の舗装',sidequad(s0,s1,.11,5.50),.001,.073,ROAD)
surface('赤茶色の側道',GG['red_band']['xy_m'],.008,RED)
# 南端で横断歩道へ降りる切下げ。駐車場への乗入れでも縁石を低くする。
sections=[(-18,8.45,.127),(-12,8.38,.127),(-5.9,8.27,.127),(-5.1,8.25,.035),(-2.65,8.23,.035),(-1.95,8.23,.127),(0,8.2,.127),(9,8.5,.127),(10,8.53,.04),(12.2,8.61,.04),(13,8.65,.127),(26,8,.127),(39,8.4,.127),(48,7.72,.127)]
for (sa,wa,ha),(sb,wb,hb) in zip(sections,sections[1:]):
    quad=[side(sa,5.55),side(sa,wa),side(sb,wb),side(sb,5.55)]
    verts=[above(p,h) for p,h in zip(quad,[ha,.127,.127,hb])]
    append('建物前の歩道',verts,[(0,1,2,3)],PAV)
    q=[side(sa,5.49),side(sa,5.65),side(sb,5.65),side(sb,5.49)]
    tops=[above(p,h+.006) for p,h in zip(q,[ha,ha,hb,hb])]
    bottoms=[above(p,-.014) for p in q]
    append('建物前の縁石',tops+bottoms,[(0,1,2,3),(4,7,6,5),(0,3,7,4),(1,5,6,2)],CURB)
for s in [-4.89,-4.57,-4.25,-3.93,-3.61,-3.29,-2.97]:
    surface('歩道の点字ブロック',sidequad(s,s+.30,5.65,6.23),.054,YELLOW)

for s in (-11,-2,18,27.5,37.6):
    surface('側道の排水蓋',sidequad(s-.27,s+.27,5.06,5.5),.011,DARK)
    for j in range(6):
        surface('側道の排水蓋',sidequad(s-.24+.086*j,s-.225+.086*j,5.065,5.49),.013,CURB)
# 白い段柵。支柱の頂部と上下の丸パイプを個別に成形。
def guard(name,coords,smooth=False):
    for start,end in zip(coords,coords[1:]):
        a,b=Vector(start),Vector(end); delta=b-a
        count=max(1,round(delta.length/(2.42 if smooth else 2.0)))
        for j in range(count+1):
            if j==0 and start!=coords[0]:continue
            p=a+delta*(j/count);tube(name,above(p,.124),above(p,.94 if smooth else 1.066),.035 if smooth else .029,SILVER if smooth else WHITE)
        if smooth:
            tube(name,above(a,.94),above(b,.94),.03,SILVER)
            tube(name,above(a,.34),above(b,.34),.021,SILVER)
            for j in range(count):
                for direction in [1,-1]:
                    prev=None
                    for t in [0,.25,.5,.75,1]:
                        p=a+delta*((j+t)/count)
                        z=.61+direction*.19*math.cos(math.pi*t)
                        now=above(p,z)
                        if prev:tube(name,prev,now,.013,SILVER,4)
                        prev=now
        else:
            for z in (.55,1.025):tube(name,above(a,z),above(b,z),.026,WHITE)
for run in GG['rails']:
    guard(run['name'],run['xy_m'],run['kind']=='wave')
# 案内所前と横断部の点字ブロック。
for line in GG['tactile']:
    for a,b in zip(line['xy_m'],line['xy_m'][1:]):
        strip('島の点字ブロック',a,b,.33,.137,.012,YELLOW)
# 止まれは側道を走行する方向から読む。路面の方位に合わせて自作の文字面を置く。
art=BASE/'artwork'/'ground_tomare.png'
im=bpy.data.images.load(str(art),check_existing=True);im.pack()
ink=material('止まれ',(.8,.78,.7));m=materials[ink];bs=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED')
tex=m.node_tree.nodes.new('ShaderNodeTexImage');tex.image=im
m.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color']);m.node_tree.links.new(tex.outputs['Alpha'],bs.inputs['Alpha'])
m.surface_render_method='DITHERED'
# 右向きは運転席から見て道路北側。画像の上端が南西を向く。
label=[side(13.55,3.82),side(13.55,2.82),side(2.58,2.82),side(2.58,3.82)]
mesh=bpy.data.meshes.new('側道の止まれ')
mesh.from_pydata([above(p,.014) for p in label],[],[(0,1,2,3)]);mesh.update();uv=mesh.uv_layers.new(name='UVMap')
for loop,uvcoord in zip(mesh.loops,[(0,0),(1,0),(1,1),(0,1)]):uv.data[loop.index].uv=uvcoord
obj=bpy.data.objects.new('側道の止まれ',mesh);COL.objects.link(obj);mesh.materials.append(m)
for j in range(12):
    s=2.35+j*1.01
    for mid in (1.67,4.64):
        surface('側道の減速表示',sidequad(s,s+.19,mid-.37,mid+.37),.012,STRIPE)
# 島で近くから見える刈り込みは、小さな葉の明暗と緑から黄緑への色幅を加える。
island_leaves=[]
for label,col in [('黄緑',(.155,.225,.032)),('緑',(.077,.136,.023)),('暗緑',(.052,.09,.014))]:
    key=material('島の刈込 '+label,col,.83,20);island_leaves.append(key);nt=materials[key].node_tree
    nodes=nt.nodes;link=nt.links.new;bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    coarse=next(n for n in nodes if n.type=='VALTORGB')
    coarse.color_ramp.elements[0].color=(col[0]*.145,col[1]*.19,col[2]*.25,1)
    texcoord=next(n for n in nodes if n.type=='TEX_COORD');flecks=nodes.new('ShaderNodeTexVoronoi')
    flecks.voronoi_dimensions='3D';flecks.inputs['Scale'].default_value=47;link(texcoord.outputs['Object'],flecks.inputs['Vector'])
    split=nodes.new('ShaderNodeValToRGB');split.color_ramp.elements[0].position=.43;split.color_ramp.elements[0].color=(.67,.69,.62,1)
    split.color_ramp.elements[1].position=.63;split.color_ramp.elements[1].color=(.24,.30,.17,1)
    link(flecks.outputs['Distance'],split.inputs[0]);mix=nodes.new('ShaderNodeMixRGB');mix.blend_type='OVERLAY';mix.inputs[0].default_value=.80
    link(coarse.outputs[0],mix.inputs[1]);link(split.outputs[0],mix.inputs[2]);link(mix.outputs[0],bs.inputs['Base Color'])
def clipped_bush(center,length,width,height,angle,color,base):
    x,y=center;a=math.radians(angle);ca,sa=math.cos(a),math.sin(a)
    # 刈り込みの上半分は緩く肩を落とす。裾をわずかに細くし、木ごとに輪郭を変える。
    rings=[];n=8
    for step,(factor,z) in enumerate([(.79,.06),(1,.46),(.92,.79),(.62,.97)]):
        ring=[]
        for k in range(n):
            th=2*math.pi*k/n; conv=lambda val:math.copysign(abs(val)**.74,val)
            w=conv(math.cos(th))*length/2*factor*RNG.uniform(.951,1.045);d=conv(math.sin(th))*width/2*factor*RNG.uniform(.951,1.045)
            px=x+w*ca-d*sa;py=y+w*sa+d*ca
            ground_z=bed_z(px,py)-.11 if base>.25 else grade(px,py)+base
            ring.append((px,py,ground_z+height*(z+RNG.uniform(-.028,.028))))
        rings.extend(ring)
    fs=[tuple(reversed(range(n))),tuple(range(3*n,4*n))]
    for j in range(3):
        for k in range(n):fs.append((j*n+k,j*n+(k+1)%n,(j+1)*n+(k+1)%n,(j+1)*n+k))
    append('刈り込みの低木',rings,fs,(island_leaves if base>.25 else LEAF)[color])
for p in GG['shrubs']:
    clipped_bush(p['xy_m'],*p['dimensions_m'],p['angle_from_east_deg'],p['palette'],p['base'])
# 歩道には植樹枡・低木だけを置く。高木はコースの植生から配置する。
for s0,s1 in [(14,21.4),(22.5,24.4),(28.2,36.3),(38.2,39.9),(46.2,48)]:
    surface('歩道の植樹枡',sidequad(s0,s1,5.7,6.78),.135,GRASS)
for s in (-7.55,-2.15,1.3):
    p=side(s,5.98)
    tube('歩道の車止め',above(p,.13),above(p,.97),.051,POST,8)
    tube('歩道の車止め',above(p,.82),above(p,.895),.053,ORANGE,8)
flowers=material('南側歩道の花壇',(.23,.26,.12))
fm=materials[flowers]; fbs=next(x for x in fm.node_tree.nodes if x.type=='BSDF_PRINCIPLED')
ft=fm.node_tree.nodes.new('ShaderNodeTexImage');ft.image=bpy.data.images.load(str(BASE/'artwork'/'ground_flowers.png'),check_existing=True);ft.image.pack()
fm.node_tree.links.new(ft.outputs['Color'],fbs.inputs['Base Color'])
flowerbed=[side(-12.3,5.7),side(-12.3,6.15),side(-7.8,6.15),side(-7.8,5.7)]
fmesh=bpy.data.meshes.new('南側歩道の花壇');fmesh.from_pydata([above(p,.142) for p in flowerbed],[],[(0,1,2,3)]);fmesh.update()
uv=fmesh.uv_layers.new(name='UVMap')
for loop,coord in zip(fmesh.loops,[(0,0),(0,1),(1,1),(1,0)]):uv.data[loop.index].uv=coord
fp=bpy.data.objects.new('南側歩道の花壇',fmesh);COL.objects.link(fp);fmesh.materials.append(fm)
for name,(verts,faces,mats,inds) in geometry.items():
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);COL.objects.link(obj)
    for mat in mats:mesh.materials.append(materials[mat])
    for poly,i in zip(mesh.polygons,inds):
        poly.material_index=i
        if name=='刈り込みの低木':poly.use_smooth=True
