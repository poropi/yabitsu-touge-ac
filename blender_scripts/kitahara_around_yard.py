"""宮ヶ瀬北原の製材所。植え込み・木材・車両・道沿いの設備は個々に移設できる。"""
from pathlib import Path
import math
import random

import bpy
from mathutils import Vector
from kominoge_around_roadside import Piece, card
from minoge_around_garden import mat as garden_material, summer_fork

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/kitahara_around'
WORK = ROOT / 'export/compare/kitahara_goal/around/work'
TAU = math.tau
COLORS = {
    '赤': (.54,.018,.013), '陰赤': (.29,.009,.008), '投函蓋': (.29,.066,.033),
    '墨': (.022,.025,.024), 'ゴム': (.026,.024,.022), '鉄': (.13,.145,.14),
    '錆鉄': (.16,.083,.044), '銀': (.40,.44,.42), '白鉄': (.64,.66,.61),
    '瓶緑': (.13,.33,.16), '瓶青': (.08,.22,.34), '瓶茶': (.38,.18,.066),
    '象牙': (.59,.53,.37), '作業黄': (.58,.40,.095), '窓': (.066,.119,.15),
    '布青': (.017,.132,.52), '布青影': (.018,.079,.32), '土': (.106,.075,.046),
    '草暗': (.080,.146,.035), '草緑': (.136,.247,.046), '若草': (.267,.347,.068),
    '樹皮': (.124,.076,.047), '樹皮明': (.175,.121,.075),
    '樹皮銀': (.226,.189,.145), '木口': (.36,.238,.139),
    '古木口': (.214,.157,.109), '割肌': (.34,.176,.083),
    '草土': (.118,.129,.049), '赤土': (.175,.104,.062),
}
def mat(name):
    key = '北原小物_' + name
    material = bpy.data.materials.get(key)
    if material:
        return material
    color = COLORS[name]
    material = bpy.data.materials.new(key)
    material.diffuse_color = (*color, 1)
    material.use_nodes = True
    bsdf = next(n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = (*color,1)
    bsdf.inputs['Roughness'].default_value = .84
    return material


def grain(material):
    nodes=material.node_tree.nodes
    if nodes.get('長い木目'):
        return
    links=material.node_tree.links
    coord=nodes.new('ShaderNodeTexCoord')
    scale=nodes.new('ShaderNodeVectorMath')
    scale.operation='MULTIPLY'
    scale.inputs[1].default_value=(8.0,9.0,1.7)
    links.new(coord.outputs['Object'],scale.inputs[0])
    noise=nodes.new('ShaderNodeTexNoise')
    noise.name='長い木目'
    noise.inputs['Scale'].default_value=3.2
    noise.inputs['Detail'].default_value=3.0
    links.new(scale.outputs[0],noise.inputs['Vector'])
    ramp=nodes.new('ShaderNodeValToRGB')
    tone=material.diffuse_color[:3]
    ramp.color_ramp.elements[0].position=.24
    ramp.color_ramp.elements[0].color=tuple(c*.16 for c in tone)+(1,)
    ramp.color_ramp.elements[1].position=.72
    ramp.color_ramp.elements[1].color=tuple(c*1.20 for c in tone)+(1,)
    links.new(noise.outputs['Fac'],ramp.inputs[0])
    shader=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    links.new(ramp.outputs[0],shader.inputs['Base Color'])


def leafy_forks(p,h,w,rng):
    # The high central canopy hangs down over the trunk. Secondary sprays fill the
    # join of each branch; their varying pitch retains glimpses through the crown.
    crown=garden_material('桜の夏葉',(.12,.22,.085),'crown',alpha=True)
    bark=mat('樹皮明')
    for j in range(17):
        a=j*2.399+rng.uniform(-.20,.20)
        r=w*rng.uniform(.18,.40)
        z=h*rng.uniform(.31,.71)
        x,y=math.cos(a)*r,math.sin(a)*r
        start=Vector((x*.19,y*.19,z*.82))
        joint=Vector((x*.56,y*.56,z+.22))
        tip=Vector((x,y,z+h*.04))
        p.rod(start,joint,h*.009,h*.0064,bark,5)
        p.rod(joint,tip,h*.0069,h*.0029,bark,5)
        for i in range(6):
            turn=a+i*1.77+rng.uniform(-.4,.4)
            at=tip+Vector((math.cos(turn)*w*.063,math.sin(turn)*w*.063,
                           h*rng.uniform(-.070,.055)))
            card(p,at,w*rng.uniform(.17,.31),h*rng.uniform(.10,.18),turn,crown,dy=rng.uniform(-.6,.7))
            sprig=garden_material('道際の小葉',(.12,.19,.046),'broadleaf',alpha=True)
            at=at+Vector((math.cos(turn)*w*.063,math.sin(turn)*w*.063,-h*rng.uniform(.03,.12)))
            card(p,at,w*rng.uniform(.10,.21),h*rng.uniform(.075,.13),turn+.36,sprig,dy=rng.uniform(-.6,.67))


def picture(name,filename,color,alpha=False):
    key='北原小物_'+name
    material=bpy.data.materials.get(key)
    if material:
        return material
    material=bpy.data.materials.new(key)
    material.diffuse_color=(*color,1)
    material.use_nodes=True
    nodes=material.node_tree.nodes
    shader=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Roughness'].default_value=.96
    texture=nodes.new('ShaderNodeTexImage')
    path=next(p for p in (ASSET/'textures'/filename,ASSET/'artwork'/filename,
                          WORK/filename) if p.exists())
    texture.image=bpy.data.images.load(str(path),check_existing=True)
    if not texture.image.packed_file:
        texture.image.pack()
    material.node_tree.links.new(texture.outputs['Color'],shader.inputs['Base Color'])
    if alpha:
        alpha_cut=nodes.new('ShaderNodeMath')
        alpha_cut.operation='GREATER_THAN'
        alpha_cut.inputs[1].default_value=.32
        material.node_tree.links.new(texture.outputs['Alpha'],alpha_cut.inputs[0])
        material.node_tree.links.new(alpha_cut.outputs[0],shader.inputs['Alpha'])
    return material


def log(p,rng,start,end,r0,r1,n=9,split=False):
    """切断面を別材にした樹皮付き木材。割り薪は断面の一部を平らに切る。"""
    a,b=Vector(start),Vector(end)
    axis=(b-a).normalized()
    u=axis.cross(Vector((0,0,1)))
    if u.length<.01:
        u=Vector((1,0,0))
    u.normalize()
    v=axis.cross(u)
    phase=rng.uniform(0,TAU)
    cross=[]
    for i in range(n):
        theta=phase+i*TAU/n
        radius=rng.uniform(.88,1.09)
        if split and i==0:
            radius=.16
        cross.append(radius*(math.cos(theta)*u+math.sin(theta)*v))
    # Bark UV follows the timber axis even when the log lies across the ground.
    skin=picture('皮付き材','yard_bark.png',(.13,.09,.055))
    ends=picture('年輪','yard_end.png',(.31,.20,.12))
    mid=a.lerp(b,.47)+u*r0*rng.uniform(-.07,.07)+v*r0*rng.uniform(-.07,.07)
    length=(b-a).length
    rows=[a,mid,b] if length>1.05 and not split else [a,b]
    radii=[r0,(r0+r1)*.525,r1] if len(rows)==3 else [r0,r1]
    pts=[[tuple(center+offset*radius) for offset in cross] for center,radius in zip(rows,radii)]
    phase_u=rng.uniform(.0,.99)
    for k in range(len(rows)-1):
        lo,hi=pts[k],pts[k+1]
        for i in range(n):
            other=(i+1)%n
            uv=[(phase_u+i/n,k*length/2),(phase_u+(i+1)/n,k*length/2),
                (phase_u+(i+1)/n,(k+1)*length/2),(phase_u+i/n,(k+1)*length/2)]
            color=mat('割肌') if split and i in (0,n-1) else skin
            p.face([lo[i],lo[other],hi[other],hi[i]],color,uv)
    capuv=[(.50+.46*vec.dot(u),.50+.46*vec.dot(v)) for vec in cross]
    p.face(pts[0][::-1],ends,capuv[::-1])
    p.face(pts[-1],ends,capuv)


def wood_border(p,rng):
    length=17.3
    # Ground enclosed by the cut logs is part of the planted bed itself.
    levels=[(-length*.5,.33,1.1),(-6.8,.48,1.56),(-2.8,.53,1.63),
            (2.0,.42,1.52),(6.3,.35,1.23),(length*.5,.24,.92)]
    verts=[]
    for y,h,w in levels:
        verts.extend([(-w,y,.012),(-w*.94,y,h),(w*.58,y,h+.06),(w,y,.015)])
    for j in range(len(levels)-1):
        base=j*4
        for i in range(3):
            p.face([verts[base+i],verts[base+i+1],verts[base+i+5],verts[base+i+4]],mat('草土' if i==1 else '土'))
    for i in range(31):
        y=-8.35+i*.55
        w=1.5-.42*(abs(y)/8.65)**2
        x=-w+rng.uniform(-.1,.1)
        z=rng.uniform(.25,.56)
        r=rng.uniform(.23,.34)
        log(p,rng,(x,y,0),(x+rng.uniform(-.06,.06),y,z),r,r*.91,n=8)
    # Additional stumps define the return at the mouth of the works.
    for x,y in [(-.42,8.43),(.24,8.38),(.75,8.24),(1.38,7.85)]:
        r=rng.uniform(.28,.43)
        log(p,rng,(x,y,0),(x+.02,y,rng.uniform(.32,.72)),r,r*.90,n=8)
    # Groundcover and tufts grow inside the bed; irregular clumps leave exposed cut faces.
    for _ in range(275):
        y=rng.uniform(-8.45,8.4)
        w=1.6-.57*(abs(y)/8.65)**2
        x=rng.uniform(-w*.88,w*.55)
        z=max(.24,.51-.235*(abs(y)/8.65)**1.5)
        h=rng.uniform(.15,.44)
        for k in range(3):
            az=rng.uniform(0,TAU);r=rng.uniform(.12,.31)
            dx,dy=math.cos(az),math.sin(az)
            b=rng.uniform(.02,.054)
            p.face([(x-dy*b,y+dx*b,z-.06),(x+dy*b,y-dx*b,z-.06),
                    (x+dx*r*.53,y+dy*r*.53,z+h),(x+dx*r,y+dy*r,z+h*.76)],
                   mat(rng.choice(('草暗','草緑','草緑','若草'))))
    blades=picture('垂れる草','yard_grass.png',(.12,.19,.046),alpha=True)
    vine=garden_material('道際の小葉',(.12,.19,.046),'broadleaf',alpha=True)
    for _ in range(425):
        y=rng.uniform(-8.4,8.4)
        w=1.6-.57*(abs(y)/8.65)**2
        x=rng.uniform(-w*1.02,w*.79)
        z=.40-.23*(abs(y)/8.65)**1.3
        h=rng.uniform(.37,.84)
        card(p,(x,y,z),rng.uniform(.43,1.12),h,rng.uniform(0,TAU),blades,dy=rng.uniform(-.63,.65))
    for i in range(195):
        y=rng.uniform(-8.25,8.25)
        w=1.6-.57*(abs(y)/8.65)**2
        x=rng.uniform(-w-.10,-w+.49)
        z=rng.uniform(.07,.32)
        card(p,(x,y,z),rng.uniform(.37,.88),rng.uniform(.30,.64),rng.uniform(0,TAU),vine,dy=rng.uniform(-.66,.53))



def board(p):
    p.box((0,-.035,.65),(.46,.065,1.21),mat('樹皮明'))
    p.box((0,-.042,.18),(.062,.064,.36),mat('樹皮'))
    p.face([(.223,.001,.064),(-.223,.001,.064),(-.223,.001,1.248),(.223,.001,1.248)],
           picture('監視カメラ案内','yard_sign.png',(.54,.47,.29)),[(0,0),(1,0),(1,1),(0,1)])


def vending(p):
    # +Y is the customer-facing side. Plain red enamel, logo-free sample bottles.
    for x in (-.424,.424):
        p.box((x,0,.055),(.16,.91,.11),mat('銀'))
        for y in (-.24,.24):
            p.box((x,y,.132),(.075,.08,.045),mat('墨'))
    p.box((0,0,1.052),(1.185,.659,1.80),mat('赤'))
    p.box((0,.34,1.057),(1.15,.036,1.79),mat('陰赤'))
    p.box((.005,.363,1.072),(1.10,.02,1.731),mat('赤'))
    p.box((.069,.378,1.465),(.86,.021,.812),mat('銀'))
    p.box((.069,.392,1.464),(.803,.010,.756),mat('窓'))
    for row in range(3):
        z=1.133+row*.239
        p.box((.068,.402,z+.016),(.796,.024,.032),mat('白鉄'))
        for i in range(8):
            x=-.28+i*.098
            color=('瓶緑','瓶茶','象牙','瓶青','白鉄','瓶青','瓶緑','瓶茶')[(i+row*3)%8]
            p.box((x,.404,z+.100),(.062,.018,.123),mat(color))
            p.box((x,.404,z+.171),(.027,.018,.021),mat('白鉄'))
    p.box((.06,.374,.889),(.84,.02,.271),mat('白鉄'))
    p.box((-.427,.377,.944),(.122,.029,.218),mat('墨'))
    p.box((-.427,.395,.973),(.079,.015,.069),mat('銀'))
    p.box((.086,.381,.493),(.687,.036,.166),mat('墨'))
    p.box((.086,.405,.544),(.654,.031,.056),mat('鉄'))


def bin_model(p):
    p.box((0,0,.26),(.281,.39,.52),mat('象牙'))
    p.box((0,0,.564),(.289,.402,.106),mat('白鉄'))
    for x in (-.066,.066):
        p.rod((x,.204,.572),(x,.210,.572),.043,.039,mat('墨'),9)


def hose_cabinet(p):
    # The February picture shows a full-height door and projecting lid.
    for x in (-.180,.180):
        p.box((x,0,.091),(.064,.21,.182),mat('錆鉄'))
    p.box((0,0,.633),(.465,.29,.90),mat('投函蓋'))
    p.box((0,.147,.635),(.434,.014,.837),mat('陰赤'))
    p.box((0,.157,.635),(.418,.015,.817),mat('投函蓋'))
    p.box((0,.002,1.092),(.485,.314,.032),mat('投函蓋'))
    p.box((-.168,.172,.674),(.018,.011,.051),mat('鉄'))


def private_box(p,rng):
    log(p,rng,(0,0,0),(0,0,.59),.23,.217,9)
    p.box((0,0,.752),(.43,.25,.31),mat('象牙'))
    p.box((0,.017,.918),(.46,.32,.025),mat('銀'))
    # A narrow slot is visible on the light-coloured box.
    p.box((0,.13,.855),(.247,.009,.017),mat('鉄'))


def stump_furniture(p,rng):
    for x,y,r,h in [(-.43,-.2,.40,.51),(.64,.1,.45,.53),(1.4,.45,.37,.59)]:
        log(p,rng,(x,y,0),(x-.04,y+.03,h),r,r*.78)
    # Thick slab with its waney edge across log rounds.
    log(p,rng,(.63,.16,.50),(.64,.17,.64),.76,.73,n=11)
    for y in (-.61,.58):
        log(p,rng,(-.94,y,0),(-.94,y,.22),.167,.17)
    p.box((-.94,0,.27),(.32,1.63,.10),mat('樹皮銀'))


def split_pile(p,rng):
    # Core and skin are made from the same timber palette. There is no painted picture of a pile.
    for row,count in [(0,61),(1,51),(2,41),(3,28),(4,18)]:
        for _ in range(count):
            z=.17+row*.257
            a=rng.uniform(-1.0,1.0);b=rng.uniform(-1,1)
            x=a*(2.65-row*.34)
            y=b*(1.96-row*.24)
            angle=rng.uniform(-1.6,1.6)
            length=rng.uniform(.35,1.13)
            along=Vector((math.cos(angle)*length,math.sin(angle)*length,rng.uniform(-.42,.43)))
            mid=Vector((x,y,z+rng.uniform(-.09,.09)))
            start=mid-along*.5;end=mid+along*.5
            start.z=max(.10,start.z);end.z=max(.10,end.z)
            radius=rng.uniform(.11,.33)
            log(p,rng,start,end,radius,radius*rng.uniform(.76,1.02),n=5,split=True)


def log_pile(p,rng):
    for layer,n in enumerate([6,5,3]):
        for j in range(n):
            y=(j-(n-1)/2)*.80+rng.uniform(-.19,.19)
            r=rng.uniform(.30,.48)
            x=rng.uniform(-.75,.75)
            length=rng.uniform(3.4,5.5)
            az=rng.uniform(-.39,.49)
            d=Vector((math.cos(az)*length,math.sin(az)*length,rng.uniform(-.24,.24)))
            center=Vector((x,y,.45+layer*.62))
            a,b=center-d*.5,center+d*.5
            log(p,rng,a,b,r,r*rng.uniform(.74,.95),n=10)
            if (j+layer)%3==0:
                at=a.lerp(b,.21)
                log(p,rng,at,at+Vector((-.16,.37,.44)),r*.52,r*.29,n=7)
    for x,y,r in [(-2,-2.7,.59),(1.4,2.8,.45),(2.3,-1.7,.62)]:
        log(p,rng,(x,y,r),(x+1.0,y+.22,r+.02),r,r*.83,n=11)


def near_logs(p,rng):
    for x,y,dx,dy,r in ((0,0,1.04,.19,.42),(1.41,-.78,.82,.42,.36),(-.84,.87,1.07,-.12,.47)):
        log(p,rng,(x,y,r),(x+dx,y+dy,r+.06),r,r*.81,n=10)
    for j in range(6):
        x=rng.uniform(-1.4,1.55);y=rng.uniform(.5,1.8)
        a=Vector((x,y,.38));b=a+Vector((rng.uniform(-.61,.64),rng.uniform(-.28,.31),rng.uniform(.20,.56)))
        log(p,rng,a,b,.22,.145,n=8)
        for k in range(3):
            az=TAU*k/3+rng.uniform(-.28,.28)
            c=b+Vector((math.cos(az)*.46,math.sin(az)*.46,rng.uniform(.15,.43)))
            log(p,rng,b,c,.115,.056,n=6)
            log(p,rng,c,c+Vector((math.cos(az)*.34,math.sin(az)*.34,rng.uniform(.05,.23))),.058,.019,n=5)
    # Tangled brown branch waste is visible between the nearest butt cuts and the
    # higher stock. Leave the bare track on its southern side clear.
    for i in range(32):
        x=rng.uniform(.68,4.9)
        y=rng.uniform(.45,2.38)
        az=rng.uniform(-1.44,1.28)
        length=rng.uniform(.49,1.27)
        z=.13+rng.random()*.50*(1-abs(x-2.8)/3.5)
        a=Vector((x,y,z))
        b=a+Vector((length*math.cos(az),length*math.sin(az),rng.uniform(.08,.52)))
        log(p,rng,a,b,.14,.083,n=6)
        k=a.lerp(b,rng.uniform(.35,.68))
        log(p,rng,k,k+Vector((-.28,math.sin(az+1.0)*.57,.29)),.082,.025,n=5)



def tarp_stack(p,rng):
    for y in (-.97,.97):
        p.box((0,y,.08),(3.84,.14,.16),mat('樹皮銀'))
    for i in range(5):
        for j in range(4):
            p.box(((j-1.5)*.78,0,.24+i*.22),(.772,2.98+rng.uniform(-.19,.13),.20),
                  mat(rng.choice(('木口','割肌','樹皮明'))))
    # Unequal folds hanging from the long side reveal the end grain near the ground.
    cross=[(-1.73,.23),(-1.61,.78),(-1.55,1.42),(-.87,1.58),(.22,1.62),
           (1.25,1.51),(1.62,1.26),(1.72,.56),(1.78,.29)]
    sections=[]
    for i in range(12):
        x=-1.79+i*.327
        sections.append([(x+rng.uniform(-.06,.06),y+rng.uniform(-.038,.042),
                          z+rng.uniform(-.08,.08)) for y,z in cross])
    for a,b in zip(sections,sections[1:]):
        for j in range(len(cross)-1):
            p.face([a[j],b[j],b[j+1],a[j+1]],mat('布青影' if j<2 else '布青'))
    for j in [1,5,10]:
        pts=sections[j]
        for a,b in zip(pts,pts[1:]):
            p.rod(Vector(a)+Vector((0,0,.025)),Vector(b)+Vector((0,0,.025)),.011,.011,mat('象牙'),4)


def wheels(p,half_width,axles,radius):
    for y in axles:
        for side in (-1,1):
            r=radius if isinstance(radius,float) else radius[y==axles[-1]]
            p.rod((side*(half_width-.20),y,r),(side*half_width,y,r),r,r,mat('ゴム'),10)
            p.rod((side*half_width,y,r),(side*(half_width+.011),y,r),r*.50,r*.43,mat('鉄'),8)


def truck(p):
    wheels(p,.844,[-1.26,1.24],.324)
    p.box((0,.05,.492),(1.45,4.36,.25),mat('鉄'))
    p.box((0,1.55,.858),(1.695,1.56,.55),mat('象牙'))
    # Tilted windscreen and narrow pillars define the cab-over profile.
    low=[(-.81,.85,1.09),(.81,.85,1.09),(.81,2.30,1.09),(-.81,2.30,1.09)]
    high=[(-.76,.92,1.95),(.76,.92,1.95),(.76,2.05,1.95),(-.76,2.05,1.95)]
    p.part(low+high,[(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat('窓'))
    p.box((0,1.485,1.965),(1.59,1.24,.07),mat('象牙'))
    for a,b in zip(low,high):
        p.rod(a,b,.05,.043,mat('象牙'),5)
    p.box((0,2.332,.76),(1.34,.04,.161),mat('墨'))
    for x in (-.59,.59):
        p.box((x,2.34,.918),(.29,.046,.124),mat('白鉄'))
    p.box((0,2.340,.543),(1.68,.07,.134),mat('銀'))
    p.box((0,-.79,.827),(1.68,3.10,.13),mat('樹皮銀'))
    for x in (-.81,.81):
        p.box((x,-.79,1.077),(.067,3.10,.417),mat('象牙'))
    for y,h in [(-2.30,.39),(.73,.98)]:
        p.box((0,y,.866+h/2),(1.68,.069,h),mat('象牙'))
    for x in (-.83,.83):
        for y in (-2.18,-.78,.58):
            p.box((x,y,1.085),(.04,.045,.40),mat('銀'))


def forklift(p):
    wheels(p,.57,[-.80,.76],[.273,.362])
    p.box((0,-.10,.49),(1.08,2.42,.37),mat('作業黄'))
    p.box((0,-.83,.80),(1.02,.87,.40),mat('作業黄'))
    p.box((0,-.27,.854),(.54,.48,.13),mat('墨'))
    p.box((0,-.50,1.04),(.53,.099,.40),mat('墨'))
    p.rod((.10,.21,.65),(.08,.17,1.20),.038,.032,mat('鉄'),6)
    p.rod((.08,.17,1.19),(.08,.17,1.229),.143,.143,mat('墨'),9)
    for x in (-.486,.486):
        for y in (-.68,.42):
            p.rod((x,y,.66),(x*.93,y-.04,2.08),.044,.038,mat('鉄'),5)
    p.box((0,-.14,2.104),(1.104,1.331,.086),mat('鉄'))
    for x in (-.383,.383):
        p.box((x,1.035,1.171),(.112,.123,2.19),mat('鉄'))
        p.box((x*.81,1.148,1.032),(.058,.078,1.79),mat('銀'))
    p.box((0,1.053,2.214),(.84,.129,.095),mat('鉄'))
    p.box((0,1.230,.469),(1.01,.098,.201),mat('鉄'))
    for x in (-.35,.35):
        p.box((x,1.252,.277),(.124,.082,.332),mat('鉄'))
        p.box((x,1.782,.109),(.14,1.068,.054),mat('鉄'))


# Ground anchors are triangulated at the named features, except the trunk group, back
# of the lorry and paired bins, whose centre offsets are estimated from their dimensions.
POSITIONS={
 'tree_south': (35.518135366,139.231208603), 'tree_center':(35.518170775,139.231216084),
 'tree_young':(35.518248238,139.231215987), 'tree_bush':(35.518194601,139.231210645),
 'border':(35.5181995,139.2312142), 'sign':(35.518242534,139.231185366),
 'south_wood':(35.518117017,139.231245776), 'vend':(35.518410325,139.231185987),
 'fork':(35.518356020,139.231287818), 'truck':(35.5183836,139.2313336),
 'stack':(35.518559601,139.231272746), 'sheet':(35.518518793,139.231267511),
 'near_logs':(35.518568171,139.231172718),
 'post':(35.518702049,139.231123233), 'stump':(35.51828954,139.231190436),
 'priv_post':(35.518423579,139.231232378),
}


def build(add):
    rng=random.Random(29653)
    def put(key,title,pos,heading,photos,notes,fn,collision=True):
        piece=Piece(title)
        fn(piece)
        obj=piece.make()
        add('yard_'+key,title,*pos,heading,[obj],collision,photos.split(),notes)
        for material in obj.data.materials:
            if any(t in material.name for t in ('樹皮','木口','割肌','古幹','滑らかな幹')):
                grain(material)
            if material.use_nodes:
                for n in material.node_tree.nodes:
                    if n.type=='TEX_IMAGE' and n.image and not n.image.packed_file:
                        n.image.pack()
    put('border','道沿いの切り株土留めと草',POSITIONS['border'],353,
        'k22_f k23_R yard_south k24_b','植え込み自体の盛土・草葉・前縁の短い丸太。丸太の本数は推定。',lambda p:wood_border(p,rng))
    for key,title,h,w,mature,photos in [
        ('tree_south','薪側の株立ちの木',5.85,5.13,True,'k22_R k22_f k23_R'),
        ('tree_center','中央の太い二股の木',7.24,7.83,True,'k22_f k23_R k24_b'),
        ('tree_young','看板脇の傾いた若木',4.65,3.75,False,'yard_south k23_f k24_b'),
        ('tree_bush','中央の低い植木',2.23,1.69,False,'yard_south k23_R k24_b')]:
        def make(p,h=h,w=w,mature=mature,key=key):
            summer_fork(p,h,w,mature,rng)
            leafy_forks(p,h,w,rng)
            # Feet grow into the raised bed; translate as a group, including foliage UV cards.
            for i,point in enumerate(p.v):
                v=Vector(point)
                v.z+=dict(tree_south=.30,tree_center=.49,tree_young=.34,tree_bush=.47)[key]
                if key=='tree_young':
                    v.x-=.14*min(v.z,2.6)
                p.v[i]=v
        put(key,title,POSITIONS[key],353,photos,'幹の分岐と樹冠を基準にした夏の姿。高さ・幅は写真から推定。',make)
    put('board','監視カメラ設置区域の立て札',POSITIONS['sign'],193,
        'yard_south k23_f k22_f','明瞭な縦1行を自作。薄い文字と最下段の所属は省略。',board)
    put('stump','広場入口の切り株と腰掛け',POSITIONS['stump'],353,'k23_f k24_b lane_back',
        '道に沿う厚板の腰掛けと輪切り材を並べた。',lambda p:stump_furniture(p,rng))
    put('woodchips','南の割った薪・端材の山',POSITIONS['south_wood'],81,'k21_f k22_R k23_b',
        '割面・樹皮、ばらばらの木口を立体化。本数と内部の積み方は推定。',lambda p:split_pile(p,rng))
    put('log_stack','北の丸太置場',POSITIONS['stack'],341,'k25_R k26_R vendor',
        '北側通路奥の太い丸太・短い根元を積み上げた。',lambda p:log_pile(p,rng))
    put('near_logs','北側通路の脇の太い丸太',POSITIONS['near_logs'],330,'k25_R k26_R vendor',
        '道端近くで独立して見える短い丸太。',lambda p:near_logs(p,rng))
    put('tarp','青いシートをかけた製材材',POSITIONS['sheet'],82,'k26_R k26_b post_near',
        '板材の上に裾のたるんだ青いシート。端と奥行は写真による推定。',lambda p:tarp_stack(p,rng))
    put('vending','道向きの赤い自動販売機',POSITIONS['vend'],266,'vendor vendor_reverse north_gate k24_f previous',
        '2025年の表と両側、前年写真の筐体は各1台。両側面は無地の赤。',vending)
    put('vending_unplaced','赤い自動販売機の予備部品',POSITIONS['vend'],266,'vendor vendor_reverse north_gate previous',
        '依頼の2台目の部品。両側の写真は1筐体で、配置対象から除外。',vending,False)
    # Along the machine front, increasing world north is viewer-left.
    for idx,pos in enumerate(((35.518417010,139.231179747),(35.518420111,139.231178593)),1):
        put(f'bin{idx}',f'空き容器の回収箱{idx}',pos,266,'vendor vendor_reverse k24_f',
            '灰色の箱、上部に二つの丸い口。幅と高さは自販機との比から推定。',bin_model)
    put('post','茂みの赤いホース格納箱形の設備',POSITIONS['post'],274,'winter_cabinet side_cabinet post post_near k26_f',
        '落葉期に角胴全面の点検扉と張り出す天板を確認。実際の内容物・文言は確認できず。',hose_cabinet)
    put('private','工場の切り株上の小型受箱',POSITIONS['priv_post'],270,'vendor k24_R',
        '淡色の受箱が切り株の上にあり、交差点寄りの赤箱とは別。',lambda p:private_box(p,rng))
    put('fork','黄土色のフォークリフト',POSITIONS['fork'],62,'yard_south k24_R lane_back',
        '前方の爪と門形の支柱、屋根、座席、太い前輪。写真は近い後輪側から。',forklift)
    put('truck','白い作業用トラック',POSITIONS['truck'],259,'k24_R entrance yard_south',
        'キャブ正面の交会点を基に荷台中央側へずらした。荷台の奥は見えないため平荷台で近似。',truck)
