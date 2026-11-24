"""小蓑毛の祠・庭木・草。build(row) は原点＝根元、手前＝+Y のメートル単位で作る。"""
from pathlib import Path
import math
import random
import zlib

import bpy
from mathutils import Vector

ART=Path(__file__).resolve().parents[1] / 'assets/landmarks/kominoge_around/textures'
TAU=2*math.pi


def material(name, color, picture=None, normal=None, alpha=False):
    key='T03_road_'+name
    existing=bpy.data.materials.get(key)
    if existing:
        return existing
    m=bpy.data.materials.new(key)
    m.diffuse_color=(*color,1)
    m.use_nodes=True
    tree=m.node_tree
    bs=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=.92
    if picture:
        tex=tree.nodes.new('ShaderNodeTexImage')
        tex.image=bpy.data.images.load(str(ART/f'road_{picture}.png'),check_existing=True)
        tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
        if alpha:
            compare=tree.nodes.new('ShaderNodeMath')
            compare.operation='GREATER_THAN'
            compare.inputs[1].default_value=.36
            tree.links.new(tex.outputs['Alpha'],compare.inputs[0])
            tree.links.new(compare.outputs[0],bs.inputs['Alpha'])
    if normal:
        tex=tree.nodes.new('ShaderNodeTexImage')
        tex.image=bpy.data.images.load(str(ART/f'road_{normal}.png'),check_existing=True)
        tex.image.colorspace_settings.name='Non-Color'
        n=tree.nodes.new('ShaderNodeNormalMap')
        n.inputs['Strength'].default_value=.68
        tree.links.new(tex.outputs['Color'],n.inputs['Color'])
        tree.links.new(n.outputs[0],bs.inputs['Normal'])
    return m


def wood(dark=False):
    return material('古木' if dark else '杉板',(.07,.043,.028) if dark else (.30,.155,.085))


def leaves(name):
    return material(name,{'clip':(.15,.23,.045),'copper':(.28,.135,.056)}[name],picture=name)


class Piece:
    def __init__(self,name):
        self.name=name
        self.v=[]; self.f=[]; self.uv=[]; self.slot=[]; self.mats=[];self.soft=[]

    def part(self,points,faces,mat,uv=None,smooth=False):
        off=len(self.v); self.v.extend(points)
        if mat not in self.mats:self.mats.append(mat)
        for i,f in enumerate(faces):
            self.f.append(tuple(off+k for k in f));self.slot.append(self.mats.index(mat));self.soft.append(smooth)
            self.uv.append(uv[i] if uv else [(points[k][0]+points[k][1],points[k][2]) for k in f])

    def face(self,points,mat,uv=None):
        self.part(points,[tuple(range(len(points)))],mat,[uv] if uv else None)

    def box(self,center,dims,mat):
        x,y,z=center;a,b,c=[q*.5 for q in dims]
        self.part([(x+s*a,y+t*b,z+u*c) for u in (-1,1) for t in (-1,1) for s in (-1,1)],
                  [(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)],mat)

    def rod(self,a,b,ra,rb,mat,n=6):
        a=Vector(a);b=Vector(b);axis=(b-a).normalized()
        tangent=axis.cross(Vector((0,0,1)))
        if tangent.length<.001:tangent=Vector((1,0,0))
        tangent.normalize();bit=axis.cross(tangent)
        vs=[tuple(pt+r*(math.cos(i*TAU/n)*tangent+math.sin(i*TAU/n)*bit))
            for pt,r in ((a,ra),(b,rb)) for i in range(n)]
        fs=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        if min(ra,rb)>=.02 or not any(key in mat.name for key in ('樹幹','細枝','竹稈')):
            fs += [tuple(reversed(range(n))),tuple(range(n,2*n))]
        self.part(vs,fs,mat)

    def shell(self,center,radii,profile,mat,rng,n=10,jitter=.035):
        x,y,z=center;rx,ry,h=radii
        vs=[];fs=[];uv=[]
        phase=rng.random()*TAU
        for j,(fraction,radius) in enumerate(profile):
            for i in range(n):
                a=phase+i*TAU/n
                rr=radius*(1+rng.uniform(-jitter,jitter))
                vs.append((x+rr*rx*math.cos(a),y+rr*ry*math.sin(a),z+h*fraction))
                if j:
                    k=(j-1)*n+i; kk=(j-1)*n+(i+1)%n
                    fs.append((k,kk,kk+n,k+n))
                    u=i/n*max(1.5,(rx+ry)*1.3)
                    u2=(i+1)/n*max(1.5,(rx+ry)*1.3)
                    uv.append(((u,h*profile[j-1][0]*.52),(u2,h*profile[j-1][0]*.52),(u2,h*fraction*.52),(u,h*fraction*.52)))
        a=(len(profile)-1)*n
        fs += [tuple(reversed(range(n))),tuple(range(a,a+n))]
        uv += [[(vs[i][0],vs[i][1]) for i in f] for f in fs[-2:]]
        self.part(vs,fs,mat,uv,True)

    def make(self,preview=False):
        me=bpy.data.meshes.new(self.name); me.from_pydata(self.v,[],self.f);me.update()
        ob=bpy.data.objects.new(self.name,me);bpy.context.collection.objects.link(ob)
        for mat in self.mats: me.materials.append(mat)
        layer=me.uv_layers.new(name='UVMap')
        for poly,slot,data,smooth in zip(me.polygons,self.slot,self.uv,self.soft):
            poly.material_index=slot;poly.use_smooth=smooth
            for idx,uv in zip(poly.loop_indices,data):layer.data[idx].uv=uv
        ob['preview_only']=preview
        return ob


def shrine(p):
    concrete=material('祠の根石',(.25,.24,.203)); aged=wood(True);board=wood()
    roof=material('亜鉛板',(.255,.273,.258));ridge=material('波と棟',(.30,.315,.305))
    p.box((0,0,.095),(1.32,1.50,.19),concrete)
    p.box((0,0,.221),(1.20,1.39,.062),aged)
    for x in (-.54,.54):
        for y in (-.64,.64):
            p.box((x,y,.844),(.092,.092,1.19),aged)
        for i in range(11):
            # Small color and depth deviations of the vertical boards remain visible in the side view.
            tone=[board,material('杉板明',(.34,.18,.103)),material('杉板陰',(.254,.136,.079))][(i*7+i//3)%3]
            p.box((x,-.56+i*.113,.818),(.040,.113,1.20),tone)
    p.box((0,-.64,.849),(1.13,.068,1.24),aged)
    p.box((0,.62,.298),(1.08,.12,.12),aged)
    p.box((0,-.32,.485),(.96,.37,.10),aged)
    for y in (-.65,.65):
        p.box((0,y,1.47),(1.34,.11,.12),aged)
        p.box((0,y,1.705),(.075,.075,.397),aged)
    for x in (-.55,.55):
        p.box((x,0,1.45),(.116,1.67,.115),aged)
    for side in (-1,1):
        e=side*.995
        points=[(0,-1,1.992),(e,-1,1.34),(e,1,1.34),(0,1,1.992)]
        # Roof has visible thickness, front and rear fascia and a corrugated skin.
        pts=[(x,y,z+dz) for dz in (-.04,0) for x,y,z in points]
        faces=[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
        p.part(pts,[f if side==-1 else tuple(reversed(f)) for f in faces],roof)
        for y in (-.98,.98):
            p.rod((0,y,1.962),(e,y,1.309),.049,.046,aged,4)
        for i in range(32):
            y=-.97+i*.062
            p.rod((0,y,1.995),(e,y,1.343),.010,.009,ridge,4)
    p.box((0,0,1.997),(.083,2.00,.046),ridge)
    cord=material('しめ縄',(.26,.217,.147))
    paper=material('紙垂',(.68,.65,.56))
    for i in range(6):
        x1=-.5+i/6;x2=-.5+(i+1)/6
        p.rod((x1,.685,1.335+.12*x1*x1),(x2,.685,1.335+.12*x2*x2),.010,.010,cord,4)
    for x in (-.33,-.09,.18,.40):
        z=1.334+.12*x*x
        p.face([(x-.012,.697,z),(x+.014,.697,z),(x+.009,.70,z-.047),(x+.025,.70,z-.047),(x+.012,.70,z-.096),(x-.017,.70,z-.085)],paper)


def wall(p,r):
    west=r['side']=='west'
    key='west_blocks' if west else 'east_stones'
    mat=material(key,(.30,.28,.23) if west else (.225,.215,.17),key,key+'_normal')
    stations=r['section'];dist=0
    repeat=(3.8,3.8) if west else (4,3)
    for (a,b),(c,d) in zip(stations,stations[1:]):
        length=math.dist(a[:2],c[:2])
        if length<.01: continue
        lo=dist/repeat[0];hi=(dist+length)/repeat[0]
        pts=[a,c,d,b];uv=[(lo,0),(hi,0),(hi,(d[2]-c[2])/repeat[1]),(lo,(b[2]-a[2])/repeat[1])]
        if not west:pts.reverse();uv.reverse()
        p.face(pts,mat,uv); dist+=length
    if 'plateau_xy' in r:
        p.face([(*xy,r['plateau_z']) for xy in r['plateau_xy']],material('祠前の土間',(.26,.244,.203)))


DOME=[(.0,.32),(.11,.76),(.36,1),(.66,.90),(.86,.59),(1,.12)]
CAP=[(0,.20),(.19,.82),(.45,1),(.79,.80),(1,.19)]


def card(p,origin,w,h,angle,mat,dy=.18):
    x,y,z=origin
    dx=w*.5*math.cos(angle);ddy=w*.5*math.sin(angle)
    ox=-math.sin(angle)*dy*h;oy=math.cos(angle)*dy*h
    pts=[(x-dx,y-ddy,z),(x+dx,y+ddy,z),(x+dx+ox,y+ddy+oy,z+h),(x-dx+ox,y-ddy+oy,z+h)]
    p.face(pts,mat,[(0,0),(1,0),(1,1),(0,1)])


def hedge(p,r,rng):
    w=r['width_m'];d=r['depth_m'];h=r['height_m']
    tall=r['id'].endswith('_tall')
    profile=[(0,.54),(.10,.77),(.32,.99),(.49,.97),(.68,.82),(.85,.58),(.96,.33),(1,.10)] if tall else DOME
    name='copper' if r['id'].endswith('_copper') else 'clip'
    loose=r['id'].endswith(('_bright','_copper','_gate','_center','_south'))
    # Central dark leaf mass stays below the sprays. Flat cut topiary keeps its full silhouette.
    factor=.72 if loose else 1
    p.shell((0,0,0),(w/2*factor,d/2*factor,h*factor),profile,leaves(name),rng,12 if loose else 16,.10 if loose else .045)
    tex='crown_red' if name=='copper' else 'broadleaf'
    mat=material(tex,(.18,.23,.08),tex,alpha=True)
    count=125 if tall or loose else 78
    for i in range(count):
        a=rng.random()*TAU
        pos=rng.uniform(.05,.98)
        for j in range(1,len(profile)):
            z0,r0=profile[j-1];z1,r1=profile[j]
            if pos<=z1:
                radius=r0+(r1-r0)*(pos-z0)/(z1-z0)
                break
        # A thin layer of individually textured twigs wraps around the clipped surface.
        if loose:
            x=math.cos(a)*w*.41*radius;y=math.sin(a)*d*.41*radius
            size=rng.uniform(.68,1.1)
            card(p,(x,y,h*pos*.90-.13),size,size*rng.uniform(.45,.78),a+rng.uniform(.2,2.7),mat,dy=rng.uniform(-.29,.29))
            continue
        card(p,(math.cos(a)*w*.503*radius,math.sin(a)*d*.503*radius,h*pos-.055),
             rng.uniform(.21,.46),rng.uniform(.12,.30),a+math.pi/2,mat,dy=rng.uniform(-.32,.08))


def tree(p,r,rng):
    h=r['height_m'];w=r['width_m'];shape=r['tree_shape']
    bark=material('樹幹',(.094,.074,.048)); twig=material('細枝',(.13,.114,.073))
    if shape=='bamboo':
        bamboo=material('竹の葉',(.20,.24,.07),'bamboo',alpha=True)
        stem=material('竹稈',(.15,.19,.075))
        for i in range(14):
            a=rng.random()*TAU;rad=w*rng.uniform(.04,.36)
            x,y=math.cos(a)*rad,math.sin(a)*rad
            height=h*rng.uniform(.73,1.0);px,py=x+math.cos(a)*.45,y+math.sin(a)*.45
            p.rod((x,y,0),(px,py,height*.82),.038,.018,stem,5)
            for j in range(4):
                v=a+j*1.53
                card(p,(px+.32*math.cos(v),py+.32*math.sin(v),height*(.34+j*.13)),w*.50,height*.26,v,bamboo,dy=.5)
        return
    if shape=='conifer':
        p.rod((0,0,0),(.07,.11,h*.96),h*.020,.012,bark,8)
        mat=material('針葉の房',(.12,.17,.073),'needles',alpha=True)
        for layer in range(11):
            t=layer/11;z=h*(.25+.71*t)
            for k in range(7):
                a=k*TAU/7+layer*.41+rng.uniform(-.16,.16)
                radius=w*(.50-.43*t)*rng.uniform(.76,1.08)
                u,v=math.cos(a),math.sin(a)
                e=(u*radius,v*radius,z+h*rng.uniform(-.042,.015))
                p.rod((.04,.07,z+.06*h),e,.025*(1-t*.7),.006,twig,4)
                for q in (.22,.63):
                    card(p,(e[0]*q,e[1]*q,e[2]-.045*h),radius*rng.uniform(.84,1.45),h*(.105-.04*t),
                         a+math.pi/2,mat,dy=-1.0)
        return
    pine=shape=='pine'; bare=shape=='bare';weeping=shape=='weeping'
    crown=material('広葉樹冠の房',(.17,.25,.094),'crown',alpha=True)
    needle=material('針葉の房',(.12,.17,.073),'needles',alpha=True)
    thick=h*(.029 if not bare else .021)
    low=(w*.025,-w*.023,h*(.16 if pine else .14))
    p.rod((0,0,0),low,thick,thick*.83,bark,8)
    for limb in range(4 if not pine else 3):
        angle=limb*2.4+rng.uniform(-.29,.29)
        horizontal=w*(.14 if limb==0 else .22)
        joint=(math.cos(angle)*horizontal,math.sin(angle)*horizontal,h*(.39+limb*.054))
        p.rod(low,joint,thick*rng.uniform(.38,.64),thick*.22,bark,6)
        for j in range(4 if not pine else 3):
            a=angle+(j-1.5)*.69+rng.uniform(-.20,.20)
            radius=w*(.095+.054*(3-j))
            z=h*((.41 if limb==0 else .54)+.095*j+.035*limb)
            end=(joint[0]+math.cos(a)*radius,joint[1]+math.sin(a)*radius,z)
            p.rod(joint,end,thick*.19,thick*.05,twig,5)
            for side in (-1,1):
                v=a+side*.63
                ex=end[0]+math.cos(v)*w*.105;ey=end[1]+math.sin(v)*w*.105
                ez=z+h*(.065 if not weeping else -.05)
                p.rod(end,(ex,ey,ez),thick*.071,.005,twig,4)
                if bare:continue
                for k in range(5 if not pine else 7):
                    az=v+k*2.4+rng.uniform(-.43,.43)
                    cw=w*rng.uniform(.35,.59);ch=h*rng.uniform(.14,.28)
                    if pine:ch*=.32
                    if weeping:ch*=1.23
                    x=ex+math.cos(az)*cw*.17;y=ey+math.sin(az)*cw*.17
                    card(p,(x,y,ez-ch*(.62 if weeping else .47)),cw,ch,az,needle if pine else crown,dy=rng.uniform(-.7,.7))


def grass(p,r,rng):
    mats=[material('草'+str(i),v) for i,v in enumerate([(.116,.167,.035),(.183,.228,.050),(.247,.263,.081),(.260,.230,.099)])]
    path=r['path']
    for a,b in zip(path,path[1:]):
        length=math.dist(a[:2],b[:2])
        for j in range(max(1,int(length*2.2))):
            t=rng.random();x=a[0]+(b[0]-a[0])*t+rng.uniform(-.16,.16)
            y=a[1]+(b[1]-a[1])*t;z=a[2]+(b[2]-a[2])*t-.02
            for _ in range(10 if r.get('overhang') else 5):
                angle=rng.random()*TAU;dx,dy=math.cos(angle),math.sin(angle)
                h=r['height_m']*rng.uniform(.32,1.0);lean=rng.uniform(.08,.32)
                w=rng.uniform(.007,.017) if r.get('overhang') else rng.uniform(.011,.027);xx=x+rng.uniform(-.12,.12);yy=y+rng.uniform(-.12,.12)
                if r.get('overhang'):
                    dx=-abs(dx); bend=(xx+dx*lean,yy+dy*lean,z+h*.3)
                    mat=rng.choice(mats[:2])
                    p.face([(xx-dy*w,yy+dx*w,z),(xx+dy*w,yy-dx*w,z),
                            (bend[0]+dy*w,bend[1]-dx*w,bend[2]),(bend[0]-dy*w,bend[1]+dx*w,bend[2])],mat)
                    p.face([(bend[0]-dy*w,bend[1]+dx*w,bend[2]),(bend[0]+dy*w,bend[1]-dx*w,bend[2]),
                            (bend[0]+dx*.17,bend[1]+dy*.17,z-.55*h)],mat)
                else:
                    p.face([(xx-dy*w,yy+dx*w,z),(xx+dy*w,yy-dx*w,z),(xx+dx*lean,yy+dy*lean,z+h)],rng.choice(mats))


def build(row):
    rng=random.Random(zlib.crc32(row['id'].encode()))
    p=Piece(row['id'])
    kind=row['kind']
    if kind=='wall':wall(p,row)
    elif kind=='shrine':
        shrine(p)
        # Measured spacing between east posts is 1.55 m. The front overhang is shallow.
        def along_ridge(y):
            if abs(y)<=.64: return y*.775/.64
            overhang=.135 if y>0 else .29
            return math.copysign(.775+(abs(y)-.64)*overhang/.36,y)
        p.v=[(x,along_ridge(y),z) for x,y,z in p.v]
    elif kind=='stone_pair':
        stone=material('小石造物',(.236,.24,.205))
        for x,h,w in ((-.185,.56,.13),(.15,.49,.15)):
            p.shell((x,0,0),(w,.12,h),[(0,.82),(.12,1),(.77,.75),(.95,.45),(1,.17)],stone,rng,8,.055)
    elif kind=='hedge':hedge(p,row,rng)
    elif kind=='tree':tree(p,row,rng)
    elif kind=='grass':grass(p,row,rng)
    elif kind=='hedge_strip':
        mat=material('細かい広葉小枝',(.13,.18,.055),'broadleaf',alpha=True)
        dense=leaves('clip')
        w=row['width_m'];d=row['depth_m'];h=row['height_m']
        for i in range(round(d/1.1)):
            yy=-d/2+(i+.5)*d/round(d/1.1)
            p.shell((0,yy,0),(w/2,.95,h*rng.uniform(.76,1)),[(0,.76),(.30,.98),(.8,.89),(1,.42)],dense,rng,7,.10)
            for _ in range(14):
                a=rng.uniform(0,TAU);rad=rng.uniform(.34,.56)
                card(p,(w*rad*math.cos(a),yy+rad*math.sin(a),h*rng.uniform(.30,.83)),.47,.34,a+math.pi/2,mat)
    else:raise ValueError(kind)
    if kind=='tree':
        top=max(v[2] for v in p.v)
        scale=row['height_m']/top
        p.v=[(x,y,z*scale) for x,y,z in p.v]
    return [p.make(row.get('preview_only',False))]
