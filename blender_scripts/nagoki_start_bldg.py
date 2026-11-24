"""名古木交差点 O06。blender -b --python-exit-code 1 --python blender_scripts/nagoki_start_bldg.py
保存した制作元を撮るには末尾に -- --render a,b,... を付ける。
"""
import argparse
import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'assets/landmarks/nagoki_start_bldg'
W=ROOT/'export/compare/nagoki/start/obj05_bldg/work'
ART=A/'artwork'
def load(name):return json.loads((A/name).read_text())
def write(name,value):(A/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def linear(x):
    s=int(x,16)/255
    return s/12.92 if s<=.04045 else ((s+.055)/1.055)**2.4
PAINT={
 'pale_roof':('aaa9a5','pale_grey_roof',2.2),'mosaic':('9c7660','brown_mosaic',1.9),'tile':('dddeda','white_ceramic',1.7),
 'smoketile':('7d6960','grey_brown_tile',2.1),'roof':('69665f','roof_tiles',3.3),
 'sash':('657576','sash_curtain',0),'lace':('778583','sash_lace',0),'smoke':('455259','sash_smoke',0),
 'french':('677b76','white_transom',0),'fan':('bcbeb2','condenser',0),'glassrail':('768a90','smoked_railing',0),
 'blind':('62615a','shutter',0),'tower':('80716e','tower_name',0),'shopglass0':('676e68','shopglass0',0),'shopglass1':('676e68','shopglass1',0),'shopglass2':('676e68','shopglass2',0),'posters':('75959a','office_posters',0),
 'lip':('b99577',None,0),'wall':('b09780',None,0),'soffit':('d4c2a4',None,0),'dark':('48453e',None,0),
 'silver':('a5a9a4',None,0),'white':('e5e4dc',None,0),'ivory':('d6d3c2',None,0),'foundation':('aaa69c',None,0),
 'door':('81776d',None,0),'slate':('63717f',None,0),'vender':('c0c4c5','drinks',0),'clinic':('4d868d','animal_clinic',0),'iron':('515453',None,0),'bronze':('66615b',None,0),'redroof':('996150',None,0),
 'petwall':('ad8d78',None,0),'mint':('5b9485',None,0),'skyblue':('1687b2',None,0),
 'aiyellow':('d9a53e',None,0),'aiblue':('4a5685',None,0),'aihood':('536175',None,0),
 'office_yellow':('e4ac40',None,0),'office_blue':('415e99',None,0),'office_roof':('546d80',None,0),
 'aiwall':('b4c3d8','aiens_siding',1.60),'airoofedge':('3f5367',None,0),
 'plum':('795c59',None,0),'pale':('c4b8b0',None,0),'cream':('d8d0ae',None,0),
 'orange':('c78b67',None,0),'ochre':('e4ad4d',None,0),'blue':('22427c',None,0)}
def material(key):
    m=bpy.data.materials.get(key)
    if m:return m
    color,file,_=PAINT[key]
    m=bpy.data.materials.new(key);rgba=(*[linear(color[i:i+2]) for i in (0,2,4)],1)
    m.diffuse_color=rgba;m.use_nodes=True;bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=rgba;bs.inputs['Roughness'].default_value=.81
    bs.inputs['Specular IOR Level'].default_value=.23
    if file:
        tex=m.node_tree.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(ART/(file+'.png')),check_existing=True)
        m.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
        if key.startswith('shop_'):m.node_tree.links.new(tex.outputs['Alpha'],bs.inputs['Alpha'])
    return m
def col(name):
    c=bpy.data.collections.new(name);bpy.context.scene.collection.children.link(c);return c
class Shape:
    """部材の頂点を棟ごとの直交座標で記述し、意味のまとまりごとに1物体として保存。"""
    def __init__(self,b,collection):
        self.b=b;self.col=collection;self.group='本体'
        t=math.radians(b['azimuth_from_east_deg']);self.u=Vector((math.cos(t),math.sin(t)));self.v=Vector((-self.u.y,self.u.x))
        self.o=Vector(b['origin_xy_m']);self.base=b['base_z_m'];self.parts={}
    def world(self,pt):
        x,y,z=pt;xy=self.o+self.u*x+self.v*y
        return (xy.x,xy.y,self.base+z)
    def face(self,points,skin,uv=None):
        g=self.parts.setdefault(self.group,[]);g.append(([self.world(p) for p in points],skin,uv))
    def box(self,x0,x1,y0,y1,z0,z1,skin):
        if min(x1-x0,y1-y0,z1-z0)<=0: raise ValueError((self.b['key'],self.group,x0,x1,y0,y1,z0,z1))
        a,b,c,d=(x0,y0),(x1,y0),(x1,y1),(x0,y1)
        for s,e in [(a,b),(b,c),(c,d),(d,a)]:self.plane(s,e,z0,z1,skin)
        self.face([(*p,z1) for p in (a,b,c,d)],skin)
        self.face([(*p,z0) for p in (d,c,b,a)],skin)
    def plane(self,a,b,lo,hi,skin):
        self.face([(*a,lo),(*b,lo),(*b,hi),(*a,hi)],skin)
    def beam(self,a,b,width,skin):
        u=Vector(b)-Vector(a);u.normalize()
        n=u.cross(Vector((0,0,1)))
        if n.length<.01:n=Vector((1,0,0))
        n.normalize();m=u.cross(n);r=width/2
        aa=[Vector(a)+r*(s*n+t*m) for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        bb=[q+(Vector(b)-Vector(a)) for q in aa]
        self.face(aa[::-1],skin);self.face(bb,skin)
        for i in range(4):j=(i+1)%4;self.face([aa[i],aa[j],bb[j],bb[i]],skin)
    def solid(self,points,lo,hi,skin):
        p=[Vector((x,y,0)) for x,y in points]
        if sum(a.x*b.y-b.x*a.y for a,b in zip(p,p[1:]+p[:1]))<0:p.reverse()
        for a,b in zip(p,p[1:]+p[:1]):self.plane(a.xy,b.xy,lo,hi,skin)
        for tri in tessellate_polygon([p]):
            q=[p[i] for i in tri];self.face([(*i.xy,hi) for i in q],skin);self.face([(*i.xy,lo) for i in reversed(q)],skin)
    def finish(self):
        for group,faces in self.parts.items():
            verts=[];idx=[];polys=[];uvs=[];lookup={};names=[]
            for pts,skin,uv in faces:
                poly=[]
                for p in pts:
                    q=tuple(round(float(n),6) for n in p)
                    if q not in lookup:lookup[q]=len(verts);verts.append(q)
                    poly.append(lookup[q])
                polys.append(poly)
                if skin not in names:names.append(skin)
                idx.append(names.index(skin));w=PAINT[skin][2]
                if uv is None:
                    if w:
                        tangent=Vector(pts[1])-Vector(pts[0]);tangent.normalize()
                        normal=tangent.cross(Vector(pts[-1])-Vector(pts[0]));normal.normalize()
                        up=normal.cross(tangent)
                        uv=[(Vector(p).dot(tangent)/w,Vector(p).dot(up)/w) for p in pts]
                    else:uv=[(0,0),(1,0),(1,1),(0,1)][:len(pts)]
                uvs.extend(uv)
            name=self.b['key']+' '+group;mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],polys);mesh.update()
            for k in names:mesh.materials.append(material(k))
            for p,i in zip(mesh.polygons,idx):p.material_index=i
            layer=mesh.uv_layers.new(name='面の絵')
            layer.uv.foreach_set('vector',[v for pair in uvs for v in pair])
            obj=bpy.data.objects.new(name,mesh);self.col.objects.link(obj);obj['棟']=self.b['name']
def hip(s,x0,x1,y0,y1,z,rise,skin='roof',gable=False):
    # 軒裏・破風と棟を分け、間口より奥行きが長いときは棟も90度回す。
    s.box(x0,x1,y0,y1,z-.16,z,'ivory')
    a,b,c,d=(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z);dx=x1-x0;dy=y1-y0
    if dx>=dy:
        inset=0 if gable else min(dy*.47,dx*.43);r=(x0+inset,(y0+y1)/2,z+rise);t=(x1-inset,r[1],r[2])
        quads=[[a,b,t,r],[b,c,t],[c,d,r,t],[d,a,r]]
    else:
        inset=0 if gable else min(dx*.47,dy*.43);r=((x0+x1)/2,y0+inset,z+rise);t=(r[0],y1-inset,r[2])
        quads=[[a,b,r],[b,c,t,r],[c,d,t],[d,a,r,t]]
    for ps in quads:s.face(ps,'cream' if gable and len(ps)==3 else skin)
    s.beam(r,t,.10,'bronze')
def railing(s,a,b,z,height,metal,spacing=.85,thin=False):
    start,end=Vector(a),Vector(b);vec=end-start;n=max(1,round(vec.length/spacing));th=.045 if thin else .075
    for i in range(n+1):
        p=start+vec*(i/n)
        if thin:
            # 遠目の縦格子は直交する二面。逆光時にも幅が残る。
            for ax in [Vector((1.,0)),Vector((0,1.))]:
                s.plane(p-ax*th/2,p+ax*th/2,z,z+height,metal)
        else:s.beam((*p,z),(*p,z+height),th,metal)
    for zz in [z+.10,z+height]:s.beam((*start,zz),(*end,zz),th,metal)
def stairs(s,x,y,w,dep,levels,step):
    # 折り返し外階段。傾斜した側壁と各段の踏面を同じ勾配でつなぐ。
    s.group='外階段'
    for level in range(levels-1):
        z=.18+level*step
        for j in range(2):
            x0=x+j*w*.5;z0=z+j*.5*step
            y0,y1=(y,y+dep) if j==0 else (y+dep,y)
            for i in range(8):
                a=y0+(y1-y0)*i/8;b=y0+(y1-y0)*(i+1)/8;h=z0+(i+1)*step/16
                s.face([(x0,a,h),(x0+w*.5,a,h),(x0+w*.5,b,h),(x0,b,h)],'soffit')
                s.plane((x0,a),(x0+w*.5,a),h-step/16,h,'wall')
            a=(x0 if j==0 else x0+w*.5,y0,z0);b=(a[0],y1,z0+.5*step)
            s.beam((a[0],a[1],a[2]+.96),(b[0],b[1],b[2]+.96),.11,'lip')
            s.face([a,b,(b[0],b[1],b[2]+.96),(a[0],a[1],a[2]+.96)],'mosaic')
            s.face([(x0,y0,z0-.10),(x0+w*.5,y0,z0-.10),(x0+w*.5,y1,z0+step*.50-.10),(x0,y1,z0+step*.50-.10)],'soffit')
        s.box(x,x+w,y+dep,y+dep+.75,z+step*.5-.16,z+step*.5,'soffit')
        s.box(x,x+w,y+dep+.60,y+dep+.75,z+step*.5,z+step*.5+1,'mosaic')
        s.box(x,x+w,y-.8,y,z+step-.18,z+step,'soffit')
def utopia_stair(s,step,height):
    # 西側から撮った写真と正面の同じ角を照合。外側は短い上り、
    # 内側は一つ下の共用廊下へ戻る長い上り。踊り場の全幅で折り返す。
    s.group='外階段'
    outer,divider,inner=-2.72,-1.38,.10
    front,turn,short_end,long_end,rear=5.50,6.96,7.88,9.98,10.88

    def flight(x0,x1,y0,y1,z0,z1,count):
        for i in range(count):
            a=y0+(y1-y0)*i/count
            b=y0+(y1-y0)*(i+1)/count
            low=z0+(z1-z0)*i/count
            high=z0+(z1-z0)*(i+1)/count
            tread=[(x0,a,high),(x1,a,high),(x1,b,high),(x0,b,high)]
            s.face(tread if b>a else tread[::-1],'soffit')
            left,right=((x0,a),(x1,a)) if b>a else ((x1,a),(x0,a))
            s.plane(left,right,low,high,'wall')
        bottom=[(x0,y0,z0-.16),(x1,y0,z0-.16),(x1,y1,z1-.16),(x0,y1,z1-.16)]
        s.face(bottom[::-1] if y1>y0 else bottom,'soffit')

    def side_wall(y0,y1,z0,z1):
        # 同じ断面を端から端まで通し、斜めの区間も両面と上端を閉じる。
        for x,reverse in [(outer,True),(outer+.13,False)]:
            face=[(x,y0,z0-.17),(x,y1,z1-.17),(x,y1,z1+1.10),(x,y0,z0+1.10)]
            s.face(face[::-1] if reverse else face,'mosaic')
        for dz,skin in [(1.10,'lip'),(-.17,'soffit')]:
            face=[(outer,y0,z0+dz),(outer+.13,y0,z0+dz),
                  (outer+.13,y1,z1+dz),(outer,y1,z1+dz)]
            s.face(face if dz>0 else face[::-1],skin)

    s.box(divider-.08,divider+.08,turn+.10,long_end,-.18,height-.23,'wall')
    for storey in range(1,4):
        level=.20+step*storey
        landing=level-.58
        flight(divider,inner,long_end,turn,level-step,landing,13)
        flight(outer+.13,divider,turn,short_end,landing,level,4)
        s.box(outer,inner,front,turn,landing-.17,landing,'soffit')
        s.box(outer,divider,short_end,long_end,level-.17,level,'soffit')
        s.box(outer,inner,long_end,rear,level-.17,level,'soffit')
        s.box(outer,inner,front,front+.14,landing,landing+1.10,'mosaic')
        s.box(outer,inner,rear-.13,rear,level,level+1.10,'mosaic')
        for y0,y1,lo,hi in [(front,turn,landing,landing),(turn,short_end,landing,level),
                             (short_end,rear,level,level)]:
            side_wall(y0,y1,lo,hi)
        # 踊り場正面の縦の見切り。バルコニーと同じ淡い縁を使う。
        s.box(-1.04,-.91,front-.022,front,landing-.17,landing+1.10,'lip')
    s.box(outer,inner,long_end,rear,.02,.20,'soffit')
    s.group='最上階の踊り場と張り出す庇'
    s.box(outer-.04,inner,front-.05,rear+.04,height-.23,height,'mosaic')
    s.box(outer+.04,inner-.05,front+.03,rear-.04,height-.28,height-.23,'soffit')

def brown(s,L,D,H,n,detail):
    low=n==3;front=1.38;back=D-1.1;step=(H-.30)/n
    s.group='外壁';s.box(.10,L-.10,front,back,-.32,H-.22,'mosaic')
    s.group='廊下とバルコニーの奥の壁'
    for y in [front-.006,back+.006]:s.plane((.105,y),(L-.105,y),.105,H-.23,'wall')
    s.group='深い軒と床';s.box(-.10,L+.10,-.04,D+.04,H-.34,H,'mosaic');s.box(.02,L-.02,.05,D-.04,H-.39,H-.32,'soffit')
    if not detail:return
    for i in range(n):
        z=.20+i*step
        s.group='バルコニー床と腰壁'
        s.box(0,L,0,front+.04,z-.15,z+.045,'lip');s.box(0,L,back-.04,D,z-.15,z+.045,'lip')
        for yy in [0,D-.14]:
            s.box(0,L,yy,yy+.14,z+.025,z+1.09,'mosaic')
            s.box(.015,L-.015,yy-.012,yy+.153,z+1.07,z+1.12,'lip')
        for x in [2.00,5.72,9.36,12.72] if not low else [i*L/7 for i in range(1,7)]:
            for yy in [-.031,D+.012]:
                s.plane((x-.055,yy),(x+.07,yy),z+.085,z+1.09,'lip')
                s.plane((x+.07,yy),(x+.115,yy),z+.085,z+1.09,'bronze')
        for x in [.015,L-.13]:
            s.box(x,x+.12,0,front,z+.02,z+1.1,'mosaic');s.box(x,x+.12,back,D,z+.02,z+1.1,'mosaic')
        count=6 if low else 4
        for j in range(count):
            cx=(j+.50)*L/count
            s.group='引違い戸と戸境'
            s.plane((cx-.91,front-.012),(cx+.91,front-.012),z+.055,z+2.1,'lace' if (j+i)%3==0 else 'sash')
            s.plane((cx+.42,back+.015),(cx-.42,back+.015),z+.06,z+2.09,'door')
            s.plane((cx+1.12,back+.017),(cx+.61,back+.017),z+1.1,z+1.75,'smoke')
            if 0<j<count:
                x=j*L/count;s.box(x-.035,x+.035,.37,front-.01,z+.05,z+1.93,'ivory')
            s.group='室外機と取付金具'
            if low and j%3!=1:continue
            cx=(.52 if j==0 else (L-.48 if j==count-1 else (L*.50-.43 if j==1 else L*.50+.45))) if not low else cx+1.10
            y=.41 if j in (0,count-1) and not low else 1.01
            s.box(cx-.32,cx+.32,y,y+.29,z+1.96,z+2.47,'ivory')
            s.plane((cx-.315,y-.008),(cx+.315,y-.008),z+1.98,z+2.45,'fan')
            for dx in [-.23,.23]:s.beam((cx+dx,y+.20,z+2.47),(cx+dx,y+.20,z+step-.16),.031,'silver')
        if not low:
            s.group='物干し金具と衛星アンテナ'
            for xx in [1.37,3.17,6.73,10.56,12.94]:
                s.beam((xx,.59,z+step-.20),(xx,.59,z+1.92),.032,'silver')
            if i==0:
                mid=Vector((L*.815,.32,z+1.40));points=[]
                for a in range(16):
                    t=2*math.pi*a/16;points.append(tuple(mid+Vector((.226*math.cos(t),.06*math.sin(t),.208*math.sin(t)))))
                for j in range(16):s.face([tuple(mid+Vector((0,.042,0))),points[j],points[(j+1)%16]],'white')
                s.beam((mid.x,.49,z+.92),(mid.x,.41,mid.z),.038,'silver')
        s.group='妻の額縁窓';x=L-.084;cy=front+1.31
        for xx,sg in [(x,1),(.084,-1)]:
            s.box(min(xx,xx+sg*.12),max(xx,xx+sg*.12),cy-1.13,cy+1.13,z+.85,z+2.18,'lip')
            xp=xx+sg*.135;s.plane((xp,cy-.92),(xp,cy+.92),z+1.02,z+2.01,'sash' if i%2 else 'lace')
    s.group='細柱と雨樋'
    for x in [.09,L-.09]:
        for y in [.13,D-.12]:s.box(x-.043,x+.043,y-.043,y+.043,.10,H-.12,'bronze')
    for y in [back-.18]:s.beam((L+.01,y,.14),(L+.01,y,H-.12),.10,'bronze')
    if low:
        stairs(s,-2.05,D-4.46,2.06,2.95,n,step)
        x0,x1=-2.48,-.28;y0,y1=D-3.23,D-.38
        roof=[(x0,y0,H-1.18),(x1,y0,H-1.18),(x1,y1,H+.05),(x0,y1,H+.05)]
        for xx in (x0+.12,x1-.13):
            s.box(xx,xx+.10,y0+.11,y0+.22,.12,H-1.19,'bronze')
        for floor in range(1,3):
            zz=.18+floor*step
            s.box(-2.05,.01,D-5.26,D-5.13,zz-.12,zz+1.02,'mosaic')
            s.box(-2.05,-1.92,D-5.14,D-4.57,zz-.12,zz+1.02,'mosaic')
        s.face(roof,'redroof')
        for a,b in zip(roof,roof[1:]+roof[:1]):s.beam(a,b,.15,'lip')
    else:
        utopia_stair(s,step,H)
        s.group='屋上アンテナ';cx=10.77;cy=5.56
        s.beam((cx,cy,H),(cx,cy,H+6.20),.106,'iron')
        for k in range(3):
            a=k*2*math.pi/3;dx=.19*math.cos(a);dy=.19*math.sin(a)
            s.box(cx+dx-.055,cx+dx+.055,cy+dy-.055,cy+dy+.055,H+4.20,H+6.35,'silver')
            s.beam((cx+dx*9,cy+dy*9,H),(cx,cy,H+3.8),.043,'iron')
def white(s,L,D,H,detail):
    s.group='白タイルの外壁';s.box(.05,L-.05,.76,D,-.3,H,'tile')
    s.box(.05,L-.05,.05,.76,6.96,H,'tile')
    s.box(0,L,-.09,1.03,2.87,3.25,'tile');s.box(0,L,-.13,.85,6.82,6.96,'ivory')
    if not detail:return
    s.group='車庫のシャッターと壁灯'
    for x0,x1 in [(0,.44),(L-.44,L)]:s.box(x0,x1,0,.78,0,2.93,'tile')
    s.plane((.42,.70),(L-.42,.70),.04,2.80,'blind')
    for x in [.23,L-.23]:s.box(x-.045,x+.045,-.045,0,1.85,2.16,'white')
    s.group='二階の引違い戸と縦格子'
    for frac,w in zip([.16,.43,.81],[1.9,1.92,2.09]):
        x=L*frac;s.plane((x-w/2,.738),(x+w/2,.738),3.28,6.35,'french')
    railing(s,(.07,-.064),(L-.07,-.064),3.25,1.08,'white',.141,True)
    for x in [.07,L-.07]:railing(s,(x,-.06),(x,.74),3.25,1.08,'white',.18,True)
    s.group='三階と店側の窓'
    for x in [L*.29,L*.69]:
        s.plane((x-.92,.038),(x+.92,.038),7.94,9.25,'sash')
        s.box(x-.94,x+.94,-.04,.05,7.89,7.94,'white')
    for i in [1,2]:
        z=3.6 if i==1 else 7.78
        for y,width in [(D*.33,2.45),(D*.80,1.58)]:
            s.box(-.085,.06,y-width/2-.08,y+width/2+.08,z-.05,z+1.55,'white')
            s.plane((-.093,y+width/2),(-.093,y-width/2),z+.04,z+1.46,'sash')
            s.box(-.22,.03,y-width/2-.12,y+width/2+.12,z-.075,z,'silver')
            if i==2:s.plane((-.094,y+width/2+.05),(-.094,y-width/2-.05),z-.51,z-.082,'silver')
    s.group='室外機と露出管'
    for x in [L*.10,L*.84]:
        s.box(x-.34,x+.34,-.25,.078,6.96,7.42,'ivory');s.plane((x-.33,-.26),(x+.33,-.26),6.98,7.40,'fan')
        s.beam((x+.31,-.023,7.42),(x+.31,-.023,H-.42),.05,'white')
    for y in [.30,D-.38]:s.beam((-.02,y,.12),(-.02,y,H-.39),.078,'silver')
    s.group='屋上の横手すりと塔屋'
    for a,b in [((.32,.28),(L-.32,.28)),((L-.32,.28),(L-.32,D-.32)),((L-.32,D-.32),(.32,D-.32)),((.32,D-.32),(.32,.28))]:
        railing(s,a,b,H, .85,'silver',1.52)
        for j in range(1,4):s.beam((*a,H+j*.17),(*b,H+j*.17),.026,'silver')
    s.box(L*.36,L*.81,D*.42,D*.70,H,H+2.37,'tile')
    s.box(L*.33,L*.85,D*.40,D*.72,H+2.32,H+2.60,'white')
    s.plane((L*.40,D*.42-.01),(L*.78,D*.42-.01),H+.25,H+2.28,'lace')
    s.plane((L*.36-.01,D*.69),(L*.36-.01,D*.45),H+.25,H+2.28,'sash')
    x=L-.35;y=.60;s.beam((x,y,H),(x,y,H+2.46),.095,'iron');s.beam((x,y,H+2.46),(x-1.84,y,H+2.46),.11,'iron')
    s.beam((x-1.82,y,H+2.42),(x-1.82,y,H+2.15),.033,'iron')
    s.box(x-1.89,x-1.78,y-.055,y+.055,H+2.02,H+2.18,'aiyellow')
def dark_apartment(s,L,D,H,detail):
    p=[(round((Vector(q)-s.o).dot(s.u),3),round((Vector(q)-s.o).dot(s.v),3)) for q in s.b['outline_xy_m']]
    core=s.b['core_polygon_uv_m']
    s.group='段状の住棟';s.solid(core,-.40,H-.19,'smoketile')
    s.group='軒と階ごとの床';s.solid(core,H-.21,H,'soffit');s.solid(p,H-.145,H-.095,'bronze')
    if not detail:return
    count=6;step=(H-.31)/count
    for i in range(count):
        z=.20+i*step
        s.group='段違いのバルコニー床';s.solid(p,z-.15,z+.08,'smoketile')
        for idx in range(len(p)):
            a=Vector(p[idx]);b=Vector(p[(idx+1)%len(p)]);length=(b-a).length
            n=max(1,round(length/5.4));along=(b-a).normalized();inside=Vector((along.y,-along.x))
            for bay in range(n):
                aa=a+(b-a)*bay/n;bb=a+(b-a)*(bay+1)/n
                if i==count-1:
                    outer0=aa+(bb-aa)*.65
                    for start,end,mat in [(aa,outer0,'glassrail'),(outer0,bb,'soffit')]:
                        v0=start+inside*1.48;v1=end+inside*1.48
                        s.face([(*start,H-.16),(*end,H-.16),(*v1,H-.035),(*v0,H-.035)],mat)
                    s.beam((*aa,H-.14),(*bb,H-.14),.055,'iron')
                if length<2.5:
                    s.group='タイル腰壁';s.plane(aa,bb,z+.07,z+1.13,'smoketile');continue
                sill=aa+(bb-aa)*.72
                s.group='タイル腰壁';s.plane(sill,bb,z+.07,z+1.14,'smoketile')
                s.group='ガラス手すり';s.plane(aa,sill,z+.17,z+.99,'glassrail')
                s.plane(aa,bb,z+1.10,z+1.16,'iron')
                s.plane(aa,aa+along*.047,z+.14,z+1.15,'iron')
                s.group='奥の掃き出し窓'
                # 東端の壁面と長い南東壁までの引込み量は異なる。
                off=inside*1.11
                s.plane(aa+(bb-aa)*.08+off,aa+(bb-aa)*.85+off,z+.15,z+2.30,'smoke')
    s.group='塔屋と棟名';s.box(7.9,11.2,1.85,5.47,H,H+4.47,'smoketile')
    s.plane((7.94,1.839),(11.17,1.839),H+.25,H+4.25,'tower')
    s.beam((10.18,4.64,H+4.47),(10.18,4.64,H+6.69),.045,'silver')
    s.group='塔屋の屋上設備'
    s.beam((10.25,4.65,H+5.84),(11.43,4.61,H+6.37),.038,'iron')
    for dx in [0,.28,.55,.82]:s.beam((10.35+dx,4.29,H+5.91+dx*.42),(10.35+dx,4.95,H+5.91+dx*.42),.025,'iron')
    s.group='国道側の階段';stairs(s,44.6,14.1,2.5,3.1,6,step)
def sign(s,x,y,w,h,z,art,depth=.12):
    s.box(x,x+w,y,y+depth,z,z+h,'white');s.plane((x,y-.014),(x+w,y-.014),z,z+h,art)
def flag(s,x,y,z,art,angle=0):
    s.beam((x,y,z),(x,y,z+3.05),.045,'silver')
    u=Vector((math.cos(angle),math.sin(angle)));a=Vector((x,y));p=[a+u*i*.21+Vector((-u.y,u.x))*v for i,v in enumerate((0,.028,-.052,.012))]
    for j in range(3):
        s.face([(*p[j],z+.73),(*p[j+1],z+.73),(*p[j+1],z+2.91),(*p[j],z+2.91)],art,[(j/3,0),((j+1)/3,0),((j+1)/3,1),(j/3,1)])
def pet(s,L,D,H,detail):
    s.group='国道側の店舗';s.box(0,L,0,D,-.6,H-.45,'petwall')
    s.box(-.10,L+.10,-.11,D+.11,H-.52,H-.12,'aihood');s.box(-.1,L+.1,-.11,D+.11,H-.12,H,'mint')
    s.group='屋上の犬の看板';size=8.3;hh=3.75
    s.box(L-size,L,.04,size,H,H+hh,'white')
    if not detail:return
    s.plane((L-size,.026),(L,.026),H,H+hh,'shop_pet_roof_ja');s.plane((L+.014,.04),(L+.014,size),H,H+hh,'shop_pet_roof')
    s.plane((L,size+.014),(L-size,size+.014),H,H+hh,'shop_pet_roof');s.plane((L-size-.014,size),(L-size-.014,.04),H,H+hh,'shop_pet_roof_ja')
    for j in range(4):
        for x,y in [(L-size+size*(j+.5)/4,-.4),(L+.39,size*(j+.5)/4)]:
            s.beam((min(L,x),max(.04,y),H+hh-.1),(x,y,H+hh+.25),.033,'silver')
    s.group='ガラス戸と上階の連窓'
    for j in range(13):s.plane((L*j/13+.06,-.02),(L*(j+1)/13-.06,-.02),H-2.37,H-.88,'lace' if j%3 else 'sash')
    for j in range(12):
        if j<9:s.plane((L*j/12+.085,-.024),(L*(j+1)/12-.085,-.024),.12,3.45,'shopglass'+str(j%3))
    s.plane((L+.006,4.04),(L+.006,D-.11),.07,H-.55,'white')
    for j in range(2,15):
        y=D*j/15
        s.plane((L+.011,y),(L+.011,y+1.22),H-2.41,H-.85,'sash')
        s.box(L,L+.05,y-.22,y+.14,.08,H-.42,'petwall')
        s.plane((L+.016,y+.07),(L+.016,y+1.18),.42,2.65,'french' if j<11 else 'blind')
    s.group='壁の犬と店舗の庇'
    s.plane((L+.016,.38),(L+.016,3.72),H-5.79,H-2.04,'shop_pet_wall')
    s.box(L-.08,L+.11,.30,3.82,H-.84,H-.63,'aihood')
    s.plane((.65,-.028),(L*.50,-.028),H-3.65,H-2.53,'shop_pet_front')
    s.box(.2,L*.83,-.73,.04,3.45,4.11,'bronze');s.plane((.21,-.745),(L*.83,-.745),3.45,4.11,'shop_pet_canopy')
    s.box(.38,.79,-.71,-.33,.02,3.46,'skyblue')
    s.group='のぼりと駐車案内'
    for j in range(5):flag(s,4.9+j*2.45,-2.05,.02,'shop_pet_flag',1.93+j*.08)
    for j in range(13):
        y=D*(j+.16)/13;s.plane((-.011,y+1.82),(-.011,y),H-2.36,H-.88,'lace')
    s.group='入口の脇の飲料自販機'
    s.box(L+.04,L+.87,.62,1.60,.05,1.93,'white')
    s.plane((L+.879,.64),(L+.879,1.58),.09,1.90,'vender')
    s.plane((.45,-.027),(1.39,-.027),4.04,4.38,'clinic')
    # 道路に直角の案内板は ab・at の下の両角の交会で店舗西端より約10m西。
    corners=[]
    for point in [(-146.88,41.50),(-145.49,44.97)]:
        d=Vector(point)-s.o;corners.append(Vector((d.dot(s.u),d.dot(s.v))))
    a,b=corners
    for f in [.08,.87]:
        q=a+(b-a)*f;s.beam((*q,-.23),(*q,3.05),.12,'silver')
    s.plane(a,b,2.79,8.11,'shop_pet_pylon')
    shift=Vector((-.12,.01));s.plane(b+shift,a+shift,2.79,8.11,'shop_pet_pylon')
def office(s,L,D,H,detail):
    s.group='水色の横張りと青灰色の屋根'
    eave=H-1.36
    s.box(0,L,0,D,0,eave,'aiwall')
    # 国道側は上の縁から手前へ倒れる。薄い軒先と軒裏を分ける。
    low=[(-.30,-.65,eave),(L+.30,-.65,eave),(L+.30,D+.14,eave),(-.30,D+.14,eave)]
    high=[(.02,.28,H-.09),(L-.02,.28,H-.09),(L-.02,D-.02,H-.09),(.02,D-.02,H-.09)]
    for i in range(4):
        j=(i+1)%4
        s.face([low[i],low[j],high[j],high[i]],'office_roof')
    s.face(low[::-1],'ivory')
    s.box(.02,L-.02,.28,D-.02,H-.09,H,'airoofedge')
    if not detail:return
    s.group='黄色帯と窓列'
    left,right=L*.125,L*.865
    s.box(left,right,-.04,.002,H*.35,H*.495,'office_yellow')
    # 横帯は中央の窓列の間を横切り、両端に横張りが残る。
    divisions=[left,L*.26,L*.54,L*.76,right]
    for i,(a,b) in enumerate(zip(divisions,divisions[1:])):
        panes=2 if i in (0,3) else 3
        for j in range(panes):
            x=a+(b-a)*j/panes+.04
            end=a+(b-a)*(j+1)/panes-.04
            s.plane((x,-.049),(end,-.049),H*.50,eave-.09,'posters' if i in (1,2) else 'french')
            s.plane((x,-.049),(end,-.049),.15,H*.34,'french')
    for a,b in [(L*.018,left-.17),(right+.39,L-.51)]:
        s.plane((a,-.018),(b,-.018),H*.58,eave-.08,'french')
        s.plane((a,-.019),(b,-.019),.69,H*.31,'sash')
    for x in divisions[1:-1]:
        s.box(x-.34,x+.34,-.08,.04,.10,eave,'office_blue')
    for i in range(3):
        y=(i+.35)*D/3;s.plane((-.013,y+1.15),(-.013,y),H*.63,H-.90,'sash')
        s.plane((-.014,y+1.05),(-.014,y),.73,H*.38,'sash')
    s.group='独立社名板とのぼり'
    a=Vector((4.42,-3.14));b=Vector((5.38,-9.33))
    u=(b-a).normalized();normal=Vector((-u.y,u.x))*.09
    for frac in [.10,.90]:
        q=a+(b-a)*frac;s.beam((*q,.01),(*q,3.89),.10,'ivory')
    s.plane(a,b,3.05,4.06,'shop_aiens');s.plane(b+normal,a+normal,3.05,4.06,'shop_aiens')
    for lo in (3.05,4.06):
        s.face([(*a,lo),(*b,lo),(*(b+normal),lo),(*(a+normal),lo)],'ivory')
    flag(s,8.25,-10.6,.05,'shop_aiens_flag',.70)
def house(s,L,D,H,detail):
    k=s.b['key'];big=k=='S2';skin='pale' if big else ('cream' if k in ['S3','S4'] else 'wall')
    s.group='基礎と外壁'
    # 国道から南へ下る道沿い。大きい家の後ろは下屋となり、主屋根は奥行きの約3分の2。
    deep=D*.69 if big else D;wall=H-(2.55 if big else 1.24)
    s.box(0,L,0,deep,0,.28,'foundation');s.box(0,L,0,deep,.28,wall*.52,'plum' if big else skin)
    s.box(0,L,0,deep,wall*.52,wall,skin)
    s.group='屋根と軒';hip(s,-.45,L+.45,-.48,deep+.48,wall,H-wall,'roof' if k!='S5' else 'redroof')
    if big:
        s.box(.6,L-.92,deep,D,.15,3.09,'plum');hip(s,.3,L-.62,deep-.22,D+.32,3.09,.70,'roof')
    if not detail:return
    s.group='通り側の窓と玄関'
    for j in range(5 if big else 3):
        x=L*([.26,.34,.42,.515,.81][j] if big else (j+.63)/3);ww=(.48 if j<4 else 1.32) if big else 1.38
        s.plane((x-ww/2,-.018),(x+ww/2,-.018),wall*.63,wall*.84,'smoke')
        if j!=1:s.plane((x-.48,-.020),(x+.48,-.020),.85,2.02,'sash')
    s.plane((L*.25,-.027),(L*.25+.89,-.027),.18,2.23,'door')
    for j in range(2):
        y=deep*(j+.5)/2
        s.plane((L+.015,y-.68),(L+.015,y+.68),wall*.60,wall*.83,'sash')
    if big:
        s.box(L*.73,L*.96,-.78,0,wall*.48,wall*.68,'pale');s.box(L*.74,L,-.80,.01,wall*.665,wall*.685,'bronze')
        s.box(L*.875,L+.03,-.88,.27,.06,2.54,'pale');hip(s,L*.85,L+.12,-.98,.42,2.54,.58,'roof',True)
        s.box(-.24,L*.25,-1.03,.05,2.35,2.48,'bronze')
    else:
        s.box(L*.11,L*.83,-.75,.03,2.26,2.39,'bronze')
    for x in [.1,L-.10]:s.beam((x,-.08,.12),(x,-.08,wall),.07,'bronze')
def south(s,L,D,H,detail):
    brown_end=s.b['key']=='S6'
    wall=H-(1.16 if brown_end else 2.43)
    s.group='妻壁と勾配屋根'
    s.box(0,L,0,D,0,wall,'plum' if brown_end else 'ivory')
    if brown_end:
        x0,x1=-.36,L+.36;y0,y1=-.30,D+.24
        a,b,c,d=(x0,y0,wall),(x1,y0,wall),(x1,y1,wall),(x0,y1,wall)
        r=(x0+.71,4.18,H-.19);t=(x1-.91,4.18,H)
        for q in ([a,b,t,r],[c,d,r,t],[d,a,r],[b,c,t]):s.face(q,'roof')
        s.beam(r,t,.10,'bronze')
    else:
        hip(s,-.32,L+.32,-.40,D+.40,wall,H-wall,'pale_roof',True)
    if not detail:return
    if brown_end:
        s.plane((3.77-.84,-.02),(3.77+.84,-.02),4.41,5.08,'sash')
        s.plane((1,-.02),(2.12,-.02),1.02,2.05,'smoke')
    else:
        s.plane((L+.014,.64),(L+.014,2.22),1.1,2.12,'sash')
        s.plane((L+.014,3.30),(L+.014,4.93),.78,2.16,'sash')
        s.plane((.70,-.014),(2.91,-.014),.15,2.24,'door')
        for y in [D*.39,D*.5,D*.61]:
            s.plane((L+.33,y-.19),(L+.33,y+.19),wall+.20,wall+.70,'smoke')
        s.box(L-.015,L+.97,1.2,D-1.3,2.04,2.18,'slate')
def north(s,L,D,H,detail):
    key=s.b['key'];tone='white' if key in ('N6','N9') else ('cream' if key=='N8' else 'wall')
    p=[]
    for xy in s.b['outline_xy_m']:
        d=Vector(xy)-s.o;p.append((d.dot(s.u),d.dot(s.v)))
    s.group='通りから見える壁と屋根'
    if key=='N6':
        s.solid(p,-.25,H-.36,tone);s.solid(p,H-.37,H,'white')
    elif key=='N8':
        s.solid(p,-.25,H-.26,tone);s.solid(p,H-.27,H,'lip')
    else:
        rise=1.55;s.box(.12,L-.12,.12,D-.12,-.22,H-rise,tone)
        hip(s,-.36,L+.36,-.38,D+.38,H-rise,rise,'slate' if key=='N9' else 'bronze',key=='N7')
    if not detail:return
    for j in range(len(p)):
        a,b=Vector(p[j]),Vector(p[(j+1)%len(p)]);along=b-a
        if along.length<3.35:continue
        n=max(1,round(along.length/4.0));orth=Vector((-along.y,along.x)).normalized()
        # 台帳外周の向きに依存せず、開口面を外側へ置く。
        if orth.dot((a+b)*.5-Vector((L*.5,D*.5)))<0:orth.negate()
        if key in ('N7','N9'):continue
        for i in range(n):
            q=a+along*((i+.21)/n)+orth*.02;e=a+along*((i+.73)/n)+orth*.02
            s.plane(q,e,H-2.05,H-.72,'french' if key=='N6' else 'sash')
    if key in ('N7','N9'):
        for j in range(2):
            x=L*(j+.53)/2;s.plane((x-.79,.10),(x+.79,.10),H-3.18,H-1.94,'sash')
            y=D*(j+.55)/2;s.plane((L-.10,y-.7),(L-.10,y+.7),H-3.18,H-1.94,'smoke')
    if key=='N6':
        d=Vector((-83.62,74.11))-s.o;x,y=d.dot(s.u),d.dot(s.v)
        s.box(x-.16,x+.16,y-.12,y+.12,H-1.47,H-1.12,'ivory')
def camera(sc,studio,name,xyz,angle,pitch,fov,ortho=0):
    c=bpy.data.cameras.new(name);c.clip_end=2000;obj=bpy.data.objects.new(name,c);studio.objects.link(obj);obj.location=xyz
    if ortho:c.type='ORTHO';c.ortho_scale=ortho
    else:
        h,p=map(math.radians,(angle,pitch));vec=(math.sin(h)*math.cos(p),math.cos(h)*math.cos(p),math.sin(p))
        obj.rotation_euler=Vector(vec).to_track_quat('-Z','Y').to_euler()
        c.sensor_fit='VERTICAL';c.sensor_height=24;c.lens=12/math.tan(math.radians(fov)/2)
    return obj
def make_studio(meta):
    sc=bpy.context.scene;studio=col('比較撮影専用');world=bpy.data.worlds.new('夏の昼光');sc.world=world;world.use_nodes=True
    tree=world.node_tree;new=tree.nodes.new;link=tree.links.new
    bg=next(n for n in tree.nodes if n.type=='BACKGROUND');bg.inputs[0].default_value=(.83,.89,1,1);bg.inputs[1].default_value=.73
    sk=new('ShaderNodeBackground');tex=new('ShaderNodeTexCoord');sep=new('ShaderNodeSeparateXYZ');link(tex.outputs['Generated'],sep.inputs[0])
    ramp=new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.64,.77,.92,1);ramp.color_ramp.elements[1].position=.67;ramp.color_ramp.elements[1].color=(.19,.42,.81,1)
    link(sep.outputs[2],ramp.inputs[0]);link(ramp.outputs[0],sk.inputs[0]);mx=new('ShaderNodeMixShader')
    link(new('ShaderNodeLightPath').outputs['Is Camera Ray'],mx.inputs[0]);link(bg.outputs[0],mx.inputs[1]);link(sk.outputs[0],mx.inputs[2])
    link(mx.outputs[0],next(n for n in tree.nodes if n.type=='OUTPUT_WORLD').inputs[0])
    sun=bpy.data.lights.new('南東の日光','SUN');sun.energy=2.25;sun.angle=.07
    o=bpy.data.objects.new(sun.name,sun);studio.objects.link(o);o.rotation_euler=Vector((-.50,.49,-.86)).to_track_quat('-Z','Y').to_euler()
    for v in meta['views']:camera(sc,studio,'写真 '+v['key'],v['xyz_m'],v['heading'],v['pitch'],v['vfov'])
    a=meta['aerial'];camera(sc,studio,'写真 top',[*a['center_xy'],145],0,0,0,a['width_m'])
    for k,h in [('北',0),('東',90),('南',180),('西',270)]:
        rad=math.radians(h);camera(sc,studio,'写真 '+k,(-104+230*math.sin(rad),22+230*math.cos(rad),57),(h+180)%360,-13,40)
    sc.camera=bpy.data.objects['写真 d'];sc.render.engine='CYCLES';sc.cycles.samples=5;sc.cycles.use_denoising=True
    sc.cycles.max_bounces=3;sc.cycles.transparent_max_bounces=16
    sc.view_settings.view_transform='Standard';sc.view_settings.exposure=.27
    sc.render.resolution_x=1500;sc.render.resolution_y=1000;sc.render.image_settings.file_format='PNG'
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.region_3d.view_location=(-52,43,3);area.spaces.active.region_3d.view_distance=42
            area.spaces.active.region_3d.view_rotation=Vector((-.55,.80,-.18)).to_track_quat('-Z','Y')
            area.spaces.active.overlay.show_extras=False;area.spaces.active.shading.color_type='TEXTURE'
def build(meta,outline):
    import runpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system='METRIC'
    for path in ART.glob('shop_*.png'):PAINT[path.stem]=('ffffff',path.stem,0)
    table=load('buildings.json');builders={'brown':lambda *a:brown(*a[:-1],4,a[-1]),'low':lambda *a:brown(*a[:-1],3,a[-1]),'white':white,'dark':dark_apartment,'pet':pet,'office':office,'house':house,'north':north,'south':south}
    if (A/'west.py').exists():
        west=runpy.run_path(str(A/'west.py'),init_globals=dict(PAINT=PAINT,hip=hip,railing=railing,Vector=Vector))
        builders['west']=west['build']
    rows=table['buildings']
    if (A/'west.json').exists():rows=rows+[b for b in load('west.json') if b['key'] not in {r['key'] for r in rows}]
    for row in rows:
        s=Shape(row,col('O06 '+row['key']+' '+row['name']));builders[row['kind']](s,row['length_m'],row['depth_m'],row['roof_z_m']-row['base_z_m'],not outline);s.finish()
    make_studio(meta)
    if outline:return
    counts={}
    for c in bpy.context.scene.collection.children:
        if not c.name.startswith('O06 '):continue
        n=0
        for o in c.objects:o.data.calc_loop_triangles();n+=len(o.data.loop_triangles)
        counts[c.name.split(' ')[1]]=n
    meta['game_faces']={'total':sum(counts.values()),'per_building':counts}
    for im in bpy.data.images:
        if im.source=='FILE' and im.filepath:im.pack();im.filepath='//artwork/'+Path(im.filepath).name
    meta['artwork_files']=sorted(im.filepath for im in bpy.data.images if im.packed_file)
    write('asset.json',meta);bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(A/meta['source']),compress=True)
def stage(sc,meta):
    # 既作は撮影時だけ読み込む。同じパノラマのカメラの高さでO05の基準高へ換算する。
    context=col('撮影時のみ・既作と地面')
    for key,names,dz in [('seven',['01 名古木店と敷地'],-.5441),('gas',['01 セルフR246ハタノSS'],-1.8141),('se',['O05 地表','O05 建物','O05 看板'],0)]:
        folder=A.parent/f'nagoki_start_{key}';data=json.loads((folder/'asset.json').read_text());o=data['origin']
        with bpy.data.libraries.load(str(folder/data['source']),link=True) as (src,dst):dst.collections=names
        for c in dst.collections:
            obj=bpy.data.objects.new('既作 '+c.name,None);context.objects.link(obj);obj.instance_type='COLLECTION';obj.instance_collection=c
            obj.location=((o['lon']-139.2359)*90865,(o['lat']-35.3795)*110950,dz)
    # 比較で必要な高低差のみ。車道と宅地の境界は本体に含めない。
    rows=load('buildings.json')['buildings']
    def elevation(x,y):
        anchors=[(-10,20,-2.02),(0,0,-2.3),(-40,15,-2.57),(-72,15,-2.54),(-120,24,-2.42),(-194,40,-2.5),
                 (5,50,-.27),(-25,51,-.77),(-24,65,-1.06),(-52,43,-1.58),(-52,72,-1.46),
                 (-60,-79,-5.45),(-79,-96,-4.85),(-73,-113,-4.62),(-39,-100,-4.14),(-89,-95,-5.05),(-67.19,-56.74,-6.80),(-80,-59,-7.02),(-49.51,-43.22,-5.90),(-39,-35,-4.15),(-120,-30,-7.13),(-84,-24,-6.95),(-44,-5,-2.02),(-19,-33,-1.42),(-24,-43,-1.65),(-32,-42,-2.02),(-39,-52,-3.89)]
        weights=[1/max(1,(x-a)**2+(y-b)**2)**1.9 for a,b,c in anchors]
        natural=sum(c*w for (a,b,c),w in zip(anchors,weights))/sum(weights)-.22
        for b in lot_rects:
            ox,oy,ux,uy,L,D,level=b
            dx=x-ox;dy=y-oy;u=dx*ux+dy*uy;v=-dx*uy+dy*ux
            distance=max(-u,u-L,-v,v-D,0)
            if distance<4:
                w=min(1,max(0,(4-distance)/2.2));natural=natural*(1-w)+level*w
        # 横長広告と誘導板は同じ草地の縁に立つ。支柱の根元に合わせる。
        offset=max(abs(x+93)-2.5,abs(y-24)-3.4,0)
        if offset<2.8:
            weight=1-offset/2.8;natural+=(-2.14-natural)*weight*weight*(3-2*weight)
        return natural
    lot_rects=[]
    for b in rows:
        if b['kind']=='west' and b['west_type'] not in ('home','tower','restaurant','chicken','garage','cycle'):continue
        if b['kind']=='dark' or b['key']=='W4':continue
        ang=math.radians(b['azimuth_from_east_deg'])
        lot_rects.append((*b['origin_xy_m'],math.cos(ang),math.sin(ang),b['length_m'],b['depth_m'],b['base_z_m']+.045))
    xs=[-1100,*range(-280,83,2),1100];ys=[-1100,*range(-115,149,2),1100];n=len(xs)
    mesh=bpy.data.meshes.new('比較用の地盤')
    mesh.from_pydata([(x,y,elevation(x,y)) for y in ys for x in xs],[],[(j*n+i,j*n+i+1,(j+1)*n+i+1,(j+1)*n+i) for j in range(len(ys)-1) for i in range(n-1)])
    for f in mesh.polygons:f.use_smooth=True
    obj=bpy.data.objects.new(mesh.name,mesh);context.objects.link(obj);PAINT['pavement']=('928e86',None,0);mesh.materials.append(material('pavement'))
    return context
def render(meta,keys,scale,outline=False,with_context=True):
    sc=bpy.context.scene;ctx=stage(sc,meta) if with_context else None
    for k in keys:
        top=k=='top'
        if ctx:ctx.hide_render=top
        sc.camera=bpy.data.objects['写真 '+k];sc.render.film_transparent=top
        sc.render.resolution_x,sc.render.resolution_y=meta['aerial']['render_px'] if top else (1500,1000)
        sc.render.resolution_percentage=scale;sc.cycles.samples=2 if scale<60 else 7
        prefix='outline' if outline else ('render' if scale==100 else 'draft')
        sc.render.filepath=str(W/f'{prefix}_{k}.png');bpy.ops.render.render(write_still=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--render',default='');parser.add_argument('--scale',type=int,default=100)
    parser.add_argument('--outline',action='store_true');parser.add_argument('--saved',action='store_true');parser.add_argument('--alone',action='store_true')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []);meta=load('asset.json')
    if not args.saved:build(meta,args.outline)
    if args.render:render(meta,args.render.split(','),args.scale,args.outline,not args.alone)
