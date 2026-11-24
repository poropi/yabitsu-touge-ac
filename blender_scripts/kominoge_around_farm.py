"""小蓑毛の家庭菜園。ローカルのYは各列・ハウスの長手方向。"""
from collections import defaultdict
from pathlib import Path
import math
import random

import bpy
import numpy as np
from mathutils import Vector

TEX=Path(__file__).resolve().parents[1]/'assets/landmarks/kominoge_around/textures'
COLORS={
    'pipe':(.30,.33,.31),'mesh':(.32,.37,.40),'film':(.57,.58,.52),
    'glass':(.073,.092,.082),'reed':(.30,.21,.11),'wood':(.105,.069,.042),
    'metal':(.17,.062,.053),'tin':(.32,.30,.25),'rack':(.26,.28,.28),
    'cells':(.028,.047,.086),'earth':(.19,.112,.055),'mulch':(.045,.048,.046),
    'stem':(.09,.147,.048),'stake':(.14,.23,.115),'leaf':(.094,.23,.045),'rust':(.20,.09,.046)
}
MAP={'mesh':'shadecloth','reed':'reed','cells':'cells','leaf':'vines'}
def material(key):
    name='畑_'+key
    if name in bpy.data.materials:return bpy.data.materials[name]
    m=bpy.data.materials.new(name);m.use_nodes=True
    m.diffuse_color=(*COLORS[key],1)
    bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=m.diffuse_color
    bs.inputs['Roughness'].default_value=.40 if key in ('glass','cells') else .83
    if key in MAP:
        node=m.node_tree.nodes.new('ShaderNodeTexImage')
        node.image=bpy.data.images.load(str(TEX/f'farm_{MAP[key]}.png'),check_existing=True)
        m.node_tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
        if key in ('leaf','mesh'):
            m.node_tree.links.new(node.outputs['Alpha'],bs.inputs['Alpha'])
    return m

class Geometry:
    def __init__(self):
        self.verts=[];self.faces=[];self.keys=[];self.uv=[]
    def face(self,points,key,uv=None):
        start=len(self.verts);n=len(points)
        self.verts.extend(points);self.faces.append(tuple(range(start,start+n)));self.keys.append(key)
        self.uv.extend(uv or ([(0,0),(1,0),(1,1),(0,1)] if n==4 else [(0,0)]*n))
    def rod(self,p,q,r,key,ns=5):
        p,q=Vector(p),Vector(q);axis=(q-p).normalized()
        u=axis.cross(Vector((1,0,0)) if abs(axis.x)<.8 else Vector((0,1,0))).normalized()*r
        v=axis.cross(u)
        ring=[u*math.cos(i*math.tau/ns)+v*math.sin(i*math.tau/ns) for i in range(ns)]
        for i in range(ns):
            a,b=ring[i-1],ring[i];self.face([p+a,p+b,q+b,q+a],key)
        self.face([p+a for a in reversed(ring)],key);self.face([q+a for a in ring],key)
    def box(self,x,y,z,w,l,h,key):
        lo=[(x+i*w/2,y+j*l/2,z) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        hi=[(a,b,c+h) for a,b,c in lo]
        self.face(lo[::-1],key);self.face(hi,key)
        for i in range(4):self.face([lo[i-1],lo[i],hi[i],hi[i-1]],key)
    def finish(self,name):
        # Weld coincident corners across faces but retain UVs at each face corner.
        index={};positions=[];faces=[]
        for f in self.faces:
            ids=[]
            for k in f:
                v=tuple(round(x,6) for x in self.verts[k])
                if v not in index:index[v]=len(positions);positions.append(v)
                ids.append(index[v])
            faces.append(ids)
        m=bpy.data.meshes.new(name);m.from_pydata(positions,[],faces);m.update()
        order=list(dict.fromkeys(self.keys))
        for k in order:m.materials.append(material(k))
        for f,k in zip(m.polygons,self.keys):f.material_index=order.index(k)
        m.uv_layers.new(name='畑の模様').data.foreach_set('uv',[c for pair in self.uv for c in pair])
        ob=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(ob)
        return ob

def tunnel(g,w,l,h,covered):
    intervals=10
    def curve(i,y,scale=1):
        t=math.pi*i/intervals
        return (w/2*math.cos(t)*scale, y, -.025+(h+.025)*math.sin(t)**.69*scale)
    for j in range(7):
        y=l*(j/6-.5)
        for i in range(intervals):g.rod(curve(i,y,.986),curve(i+1,y,.986),.013,'pipe',4)
    for j in range(5):
        y0,y1=l*(j/5-.5),l*((j+1)/5-.5)
        for i in range(intervals):
            a,b=curve(i,y0),curve(i+1,y0);c,d=curve(i+1,y1),curve(i,y1)
            g.face([a,b,c,d],'mesh' if covered else 'film',[(0,i*.34),(0,(i+1)*.34),(.9,(i+1)*.34),(.9,i*.34)])
        if covered:
            for i in range(1,9):
                g.face([curve(i,y0+.03,1.009),curve(i+1,y0+.03,1.009),
                        curve(i+1,y0+.12,1.009),curve(i,y0+.12,1.009)],'film')
    for end in (-1,1):
        y=end*l/2
        for i in range(intervals):
            a,b=curve(i,y),curve(i+1,y)
            if i in (0,intervals-1):continue
            g.face([(a[0],y,.1),a,b,(b[0],y,.1)],'glass' if end==-1 and covered else 'film')
        if end==-1 and covered:
            # 幅の異なる引き戸二枚と透明な南妻。
            for x in [-.65,0,.65]:g.rod((x,y-.012,.06),(x,y-.012,1.60),.022,'pipe')
            for z in [.07,.81,1.60]:g.rod((-.65,y-.012,z),(.65,y-.012,z),.018,'pipe')
            for i in range(1,9):
                a,b=curve(i,y-.018),curve(i+1,y-.018)
                edgea=min(a[2]-.02,1.42+.19*(1-abs(a[0])/(w/2)))
                edgeb=min(b[2]-.02,1.42+.19*(1-abs(b[0])/(w/2)))
                g.face([(a[0],a[1],edgea),a,b,(b[0],b[1],edgeb)],'mesh')

def hut(g,w,l,h):
    for x in [-w/2,w/2]:
        for y in [-l/2,l/2]:g.box(x,y,0,.076,.076,h-.12,'wood')
    g.box(0,l/2,.08,w,.055,h-.20,'wood')
    g.box(-w/2,0,.06,.04,l,h-.2,'reed')
    g.box(-w*.18,-l/2,.07,w*.62,.05,h-.17,'reed')
    g.box(0,-l/2,h-.18,w+.20,.11,.12,'wood')
    x=w*.28
    g.box(x,0,.54,w*.38,.64,.065,'wood')
    g.box(0,0,h-.065,w+.29,l+.32,.065,'metal')
    # 開口の奥の作業台と、写真で確認できる腰下の容器。
    g.box(w*.41,-l*.22,.04,.35,.45,.27,'tin')
    g.box(w*.57,-l*.33,.04,.28,.32,.25,'wood')
    for i in range(15):
        g.box((i/14-.5)*w,0,h,.04,l+.32,.014,'metal')

def panels(g,w,l,h):
    # 場所と配列は航空写真からの推定。列の間に植生が見える。
    for v in (-.31,.31):
        cy=l*v
        for x in [-.46*w,0,.46*w]:
            for dy,z in [(-.47,.50),(.47,h-.035)]:
                g.box(x,cy+dy,-.12,.055,.055,z+.12,'rack')
        for j in range(6):
            x=(j-2.5)*(w/6);a=w/12-.016
            pts=[(x-a,cy-.64,.50),(x+a,cy-.64,.50),(x+a,cy+.64,h),(x-a,cy+.64,h)]
            g.face(pts,'cells')
            for i in range(4):g.rod(pts[i-1],pts[i],.018,'rack',4)

def leaf(g,x,y,z,r,h,angle):
    dx,dy=r*math.cos(angle),r*math.sin(angle)
    g.face([(x-dx,y-dy,z),(x+dx,y+dy,z),(x+dx*1.22,y+dy*1.22,z+h),(x-dx*1.22,y-dy*1.22,z+h)],'leaf')

def garden(g,w,l,group):
    rng=random.Random(451)
    count={'farm_west_rows':5,'farm_beds_dark':9,'farm_garden':6}[group]
    for r in range(count):
        x=((r+.5)/count-.5)*w
        half=w/count*.39
        ya=-l/2+rng.uniform(0,.54);yb=l/2-rng.uniform(0,1.0)
        nw=(group=='farm_beds_dark')
        for j in range(3):
            a=ya+(yb-ya)*j/3;b=ya+(yb-ya)*(j+1)/3
            # 畑の斜面上で、南から北へ畝の地際を合わせる。
            grade=.046 if group!='farm_west_rows' else .0
            section=[(-half,-.16),(-half*.70,.13),(half*.71,.15),(half,-.16)]
            for (xa,za),(xb,zb) in zip(section,section[1:]):
                g.face([(x+xa,a,za+a*grade),(x+xa,b,za+b*grade),(x+xb,b,zb+b*grade),(x+xb,a,zb+a*grade)],'mulch' if nw else 'earth')
        for j in range(9 if nw else 20):
            y=ya+(.5+j)*(yb-ya)/(9 if nw else 20)+rng.uniform(-.19,.19)
            z=.12+y*grade
            for ang in [0,1.72]:leaf(g,x+rng.uniform(-.12,.12),y,z,half*1.12,(.16 if group=='farm_west_rows' else rng.uniform(.35,.74)) if not nw else .24,ang+rng.uniform(-.3,.3))
    if group=='farm_beds_dark':
        for offset in [-w*.30,0]:
            for y in [-l*.34,-l*.10,l*.14,l*.38]:
                for side in (-1,1):
                    g.rod((offset+side*.52,y,y*grade),(offset-side*.21,y,1.91+y*grade),.022,'stake',4)
            g.rod((offset,-l*.37,1.35-l*.37*grade),(offset,l*.40,1.35+l*.40*grade),.022,'stake',4)
    if group=='farm_garden':
        # 道端の雑草、つるの広がりや株間のばらつき。列を完全には塞がない。
        for i in range(190):
            x=rng.uniform(-w*.58,w*.45);y=rng.uniform(-l*.5,l*.5)
            radius=rng.uniform(.11,.32)
            leaf(g,x,y,.055+y*grade,radius,rng.uniform(.16,.35),rng.random()*math.tau)
        for y in [-.22*l,-.1*l,.02*l,.14*l,.26*l,.38*l]:
            for s in [-1,1]:
                a=(s*.63-1.45,y,.03+y*.046);b=(-s*.22-1.45,y,2.05+y*.046)
                g.rod(a,b,.022,'stake',4)
                for i in range(4):
                    t=.18+i*.14;leaf(g,a[0]+(b[0]-a[0])*t,y,.16+t*1.95+y*.046,.33,.45,rng.random()*3.14)
        g.rod((-1.45,-l*.23,1.65),(-1.45,l*.4,2.00),.024,'stake',4)

def wire(g,l):
    for j in range(12):
        y=(j/11-.5)*l;z=y*.052
        g.rod((0,y,z-.10),(0,y,z+.95),.023,'rust' if j%3 else 'stake',5)
    # 太い支柱の間に細い網目をまとめる。
    for j in range(82):
        y=(j/81-.5)*l;z=y*.052
        g.face([(-.004,y,z),(.004,y+.008,z),(.004,y+.008,z+.79),(-.004,y,z+.79)],'rust')
    for z in [.15,.31,.47,.63,.79]:
        g.face([(0,-l/2,z-l*.026),(0,l/2,z+l*.026),(0,l/2,z+l*.026+.009),(0,-l/2,z-l*.026+.009)],'rust')

def build(row):
    g=Geometry();w,l,h=[row[k] for k in ['width_m','length_m','height_m']]
    k=row['id']
    if k in ('farm_tunnel','farm_hoop'):tunnel(g,w,l,h,k=='farm_tunnel')
    elif k=='farm_hut':hut(g,w,l,h)
    elif k=='farm_rack':panels(g,w,l,h)
    elif k=='farm_wire':wire(g,l)
    else:garden(g,w,l,k)
    if 'soil' in row:
        profile=row['soil'];x,y,z=np.asarray(profile['x']),np.asarray(profile['y']),np.asarray(profile['z_rel'])
        grade=.052 if k=='farm_wire' else (.0 if k=='farm_west_rows' else .046)
        p=np.asarray(g.verts);ix=np.clip(np.searchsorted(x,p[:,0])-1,0,len(x)-2);iy=np.clip(np.searchsorted(y,p[:,1])-1,0,len(y)-2)
        u=np.clip((p[:,0]-x[ix])/(x[ix+1]-x[ix]),0,1);v=np.clip((p[:,1]-y[iy])/(y[iy+1]-y[iy]),0,1)
        p[:,2]+=((1-u)*z[iy,ix]+u*z[iy,ix+1])*(1-v)+((1-u)*z[iy+1,ix]+u*z[iy+1,ix+1])*v - grade*p[:,1]+.014
        g.verts=p.tolist()
    return g.finish(row['name'])
