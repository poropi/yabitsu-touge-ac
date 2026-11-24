"""名古木のサンペイント本社と、交差点から見通せる周辺の棟。単体の生成にも対応。"""
import bpy, json, math
from pathlib import Path
from mathutils import Vector
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
COL=bpy.data.collections.new('O05 建物')
bpy.context.scene.collection.children.link(COL)
def mat(name,rgb,art=None):
    m=bpy.data.materials.new('SE 建物 '+name)
    col=tuple(((v/255+0.055)/1.055)**2.4 if v>10 else v/3294.6 for v in rgb)
    m.diffuse_color=(*col,1); m.use_nodes=True
    bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=.86
    if art:
        tx=m.node_tree.nodes.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(D/'artwork'/('bld_'+art+'.png')),check_existing=True)
        m.node_tree.links.new(tx.outputs['Color'],bs.inputs['Base Color'])
        if art in ('wall_sp','plant'):m.node_tree.links.new(tx.outputs['Alpha'],bs.inputs['Alpha'])
        m.node_tree.nodes.active=tx;tx.image.pack()
    return m
wall=mat('砂色の外装',(180,163,143)); wallLight=mat('南西の外装',(198,181,159)); brown=mat('窓下の灰褐色',(102,91,83));silver=mat('窓間の銀灰色',(180,182,169));rubber=mat('サッシと笠木',(48,48,43));steel=mat('階段の黒鋼材',(72,76,75));lined=mat('柱の被覆',(184,154,125));ground=mat('駐車場の土間',(141,139,128));shade=mat('奥の塗壁',(139,127,114));white=mat('白の金物',(210,210,194));wood=mat('通路の木部',(81,63,51));light=mat('蛍光灯',(234,227,203)); stair=mat('曲げ鋼板と踏板',(142,145,139)); canopy=mat('階段の鈍色のひさし',(118,119,115)); brick=mat('階段腰壁の角タイル',(161,140,113),'tile'); pale=mat('側面の外装',(195,187,169)); redroof=mat('赤瓦',(151,92,82),'roof_tile'); darkroof=mat('瓦の影',(81,73,71)); slate=mat('濃灰の切妻屋根',(98,103,101)); bark=mat('軒裏の木',(120,108,90));green=mat('店舗の若草色',(161,173,125)); ochre=mat('東隣の壁',(161,126,102)); offwhite=mat('東隣の看板',(222,209,188)); red=mat('隣家の外壁',(151,93,85));blue=mat('自販機筐体',(33,60,155));glass=mat('縦ブラインド',(107,128,126),'window'); warmglass=mat('茶色のブラインド',(140,122,104),'windowwarm')
arts={name:mat('原画 '+name,col,name) for name,col in [('roof',(221,224,213)),('wall_sp',(190,190,180)),('green_flag',(135,166,93)),('white_flag',(211,211,187)),('blue_flag',(72,112,166)),('vending',(47,62,140)),('vending_side',(44,65,144)),('flower',(205,166,79)),('neighbor_board',(209,207,184)),('recruit',(100,106,101))]}
planterm=mat('花台の古い煉瓦',(148,122,111),'planter')
leaves=mat('鉢と植え込みの葉',(79,112,59),'plant')
storeglass=mat('店内のガラス戸',(87,81,70),'shopfront')
pot=mat('素焼き鉢',(146,100,80)); palePot=mat('白い植木鉢',(191,184,165)); blind=mat('戸袋と鎧戸',(116,70,56))
# 土間のタイヤ跡・砂目。撮影した画像を使わず、実寸の広狭二つの濃淡を重ねる。
def concrete_surface(material):
    nt=material.node_tree;bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
    coord=nt.nodes.new('ShaderNodeTexCoord').outputs['Object'];tex=nt.nodes.new('ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value=1.83;tex.inputs['Detail'].default_value=5.0;nt.links.new(coord,tex.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.17;ramp.color_ramp.elements[1].position=.83
    ramp.color_ramp.elements[0].color=(.12,.12,.106,1);ramp.color_ramp.elements[1].color=(.36,.347,.314,1)
    nt.links.new(tex.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    grains=nt.nodes.new('ShaderNodeTexNoise');grains.inputs['Scale'].default_value=91;nt.links.new(coord,grains.inputs['Vector'])
    bm=nt.nodes.new('ShaderNodeBump');bm.inputs['Distance'].default_value=.012;bm.inputs['Strength'].default_value=.22
    nt.links.new(grains.outputs['Fac'],bm.inputs['Height']);nt.links.new(bm.outputs['Normal'],bs.inputs['Normal'])
concrete_surface(ground)
proxy=json.loads((ROOT/'data/manual/s3_buildings.json').read_text()); ids={b['id']:b for b in proxy}
def xy(ll):return Vector(((ll[1]-139.2359)*90865,(ll[0]-35.3795)*110950))
def ll(p):return [round(35.3795+p[1]/110950,8),round(139.2359+p[0]/90865,8)]
def listpts(k):return [xy(q) for q in ids[k]['footprint'][:-1]]
class Frame:
    def __init__(self,x,y,ang):
        self.o=Vector((x,y));a=math.radians(ang);self.x=Vector((math.cos(a),math.sin(a)));self.y=Vector((-math.sin(a),math.cos(a)))
    def point(self,pt):
        p=self.o+self.x*pt[0]+self.y*pt[1];return (p.x,p.y,pt[2])
    def inv(self,p):
        v=Vector(p)-self.o;return (v.dot(self.x),v.dot(self.y))
world=Frame(0,0,0)
mainID='gsi1495_m5374'
F=Frame(*listpts(mainID)[1],-12)
buildmeta={}
def head(k,label,fr,outline,z0,z1,notes):
    ww=[fr.point((*p,0))[:2] for p in outline]
    buildmeta[k]={'name':label,'outline_lat_lon':[ll(p) for p in ww], 'outline_local_xy_m':[list(map(lambda x:round(x,3),p)) for p in ww], 'elevation_z_m':[z0,z1], 'basis':notes}
class Part:
    def __init__(self,name,frame=None):
        self.name=name;self.fr=frame or F;self.v=[];self.f=[];self.uv=[];self.materials=[];self.mi=[]
    def poly(self,pts,m,uv=None):
        start=len(self.v);self.v.extend(self.fr.point(p) for p in pts);self.f.append(tuple(range(start,start+len(pts))))
        self.uv.append(uv or [(p[0]*.5,p[1]*.5) for p in pts])
        if m not in self.materials:self.materials.append(m)
        self.mi.append(self.materials.index(m))
    def solid(self,points,faces,m):
        for face in faces:self.poly([points[i] for i in face],m)
    def prism(self,poly,lo,hi,m,top=None):
        n=len(poly);pts=[(*p,lo) for p in poly]+[(*p,hi) for p in poly]
        signed=sum(poly[i][0]*poly[(i+1)%n][1]-poly[(i+1)%n][0]*poly[i][1] for i in range(n))
        faces=[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        for i,face in enumerate(faces):
            self.poly([pts[j] for j in (face if signed>0 else face[::-1])],top if i==1 and top else m)
    def box(self,x,y,z,w,d,h,m):self.prism([(x-w/2,y-d/2),(x+w/2,y-d/2),(x+w/2,y+d/2),(x-w/2,y+d/2)],z-h/2,z+h/2,m)
    def quad(self,a,b,z1,z2,m,shift=0,uv=None):
        a,b=Vector(a),Vector(b);u=(b-a).normalized();out=Vector((u.y,-u.x))*shift;a+=out;b+=out
        self.poly([(*a,z1),(*b,z1),(*b,z2),(*a,z2)],m,uv or [(0,0),(1,0),(1,1),(0,1)])
    def beam(self,a,b,width,depth,m):
        a,b=Vector(a),Vector(b); t=(b-a).normalized();u=t.cross(Vector((0,0,1)))
        if u.length<.01:u=Vector((1,0,0))
        u.normalize();v=t.cross(u).normalized();u*=width/2;v*=depth/2
        if max(width,depth)<=.10:
            self.solid([tuple(c+d) for c in (a,b) for d in (-u-v,u-v,v)],[(2,1,0),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)],m)
            return
        self.solid([tuple(c+d) for c in (a,b) for d in (-u-v,u-v,u+v,-u+v)],[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
    def finish(self):
        if not self.f:return
        mesh=bpy.data.meshes.new(self.name);mesh.from_pydata(self.v,[],self.f);mesh.update()
        for m in self.materials:mesh.materials.append(m)
        uv=mesh.uv_layers.new(name='原画の向き')
        for face,mi,points in zip(mesh.polygons,self.mi,self.uv):
            face.material_index=mi
            for j,co in zip(face.loop_indices,points):uv.data[j].uv=co
        obj=bpy.data.objects.new(self.name,mesh);COL.objects.link(obj)
def plane_window(p,a,b,z,w,mt=glass,sill=True):
    a,b=Vector(a),Vector(b);axis=(b-a).normalized();l=(b-a).length;n=max(1,round(l/1.5))
    p.quad(a,b,z,z+w,rubber,.013)
    for j in range(n):
        aa=a+(b-a)*j/n+axis*.035;bb=a+(b-a)*(j+1)/n-axis*.035
        p.quad(aa,bb,z+.05,z+w-.05,mt,.025)
    if sill:p.quad(a,b,z-.045,z+.014,rubber,.045)
def rail(p,a,b,h=.94,pitch=.21,thick=False):
    a,b=Vector(a),Vector(b)
    p.beam(a+Vector((0,0,h)),b+Vector((0,0,h)),.043,.047,steel)
    p.beam(a+Vector((0,0,.1)),b+Vector((0,0,.1)),.027,.035,steel)
    n=max(1,int((b-a).length/pitch));u=(b-a);u.z=0;u.normalize();wd=.021 if not thick else .033
    for i in range(n+1):
        c=a+(b-a)*i/n
        p.poly([c-u*wd/2+Vector((0,0,.10)),c+u*wd/2+Vector((0,0,.10)),c+u*wd/2+Vector((0,0,h)),c-u*wd/2+Vector((0,0,h))],steel)
def pref(k):return [F.inv(p) for p in listpts(k)]
# 主要外形。南の張出しのうち外階段の占める部分を開ける。
core=[(0,24.58),(0,.0),(-17.65,.0),(-17.65,6.5),(-13.5,6.5),*pref(mainID)[7:14],(-5.7,18.48),(-3.10,18.48),(-3.10,24.58)]
head(mainID,'株式会社サンペイント 本社',F,core,-.38,10.02,'地理院の曲面を含む外周、写真c・d・fで曲面両端の窓と庇を合わせた。南のGSI張出し部分は外階段。東の屋根付き入口は写真f/gで位置を照合。')
p=Part('本社 外装と曲面の窓')
p.prism(core,2.65,10.02,wall)
roof_membrane=mat('陸屋根の防水面',(162,166,158))
p.prism(core,10.02,10.095,rubber,roof_membrane)
# 北東側の階段棟には下端が斜めに切り上がる壁がある。主棟の西側には連続曲面窓。
for b,a in zip(core[4:11],core[5:12]):
    p.quad(a,b,2.68,4.0,brown,.011);p.quad(a,b,4.0,5.8,glass,.018);p.quad(a,b,5.8,7.05,silver,.018);p.quad(a,b,7.05,9.10,glass,.018);p.quad(a,b,9.10,9.99,brown,.011)
    for z,hh in [(4.,1.80),(7.05,2.05)]:plane_window(p,a,b,z,hh,glass,False)
# 西棟の袖窓（道路面）・西端の切欠き・南側の小窓。
for z in [4.05,7.53]:
    plane_window(p,(-13.72,6.5),(-16.85,6.5),z,1.63,warmglass)
    plane_window(p,(-17.65,6.43),(-17.65,5.25),z,1.65,warmglass)
    plane_window(p,(-17.65,4.17),(-17.65,2.27),z,1.23,warmglass)
for x in [-16.9,-10,-4.8]:
    for z in [3.8,7.36]:plane_window(p,(x,.0),(x+1.80,0),z,1.29,warmglass)
for a,b in zip(core,core[1:]+core[:1]):
    delta=Vector(b)-Vector(a)
    if delta.length<=3.6 or (a in core[4:12]):continue
    for j in range(1,max(1,round(delta.length/1.45))):
        pp=Vector(a)+delta*j/round(delta.length/1.45);t=delta.normalized()*.009
        p.quad(tuple(pp+t),tuple(pp-t),2.70,9.96,shade,.025)
p.quad((-3.10,23.4),(-3.10,20.75),7.1,8.35,arts['wall_sp'],.026)
# ロゴ壁の奥の住設。筆記を確認できた窓だけに採用。
p.quad((-13.72,6.5),(-15.38,6.5),7.80,8.56,arts['recruit'],.040)
p.finish()
p=Part('本社 開放駐車場と柱')

p.box(-.34,12.2,1.16,.52,24.4,3.0,shade)
p.box(-5.0,24.10,1.2,.64,.5,2.9,lined)
for u,v in [(-16.65,.9),(-16.45,5.85),(-12.15,7.9),(-11.18,12.0),(-6.5,13.95),(-4.0,17.0),(-1.02,19.7),(-.85,6.9),(-6.0,4.5),(-4.7,.88),(-10.8,.88)]:
    p.box(u,v,.92,.59,.62,3.48,lined)
for v in [2.2,7.4,12.5,16.25]:
    p.box(-5.6,v,2.57,10.15,.36,.16,wallLight)
for u,v in [(-8,2.6),(-9,8.8),(-4,12.2),(-2,19.3)]:p.box(u,v,2.53,.84,.11,.055,light)
# 道路前の舗装と写真の駐車枠。入口の縁は歩道側担当と境を合わせる。
sections=[(-18,8.45),(-12,8.38),(-5.9,8.27),(-5.1,8.25),(-2.65,8.23),(-1.95,8.23),(0,8.2),(9,8.5),(10,8.53),(12.2,8.61),(13,8.65),(26,8),(39,8.4),(48,7.72)]
def side(st,n):return Vector((-5+.795*st+.606*n,-4.4+.606*st-.795*n))
def pavement_edge(st):
    for (a,w),(b,v) in zip(sections,sections[1:]):
        if a<=st<=b:return w+(v-w)*(st-a)/(b-a)
    return sections[0 if st<0 else -1][1]
def sn(x,y):
    norm=.795**2+.606**2
    return ((.795*(x+5)+.606*(y+4.4))/norm,(.606*(x+5)-.795*(y+4.4))/norm)
def lot_height(x,y):
    st,n=sn(x,y);n0=pavement_edge(st)
    edge=side(st,n0)
    h0=.02227*(edge.x-3)+.05791*(edge.y-6)-.51938+.28*min(1,max(0,(-st-4)/8))+.127
    inner=max(-1.02,.027*x+.044*y-.591)
    if st<4:inner=max(inner,-.95)
    t=max(0,min(1,(n-n0)/2.35))
    return (1-t)*h0+t*inner
def apron_z(u,v):
    x,y,_=F.point((u,v,0));return lot_height(x,y)
floor=Part('本社と隣棟の敷地から歩道へ続く土間',world)
# 店舗の奥には宅地が続く。土間は道路側の入口・本社の柱下・構内通路の範囲で収める。
rear_edge=[13.8,15.8,20.2,20.4,20.2,20.0,19.8,22.8,23.5,24.8,25.5,28.0,21.7,13.8]
for i,((sa,wa),(sb,wb)) in enumerate(zip(sections,sections[1:])):
    near_a,near_b=wa,wb
    for far_a,far_b in ((wa+2.35,wb+2.35),(rear_edge[i],rear_edge[i+1])):
        arr=[side(sa,near_a),side(sa,far_a),side(sb,far_b),side(sb,near_b)]
        near_a,near_b=far_a,far_b
        floor.poly([(*q,lot_height(*q)) for q in arr],ground)
floor.finish()
for u,v in [(-13.8,5.45),(-11.2,8.5),(-8.2,11.2),(-5.0,13.8)]:
    arr=[(u,v),(u+4,v),(u+4,v+.079),(u,v+.079)]
    p.poly([(*q,apron_z(*q)+.025) for q in arr],white)
p.finish()
# 西側の鋼製折り返し階段。各段の踏板と前面のみを使い、段裏は側板と裏板で閉じる。
p=Part('本社 南側鉄骨階段と踊り場')
levels=[-.36,1.38,3.12,4.86,6.6,8.34,10.08];south,north=-4.36,-.08
for i,z in enumerate(levels):
    v=north if i%2==0 else south
    ypos=v+(.55 if i%2==0 else -.58)
    if i>0:
        p.box(-16.05,ypos,z-.095,3.10,1.18,.19,steel)
        rout=v+(1.10 if i%2==0 else -1.14)
        rail(p,(-17.59,rout,z),(-14.53,rout,z),.99)
        for u in [-17.59,-14.53]:rail(p,(u,v,z),(u,rout,z),.99)
    if i==6:break
    w1,w2=(-17.55,-16.16) if i%2==1 else (-15.99,-14.6)
    yend=south if i%2==0 else north;dz=(levels[i+1]-z)/10;dy=(yend-v)/10
    for j in range(10):
        y0=v+j*dy;y1=y0+dy;zt=z+(j+1)*dz
        p.poly([(w1,y0,zt),(w2,y0,zt),(w2,y1,zt),(w1,y1,zt)],stair)
        p.poly([(w1,y0,zt-dz),(w2,y0,zt-dz),(w2,y0,zt),(w1,y0,zt)],steel)
    for u in [w1,w2]:
        p.beam((u,v,z-.07),(u,yend,levels[i+1]-.07),.067,.19,steel)
        rail(p,(u,v,z+.06),(u,yend,levels[i+1]+.06),.92,.24)
    p.poly([(w1,v,z-.17),(w1,yend,levels[i+1]-.17),(w2,yend,levels[i+1]-.17),(w2,v,z-.17)],steel)
for u in [-17.48,-14.59]:
    for v in [south-.97,north+.81]:p.box(u,v,4.75,.10,.10,10.18,steel)
p.box(-16.11,-2.43,-.35,3.6,6.3,.24,ground)
p.finish()
# 東の来客階段は屋根が手前へ丸く下がり、腰壁は細かい角タイル。
basis_u=-.2700*F.x-.96286*F.y;basis_v=.96286*F.x-.2700*F.y
reference=Vector(F.point((-6.18,19.55,0))[:2]);anchor=reference-basis_u*(-4.24)-basis_v*19.33
stairframe=Frame(*anchor,math.degrees(math.atan2(basis_u.y,basis_u.x)))
p=Part('本社 東側屋根付き階段',stairframe)
low,high=19.6,24.45; z0=.54;z1=3.68; w1,w2=-6.32,-4.43
for j in range(17):
    v0=low+(high-low)*j/17;v1=low+(high-low)*(j+1)/17;z=z0+(z1-z0)*(j+1)/17
    p.poly([(w1,v0,z),(w2,v0,z),(w2,v1,z),(w1,v1,z)],stair)
    p.poly([(w1,v0,z-(z1-z0)/17),(w2,v0,z-(z1-z0)/17),(w2,v0,z),(w1,v0,z)],brick)
for u in [w1,w2]:
    p.poly([(u,low,z0+.11),(u,high,z1+.11),(u,high,z1+1.01),(u,low,z0+1.01)],brick,[(0,0),(2.6,0),(2.6,.55),(0,.55)])
    p.beam((u,low,z0+1.03),(u,high,z1+1.03),.105,.105,white)
    p.beam((u,low,z0-.12),(u,high,z1-.12),.09,.16,rubber)
for j in range(4):
    p.box(-5.37,low-.56+j*.14,z0-.225+j*.054,2.06,.26,.09,brick)
for j in range(5):
    x0=w1-.19+(w2-w1+.38)*j/5;x1=w1-.19+(w2-w1+.38)*(j+1)/5
    h0=.30*math.sin(math.pi*j/5);h1=.30*math.sin(math.pi*(j+1)/5)
    p.poly([(x0,low-.27,z0+2.35+h0),(x1,low-.27,z0+2.35+h1),(x1,high,z1+2.35+h1),(x0,high,z1+2.35+h0)],canopy)
for u in [w1-.08,w2+.08]:
    p.box(u,low-.18,z0+1.19,.065,.065,2.37,steel)
    p.beam((u,low-.27,z0+2.32),(u,high,z1+2.32),.08,.11,steel)
p.box(-5.39,24.62,3.55,2.04,1.22,.24,stair)
p.finish()
p=Part('本社 屋上案内と支持枠',world)
left=Vector((19.583,-2.739));right=Vector((14.588,-6.054));normal=Vector((right.y-left.y,left.x-right.x)).normalized();width=(right-left).length
def roofpoint(t,offset):return left.lerp(right,t)+normal*offset
a,b=roofpoint(0,-.15),roofpoint(1,-.15)
p.prism([a,b,right,left],11.85,13.00,white);p.quad(left,right,11.865,12.99,arts['roof'],.012)
for t in [.015,.25,.5,.75,.985]:
    aa=roofpoint(t,-.10);bb=roofpoint(t,-1.10)
    p.beam((*aa,10.08),(*aa,12.96),.055,.055,white)
    p.beam((*aa,12.84),(*bb,10.09),.046,.046,white)
    if .02<t<.98:p.beam((*aa,12.98),(*roofpoint(t,.22),13.32),.033,.043,white)
for z in [11.9,12.94]:p.beam((*roofpoint(0,-.18),z),(*roofpoint(1,-.18),z),.045,.05,white)
p.finish()
p=Part('本社 屋上手すりと設備')
for a,b in zip(core,core[1:]+core[:1]):
    a,b=Vector(a),Vector(b);d=(b-a).length
    if d<.18:continue
    p.beam((*a,10.94),(*b,10.94),.027,.025,stair)
    for j in range(max(1,round(d/2.0))):
        c=a.lerp(b,j/max(1,round(d/2.0)))
        p.beam((*c,10.1),(*c,10.94),.032,.032,stair)
p.finish()
def banner(p,u,v,z,tall,wid,material):
    p.box(u,v,z+.085,.40,.34,.17,white);p.box(u,v,z+tall*.50,.029,.029,tall,white)
    for j in range(4):
        x1=u-wid*j/4;x2=u-wid*(j+1)/4
        y1=v+.04*math.sin(j*1.3);y2=v+.04*math.sin((j+1)*1.3)
        p.poly([(x1,y1,z+tall-.18),(x2,y2,z+tall-.15),(x2,y2,z+.48),(x1,y1,z+.45)], material, [(j/4,1),((j+1)/4,1),((j+1)/4,0),(j/4,0)])
p=Part('本社 入口のぼり自動販売機と広告')
# 入口側の横断広告・駐車場内の白い案内板。
p.quad((-13.80,6.50),(-16.85,6.5),2.84,4.01,arts['flower'],.047)
p.box(-16.85,4.4,1.17,.68,1.48,2.96,wallLight)
p.quad((-17.20,4.99),(-17.20,3.80),.79,1.70,offwhite,.02)
# 自販機の正面は撮影点d。D/H両写真から求めた位置を採用。
vpos=Vector((19.548,2.216)); vend_frame=Frame(*vpos,-146)
vp=Part('本社 青い自販機と足元',vend_frame)
vp.box(0,.27,.94,.99,.59,1.78,blue);vp.box(0,.27,.040,1.06,.61,.08,ground)
vp.quad((-.48,-.030),(.48,-.030),.084,1.81,arts['vending'],.003)
for a,b in [((.496,-.029),(.496,.565)),((-.496,.565),(-.496,-.029))]:vp.quad(a,b,.084,1.81,arts['vending_side'],.003)
vp.finish()
# 旗、広告に接する建物側の小さな花壇と入口の植木鉢。
banner(p,-4.89,20.38,apron_z(-4.89,20.38),2.16,.5,arts['green_flag'])
vu,vv=F.inv(vpos);banner(p,vu-.66,vv-.27,apron_z(vu-.66,vv-.27),2.2,.51,arts['white_flag'])
banner(p,-3.20,9.34,apron_z(-3.20,9.34),2.66,.55,arts['blue_flag'])
planter=Part('本社 煉瓦の植え枡と草',vend_frame)
planter.box(-1.14,.25,.19,1.17,.65,.34,shade)
for aa,bb in [((-1.74,-.09),(-.54,-.09)),((-.54,-.09),(-.54,.59)),((-.54,.59),(-1.74,.59)),((-1.74,.59),(-1.74,-.09))]:
    planter.quad(aa,bb,.019,.36,planterm,.002)
planter.quad((-1.68,.28),(-.65,.27),.34,.81,leaves)
planter.finish()
p.box(-4.77,21.16,apron_z(-4.77,21.16)+.16,.42,.42,.32,pot)
p.quad((-4.43,21.17),(-5.03,21.17),apron_z(-4.77,21.16)+.25,apron_z(-4.77,21.16)+.83,leaves)
p.finish()
# 隣棟の屋根は寄棟・切妻と軒裏を立体化し、壁・窓枠・庇は棟ごとに配置する。
def ridge(p,l,w,e,r,tex,hip=False,x0=0.,y0=0.):
    x1=x0-l/2;x2=x0+l/2;y1=y0-w/2;y2=y0+w/2
    cut=min(w*.31,l*.25) if hip else 0.
    rl=(x1+cut,y0,e+r);rr=(x2-cut,y0,e+r);bl=(x1,y1,e);br=(x2,y1,e);fl=(x1,y2,e);fr=(x2,y2,e)
    for a,b in [(bl,br),(br,fr),(fr,fl),(fl,bl)]:
        p.poly([(*a[:2],e-.11),(*b[:2],e-.11),b,a],bark)
    p.poly([bl,br,rr,rl],tex,[(0,0),(l/2.1,0),((l-cut)/2.1,w/2.1),(cut/2.1,w/2.1)])
    p.poly([fr,fl,rl,rr],tex,[(0,0),(l/2.1,0),((l-cut)/2.1,w/2.1),(cut/2.1,w/2.1)])
    p.poly([fl,bl,rl],tex if hip else bark,[(0,0),(w/2,0),(w/4,1)])
    p.poly([br,fr,rr],tex if hip else bark,[(0,0),(w/2,0),(w/4,1)])
    p.beam(rl,rr,.13,.15,darkroof)
def simplehouse(bid,label,angle,eave,rise,clr,roof,base,opts=None):
    pts=listpts(bid);o=sum(pts,Vector((0,0)))/len(pts);fr=Frame(*o,angle)
    uv=[fr.inv(pt) for pt in pts];minu,maxu=min(p[0] for p in uv),max(p[0] for p in uv);minv,maxv=min(p[1] for p in uv),max(p[1] for p in uv)
    cx,cy=(minu+maxu)/2,(minv+maxv)/2;origin=fr.point((cx,cy,0));fr=Frame(*origin[:2],angle); l,w=maxu-minu,maxv-minv
    if opts=='green':
        # q・ae・ao・anの二階の軒下を照合。地理院外周には下屋と平屋も含む。
        u=Vector((.98033,-.19736));v=Vector((.19736,.98033));l,w=9.207,4.724
        center=Vector((-4.342,-17.122))+u*(l/2)-v*(w/2)
        fr=Frame(*center,-11.382)
    head(bid,label,fr,[(-l/2,-w/2),(l/2,-w/2),(l/2,w/2),(-l/2,w/2)],base,eave+rise+.11,'地理院外周を軒の向きに合わせて整形。b、q、aeで通り側の軒と窓数、mで側面を比較。背面と屋根裏は推定。')
    p=Part(label,fr);p.box(0,0,base+.16,l+.055,w+.055,.32,ground);p.box(0,0,(eave+base)/2,l,w,eave-base,clr)
    ridge(p,l+.65,w+.61,eave+.11,rise,roof,False)
    # 道から見通せる北、県道側の西を中心に建具の枠・ガラス・水切りを置く。
    for sgn in [-1,1]:
        y=sgn*w/2
        for frac in ([-.31,.31] if opts!='green' else [-.30,.40]):
            center=frac*l; ww=min(l*.22,1.72)
            if opts=='green' and sgn==1 and frac>0:continue
            a,b=((center+ww/2,y),(center-ww/2,y)) if sgn>0 else ((center-ww/2,y),(center+ww/2,y))
            plane_window(p,a,b,eave-1.61,1.05,warmglass)
    for xx in [-l/2,l/2]:
        if opts=='green' and xx<0:continue
        for frac in [-.24,.26]:
            vv=w*frac;a,b=(xx,vv+.71),(xx,vv-.71)
            if xx>0:a,b=b,a
            plane_window(p,a,b,eave-1.8,1.2,warmglass)
    p.box(0,w/2+.65,base+1.13,l*.73,1.42,2.26,clr)
    ridge(p,l*.79,1.72,base+2.42,.43,slate,True,y0=w/2+.65)
    for xx in [-.15*l,.15*l]:
        plane_window(p,(xx+.56,w/2+1.37),(xx-.56,w/2+1.37),base+.28,1.72,warmglass)
    if opts=='green':
        p.quad((l*.42,w/2),(l*.08,w/2),eave-1.52,eave-.78,arts['neighbor_board'],.047)
        # 入り口の木枠・下屋、瓦の稜線、西側の細いバルコニー
        p.box(0,w/2+1.42,base+2.06,l*.63,.27,.15,wood)
        for xx in [-l*.33,-l*.18,0,l*.16,l*.34]:p.box(xx,w/2+1.42,base+1.06,.07,.08,2.08,wood)
        x=-l/2
        plane_window(p,(x,2.27),(x,1.43),3.03,.63,glass)
        plane_window(p,(x,.35),(x,-1.44),2.21,1.48,warmglass)
        p.quad((x,-1.46),(x,-2.32),2.19,3.70,blind,.041)
        p.box(x-.12,-.54,2.16,.29,1.80,.11,white)
        rail(p,(x-.275,-1.43,2.20),(x-.275,.35,2.20),.64,.18)
        p.beam((x-.275,.35,2.84),(x-.275,-1.43,2.84),.048,.047,white)
        p.box(x-.74,.67,base+1.23,1.60,6.25,2.45,green)
        ridge(p,2.20,6.88,base+2.52,.48,darkroof,True,x0=x-.77,y0=.67)
        front=x-1.56
        p.quad((front,3.77),(front,1.07),base+.17,base+2.11,storeglass,.02)
        p.quad((x+.32,3.80),(front,3.80),base+.16,base+2.15,storeglass,.03)
        p.quad((front,1.06),(front,.26),base+.18,base+2.09,blind,.02)
        p.box(front-.12,.47,base+2.28,.42,w*.71,.14,bark)
        for yy in [-2.04,.14,2.59]:p.box(front-.08,yy,base+1.15,.09,.10,2.30,wood)
        p.box(x+.88,-3.65,base+1.19,3.0,3.3,2.38,green)
        ridge(p,3.46,3.71,base+2.44,.36,slate,True,x0=x+.88,y0=-3.65)
        p.quad((x-.65,-2.31),(x-.65,-3.60),base+.20,base+2.02,storeglass,.014)
        p.box(x-.68,-3.86,base+1.65,.20,.36,.63,offwhite)
        for j in range(11):
            xx=front-.11-(j%3)*.25;yy=3.17-j*.56;hh=.55+(j*7%5)*.21
            g=lot_height(*fr.point((xx,yy,0))[:2])
            p.box(xx,yy,g+.125,.29,.26,.26,pot if j%3 else palePot)
            for ex,ey in [(0,.38),(.27,.20)]:
                p.quad((xx-ex,yy+ey),(xx+ex,yy-ey),g+.20,g+.20+hh,leaves)
        for j in range(5):
            xx=.015*l+j*.13*l;yy=w/2+1.29;hh=1.0+(j%3)*.25
            g=lot_height(*fr.point((xx,yy,0))[:2])
            p.quad((xx+.52,yy),(xx-.52,yy),g,g+hh,leaves)

    p.finish()
simplehouse('gsi1470_m5392','若草色の店舗と赤瓦の下屋',-10.3,4.50,1.43,green,redroof,-.83,'green')
simplehouse('gsi1481_m5396','隣の灰色切妻住宅',79,5.32,1.25,pale,slate,-.8)
simplehouse('gsi1469_m5402','南奥の赤茶の住宅',-10.4,5.01,1.29,red,slate,-1.0)
# 東の四角い建物には淡褐色の斜辺と腰の広告、階段の奥には古い波板の多窓棟。
for bid,label,base,z,colour in [('gsi1513_m5357','国道東の褐色棟',.39,9.18,ochre),('gsi1508_m5376','東奥の低い建物',-.10,5.93,pale),('gsi1489_m5390','階段向こうの波板の棟',-.68,6.85,silver)]:
    points=listpts(bid);outline=[tuple(v) for v in points];head(bid,label,world,outline,base,z,'地理院外周。高さはc・g・acの軒、遠景の腰窓との比から推定。見えない面は簡略化。')
    p=Part(label,world);p.prism(outline,base,z,colour);p.prism(outline,z,z+.10,rubber,roof_membrane)
    if bid=='gsi1513_m5357':
        a,b=points[6],points[5];aa=a.lerp(b,.16);bb=a.lerp(b,.56);p.quad(aa,bb,1.15,3.65,offwhite,.05)
    else:
        for i,(a,b) in enumerate(zip(points,points[1:]+points[:1])):
            if (a-b).length<3.3:continue
            a,b=b,a
            for z1 in ([2.15,4.75] if bid=='gsi1489_m5390' else [3.75]):
                for t in [.19,.50,.81]:
                    aa=a.lerp(b,t-.10);bb=a.lerp(b,t+.10);plane_window(p,aa,bb,z1,1.02,warmglass)
            if bid=='gsi1489_m5390':p.quad(a,b,2.92,3.16,shade,.04)
    p.finish()
for obj in COL.objects:
    obj['対象']='本社と隣棟';obj['座標']='X 真東／Y 真北／Z 上、単位m'
def item(c,dim,notes):
    return {'center_lat_lon':ll(c),'dimensions_m':dim,'basis':notes}
meta={'datum':'原点35.37950000,139.23590000、X東Y北、経度1度90865m、緯度1度110950m。すべて推定。','buildings':buildmeta,
      'rooftop_sign':{'corners_lat_lon':[ll(roofpoint(t,d)) for t,d in [(0,0),(1,0),(1,-.15),(0,-.15)]],'size_m':[round(width,3),.15,1.15],'top_z':13.0,'basis':'a,b,cで同じ上端左右の投影を照合。最大約1.2px。'},
      'vending':item(vpos,[.99,.59,1.78],'2025年dと2024年hの接地点を照合。投影の差は1 px以内。高さ・幅はdの列の上下から推定。'),
      'walkway_advertisement':item(F.point((-15.325,6.54,0)),[3.05,.05,1.17],'lの窓と柱を基準に推定。'),
      'ground_tie_in':'側道地表の建物側14点を同じ平面座標・高さで共有。そこから土間、車庫内、店舗前へ傾斜を連続させた。',
      'roadside_stair':item(stairframe.point((-5.37,(19.6+24.45)/2,0)),[1.89,4.85,3.14],'fとgの下端から位置を求めた。段数は推定。'),
      'steel_stair':item(F.point((-16.05,-2.48,0)),[3.10,6.40,10.44],'m・acで折返し、上部の踊り場、GSIの矩形張出しを照合。'),
      'flags':[item(F.point((u,v,0)),[wi,.035,hh],source) for u,v,wi,hh,source in [(-4.89,20.38,.5,2.16,'rの屋根付き階段入口'),(vu-.66,vv-.27,.51,2.2,'oの自販機脇の白いのぼり'),(-3.20,9.34,.55,2.66,'oで奥の柱に沿って見える青いのぼり')]],
      'known_text':['株式会社サンペイント','快適な住まいづくりのアドバイザー','SP','無料点検受付中','高所点検ロボットカメラ','100円','Asahi','アサヒ飲料','水まわりリフォームで','あなたらしい暮らし。','営業スタッフ','職人・大工','募集中'],
      'simplified':['本社奥の部屋、屋上の配管、駐車場の奥の什器、読めない小文字','並びの建物の背面・室内と樹木に遮られる建具','緑の隣棟の横額は確実に転記できず、見える筆画を写生'],
      'source_company':'https://sunpaint.co.jp/main/','placement':'上記の各IDと生成元を照合し、該当する仮の建物の重複を取り除く。','collidable':['本社柱・腰壁・階段・両側の建物・立看板・自販機。ピロティの開口は塞がない。']}
for k,entry in buildmeta.items():
    p=entry['outline_local_xy_m'];vs=[Vector(q) for q in p]
    fr= F if k==mainID else Frame(*vs[0],math.degrees(math.atan2((vs[1]-vs[0]).y,(vs[1]-vs[0]).x)))
    uv=[fr.inv(v) for v in vs];U=[u for u,v in uv];V=[v for u,v in uv]
    entry['four_enclosing_corners_lat_lon']=[ll(fr.point((u,v,0))) for u,v in [(min(U),min(V)),(max(U),min(V)),(max(U),max(V)),(min(U),max(V))]]
    entry['enclosing_width_depth_m']=[round(max(U)-min(U),2),round(max(V)-min(V),2)]
meta['game_faces']=sum(len(f.vertices)-2 for o in COL.objects for f in o.data.polygons)
(D/'buildings.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
print('建物',len(COL.objects),'点、ゲームの面',meta['game_faces'])
