"""セルフR246ハタノSS。blender -b --python blender_scripts/nagoki_start_gas.py -- [--render a,b,top]"""
import argparse
import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector
ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/nagoki_start_gas'
WORK = ROOT / 'export/compare/nagoki/start/obj03_gas/work'
INFO = json.loads((ASSET / 'asset.json').read_text())
LAY = INFO['layout_m']
bpy.ops.wm.read_factory_settings(use_empty=True)
SCENE = bpy.context.scene
SCENE.unit_settings.system = 'METRIC'
SCENE.unit_settings.length_unit = 'METERS'

def collection(name, parent):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c

MODEL = collection('01 セルフR246ハタノSS', SCENE.collection)
ROOF = collection('大屋根と支柱', MODEL)
PUMPS = collection('給油設備', MODEL)
SITE = collection('舗装と境界', MODEL)
BACK = collection('店舗と敷地奥の設備', MODEL)
SIGNS = collection('独立看板と場内表示', MODEL)
STUDIO = collection('比較撮影用', SCENE.collection)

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

white = material('白い焼付塗装','eeeae0',.54)
milk = material('看板ケースの薄い灰白','d7d9d6',.42)
silver = material('亜鉛メッキとアルミ','b6b9b6',.45,.37)
edge = material('雨切と銀色の巻き縁','9b9e9f',.5,.45)
ceiling = mottled('屋根下面の折板','b2b1a7','dfded5',2.7)
red = material('機器の赤','c22c32',.40)
blue = material('案内と缶の青','225783')
coal = material('黒いゴム','232527',.74)
glass = material('窓の反射','546467',.25,.30)
lamp = material('照明の乳白カバー','f0efe2',.31)
pave = mottled('淡色コンクリート舗装','a29a8c','bbb4a5',.63,.40)
pave_shader = nodes(pave)[2]
pave_shader.inputs['Roughness'].default_value = .94
pave_shader.inputs['Specular IOR Level'].default_value = .12
foundation = mottled('擁壁のコンクリート','6f6b61','a49c8b',1.5,.42)
darkcon = mottled('歩道と出入口の舗装','78736c','9d988a',2.5,.55)
seam = material('灰色の細い目地','9c998f')
paint = material('白い路面表示','edead8')
yellow = material('注意色','ecc858')
green = material('葉の緑','727f49')
orange = material('コーンの朱色','dc5a35')
tan = material('精算機の表示枠','b3a48c')
art = {}
def ink(file):
    if file not in art:
        m = material('自作原画 '+file,'f0ede7',.48)
        new, link, shader = nodes(m)
        tex = new('ShaderNodeTexImage')
        tex.image = bpy.data.images.load(str(ASSET/'artwork'/file),check_existing=True)
        link(tex.outputs['Color'],shader.inputs['Base Color'])
        if file=='prices.png':
            split=new('ShaderNodeSeparateColor');link(tex.outputs['Color'],split.inputs[0])
            threshold=new('ShaderNodeMath');threshold.operation='GREATER_THAN'
            red_only=new('ShaderNodeMath');red_only.operation='SUBTRACT'
            link(split.outputs['Red'],red_only.inputs[0]);link(split.outputs['Green'],red_only.inputs[1])
            link(red_only.outputs[0],threshold.inputs[0]);threshold.inputs[1].default_value=.55
            shader.inputs['Emission Color'].default_value=(1,.065,.038,1)
            link(threshold.outputs[0],shader.inputs['Emission Strength'])
        art[file] = m
    return art[file]

class Frame:
    """設備の中心と角度。ローカルXが東向きならangle=0。"""
    def __init__(self,xy=(0,0),angle=0):
        self.x,self.y=xy
        self.angle=angle
        self.c,self.s=math.cos(angle),math.sin(angle)
    def xy(self,x,y):
        return (self.x+x*self.c-y*self.s,self.y+x*self.s+y*self.c)
    def pt(self,x,y,z):
        return (*self.xy(x,y),z)
    def box(self,g,x,y,z,w,d,h,m):
        box(g,self.pt(x,y,z),(w,d,h),m,self.angle)
    def face(self,g,a,b,z,h,m):
        panel(g,self.xy(*a),self.xy(*b),z,z+h,m)
    def rod(self,g,a,b,r,m,n=8,r2=None):
        rod(g,self.pt(*a),self.pt(*b),r,m,n,r2)
    def hose(self,g,points,r,m,n=6):
        pipe(g,[self.pt(*p) for p in points],r,m,n)
    def board(self,g,x,y,z,w,d,h,front,back=None,case=milk):
        # 正面は +Y。正面からの右手はローカル-X。
        self.box(g,x,y,z+h/2,w,d,h,case)
        self.face(g,(x+w/2,y+d/2+.002),(x-w/2,y+d/2+.002),z,h,front)
        if back:
            self.face(g,(x-w/2,y-d/2-.002),(x+w/2,y-d/2-.002),z,h,back)
flat=Frame()

def plan_frame(item):
    return Frame(item['center'],math.radians(item['angle_deg']))

def line(g,a,b,width,z,m,thick=.008):
    dx,dy=b[0]-a[0],b[1]-a[1]
    box(g,((a[0]+b[0])/2,(a[1]+b[1])/2,z), (math.hypot(dx,dy),width,thick),m,math.atan2(dy,dx))

def slab(g,xy,z,h,m):
    verts=[(*p,z) for p in xy]+[(*p,z+h) for p in xy]
    n=len(xy)
    faces=[tuple(range(n-1,-1,-1)),tuple(range(n,n*2))]
    faces+=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    g.add(verts,faces,m)

def chamfered(f,g,x,y,w,d,r,z,h,m):
    a=w/2;b=d/2
    pts=[(-a+r,-b),(a-r,-b),(a,-b+r),(a,b-r),(a-r,b),(-a+r,b),(-a,b-r),(-a,-b+r)]
    slab(g,[f.xy(x+i,y+j) for i,j in pts],z,h,m)

def canopy(spec,small=False):
    f=plan_frame(spec)
    w,d=spec['size'];z=spec['height'];h=spec['fascia']
    a,b=w/2,d/2
    coll=BACK if small else ROOF
    roof=part('副屋根 上屋' if small else '主屋根 外周と板',coll)
    beams=part('副屋根 下面と灯具' if small else '主屋根 梁・折板・下面灯',coll)
    f.box(roof,0,0,z-h/2,w,d,h,ceiling)
    for iy in (-1,1):
        for iz,mat,ht in [(z-.03,silver,.060),(z-h+.035,edge,.070)]:
            f.box(roof,0,iy*b,iz,w+.035,.055,ht,mat)
        file='fascia_word.png' if iy==1 and not small else 'fascia_plain.png'
        if small and iy==1:file='fascia_kerosene.png'
        f.face(roof,(iy*a,iy*(b+.035)),(-iy*a,iy*(b+.035)),z-h+.04,h-.08,ink(file))
    for ix in (-1,1):
        for iz,mat,ht in [(z-.03,silver,.060),(z-h+.035,edge,.070)]:
            f.box(roof,ix*a,0,iz,.055,d+.035,ht,mat)
        file='fascia_mark.png' if ix==1 else 'fascia_plain.png'
        f.face(roof,(ix*(a+.035),-ix*b),(ix*(a+.035),ix*b),z-h+.04,h-.08,ink(file))
    # 折板の細い影、桁と横梁。周縁には鼻先の折り返しがある。
    for i in range(1,round(d/.45)):
        y=-b+i*.45
        f.box(beams,0,y,z-h-.012,w-.16,.048,.032,ceiling)
    columns=spec['columns_local']
    for x in sorted({round(c[0],1) for c in columns[:2]}):
        f.box(beams,x,0,z-h-.095,.16,d-.21,.19,white)
    for y in sorted({round(c[1],1) for c in columns[::2] if not small}):
        f.box(beams,0,y,z-h-.063,w-.18,.13,.125,white)
    for x in (-a*.63,a*.63):
        for y in ((-b*.68,0,b*.68) if not small else (0,)):
            f.box(beams,x,y,z-h-.084,.40,.63,.12,edge)
            f.box(beams,x,y,z-h-.153,.33,.54,.023,lamp)
    for idx,(x,y) in enumerate(columns):
        column=part(('副屋根柱 ' if small else '主屋根柱 ')+str(idx+1),coll)
        width=spec['column_width']
        depth=spec.get('column_section',[width,width])[1]
        width=spec.get('column_section',[width,width])[0]
        f.box(column,x,y,(z-h)/2,width,depth,z-h,white)
        f.box(column,x,y,.13,width+.12,width+.12,.24,milk)
        if small:
            for side in (-1,1):
                f.rod(column,(x,y,z-h-1.05),(x+side*.7,y,z-h),.055,white,6)
    if not small:
        # 梁間の筋交い、細い配線管、外周の雨樋と吊り灯。
        for yy in (-b*.67,0,b*.67):
            f.box(beams,0,yy,z-h-.14,w-.13,.067,.095,milk)
            for left,right in [(-a+.22,-.06),(.06,a-.22)]:
                f.rod(beams,(left,yy-.56,z-h-.063),(right,yy+.56,z-h-.064),.018,silver,6)
        for xx in (-a+.14,a-.14):
            f.rod(beams,(xx,-b+.09,z-h-.09),(xx,b-.11,z-h-.09),.058,edge,8)
        for yy in (-b+.21,b-.21):
            f.rod(beams,(-a+.17,yy,z-h-.17),(a-.17,yy,z-h-.17),.028,silver,7)
        for xx in (-a*.45,a*.45):
            f.rod(beams,(xx,0,z-h-.05),(xx,0,z-h-.20),.022,edge,7)
            f.rod(beams,(xx,0,z-h-.34),(xx,0,z-h-.19),.112,silver,10,.045)
            f.rod(beams,(xx,0,z-h-.345),(xx,0,z-h-.34),.093,lamp,10)
    return f

def make_pump(f,x,y,idx):
    # 両面の計量機。黒い縦のレールと、下へ垂れた各ホースを箱体から離す。
    g=part('給油機 '+str(idx),PUMPS)
    z=.15
    w,h,depth=1.35,2.38,.58
    f.box(g,x,y,z+.054,w+.036,depth+.040,.108,coal)
    f.box(g,x,y,z+.32,w,depth,.53,red)
    f.box(g,x,y,z+1.45,w-.04,depth-.05,1.71,milk)
    f.box(g,x,y,z+h-.075,w+.045,depth+.045,.15,white)
    for side in (-1,1):
        fy=y+side*depth/2
        f.face(g,(x+side*(w/2-.028),fy+side*.008),(x-side*(w/2-.028),fy+side*.008),z+.055,h-.08,ink('pump.png'))
        for j,(rel,handle) in enumerate([(-.47,red),(0,yellow),(.47,green)]):
            sx=x-side*rel
            # たるみの長さを両端で変える。先端にノズルの金具と色付き握り。
            tip=fy+side*.09
            direction=1 if rel>=0 else -1
            p=[(sx,tip,z+.79),(sx+.035*direction,tip+side*.095,z+.49),
               (sx+.13*direction,tip+side*.14,z+.06),(sx+.23*direction,tip+side*.15,z+.032),
               (sx+.32*direction,tip+side*.10,z+.089),(sx+.36*direction,tip+side*.07,z+.46),(sx+.26*direction,fy,z+1.04)]
            f.hose(g,p,.018,coal,5)
            f.rod(g,(sx-.035,tip,z+.75),(sx+.033,tip,z+.91),.040,handle,6)
            f.rod(g,(sx+.033,tip,z+.91),(sx+.09,fy,z+.99),.018,silver,6)
        for rel in (-.655,.655):
            f.box(g,x+rel,fy,z+1.42,.032,.050,1.40,coal)
    for rel in (-.59,.59):
        f.rod(g,(x+rel,y,z+h),(x+rel,y,z+h+.07),.032,coal,6)

def terminal(f,x,y,idx):
    g=part('精算・案内端末 '+str(idx),PUMPS)
    f.box(g,x,y,.24,.59,.49,.23,edge)
    f.box(g,x,y,1.00,.53,.42,1.32,milk)
    f.box(g,x,y,1.76,.63,.50,.25,white)
    for s in (-1,1):
        f.face(g,(x+s*.25,y+s*.216),(x-s*.25,y+s*.216),.66,1.12,ink('terminal.png'))

def island(spec):
    f=plan_frame(spec)
    for idx,isl in enumerate(spec['islands_local'],1):
        x,y=isl['center'];w,d=isl['size']
        g=part('給油島 縁石 '+str(idx),PUMPS)
        chamfered(f,g,x,y,w,d,.26,.006,.121,edge)
        chamfered(f,g,x,y,w-.055,d-.055,.24,.127,.023,milk)
        make_pump(f,*isl['pump'],idx)
        # 島端の案内板、消火器の赤い筒、回収箱。
        gx,gy=isl['terminal']
        terminal(f,gx,gy,idx)
        px,py=isl['pump']
        binx=px-.91
        f.box(g,binx,py,.48,.32,.43,.66,silver)
        f.box(g,binx,py,.84,.36,.46,.077,white)
        f.box(g,binx,py+.225,.72,.19,.015,.095,coal)
        ex,ey=px+.86,py-.28
        f.rod(g,(ex,ey,.20),(ex,ey,.68),.088,red,9)
        f.rod(g,(ex,ey,.68),(ex,ey,.76),.065,red,8,.035)
        f.box(g,ex,ey,.80,.145,.05,.042,coal)
        for sx,sy in [(px-1.36,py+.08)]:
            f.box(g,sx,sy,.82,.06,.075,1.3,silver)
            f.board(g,sx,sy,.72,.43,.06,.59,ink('stand.png'))

def pole_sign():
    s=LAY['pylon'];f=plan_frame(s);w=s['width']
    g=part('価格塔 支柱と取付金具',SIGNS)
    for x in (-w*.31,w*.31):
        f.box(g,x,0,3.25,.19,.28,6.5,silver)
        f.box(g,x,0,.69,.44,.50,.56,foundation)
    # 箱の間に隙間があり、側面から中の支持材が見える。
    for title,file,z,h,depth in [('顔章','mark.png',6.14,2.30,.61),('セルフ','self.png',5.53,.50,.56),
                                  ('価格表示','prices.png',2.94,2.39,.61)]:
        board=part('価格塔 '+title,SIGNS)
        f.box(board,0,0,z+h/2,w,depth,h,milk if file=='mark.png' else edge)
        for side in (-1,1):
            y=side*(depth/2+.012)
            f.face(board,(side*w*.486,y),(-side*w*.486,y),z+.025,h-.05,ink(file))

def wall(name,points,height,retaining=False):
    g=part(name,SITE)
    for a,b in zip(points,points[1:]):
        line(g,a,b,.17,height/2,white,height)
        line(g,a,b,.215,height-.022,silver,.046)
        for z in (.52,1.04,1.56):
            if z<height:line(g,a,b,.177,z,seam,.010)
        length=math.dist(a,b)
        for i in range(1,max(1,round(length/2.0))):
            t=i/round(length/2)
            x=a[0]+(b[0]-a[0])*t;y=a[1]+(b[1]-a[1])*t
            box(g,(x,y,height/2),(.015,.186,height-.05),milk,math.atan2(b[1]-a[1],b[0]-a[0]))
        if retaining:
            line(g,a,b,.26,-1.05,foundation,2.1)
            # 横目地と雨筋のある外側を、折れ角ごとに張る。
            pa,pb=Vector(a),Vector(b);dv=(pb-pa).normalized()
            off=Vector((dv.y,-dv.x))*.092
            repeats=max(1,round((pb-pa).length/4))
            for j in range(repeats):
                aa=pa.lerp(pb,j/repeats);bb=pa.lerp(pb,(j+1)/repeats)
                panel(g,aa+off,bb+off,.012,height-.05,ink('wall_panels.png'))
    return g

def fence(name,a,b,z0,z1,style):
    g=part(name,SITE);a=Vector(a);b=Vector(b)
    n=max(1,round((b-a).length/2.2));h=.79 if style=='rail' else 1.02
    for j in range(n+1):
        t=j/n;xy=a.lerp(b,t);z=z0+(z1-z0)*t
        rod(g,(*xy,z),(*xy,z+h),.033,white,8)
    for z in ([.30,h] if style=='rail' else [.10,h]):
        rod(g,(*a,z0+z),(*b,z1+z),.03,white,8)
    if style=='balusters':
        count=math.ceil((b-a).length/.21)
        for j in range(1,count):
            t=j/count;xy=a.lerp(b,t);z=z0+(z1-z0)*t
            rod(g,(*xy,z+.10),(*xy,z+h),.012,silver,5)

def mounted(g,a,b,z,h,mat,offset=.009):
    v=Vector(b)-Vector(a);axis=Vector((v.y,-v.x)).normalized()*offset
    panel(g,Vector(a)+axis,Vector(b)+axis,z,z+h,mat)

def kiosk(spec):
    f=plan_frame(spec);w,d=spec['size'];h=spec['height']
    g=part('事務所 白い外壁',BACK)
    f.box(g,0,0,h/2,w,d,h,white)
    f.box(g,0,0,.10,w+.06,d+.06,.2,edge)
    f.box(g,0,0,h-.066,w+.18,d+.18,.13,milk)
    g=part('事務所 窓と引き戸',BACK)
    # 北の窓と東の受付窓。窓台・枠でガラスの厚みを区切る。
    f.box(g,0,d/2+.035,1.54,w*.86,.094,1.23,silver)
    f.box(g,0,d/2+.086,1.54,w*.81,.023,1.14,glass)
    f.face(g,(w*.405,d/2+.101),(-w*.405,d/2+.101),.97,1.14,ink('office_glass.png'))
    f.box(g,w*.10,d/2+.106,1.54,.031,.017,1.13,edge)
    f.box(g,0,d/2+.083,.93,w*.93,.18,.084,white)
    for ix in (-1,1):
        for offset,width,bottom,ht in [(-.23,.30,.82,1.03),(.17,.27,.12,1.90)]:
            yy=d*offset
            f.box(g,ix*(w/2+.021),yy,bottom+ht/2,.08,d*width+.09,ht+.09,silver)
            f.box(g,ix*(w/2+.068),yy,bottom+ht/2,.019,d*width,ht,glass)
            f.box(g,ix*(w/2+.081),yy,bottom+ht*.38,.016,d*width,.036,milk)
    # 窓越しに見える室内のポスターと棚。
    f.face(g,(.60,d/2+.112),(.27,d/2+.112),1.18,.39,ink('poster.png'))
    f.box(g,-.40,d/2+.107,1.12,.49,.016,.048,milk)
    for x in (-w*.44,w*.44):
        f.rod(g,(x,-d/2-.06,.20),(x,-d/2-.06,h-.09),.038,milk,6)
    g=part('事務所前 掲示台',BACK)
    f.board(g,-w*.28,d/2+.29,.13,.59,.065,.91,ink('notice_0.png'))
    f.box(g,-w*.28,d/2+.28,.08,.72,.42,.095,edge)

def shed(spec):
    f=plan_frame(spec);w,d=spec['size'];h=spec['height']
    g=part('物置 引き戸と波板屋根',BACK)
    f.box(g,0,0,h/2,w,d,h,milk)
    f.box(g,0,0,h+.03,w+.21,d+.22,.095,edge)
    for i in range(2):
        x=(i-.5)*w*.46
        f.box(g,x,d/2+.023,h*.49,w*.454,.05,h*.91,silver)
        f.box(g,x+w*.16,d/2+.066,h*.47,.031,.024,.14,coal)
    for x in [-w*.43,-w*.19,.12*w,.40*w]:
        f.box(g,x,-d/2-.01,h/2,.023,.043,h-.04,edge)

def cone(g,x,y):
    flat.box(g,x,y,.032,.35,.35,.06,orange)
    flat.rod(g,(x,y,.061),(x,y,.59),.138,orange,8,.029)

def brush(g,f,x,y,z,r,h,horizontal=False):
    # 濃淡のついたスポンジ環を重ね、ブラシの外形を保つ。
    colors=[coal,blue,material('ブラシの青灰','38444d')] if not hasattr(brush,'mats') else brush.mats
    brush.mats=colors
    for i in range(6):
        a=z+h*i/6;b=z+h*(i+1)/6
        radius=r*(1 if i%2 else .94)
        pts=((a,y,x),(b,y,x)) if horizontal else ((x,y,a),(x,y,b))
        f.rod(g,*pts,radius,colors[(i//2)%3],8)

def carwash(spec):
    f=plan_frame(spec);g=part('洗車機 赤い門とブラシ',BACK);w=spec['size'][0];h=spec['height']
    for x in (-w/2+.205,w/2-.205):
        f.box(g,x,0,h*.50,.41,2.08,h,red)
        f.box(g,x,0,.09,.49,2.14,.18,edge)
        f.box(g,x,-.99,h*.48,.35,.09,h*.88,milk)
        brush(g,f,x*.68,.06,.25,.32,h*.62)
    f.box(g,0,0,h-.28,w,2.08,.55,milk)
    brush(g,f,h*.69,.21,-w*.32,.30,w*.64,True)
    # 正面右脚の側板にある青い案内は国道を向く。
    f.box(g,-w/2-.018,0,h*.51,.055,2.05,h*.93,milk)
    f.face(g,(-w/2-.051,.98),(-w/2-.051,-.98),.33,2.25,ink('menu.png'))
    for x in (-w/2+.38,w/2-.38):
        f.box(g,x,-.18,.026,.12,4.1,.048,edge)

def boundary_and_back():
    wall('外周 西・南の白塀',LAY['back_wall'],2.10)
    pts=LAY['road_wall']
    g=wall('県道側 擁壁と白塀',pts,LAY['road_wall_height'],True)
    # 価格広告は県道側の折れ角にまたがる。左右の面で少し向きが異なる。
    idx=LAY['wall_sign_fold_index']
    p=Vector(pts[idx]);l=(Vector(pts[idx-1])-p).normalized();r=(Vector(pts[idx+1])-p).normalized()
    for a,b,u0,u1 in [(p+1.73*l,p,0,.72),(p,p+.42*r,.72,1)]:
        v=(b-a).normalized();off=Vector((v.y,-v.x))*.102
        panel(g,a+off,b+off,.06,LAY['road_wall_height']-.10,ink('wall_price.png'),(u0,0,u1,1))
    # 外壁の室外機、点検扉、排水管。
    segment=pts[:2];a=Vector(segment[0]);b=Vector(segment[1]);v=(b-a).normalized()
    f=Frame(a.lerp(b,.46),math.atan2(v.y,v.x))
    f.box(g,0,-.26,.34,.84,.33,.59,milk)
    f.rod(g,(-.1,-.432,.34),(-.1,-.447,.34),.213,edge,14)
    for i in range(8):
        f.box(g,-.28+i*.079,-.433,.34,.024,.014,.41,edge)
    f.box(g,1.81,-.10,1.17,.72,.039,1.42,milk)
    for zz in (.47,1.87):f.box(g,1.81,-.125,zz,.72,.018,.025,edge)
    f.rod(g,(-.94,-.13,-.15),(-.94,-.13,LAY['road_wall_height']),.036,edge,8)
    for i,(a,b,z1,z2,typ) in enumerate(LAY['fences']):
        fence('道路との境の白柵 '+str(i+1),a,b,z1,z2,typ)
    kiosk(LAY['office']);shed(LAY['shed']);carwash(LAY['wash'])
    sub=LAY['small_canopy'];f=canopy(sub,True);g=part('灯油 計量機と値札',BACK)
    f.box(g,0,0,.91,.93,.52,1.82,white)
    f.box(g,0,-.16,3.14,2.12,.13,.94,milk)
    f.box(g,0,0,.31,.95,.54,.44,red)
    f.board(g,0,.03,2.37,2.07,.09,.57,ink('kerosene.png'),milk)
    f.box(g,1.52,-.93,.36,1.45,.58,.67,silver)
    f.face(g,(.44,.28),(-.44,.28),.71,.83,ink('terminal.png'))
    # 白壁の内側に並ぶ4本は、立ち上がって小屋根の縁へ傾く。
    for j in range(4):
        xx,yy=4.28-j*.15,-14.48-j*.14
        flat.hose(g,[(xx,yy,.02),(xx,yy,2.65),(xx-.06,yy-.10,2.80),
                     (xx-.88,yy-.95,4.16),(xx-.90,yy-.97,4.39)],.047,silver,6)
        flat.rod(g,(xx,yy,1.22),(xx,yy,1.33),.078,edge,6)
    flat.box(g,6.20,-12.43,.38,1.58,.55,.69,silver)
    for i,(x,y) in enumerate(LAY['cones']):cone(g,x,y)
    for x,y,col in LAY['bins']:
        flat.rod(g,(x,y,.02),(x,y,.82),.22,blue if col=='blue' else red,9)
        flat.rod(g,(x,y,.81),(x,y,.86),.23,edge,9)

def sign_on_feet(name,pos,face,w,h,z,file,back=None):
    f=Frame(pos,math.radians(-face));g=part(name,SIGNS)
    for x in (-w*.35,w*.35):
        f.box(g,x,0,(z+h/2)/2,.053,.057,z+h/2,silver)
        f.box(g,x,0,.034,.17,.39,.068,edge)
    f.board(g,0,0,z,w,.10,h,ink(file),ink(back) if back else None)
    return g

def flutter(pos,face,idx):
    f=Frame(pos,math.radians(-face));g=part('のぼり '+str(idx),SIGNS)
    f.box(g,0,0,.077,.45,.45,.15,milk)
    f.rod(g,(0,0,.15),(0,0,2.65),.024,edge,8)
    f.rod(g,(-.035,0,2.62),(.83,0,2.62),.014,white,6)
    verts=[];uv=[];faces=[]
    for row in range(4):
        for col in range(6):
            u=col/5;v=row/3
            verts.append(f.pt(.038+(.78 if idx==1 else .46)*u-.055*u*(1-v),
                              .014+(.034+.135*u)*math.sin(6.1*u+3.2*v+idx),
                              .43+2.16*v-.108*u))
            uv.append((u,v))
    for j in range(3):
        for i in range(5):
            k=j*6+i;faces.append((k,k+6,k+7,k+1))
    g.add(verts,faces,ink('flag.png'),uv)

def cleaning():
    sp=LAY['cleaning'];f=plan_frame(sp);g=part('洗車仕上げ 掃除機・マット洗い機',BACK)
    # 各機器の設置位置は写真qとgの交会を使う。
    positions=sp['positions']
    def at(key,offset):
        c,s=math.cos(f.angle),math.sin(f.angle)
        return Frame((positions[key][0]-offset*c,positions[key][1]-offset*s),f.angle)
    f=at('mat',-2.0)
    f.box(g,-2.0,0,.07,1.44,.83,.14,edge)
    f.box(g,-2.0,0,.99,.96,.42,.62,red)
    f.box(g,-2.,.219,.99,.80,.023,.13,coal)
    for x in (-2.34,-1.66):
        f.box(g,x,0,.42,.09,.26,.73,red)
    f=at('vacuum',-.42)
    f.box(g,-.42,0,.07,.83,.75,.14,edge)
    f.box(g,-.42,0,1.06,.52,.45,1.84,red)
    f.box(g,-.42,.238,1.46,.30,.020,.40,coal)
    f.hose(g,[(-.59,0,1.94),(-.70,0,2.74),(-.62,0,3.17),(-.35,0,3.45),
              (-.02,0,3.52),(.21,0,3.37),(.35,0,3.10),(.40,0,2.54),
              (.35,0,1.82),(.23,0,1.25),(.09,0,.96),(-.09,0,.97),(-.17,0,1.12)],.035,coal,7)
    f=at('blue',1.08)
    for xx in (.46,1.70):f.box(g,xx,0,.35,.04,.05,.70,silver)
    f.board(g,1.08,0,.57,1.71,.07,1.20,ink('wash_finish.png'))
    f=at('vending',2.65)
    f.box(g,2.65,0,1.03,1.03,.72,1.86,white)
    f.face(g,(3.14,.365),(2.16,.365),.15,1.77,ink('vending.png'))
    f.box(g,3.26,0,.50,.34,.42,.69,milk)
    f.box(g,3.26,.213,.74,.20,.025,.10,coal)
    g=part('場内照明',SITE)
    for x,y,h in LAY['lamps']:
        flat.rod(g,(x,y,.04),(x,y,h-.13),.062,white,8,.044)
        flat.box(g,x-.15,y,h-.09,.46,.27,.11,edge)
        flat.box(g,x-.15,y,h-.153,.38,.22,.021,lamp)

def roadbed():
    g=part('走行面 給油所舗装',SITE)
    slab(g,list(reversed(LAY['perimeter'])),-2.28,2.28,pave)
    a,b=[Vector(p) for p in LAY['entrances']['県道側出入口']]
    # 縁石の切れ目から車道へ下る乗入れの床をつなぐ。
    n=Vector((b.y-a.y,a.x-b.x)).normalized()
    out_a,out_b=a+2.05*n,b+2.05*n
    g.add([(*a,0),(*b,0),(*out_b,outside_elevation(*out_b)+.024),
           (*out_a,outside_elevation(*out_a)+.024)],[(0,3,2),(0,2,1)],darkcon)
    for a,b,z1,z2,typ in LAY['fences'][1:]:
        a,b=Vector(a),Vector(b)
        normal=Vector((b.y-a.y,a.x-b.x)).normalized()
        corners=[(*(a-normal*.91),z1-.025),(*(b-normal*.91),z2-.025),
                 (*(b+normal*.91),z2-.025),(*(a+normal*.91),z1-.025)]
        g.add(corners,[(0,3,2,1)],darkcon)
        for j in range(4):
            v1,v2=corners[j],corners[(j+1)%4]
            g.add([v1,v2,(*v2[:2],-2.38),(*v1[:2],-2.38)],[(0,1,2,3)],foundation)
    # 東北角は国道に沿ってせり上がる。脚下の台は中央の舗装より約1m高い。
    pad=part('価格塔 足元の島',SITE)
    xy=[(17.55,8.85),(19.0,10.32),(20.39,9.83),(19.55,6.78),(18.35,7.04)]
    levels=[.18,.95,.97,.31,.21]
    pos=[(*p,.15) for p in xy]+[(*p,h) for p,h in zip(xy,levels)]
    pad.add(pos,[(0,4,3,2,1),(5,6,7),(5,7,9),(7,8,9)]+[(i,(i+1)%5,(i+1)%5+5,i+5) for i in range(5)],darkcon)
    linework=part('構内の区画線・側溝・点検ふた',SITE)
    f=plan_frame(LAY['roof'])
    for isl in LAY['roof']['islands_local']:
        y=isl['pump'][1]
        # 島の両側の給油停止位置とコンクリート継ぎ目。
        for off in (-2.0,2.0):
            for x in (-2.5,1.95):
                line(linework,f.xy(x,y+off),f.xy(x+1.08,y+off),.083,.009,paint)
        for x in (-1.9,.72):
            f.box(linework,x,y+1.30,.012,.80,.38,.022,edge)
            for i in range(6):
                f.box(linework,x-.33+i*.13,y+1.30,.026,.020,.28,.006,seam)
    for a,b in LAY['drains']:
        for offset in (-.057,.057):
            v=Vector(b)-Vector(a);n=Vector((-v.y,v.x)).normalized()*offset
            line(linework,Vector(a)+n,Vector(b)+n,.035,.009,milk)
        line(linework,a,b,.049,.009,seam)
    for x,y in LAY['covers']:
        flat.rod(linework,(x,y,.003),(x,y,.016),.21,edge,12)
    # 出入口では盛り上がる歩道を切り、斜めの端を残す。
    for idx,outline in enumerate(LAY['curbs']):
        slab(part('境の縁石と歩道 '+str(idx+1),SITE),outline,-.14,.29,darkcon)
    plants=part('縁石際の雑草',SITE)
    import random
    rng=random.Random(204)
    for bx,by in LAY['weeds']:
        for i in range(29):
            x=bx+rng.uniform(-.62,.62);y=by+rng.uniform(-.12,.12);z=.151
            dx=rng.uniform(-.08,.08);dy=rng.uniform(-.07,.07)
            plants.add([(x-.017,y,z),(x+.017,y+.008,z),(x+dx,y+dy,z+rng.uniform(.045,.16))],[(0,1,2)],green)

def signs_and_details():
    pole_sign()
    for i,s in enumerate(LAY['guide_boards']):
        sign_on_feet('場内案内 '+s['label'],s['center'],s['face_deg'],*s['whz'],s['file'],s.get('back'))
    for i,(x,y,face) in enumerate(LAY['flags']):flutter((x,y),face,i+1)
    cleaning()
    g=part('西壁のロゴと掲示',BACK)
    for item in LAY['wall_posters']:
        a,b,z,h,file=item
        mounted(g,a,b,z,h,ink(file),.107)

def extra_pump_details():
    s=LAY['roof'];f=plan_frame(s)
    for i,isl in enumerate(s['islands_local'],1):
        x,y=isl['pump'];g=part('給油機 '+str(i),PUMPS)
        for side in (-1,1):
            for rel in (-.54,-.22,.55):
                xx=x+rel;yy=y+side*.313
                f.hose(g,[(xx,yy-.04*side,2.49),(xx,yy+.017*side,2.47),
                          (xx,yy+.040*side,2.39),(xx-.018,yy+.035*side,1.99),
                          (xx-.028,yy+.038*side,1.22),(xx-.04,yy+.055*side,.91)],.020,coal,6)
        if i==1:
            for cx,cy in s['columns_local']:
                if abs(cy-y)<.6:
                    if cx<x:
                        f.face(g,(cx+.102,cy+.148),(cx-.102,cy+.148),1.35,1.03,ink('police.png'))
                    else:
                        f.board(g,cx,cy+.11,.72,.52,.16,.67,ink('terminal.png'))
        # 色分け札は島の東端から読める。
        east=max(p[0] for p in s['columns_local'] if abs(p[1]-y)<.6)
        f.face(g,(east+.149,y-.264),(east+.149,y+.264),.57,.87,ink('stand.png'))

def street_details():
    g=part('国道西口 波形ガードレール・植え込み',SITE)
    f=Frame((-24.45,10.84),math.radians(4.0))
    for x in (-3.05,-.95,1.16,3.04):
        f.rod(g,(x,0,.015),(x,0,.71),.067,white,8)
    # 波形鋼板の両端折返し、ボルト頭。
    prof=[(.038,.48),(.070,.51),(.114,.58),(.064,.64),(.112,.70),(.063,.77),(.045,.79)]
    for (y1,z1),(y2,z2) in zip(prof,prof[1:]):
        verts=[f.pt(-3.32,y1,z1),f.pt(3.32,y1,z1),f.pt(3.32,y2,z2),f.pt(-3.32,y2,z2)]
        g.add(verts,[(0,1,2,3)],white)
    for x in (-2.82,-.92,1.18,2.94):
        f.rod(g,(x,.065,.635),(x,.085,.635),.025,edge,6)
    slab(g,[f.xy(-3.4,-.88),f.xy(3.4,-.88),f.xy(3.4,.23),f.xy(-3.4,.23)],-.13,.20,darkcon)
    fence('国道西端の縦格子',(-27.52,9.33),(-24.5,9.39),.04,.10,'balusters')
    import random
    rng=random.Random(53)
    for i in range(44):
        x=rng.uniform(-27.38,-24.58);y=rng.uniform(8.78,9.30);h=rng.uniform(.29,.76)
        g.add([(x-.13,y,0),(x+.09,y+.07,0),(x+.12,y+.06,h*.72),(x,y,h),(x-.13,y+.03,h*.60)],
              [(0,1,2,3,4)],green)
    g=part('事務所脇の収納箱と自立掲示',BACK)
    f=Frame((-3.90,-15.44),math.radians(-47))
    f.box(g,1.45,.15,.78,.83,.65,1.50,milk)
    f.box(g,1.45,.15,1.55,.88,.70,.065,edge)
    f.board(g,.72,.36,.22,.60,.085,1.03,ink('poster.png'))
    f.box(g,.70,.36,.10,.70,.48,.12,edge)
    f=Frame((-14.36,-12.15),math.radians(-45))
    f.board(g,0,0,.31,.68,.09,1.17,ink('notice_0.png'))
    for xx in (-.29,.29):f.box(g,xx,0,.17,.036,.34,.28,edge)
    f.box(g,-1.35,0,.78,.51,.65,1.54,white)
    for xx in (-2.5,-2.15,1.41,1.72):
        f.rod(g,(xx,0,.04),(xx,0,.21),.13,tan,7)
    g=part('給油レーンの停止線とふた',SITE)
    for y in (-3.85,-1.40,2.2,5.57):
        for x in (4.1,7.6):
            flat.box(g,x,y,.011,.97,.115,.012,paint)
        flat.box(g,7.2,y,.012,1.38,.45,.015,seam)
        flat.box(g,7.2,y,.023,1.24,.36,.009,darkcon)

def outside_elevation(x,y):
    # 南側の県道は敷地より低い。擁壁の外でのみ比較用の地面を下げる。
    grade=min(1.,max(0.,(-y-9)/18.0))
    return -.085-1.99*grade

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
    sun=bpy.data.lights.new('夏の太陽','SUN');sun.energy=3.0;sun.angle=.037
    lamp=bpy.data.objects.new('撮影用の日光',sun);STUDIO.objects.link(lamp)
    lamp.rotation_euler=Vector((.52,.38,-.80)).to_track_quat('-Z','Y').to_euler()

    stage=Parts('比較撮影用の地面',STUDIO)
    coord=[-350,-80,-44,-34,-25,-21,-17,-14,-10,-6,-3,0,8,12,17,23,30,46,80,350]
    verts=[(x,y,outside_elevation(x,y)) for y in coord for x in coord]
    n=len(coord)
    faces=[(j*n+i,j*n+i+1,(j+1)*n+i+1,(j+1)*n+i) for j in range(n-1) for i in range(n-1)]
    stage.add(verts,faces,material('撮影用の地面','999794'))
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
    SCENE.camera=bpy.data.objects['比較 d']
    SCENE.render.engine='CYCLES';SCENE.cycles.samples=20;SCENE.cycles.use_denoising=True;SCENE.cycles.max_bounces=3
    SCENE.view_settings.view_transform='Standard';SCENE.render.resolution_percentage=100
    SCENE.render.resolution_x=1500;SCENE.render.resolution_y=1000
    SCENE.render.image_settings.file_format='PNG'
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d;reg.view_location=(-2,-2,2.0);reg.view_distance=52
            reg.view_rotation=Vector((-.55,-.69,-.42)).to_track_quat('-Z','Y')
            area.spaces.active.shading.color_type='TEXTURE'
            area.spaces.active.overlay.show_extras=False
    return ground_obj

def render(keys,scale):
    stage=bpy.data.objects['比較撮影用の地面']
    for key in keys:
        SCENE.camera=bpy.data.objects['比較 '+key]
        top=key=='top'
        lamp=bpy.data.objects['撮影用の日光']
        spring=key in ('f','g','r')
        lamp.rotation_euler=Vector((1.32 if spring else .52,-.32 if spring else .38,-.80)).to_track_quat('-Z','Y').to_euler()
        lamp.data.energy=2.65 if spring else 3.0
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
    parser.add_argument('--outline',action='store_true',help='外形照合用。制作元は上書きしない。')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    canopy(LAY['roof']); island(LAY['roof']);boundary_and_back();roadbed()
    signs_and_details();extra_pump_details();street_details()
    for group in parts.values():
        group.finish()
    studio()
    if not args.outline:
        for im in bpy.data.images:
            if im.source=='FILE':
                im.pack()
                im.filepath='//artwork/'+Path(im.filepath).name
        bpy.context.preferences.filepaths.save_version=0
        bpy.context.preferences.filepaths.file_preview_type = "NONE"
        bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'nagoki_start_gas.blend'),compress=True)
    if args.render:
        render(args.render.split(','),args.scale)

if __name__=='__main__':
    main()
