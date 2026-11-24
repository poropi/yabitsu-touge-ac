"""名古木交差点の柱・架線。Blender -b --python-exit-code 1 --python このファイル。"""
from pathlib import Path
from math import sin, cos, pi, radians, atan2, hypot, ceil
import json
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'assets/landmarks/nagoki_start_pole'
LAYOUT = json.loads((ASSET/'layout.json').read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.name = '名古木交差点 O10'
model = bpy.data.collections.new('01 名古木の電柱・架線・鉄塔')
scene.collection.children.link(model)
def collection(name):
    c = bpy.data.collections.new(name)
    model.children.link(c)
    return c

def material(key, name, rgb, roughness, metallic=0, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*rgb,1)
    bs = next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value = (*rgb,1)
    bs.inputs['Metallic'].default_value = metallic
    bs.inputs['Roughness'].default_value = roughness
    if image:
        im = bpy.data.images.load(str(ASSET/'artwork'/image))
        im.pack()
        im.filepath = '//artwork/'+image
        tex = m.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = im
        m.node_tree.links.new(tex.outputs['Color'], bs.inputs['Base Color'])
    M[key] = m

M = {}
material('tin','柱上缶の折返しと鋼板',(.41,.438,.45),.5,.22,image='transformer.png')
material('tin_fins','変圧器の縦ひだ',(.38,.418,.43),.53,.24,image='transformer_fins.png')
material('pin','磁器と取付軸',(.59,.55,.46),.39,image='porcelain.png')
porcelain=M['pin']; tree=porcelain.node_tree
tex=next(n for n in tree.nodes if n.type=='TEX_IMAGE')
bs=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
clip=tree.nodes.new('ShaderNodeMath');clip.operation='GREATER_THAN';clip.inputs[1].default_value=.45
tree.links.new(tex.outputs['Alpha'],clip.inputs[0]);tree.links.new(clip.outputs[0],bs.inputs['Alpha'])
material('pole','打設肌と地際のくすみ',(.31,.29,.25),.91,image='concrete.png')
material('steel','溶融亜鉛の金具',(.36,.385,.39),.54,.45)
material('white','街灯の淡い灰白色',(.64,.65,.63),.58,.18)
material('tank','変圧器の灰銀塗装',(.41,.438,.45),.44,.35)
material('iron','鉄塔の山形鋼',(.32,.36,.385),.68,.28)
material('dull','くすんだ金具',(.165,.157,.143),.62,.30)
material('ceramic','磁器の灰白色',(.69,.665,.57),.31)
material('wire','架線の黒い被覆',(.044,.047,.050),.82)
material('power','遠景の裸線',(.48,.52,.56),.72,.1)
material('yellow','支線の保護管',(.80,.54,.046),.7)
material('lamp','乳白の灯具窓',(.79,.81,.74),.3)
material('guard','黒黄の斜め巻板',(.43,.33,.08),.82,image='guard.png')
material('faded_stripe','退色した巻板',(.61,.58,.48),.86,image='guard_faded.png')
material('shop','北口の縦札 石庄庵',(.45,.20,.16),.8,image='shop.png')
material('plate','番号未判読の小札',(.49,.53,.51),.65,image='plate.png')
V = Vector
Z = V((0,0,1))
DEFAULT_UV = [(0.,0.),(1.,0.),(1.,1.),(0.,1.)]

class Shape:
    """一つの部品。材質と展開座標は面を追加した順に保持する。"""
    def __init__(self):
        self.verts=[]; self.faces=[]; self.surface=[]; self.uvs=[]; self.smooth=[]
    def ring(self, pts):
        start=len(self.verts)
        self.verts.extend(tuple(p) for p in pts)
        return list(range(start,len(self.verts)))
    def face(self, indices, mat, uv=None, smooth=False):
        self.faces.append(indices); self.surface.append(mat); self.smooth.append(smooth)
        self.uvs.append(uv or (DEFAULT_UV*(1+len(indices)//4))[:len(indices)])
    def tube(self, start, end, r0, r1, mat, sides=6, caps=False):
        a,b=V(start),V(end)
        axis=(b-a).normalized()
        basis=axis.cross(Z if abs(axis.z)<.95 else V((0,1,0))).normalized()
        across=axis.cross(basis)
        dirs=[cos(2*pi*i/sides)*basis+sin(2*pi*i/sides)*across for i in range(sides)]
        lo=self.ring([a+r0*d for d in dirs]); hi=self.ring([b+r1*d for d in dirs])
        for i in range(sides):
            j=(i+1)%sides
            self.face([lo[i],lo[j],hi[j],hi[i]],mat,[(i/sides,0),((i+1)/sides,0),((i+1)/sides,1),(i/sides,1)],sides>=6)
        if caps is True or caps=='base': self.face(lo[::-1],mat)
        if caps is True or caps=='top': self.face(hi,mat)
    def box(self, center, dims, mat):
        x,y,z=center; a,b,c=(n/2 for n in dims)
        s=self.ring([(x+i*a,y+j*b,z+k*c) for k in (-1,1) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        for face in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            self.face([s[i] for i in face],mat)
    def strap(self,a,b,width,normal,mat):
        a,b=V(a),V(b)
        transverse=(b-a).cross(V(normal)).normalized()*width*.5
        self.face(self.ring([a-transverse,a+transverse,b+transverse,b-transverse]),mat)
    def ribbon(self, points, width, mat, fade_end=False):
        # 固定した横方向と鉛直方向の二枚。中間頂点を共有し、曲線の継ぎ目を開けない。
        chord=V(points[-1])-V(points[0]); side=chord.cross(Z).normalized()
        if not side.length: side=V((1,0,0))
        other=chord.normalized().cross(side).normalized()
        for shift in (side*width*.5,other*width*.5):
            strips=[]
            for i,p in enumerate(points):
                taper=max(.04,min(1.,(len(points)-1-i)/3)) if fade_end else 1
                strips.append(self.ring([V(p)-taper*shift,V(p)+taper*shift]))
            for a,b in zip(strips,strips[1:]):
                self.face([*a,b[1],b[0]],mat)
    def mesh(self,name):
        m=bpy.data.meshes.new(name)
        m.from_pydata(self.verts,[],self.faces)
        materials=list(dict.fromkeys(self.surface))
        for key in materials: m.materials.append(M[key])
        uv=m.uv_layers.new(name='配置')
        for p,k,coords,smooth in zip(m.polygons,self.surface,self.uvs,self.smooth):
            p.material_index=materials.index(k); p.use_smooth=smooth
            for idx,co in zip(p.loop_indices,coords): uv.data[idx].uv=co
        m.update()
        return m

library={}
def piece(key, builder, name, dest, xyz=(0,0,0), angle=0):
    if key not in library:
        shape=Shape(); builder(shape)
        mesh=shape.mesh(key)
        mesh.asset_mark()
        library[key]=mesh
    ob=bpy.data.objects.new(name,library[key])
    dest.objects.link(ob);ob.location=xyz;ob.rotation_euler.z=angle
    return ob

def pin(s,x,y,z,large=True):
    r=.075 if large else .052
    for dx,dy in ((r,0),(0,r)):
        s.face(s.ring([(x-dx,y-dy,z),(x+dx,y+dy,z),(x+dx,y+dy,z+.23),(x-dx,y-dy,z+.23)]),'pin')

def crossarm(s,count,spacing,primary,offset=0):
    width=max(.52,(count-1)*spacing+.22)
    # 実際の山形鋼の水平な脚と立上り。薄い鋼材を箱にせず二面で表す。
    left=min(-.10,offset-width/2);right=max(.10,offset+width/2)
    s.face(s.ring([(left,-.05,-.21),(right,-.05,-.21),(right,.05,-.21),(left,.05,-.21)]),'steel')
    s.face(s.ring([(left,-.05,-.30),(right,-.05,-.30),(right,-.05,-.21),(left,-.05,-.21)]),'steel')
    s.strap((0,-.15,-.28),(0,-.15,-.09),.13,(0,1,0),'dull')
    if primary:
        for sign in (-1,1):
            s.strap((0,0,-.83),(offset+sign*width*.44,0,-.27),.062,(0,1,0),'steel')
    for j in range(count):
        pin(s,offset+(j-(count-1)/2)*spacing,0,-.215,primary)
def tank(s,fins=False):
    # 箱形の保持金具から缶が横へ張り出す。二段の折返しとふたの縁を分ける。
    for z in (.15,.69):
        s.face(s.ring([(-.025,-.07,z),(.605,-.07,z),(.605,.07,z),(-.025,.07,z)]),'steel')
        s.strap((-.02,-.07,z-.039),(.60,-.07,z-.039),.082,(0,1,0),'steel')
    x=.53
    s.tube((x,0,.05),(x,0,.81),.245,.235,'tin_fins' if fins else 'tin',9,'base')
    s.tube((x,0,.79),(x,0,.835),.252,.265,'steel',9)
    s.tube((x,0,.835),(x,0,.88),.265,.115,'tank',9,'top')
    for y in (-.115,.115):
        pin(s,x,y,.86)
        s.ribbon([(x,y,1.07),(x-.05,y,1.20),(x-.25,y,1.29),(.12,y,1.09)],.025,'wire')
    s.tube((.08,0,.08),(.40,0,.25),.034,.034,'steel',4)
def cutout(s):
    s.box((.43,0,.02),(.83,.078,.075),'steel')
    for y in (-.15,.15):
        pin(s,.79,y,.04)
        s.tube((.68,y,.02),(.86,y,.32),.028,.04,'dull',5)
    s.box((.79,0,.01),(.08,.37,.06),'steel')
def drop(s,h,r):
    s.tube((0,-r,.1),(0,-r,h),.027,.03,'dull',5)
    s.ribbon([(0,-r,h),(0,-r-.06,h+.15),(0,-r-.07,h+.44)],.032,'wire')
def steps(s,h,r):
    # 側方へ交互に突き出す足場ボルトと、上部を留める帯。
    for i in range(int((h-1.4)/.84)):
        z=1.85+.84*i
        side=(-1)**i
        s.strap((side*r*.65,0,z),(side*(r+.11),0,z+.022),.033,(0,1,0),'dull')
def ringbands(s,r):
    s.tube((0,0,-.021),(0,0,.021),r,r,'steel',8)
def lamp(s):
    s.tube((0,0,0),(.88,0,.20),.035,.027,'steel',6)
    s.box((.92,0,.17),(.42,.18,.11),'tank');s.box((.95,0,.111),(.32,.15,.025),'lamp')
def guy(s,h,length):
    s.ribbon([(0,0,h),(length,0,.08)],.027,'steel')
    dx=length*(1-2.02/(h-.08))
    s.tube((length,0,.09),(dx,0,2.10),.044,.044,'yellow',6,True)
def plate(s):
    s.face(s.ring([(0,-.059,-.091),(0,.059,-.091),(0,.059,.091),(0,-.059,.091)]),'plate')
def keylen(n):
    return ('%.3f'%n).rstrip('0').rstrip('.')

poles={p['id']:p for p in LAYOUT['poles']}
nodes={p['id']:p for p in LAYOUT['poles']+LAYOUT['anchors']}
spans=LAYOUT['spans']

def angle_of(p): return radians(90-p.get('arm_heading',90))
def direction(p):
    a=angle_of(p);return V((cos(a),sin(a),0))
def contact(node,h,offset):
    return V((*node['xy'],node['base_z']+h))+direction(node)*offset
def radius(p,z):
    return p['radius']+(p['top_radius']-p['radius'])*z/p['height']

def assemble_pole(p):
    id=p['id']; h=p['height'];r=p['radius'];rt=p['top_radius']; base=V((*p['xy'],p['base_z']))
    angle=angle_of(p); dest=collection('柱 '+id+' '+p['label']);f=set(p.get('fittings',[]))
    def add(key,fn,z=0,rot=angle,shift=(0,0,0)):
        return piece(key,fn,key+' '+id,dest,base+Z*z+V(shift),rot)
    if p['kind']=='mast_extension':
        z=p['start_height']
        add('柱体 看板上の引込管 '+keylen(h-z),lambda s:s.tube((0,0,0),(0,0,h-z),r,rt,'steel',8,True),z)
        return
    if p['kind']=='yard_light':
        add('柱体 白角 '+keylen(h),lambda s:s.box((0,0,h/2),(r*1.65,r*1.65,h),'white'))
        for i,(bearing,z) in enumerate(zip(p.get('lamp_headings',[280,174]),p.get('lamp_heights',[h-.1,h-1.0]))):
            def yard_arm(s):
                s.box((.51,0,0),(1.05,.088,.086),'white')
                s.tube((.9,0,-.04),(.81,0,-.19),.065,.075,'dull',6)
                s.box((.79,0,-.205),(.25,.135,.11),'white')
                s.box((.69,0,-.248),(.095,.095,.025),'lamp')
            add('場内灯の腕 '+str(i+1),yard_arm,z,radians(90-bearing))
        return
    add('柱体 '+keylen(h)+'m '+keylen(r)+'–'+keylen(rt),
        lambda s:s.tube((0,0,0),(0,0,h),r,rt,'pole',10,True))
    if 'brace_pair' in f:
        for i,(dx,dy) in enumerate(p['brace_offsets']):
            add('斜柱 '+id+'-'+str(i+1),lambda s:s.tube((dx,dy,0),(0,0,h*(.78+i*.06)),.115,.084,'dull',8,True),rot=0)
    if f & {'stripe','faded_stripe'}:
        mat='faded_stripe' if 'faded_stripe' in f else 'guard'
        add('根巻 '+mat+' '+keylen(r),lambda s:s.tube((0,0,0),(0,0,1.18),radius(p,.20)+.007,radius(p,1.38)+.007,mat,12),.2)
    if 'shop_sign' in f:
        direction_angle=radians(90-p.get('shop_sign_heading',202))
        radial=V((cos(direction_angle),sin(direction_angle),0))
        def sign(s):
            s.box((0,0,0),(.038,.28,1.54),'steel')
            s.face(s.ring([(.021,-.14,-.77),(.021,.14,-.77),(.021,.14,.77),(.021,-.14,.77)]),'shop')
        add('石庄庵の縦札',sign,p.get('shop_sign_height',1.71),direction_angle,radial*(r+.02))
    if 'plate' in f:
        add('番号札',plate,2.0,angle,tuple(direction(p)*(radius(p,2)+.008)))
    if 'steps' in f: add('交互の足場 '+keylen(h)+' '+keylen(r),lambda s:steps(s,h,r*.91))
    if 'conduit' in f: add('引下管 '+keylen(h)+' '+keylen(r),lambda s:drop(s,h*.58,r))
    if 'guy' in f:
        gh=p.get('guy_heading',(p['arm_heading']+95)%360); gl=p.get('guy_length',2.75)
        add('支線と黄管 '+keylen(h)+' '+keylen(gl),lambda s:guy(s,h*.76,gl),rot=radians(90-gh))
    chead=p.get('equipment_heading',p['arm_heading'])
    eq=radians(90-chead)
    if 'transformer' in f:
        add('柱上変圧器 放熱ひだ' if id=='E1' else '柱上変圧器',lambda s:tank(s,id=='E1'),p.get('transformer_height',h*.725)-.44,eq)
    if 'switch' in f: add('開閉器・横金具',cutout,p.get('switch_height',h*.73)-.18,eq)
    if 'lamp' in f: add('共架街灯',lamp,p.get('lamp_height',h*.58),radians(90-p.get('lamp_heading',chead)))
    if 'box' in f:
        add('柱付箱',lambda s:s.box((.185,0,0),(.175,.19,.32),'tank'),h*.52)
    contacts={};stacks=set();has_electrical_attachment=False
    for sp in spans:
        for end in ('from','to'):
            if sp[end]!=id: continue
            z=sp[end+'_height'];kind=sp['kind']
            if kind not in ('high','low'): continue
            has_electrical_attachment=True
            dv=sp.get(end+'_vertical_spacing',sp.get('vertical_spacing',0))
            if dv:
                signature=(z,dv,sp['count'])
                if signature in stacks:continue
                stacks.add(signature)
                def stack(s):
                    for j in range(sp['count']):
                        level=(j-(sp['count']-1)*.5)*dv
                        s.tube((0,0,level),(.25,0,level),.035,.045,'dull',4)
                add('縦並びのがいし '+str(sp['count'])+'本 '+keylen(dv),stack,z)
                continue
            k=(round(z,2),kind)
            if k not in contacts or sp['count']>contacts[k][0]: contacts[k]=(sp['count'],sp.get(end+'_spacing',sp['spacing']),sp.get(end+'_offset',0))
    if not has_electrical_attachment and 'crossarm' in f: contacts[(h-.25,'high')]=(3,.72,0)
    for (z,kind),(count,step,off) in contacts.items():
        key=('上段腕金' if kind=='high' else '下段腕金')+' '+str(count)+'間隔'+keylen(step)+' 偏'+keylen(off)
        add(key,lambda s:crossarm(s,count,step,kind=='high',off),z)
    for z in sorted({v[0]-.45 for v in contacts} | ({h*.71,h*.735,h*.56} if 'transformer' in f else set())):
        if id not in ('NW1','G1'):continue
        rr=round(radius(p,z)+.008,3)
        add('締付帯 '+keylen(rr),lambda s:ringbands(s,rr),z)
    if id in ('NW1','G1','E1'):
        # 近景に写る柱の手前で、上段から側面の機器を経て下段へ降りる覆線。
        def downleads(s):
            for side in (-1,1):
                x=.64*side
                s.ribbon([(x,0,h-.65),(x,.03,h-1.45),(x-.12*side,.10,h-1.96),
                          (x*.42,.13,h-2.05),(x*.27,.13,h-1.76)],.024,'wire')
                s.ribbon([(x*.8,0,h*.76),(x*.9,.05,h*.71),(x*.48,.18,h*.68),
                          (x*.25,.1,h*.72)],.022,'wire')
            s.strap((-.19,0,h*.81),(.60,0,h*.81),.064,(0,1,0),'steel')
        add('機器の渡りと引下線 '+id,downleads,rot=eq)
    if p.get('extension_height',0)>h and id!='NW1':
        reach=p['extension_height']-h
        def side_pin(s):
            s.tube((0,0,-.18),(-.18,0,reach),.038,.034,'dull',5)
            s.tube((-.18,0,reach-.12),(-.18,0,reach),.063,.048,'ceramic',5)
        add('頂部の短い側腕 '+id,side_pin,h,radians(90-p.get('extension_heading',p['arm_heading'])))
    if id=='NW1':
        def extension(s):
            s.tube((0,0,0),(0,0,.97),rt*.91,rt*.75,'dull',8)
            s.tube((0,0,.96),(0,0,2.22),rt*.72,rt*.43,'tank',8,True)
            s.tube((0,0,2.17),(0,0,2.28),rt*.75,rt*.68,'dull',6)
        add('継ぎ金具と頂部の細柱',extension,h)
        add('中間腕金',lambda s:crossarm(s,2,.8,False),10.82)
        def side_arm(s):
            s.box((.50,0,0),(1.14,.074,.075),'steel')
            s.tube((1.03,0,-.27),(1.03,0,.18),.026,.026,'dull',4)
            for z in (-.25,.125):
                s.tube((1.04,0,z),(1.22,0,z),.046,.04,'ceramic',5)
            s.strap((0,0,-.46),(.68,0,0),.052,(0,1,0),'steel')
        add('片持ち腕と二段がいし',side_arm,h+.50,eq)
        # 写真に見える上部の渡り線と左側の小さい筒。
        hv=max((z for z,k in contacts if k=='high'),default=h-.3)
        def upper_bridges(s):
            for side in (-1,1):
                s.ribbon([(side*.75,0,0),(side*.74,.18,.25),(side*.56,.30,.35),
                          (side*.31,.32,.29),(side*.16,.18,0)],.033,'wire')
        def small_can(s):
            s.box((-.17,0,.12),(.36,.06,.05),'steel')
            s.tube((-.35,0,0),(-.35,0,.34),.095,.08,'tank',8,True)
        add('上段の渡り線',upper_bridges,hv)
        add('小筒と取付金具',small_can,h*.735,eq)
        def binding(s):
            # 柱のまわりに巻かれた黒い覆線。一本の連続した曲線として高さを上げる。
            points=[]
            for i in range(28):
                u=i/27;theta=u*6*pi
                points.append((.185*cos(theta),.185*sin(theta),u*1.1))
            s.ribbon(points,.031,'wire')
        add('巻き下ろしの被覆線',binding,h*.69)


def sagged(a,b,depth,segments):
    return [a.lerp(b,i/segments)-Z*(4*depth*(i/segments)*(1-i/segments)) for i in range(segments+1)]

def endpoints(sp,j):
    a,b=(nodes[sp[k]] for k in ('from','to'))
    sign=1 if direction(a).dot(direction(b))>=0 else -1
    idx=j-(sp['count']-1)*.5
    def terminal(node,key,order):
        dz=idx*sp.get(key+'_vertical_spacing',sp.get('vertical_spacing',0))
        lateral=order*idx*sp.get(key+'_spacing',sp['spacing'])+sp.get(key+'_offset',0)
        return contact(node,sp[key+'_height']+dz,lateral)
    return terminal(a,'from',1),terminal(b,'to',sign)

def wire_path(sp,j):
    a,b=endpoints(sp,j)
    steps=max(2,min(6,ceil((b-a).xy.length/13)))
    return sagged(a,b,sp['sag'],steps)

def assemble_span(sp,dest):
    width={'high':.024,'low':.023,'telecom':.034,'service':.018}[sp['kind']]
    shape=Shape()
    for j in range(sp['count']):
        shape.ribbon(wire_path(sp,j),sp.get('width_m',width),'wire')
    name='架線 '+sp['id']+' '+sp['from']+'–'+sp['to']
    dest.objects.link(bpy.data.objects.new(name,shape.mesh(name)))

def line_accessories(dest):
    for item in LAYOUT.get('inline_equipment',[]):
        sp=next(s for s in spans if s['kind']==item['kind'] and
                {s['from'],s['to']}=={item['near'],item['far']})
        path=wire_path(sp,0)
        if item['near']==sp['to']:path.reverse()
        slope=(path[1]-path[0]).normalized()
        center=path[0]+slope*item['distance_m']
        length=item['length_m'];r=item['radius_m']
        def sleeve(s):
            s.tube((0,0,-length*.5),(0,0,length*.5),r,r*.92,'wire',6,True)
            for sign in (-1,1):
                s.tube((0,0,sign*length*.50),(0,0,sign*length*.62),r*.93,r*.36,'dull',6)
        ob=piece('束の継ぎ筒 '+keylen(length),sleeve,'継ぎ筒 '+item['id'],dest,center)
        ob.rotation_euler=slope.to_track_quat('Z','Y').to_euler()

def tower_arms(t):
    for side,key in ((1,'positive'),(-1,'negative')):
        levels=t.get('arm_levels_by_side',{}).get(key,t['arm_levels'])
        reaches=t.get('arm_half_widths_by_side',{}).get(key,t['arm_half_widths'])
        for z,reach in zip(levels,reaches):
            yield side,z,reach

def tower_form(shape,t):
    h=t['height']; foot=t['base_width']/2
    profile=[(0,foot),(.14*h,.79*foot),(.29*h,.61*foot),(.42*h,.47*foot),
             (.54*h,.36*foot),(.65*h,.28*foot),(.74*h,.245*foot),
             (.83*h,.225*foot),(.92*h,.195*foot),(h,.045*foot)]
    corners=[(-1,-1),(1,-1),(1,1),(-1,1)]
    rings=[[V((side*width,face*width,z)) for side,face in corners] for z,width in profile]
    for i,(bottom,top) in enumerate(zip(rings,rings[1:])):
        for j in range(4):
            k=(j+1)%4
            shape.ribbon([bottom[j],top[j]],.165 if i<4 else .112,'iron' if t['id']=='T1' else 'dull')
            # 筋交いは鋼材が載る側面の平面内に置く。実際の格子と同様に稜線で細く見える。
            outward=(bottom[j]+bottom[k])*.5
            normal=(outward.x,outward.y,0)
            shape.strap(bottom[j],top[k],.135,normal,'steel')
            shape.strap(bottom[k],top[j],.135,normal,'iron')
            shape.strap(top[j],top[k],.112,normal,'steel')
    for side,z,reach in tower_arms(t):
        center=.235*foot
        tip=V((side*reach,0,z))
        for y in (-center,center):
            for dz in (0,-h*.044):
                shape.strap((side*center,y,z+dz),tip,.125,(0,1,0) if dz else (0,0,1),'steel')
        # 遠景でも読める吊がいし。下端が送電線の支持点。
        drop=t.get('insulator_drop_m',h*.032)
        for y in (-.56,.56):
            shape.strap(tip,tip+V((0,y,0)),.12,(1,0,0),'steel')
            shape.tube(tip+V((0,y,0)),tip-Z*drop,.077,.094,'ceramic',3)
    for i,j in corners:
        shape.box((i*foot,j*foot,.14),(.65,.65,.3),'dull')

def assemble_towers():
    tower_data={t['id']:t for t in LAYOUT['towers']}
    dest=collection('送電鉄塔と遠景の線')
    for t in tower_data.values():
        piece('鉄塔 '+t['id'],lambda s:tower_form(s,t),'鉄塔 '+t['id'],dest,(*t['xy'],t['base_z']),angle_of({'arm_heading':t['arm_heading']}))
    def endpoints(t):
        base=V((*t['xy'],t['base_z']))
        phase=[base+direction(t)*side*reach+Z*(z-t['insulator_drop_m'])
               for side,z,reach in tower_arms(t)]
        return phase+[base+Z*t['height']]
    def conductor_group(name,starts,ends,sag,extension=False):
        shape=Shape()
        for j,(start,end) in enumerate(zip(starts,ends)):
            ground_wire=j==6
            path=sagged(start,end,sag*(.78 if ground_wire else 1),6)
            side=(end-start).cross(Z).normalized()
            strip=[]
            for i,point in enumerate(path):
                width=.034 if ground_wire else .044
                taper=max(.035,min(1.,(len(path)-1-i)/2)) if extension else 1.
                # 遠景の送電線は斜めの一枚帯。見切りでは先へ細くし空に馴染ませる。
                offset=(side+Z).normalized()*(width*taper/2)
                strip.append(shape.ring([point-offset,point+offset]))
            for u,v in zip(strip,strip[1:]):shape.face([*u,v[1],v[0]],'power')
        dest.objects.link(bpy.data.objects.new(name,shape.mesh(name)))
    for sp in LAYOUT['tower_spans']:
        a,b=tower_data[sp['from']],tower_data[sp['to']]
        conductor_group('送電線 '+a['id']+'–'+b['id'],endpoints(a),endpoints(b),sp['sag'])
    for ext in LAYOUT.get('tower_view_extensions',[]):
        t=tower_data[ext['from']];starts=endpoints(t)
        angle=radians(ext['heading'])
        chord=V((sin(angle),cos(angle),0))*ext['length']
        conductor_group('送電線 視野端 '+t['id'],starts,[start+chord for start in starts],ext['sag'],True)

outside_poles=[anchor for anchor in LAYOUT['anchors'] if anchor['kind']=='outside_pole']
for p in [*poles.values(),*outside_poles]: assemble_pole(p)
wire_collection=collection('配電線・通信線・引込線')
for sp in spans: assemble_span(sp,wire_collection)
line_accessories(wire_collection)
assemble_towers()
# 部品を原点・基準向きで取り出せるようにする。配置済みの実物と形状を共有し、場面には二重に置かない。
catalog=bpy.data.collections.new('部品集 名古木の柱・金具・鉄塔')
catalog.use_fake_user=True
catalog.asset_mark()
for key,mesh in library.items():
    original=bpy.data.objects.new('部品 '+key,mesh)
    catalog.objects.link(original)
    original.asset_mark()
    original.asset_data.description='基部原点・上Z・腕先+X。O10の配置済み部品と形状を共有。'
# 制作元を開いたときは交差点を中心にして、遠景の鉄塔もクリップ範囲に含める。
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            region=area.spaces.active.region_3d
            region.view_location=(0,27,6);region.view_distance=79
            area.spaces.active.clip_end=3200
            area.spaces.active.shading.color_type='MATERIAL'
bpy.context.preferences.filepaths.save_version=0
filename=ASSET/'nagoki_start_pole.blend'
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.ops.wm.save_as_mainfile(filepath=str(filename),compress=True)
objects=[o for o in model.all_objects if o.type=='MESH']
counts={'objects':len(objects),'faces':sum(len(o.data.polygons) for o in objects),
        'game_faces':sum(len(p.vertices)-2 for o in objects for p in o.data.polygons)}
print('O10 counts',counts,flush=True)
asset={'id':'nagoki_start_pole','source':filename.name,'script':'blender_scripts/nagoki_start_pole.py',
       'model_collection':model.name,'placement':'layout.json','unit':'m',
       'origin':{'lat':35.3795,'lon':139.2359,'longitude_m_per_degree':90865,'latitude_m_per_degree':110950,
                 'definition':'O05丸太看板南脚の地際が高さ0、東X・北Y・上Z。'},
       'counts':counts,'reusable_meshes':list(library),'reusable_collection':catalog.name,'artwork':sorted('artwork/'+p.name for p in (ASSET/'artwork').glob('*.png')),
       'artwork_source':'artwork/draw.py','embedded_images':True,'references':'export/compare/nagoki/start/obj08_pole/work/photo_views.json',
       'dimension_sources':'export/compare/nagoki/start/obj08_pole/work/source_summary.md',
       'limits':'設備寸法・線の分類と接続は外観推定。番号札に判読不能な番号を入れていない。空中写真と路上写真の撮影年・視点が異なる。',
       'wire_geometry':{'width_m':{'high':.024,'low':.023,'telecom':.034,'service':.018,'transmission':.044,'shield':.034},
                        'section':'配電・通信は互いに直角の両面の帯。遠景の送電線は斜めの薄帯。幅の個別指定はlayout.jsonのwidth_m。両端を固定して中央を放物線で下げる。'},
       'material_export':{'porcelain.png':'二枚の直交面、アルファ境界0.45。架線・金具の薄板は両面表示。'},
       'physics':{'shape':'柱の接地端から上2.0mまでの円柱。形状生成時は地面からの高さを維持。車道に掛かる箇所は組込時の道路と照合。',
                  'pole_bases':[{'id':p['id'],'xy':p['xy'],'lat_lon':p['lat_lon'],'base_z':p['base_z'],'radius_m':p['radius'],'height_m':2.0} for p in [*poles.values(),*outside_poles] if p['kind']!='mast_extension'],
                  'brace_feet':[{'pole':p['id'],'xy':[round(p['xy'][0]+dx,3),round(p['xy'][1]+dy,3)],'radius_m':.115,'height_m':2} for p in poles.values() for dx,dy in p.get('brace_offsets',[])],
                  'visual_only':['架線','金具','灯具','支線','遠景の鉄塔・送電線']},
       'game_integration':'未実施。制作元単体。'}
(ASSET/'asset.json').write_text(json.dumps(asset,indent=2,ensure_ascii=False)+'\n')
