"""名古木交差点。blender -b --python-exit-code 1 --python blender_scripts/nagoki_start_signal.py
layout.jsonの柱、各装置の中心と表示方位から組み立てる。表示の原画はartwork/draw.py。
"""
from pathlib import Path
from math import sin, cos, pi, radians, atan2
import json
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/nagoki_start_signal'
LAYOUT = json.loads((ASSET / 'layout.json').read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.view_settings.view_transform = 'Standard'
scene.render.engine = 'CYCLES'
scene.cycles.samples = 12
scene.render.film_transparent = True
bpy.context.preferences.filepaths.save_version = 0
Z = Vector((0, 0, 1))
materials = {}
poles = {p['id']:p for p in LAYOUT['poles']}
def collection(name,parent):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c
asset = collection('01 名古木の信号・道路標識',scene.collection)
by_pole = {p['id']:collection(p['id']+' '+p['label'],asset) for p in poles.values()}
studio = collection('90 確認用カメラと照明',scene.collection)

def rgba(hexcolor):
    def linear(n):
        v=int(n,16)/255
        return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
    return tuple(linear(hexcolor[i:i+2]) for i in (0,2,4))+(1,)

def material(label,color,metal=0,image=None):
    if label in materials:
        return materials[label]
    m=bpy.data.materials.new(label)
    m.diffuse_color=rgba(color)
    m.use_nodes=True
    bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=m.diffuse_color
    bs.inputs['Metallic'].default_value=metal
    bs.inputs['Roughness'].default_value=.54 if metal else .74
    if image:
        node=m.node_tree.nodes.new('ShaderNodeTexImage')
        node.image=bpy.data.images.load(str(ASSET/'artwork'/(image+'.png')),check_existing=True)
        m.node_tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
    materials[label]=m
    return m

silver=material('外箱・薄い灰色の焼付塗装','b1b8ba',.23)
zinc=material('亜鉛めっき鋼','8a9395',.36)
rim=material('レンズ枠・黒ゴム','292d2e')
hood_m=material('深い灰色のひさし','3d4240',.21)
inner=material('ひさし内側','262a2a')
darkmetal=material('焦げ茶の鋼管','544c48',.25)
concrete=material('コンクリート信号柱','8d8981')
amber=material('橙色の道路端設備','df9237',.12)
steelwhite=material('案内柱の灰白色','bec2bf',.22)
def vec(az):
    t=radians(az)
    return Vector((sin(t),cos(t),0))
def right(az):
    return vec(az-90)
def mesh(name,vertices,faces,mats,inds=None,uvs=None):
    me=bpy.data.meshes.new(name)
    me.from_pydata(vertices,[],faces)
    me.update()
    for m in mats:me.materials.append(m)
    if inds:
        for f,i in zip(me.polygons,inds):f.material_index=i
    if uvs:
        layer=me.uv_layers.new(name='原画')
        for poly,coords in zip(me.polygons,uvs):
            for j,uv in zip(poly.loop_indices,coords):layer.data[j].uv=uv
    ob=bpy.data.objects.new(name,me)
    group.objects.link(ob)
    return ob

def rod(name,start,end,r,mat=zinc,n=5,r2=None):
    a,b=Vector(start),Vector(end);axis=(b-a).normalized()
    x=axis.cross(Z if abs(axis.z)<.9 else Vector((1,0,0))).normalized()
    y=axis.cross(x)
    ring=[x*cos(i*2*pi/n)+y*sin(i*2*pi/n) for i in range(n)]
    verts=[a+r*u for u in ring]+[b+(r if r2 is None else r2)*u for u in ring]
    faces=[tuple(reversed(range(n))),tuple(range(n,n*2))] if name.startswith(('柱_', '感知器の吊')) else []
    faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
    return mesh(name,verts,faces,[mat])

def outline(style,w,h):
    if style=='circle':
        return [(w/2*cos(t*2*pi/16),h/2*sin(t*2*pi/16)) for t in range(16)]
    if style=='diamond':return [(0,-h/2),(w/2,0),(0,h/2),(-w/2,0)]
    if style=='triangle':return [(0,-h/2),(w/2,h/2),(-w/2,h/2)]
    if style=='pentagon':return [(-w/2,-h/2),(w/2,-h/2),(w/2,-.174*h),(0,h/2),(-w/2,-.174*h)]
    if style=='rounded':
        a=min(h*.24,w*.17)
        return [(x+a*cos((j*90+i*90)*pi/180),y+a*sin((j*90+i*90)*pi/180))
                for j,(x,y) in enumerate([(w/2-a,h/2-a),(-w/2+a,h/2-a),(-w/2+a,-h/2+a),(w/2-a,-h/2+a)]) for i in range(2)]
    return [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]

def plate(name,p,az,w,h,depth,front,back=silver,style='rect'):
    s=outline(style,w,h);n=len(s);d=vec(az);r=right(az);p=Vector(p)
    # 外箱に密着するレンズと窓は表だけで形が決まる。個別の表示名と原画座標は残す。
    if name.startswith(('lamp_','歩灯窓_','感知器の窓_','beacon_')):
        return mesh(name,[p+r*x+Z*z for x,z in s],[tuple(range(n))],[front],uvs=[[(.5+x/w,.5+z/h) for x,z in s]])
    if name.startswith('レンズ枠_'):
        return mesh(name,[p+(r*x+Z*z)*scale-d*offset for scale,offset in ((.905,-.010),(1,depth)) for x,z in s],[(i,i+n,(i+1)%n+n,(i+1)%n) for i in range(n)],[front])
    verts=[p+r*x+Z*z-d*k for k in (0,depth) for x,z in s]
    faces=[tuple(range(n)),tuple(reversed(range(n,2*n)))]+[(i,i+n,(i+1)%n+n,(i+1)%n) for i in range(n)]
    uv=[[(.5+x/w,.5+z/h) for x,z in s]]+[[]]*(n+1)
    return mesh(name,verts,faces,[front,back],[0]+[1]*(n+1),uv)

def band(p,z,r):
    rod('柱の取付帯',p+Z*(z-.025),p+Z*(z+.025),r+.011,zinc,8)
def support(start,end,rad=.034,pair=False,mat=zinc):
    if (end-start).length<.03:return
    rod('取付腕',start,end,rad,mat)
    if pair:
        rod('平行な下腕',start-Z*.15,end-Z*.15,rad*.74)
        rod('斜めの支え',start-Z*.39,start.lerp(end,.65)-Z*.12,rad*.6, zinc,6)

def visor(name,p,az,diam,length,roundhood=True):
    p=Vector(p);r=right(az);v=vec(az)
    if roundhood:
        # 上側を深く、左右下端に向けて短くなる半筒。開口は下側。
        angles=[radians(-32+i*244/10) for i in range(11)]
        points=[(diam*.53*cos(t),diam*.53*sin(t),length*(.66+.34*sin(t))) for t in angles]
    else:
        points=[(diam*.55,-diam*.34,length*.46),(diam*.55,diam*.42,length*.88),(diam*.45,diam*.53,length),(-diam*.45,diam*.53,length),(-diam*.55,diam*.42,length*.88),(-diam*.55,-diam*.34,length*.46)]
    n=len(points);verts=[p+x*r+z*Z+l*k*v for k in (0,1) for x,z,l in points]
    # 内外を一枚の板で描き分ける。白銀の裏側だけに光が当たる写真もある。
    shell=material('ひさし外面と内面','505653') if roundhood else material('歩行者ひさし外面と内面','afb4b2')
    if not shell.get('two_sided'):
        nt=shell.node_tree;bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
        geo=nt.nodes.new('ShaderNodeNewGeometry');mix=nt.nodes.new('ShaderNodeMixRGB')
        mix.inputs[1].default_value=rgba('858b89' if roundhood else 'c0c5c3')
        mix.inputs[2].default_value=rgba('333633')
        nt.links.new(geo.outputs['Backfacing'],mix.inputs[0]);nt.links.new(mix.outputs[0],bs.inputs['Base Color']);shell['two_sided']=True
    ob=mesh(name,verts,[(i,i+1,i+1+n,i+n) for i in range(n-1)],[shell])
    return ob

def lamp_material(name,which,art,prop,when):
    c={'green':'16d480','yellow':'ffaf20','red':'ff382d','arrow_right':'39db79'}[which]
    m=material(name,c)
    nt=m.node_tree;bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
    mix=nt.nodes.new('ShaderNodeMixRGB')
    mix.inputs[1].default_value=rgba('24292b');mix.inputs[2].default_value=rgba(c)
    if art:
        tex=nt.nodes.new('ShaderNodeTexImage')
        tex.image=bpy.data.images.load(str(ASSET/'artwork'/(art+'.png')),check_existing=True)
        nt.links.new(tex.outputs['Color'],mix.inputs[2])
    else:
        # 個々のLEDの明暗を原画座標上の格子で与える。
        tex=nt.nodes.new('ShaderNodeTexCoord');voro=nt.nodes.new('ShaderNodeTexVoronoi')
        voro.voronoi_dimensions='2D';voro.inputs['Scale'].default_value=31;voro.inputs['Randomness'].default_value=0
        nt.links.new(tex.outputs['UV'],voro.inputs['Vector'])
        ramp=nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position=.17;ramp.color_ramp.elements[0].color=rgba(c)
        ramp.color_ramp.elements[1].position=.54
        ramp.color_ramp.elements[1].color=tuple(v*.46 for v in rgba(c)[:3])+(1,)
        nt.links.new(voro.outputs['Distance'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],mix.inputs[2])
    nt.links.new(mix.outputs[0],bs.inputs['Base Color']);nt.links.new(mix.outputs[0],bs.inputs['Emission Color'])
    for socket,level in ((mix.inputs[0],1),(bs.inputs['Emission Strength'],.65)):
        f=socket.driver_add('default_value').driver
        variable=f.variables.new();variable.name='state';variable.type='SINGLE_PROP'
        tar=variable.targets[0];tar.id_type='SCENE';tar.id=scene;tar.data_path='["'+prop+'"]'
        condition=f'(state == {when} or state == 5)' if when in (3,4) and (which=='arrow_right' or '_south_out_' in name) else f'state == {when}'
        f.expression=f'{level} if {condition} else 0'
    return m

def head(row):
    p=Vector(row['xyz']);az=row['facing'];v=vec(az);r=right(az);code=row['id'];g=row['group']
    ped=row['kind']=='pedestrian'; prop='signal_'+g
    if prop not in scene:
        scene[prop]=(1 if g.startswith('r246') or g in ('cross_n','cross_s') else 3)
        scene.id_properties_ui(prop).update(min=0,max=5,description='0 消灯 / 1 青 / 2 黄 / 3 赤 / 4 右矢印 / 5 赤と右矢印。実時間の設定は別工程')
    if ped:
        # 二つの角形灯室は上下で分割。後ろは少し絞った白い箱。
        for j,color in enumerate(['red','green']):
            q=p+Z*(.164 if j==0 else -.164)
            plate('歩灯筐体_'+code+color,q-v*.018,az,.35,.345,.168,silver,silver,'rounded')
            plate('歩灯窓_'+code+color,q+v*.005,az,.267,.267,.024,rim,rim,'rounded')
            name='lamp_'+g+'_'+code+'_'+color
            m=lamp_material(name,color,'walk_'+color,prop,3 if j==0 else 1)
            plate(name,q+v*.011,az,.246,.246,.005,m,rim,'rect')
            visor('角形ひさし_'+code,q+v*.009,az,.277,.157,False)
    else:
        plate('車灯筐体_'+code,p-v*.043,az,1.25,.414,.178,silver,zinc,'rounded')
        for j,color in enumerate(['green','yellow','red']+(['arrow_right'] if row['arrow'] else [])):
            q=p+r*([-.42,0,.42,.42][j])-Z*(.432 if j==3 else 0)
            if j==3:
                plate('矢印の外箱_'+code,q-v*.043,az,.398,.405,.18,silver,zinc,'rounded')
            # レンズ座と庇の基部を重ね、横から見た厚さを確保する。
            plate('レンズ枠_'+code+color,q-v*.014,az,.331,.331,.044,rim,silver,'circle')
            name='lamp_'+g+'_'+code+'_'+color
            m=lamp_material(name,color,'arrow_right' if j==3 else None,prop,[1,2,3,4][j])
            plate(name,q,az,.300,.300,.012,m,rim,'circle')
            visor('丸ひさし_'+code,q+v*.007,az,.319,.25)
        for dz in (-.102,.102):
            plate('背面の横桟_'+code,p-v*.253+Z*dz,az+180,1.13,.038,.036,zinc)
    post=poles[row['pole']];foot=Vector((*post['xy'],post['base_z']))
    back=p-v*(.21 if not ped else .19)
    if ped:
        for z in (-.39,.39):
            support(Vector((foot.x,foot.y,p.z+z)),back+Z*z,.019)
            rod('歩灯の折曲取付金具',back+Z*z,back+Z*(z*.70),.016,zinc,6)
    elif code!='V4':
        target=back+Z*.04;start=Vector((foot.x,foot.y,target.z))
        if code=='V2':
            start.z-=.75
        if row.get('nameboard_xyz'):
            center=Vector(row['nameboard_xyz'])
            # 板の背後に走る上下の腕と短い取付部分。柱と板の間で折れる。
            joint=center-v*.24-r*.51
            outer=center-v*.24+r*.51
            support(start,joint,.041,True)
            support(joint,outer,.037,True)
            support(outer,target,.037)
        else:
            support(start,target,.043,code!='V2')
        band(foot,start.z-foot.z,post['radius'])
    if row.get('nameboard'):
        # 腕の上で、正面から見て灯器の左側に寄る地点名板。
        center=Vector(row['nameboard_xyz'])
        plate('名古木_'+code,center,az,row['nameboard_width'],row['nameboard_height'],.032,material('名古木 Naganuki','ffffff',image='name'))
        rod('名板の固定金具',center-v*.08-r*.38,center-v*.08+r*.38,.025,zinc,5)

def wrap(p):
    base=Vector((*p['xy'],p['base_z']));h=p['height'];r=p['radius'];code=p['id']
    if p['kind']!='utility':
        mat={'detector':darkmetal,'guide':steelwhite,'base':zinc,'sign':steelwhite}.get(p['kind'],concrete)
        if code=='NW2' or code=='SE4':mat=darkmetal
        rod('柱_'+code,base,base+Z*h,r,mat,10,r*.83)
        if p['kind'] in ('sign','guide','detector') and code!='CT':
            rod('根元の座_'+code,base,base+Z*.055,r*1.40,zinc,8)
    if p.get('stripe'):
        n=10;low=.47;high=1.68;rr=r*1.025
        # 展開した帯に描いた斜線を、柱の一周でつなぐ。
        if '警戒帯' not in materials:
            m=material('警戒帯','f3bf32')
            nt=m.node_tree;bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
            t=nt.nodes.new('ShaderNodeTexCoord');sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(t.outputs['UV'],sep.inputs[0])
            mul=nt.nodes.new('ShaderNodeMath');mul.operation='MULTIPLY';mul.inputs[1].default_value=4.8;nt.links.new(sep.outputs['Y'],mul.inputs[0])
            add=nt.nodes.new('ShaderNodeMath');add.operation='ADD';nt.links.new(mul.outputs[0],add.inputs[0]);nt.links.new(sep.outputs['X'],add.inputs[1])
            frac=nt.nodes.new('ShaderNodeMath');frac.operation='FRACT';nt.links.new(add.outputs[0],frac.inputs[0])
            ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.interpolation='CONSTANT';ramp.color_ramp.elements[0].color=rgba('333236');ramp.color_ramp.elements[1].position=.59;ramp.color_ramp.elements[1].color=rgba('eabc45');nt.links.new(frac.outputs[0],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
        vertices=[base+Z*z+rr*vec(i*360/n) for z in (low,high) for i in range(n)]
        mesh('黄黒の帯_'+code,vertices,[(i,n+i,n+(i+1)%n,(i+1)%n) for i in range(n)],[materials['警戒帯']],uvs=[[(i/n,0),(i/n,1),((i+1)/n,1),((i+1)/n,0)] for i in range(n)])

def board(row):
    p=Vector(row['xyz']);az=row['facing'];v=vec(az);r=right(az);code=row['id']
    w,h=row['width'],row['board_height'];art=row['art']
    thick=.055 if row['kind']=='sign' and w>2 else .022
    m=material('表示面_'+art,'f5f4ee',image=art)
    plate('標識_'+code+'_'+art,p,az,w,h,thick,m,zinc,row['shape'])
    post=poles[row['pole']];foot=Vector((*post['xy'],post['base_z']))
    if code in ('S06','S07','S15','S16','S19','S20'):
        # 表裏が違う二枚は9〜13 cm間隔。取付腕は両面の中間で一度だけ設ける。
        if code in ('S06','S15','S16'):
            reverse={'S06':'S07','S15':'S19','S16':'S20'}[code]
            other=next(Vector(f['xyz']) for f in LAYOUT['fixtures'] if f['id']==reverse)
            middle=(p+other)*.5
            start=Vector((foot.x,foot.y,middle.z))
            side=1 if (start-middle).dot(r)>0 else -1
            edge=middle+r*(w*.58*side)
            radius=.038 if code=='S06' else .017
            metal=darkmetal if code=='S06' else zinc
            support(start,edge,radius,mat=metal)
            support(edge,middle,radius,mat=metal)
        return
    back=p-v*(thick+(.017 if code=='G01' else .096))
    for z in ([-h*.28,h*.28] if w>1.8 else [0]):
        plate('標識の裏桟_'+code,back+Z*z,az+180,w*.69,.046,.028,zinc)
        if code=='G02':continue
        start=Vector((foot.x,foot.y,min(post['base_z']+post['height']-.045,back.z+z)))
        if (back+Z*z-start).length>.07:
            end=back+Z*z
            # 横からも文字の前に腕を出さない。板の外側で折り、内側は裏面に沿う。
            side=(start-end).dot(r)
            radius=.039 if code=='G01' else .055 if w>1.8 or code in ('S06','S07','S25','S26','G04') else .024
            metal=darkmetal if code in ('S06','S07','S25','S26','G04') else zinc
            if abs(side)>w*.52 and (start-end).dot(v)>.01:
                joint=end+r*(w*.53 if side>0 else -w*.53)
                support(start,joint,radius,mat=metal)
                start=joint
            support(start,end,radius,mat=metal)
        if w>1.8:band(foot,start.z-foot.z,post['radius'])

def device(row):
    p=Vector(row['xyz']);az=row['facing'];v=vec(az);r=right(az);code=row['id'];kind=row['kind']
    post=poles[row['pole']];foot=Vector((*post['xy'],post['base_z']))
    if kind=='amber':
        # 高さの違う二つの丸い窓、下すぼまりのひさしと裏の端子線。
        p+=v*.14
        width,height=(.28,.85) if code=='A02' else (.34,.72)
        plate('道路端二灯の箱_'+code,p,az,width,height,.21,amber,amber,'rounded')
        if code=='A02':
            roof=plate('二灯の傾斜した受光板',p+Z*.54,az+90,.28,.39,.034,steelwhite,zinc)
            from mathutils import Matrix
            pivot=p+Z*.54;rotation=Matrix.Rotation(radians(-54),4,v)
            roof.data.transform(Matrix.Translation(pivot)@rotation@Matrix.Translation(-pivot))
            rod('上部取付金具',p+Z*.40,p+Z*.54,.029,zinc)
            upright=p-v*.22+r*.10
            rod('橙二灯の背後の丸支柱',upright-Z*.55,upright+Z*.98,.059,silver,8)
            rod('背後の支柱の丸頭',upright+Z*.98,upright+Z*1.03,.059,silver,8,r2=.024)
            plate('橙二灯の台座',foot+v*.26+Z*.12,az,.49,.20,.46,darkmetal,darkmetal)
        for dz in ((-.21,.21) if code=='A02' else (-.19,.19)):
            q=p+Z*dz+v*.018
            name='beacon_'+code+('_upper' if dz>0 else '_lower')+'_amber'
            lens=material(name,'444640' if code=='A02' else 'd68223')
            bs=next(n for n in lens.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
            bs.inputs['Emission Color'].default_value=rgba('ff9d26')
            scene[name]=False
            scene.id_properties_ui(name).update(description='この窓だけを点灯。現地の点滅周期は不明。')
            driver=bs.inputs['Emission Strength'].driver_add('default_value').driver
            variable=driver.variables.new();variable.name='on';variable.type='SINGLE_PROP'
            target=variable.targets[0];target.id_type='SCENE';target.id=scene;target.data_path='["'+name+'"]'
            driver.expression='1.35 if on else 0'
            plate(name,q,az,.193,.193,.034,lens,amber,'circle')
            if code=='A01':
                obj=visor('橙のひさし_'+code,q,az,.205,.15);obj.data.materials[0]=amber
        rod('下部配管_'+code,p-v*.11-Z*.30,foot+Z*.18,.019,zinc,6)
    elif kind=='detector':
        top=p+Z*.21;root=Vector((foot.x,foot.y,top.z))
        support(root,root.lerp(top,row.get('extension_tip_m',row['arm_length']*1.22)/max(.01,row['arm_length'])),.041)
        rod('感知器の斜材_'+code,root-Z*.68,root.lerp(top,.63),.027,zinc,6)
        rod('感知器の吊金具_'+code,p+Z*.055,top,.028,zinc)
        plate('感知器_'+code,p,az,.19,.15,.20,silver,zinc,'rounded')
        plate('感知器の窓_'+code,p+v*.004,az,.105,.076,.005,rim,rim,'rounded')
    elif kind=='sensor_box':
        root=Vector((foot.x,foot.y,p.z-.21));support(root,p-v*.12,.045)
        plate('短腕の箱形検知器_'+code,p,az,.27,.37,.25,silver,zinc)
        plate('短腕の検知窓_'+code,p+v*.012,az,.12,.12,.01,rim,zinc,'circle')
    else:
        w,h,dep=(.66,1.18,.37) if kind=='controller' else (.29,.46,.18)
        if kind=='cabinet_small':w,h,dep=.20,.27,.14
        if kind=='cabinet_brown':w,h,dep=.30,.80,.22
        casing=darkmetal if kind=='cabinet_brown' or code=='C5' else silver
        plate('制御箱_'+code,p,az,w,h,dep,casing,zinc)
        plate('箱の扉_'+code,p+v*.012,az,w-.028,h-.04,.018,darkmetal if casing==darkmetal else steelwhite)
        plate('箱の留め金_'+code,p+v*.025+r*w*.32,az,.018,.065,.01,zinc)
        if kind=='controller':
            plate('制御箱の側箱_'+code,p+r*.42-v*.07,az,.24,.62,.23,silver,zinc)

for p in poles.values():
    group=by_pole[p['id']];wrap(p)
for row in LAYOUT['fixtures']:
    group=by_pole[row['pole']]
    if row['kind'] in ('vehicle','pedestrian'):head(row)
    elif row['kind']=='sign':board(row)
    else:device(row)
    for ob in group.objects:
        if 'fixture' not in ob:ob['fixture']=row['id'] if not ob.name.startswith(('柱_','根元の座','黄黒の帯')) else row['pole']
# 初期の表示は国道青・交差側赤という調整用の一例。
world=bpy.data.worlds.new('昼の背景');scene.world=world;world.use_nodes=True
bg=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND');bg.inputs[0].default_value=(.57,.68,.78,1);bg.inputs[1].default_value=.8
data=bpy.data.lights.new('日光','SUN');data.energy=3.3;sun=bpy.data.objects.new('日光',data);studio.objects.link(sun);sun.rotation_euler=(radians(35),radians(-25),radians(-18))
data=bpy.data.cameras.new('配置確認');cam=bpy.data.objects.new('配置確認',data);studio.objects.link(cam);cam.location=(48,-54,37);cam.rotation_euler=(Vector((-5,11,2))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=32;scene.camera=cam
for a in bpy.context.screen.areas:
    if a.type=='VIEW_3D':
        a.spaces.active.region_3d.view_distance=51
        a.spaces.active.region_3d.view_location=(-3,11,2)
        a.spaces.active.shading.color_type='MATERIAL'
scene.render.resolution_x=1500;scene.render.resolution_y=1000;scene.render.resolution_percentage=100
def reusable_module(label,objects,anchor,az,signal=False):
    """非配置の部品集。原点を取付中心、正面を-Yにそろえてアセットとして保存する。"""
    from mathutils import Matrix
    library=bpy.data.collections.new('部品 '+label)
    library.use_fake_user=True;library.asset_mark()
    library.asset_data.description='寸法はm。正面は−Y。'+('灯色の切替は部品内の「表示」の値。' if signal else '')
    transform=Matrix.Rotation(radians(180+az),4,'Z')@Matrix.Translation(-Vector(anchor))
    if signal:
        control=bpy.data.objects.new('表示 '+label,None);library.objects.link(control)
        control.empty_display_type='PLAIN_AXES';control.empty_display_size=.15
        control['灯色']=3
        control.id_properties_ui('灯色').update(min=0,max=5,description='0消灯 1青 2黄 3赤 4右矢印 5赤＋右矢印')
    for source in objects:
        ob=source.copy()
        ob.data=source.data.copy();ob.data.transform(transform@source.matrix_world)
        ob.matrix_world=Matrix.Identity(4);ob.name='部品 '+label+' '+source.name
        library.objects.link(ob)
        if signal and source.name.startswith('lamp_'):
            m=ob.data.materials[0].copy();m.name='部品 '+label+' '+source.name.rsplit('_',1)[-1]
            ob.data.materials[0]=m
            if m.node_tree.animation_data:
                for curve in m.node_tree.animation_data.drivers:
                    target=curve.driver.variables[0].targets[0];target.id_type='OBJECT';target.id=control;target.data_path='["灯色"]'
    return library

# 灯器の外箱・ひさし・表示と、設置により異なる柱・腕は独立して呼び出せる。
head_parts=('車灯筐体_','歩灯筐体_','灯窓_','歩灯窓_','矢印の外箱_','レンズ枠_','lamp_','丸ひさし_','角形ひさし_','背面の横桟_')
seen=set()
for row in LAYOUT['fixtures']:
    source=[o for o in by_pole[row['pole']].objects if o.get('fixture')==row['id']]
    if row['id'] in ('V2','V7','P5'):
        label={'V2':'車両横三灯','V7':'車両横三灯と右矢印','P5':'歩行者縦二灯'}[row['id']]
        reusable_module(label,[o for o in source if o.name.startswith(head_parts)],row['xyz'],row['facing'],True)
    if row['kind']=='sign' and row['art'] not in seen:
        reusable_module('標識 '+row['art'],[o for o in source if o.name.startswith(('標識_','標識の裏桟_'))],row['xyz'],row['facing'])
        seen.add(row['art'])
    if row['id']=='V5':
        post=poles[row['pole']]
        reusable_module('平行腕と控え',[o for o in source if o.name.startswith(('取付腕','平行な下腕','斜めの支え','柱の取付帯'))],[*post['xy'],row['xyz'][2]],row['facing'])
        reusable_module('信号の専用柱',[o for o in by_pole[row['pole']].objects if o.name.startswith(('柱_','黄黒の帯'))],[*post['xy'],post['base_z']],180)

for image in bpy.data.images:
    if image.source=='FILE' and not image.packed_file:
        image.pack()
        image.filepath='//artwork/'+Path(image.filepath).name
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'nagoki_start_signal.blend'),compress=True)
print('placed_triangles',sum(len(p.vertices)-2 for o in asset.all_objects if o.type=='MESH' for p in o.data.polygons))
