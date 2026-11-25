"""地上写真で読んだ柵の端・支柱・路肩の位置。画素は全画面を500×333に縮小した座標。"""
import json
import math
import numpy as np
from mathutils import Vector

# 歩道の段は0.13 m、撮影車の目の高さは1.90 mとして地面との交点を取る。
# 長い区間には途中の観測を挟み、曲線の内側をショートカットしない。
RUNS = [
    ('entry_left','山の神橋手前・山側の防護柵','white',0,
     [('00_L',408,245),('01_L',49,244)]),
    ('after_first_left','山の神橋先・山側の防護柵','white',0,
     [('05_L',270,248),('06_L',351,250)]),
    ('after_first_right','山の神橋先・歩道の防護柵','worn',.13,
     [('05_f',435,273),('06_R',245,314),('07_R',255,309)]),
    ('after_first_fence','山の神橋先・湖側の縦格子','fence',.13,
     [('05_R',143,246),('06_R',250,241),('07_R',130,239)]),
    ('before_second_left','熊野橋札掛側・壁の切れ目の防護柵','white',0,
     [('10_L',435,238),('11_L',148,241)]),
    ('notch_left','熊野橋先・山側の沢口の防護柵','worn',0,
     [('17_L',147,211),('17_L',278,208)]),
    ('after_second_right','熊野橋先・曲がり角の防護柵','worn',.13,
     [('16_R',191,321),('17_R',250,322),('18_R',250,329),('18_f',355,266)]),
    ('after_second_fence','熊野橋先・曲がり角の縦格子','fence',.13,
     [('16_R',342,240),('17_R',250,250),('18_R',250,253),('18_f',477,253)]),
    ('before_yard_right','製材所手前・歩道の防護柵','worn',.13,
     [('19_R',101,318),('20_R',245,319),('21_R',259,333)]),
    ('before_yard_fence','製材所手前・歩道の縦格子','fence',.13,
     [('19_R',285,246),('20_R',250,248),('21_R',144,232)]),
    ('junction_left','交差点手前・山側の防護柵','white',.10,
     [('26_L',144,237),('26_L',470,238)]),
    ('junction_right','交差点手前・錆と反射帯の防護柵','striped',.14,
     [('26_R',482,309),('26_R',88,309),('26_f',310,203)]),
    ('r64_west','県道64号・山側の短い防護柵','white',.08,
     [('27_L',48,197),('27_L',91,188)]),
    ('r64_east','県道64号・東の奥の防護柵','white',.05,
     [('27_R',160,174),('27_R',274,192)]),
]

# 交差点のオレンジの支柱はk27の三方向とk26_fで重なりを確認。
ITEMS = [
    ('cone_first_in','山の神橋入口の三角コーン','cone',('01_L',110,240),0),
    ('cone_first_out','山の神橋出口の三角コーン','cone',('05_L',245,241),0),
    ('cone_yard','工場手前・斜面の裾の三角コーン','stripe_cone',('21_f',378,199),.13),
    ('cone_jct','交差点手前の三角コーン','cone',('26_L',85,237),.08),
    ('drum_south','歩道の赤白の緩衝ドラム','drum',('21_f',347,248),.13),
]
for i,(key,u,v) in enumerate([('27_b',286,190),('27_b',318,195),
                                ('27_b',405,201),('27_b',450,201),('27_R',307,194),
                                ('27_R',345,196),('27_R',436,202),('27_R',482,201)]):
    ITEMS.append((f'orange_post_{i+1:02}','交差点のだいだい色のポール','post',(key,u,v),.06))


class Survey:
    def __init__(self,k):
        self.k=k
        path=k.root/'export/compare/kitahara_goal/work/jobs_all.json'
        self.jobs={r['name'].split('_',1)[1][1:]:r for r in json.loads(path.read_text())}

    def ground(self,mark,lift=0):
        key,u,v=mark
        r=self.jobs[key]
        eye=np.array(self.k.xy(r['lat'],r['lon']))
        h=math.radians(r['yaw'])
        forward=np.array((math.sin(h),math.cos(h)))
        right=np.array((math.cos(h),-math.sin(h)))
        focal=(333/2)/math.tan(math.radians(75/2))
        ray=forward+(u-250)/focal*right
        camera_z=self.k.z(self.k.station(*eye))+1.90
        z=camera_z-1.90+lift
        for _ in range(6):
            point=eye+ray*(camera_z-z)*focal/(v-166.5)
            z=self.k.z(self.k.station(*point))+lift
        return Vector((*point,z))


def orange_cone(k):
    clay=k.mat('日に焼けただいだい色',(.47,.107,.038))
    sole=k.mat('三角コーンの底',(.23,.065,.033))
    k.box('四角いゴムの足',(0,0,.023),(.36,.36,.046),sole)
    n=12
    levels=[(.045,.155),(.59,.035),(.685,.020)]
    verts=[(r*math.cos(i*2*math.pi/n),r*math.sin(i*2*math.pi/n),z) for z,r in levels for i in range(n)]
    faces=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(2) for i in range(n)]
    faces.append(tuple(range(2*n,3*n)))
    k.mesh('色あせた三角コーン',verts,faces,clay)


def weather(k,obj,style):
    """既存のW形断面とボルトはそのまま、波板だけに実寸の絵を割り当てる。"""
    import bpy
    me=obj.data
    material=k.mat('北原の波板 '+style,(.48,.46,.42))
    if len(me.materials)>1:return
    tree=material.node_tree
    tex=tree.nodes.new('ShaderNodeTexImage')
    tex.image=bpy.data.images.load(str(k.assets/('rail_'+style+'.png')),check_existing=True)
    shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
    me.materials.append(material)
    uv=me.uv_layers.active
    for poly in list(me.polygons)[:24]:
        poly.material_index=1
        for i in poly.loop_indices:
            v=me.vertices[me.loops[i].vertex_index].co
            uv.data[i].uv=(v.x/4,(v.z-.5)/.32)


def build(k):
    from mathutils import Matrix
    survey=Survey(k)
    for key,label,kind,lift,marks in RUNS:
        points=[survey.ground(m,lift) for m in marks]
        origin=points[0]
        s=k.station(*origin[:2])
        g=k.group('rail_'+key,label,s,lat=k.ll(*origin[:2])[0],lon=k.ll(*origin[:2])[1],
                  heading=0, note='写真 '+', '.join(dict.fromkeys('k'+m[0] for m in marks))+'。撮影高1.90 mから支持点を読取り。')
        g.location.z=origin.z
        lengths=[(b-a).length for a,b in zip(points,points[1:])]
        total=sum(lengths)
        # 既存部品は+Xに長く、-Yが車道正面。
        family,part,nominal=('r70_fence','steel_vertical',2) if kind=='fence' else ('r70_guardrail','w_beam',4)
        def sample(d):
            for a,b,length in zip(points,points[1:],lengths):
                if d<=length+1e-6:return a.lerp(b,min(1,d/length))
                d-=length
            return points[-1]
        count=max(1,round((total-(0 if kind=='fence' else 1.32))/nominal))
        for i in range(count):
            pad=0 if kind=='fence' else .66
            a=sample(pad+(total-2*pad)*i/count)
            b=sample(pad+(total-2*pad)*(i+1)/count)
            # 左右の路肩を逆にして、波板の表は必ず道路を向く。
            toward=Vector((*k.xy(*k.geo(k.station(*a[:2]))[:2]),a.z))-a
            direct=b-a
            if Vector((direct.y,-direct.x,0)).dot(toward)<0:a,b=b,a
            along=(b-a).normalized()
            left=Vector((-along.y,along.x,0)).normalized()
            rot=Matrix((along,left,along.cross(left))).transposed().to_euler()
            texture={'worn':part+'_cream','striped':part+'_rust'}.get(kind,part)
            o=k.part(family,part,texture)
            if kind in ('worn','striped'):weather(k,o,kind)
            o.location=a-origin
            o.rotation_euler=rot
            o.scale.x=(b-a).length/nominal
            if kind=='striped':
                if i%2==0:
                    ref=k.part('r70_delineator','rail_reflector')
                    scale=.7
                    ref.scale=(scale,scale,scale)
                    ref.location=o.location+along*.8+Vector((0,0,.78))
                    ref.rotation_euler=rot
        if kind!='fence':
            for d,inner in [(0,.66),(total,total-.66)]:
                a,b=sample(inner),sample(d)
                o=k.part(family,'w_beam_end','w_beam_end_rust' if kind=='striped' else 'w_beam_end')
                v=(b-a).normalized()
                o.rotation_euler.z=math.atan2(v.y,v.x)
                toward=Vector((*k.xy(*k.geo(k.station(*a[:2]))[:2]),a.z))-a
                if Vector((v.y,-v.x,0)).dot(toward)<0:o.scale.y=-1
                o.location=a-origin
        else:
            end=points[-1]-origin
            k.box('縦格子の端柱',end+Vector((0,0,.55)),(.067,.067,1.1),k.mat('黒の端柱',(.04,.047,.042)))
    for key,label,kind,mark,lift in ITEMS:
        p=survey.ground(mark,lift)
        s=k.station(*p[:2])
        lat,lon=k.ll(*p[:2])
        g=k.group(key,label,s,lat=lat,lon=lon,note='k'+mark[0]+'で根元を読取。')
        g.location.z=p.z
        if kind=='cone':
            orange_cone(k)
        elif kind=='stripe_cone':
            k.part('r70_construction','cone','cone_orange')
        elif kind=='post':
            o=k.part('r70_delineator','pole')
            o.scale=(.72,.72,.78)
        else:
            o=k.part('r70_construction','drum')
            o.scale=(.80,.80,.88)
    # 接写2方向で三角形に並ぶ3個と、手前のコーン・おもりを確認。
    slat,slon=json.loads((k.assets/'sign_locations.json').read_text())['laterwinding']
    anchor=Vector(k.xy(slat,slon))
    ss=k.station(*anchor)
    heading=math.radians(k.geo(ss)[2])
    right=Vector((math.cos(heading),-math.sin(heading)))
    front=Vector((math.sin(heading),math.cos(heading)))
    for key,label,dx,dy in [
        ('drum_sign_a','注意標識脇・黄縁が広く退色したドラム',-.29,-.34),
        ('drum_sign_b','注意標識脇・外側の赤白ドラム',.39,.04),
        ('drum_sign_c','注意標識脇・奥の赤白ドラム',-.29,.39),
        ('cone_sign_standing','注意標識前・直立した縞のコーン',.38,-.61),
        ('cone_sign_side','注意標識前・横倒しの縞のコーン',-.40,-.79),
        ('sign_foot_weight','注意標識前・緑の重し',.02,-.68)]:
        xy=anchor+right*dx+front*dy
        lat,lon=k.ll(*xy)
        g=k.group(key,label,ss,lat=lat,lon=lon,note='k21・k22の拡大写真 rail_drum_shots.json。注意標識の根元を基準に相対位置を推定。')
        g.location.z+=.13
        if key.startswith('drum'):
            o=k.part('r70_construction','drum')
            o.scale=(.80,.80,.88)
            if key=='drum_sign_a':
                import bpy
                faded=k.mat('色あせた市松と汚れ',(.47,.39,.29))
                nt=faded.node_tree
                tex=nt.nodes.new('ShaderNodeTexImage')
                tex.image=bpy.data.images.load(str(k.assets/'rail_drum_faded.png'),check_existing=True)
                nt.links.new(tex.outputs['Color'],next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color'])
                o.material_slots[0].link='OBJECT'
                o.material_slots[0].material=faded
                yellow=k.mat('褪せた黄土色の縁',(.53,.34,.074))
                k.cyl('下の黄色い縁',(0,0,.012),(0,0,.12),.298,yellow,n=20)
                k.cyl('上の黄色い縁',(0,0,.69),(0,0,.77),.30,yellow,n=20)
        elif key.startswith('cone'):
            o=k.part('r70_construction','cone','cone_orange')
            o.scale=(.84,.84,.84)
            if key=='cone_sign_side':
                o.rotation_euler.y=math.radians(-104)
                o.location.x=.12
                o.location.z=.15
        else:
            green=k.mat('緑の重しの樹脂',(.022,.26,.165))
            for x in (-.087,.087):
                k.box('緑の重し・両脚',(x,0,.102),(.14,.19,.204),green)
            k.box('緑の重し・持ち手',(0,0,.244),(.298,.11,.068),green)
