"""北原の県道沿いと、製材所の裏手に空中写真で確認できる棟。単位は m。"""
from pathlib import Path
import math
import sys

import bpy
from mathutils import Matrix

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kominoge_around_houses as kit

REPLACES = {
    'kh_arch': ['osm769682161'],
    'kh_north_shed': [],
    'kh_office': ['osm769682160'],
    'kh_gable': ['osm769682159'],
    'kh_back_annex': ['osm769669294'],
    'kh_back_store': ['osm769669295'],
    'kh_back_east': ['osm769669297'],
}

PALETTE = {
    'archskin':'b79179', 'archtrim':'504847', 'archend':'bbbcb4',
    'board1':'594e49', 'board2':'6b5a4b', 'board3':'76675f', 'board4':'574d45',
    'white_lap':'d3d2ca', 'weatherline':'b2b2a8', 'ivorymetal':'d9d8c9',
    'officeroof':'847564','creamwall':'e3d4aa','pillar':'b6ac91',
    'hedgestone':'8e8c80','lightmetal':'b8b7a2','agedcream':'cec6a5',
    'greenmetal':'767c74','distantroof':'8b8b81', 'palesiding':'cdcac0',
}

X = Matrix.Identity(4)
T = kit.translate
R = kit.turn


def material(key):
    name = 'K03家_' + key
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    rgb = bytes.fromhex(PALETTE.get(key) or kit.COLORS[key])
    rgba = [((c / 255 + .055) / 1.055)**2.4 if c > 10 else c / 3294.6 for c in rgb] + [1.]
    mat.diffuse_color = rgba
    shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value = rgba
    shader.inputs['Roughness'].default_value = .56 if key == 'glass' else .86
    if key=='archend' or key.startswith('board') and key[-1].isdigit():
        paint_surface(mat, shader, key, rgba)
    return mat


def paint_surface(mat, shader, key, rgba):
    # 曲面妻の塗装の剝離と木の縦筋。写真を読まず、周期の異なる自作の濃淡を合成する。
    from mathutils import noise, Vector
    size=128
    pixels=[]
    for j in range(size):
        v=j/size
        for i in range(size):
            u=i/size
            if key=='archend':
                coarse=noise.noise_vector(Vector((u*6.4,v*3.7,1.37)))[0]
                grain=noise.noise_vector(Vector((u*42,v*29,3.2)))[0]
                value=.91+.12*grain
                if coarse+.52*grain>.16:
                    value=.43+.18*max(0,grain)
            else:
                grain=noise.noise_vector(Vector((u*31,v*2.1,5.2)))[0]
                grain+=.44*noise.noise_vector(Vector((u*87,v*3.6,7.3)))[0]
                value=.99+.39*grain
            linear=[max(0.,min(1.,c*value)) for c in rgba[:3]]
            pixels.extend((*[12.92*c if c <= .0031308 else 1.055*c**(1/2.4)-.055 for c in linear],1.))
    img=bpy.data.images.new('北原県道_'+key, width=size, height=size)
    img.pixels.foreach_set(pixels)
    art = Path(__file__).resolve().parents[1] / 'assets/landmarks/kitahara_around/textures'
    art.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(art / (img.name + '.png'))
    img.file_format = 'PNG'
    img.save()
    img.pack()
    tex=mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image=img
    mat.node_tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])


def emit(parts, name):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(parts.vertices, [], parts.faces)
    mesh.update()
    keys = list(dict.fromkeys(parts.material_keys))
    for k in keys:
        mesh.materials.append(material(k))
    uv = mesh.uv_layers.new(name='UVMap')
    for poly, key, coords in zip(mesh.polygons, parts.material_keys, parts.uvs):
        poly.material_index = keys.index(key)
        for idx, coord in zip(poly.loop_indices, coords):
            uv.data[idx].uv = coord
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    return ob


def curved_roof(g, west, east, south, north, eave, rise, exposed_length):
    """県道側は妻。北の列だけは西端が開いていて、弓状の枠越しに空が見える。"""
    mid, radius = (south+north)/2, (north-south)/2
    sections = 14
    def arc(x, inset=0, drop=0):
        return [(x, mid-(radius-inset)*math.cos(math.pi*i/sections),
                 eave+(rise-inset)*math.sin(math.pi*i/sections)-drop) for i in range(sections+1)]
    skin = west+exposed_length
    for i in range(sections):
        f,b = arc(skin),arc(east)
        g.polygon('archskin',[f[i],b[i],b[i+1],f[i+1]],X)
    for x in (west,east):
        a = arc(x); inn = arc(x,.095)
        for i in range(sections):
            frame=[a[i],a[i+1],inn[i+1],inn[i]]
            g.polygon('archtrim',frame if x==west else frame[::-1],X)
    # 板金の立ちはぜと開いた先端の縁。角度ごとの垂木は端の弧に沿う。
    for x in sorted({west, skin, west+(east-west)*.35, west+(east-west)*.67, east}):
        a = arc(x,-.018)
        for i in range(sections):
            g.beam('archtrim',a[i],a[i+1],.021,X,4)
    if not exposed_length:
        # 妻板は半楕円。中心からの三角扇で巻き順をそろえる。
        for x in (west+.01,east-.01):
            strip=arc(x,.10)
            for a,b in zip(strip,strip[1:]):
                pts=[(x,mid,eave-.012),a,b]
                g.polygon('archend',pts if x<0 else pts[::-1],X)
            g.box('archtrim',x-.02,x+.02,mid-.03,mid+.03,eave,eave+rise-.12,X)
    else:
        strip=arc(west)
        for i in range(0,sections+1,2):
            a=strip[i];g.beam('archtrim',a,(skin,a[1],a[2]),.043,X,4)
        g.beam('archtrim',(west,mid,eave),(west,mid,eave+rise-.08),.040,X,4)
        for z_frac in (.23,.51,.76):
            chord=(radius-.07)*math.sqrt(1-z_frac*z_frac)
            z=eave+z_frac*rise
            g.beam('archtrim',(west+.29,mid-chord,z),(west+.29,mid+chord,z),.033,X,4)
    for y in (south,north):
        g.box('archtrim',west,east,y-.038,y+.038,eave-.13,eave+.04,X)


def arch_building():
    g=kit.Parts()
    # 南の丸屋根は切妻の西端が道寄り。北の列は一部後退し、西に開きがある。
    south, join, north = -4.00,-.99,2.99
    west,east = -4.70,8.05
    seat = 5.32
    g.box('hedgestone',west,east,south,join,0,.15,X)
    g.box('board2',west+.025,east,south+.02,join,.15,2.76,X)
    for i in range(16):
        u=south+(join-south)*i/16
        g.box(('board1','board2','board3','board2','board4')[i%5],
              west-.009,west+.019,u+.008,u+(join-south)/16-.008,.16,2.76,X)
    g.box('white_lap',west,east,south,join,2.76,seat,X)
    for z in (2.83,3.05,3.31,3.57,3.83,4.09,4.35,4.61,4.87):
        g.box('weatherline',west-.012,east,south-.01,south,z,z+.012,X)
        g.box('weatherline',west-.014,west,south,join,z,z+.012,X)
    front=T(west,0,0)@R(270)
    kit.fitting(g,front,-2.45,3.25,2.23,1.47,'glass')
    g.box('white_lap',-3.58,-1.32,.075,.089,3.26,4.73,front)
    for j in range(15):
        z=3.29+j*.096
        g.box('weatherline',-3.56,-1.34,.089,.094,z,z+.010,front)
    g.box('archtrim',-3.57,-1.33,.09,.12,3.24,3.29,front)
    g.box('metal',-2.47,-2.43,.09,.11,3.26,4.74,front)
    side=T(y=south)@R(180)
    for u,style in [(-3.85,'shutter'),(-1.75,'glass'),(.70,'glass'),(3.1,'glass'),(5.74,'glass')]:
        kit.fitting(g,side,-u,3.07,1.55,1.55,style)
    g.box('wood',west,east,south-.03,south+.09,2.65,2.83,X)
    # 一階南側の浅い下屋と引戸。道路からは庇の下の骨組みが見える。
    for u in (-1.7,1.20,3.7,6.15):
        g.box('agedcream',u-1.08,u+1.08,south-.055,south,.26,2.37,X)
        g.box('board1',u-.024,u+.024,south-.075,south-.057,.26,2.37,X)
    for u in (west+.15, -.15,4.2,east-.1):
        g.box('board2',u-.057,u+.057,south-.87,south-.75,0,2.61,X)
    g.polygon('officeroof',[(west,south-.96,2.51),(east,south-.96,2.51),
                            (east,south+.04,2.78),(west,south+.04,2.78)],X)
    back_west=-2.84
    g.box('board2',back_west+2.20,east,join,north,.15,2.76,X)
    g.box('white_lap',back_west+2.20,east,join,north,2.76,seat,X)
    north_face=T(y=north)
    kit.fitting(g,north_face,3.48,3.39,1.87,.91,'glass')
    g.box('trim',2.42,4.54,0,.20,4.36,4.40,north_face)
    g.box('hedgestone',back_west+2.20,east,join,north,0,.15,X)
    for y in (join+.04,north-.04):
        g.box('archtrim',back_west-.065,back_west+.065,y-.064,y+.064,.00,seat,X)
    g.box('archtrim',back_west,east,join,north,2.60,2.75,X)
    g.box('archtrim',back_west,back_west+.13,join,north,seat-.16,seat+.03,X)
    curved_roof(g,west-.13,east+.15,south-.11,join+.02,seat,1.68,0)
    curved_roof(g,back_west-.13,east+.15,join+.07,north+.10,seat,1.49,2.4)
    return g


def part(g,frame,width,depth,eave,rise,shape,wall,cover,openings):
    kit.structure(g,frame,dict(size_m=[width,depth], eave_m=eave, rise_m=rise,
                               shape=shape, wall=wall, cover=cover,
                               overhang=.25, openings=openings))


def north_shed():
    g=kit.Parts()
    west,east=-3.30,3.30
    south,ridge,north=-7.75,3.11,7.75
    zlow,zridge=2.60,4.19
    wallx=west+.11
    # 張り出しの長い側には駐車用の開口がある。西の側板は縦に継いである。
    g.box('lightmetal',wallx,wallx+.10,south+.12,north-.12,.05,zlow,X)
    for i in range(21):
        u=south+.13+i*.72
        g.box('metal',wallx-.028,wallx,u,u+.042,.08,zlow,X)
    for side in (west,east):
        g.polygon('net',[(side,south,zlow),(side,ridge,zridge),(side,north,zlow)]
                  if side==east else [(side,north,zlow),(side,ridge,zridge),(side,south,zlow)],X)
        for j in range(14):
            y=south+.35+j*1.12
            z=zlow+(zridge-zlow)*(y-south)/(ridge-south) if y<ridge else zlow+(zridge-zlow)*(north-y)/(north-ridge)
            g.box('steel',side-.025,side+.025,y-.025,y+.025,zlow-.01,z,X)
    for y0,z0,y1,z1 in ((south,zlow,ridge,zridge),(ridge,zridge,north,zlow)):
        g.polygon('metal',[(west,y0,z0),(east,y0,z0),(east,y1,z1),(west,y1,z1)],X)
        for i in range(10):
            u=west+i*(east-west)/9
            g.beam('lightmetal',(u,y0,z0+.02),(u,y1,z1+.02),.028,X,4)
    g.box('lightmetal',west,east,north-.12,north-.04,.03,zlow,X)
    g.box('greenmetal',east-.13,east-.05,south,north,.05,zlow,X)
    for x in (west+.15,east-.15):
        g.box('steel',x-.045,x+.045,south+.04,south+.13,.02,zlow,X)
    g.box('greenmetal',west+.14,west+.24,south+.12,north-.1,0,.08,X)
    return g


def road_office():
    g=kit.Parts()
    part(g,X,11.20,8.72,5.60,.29,'shed','ivorymetal','officeroof',{
        'left':[(-.22,.56,1.75,.82,'glass'),(.26,.30,.91,1.92,'door'),
                (-.22,3.02,1.69,1.17,'glass'),(.27,3.02,1.69,1.17,'glass')],
        'back':[(-.24,3.0,1.69,1.17,'glass'),(.27,3.0,1.69,1.17,'glass')]})
    for k in range(32):
        u=k*8.18/32-4.09
        g.box('weatherline',-5.36,-5.35,u,u+.016,.30,5.55,X)
    return g


def cream_house():
    g=kit.Parts()
    part(g,T(x=1.5),14.5,9.30,5.75,1.65,'gable','creamwall','slate',{
        'back':[(-.20,3.46,1.69,1.17,'glass'),(.19,3.46,1.69,1.17,'glass')],
        'left':[(.18,.29,.93,1.98,'door'),(-.30,3.10,.68,1.64,'glass')]})
    # 西の正面は、三角の妻を角柱2本で持ち上げた深い玄関。
    part(g,T(-7.35,1.12),4.50,7.06,5.75,1.65,'gablecanopy','pillar','slate',{})
    g.box('creamwall',-9.45,-5.76,-2.42,-2.25,2.73,5.75,X)
    kit.fitting(g,T(-7.45,-2.45,0)@R(180),0,3.24,1.48,1.39,'glass')
    # 北側から見える深い開口の両脇はこげ茶の角柱で、上部は白い袖壁。
    for x in (-9.35,-5.96):
        g.box('wood',x-.19,x+.19,4.30,4.64,0,5.72,X)
    inset=T(y=4.39)
    g.box('creamwall',-9.22,-5.99,-.14,0,4.96,5.73,inset)
    for x0,x1 in [(-9.22,-8.63),(-6.62,-5.99)]:
        g.box('creamwall',x0,x1,-.14,0,2.76,4.96,inset)
    g.box('pillar',-8.65,-6.59,-.18,-.03,4.85,4.99,inset)
    for u in (-8.62,-6.62):
        g.box('ivorymetal',u-.045,u+.045,-.16,0,2.82,4.87,inset)
    for y in (-2.11,4.33):
        g.box('pillar',-9.45,-8.90,y-.22,y+.22,0,5.73,X)
    g.box('creamwall',-9.45,-8.98,-2.32,4.55,4.93,5.71,X)
    for i in range(8):
        y0=-2.11+6.44*i/8
        y1=-2.11+6.44*(i+1)/8
        z0=4.20+.72*math.sin(math.pi*i/8)
        z1=4.20+.72*math.sin(math.pi*(i+1)/8)
        g.polygon('creamwall',[(-9.46,y0,z0),(-9.46,y0,4.94),
                               (-9.46,y1,4.94),(-9.46,y1,z1)],X)
    for y in (-1.93,4.16):
        g.box('creamwall',-9.45,-8.98,y-.34,y+.34,3.90,4.60,X)
    g.polygon('creamwall',[(-9.43,-2.32,5.74),(-9.43,1.115,7.34),(-9.43,4.55,5.74)],X)
    for y in (-2.11,1.12,4.33):
        g.beam('pillar',(-9.47,1.12,5.80),(-9.47,y,7.22 if y==1.12 else 6.0),.048,X,4)
    # 南側の屋根には二つの小さな段屋根。
    for u in (-2.38,2.24):
        part(g,T(u,-2.57,5.56)@R(90),3.16,2.38,.80,.57,'gable','creamwall','slate',{})
    g.box('ivorymetal',-5.81,-5.75,-4.09,-2.45,.11,2.24,X)
    for j in range(16):
        z=.2+j*.12
        g.box('weatherline',-5.827,-5.815,-4.07,-2.46,z,z+.016,X)
    # 2視点で求めた西妻の頂を写真の高さに合わせる。
    for vertex in g.vertices:
        vertex.z *= 1.09
    return g


def build(add):
    # 軽い裏棟は屋根四隅が読める範囲まで。窓の寸法は外形比較用の推定。
    back=kit.Parts()
    part(back,X,6.91,6.74,2.62,.56,'gable','agedcream','lightmetal',{
        'right':[(.0,.30,1.3,1.9,'door')], 'back':[(.12,1.1,1.24,.75,'glass')]})
    store=kit.Parts()
    part(store,X,4.70,4.02,2.25,.32,'shed','palesiding','greenmetal',{
        'left':[(0,.3,.88,1.66,'door')]})
    east=kit.Parts()
    part(east,T(x=.94,y=.35),10.25,6.67,4.07,.96,'gable','palesiding','distantroof',{
        'back':[(-.22,1.12,1.69,1.17,'glass'),(.26,1.12,1.69,1.17,'glass')],
        'left':[(0,.29,.88,1.88,'door')]})
    part(east,T(-4.78,-2.16),2.15,2.49,2.17,.32,'shed','palesiding','greenmetal',{})
    objects=[
        ('kh_arch','県道64号の二連丸屋根',35.5193803,139.2314976,-3.3,arch_building(),
         ['k27_R','round_roof'], '白い二階と木の一階。西妻を2列に分け、北の手前は開放。'),
        ('kh_north_shed','県道64号の銀色の倉庫',35.5198688,139.2315114,-7.1,north_shed(),
         ['north_shed','north_shed_return','round_roof'],'県道から見える西妻の頂と南西角を2撮影点で交会。奥行きは推定。'),
        ('kh_office','県道64号の白い事務所',35.5195735,139.2316100,-7.2,road_office(),
         ['round_roof','k27_R'],'白い縦板の事務所。北・東側の開口は省略。'),
        ('kh_gable','県道64号のクリーム色の住宅',35.5196851,139.2316229,-8.0,cream_house(),
         ['round_roof','k27_R'],'濃色の切妻と二つの小屋根。妻の下は柱で支えた入口。'),
        ('kh_back_annex','製材所裏の淡色の別棟',35.5183585,139.2316805,37.0,back,
         ['aerial_junction','k24_R','k26_R'],'淡色の屋根を空中写真で採寸。地上から外壁は隠れ、用途・軒高・開口は推定。'),
        ('kh_back_store','製材所裏の小型付属棟',35.5184031,139.2317241,36.8,store,
         ['aerial_junction','k24_R','k26_R'],'隣の淡色屋根と接して見える小型の別棟。外壁と開口は推定。'),
        ('kh_back_east','湖側の林際の家',35.5186055,139.2321666,-5.4,east,
         ['aerial_junction','east_road','rear_houses'],'屋根外周と南西の張り出しは空中写真から。住宅用途・階構成・窓割りは推定。'),
    ]
    for key,name,lat,lon,angle,parts,photos,notes in objects:
        ob=emit(parts,key+'_'+name)
        add(key,name,lat,lon,angle,[ob],True,photos,notes)
