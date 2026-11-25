"""宮ヶ瀬北原の山の神橋、熊野橋、湖側の側道橋と取り付き柵。"""
import math
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

# 親柱の中央。既存中心線から置かず、各3視点の視線交会位置を採用。
ROWS = {
    'mount_l': ((35.5157866,139.2328438), (35.5162763,139.2326560), 29519.18,29576.12),
    'mount_r': ((35.5158107,139.2329426), (35.5163038,139.2327478), 29518.99,29576.47),
    'bear_l': ((35.5169682,139.2321882), (35.5171920,139.2317231), 29667.63,29716.80),
    'bear_r': ((35.5170312,139.2322346), (35.5172553,139.2317738), 29668.08,29716.55),
}


def material(k,key,rgb,alpha=False):
    m=k.mat('橋_'+key,rgb)
    nodes=m.node_tree.nodes
    bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    tex=nodes.new('ShaderNodeTexImage')
    tex.image=bpy.data.images.load(str(k.assets/('bridge_'+key+'.png')),check_existing=True)
    m.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
    if alpha:
        m.node_tree.links.new(tex.outputs['Alpha'],bs.inputs['Alpha'])
    return m


def uv_project(obj,period):
    """路面からの高さとメートル換算した長手位置で模様の密度を揃える。"""
    mesh=obj.data
    uv=mesh.uv_layers.new(name='UVMap')
    for poly in mesh.polygons:
        direction=max(range(3),key=lambda i:abs(poly.normal[i]))
        for idx in poly.loop_indices:
            x,y,z=mesh.vertices[mesh.loops[idx].vertex_index].co
            if direction==0:u,v=y,z
            elif direction==1:u,v=x,z
            else:u,v=y,x
            uv.data[idx].uv=(u/period[0],v/period[1])
    return obj


CORNERS=((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))
CUBE=((3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))


class Blocks:
    """同じ材質の角材を1メッシュにまとめる。"""
    def __init__(self):
        self.v=[]
        self.f=[]

    def add(self,center,size):
        i=len(self.v)
        self.v.extend(tuple(c+a*w/2 for c,a,w in zip(center,corner,size)) for corner in CORNERS)
        self.f.extend(tuple(i+a for a in face) for face in CUBE)

    def put(self,k,name,mat,uv=(3,1.2)):
        return uv_project(k.mesh(name,self.v,self.f,mat),uv)


def setup_row(k,key,description,side_bridge=False):
    p,q,start,end=ROWS[key]
    a,b=Vector(k.xy(*p)),Vector(k.xy(*q))
    vec=b-a
    heading=math.degrees(math.atan2(vec.x,vec.y))%360
    length=vec.length
    if side_bridge:
        # 写真で見える側道橋側の柵。車道側の銘板の中心より外へ約2.45 m。
        hx,hy=vec.y/length,-vec.x/length
        a+=Vector((2.45*hx,2.45*hy))-vec.normalized()*((50-length)/2)
        p=k.ll(*a)
        length=50
    offset=((a-Vector(k.xy(*k.geo(start)[:2]))).dot(Vector((vec.y,-vec.x)).normalized()))
    old='data/manual/s5_bridges.json / osm_id '+('131561916' if key.startswith('mount') else '131561911')
    parent=k.group(key+'_bridge'+('_outer' if side_bridge else ''),description,start,offset=offset,
                   lat=p[0],lon=p[1],heading=heading,replaces=[] if side_bridge else [old+'（該当側の欄干・親柱）'],
                   note='端の親柱を実撮影位置3か所ずつから推定。外側は側道橋の幅を写真から推定。' if side_bridge else '端の親柱を実撮影位置3か所ずつから推定。')
    parent.rotation_euler.x=math.atan2(k.z(end)-k.z(start),length)
    return length


def prism(k,name,yz,width,mat):
    """傾斜した天端を持つ親柱、または折れ板の断面を押し出す。"""
    count=len(yz)
    vertices=[(x,y,z) for x in (-width/2,width/2) for y,z in yz]
    # 凹多角形にも対応する。輪郭を YZ 平面から見て反時計回りにそろえる。
    signed=sum(yz[i][0]*yz[(i+1)%count][1]-yz[(i+1)%count][0]*yz[i][1] for i in range(count))
    if signed<0:return prism(k,name,list(reversed(yz)),width,mat)
    tris=tessellate_polygon([[Vector(v) for v in vertices[:count]]])
    faces=[tuple(reversed(t)) for t in tris]+[tuple(j+count for j in t) for t in tris]
    faces += [(i,(i+1)%count,(i+1)%count+count,i+count) for i in range(count)]
    return uv_project(k.mesh(name,vertices,faces,mat),(2.6,1.45))


def plaque(k,x,y,z,normal,w,h,mat):
    n=Vector(normal)
    right=Vector((0,0,1)).cross(n)
    o=Vector((x,y,z))
    points=[o+right*dx+Vector((0,0,dz)) for dx,dz in ((-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2))]
    obj=k.mesh('橋名の銘板',points,[(0,1,2,3)],mat)
    uv=obj.data.uv_layers.new(name='UVMap')
    for i,p in enumerate(((0,0),(1,0),(1,1),(0,1))):uv.data[i].uv=p


def concrete_parapet(k,length,mat):
    """横長の開口が貫通する壁。穴の内側四面もつなぐ。"""
    y0,y1=.54,length-.54
    count=round((y1-y0)/1.35)
    pitch=(y1-y0)/count
    coords=[y0]
    for i in range(count):
        mid=y0+(i+.5)*pitch
        clear=.88 if i%5==1 else .56
        coords.extend((mid-clear/2,mid+clear/2))
    coords.append(y1)
    levels=[.12,.75,.95,1.12]
    vs=[]
    fs=[]
    indexes={}
    def vertex(side,i,j):
        key=(side,i,j)
        if key not in indexes:
            indexes[key]=len(vs)
            vs.append((side*.15,coords[i],levels[j]))
        return indexes[key]
    cells={(i,j) for i in range(len(coords)-1) for j in range(3) if j!=1 or not i%2}
    for i,j in sorted(cells):
        corners=((i,j),(i+1,j),(i+1,j+1),(i,j+1))
        l=[vertex(-1,*a) for a in corners]
        r=[vertex(1,*a) for a in corners]
        fs.extend((tuple(reversed(l)),r))
        for side,neighbor in enumerate(((i,j-1),(i+1,j),(i,j+1),(i-1,j))):
            if neighbor not in cells:
                a,b=side,(side+1)%4
                fs.append((l[a],l[b],r[b],r[a]))
    uv_project(k.mesh('横長の穴が貫通するコンクリート欄干',vs,fs,mat),(4.75,1.2))


def mountain(k,side,m):
    is_left=side<0
    key='mount_l' if is_left else 'mount_r'
    length=setup_row(k,key,'山の神橋・'+('山側' if is_left else '湖側'))
    curb=Blocks()
    # 山側は排水溝沿いの狭い段、湖側は連続した細い舗装の歩道。
    depth=.58 if is_left else .91
    curb.add((-side*(depth-.31)/2,length/2,.075),(depth,length+1.05,.15))
    curb.put(k,'山の神橋の歩道の段',m['curb'])
    concrete_parapet(k,length,m['concrete'])
    for i,t in enumerate((0,length)):
        toward=1 if i==0 else -1
        contour=[(-.67,.14),(.67,.14),(.67,1.45),(.33,1.45),(-.2,1.14),(-.67,1.13)]
        post=prism(k,'山の神橋の傾斜した親柱',[(a*toward,z) for a,z in contour],.46,m['masonry'])
        if is_left:
            post.rotation_euler.z=math.radians(90 if i==0 else -90)
            post.location=(-.32,t,0)
            face=(0,-toward,0)
            plaque(k,-.32,t-.231*toward,.80,face,.62,.215,m['mount_name' if i==0 else 'mount_partial'])
        else:
            post.location=(0,t,0)
            plaque(k,-.231,t,.80,(-1,0,0),.65,.22,m['mount_kana' if i==0 else 'mount_name'])


def bear(k,side,m,outer=False):
    key='bear_l' if side<0 else 'bear_r'
    name='熊野橋側道橋・湖側の欄干と歩道' if outer else '熊野橋・'+('山側' if side<0 else '湖側')
    length=setup_row(k,key,name,outer)
    rail=Blocks()
    curb=Blocks()
    if outer:
        curb.add((-1.05,length/2,.1),(2.52,length,.2))
        paving=Blocks()
        paving.add((-1.02,length/2,.21),(2.27,length-.1,.02))
        paving.put(k,'側道橋の歩道舗装',m['pavement'])
    else:
        curb.add((-.04*side,length/2,.095),(.55,length+1.15,.19))
    curb.put(k,'熊野橋の地覆',m['curb'])
    count=round(length/2)
    pitch=length/count
    if outer:
        for z,thick in ((.39,.05),(.83,.06),(1.31,.065)):
            rail.add((0,length/2,z),(.065,length,thick))
    else:
        for z,h in ((.43,.117),(.90,.112),(1.087,.103)):
            rail.add((side*-.048,length/2,z),(.117,length,h))
    for i in range(count+1):
        y=i*pitch
        if outer or 0<i<count:
            rail.add((.044*side,y,.73 if outer else .639),(.085,.099,1.08 if outer else .90))
    # 柱間ごとの細格子は同じメッシュを参照。親柱に隠れる両端のみ別形状。
    panel_data={}
    for i in range(count):
        kind='all' if outer or 0<i<count-1 else 'start' if i==0 else 'end'
        if kind not in panel_data:
            section=Blocks()
            for picket in range(1,13):
                py=picket*pitch/13
                if kind=='start' and py<.40 or kind=='end' and py>pitch-.40:
                    continue
                section.add((side*.028,py,.86 if outer else .664),
                            (.036,.025 if outer else .051,.86 if outer else .41))
            o=section.put(k,'同寸で繰り返す縦格子',m['brown'],(3.6,.64))
            panel_data[kind]=o.data
        else:
            o=k.attach(bpy.data.objects.new('同寸で繰り返す縦格子',panel_data[kind]))
        o.location.y=i*pitch
    rail.put(k,'細格子と上下の横材',m['brown'],(3.6,.64))
    if outer:
        # 側道橋そのものにも両側に転落防止柵がある。
        # k11_f の斜め視点では本橋の太い横材・側道橋手前・湖側の3列を分離できる。
        inner=Blocks()
        x_inner=-1.84
        for z in (.40,1.245):
            inner.add((x_inner,length/2,z),(.06,length,.064))
        segment=Blocks()
        for i in range(13):
            segment.add((x_inner,pitch*i/13,.82),(.028,.024,.78))
        bars=segment.put(k,'側道橋の内側の細格子',m['brown'])
        for i in range(1,count):
            copy=k.attach(bpy.data.objects.new('側道橋の内側の細格子',bars.data))
            copy.location.y=i*pitch
        for i in range(count+1):
            inner.add((x_inner,i*pitch,.74),(.073,.077,1.035))
        for y in (0,length):
            # 内側柵だけを車道に向けて折り返し、外側手すりまでの通路を開ける。
            for z in (.42,1.245):
                inner.add((x_inner-.23,y,z),(.46,.064,.067))
            inner.add((x_inner-.46,y,.76),(.07,.08,1.05))
            inner.add((0,y,.76),(.08,.08,1.12))
        inner.put(k,'側道橋の内側手すりと折り返し',m['brown'])
        return
    for i,y in enumerate((0,length)):
        gran=Blocks()
        for z,sx,sy,h in ((.235,.46,.83,.10),(.32,.38,.74,.07),(.695,.35,.72,.68),
                          (.43,.41,.80,.084),(.97,.42,.80,.081),(1.117,.405,.79,.118)):
            gran.add((0,y,z),(sx,sy,h))
        gran.put(k,'熊野橋の石の親柱',m['granite'],(.57,.58))
        # 暗めの目地を帯の間にだけ入れる。
        cuts=Blocks()
        for oy in (-.22,-.055,.10,.23):
            for az in (.525,.855):
                cuts.add((-.1757*side,y+oy,az),(.002,.007,.097))
        cuts.put(k,'親柱の短い石目地',m['joint'])
        approach=-1 if i==0 else 1
        run=1.75
        endrail=Blocks()
        for z,h in ((.43,.117),(.90,.112),(1.087,.103)):
            endrail.add((side*-.048,y+approach*run/2,z),(.117,run,h))
        for index in range(3,12):
            endrail.add((side*.028,y+approach*run*index/12,.664),(.036,.051,.41))
        endrail.add((side*.044,y+approach*run,.639),(.085,.099,.90))
        endrail.put(k,'親柱より先に続く袖の格子',m['brown'])
        extension=Blocks()
        extension.add((-.04*side,y+approach*1.15,.095),(.55,1.15,.19))
        extension.put(k,'親柱の先の地覆',m['curb'])
        key='bear_name' if (i==0)==(side<0) else 'bear_kana'
        mat=m[key+('_stone' if side<0 else '')]
        plaque(k,-.178*side,y,.694,(-side,0,0),.588,.212,mat)


def white_fence(k,m,near):
    if near:
        s,end=29502.9,29518.5
        startp=k.geo(s,8.55)[:2]
        endp=ROWS['mount_r'][0]
    else:
        s,end=29577.0,29581.75
        startp=(35.51631127,139.23274618)
        endp=(35.51634461,139.23273368)
    a,b=Vector(k.xy(*startp)),Vector(k.xy(*endp))
    v=b-a
    heading=math.degrees(math.atan2(v.x,v.y))%360
    # 柱の中心から半分を空け、コンクリートの袖に金属柵を当てる。
    if near:b-=v.normalized()*.59
    length=(b-a).length
    p=k.ll(*a)
    g=k.group('mount_mesh_'+('south' if near else 'north'),'山の神橋・'+('札掛側' if near else '北原側')+'の白い網付き柵',
              s,lat=p[0],lon=p[1],heading=heading,note='札掛側は依頼区間始点から。金網の高さ・幅・さびた継手は写真推定。')
    g.rotation_euler.x=math.atan2(k.z(end)-k.z(s),length)
    frame=Blocks()
    pieces=max(2,round(length/1.85))
    dy=length/pieces
    for i in range(pieces+1):
        y=i*dy
        k.cyl('ガードレールの白支柱',(.04,y,.02),(.04,y,1.14),.052,m['white'],9)
        for loc in (-.13,.13):
            if 0<y+loc<length:
                frame.add((.0,y+loc,.987),(.032,.032,.334))
        if i==pieces: continue
        wy=y+dy*.5
        if near and i==1:
            frame.add((-.092,y+.10,.637),(.014,.29,.294))
        for z in (.809,1.157):
            frame.add((.0,wy,z),(.03,dy-.18,.027))
        # 交差する細線は透過の絵。支柱・枠・胴の波板は立体。
        w=dy-.25
        vs=[(0,wy-w/2,.818),(0,wy+w/2,.818),(0,wy+w/2,1.147),(0,wy-w/2,1.147)]
        o=k.mesh('白い菱形金網',vs,[(3,2,1,0)],m['wire'])
        uv=o.data.uv_layers.new(name='UVMap')
        for idx in range(4):
            vi=o.data.loops[idx].vertex_index
            uv.data[idx].uv=(vs[vi][1]/.081,vs[vi][2]/.15)
    frame.add((.02,length/2,.189),(.033,length,.042))
    frame.put(k,'金網の白い鉄枠',m['white'])
    section=[(-.070,.454),(-.135,.510),(-.045,.610),(-.135,.706),(-.080,.760)]
    vs=[(x,y,z) for y in (0,length) for x,z in section]
    obj=k.mesh('白い波形ガードレール',vs,[(i,i+5,i+6,i+1) for i in range(4)],m['white'])
    if near:
        y=max(.3,min(length-.3,29507.8-s))
        k.box('赤錆の出た継ぎ板',(-.145,y,.613),(.018,.35,.28),m['rust'])
        for yy in (-.12,.12):
            for zz in (.55,.68):
                k.cyl('継ぎ板のボルト',(-.15,y+yy,zz),(-.17,y+yy,zz),.012,m['joint'],6)


def approach_light(k,m):
    k.group('mount_approach_light','山の神橋手前の照明柱と箱',29503.25,5.86,lat=35.51567286,lon=139.23298723,
            collision=True,note='k00_b と k01_b の同じ照明柱。箱を別柱にはしない。')
    k.cyl('照明柱',(0,0,.02),(0,0,5.93),.104,m['steel'],12)
    points=[(0,0,5.90),(-.03,0,6.35),(-.13,0,6.73),(-.36,0,7.06),(-.72,0,7.32),(-1.23,0,7.47),(-1.85,0,7.52)]
    for a,b in zip(points,points[1:]):k.cyl('曲がった照明の腕',a,b,.041,m['steel'],8)
    k.box('道路照明の傘',(-2.04,0,7.51),(.55,.253,.143),m['joint'])
    k.box('照明の下面',(-2.04,0,7.441),(.46,.204,.021),m['lens'])
    k.box('照明柱の箱',(.148,.02,2.12),(.17,.28,.345),m['cabinet'])
    for z in (1.99,2.25,3.04):
        k.cyl('箱を留める鋼帯',(0,0,z),(0,0,z+.022),.108,m['joint'],12)
    cable=[(.16,.035,1.951),(.18,.038,1.77),(.26,.04,1.59),(.28,.06,1.45),(.19,.06,1.39),(.08,.06,1.47)]
    for a,b in zip(cable,cable[1:]):k.cyl('箱から下りる配線',a,b,.014,m['joint'],6)


def build(k):
    m={key:material(k,key,rgb) for key,rgb in {
        'masonry':(.17,.16,.11),'concrete':(.246,.228,.205),'brown':(.103,.076,.061),'granite':(.325,.326,.29),
        'mount_kana':(.16,.14,.10),'mount_name':(.16,.14,.10),'bear_kana':(.29,.28,.24),'bear_name':(.29,.28,.24),
        'bear_kana_stone':(.39,.38,.32),'bear_name_stone':(.39,.38,.32),'mount_partial':(.16,.14,.10),
    }.items()}
    m['wire']=material(k,'wire',(.84,.84,.76),alpha=True)
    for name,col in {'curb':(.251,.246,.220),'pavement':(.145,.143,.139),'joint':(.085,.078,.067),'white':(.70,.707,.66),
                     'rust':(.235,.065,.022),'cabinet':(.55,.55,.48),'steel':(.318,.331,.335),
                     'lens':(.73,.72,.66)}.items():
        m[name]=k.mat('橋_'+name,col)
    for side in (-1,1):mountain(k,side,m)
    for side in (-1,1):bear(k,side,m)
    bear(k,1,m,outer=True)
    white_fence(k,m,near=True)
    white_fence(k,m,near=False)
    approach_light(k,m)
