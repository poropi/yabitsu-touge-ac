"""県道70号の間知積の部品と、64号を挟んだ壁・柵。距離と位置は現地写真からの推定。"""
import json
from math import atan2, ceil, cos, degrees, hypot, pi, radians, sin, sqrt, tan

import bpy
from mathutils import Vector, Matrix

TILE_M = 1.8 * sqrt(2)
CAMERA_H = 1.90
FOCAL = 750/tan(radians(49))
BATTER = .28
CAP_H = .10

# (撮影番号, 画像横位置, 壁裾の縦位置, 天端の縦位置)。1500×1000 の元写真。
# 道路左の開口、右の歩道から隔たる壁の始終点を別々にする。
OBSERVED = [
    ('west_entry','左・最初の橋の手前','L','gray',[(0,15,758,493),(0,750,761,489),(0,1090,757,534)]),
    ('west_between','左・橋と橋の間','L','gray',[(5,1300,755,632),(6,750,762,493),(7,750,746,497),(8,750,746,507),(9,750,744,515),(10,750,738,509),(11,230,716,507)]),
    ('east_between','右・橋と橋の間','R','gray',[(7,345,800,780),(7,80,811,474),(8,750,814,453),(9,750,801,465),(10,750,807,454),(10,105,794,473)]),
    ('west_after','左・格子の橋から通路まで','L','brown',[(14,1100,711,510),(15,750,708,488),(16,750,693,493),(17,363,682,509)]),
    ('west_middle','左・通路の先','L','gray',[(17,921,677,509),(18,750,682,459),(19,750,689,471),(20,750,712,471),(21,750,746,490),(22,750,747,498),(23,750,745,504),(24,750,744,506)]),
    ('west_end','左・交差点手前','L','brown',[(24,750,744,506),(24,1395,743,345),(25,750,741,371),(26,750,703,401),(26,1190,696,532)]),
    ('east_bridge_end','右・格子の橋の先の切り下げ','R','moss',[(14,666,687,678),(14,385,697,329),(14,50,712,227),(15,1420,698,210),(15,1000,698,195),(15,750,697,190),(15,400,698,330),(15,60,700,495),(16,708,696,674)]),
    ('east_yard_end','右・製材所側の切り下げ','R','moss',[(21,817,686,680),(21,400,676,397),(21,240,687,349),(21,75,684,427),(22,1450,691,554)]),
]

NET_TOPS = [((590,398),(795,146)), ((645,402),(943,182)), ((694,407),(1058,210)),
            ((739,410),(1155,235)), ((780,414),(1234,250)), ((820,417),(1303,263))]


def art_material(k, name, filename, color, alpha=False, relief=False):
    m = k.mat(name,color)
    tree = m.node_tree
    p = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(k.assets/filename),check_existing=True)
    tree.links.new(tex.outputs['Color'],p.inputs['Base Color'])
    if alpha:
        tree.links.new(tex.outputs['Alpha'],p.inputs['Alpha'])
        m.surface_render_method = 'DITHERED'
    if relief:
        depth = tree.nodes.new('ShaderNodeTexImage')
        depth.image = bpy.data.images.load(str(k.assets/'wall_relief.png'),check_existing=True)
        depth.image.colorspace_settings.name = 'Non-Color'
        bump = tree.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.52
        bump.inputs['Distance'].default_value=.022
        tree.links.new(depth.outputs['Color'],bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'],p.inputs['Normal'])
    tree.nodes.active=tex
    return m


def toe_point(k,j,x,y):
    depth = FOCAL*CAMERA_H/(y-500)
    horizontal = (x-750)*depth/FOCAL
    h=radians(j['yaw'])
    ox,oy=k.xy(j['lat'],j['lon'])
    return Vector((ox+depth*sin(h)+horizontal*cos(h),oy+depth*cos(h)-horizontal*sin(h)))


def ray(k,j,x):
    camera=Vector(k.xy(j['lat'],j['lon']))
    a=radians(j['yaw']) + atan2(x-750,FOCAL)
    return camera,Vector((sin(a),cos(a)))


def sampled_courses(k,jobs,side,points):
    line=[]
    for idx,x,toe,top in points:
        j=jobs[f'kg_k{idx:02d}_{side}']
        pos=toe_point(k,j,x,toe)
        h=CAMERA_H*(1+(500-top)/(toe-500))/(1-BATTER*(500-top)/FOCAL)
        s=k.station(*pos)
        line.append((pos,k.z(s),max(.115,h)))
    return line


class Surface:
    def __init__(self):
        self.vertices=[]
        self.faces=[]
        self.uv=[]
        self.cache={}

    def face(self,points,coords=None,reverse=False):
        pts=list(points)
        uv=list(coords or [(0,0)]*len(pts))
        if reverse:
            pts.reverse()
            uv.reverse()
        indices=[]
        for p in pts:
            key=tuple(round(float(a),6) for a in p)
            if key not in self.cache:
                self.cache[key]=len(self.vertices)
                self.vertices.append(key)
            indices.append(self.cache[key])
        self.faces.append(indices)
        self.uv.extend(uv)

    def create(self,k,name,mat,textured=False):
        ob=k.mesh(name,self.vertices,self.faces,mat)
        if textured:
            layer=ob.data.uv_layers.new(name='UVMap')
            layer.data.foreach_set('uv',[v for pair in self.uv for v in pair])
        return ob


def outlet_mesh(k,center,horiz,up,out,mat,cache):
    """四角い小口から八角の管へすぼめ、管の内側を開口面から48mm奥に置く。"""
    if 'sleeve' not in cache:
        verts=[(.057,.057,0),(-.057,.057,0),(-.057,-.057,0),(.057,-.057,0)]
        for radius,depth in [(.042,0),(.036,.002),(.035,-.048)]:
            for i in range(8):
                a=i*pi/4
                verts.append((radius*cos(a),radius*sin(a),depth))
        fs=[]
        for i in range(4):
            outer_next=(i+1)%4
            j=(1+i*2)%8
            fs.extend([(i,outer_next,4+(j+2)%8,4+(j+1)%8),(i,4+(j+1)%8,4+j)])
        fs += [(a+i,a+(i+1)%8,a+8+(i+1)%8,a+8+i) for a in (4,12) for i in range(8)]
        fs.append(tuple(range(20,28)))
        ob=k.mesh('水抜き管・内径72mm',verts,fs,mat['cap'])
        ob.data.materials.append(mat['drain'])
        ob.data.materials.append(mat['inside'])
        for poly in list(ob.data.polygons)[8:16]:
            poly.material_index=1
        for poly in list(ob.data.polygons)[16:]:
            poly.material_index=2
        cache['sleeve']=ob.data
    else:
        ob=k.attach(bpy.data.objects.new('水抜き管・内径72mm',cache['sleeve']))
    ob.matrix_basis=Matrix((horiz,up,out)).transposed().to_4x4()
    ob.location=center


def wall(k,key,line,side,mat,cache,*,drains=True):
    """折れ線沿いに積む。各節点が裾のXY・標高と天端までの高さを独立して持つ。"""
    sign=1 if side=='R' else -1
    body=Surface()
    cap=Surface()
    shell=Surface()
    prev=0
    for idx,(left,right) in enumerate(zip(line,line[1:])):
        pa,z0,h0=left
        pb,z1,h1=right
        delta=pb-pa
        length=delta.length
        if length<.05:
            continue
        along=delta.normalized()
        ortho=Vector((along.y,-along.x))*sign
        # 隣接部の天端と裏側は、隣接区間の平均法線に合わせる。
        def joint_normal(i):
            if i==0 or i==len(line)-1:
                return ortho
            d1=(line[i][0]-line[i-1][0]).normalized()
            d2=(line[i+1][0]-line[i][0]).normalized()
            v=Vector((d1.y+d2.y,-d1.x-d2.x))*sign
            v.normalize()
            return v/max(.45,v.dot(ortho))
        n0,n1=joint_normal(idx),joint_normal(idx+1)
        def vertex(y,above,depth=0):
            t=y/length
            xy=pa+delta*t+(n0*(1-t)+n1*t)*(BATTER*above+depth)
            return Vector((xy.x,xy.y,z0+(z1-z0)*t+above))
        def height(y):
            return max(.015,h0+(h1-h0)*y/length-CAP_H)
        def front_quad(y0,y1,r0,r1,perforated):
            ymid=(y0+y1)/2
            h=height(ymid)
            # 八角輪と矩形の間だけ頂点を分け、壁の穴を透ける形にする。
            corners=[(y1,r0),(y1,r1),(y0,r1),(y0,r0)]
            coords=[(sy,fac*height(sy)) for sy,fac in corners]
            def face_points(st):
                verts=[vertex(y,z) for y,z in st]
                uv=[((prev+y)/TILE_M,z*sqrt(1+BATTER**2)/TILE_M) for y,z in st]
                body.face(verts,uv,reverse=sign==1)
            if not perforated or min(height(y0),height(y1))*(r1-r0)<.23:
                face_points(coords)
                return
            hm=(r0+r1)*h/2
            # 正方形の開口。小口と水抜きは共用メッシュなので繰り返しても軽い。
            radius=.057
            rise=radius/sqrt(1+BATTER**2)
            hole=[(ymid+radius,hm-rise),(ymid+radius,hm+rise),
                  (ymid-radius,hm+rise),(ymid-radius,hm-rise)]
            for i in range(4):
                j=(i+1)%4
                face_points([coords[i],coords[j],hole[j],hole[i]])
            center=vertex(ymid,hm)
            horiz=(vertex(ymid+.01,hm)-center).normalized()
            tilt=(vertex(ymid,hm+.01)-center).normalized()
            out=horiz.cross(tilt).normalized()
            if out.xy.dot(ortho)>0:
                horiz=-horiz
                out=-out
            up=out.cross(horiz).normalized()
            outlet_mesh(k,center,horiz,up,out,mat,cache)
        bands=max(1, int(round((h0+h1)*.5/.76)))
        cols=max(1, int(round(length/.95)))
        for col in range(cols):
            for band in range(bands):
                front_quad(length*col/cols,length*(col+1)/cols,band/bands,(band+1)/bands,
                           drains and ((round(prev/.95)+col+band)%2==0))
        a,b=0,length
        p=[vertex(a,height(a)),vertex(b,height(b)),vertex(b,0),vertex(a,0)]
        back=[vertex(a,height(a),.35),vertex(b,height(b),.35),vertex(b,0,.35),vertex(a,0,.35)]
        shell.face(back,reverse=sign==1)
        shell.face((p[2],back[2],back[3],p[3]),reverse=sign==1)
        if idx==0:
            shell.face((p[0],p[3],back[3],back[0]),reverse=sign==1)
        if idx==len(line)-2:
            shell.face((p[1],back[1],back[2],p[2]),reverse=sign==1)
        # 天端の笠は約10cm。法面へ傾いた胴と別断面にする。
        def cross_section(y):
            h=height(y)
            return [vertex(y,h,-.018),vertex(y,h+CAP_H,-.028),vertex(y,h+CAP_H,.38),vertex(y,h,.38)]
        c,d=cross_section(0),cross_section(length)
        for i in range(4):
            j=(i+1)%4
            cap.face([c[i],d[i],d[j],c[j]],reverse=sign==1)
        if idx==0: cap.face(c,reverse=sign==-1)
        if idx==len(line)-2: cap.face(d,reverse=sign==1)
        prev+=length
    body.create(k,key+'・斜め積みと水抜き穴',mat['face'],True)
    cap.create(k,key+'・天端の笠',mat['cap'])
    shell.create(k,key+'・裏と小口',mat['cap'])


def anchored(k,ident,label,line,side,mat,cache,**options):
    p,base,_=line[0]
    s=k.station(*p)
    lat,lon=k.ll(*p)
    k.group(ident,label,s,heading=0,lat=lat,lon=lon,**options)
    axis=line[1][0]-p
    k.rows[-1]['wall_tangent_heading_deg']=round(degrees(atan2(axis.x,axis.y))%360,3)
    k.rows[-1]['wall_footline']=[dict(lat=round(k.ll(*a)[0],9),lon=round(k.ll(*a)[1],9),
                wall_height_m=round(h,3),ground_elevation_m=round(k.base_z+z,3)) for a,z,h in line]
    loc=[(q-p,z-k.z(s),h) for q,z,h in line]
    wall(k,label,loc,side,mat,cache)
    return loc


def along_line(points,step):
    length=sum((b-a).length for a,b in zip(points,points[1:]))
    n=max(1,round(length/step))
    dist=0
    out=[points[0]]
    for a,b in zip(points,points[1:]):
        d=(b-a).length
        while len(out)<n and len(out)*length/n < dist+d:
            out.append(a+(b-a)*((len(out)*length/n-dist)/d))
        dist+=d
    out.append(points[-1])
    return out


def fence(k,name,points,height,spacing,mat,backstop=False,subdivide=True):
    positions=along_line(points,spacing) if subdivide else points
    face=Surface()
    up=Vector((0,0,1))
    for q in positions:
        k.cyl(name+'・支柱',q,q+up*height,.065 if backstop else .027,mat['pole'],n=8)
    dist=0
    for a,b in zip(positions,positions[1:]):
        segment=(b-a).length
        for h in ([height] if backstop else [.095,height-.028]):
            k.cyl(name+'・横桟',a+up*h,b+up*h,.012 if backstop else .016,mat['rails'],n=6)
        low=.08
        tiling=.26 if backstop else .205
        face.face([a+up*low,b+up*low,b+up*height,a+up*height],
                  [(dist/tiling,low/tiling),((dist+segment)/tiling,low/tiling),
                   ((dist+segment)/tiling,height/tiling),(dist/tiling,height/tiling)])
        dist+=segment
    face.create(k,name+'・網',mat['wire'],True)


def reusable(k,faces,mat,cache):
    """原点を裾にそろえた部品を保存する。単体の部品はコース上に重ねて描かない。"""
    for key,style,profile in [
        ('標準・濃灰','gray',[1.82,1.82]),('標準・苔','moss',[1.82,1.82]),
        ('標準・茶','brown',[1.82,1.82]),('端部・切り下げ','moss',[2.48,.12])
    ]:
        coll=bpy.data.collections.new('K01 間知積 '+key)
        coll.use_fake_user=True
        coll.asset_mark()
        coll.asset_data.description='裾原点。長手+Y、道路側−X、水平幅3m。高さを変える場合は壁生成関数の節点高を指定。'
        old=k.current
        root=bpy.data.objects.new('原型 '+key,None)
        coll.objects.link(root)
        k.current=root
        line=[(Vector((0,0)),0,profile[0]),(Vector((0,3)),0,profile[1])]
        wall(k,'原型 '+key,line,'R',dict(mat,face=faces[style]),cache)
        for ob in list(root.children):
            for where in list(ob.users_collection):
                where.objects.unlink(ob)
            coll.objects.link(ob)
        k.current=old
    coll=bpy.data.collections.new('K01 間知ブロック 単体')
    coll.asset_mark()
    coll.use_fake_user=True
    coll.asset_data.description='面450×300mm、控350mm。現地の同定寸法は推定。'
    # 見付けはXZ。表面の張り出しと控えの絞りを立体化し、露出面に既製の自作タイルを対応させる。
    v=[]
    for w,h,d in [(.222,.147,0),(.225,.150,.011),(.16,.12,.35)]:
        v.extend([(-w,d,-h),(w,d,-h),(w,d,h),(-w,d,h)])
    surf=Surface()
    coords=[((.225+v[i][0]+.15+v[i][2])/sqrt(2)/TILE_M,(.225+v[i][0]-.15-v[i][2])/sqrt(2)/TILE_M) for i in range(4)]
    surf.face(v[:4],coords)
    for i in range(4):
        j=(i+1)%4
        for a in [0,4]:
            surf.face([v[a+j],v[a+i],v[a+4+i],v[a+4+j]])
    surf.face(v[8:][::-1])
    ob=surf.create(k,'間知ブロック・控350',faces['gray'],True)
    ob.parent=None
    for where in list(ob.users_collection):
        where.objects.unlink(ob)
    coll.objects.link(ob)


def build(k):
    src=k.root/'export/compare/kitahara_goal/work/jobs_all.json'
    jobs={a['name']:a for a in json.loads(src.read_text())}
    faces={c:art_material(k,'北原・谷積み '+c,f'wall_{c}.png',(.15,.14,.12),relief=True)
           for c in ['gray','moss','brown']}
    mat={'cap':k.mat('北原・天端コンクリート',(.14,.137,.113)),
         'drain':k.mat('北原・水抜きの薄いふち',(.53,.52,.47)),
         'inside':k.mat('北原・水抜きの奥',(.013,.014,.011))}
    cache={}
    for key,label,side,color,points in OBSERVED:
        line=sampled_courses(k,jobs,side,points)
        anchored(k,'wall_'+key,label,line,side,dict(mat,face=faces[color]),cache,preview=True,
                 note='比較用の形。K02で裾の線と各節点の高さを確定する。')
    # 既設データの平面線に、k27の壁裾を逆投影した3点の差を補間して足す。
    data=json.loads((k.root/'data/manual/s5_kitahara.json').read_text())
    old=[Vector(k.xy(*p)) for p in data['objects'][0]['points']]
    # k27_fの裾と街道両腕の道路端をつなぐ。見切れた両端の延長は旧中心線から推定。
    j=jobs['kg_k27_f']
    anchors=[(17,toe_point(k,j,5,851)),(22,toe_point(k,j,750,756)),(27,toe_point(k,j,1440,660))]
    shifts={i:p-old[i] for i,p in anchors}
    front=[]
    for i in sorted(set([0,4,9,13,17,22,27,33,39,45,52,59,len(old)-1])):
        lo=17 if i<=22 else 22
        hi=22 if i<=22 else 27
        f=max(0,min(1,(i-lo)/(hi-lo)))
        p=old[i]+shifts[lo]*(1-f)+shifts[hi]*f
        # 交差道路の縦断は現地カメラ2点の透視から推定。70号の坂へ引きずらない。
        s=k.station(*toe_point(k,j,750,756))
        front.append((p,k.z(s),2.04))
    label='県道64号・交差点正面の石積み'
    loc=anchored(k,'wall_junction_front',label,front,'L',dict(mat,face=faces['brown']),cache,
                 replaces=['data/manual/s5_kitahara.json#/objects/0'],
                 note='歩道外の壁と旧柵を一括で差替。背の高い緑の網は後方で別に立つ。')
    # 低い柵は笠の中央。白い支柱、錆色の上下枠、細い角網。
    p,_,_=front[0]
    s=k.station(*p)
    lat,lon=k.ll(*p)
    k.group('wall_front_fence','壁の上の白い支柱と細い金網',s,heading=0,lat=lat,lon=lon,
            collision=False,note='壁の笠の上。旧柵は wall_junction_front と一緒に差し替える。')
    posts=[]
    for i,(q,z,h) in enumerate(loc):
        tangent=(loc[min(len(loc)-1,i+1)][0]-loc[max(0,i-1)][0]).normalized()
        xy=q+Vector((-tangent.y,tangent.x))*(BATTER*h+.14)
        posts.append(Vector((xy.x,xy.y,z+h)))
    fence(k,'白い支柱と錆色の枠',posts,1.17,1.64,
          {'pole':k.mat('北原・白塗り',(.67,.68,.62)),'rails':k.mat('北原・赤錆の横枠',(.20,.09,.043)),
           'wire':art_material(k,'北原・細い角網','wall_wire_front.png',(.16,.15,.12),True)})
    # 奥の6本は同じ2地点から上端の交点を読み取れる。白柵から離して設置する。
    net=[]
    tops=[]
    for ((x0,y0),(x1,y1)) in NET_TOPS:
        a,u=ray(k,jobs['kg_k26_f'],x0)
        b,v=ray(k,j,x1)
        t=(b-a).cross(v)/u.cross(v)
        pos=a+u*t
        net.append(pos)
        # 2地点各々の縦方向の読取り。近いk27を主とし、同じ上端のk26も加える。
        elevations=[]
        for origin,x,y in [(a,x0,y0),(b,x1,y1)]:
            dist=(pos-origin).length*cos(atan2(x-750,FOCAL))
            elevations.append(k.z(k.station(*origin))+CAMERA_H+dist*(500-y)/FOCAL)
        tops.append((elevations[0]+3*elevations[1])/4)
    start=net[0]
    ll=k.ll(*start)
    s=k.station(*start)
    k.group('wall_sports_net','交差点奥・緑の防球網',s,heading=0,lat=ll[0],lon=ll[1],collision=False,
            note='k26_fとk27_fの緑の支柱上端6本を対応させて交会。草地の奥行と地盤高は推定。')
    net_base=front[0][1]+2.04-k.z(s)
    points=[Vector((xy.x-start.x,xy.y-start.y,net_base)) for xy in net]
    k.rows[-1]['posts']=[dict(lat=round(k.ll(*p)[0],9),lon=round(k.ll(*p)[1],9)) for p in net]
    pole=k.mat('北原・緑の支柱',(.19,.36,.25))
    fence(k,'奥の緑の防球網',points,sum(tops)/len(tops)-k.z(s)-net_base,3,
          {'pole':pole, 'rails':k.mat('北原・防球網の上綱',(.31,.45,.34)),
           'wire':art_material(k,'北原・防球網の目','wall_wire_net.png',(.24,.33,.23),True)},True,False)
    reusable(k,faces,mat,cache)
