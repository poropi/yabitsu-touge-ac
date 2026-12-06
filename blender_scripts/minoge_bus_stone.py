"""蓑毛橋、東京少年キャンプ連合記念像、蓑毛大日堂仁王門と宝蓮寺寺号標。原点は M01 共通。"""
from math import cos, sin, pi, radians, hypot
from pathlib import Path
import json
import random
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'assets/landmarks/minoge_bus/artwork'
WORK = ROOT / 'export/compare/minoge_bus/facilities/work'
MATS = {}
RECORDS = {}
LAT, LON = 35.41571, 139.22850
BOY_SOURCE = 'https://840.gnpp.jp/tokyoshonen-camp-rengo/'
BRIDGE_SOURCE = 'https://www.pref.kanagawa.jp/documents/114236/kyouryou_tenkenkekka.pdf#page=4'
GATE_SOURCE = 'https://online.bunka.go.jp/heritages/detail/245858'
CITY_SOURCE = 'https://www.city.hadano.kanagawa.jp/soshiki/4/1019/8/5/3/2/1295.html'
PILLAR_SOURCE = 'https://butsuzoua.blogspot.com/2018/05/blog-post_10.html'


def srgb(v):
    v=v/255
    return v/12.92 if v<=0.04045 else ((v+.055)/1.055)**2.4


def palette():
    specs = {
        'stone':((83,80,78),'rock'),'rail':((92,89,86),'concrete'),'granite':((153,150,143),'granite'),
        'skin':((197,195,181),'limestone'),'steps':((107,99,84),'step'),'roof':((138,72,57),'roof'),
        'boytitle':((54,56,60),'boy_title'),'horentitle':((158,156,148),'horen_title'),
        'joint':((69,68,60),None),'earth':((90,80,53),None),'plaque':((57,63,63),None),
        'bronze':((81,87,79),None),'fabric':((190,189,177),'limestone'),
        'trim':((104,50,37),None),'wood':((106,67,52),None),'board':((84,60,47),None),
        'dark':((43,37,35),None),'iron':((64,66,61),None),'edge':((136,80,64),None),
        'lichen':((161,158,138),None),'light':((183,174,148),None),'crack':((99,96,88),None),'railplaque':((46,55,57),None),
        'spray':((72,99,49),'leaf_spray'),'canopy':((64,91,38),'foliage'),'petal':((214,99,99),None),'whiteflower':((224,212,175),None),'green0':((51,75,37),None),'green1':((66,88,43),None),'green2':((81,104,54),None),
        'green3':((101,117,58),None),'green4':((72,88,36),None),'grass':((117,125,65),None),
        'shadow':((56,54,50),None)}
    for key,(color,tex) in specs.items():
        m=bpy.data.materials.new('蓑毛石 '+key)
        c=tuple(srgb(i) for i in color)
        m.diffuse_color=(*c,1)
        m.use_nodes=True
        bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        bs.inputs['Base Color'].default_value=(*c,1)
        bs.inputs['Roughness'].default_value=.88
        if tex:
            nt=m.node_tree; im=nt.nodes.new('ShaderNodeTexImage')
            im.image=bpy.data.images.load(str(ART/f'stone_{tex}.png'),check_existing=True)
            nt.links.new(im.outputs['Color'],bs.inputs['Base Color'])
            if key=='spray': nt.links.new(im.outputs['Alpha'],bs.inputs['Alpha'])
        MATS[key]=m


def root(key, name, xy, z, heading, collision, replacement, size, photos, sources, basis, missing=''):
    ob=bpy.data.objects.new(key,None);bpy.context.collection.objects.link(ob)
    ob.location=(*xy,z);ob.rotation_euler[2]=radians(180-heading)
    info=dict(name_ja=name, lat=round(LAT+xy[1]/110949,8), lon=round(LON+xy[0]/90826,8),
              heading_deg=heading,heading_definition='ローカル−Yが向く方位、北0°時計回り',
              base_agl_m=z,collision=collision,replaces=replacement,dimensions_m=size,photos=photos,
              sources=sources,basis=basis,limitations=missing)
    RECORDS[key]=info
    ob['名称']=name
    return ob


class Geometry:
    """物ごとの材質付き面をまとめ、表面法線方向に合わせた平面展開を行う。"""
    def __init__(self, parent,name):
        self.parent=parent;self.name=name
        self.v=[];self.f=[];self.material=[];self.spec_uv={};self.smooth=set()
    def faces(self,vs,fs,m,smooth=False):
        off=len(self.v); self.v.extend(tuple(v) for v in vs)
        for face in fs:
            if smooth:self.smooth.add(len(self.f))
            self.f.append(tuple(off+i for i in face)); self.material.append(m)
    def rings(self,rs,m,smooth=False):
        n=len(rs[0]);k=len(rs);fs=[tuple(reversed(range(n)))]
        for j in range(k-1):
            for i in range(n):
                ix=j*n+i; nx=j*n+(i+1)%n;fs.append((ix,nx,nx+n,ix+n))
        fs.append(tuple(range((k-1)*n,k*n)));self.faces([p for r in rs for p in r],fs,m,smooth)
    def box(self,x,y,z,w,d,h,m):
        rect=[(x-w/2,y-d/2),(x+w/2,y-d/2),(x+w/2,y+d/2),(x-w/2,y+d/2)]
        self.rings([[(a,b,z+v) for a,b in rect] for v in [0,h]],m)
    def oval(self,rows,m,n=12,smooth=True):
        self.rings([[(x+rx*cos(2*pi*i/n),y+ry*sin(2*pi*i/n),z) for i in range(n)] for x,y,z,rx,ry in rows],m,smooth)
    def pipe(self,a,b,ra,rb,m,n=8):
        a,b=Vector(a),Vector(b);along=(b-a).normalized()
        around=along.cross(Vector((0,0,1)) if abs(along.z)<.94 else Vector((0,1,0))).normalized()
        ortho=along.cross(around)
        self.rings([[c+rad*(around*cos(2*pi*i/n)+ortho*sin(2*pi*i/n)) for i in range(n)] for c,rad in [(a,ra),(b,rb)]],m,True)
    def shape(self,x,y,z,rx,ry,rz,m,n=10):
        self.oval([(x,y,z+rz*h,rx*r,ry*r) for h,r in [(-.96,.25),(-.69,.73),(-.15,1),(.42,.92),(.79,.59),(.98,.17)]],m,n)
    def faceplate(self,x,y,z,w,h,m):
        idx=len(self.f)
        self.faces([(x-w/2,y,z),(x+w/2,y,z),(x+w/2,y,z+h),(x-w/2,y,z+h)],[(0,1,2,3)],m)
        self.spec_uv[idx]=[(0,0),(1,0),(1,1),(0,1)]
    def finish(self):
        m=bpy.data.meshes.new(self.name);m.from_pydata(self.v,[],self.f);m.update()
        slots=list(dict.fromkeys(self.material))
        for key in slots:m.materials.append(MATS[key])
        uv=m.uv_layers.new(name='表面')
        for i,p in enumerate(m.polygons):
            p.material_index=slots.index(self.material[i]);p.use_smooth=i in self.smooth
            nx,ny,nz=map(abs,p.normal)
            for j,li in enumerate(p.loop_indices):
                x,y,z=m.vertices[m.loops[li].vertex_index].co
                coords=(x,y) if nz>=max(nx,ny) else ((x,z) if ny>nx else (y,z))
                uv.data[li].uv=self.spec_uv[i][j] if i in self.spec_uv else (coords[0]*1.38,coords[1]*1.38)
        ob=bpy.data.objects.new(self.name,m);bpy.context.collection.objects.link(ob);ob.parent=self.parent
        return ob


def irregular(g,x,y,z,w,d,h,mat,rng,n=8):
    # Stone silhouette has differing shoulders and an off-centre crown.
    phase=rng.random()
    noise=[rng.uniform(.81,1.05) for i in range(n)]
    rows=[]
    for elev,scale,dx,dy in [(0,.76,0,0),(.21,1,0,0),(.69,.91,.02,-.025),(.94,.64,-.045,0),(1,.28,-.08,.02)]:
        rows.append([(x+w*(dx+.5*r*scale*cos(phase+2*pi*i/n)),y+d*(dy+.5*r*scale*sin(phase+2*pi*i/n)),z+h*(elev+(rng.uniform(-.045,.045) if 0<elev<1 else 0))) for i,r in enumerate(noise)])
    g.rings(rows,mat)


def boy():
    ob=root('east_boy','東京少年キャンプ連合発祥の地・敬礼する少年像',(-4.48,13.43),1.34,187,True,['s2_minoge.json:monuments[0]','1WALL_s2_monuments'],
            [0.63,0.61,2.17],['statue','statue_return','p000_f'],[BOY_SOURCE],'頭頂と靴の交会差1.11m。台座は反対側の写真の靴底から据え付け面までの比で1.06m。','台座背面の長文と顔の細部は省略。')
    g=Geometry(ob,'敬礼台・表題と背面銘板')
    g.box(0,0,0,.60,.58,.09,'granite')
    for k in range(4):
        off=(-.006,.004,-.002,.002)[k];g.box(off,0,.085+k*.203,.515-k*.005,.50-k*.005,.201,'granite')
    g.box(0,0,.89,.60,.59,.112,'stone');g.box(0,0,1.002,.43,.42,.059,'granite')
    g.faceplate(0,-.258,.16,.205,.66,'boytitle');g.box(0,.254,.17,.33,.011,.63,'plaque');g.finish()
    g=Geometry(ob,'少年・半袖半ズボン・右手の敬礼・背嚢')
    base=1.061
    def zz(z):return base+z
    def limb(rows,mat='skin',n=12): g.oval([(x,y,zz(z),rx,ry) for x,y,z,rx,ry in rows],mat,n)
    for side in (-1,1):
        x=side*.065
        limb([(x,-.038,.002,.051,.101),(x,-.043,.036,.05,.105),(x,-.018,.071,.045,.068),(x,-.009,.097,.035,.042)],'fabric')
        limb([(x,-.005,.07,.038,.04),(x,-.007,.14,.042,.043),(x+.004*side,-.01,.225,.054,.05),(x,0,.30,.052,.048),(x,-.004,.355,.05,.055),(x,.003,.435,.07,.068)])
        limb([(x,-.002,.235,.054,.054),(x,-.003,.252,.055,.052)],'fabric')
        limb([(x,0,.396,.080,.086),(x,0,.411,.084,.090),(x,0,.51,.080,.091),(x*.85,.004,.606,.081,.085)],'fabric')
    limb([(0,0,.56,.133,.09),(0,0,.60,.139,.091),(0,.004,.64,.119,.084),(0,.01,.72,.151,.10),(0,.013,.814,.157,.085),(0,.012,.847,.115,.069)],'fabric',16)
    limb([(0,0,.6,.136,.091),(0,0,.616,.135,.091)],'granite',14)
    limb([(0,0,.83,.055,.052),(0,-.002,.895,.053,.054)])
    limb([(0,-.014,.873,.041,.043),(0,-.017,.894,.062,.062),(0,-.004,.932,.07,.077),(0,.008,.987,.079,.079),(0,.006,1.025,.071,.069),(0,.008,1.043,.048,.051)],n=16)
    # A slightly projecting nose, cheek and ears, in the same pale carving.
    g.shape(0,-.080,zz(.945),.018,.020,.024,'skin',9)
    for sign in (-1,1):
        g.shape(.072*sign,.001,zz(.951),.014,.018,.030,'skin',8)
        g.pipe((.012*sign,-.077,zz(.965)),(.049*sign,-.058,zz(.969)),.0035,.002,'granite',6)
        g.pipe((.070*sign,-.045,zz(.840)),(.036*sign,-.096,zz(.757)),.007,.004,'fabric',6)
    g.pipe((-.018,-.078,zz(.914)),(.021,-.079,zz(.916)),.002,.002,'granite',6)
    limb([(0,.009,.981,.081,.081),(0,.01,1.007,.085,.085),(0,.009,1.064,.072,.070),(0,.013,1.098,.040,.045),(0,.012,1.106,.016,.016)],'fabric',16)
    g.shape(0,-.053,zz(1.013),.079,.074,.012,'fabric',14)
    # Left arm hangs straight, right elbow juts out and folds back toward the brim.
    for a,b,ra,rb in [((.126,.004,.783),(.168,.002,.666),.058,.047),((-.13,.004,.785),(-.177,-.022,.726),.057,.05)]:
        g.pipe((a[0],a[1],zz(a[2])),(b[0],b[1],zz(b[2])),ra,rb,'fabric',10)
    for a,b,ra,rb in [((.16,-.001,.69),(.162,-.026,.575),.042,.031),((.162,-.026,.575),(.148,-.05,.458),.031,.023),
                         ((-.169,-.02,.74),(-.242,-.040,.757),.042,.034),((-.242,-.040,.757),(-.128,-.082,.952),.035,.024),
                         ((-.128,-.082,.952),(-.086,-.087,.984),.025,.020),((-.09,-.087,.984),(-.055,-.093,1.004),.017,.009)]:
        g.pipe((a[0],a[1],zz(a[2])),(b[0],b[1],zz(b[2])),ra,rb,'skin',10)
    g.shape(.146,-.053,zz(.449),.026,.020,.043,'skin',9)
    g.shape(0,.105,zz(.706),.133,.057,.136,'fabric')
    for x in (-.102,.102):
        g.pipe((x*.83,-.078,zz(.704)),(x,.002,zz(.837)),.011,.012,'granite')
    g.finish()


def clip_inside(poly, nx, ny, offset):
    result=[]
    for a,b in zip(poly,[*poly[1:],poly[0]]):
        fa=nx*a[0]+ny*a[1]-offset; fb=nx*b[0]+ny*b[1]-offset
        if fa<=0:result.append(a)
        if (fa<=0)!=(fb<=0):
            t=fa/(fa-fb);result.append((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])))
    return result


def masonry(g,a,b,height,rng):
    dx=b[0]-a[0];dy=b[1]-a[1];length=hypot(dx,dy);tx,ty=dx/length,dy/length
    nx,ny=ty,-tx  # outside of the counter-clockwise island
    seeds=[]
    for row in range(6):
        count=max(1,round(length/.49))
        for col in range(count):
            u=(col+.5+.27*(row%2)+rng.uniform(-.23,.23))*length/count
            v=(row+.48+rng.uniform(-.33,.33))*height/6
            seeds.append((u,v))
    for u,v in seeds:
        polygon=[(0.,0.),(length,0.),(length,height),(0.,height)]
        for U,V in seeds:
            if (U,V)==(u,v) or hypot(U-u,V-v)>1.45:continue
            polygon=clip_inside(polygon,U-u,(V-v)*1.23,((U*U-u*u)+(V*V-v*v)*1.23)/2)
            if not polygon:break
        if len(polygon)<3:continue
        cu=sum(x for x,_ in polygon)/len(polygon);cv=sum(y for _,y in polygon)/len(polygon)
        def pt(x,y,protrusion):
            setback=.14*(1-y/height)+protrusion
            return (a[0]+tx*x+nx*setback,a[1]+ty*x+ny*setback,y)
        p0=[pt(cu+(x-cu)*.991,cv+(y-cv)*.991,.010) for x,y in polygon]
        if cv < .85:  # deep collar below both road surfaces; joints survive without raised facets.
            g.faces(p0,[tuple(range(len(p0)))],'stone')
            continue
        p1=[pt(cu+(x-cu)*.91,cv+(y-cv)*.90,rng.uniform(.012,.027)) for x,y in polygon]
        n=len(p0);front=pt(cu+rng.uniform(-.045,.045),cv+rng.uniform(-.03,.03),rng.uniform(.037,.066))
        fs=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]+[(i+n,(i+1)%n+n,2*n) for i in range(n)]
        g.faces(p0+p1+[front],fs,'stone')


def east_terrace():
    origin=(-3.9,12.9);height=1.34
    ob=root('east_terrace','横断歩道東側・少年像の石垣',origin,0,180,True,[],
            [8.9,7.6,height+1.60],['p000_f','statue','statue_return','stone_front'],[BOY_SOURCE],
            '写真の角と石垣上面を交会し、横断歩道沿いと林道側に折れる平面を推定。壁上面は共通の設置面。壁本体は傾斜路で下端がのぞかないよう1.60m埋め込む。','奥の土の輪郭・個々の石の配列は推定。')
    g=Geometry(ob,'擁壁・小口の凹凸と控え')
    outline=[(-7.58,14.04),(-1.66,9.59),(.92,9.73),(1.30,14.16),(-1.92,17.15),(-6.96,15.24)]
    outline=[(x-origin[0],y-origin[1]) for x,y in outline]
    g.rings([[(x,y,z) for x,y in outline] for z in (-1.6,height)],'joint')
    g.faces([(x,y,height+.004) for x,y in outline],[tuple(range(len(outline)))],'earth')
    rng=random.Random(233)
    for k,(a,b) in enumerate(zip(outline,outline[1:]+[outline[0]])):
        # The hidden uphill side continues into the bank. The three exposed faces descend below both road grades.
        if k not in (0,1,4,5):continue
        begin=len(g.v)
        masonry(g,a,b,height+1.55,rng)
        g.v[begin:]=[(x,y,z-1.55) for x,y,z in g.v[begin:]]
    g.finish()


def stele():
    ob=root('east_stele','円形の肖像と銘板のある石碑',(-3.24,13.15),1.34,187,True,['s2_minoge.json:monuments[1]','1WALL_s2_monuments'],
            [1.25,.96,2.41],['statue','statue_text','statue_return'],[BOY_SOURCE],
            '黒い自然石の盛石、灰色の台石、上が丸い白花崗岩を別に形成。少年像と石碑の頭頂差約0.24m。','丸い肖像の個人名と銘板の本文は写真から判読できない。')
    g=Geometry(ob,'盛石と白い記念碑')
    rng=random.Random(122)
    for i,(x,y,z,w,d,h) in enumerate([(-.24,.03,0,.79,.83,.83),(.25,.01,0,.84,.84,.81),(-.14,-.10,.48,.93,.78,.56),(.25,.04,.53,.64,.67,.53),(0,-.025,.82,.97,.71,.35)]):
        irregular(g,x,y,z,w,d,h,'stone',rng)
    g.box(0,0,1.08,.69,.49,.165,'stone')
    profile=[(-.228,1.245),(.228,1.245),(.228,2.30),(.202,2.355),(.143,2.391),(-.10,2.405),(-.174,2.386),(-.228,2.336)]
    n=len(profile);g.faces([(x,y,z) for y in (-.134,.134) for x,z in profile],[tuple(range(n)),tuple(reversed(range(n,2*n)))]+[(i,i+n,(i+1)%n+n,(i+1)%n) for i in range(n)],'granite')
    g.box(0,-.139,1.48,.307,.018,.425,'plaque')
    g.pipe((0,-.137,2.17),(0,-.158,2.17),.088,.084,'bronze',18)
    g.shape(.004,-.157,2.18,.034,.011,.049,'bronze',9)
    g.box(0,-.138,1.903,.009,.010,.177,'bronze');g.finish()
    ob=root('east_boulder','石碑手前の丸い自然石',(-2.12,12.10),1.34,219,True,[],[.96,.60,.89],['statue','statue_text'],[BOY_SOURCE],'前景の石は隣の盛石から離して実像の外周を参照。','刻みは判読できない。')
    g=Geometry(ob,'褐色の立石')
    irregular(g,0,0,0,.92,.61,.89,'stone',rng,9);g.finish()


def plantings():
    ob=root('east_planting','少年像の石垣上・丸く刈られた植え込みと下草',(-3.9,12.9),1.34,180,False,[],[4.3,4,2.1],['statue','stone_side','p025_b'],[BOY_SOURCE],'石碑に半分重なる夏の広葉低木、石碑前の細い下草を写真から配置。','葉は房ごと、枝の奥は簡略。')
    g=Geometry(ob,'石垣の植え込みと茎')
    rng=random.Random(859)
    crowns=[(1.22,1.01,.95,1.16,1.02,1.02),(2.24,1.93,.99,1.26,1.08,1.04),(.91,2.40,1.01,1.22,1.16,.93),(-.74,2.16,.62,.78,.69,.64)]
    for x,y,z,rx,ry,rz in crowns:
        g.pipe((x,y,0),(x+.06,y,z),.052,.028,'board',6)
        n=13; rings=[]
        for row,(ht,rad) in enumerate([(-.95,.34),(-.63,.78),(-.20,.98),(.22,.98),(.58,.83),(.86,.54),(.99,.14)]):
            ring=[]
            for i in range(n):
                a=2*pi*(i+.32*(row%2))/n; r=rad*(1+rng.uniform(-.09,.08))
                ring.append((x+rx*cos(a)*r*.88,y+ry*sin(a)*r*.88,z+rz*.90*(ht+rng.uniform(-.036,.036))))
            rings.append(ring)
        g.rings(rings,'canopy',True)
        # Small leaf sprays cross the lobed silhouette and are grounded *inside* it.
        for i in range(79):
            angle=rng.uniform(0,2*pi);u=rng.uniform(-.57,.96);v=(1-u*u)**.5
            nrm=Vector((cos(angle)*v,sin(angle)*v,u))
            side=Vector((-sin(angle),cos(angle),.05*rng.random()))
            up=nrm.cross(side).normalized()
            c=Vector((x+rx*nrm.x*.97,y+ry*nrm.y*.97,z+rz*nrm.z*.97))
            wide=rng.uniform(.20,.32);high=rng.uniform(.20,.32)
            bot=c-.46*high*up-.05*nrm;top=c+.55*high*up+.055*nrm
            ix=len(g.f); g.faces([bot-side*wide,bot+side*wide,top+side*wide,top-side*wide],[(0,1,2,3)],'spray')
            g.spec_uv[ix]=[(0,0),(1,0),(1,1),(0,1)]
    # Weedy tufts at the front of the pedestal and in the joints between boulders.
    for cx,cy,rx,ry,h in [(-.51,-.36,.62,.43,.53),(.23,-.53,.63,.43,.72),(.70,.30,.36,.30,.86),(-1.00,-.62,.42,.32,.48),(.99,-1.20,.50,.38,.27)]:
        for i in range(54):
            x=cx+rng.uniform(-rx,rx);y=cy+rng.uniform(-ry,ry)
            for j in range(2):
                ht=h*rng.uniform(.35,1.14);w=rng.uniform(.007,.014);a=rng.uniform(0,2*pi)
                g.faces([(x-w,y,0),(x+w,y,0),(x+rng.uniform(.04,.16)*cos(a),y+.17*sin(a),ht)],[(0,1,2)],'grass' if i%4 else 'green2')
    for i in range(100):
        x=rng.uniform(-2.15,3.0);y=rng.uniform(-2.7,2.18)
        if y< -1.32-.68*x:continue
        g.faces([(x-.012,y,0),(x+.012,y,0),(x+.038,y+.035,rng.uniform(.1,.27))],[(0,1,2)],'green2')
    g.finish()


def bridge():
    # Straight 14 m rails. Positions and slope follow the cap corners on both banks.
    for key,center,heading,bank,inside in [
        ('bridge_ne',(-18.04980,18.15813),298.84941,'上流',1),
        ('bridge_sw',(-21.55401,11.85562),298.90525,'下流',-1),
    ]:
        ob=root(key,'蓑毛橋・'+bank+'側欄干と親柱',center,0,heading,True,[],
                [.34,14.00,.95],['p025_f','p025_b','p050_b','bridge_e','bridge_w','bridge_post','bridge_date','bridge_plaque_e','bridge_plaque_w'],[BRIDGE_SOURCE],
                '神奈川県・橋梁定期点検結果等一覧（4頁242番）は1964年、橋長14m。橋上と両岸から親柱頂部および上桟を照合。縦断勾配3.92%。道路側銘板は下流側南東端の接写で位置と寸法を測った。','橋名「蓑毛橋」は台帳で確認。銘板の文字列は写真で不明瞭のため無地。')
        g=Geometry(ob,'コンクリート欄干・'+bank)
        def block(y1,y2,z,w,h,mat,x_offset=0):
            vs=[(x+x_offset,y,z-.039229*y+dz) for dz in (0,h) for y in (y1,y2) for x in (-w/2,w/2)]
            g.faces(vs,[(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)],mat)
        block(-7,7,-.045,.34,.260,'rail')
        block(-6.55,6.55,.762,.241,.178,'rail')
        for z in (.345,.552):block(-6.55,6.55,z,.091,.064,'rail')
        for i in range(1,7):
            y=-6.36+12.72*i/7
            block(y-.162,y+.162,.212,.233,.551,'rail')
        for sign in (-1,1):
            y=sign*(7-.235)
            block(y-.235,y+.235,.212,.30,.738,'rail')
            end_pier=sign*(7-.655)
            block(end_pier-.19,end_pier+.19,.212,.239,.551,'rail')
            plaque=sign*(7-.214)
            block(plaque-.188,plaque+.188,.592,.006,.175,'railplaque',inside*.152)
        g.finish()


def gate():
    sources=[CITY_SOURCE,GATE_SOURCE,'https://kodo.jac1.or.jp/kodo120_detail/sousyuuooyama/']
    pics=['nio_summer','nio_roof','nio_front','temple_earlier']
    ob=root('dainichi_gate','蓑毛大日堂仁王門',(-54.65,43.40),1.92,180.8,True,[],[9.34,5.96,7.16],pics,sources,
            '文化庁登録23㎡・三間一戸八脚門・入母屋造鉄板葺。柱間外寸を5.70×4.04mと推定。平時の色と部材は2021年8月と市の正面写真。地理院の朱屋根と門内2016年の撮影点で照合し、2021年夏の3撮影点から棟両端7.19m・柱脚から棟7.16mを求めた。','2025年7月写真は修理の幕で隠れており、平時の姿を作成。彫刻と格子内の仁王像は運転席からの陰影を簡略化。')
    g=Geometry(ob,'仁王門・八脚と正面の格子')
    g.box(0,0,-.06,6.05,4.32,.11,'steps')
    for x in (-2.85,-1.03,1.03,2.85):
        for y in (-2.02,0,2.02):
            g.box(x,y,.045,.34,.34,.135,'granite')
            g.oval([(x,y,.17,.146,.146),(x,y,.29,.153,.153),(x,y,2.81,.137,.137),(x,y,2.98,.112,.112)],'wood',12)
        g.box(x,0,2.96,.21,4.42,.20,'wood')
    for x in (-1.94,1.94):
        for y in (-1.96,1.96):
            g.box(x,y,.18,1.68,.126,.72,'board')
            for i in range(5):
                g.box(x-.66+.33*i,y-.068,.20,.021,.022,.67,'wood')
            g.box(x,y,.90,1.68,.13,.105,'wood')
            if y>0:
                g.box(x,y,1.00,1.68,.09,1.56,'board')
                continue
            for i in range(8):
                g.box(x-.75+i*.215,y,1.005,.041,.082,1.56,'dark')
            for i in range(5):
                g.box(x,y,1.02+i*.365,1.68,.072,.035,'dark')
            g.box(x,y,2.58,1.76,.15,.15,'wood')
        # Side panels close each dark alcove, while the central walkway remains open.
        for side in (-1,1):
            g.box(x+side*.86,0,.17,.094,3.96,2.46,'board')
            for q in range(5):
                g.box(x+side*.915,-1.70+q*.85,.20,.022,.026,2.40,'wood')
        g.shape(x,-1.23,1.59,.28,.22,.43,'board')
        g.shape(x,-1.27,2.11,.16,.14,.19,'wood')
        for sign in (-1,1):
            g.pipe((x+.15*sign,-1.20,.65),(x+.14*sign,-1.21,1.32),.10,.12,'board')
            g.pipe((x+.2*sign,-1.25,1.83),(x+.4*sign,-1.38,1.63+.19*sign),.095,.08,'wood')
    for y in (-2.02,2.02):
        g.box(0,y,2.63,5.8,.19,.16,'trim')
        g.box(0,y,2.85,5.96,.23,.17,'wood')
        g.box(0,y,3.12,6.19,.30,.16,'wood')
        g.box(0,y,3.42,6.64,.34,.145,'dark')
        for x in (-2.85,-1.03,1.03,2.85):
            for wid,z,dep in [(.37,3.02,.32),(.52,3.20,.40),(.74,3.29,.45)]:
                g.box(x,y,z,wid,dep,.12,'wood')
        for x in (-.73,-.4,0,.4,.73):
            g.shape(x,y-.121 if y<0 else y+.121,2.762,.165,.029,.049,'trim',9)
    g.box(0,0,3.44,7.31,5.12,.15,'board')
    for i in range(33):
        x=(i-16)*.253
        for s in (-1,1):
            g.box(x,2.56*s,3.51+.075*(x/3.55)**4,.064,.53,.075,'wood')
    g.finish()

    gate_roof(ob)


def gate_roof(ob):
    g = Geometry(ob, '仁王門・反りのある鉄板葺の入母屋')
    heights = (3.65, 3.85, 4.76, 5.88, 6.95)
    depths = (2.97, 2.30, 1.48, .76, .09)
    widths = (4.66, 4.01, 3.39, 3.43, 3.44)

    def front(t, sign, row):
        rise = (.31 if row <= 2 else .09) * abs(t) ** 5
        return Vector((t * widths[row], sign * depths[row], heights[row] + rise))

    def end(side, t, row):
        return Vector((side * widths[row], t * depths[row], heights[row] + .31 * abs(t) ** 5))

    def face(points, material, outward):
        polygon = list(range(len(points)))
        if (points[1] - points[0]).cross(points[2] - points[0]).dot(Vector(outward)) < 0:
            polygon.reverse()
        g.faces(points, [polygon], material)

    def beam(a, b, width, thickness, material, tip_material=None):
        run = (b - a).normalized()
        lateral = Vector((-run.y, run.x, 0)).normalized() * (width / 2)
        down = Vector((0, 0, -thickness))
        rings = [[p - lateral, p + lateral, p + lateral + down, p - lateral + down] for p in (a, b)]
        # 上面は木張りの軒裏に、奥の木口は既存の桁に納まる。
        for i in (1, 2, 3):
            j = (i + 1) % 4
            strip = [rings[0][i], rings[0][j], rings[1][j], rings[1][i]]
            center = sum(strip, Vector()) / 4
            face(strip, material, center - (a + b + down) / 2)
        face(rings[0], tip_material or material, -run)

    # 連続した軒先、木張りの軒裏、軒先へ延びる角断面の垂木。
    # 棟の真下では軒裏の高さは低く、四隅は鉄板屋根の反りと一緒に上がる。
    def eave(outer, inner, axis, pieces, rafters):
        lip = Vector((0, 0, -.16))
        for k in range(pieces):
            t, u = -1 + 2 * k / pieces, -1 + 2 * (k + 1) / pieces
            a, b = outer(t), outer(u)
            face([a, b, b + lip, a + lip], 'edge', axis)
            face([a + lip, b + lip, inner(u), inner(t)], 'wood', (0, 0, -1))
        for k in range(1, rafters):
            t = -1 + 2 * k / rafters
            a = outer(t) + lip - Vector(axis) * .043
            b = inner(t)
            beam(a, b, .070, .085, 'wood', 'light')

    for sign in (-1, 1):
        for row in range(4):
            for i in range(16):
                a, b = -1 + i / 8, -1 + (i + 1) / 8
                points = [front(a, sign, row), front(b, sign, row),
                          front(b, sign, row + 1), front(a, sign, row + 1)]
                face(points, 'roof', (0, 0, 1))
            for i in range(-10, 11):
                a, b = front(i / 10, sign, row), front(i / 10, sign, row + 1)
                # 立ちはぜは片勾配の細い折り返し。下端を屋根にのみこませる。
                left, right = Vector((-.020, 0, .001)), Vector((.020, 0, .027))
                face([a + left, a + right, b + right, b + left], 'edge', (0, 0, 1))
        eave(lambda t: front(t, sign, 0),
             lambda t: Vector((3.55 * t, sign * 2.41, 3.53 + .060 * abs(t) ** 4)),
             (0, sign, 0), 16, 36)

    for side in (-1, 1):
        # 妻側の寄棟部分。左右の隅棟から中央まで屋根・軒先を張る。
        for row in range(2):
            for i in range(12):
                a, b = -1 + i / 6, -1 + (i + 1) / 6
                face([end(side, a, row), end(side, b, row),
                      end(side, b, row + 1), end(side, a, row + 1)], 'roof', (0, 0, 1))
        eave(lambda t: end(side, t, 0),
             lambda t: Vector((side * 3.55, t * 2.41, 3.53 + .060 * abs(t) ** 4)),
             (side, 0, 0), 12, 24)
        for sign in (-1, 1):
            beam(front(side, sign, 0) + Vector((-.025 * side, -.025 * sign, -.156)),
                 Vector((3.55 * side, 2.41 * sign, 3.59)), .15, .13, 'wood', 'light')
            for row in (0, 1):
                a, b = front(side, sign, row), front(side, sign, row + 1)
                # 隅棟板金の左右の裾は屋根に接し、中央だけ立ち上がる。
                axis = (b - a).normalized()
                span = Vector((-axis.y, axis.x, 0)).normalized() * .044
                crest = Vector((0, 0, .055))
                face([a - span, a + crest, b + crest, b - span], 'edge', (0, 0, 1))
                face([a + crest, a + span, b + span, b + crest], 'edge', (0, 0, 1))

            # 写真の三角の妻は破風で縁取り、妻壁と束はその内側に納める。
            border = [front(side, sign, i) for i in (2, 3, 4)]
            border.append(Vector((side * widths[4], 0, 7.04)))
            inset = Vector((-.22 * side, 0, 0))
            for a, b in zip(border, border[1:]):
                fall = Vector((0, 0, -.14))
                face([a, b, b + fall, a + fall], 'trim', (side, 0, 0))
                face([a + fall, b + fall, b + fall + inset, a + fall + inset], 'board', (0, 0, -1))
                face([a, b, b + inset, a + inset], 'roof', (0, 0, 1))

            # 妻板の上端は破風の裏と同じ折れ線を通る。端から見上げても空が透けない。
            stops = sorted({depths[2] * i / 6 for i in range(7)} | {depths[3], depths[4]})
            wall = []
            for y in stops:
                bottom = end(side, sign * y / depths[2], 2)
                segment = next((a, b) for a, b in zip(border, border[1:])
                               if abs(b.y) - 1e-6 <= y <= abs(a.y) + 1e-6)
                a, b = segment
                top = a.lerp(b, (sign * y - a.y) / (b.y - a.y))
                wall.append((bottom, bottom + inset, top + inset))
            for (a, c, u), (b, d, v) in zip(wall, wall[1:]):
                face([a, b, d, c], 'edge', (0, 0, 1))
                if (u - c).length > .001:
                    face([c, d, u], 'dark', (side, 0, 0))
                if (v - d).length > .001:
                    face([d, v, u], 'dark', (side, 0, 0))
        g.box(side * (widths[2] - .18), 0, 4.92, .10, 2.43, .13, 'wood')
        g.box(side * (widths[2] - .18), 0, 5.04, .11, .135, 1.75, 'wood')
        for i in (-1, 0, 1):
            g.box(side * (3.45 + .026 * i), 0, 6.94 + i * .079, .22, .31 - .027 * i, .12, 'wood')
    g.box(0, 0, 6.93, 7.16, .25, .13, 'dark')
    g.box(0, 0, 7.05, 7.19, .18, .12, 'roof')
    for x in (-1.12, 1.12):
        g.pipe((x, -.139, 6.975), (x, -.157, 6.975), .060, .055, 'lichen', 11)
    return g.finish()


def temple_stones():
    photos=['nio_summer','nio_roof','nio_front','gate_north','gate_scan_080e']
    ob=root('dainichi_steps','大日堂仁王門の石段',(-55.08,33.76),0,185,True,[],[2.51,7.68,1.92],photos,[CITY_SOURCE],
            '2021年・2025年の左右から数えた石段は約12段。下端から上の参道端までの水平距離を三角測量から推定。','側端の土と苔の形は簡略。')
    g=Geometry(ob,'不揃いな石段と参道の縁石')
    rng=random.Random(881)
    for i in range(12):
        y=(i+.5)*.421
        g.box(rng.uniform(-.013,.013),y,0,2.34+rng.uniform(-.035,.035),.424,(i+1)*.16,'steps')
        for side in (-1,1):
            g.box(side*(1.22+rng.uniform(0,.07)),y,.15*i,.32,.45,.26,'steps')
    g.box(0,6.36,0,2.47,2.63,1.92,'steps');g.finish()

    ob=root('dainichi_markers','仁王門石段両脇の石碑',(-54.74,38.43),1.67,180.8,True,[],[5.90,1.12,1.54],photos,[CITY_SOURCE],
            '2021年の覆いのない正面、2025年の斜めの写真で、参道の左右に1基ずつあることを確認。','刻字は風化と植生に隠れるため再現していない。')
    g=Geometry(ob,'門前の不整形な石碑二基')
    for i,(x,profile) in enumerate([
        (-3.14,[(-.48,0),(.46,0),(.44,.52),(.28,1.25),(-.27,1.31),(-.40,1.24),(-.48,.54)]),
        (1.92,[(-.32,0),(.28,0),(.38,.61),(.35,1.01),(.14,1.21),(-.006,1.43),(-.15,1.32),(-.24,1.12),(-.36,.90)])]):
        g.box(x,-.14,0,1.06,.76,.20,'stone')
        n=len(profile);h=.20
        vs=[(x+a,y,h+b*(.86 if i==1 else 1.0)) for y in (-.25,.08) for a,b in profile]
        g.faces(vs,[tuple(range(n)),tuple(reversed(range(n,2*n)))]+[(j,j+n,(j+1)%n+n,(j+1)%n) for j in range(n)],'stone' if not i else 'granite')
    g.finish()

    ob=root('dainichi_side_stones','門の西・路端の石仏二基',(-64.13,39.70),0,204,True,[],[1.61,.42,.86],['gate_scan_080e','p080_f'],[CITY_SOURCE],
            '石段の西を別方向から拡大し、板状の石の上に並ぶ舟形の石が2基あることを確認。','尊名、前面の細部、刻字は未特定。')
    g=Geometry(ob,'舟形石仏と長い台')
    for x in (-.45,.45):g.box(x,0,0,.30,.36,.16,'granite')
    g.box(0,0,.16,1.61,.42,.09,'granite')
    for x,hh in [(-.40,.59),(.39,.55)]:
        profile=[(-.13,0),(.13,0),(.185,.30*hh),(.17,.52*hh),(.075,.84*hh),(.00,hh),(-.09,.82*hh),(-.17,.55*hh),(-.18,.31*hh)]
        n=len(profile);vs=[(x+a,y,.25+b) for y in (-.08,.11) for a,b in profile]
        g.faces(vs,[tuple(range(n)),tuple(reversed(range(n,2*n)))]+[(i,i+n,(i+1)%n+n,(i+1)%n) for i in range(n)],'steps')
        g.shape(x,-.086,.43,.066,.022,.117,'granite',9)
        g.shape(x,-.097,.575,.045,.019,.056,'granite',8)
    g.finish()

    ob=root('horen_pillar','宝蓮寺本堂参道の寺号標',(-62.01,25.26),0,109,True,[],[.66,.62,2.01],
            ['horen_column','p050_f','bridge_post'],[PILLAR_SOURCE,CITY_SOURCE],
            '対面の本堂側入口。上り側と道路正面の視線交会で位置を定め、撮影者の正面写真の外形比で制作。','側面の細字、右の小さな宗派名は省略。')
    g=Geometry(ob,'宝蓮寺の寺号柱と台')
    g.box(0,0,0,.67,.61,.24,'stone');g.box(0,0,.24,.56,.52,.18,'granite')
    g.box(0,0,.42,.39,.33,1.59,'granite');g.faceplate(0,-.166,.457,.368,1.52,'horentitle');g.finish()


def reduce_carving():
    # Sub-pixel silhouette detail of the boy and woodwork is reduced only on these dense meshes.
    budgets={'少年・':.68,'仁王門・八脚':.62,'盛石と':.76,'舟形石仏':.68,'停留所の低い石棚':.59}
    for ob in bpy.context.collection.objects:
        if ob.type!='MESH':continue
        frac=next((v for k,v in budgets.items() if ob.name.startswith(k)),None)
        if frac is None: continue
        mod=ob.modifiers.new('走行視点用の面数','DECIMATE');mod.ratio=frac
        bpy.context.view_layer.objects.active=ob
        bpy.ops.object.modifier_apply(modifier=mod.name)


def build():
    RECORDS.clear();palette();east_terrace();boy();stele();plantings();bridge();gate();temple_stones();stop_stones();reduce_carving()
    (WORK/'stone_records.json').write_text(json.dumps(RECORDS,ensure_ascii=False,indent=2)+'\n')


def stop_stones():
    ob=root('east_stop_stones','秦野駅行き停留所背後の石仏二体・供花・石棚',(18.56,-2.46),0,218,True,[],
            [8.67,1.48,1.86],['east_jizo_south','east_stop_face','stops_e'],['https://4travel.jp/travelogue/11419295'],
            '見通しが異なる南からの停留所写真と現地訪問記で、丸石の石棚、花のある立像、その右の小像を識別。位置は隣の電柱への二視点の交会と道路から見た相対距離による推定。','各石仏の尊名、刻字、供花の品種は未確認。')
    g=Geometry(ob,'停留所の低い石棚・路傍の石仏')
    rng=random.Random(5308)
    # The end turns back at the alley. Both faces are visible from the downhill approach.
    g.box(-1.06,.14,-.24,8.45,1.24,1.025,'joint')
    def pebble(x,y,z,w,d,h):
        phase=rng.random();n=6
        sizes=[rng.uniform(.84,1.08) for _ in range(n)]
        rs=[]
        for elev,scale in [(0,.66),(.47,1.0),(.93,.67)]:
            rs.append([(x+w*.5*scale*r*cos(phase+2*pi*i/n),y+d*.5*scale*r*sin(phase+2*pi*i/n),
                        z+h*(elev+rng.uniform(-.045,.045))) for i,r in enumerate(sizes)])
        g.rings(rs,'stone' if rng.random()<.54 else 'rail')
    for row in range(3):
        for i in range(17):
            xx=-5.12+.49*i+.15*(row%2)
            pebble(xx,-.53+rng.uniform(-.033,.03),-.19+row*.31,.53,.34,.40)
        for j in range(3):
            yy=-.31+j*.40+.06*(row%2)
            pebble(3.16,yy,-.19+row*.31,.34,.48,.39)
    irregular(g,-1.38,-.03,.76,.93,.53,.78,'granite',rng,7)
    for x,h,z in [(.01,.71,.99),(.42,.55,.82)]:
        g.box(x,0,.76,.34,.32,z-.74,'granite')
        g.oval([(x,0,z,.108,.096),(x,0,z+.08*h,.123,.092),(x,0,z+.55*h,.094,.086),(x,0,z+.73*h,.070,.062)],'steps',8)
        g.shape(x,-.004,z+.844*h,.069*h/.71,.061*h/.71,.092*h/.71,'granite',8)
        g.pipe((x-.062,-.02,z+.60*h),(x-.016,-.081,z+.40*h),.032,.020,'granite',6)
        g.pipe((x+.062,-.02,z+.60*h),(x+.016,-.085,z+.41*h),.032,.020,'granite',6)
    for x in (-.19,.11):
        g.pipe((x,-.19,.77),(x,-.19,.91),.043,.052,'granite',7)
        for i in range(5):
            px=x+rng.uniform(-.068,.068);py=-.19+rng.uniform(-.055,.055);pz=rng.uniform(.95,1.09)
            g.pipe((x,-.19,.84),(px,py,pz),.006,.004,'green2',4)
            g.shape(px,py,pz,.029,.025,.024,'petal' if i%3 else 'whiteflower',5)
    g.finish()
    g=Geometry(ob,'停留所の石棚のツタ')
    for i in range(6):
        xx=.97+.37*i
        g.oval([(xx,.02,.65,.26,.21),(xx,.02,.77,.43,.40),(xx+.018,.03,.88,.34,.29),(xx+.021,.01,.93,.12,.10)],'canopy',6)
    for i in range(85):
        x=rng.uniform(.63,3.14);y=rng.uniform(-.47,.39);z=.79+rng.uniform(.03,.15)
        w=rng.uniform(.10,.15);h=rng.uniform(.09,.18)
        ix=len(g.f);g.faces([(x-w,y-.04,z-h),(x+w,y-.04,z-h),(x+w,y+.025,z+h),(x-w,y+.025,z+h)],[(0,1,2,3)],'spray')
        g.spec_uv[ix]=[(0,0),(1,0),(1,1),(0,1)]
    g.finish()
