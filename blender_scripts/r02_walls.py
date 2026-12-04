"""S1 roadside wall and fence modules. Local X is the repeat direction."""

import math
import random


def spec(label, group, ids, station, side, length, details, limits, require):
    return dict(label=label, group=group, ids=ids.split(), length=length, side=side,
                ref=f".playwright-mcp/s1sv/sv_{station:04}.png", details=details,
                limits=limits, require=require.split())


SPECS = {
    "hoarding_white": spec("白い仮囲い・濃灰基礎", "hoarding", "R010 R022 R021", 200, "右", 10,
        "200 m右。濃灰の横目地と縦の押さえを基礎三段（計0.66 m）に、上部を幅0.5 mの白鋼板に割り付けた。細い割付のほか長い壁の区切りに幅広の隙間が見える。",
        "パネル・背面胴縁の寸法は推定。長い壁の開口は挿入用の別部品。", "Panel FoundationBlock RearRail"),
    "hoarding_white_slit": spec("白い仮囲い・縦の隙間", "hoarding", "R022 R021", 200, "右", 10,
        "200 m右。白いパネルの間から奥の植生が見え、濃灰の段積み基礎は手前を連続する。10 m区間の中央に全パネル高の隙間を一か所設けた。",
        "幅0.30 mは隣のパネルとの見掛け比からの推定。R022の写真に写る一か所で標準区間を置換する。", "Panel FoundationBlock RearRail SlitJamb"),
    "hoarding_mesh_gate": spec("仮囲いの金網門・挿入用", "hoarding", "R010 R016", 100, "右", 4,
        "100 m右の白壁手前に見える青緑の菱網と強い縦枠を基に、4 mの切れ目に納める両開きの門をモデル化した。",
        "戸当たり・蝶番・地面付近は不鮮明。門幅・分割・開き方は推定。掲示の本文は未判読。", "GatePost GateFrame GateMesh"),
    "block_screen": spec("暗い基壇と透かしブロック", "block", "R193", 2600, "右", 10,
        "2600 m右。暗い連続基壇、灰色の横長ブロック、天端下の横向きにくびれた連続透かし。笠木無し。天端は塀と同幅の平らな押さえ。高さ1.70 m。",
        "透かし端部の丸み、基壇の厚みと裏面は推定。", "Plinth BlockCourse Screen"),
    "block_stone_cap": spec("暗い石積みと笠木付き二段塀", "block", "R232", 3300, "右", 10,
        "3300 m右。暗い粗い石積みと水平の帯、帯の上に横長ブロックを二段積む。笠木有り。二段目に薄く載り、縁が両側に張り出す。全高1.84 m。",
        "道路の勾配で基壇の見付けが変わる。見本は水平。上端付近の暗部の奥行きは推定。出入口は区間の切れ目で配置する。", "StoneFace BlockCourse Coping"),
    "block_diagonal_screen": spec("斜め石積みと弧形透かし塀", "block", "R271", 4000, "左", 10,
        "4000 m左。斜め格子の石積みと水平帯、上にブロック二段と薄い天端。上段の一部が透かしブロック。透かしのある箇所では斜交する二本の曲線と中央の小さな菱形が見える。",
        "写真上で透かしが見えるのは間欠的。石の寸法や模様のピッチは推定。全高2.0 m。", "StoneFace BlockCourse ScreenArch"),
    "chainlink_green": spec("緑の菱形金網・段積み基礎", "chainlink", "R016 R014", 100, "右", 10,
        "100 m右。淡い青緑の丸支柱と上下の胴縁、透過する菱形金網。道路側の基礎は三段。基礎から網上端まで約1.12 m、地面からは1.78 m。",
        "網目・線径・柱間隔は推定。掲示紙の文字は未判読。", "MeshPost MeshRail Diamond FoundationBlock"),
    "iron_white": spec("白い縦格子柵", "iron", "R227 R187", 3200, "右", 10,
        "3200 m右の壁上の柵。角形の二本の横桟、その間の細い縦格子、パネル間の太い角支柱をモデル化。高さ1.05 m。", "柱間隔と鋼材の厚みは推定。擁壁は配置先の既存壁を利用。", "IronPost Picket IronRail"),
    "iron_silver": spec("銀の縦格子柵", "iron", "R205", 2800, "右", 10,
        "2800 m右。斜め積み擁壁上に、細い銀色の縦格子と横桟が続く。高さ1.05 m。", "断面形・柱間隔は推定。見本は壁上に載せる柵単体。", "IronPost Picket IronRail"),
    "iron_white_rails": spec("白い横桟柵", "iron", "R027 R025", 200, "左", 10,
        "250 mの振り返り写真。歩道側で白い支柱と水平の丸桟三本が連続し、手前のガードレールと並行。高さ1 m。", "道路際の別の防護柵は含まない。横桟の径と支柱ピッチは推定。", "IronPost HorizontalTube"),
}
SPECS["iron_white_rails"]["ref"] = ".superpowers/sdd/2026-10-17-yabitsu-s3/sv/s3_0250_b.png"


for key, photo_u in {
    "hoarding_white": .84, "hoarding_white_slit": .726, "hoarding_mesh_gate": .72, "chainlink_green": .84,
    "block_screen": .83, "block_stone_cap": .82, "block_diagonal_screen": .13,
    "iron_white": .79, "iron_silver": .76, "iron_white_rails": .72,
}.items():
    SPECS[key]["photo_u"] = photo_u
SPECS["iron_white_rails"]["main_ref"] = ".playwright-mcp/s1sv/sv_0200.png"


SPECS["hoarding_white_slit"]["placement_override"] = {
    "replaces": "hoarding_white", "inventory_id": "R022", "max_instances": 1,
    "opening_x_m": [4.85, 5.15], "foundation_continuous": True,
}

# Local dimensions match the visible start post. At an opening terminate each
# run separately. A renderer can copy the first post and move it to the end.
for _key, _prefix, _shape, _size, _base, _start in (
    ("chainlink_green", "MeshPost", "round", [.044,.044,1.13], .65, .023),
    ("iron_white", "IronPost", "square", [.052,.061,1.05], 0., .029),
    ("iron_silver", "IronPost", "square", [.052,.061,1.05], 0., .029),
    ("iron_white_rails", "IronPost", "round", [.058,.058,1.00], 0., .029),
):
    SPECS[_key]["terminal_post"] = {
        "source_prefix": _prefix, "pitch_m": 2.0, "profile": _shape, "size_m": _size,
        "base_z_m": _base, "source_center_x_m": _start, "source_center_y_m": 0.,
        "end_center_inset_m": _size[0]/2, "add_at_run_end": True,
        "add_at_opening_edge": True, "add_at_internal_join": False,
    }
SPECS["hoarding_mesh_gate"]["terminal_post"] = {
    "source_prefix": "GatePost", "profile": "round", "size_m": [.09,.09,2.05],
    "centers_x_m": [.046,3.954], "pitch_m": 3.908, "base_z_m": 0.,
    "both_posts_in_model": True, "add_at_run_end": False,
    "add_at_opening_edge": False, "add_at_internal_join": False,
}


class SolidBatch:
    """Closed shallow XZ prisms, aggregated by material to keep draw calls small."""

    def __init__(self):
        self.verts = []
        self.faces = []

    def add(self, points, front, back):
        # points wind CCW in the front view (normal -Y).
        start = len(self.verts)
        n = len(points)
        for y in (front, back):
            self.verts.extend((x, y(z) if callable(y) else y, z) for x, z in points)
        self.faces.append(tuple(start+i for i in range(n)))
        self.faces.append(tuple(start+i+n for i in reversed(range(n))))
        for i in range(n):
            j = (i+1) % n
            self.faces.append((start+i, start+n+i, start+n+j, start+j))

    def rect(self, x0, x1, z0, z1, front, back):
        self.add([(x0,z0),(x1,z0),(x1,z1),(x0,z1)], front, back)

    def flush(self, b, name, material):
        if self.faces:
            b.mesh(name, self.verts, self.faces, material)


def palette(b, name, rgb, steps):
    return [b.mat(name+str(i), tuple(v+d for v in rgb), 'stone') for i,d in enumerate(steps)]


def row_blocks(b, name, base, count, step, materials, depth=.20, width=.4, bond=True):
    rng = random.Random(379)
    batches = [SolidBatch() for _ in materials]
    for row in range(count):
        x = -width/2 if bond and row%2 else 0
        while x < 10-0.001:
            left, right = max(0, x)+.004, min(x+width, 10)-.004
            if right > left:
                batches[rng.randrange(len(batches))].rect(left,right,base+step*row+.004,
                    base+step*(row+1)-.004,-depth/2-rng.uniform(0,.0025),depth/2)
            x += width
    b.box(name+'Mortar',(5,0,base+count*step/2),(10,depth-.015,count*step),materials[0])
    for i,(batch, mat) in enumerate(zip(batches, materials)):
        batch.flush(b, name+str(i), mat)


def foundation(b):
    mats = palette(b,'Charcoal concrete',(84,82,75),[-5,0,6])
    row_blocks(b,'FoundationBlock',0,3,.212,mats,depth=.26,width=.5,bond=False)
    for i in range(10):
        b.box('FoundationRib',(i+.025,-.118,.316),(.05,.085,.632),mats[0])
    b.box('FoundationTop',(5,0,.647),(10,.28,.026),mats[2])


def mesh_panel(b, name, material, x0, x1, y, z0, z1):
    verts = [(x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1)]
    uv = [(x/.07,z/.1) for x,_,z in verts]
    b.mesh(name,verts,[(0,1,2,3)],material,[uv])


def wire(b, gate=False):
    tubes = b.mat('Sea green coated steel',(121,163,153),'metal')
    net = b.mat('Sea green woven wire',(106,144,130),'mesh')
    def rod(name, a, c, r):
        b.rod(name,a,c,r,tubes,sides=8)
    if gate:
        for x in (.046,3.954):
            rod('GatePost',(x,0,0),(x,0,2.05),.045)
        for x0,x1 in ((.10,1.982),(2.018,3.90)):
            for x in (x0,x1):
                rod('GateFrame',(x,0,.095),(x,0,1.95),.022)
            for z in (.12,1.92):
                rod('GateFrame',(x0,0,z),(x1,0,z),.021)
            mesh_panel(b,'GateMesh',net,x0,x1,-.009,.12,1.92)
        for x in (.084,3.916):
            for z in (.4,1.62):
                b.box('GateHinge',(x,.011,z),(.115,.06,.063),tubes)
        b.box('GateLatch',(2,-.033,.98),(.22,.035,.045),tubes)
    else:
        foundation(b)
        for i in range(5):
            x = i*2+.023
            rod('MeshPost',(x,0,.65),(x,0,1.78),.022)
        for z in (.687,1.752):
            rod('MeshRail',(0,.009,z),(10,.009,z),.016)
        mesh_panel(b,'Diamond',net,0,10,-.014,.69,1.752)


def hoard(b, slit=False):
    foundation(b)
    paint = [b.mat('Off white panel '+str(i),c) for i,c in enumerate(
        [(215,222,225),(219,224,226),(213,219,223)])]
    frame = b.mat('Panel galvanised frame',(143,151,151),'metal')
    for i in range(20):
        left, right = i*.5+.0025, (i+1)*.5-.0025
        if slit and i == 9:
            right = 4.85
        if slit and i == 10:
            left = 5.15
        b.box('Panel',((left+right)/2,0,1.83),(right-left,.046,2.34),paint[(i*7//3)%3])
    spans = [(0,4.85),(5.15,10)] if slit else [(0,10)]
    for a,c in spans:
        for z in (.81,1.82,2.84):
            b.box('RearRail',((a+c)/2,.053,z),(c-a,.05,.04),frame)
    if slit:
        for x in (4.83,5.17):
            b.box('SlitJamb',(x,.032,1.83),(.034,.040,2.34),frame)
    for i in range(5):
        b.box('RearPost',(2*i+.03,.08,1.82),(.055,.064,2.32),frame)


def clip(poly, axis, threshold, sign):
    out = []
    for a,c in zip(poly,poly[1:]+poly[:1]):
        da = (a[axis]-threshold)*sign
        dc = (c[axis]-threshold)*sign
        if da >= 0:
            out.append(a)
        if da*dc < 0:
            t = da/(da-dc)
            out.append(tuple(v+t*(w-v) for v,w in zip(a,c)))
    return out


def rubble_base(b, height):
    """Irregular stone faces packed into dark mortar with narrow recessed joints."""
    rng = random.Random(783)
    colors = palette(b,'Dark rubble',(59,56,54),[-9,-5,0,5,10])
    batches = [SolidBatch() for _ in colors]
    def front(z):
        return -.25+.12*z/height
    backing = SolidBatch()
    backing.rect(0,10,0,height,lambda z:front(z)+.022,.15)
    backing.flush(b,'StoneCore',b.mat('Dark rubble mortar',(49,46,44),'stone'))
    # Voronoi cells give three-way joints and varying faces without continuous bedding.
    seeds = [((i+.5+rng.uniform(-.40,.40))*.26,(j+.5+rng.uniform(-.40,.40))*.21)
             for i in range(39) for j in range(5)]
    for x,z in seeds:
        poly = [(0,0),(10,0),(10,height),(0,height)]
        for a,c in seeds:
            dx,dz = a-x,c-z
            if (dx == 0 and dz == 0) or abs(dx)>.9 or abs(dz)>.9:
                continue
            cut = []
            for u,v in zip(poly,poly[1:]+poly[:1]):
                du = (u[0]-(x+a)/2)*dx+(u[1]-(z+c)/2)*dz
                dv = (v[0]-(x+a)/2)*dx+(v[1]-(z+c)/2)*dz
                if du <= 0:
                    cut.append(u)
                if du*dv < 0:
                    t = du/(du-dv)
                    cut.append((u[0]+t*(v[0]-u[0]),u[1]+t*(v[1]-u[1])))
            poly = cut
        if len(poly) < 3:
            continue
        cx = sum(u for u,v in poly)/len(poly)
        cz = sum(v for u,v in poly)/len(poly)
        footprint = [(cx+.96*(u-cx),cz+.96*(v-cz)) for u,v in poly]
        batch = batches[rng.randrange(len(colors))]
        start = len(batch.verts)
        facet_depth = rng.uniform(.001,.018)
        for u,v in footprint:
            batch.verts.append((u,front(v)+.03,v))
        for u,v in footprint:
            batch.verts.append((u,front(v)+rng.uniform(.001,.012),v))
        for u,v in footprint:
            a,c = cx+(u-cx)*.79,cz+(v-cz)*.79
            batch.verts.append((a,front(c)-facet_depth,c))
        n = len(poly)
        batch.faces.append(tuple(start+i for i in reversed(range(n))))
        batch.faces.append(tuple(start+2*n+i for i in range(n)))
        for i in range(n):
            j = (i+1)%n
            batch.faces.extend([(start+i,start+j,start+n+j,start+n+i),
                                (start+n+i,start+n+j,start+2*n+j,start+2*n+i)])
    for i,(batch,mat) in enumerate(zip(batches,colors)):
        batch.flush(b,'StoneFace'+str(i),mat)


def diagonal_base(b, height):
    colors = palette(b,'Retaining stone',(127,119,105),[-12,-5,0,6,11])
    mortar = b.mat('Stone pointing',(95,89,78),'stone')
    batches = [SolidBatch() for _ in colors]
    rng = random.Random(149)
    def front(z):
        return -.25+.12*z/height
    backing = SolidBatch()
    backing.rect(0,10,0,height,lambda z:front(z)+.026,.15)
    backing.flush(b,'StoneCore',mortar)
    # Lightly displace the corners of the oblique bed joints.
    dx, dz = (.29,.236)
    def node(i,j):
        r = random.Random(38416+(i+10)*541+(j+10)*59)
        jitter = .013
        return (i*dx+r.uniform(-jitter,jitter),j*dz+r.uniform(-jitter,jitter))
    for j in range(-1,math.ceil(height/dz)+2):
        for i in range(-1,math.ceil(10/dx)+2):
            if (i+j)%2:
                continue
            corners = [node(i,j-1),node(i+1,j),node(i,j+1),node(i-1,j)]
            cx,cz = node(i,j)
            poly = [(cx+(x-cx)*.968,cz+(z-cz)*.959) for x,z in corners]
            for axis,limit,sgn in ((0,0,1),(0,10,-1),(1,0,1),(1,height,-1)):
                poly = clip(poly,axis,limit,sgn)
            if len(poly) >= 3:
                offset = rng.uniform(-.010,.006)
                batches[rng.randrange(len(colors))].add(poly,lambda z:front(z)+offset,
                                                       lambda z:front(z)+.035)
    for i,(batch,mat) in enumerate(zip(batches,colors)):
        batch.flush(b,'StoneFace'+str(i),mat)


def screen(b, base, height, mats, arch):
    # Horizontal webbing and curved webs enclose real openings across the full depth.
    batches = [SolidBatch() for _ in mats]
    width = .4
    for i in range(25):
        x = i*width
        batch = batches[(i*5//3)%len(batches)]
        if arch and i%7 not in (2,3,4):
            batch.rect(x+.003,x+width-.003,base,base+height,-.102,.102)
            continue
        for z in (base,base+height-.02):
            batch.rect(x+.003,x+width-.003,z,z+.02,-.102,.102)
        if arch:
            for direction in (1,-1):
                pts=[]
                for j in range(11):
                    u=j/10
                    f=u if direction==1 else 1-u
                    pts.append((x+.003+u*(width-.006),base+.021+(height-.061)*math.sin(f*1.57)))
                batch.add(pts+[(a,z+.018) for a,z in reversed(pts)],-.102,.102)
        else:
            for end in (0,1):
                # Bowed ends of adjacent solid lobes leave an hourglass-shaped aperture.
                pts=[]
                for j in range(9):
                    t=j/8
                    length=.045+.081*math.sin(math.pi*t)
                    pts.append((x+(width-length if end else length),base+.02+t*(height-.04)))
                if end:
                    pts=[(x+width-.003,base+.02),(x+width-.003,base+height-.02)]+pts[::-1]
                else:
                    pts=[(x+.003,base+.02)]+pts+[(x+.003,base+height-.02)]
                batch.add(pts,-.102,.102)
    for i,(batch,mat) in enumerate(zip(batches,mats)):
        batch.flush(b,('ScreenArch' if arch else 'Screen')+str(i),mat)


def wall(b,key):
    if key=='block_screen':
        mats=palette(b,'Screen wall concrete',(128,126,125),[-6,0,5])
        b.box('Plinth',(5,0,.409),(10,.235,.818),b.mat('Dark plinth',(77,75,73),'stone'))
        row_blocks(b,'BlockCourse',.818,3,.21,mats)
        screen(b,1.448,.186,mats,False)
        row_blocks(b,'FlushTop',1.634,1,.066,mats,depth=.205,width=.4)
    elif key=='block_stone_cap':
        rubble_base(b,1.105)
        mats=palette(b,'Old grey block',(117,116,111),[-8,0,6])
        b.box('BoundaryBand',(5,0,1.175),(10,.265,.14),mats[0])
        row_blocks(b,'BlockCourse',1.245,2,.265,mats,width=.5)
        row_blocks(b,'Coping',1.775,1,.065,mats,depth=.255,width=.8)
    else:
        diagonal_base(b,1.305)
        mats=palette(b,'Weathered light block',(153,147,133),[-8,0,7])
        b.box('BoundaryBand',(5,0,1.375),(10,.255,.14),mats[0])
        row_blocks(b,'BlockCourse',1.445,1,.255,mats)
        screen(b,1.700,.249,mats,True)
        row_blocks(b,'ThinTop',1.949,1,.051,mats,depth=.214,width=.8)


def iron(b,key):
    white=key!='iron_silver'
    material=b.mat('Ivory enamel' if white else 'Dull galvanised silver',
                   (217,219,211) if white else (165,172,171),'metal')
    horizontal=key=='iron_white_rails'
    height=1.00 if horizontal else 1.05
    for i in range(5):
        x=2*i+.029
        if horizontal:
            b.rod('IronPost',(x,0,0),(x,0,height),.029,material)
            for z in (.27,.60,.89):
                b.rod('HorizontalTube',(2*i,.008,z),(2*i+2,.008,z),.0185,material)
        else:
            b.box('IronPost',(x,0,height/2),(.052,.061,height),material)
            for z in (.145,.982):
                b.box('IronRail',(2*i+1.03,.009,z),(1.92,.034,.034),material)
            for j in range(1,14):
                b.box('Picket',(2*i+.03+j*1.967/14,-.004,.564),(.019,.025,.815),material)


def build(key,b):
    if key in ('hoarding_white','hoarding_white_slit'):
        hoard(b,slit=key=='hoarding_white_slit')
    elif key in ('hoarding_mesh_gate','chainlink_green'):
        wire(b,gate=key=='hoarding_mesh_gate')
    elif key.startswith('block_'):
        wall(b,key)
    else:
        iron(b,key)
