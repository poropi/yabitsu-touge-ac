"""P06。P10の読み取り用試し版から対象個体を取り、独立した制作元を作る。"""
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from model import Mesh

ASSET = Path(__file__).resolve().parents[1]
ROOT = ASSET.parents[2]
sys.path.insert(0, str(ROOT))
from yabitsu import kn5_patch

EXPORT = ASSET / 'export'
TRIAL = ROOT / 'export/plants_std/integrate/build_p10.final/yabitsu/yabitsu_minoge_m02.kn5'
ATLAS = 'shuro_summer.png'
UP = np.array([0., 0., 1.])
SITES = {
    'm03_shuro': ('参道入口のシュロ', [(82, 0, 116), (83, 0, 312), (84, 0, 208), (86, 0, 196)]),
    'm03_fence_shuro': ('金網沿いのシュロ', [(82, 116, 232), (83, 312, 624), (84, 208, 416), (86, 196, 392)]),
    'm03_fence_canopy': ('金網沿いの広葉樹', [(91, 588, 708), (89, 112, 304)]),
}


def make_atlas():
    rng = np.random.default_rng(601)
    atlas = Image.new('RGBA', (1024, 1024))
    leaf = np.asarray(Image.open(ROOT / 'data/raw/polyhaven_models/tree_small_02/textures/tree_small_02_leaves_diff_2k.jpg'), float)
    y, x = np.mgrid[:512, :512]
    r = np.clip(1 - (y - 4) / 504, 0, 1)
    u = np.clip((x - 4) / 504, 0, 1) * .999999
    for tile, color in enumerate([[37, 57, 36], [51, 72, 45], [71, 58, 41]]):
        # 1枚の扇を開いた座標。葉の根でつながる葉脈が、先端で個別の裂片になる。
        n = [27, 28, 24][tile]
        edges = np.r_[0., np.cumsum(rng.uniform(.82, 1.18, n))]
        edges /= edges[-1]
        idx = np.searchsorted(edges[1:], u)
        phase = (u - edges[idx]) / (edges[idx+1] - edges[idx])
        reach = rng.uniform(.83, .99, n)[idx]
        slit = rng.uniform(.26, .43, n)[idx]
        spread = np.clip((r - slit) / (reach - slit), 0, 1)
        taper = .33 * spread + .23 * np.clip((spread - .76) / .24, 0, 1) ** 1.3
        half = (phase - .5) * 2
        xx = (77 - 51*r + 2.4*half)*leaf.shape[1]/400
        yy = (133 + 18*r + 11*half)*leaf.shape[0]/400
        grain = map_coordinates(leaf[:,:,1], [yy,xx], order=1) / 75
        light = (.74+.32*phase + .17*np.sin(np.pi*phase)) * (.79+.26*r) * rng.uniform(.85,1.14,n)[idx]
        light *= np.clip(.82+.23*grain,.83,1.30)
        light *= 1 + .12*np.cos(2*np.pi*phase*8) + .19*np.exp(-((phase-.52)/.045)**2)
        mask = (r < reach) & (phase > taper*.78) & (phase < 1-taper)
        mask |= r < .28
        base_color=np.array(color)
        if tile==2:
            base_color=base_color + (1-r[:,:,None])*np.array([-17,-2,-12])
        data = np.dstack([np.clip(light[:,:,None]*base_color,0,255),mask*255]).astype('uint8')
        atlas.paste(Image.fromarray(data), ((tile%2)*512,(tile//2)*512))
    # 標準広葉樹の樹皮写真を下地にし、シュロ皮の細長い繊維を斜めに重ねる。
    common = Image.open(ASSET/'broadleaf_summer.png').crop((1024,1536,2048,2048)).resize((512,512))
    lum = np.asarray(common.convert('L'),float)
    bark = np.array([61,47,33]) * np.clip(.67+.38*lum/np.median(lum),.48,1.85)[:,:,None]
    bark = Image.fromarray(bark.astype('uint8')).convert('RGBA')
    draw = ImageDraw.Draw(bark)
    for i in range(8400):
        x0,y0 = rng.uniform(-80,590,2)
        run = rng.uniform(7,95); lean = rng.choice([-1,1])*rng.uniform(.22,.85)
        curl = rng.uniform(-8,8)
        pts = [(x0+run*lean*t+curl*np.sin(np.pi*t), y0+run*t) for t in (0,.25,.5,.75,1)]
        shade = rng.uniform(.52,1.6)
        draw.line(pts,fill=tuple((np.array([65,50,36])*shade).astype(int))+(255,),width=int(rng.choice([1,1,1,2])))
    atlas.paste(bark,(512,512))
    atlas.save(ASSET/ATLAS)


def tile_uv(tile, u, v):
    return ((tile%2 + (.01+.98*u))*.5, 1-(tile//2 + (.99-.98*v))*.5)


def unit(v):
    return v/np.linalg.norm(v)


def normal_patch(mesh, points, uv):
    normal = unit(np.cross(points[1]-points[0], points[-1]-points[0]))
    mesh.patch(points,uv,[normal]*len(points))


def make_palm(height, seed):
    mesh = Mesh()
    rng = np.random.default_rng(seed)
    parts = []
    def section(label, start):
        parts.append(dict(name=label, face_start=start, face_end=len(mesh.faces), texture='../'+ATLAS))
    def center(z):
        return np.array([.12*(z/height)**1.15, .075*(z/height)**1.4, z])
    main_h = height - .87
    levels = [0, .17, main_h*.47, main_h*.80, main_h-.19, main_h]
    radii = np.array([.162,.151,.141,.132,.112,.037]) * (height/5.41)**.35
    sides = 14
    ring = [np.array([np.cos(a),np.sin(a),0]) for a in np.arange(sides)*2*np.pi/sides]
    for j, (a,b) in enumerate(zip(levels,levels[1:])):
        for i, n in enumerate(ring):
            k = (i+1)%sides
            coords = [center(z)+r*normal for z,r,normal in [(a,radii[j],n),(a,radii[j],ring[k]),(b,radii[j+1],ring[k]),(b,radii[j+1],n)]]
            uv = [tile_uv(3,u,v) for u,v in [(i/sides,0),((i+1)/sides,0),((i+1)/sides,1),(i/sides,1)]]
            mesh.patch(coords,uv,[n,ring[k],ring[k],n])
    for i in range(24):
        z = rng.uniform(.19,main_h-.13)
        a = i*2.39996
        side = np.array([np.cos(a),np.sin(a),0]); across = np.cross(UP,side)
        rad = np.interp(z,levels,radii)
        base = center(z)+side*(rad+.002)
        pts=[base-across*.048,base+across*.032+UP*.03,base+side*.028+across*rng.uniform(-.055,.055)-UP*rng.uniform(.07,.18)]
        normal_patch(mesh,pts,[tile_uv(3,u,v) for u,v in [(0,1),(.21,1),(.12,.25)]])
    section('繊維に覆われた幹と葉鞘',0)
    start = len(mesh.faces)
    # 枯葉・下向きの緑葉・水平葉・立ち上がる若葉。各葉の基部を主軸につなぐ。
    sets = [(4,-45,-76,2),(7,-21,-60,0),(8,8,-22,0),(8,32,51,0),(5,59,82,1)]
    for tier,(count,stalk_angle,blade_angle,tile) in enumerate(sets):
        for j in range(count):
            a = (j/count)*2*np.pi+tier*2.40+rng.uniform(-.16,.16)
            radial=np.array([np.cos(a),np.sin(a),0]); across=np.cross(UP,radial)
            root = center(main_h+.04-(4-tier)*.076+rng.uniform(-.085,.06))
            angle=np.radians(stalk_angle+rng.uniform(-8,8))
            inset = j%3==0 or tier==4
            length = rng.uniform(.18,.36) if inset else rng.uniform(.44,.76)
            if tier==0: length=rng.uniform(.37,.64)
            hub=root+length*(radial*np.cos(angle)+UP*np.sin(angle))
            # 葉柄は細い三角断面。UVは葉元の不透明な帯から取る。
            axis=unit(hub-root);other=unit(np.cross(axis,across))
            normals=[np.cos(t)*across+np.sin(t)*other for t in [0,2*np.pi/3,4*np.pi/3]]
            for i,n in enumerate(normals):
                k=(i+1)%3
                pts=[root+.021*n,root+.021*normals[k],hub+.010*normals[k],hub+.010*n]
                mesh.patch(pts,[tile_uv(tile,u,v) for u,v in [(.24,.05),(.26,.05),(.26,.25),(.24,.25)]],[n,normals[k],normals[k],n])
            pitch=np.radians(blade_angle+rng.uniform(-12,12))
            forward=radial*np.cos(pitch)+UP*np.sin(pitch)
            blade_normal=unit(np.cross(radial,across))*np.cos(pitch)-radial*np.sin(pitch)
            roll=rng.uniform(-.26,.26)
            lateral=across*np.cos(roll)+blade_normal*np.sin(roll)
            radius=rng.uniform(.397,.432) if tier!=0 else rng.uniform(.37,.402)
            arc=np.radians(rng.uniform(78,94) if tier else rng.uniform(61,79))
            droop=rng.uniform(.048,.115) if tier else rng.uniform(.12,.18)
            nodes=[]
            steps=5 if inset else 7
            for t in ((.54,1.) if inset else (.42,.74,1.0)):
                row=[]
                for i in range(steps+1):
                    s=i/steps;phi=(2*s-1)*arc
                    edge=(1-.085*abs(2*s-1)**2)
                    v=hub+radius*t*edge*(np.sin(phi)*lateral+np.cos(phi)*forward)
                    v+=blade_normal*(.045*t*(1-abs(2*s-1))+.015*t*((-1)**i))
                    v-=UP*droop*(max(0,t-.54)/.46)**1.6
                    row.append((v,tile_uv(tile,s,t)))
                nodes.append(row)
            for i in range(steps):
                pts,uv=zip((hub,tile_uv(tile,(i+.5)/steps,0)),nodes[0][i],nodes[0][i+1])
                normal_patch(mesh,pts,uv)
            for lower,upper in zip(nodes,nodes[1:]):
                for i in range(steps):
                    pts,uv=zip(lower[i],upper[i],upper[i+1],lower[i+1])
                    normal_patch(mesh,pts,uv)
        section(('垂れた古葉','下向きの緑葉','横に開く掌状葉','斜めに開く掌状葉','上向きの若葉')[tier],start)
        start=len(mesh.faces)
    v=np.asarray(mesh.verts)
    # 葉身は実寸のまま、葉柄と樹冠をまとめて上下し、元の梢高に合わせる。
    dz=height-v[:,2].max()
    bark_end=parts[0]['face_end']
    first_green=np.min(np.array(mesh.faces)[bark_end:])
    v[:first_green,2] *= (main_h+dz)/main_h
    v[first_green:,2]+=dz
    return v,np.asarray(mesh.faces),np.asarray(mesh.uvs),np.asarray(mesh.normals),parts


def fence_canopy(size,catalog,base_radius):
    rec=next(m for m in catalog['models'] if m['name']=='m12')
    plant=rec['individuals'][2]
    data=np.load(EXPORT/rec['npz'])
    begin,end=plant['start'],plant['end']
    f=data['faces'][begin:end];ids,inv=np.unique(f,return_inverse=True)
    v=data['verts'][ids]-plant['root']; normal=data['normals_blender'][ids]
    scale=size/np.ptp(v,axis=0)
    v=v*scale;v[:,2]-=v[:,2].min()
    normal=normal/scale;normal/=np.linalg.norm(normal,axis=1)[:,None]
    parts=[dict(p,face_start=p['face_start']-begin,face_end=p['face_end']-begin)
           for p in rec['parts'] if p['face_start']>=begin and p['face_end']<=end]
    # 根元の幹径を旧個体に合わせ、上の枝の取り付け位置まで連続的に戻す。
    wood=np.unique(inv.reshape(-1,3)[:parts[0]['face_end']]); z=v[wood,2]
    at_foot=wood[z<.05]; center=v[at_foot,:2].mean(0)
    radius=np.linalg.norm(v[at_foot,:2]-center,axis=1).mean()
    factor=1+(base_radius/radius-1)*np.clip(1-z/np.max(z),0,1)
    v[wood,:2]=center+(v[wood,:2]-center)*factor[:,None]
    return v,inv.reshape(-1,3),data['uvs'][ids],normal,parts


def main(work):
    make_atlas()
    index_file=EXPORT/'models.json'
    catalog=json.loads(index_file.read_text())
    catalog['models']=[m for m in catalog['models'] if m['name'] not in SITES]
    with kn5_patch.open_flat(TRIAL) as kn:
        for i,(key,(label,ranges)) in enumerate(SITES.items()):
            out=work/key;out.mkdir(parents=True,exist_ok=True)
            raw={};points=[];paths=[];alpha=[];old=0
            for j,(number,first,last) in enumerate(ranges):
                node=kn.nodes[f'm04_approved_{number:03}']
                vertices,faces=node.mesh(kn.data);f=faces[first:last]
                ids,remap=np.unique(f,return_inverse=True)
                raw[f'v{j}']=vertices[ids];raw[f'f{j}']=remap.reshape(-1,3)
                xyz=kn5_patch.world_vertices(vertices[ids]);points.append(xyz);old+=len(f)
                tex=kn.diffuse_textures[node.material];a,b=kn.texture_ranges[tex];path=out/(tex+'.png')
                Image.open(BytesIO(kn.data[a:b])).convert('RGBA').save(path)
                paths.append(str(path));alpha.append(kn.alpha_tested[node.material])
            np.savez_compressed(out/'before.npz',**raw,paths=paths,alpha=alpha)
            base=points[0];base=base[base[:,2]<base[:,2].min()+.035]
            root=np.r_[np.unique(base[:,:2],axis=0).mean(0),base[:,2].min()]
            size=np.ptp(np.vstack(points),axis=0)
            if key.endswith('shuro'):
                v,f,uv,n,parts=make_palm(size[2],620+i)
            else:
                base_radius=np.linalg.norm(np.unique(base[:,:2],axis=0)-root[:2],axis=1).mean()
                v,f,uv,n,parts=fence_canopy(size,catalog,base_radius)
            assert len(f)<=old*1.5
            np.savez_compressed(EXPORT/(key+'.npz'),verts=v.astype('f4'),faces=f.astype('i4'),uvs=uv.astype('f4'),normals_blender=n.astype('f4'))
            tex=list(dict.fromkeys(p['texture'] for p in parts))
            rec=dict(name=key,species=label,distance='near',npz=key+'.npz',texture=tex[0],texture_dark=tex[0],textures=tex,
                     triangles=len(f),before_triangles=old,triangle_limit=int(old*1.5),sample_origin_blender=root.tolist(),
                     input_groups=[list(range(len(ranges)))],individuals=[dict(root=[0,0,0],group=0,label=label,start=0,end=len(f))],
                     parts=parts,source_face_spans=[dict(node=f'm04_approved_{n:03}',first=a,end=b) for n,a,b in ranges])
            rec.update(zip(['width_m','depth_m','height_m'],np.ptp(v,axis=0).tolist()))
            catalog['models'].append(rec)
            print(key,old,len(f),root.round(4),size.round(3),np.ptp(v,axis=0).round(3))
    index_file.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
