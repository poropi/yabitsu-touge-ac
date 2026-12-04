"""元のM1の切り出しに写った個体だけを、根元基準でローカル空間に復元する。"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ASSET = Path(__file__).resolve().parents[1]
ROOT = ASSET.parents[2]
SAMPLE = ROOT / "export/plants_std/ref/before_samples/m01.npz"
BAKE = json.loads(Path(__file__).with_name("boughs.json").read_text())
CARDS = np.array([c["xyz"] for c in BAKE["cards"]])
UV = np.array([c["uv"] for c in BAKE["cards"]])


def xyz(v):
    return v[..., [0, 2, 1]] * [1., -1., 1.]


def individuals():
    data = np.load(SAMPLE)
    for part in (0, 2):
        wood = xyz(data[f"v{part}"][:,:3]).reshape(-1,20,3)
        foliage = xyz(data[f"v{part+1}"][:,:3]).reshape(-1,4,3)
        wood_faces, leaf_faces = [data[f"f{i}"] for i in [part,part+1]]
        centers = foliage.mean(1)
        roots, starts = [], []
        for trunk in wood:
            base = np.unique(trunk[trunk[:,2]==trunk[:,2].min()],axis=0).mean(0)
            h = (trunk[:,2].max()-base[2]-.012)/.73
            dist = np.linalg.norm(centers[:,:2]-base[:2],axis=1)
            first = (abs(centers[:,2]-(base[2]+.012+.86*h))<.005) & (abs(dist-.21*min(h*.35,3.5))<.005)
            starts.append(np.flatnonzero(first)[0])
            roots.append(base)
        for j, (root, start, end) in enumerate(zip(roots, starts, [*starts[1:], len(foliage)])):
            w = wood_faces[wood_faces[:,0]//20 == j]
            f = leaf_faces[(leaf_faces[:,0]//4>=start)&(leaf_faces[:,0]//4<end)]
            if not len(f):
                continue
            visible = foliage.reshape(-1,3)[f]
            radius = np.linalg.norm(wood[j,0,:2]-root[:2])
            yield root, radius, len(w), foliage[start:end], visible


class Mesh:
    def __init__(self):
        self.verts, self.uvs, self.faces, self.normals = [], [], [], []

    def patch(self, points, uv, normals):
        base = len(self.verts)
        self.verts.extend(points)
        self.uvs.extend(uv)
        self.normals.extend(normals)
        self.faces.append((base, base+1, base+2))
        if len(points)==4:
            self.faces.append((base, base+2, base+3))

    def limb(self, path, radii, sides, phase):
        # 各段を枝の接線に垂直に切り、太い側から細い側へ樹皮を続ける。
        axis = path[-1]-path[0]
        axis /= np.linalg.norm(axis)
        a = np.cross(axis,[0,1,0])
        a /= np.linalg.norm(a)
        b = np.cross(axis,a)
        angles = np.arange(sides)*2*np.pi/sides+phase
        offsets = np.cos(angles[:,None])*a+np.sin(angles[:,None])*b
        rings = [p+r*offsets for p,r in zip(path,radii)]
        if radii[-1] > 0:
            rings[0][:,2] = path[0,2]
        distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        tex_v = .003+.242*distance/distance[-1]
        for k in range(len(path)-1):
            for i in range(sides):
                n=(i+1)%sides
                u0,u1=.503+.493*i/sides,.503+.493*(i+1)/sides
                verts=[rings[k][i],rings[k][n],rings[k+1][n]]
                uv=[[u0,tex_v[k]],[u1,tex_v[k]],[u1,tex_v[k+1]]]
                if radii[k+1]>0:
                    verts.append(rings[k+1][i])
                    uv.append([u0,tex_v[k+1]])
                self.patch(verts,uv,[offsets[i], offsets[n], offsets[n], offsets[i]][:len(verts)])


def make_tree(mesh, row, root, rng):
    base, radius, wood_count, whole, visible = row
    old = whole.reshape(-1,3) - base
    angle = rng.uniform(0, 2*np.pi)
    flip = rng.choice([-1,1])
    rot = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    def pose(points):
        p = np.asarray(points).copy()
        # 原木の傾きの一部を残す。元の足元を動かさず、樹冠幅だけを合わせる。
        p[..., 1] += .38*np.clip((p[...,2]-.8)/2.2,0,1)
        p[..., 0] *= flip
        p[..., :2] = p[..., :2] @ rot
        return p
    raw = pose(CARDS)
    ext = np.ptp(raw.reshape(-1,3),axis=0)
    scale = np.r_[np.ptp(old,axis=0)[:2]/ext[:2],old[:,2].max()/raw[:,:,2].max()]
    def world(points):
        return pose(points)*scale + root
    start = len(mesh.faces)
    if wood_count:
        main = world([[0,0,0],[.17,-.15,1.40],[.06,-.6,2.36],[-.29,-1.48,3.54]])
        # 4角断面の幹にしない。根元は6角、枝は樹皮を滑らかに補間する。
        # 上端の主枝は落葉樹の成木に見られるよう先へ向かって細くする。
        stem = max(radius, .155)
        mesh.limb(main[:2], [stem*1.12,stem*.79], 6, angle)
        mesh.limb(main[1:], [stem*.70,stem*.44,0], 3, angle+.24)
        side = world([[.17,-.15,1.40],[.32,.13,1.95],[.85,.65,2.83]])
        if radius < .145:
            mesh.limb(side[[0,2]], [stem*.55,0], 3, angle-.3)
        else:
            mesh.limb(side, [stem*.59,stem*.33,0], 3, angle-.3)
    wood_end = len(mesh.faces)
    # 同じ樹冠の前後の層を3方位で組み、枝の位置と陰影を投影間で揃える。
    raw_cards = np.array([tile["volume_xyz"] for tile in BAKE["cards"]])
    raw_cards[:,:,0] *= flip
    raw_cards[:,:,:2] = raw_cards[:,:,:2] @ rot
    lo, hi = raw_cards.reshape(-1,3).min(0), raw_cards.reshape(-1,3).max(0)
    lower, upper = old.min(0), old.max(0)
    upper[2] -= .045*(upper[2]-lower[2])
    cards = (raw_cards-lo)/(hi-lo)*(upper-lower)+lower+root
    available = int((wood_count+len(visible))*1.5) - (wood_end-start)
    count = min(len(cards),available//2)
    chosen = range(len(cards))
    if count < len(cards):
        dist = cdist(cards.mean(1),visible.mean(1)-base+root).min(1)
        chosen = sorted(np.argsort(dist)[:count])
    for c in chosen:
        points = cards[c]
        radial = points - (root + (upper+lower)*.5)
        radial /= np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),.001)
        radial += [0,0,1.4]
        radial /= np.linalg.norm(radial,axis=1,keepdims=True)
        mesh.patch(points,UV[c],radial)
    end=len(mesh.faces)
    return start,wood_end,end


def write_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def build():
    rows=list(individuals())
    bases=np.array([row[0] for row in rows if row[2]])
    origin=np.r_[np.mean(bases[:,:2],axis=0),bases[:,2].min()]
    mesh=Mesh()
    pieces=[]
    intervals=[]
    rng=np.random.default_rng(20261127)
    for i,row in enumerate(rows):
        base, radius, wood_count, whole, visible = row
        local=base-origin
        start,split,end=make_tree(mesh,row,local,rng)
        pieces.append(dict(root=local.tolist(),bark=bool(wood_count),stem_radius=radius,
                           old_faces=wood_count+len(visible),start=start,wood_end=split,end=end))
        for label,lo,hi in [('wood',start,split),('foliage',split,end)]:
            if hi>lo:
                intervals.append(dict(name=f"{label}_{i:02}",face_start=lo,face_end=hi))
    v=np.asarray(mesh.verts,np.float32)
    f=np.asarray(mesh.faces,np.int32)
    # 各幹は固定し、林の輪郭に届く枝の張り出しを元の切り出しの外接範囲へ合わせる。
    bounds = np.vstack([r[4].reshape(-1,3) for r in rows])-origin
    owners = np.zeros_like(v)
    for piece in pieces:
        owners[np.unique(f[piece["start"]:piece["end"]])] = piece["root"]
    for axis in (0,1):
        delta = v[:,axis]-owners[:,axis]
        for sign in (-1,1):
            take = delta*sign>.0001
            if not np.any(take):
                continue
            limit = (bounds[:,axis]*sign).max()
            factor = np.min((limit-owners[take,axis]*sign)/(delta[take]*sign))
            v[take,axis] = owners[take,axis]+delta[take]*factor
    out=ASSET/"export"
    np.savez_compressed(out/"m01.npz",verts=v,uvs=np.array(mesh.uvs,np.float32),faces=f, normals_blender=np.array(mesh.normals,np.float32))
    name="../broadleaf_summer.png"
    model=dict(name="m01",species="蓑毛の夏の広葉樹林",distance="near",height_m=float(v[:,2].max()),
               width_m=float(np.ptp(v[:,0])),depth_m=float(np.ptp(v[:,1])),triangles=len(f),
               npz="m01.npz",texture=name,texture_dark=name,parts=intervals,individuals=pieces)
    write_json(out/"models.json",dict(units="m",up="+Z",origin="切り出しの幹の平均XY・最低根元Z",
              uv="Blender bottom-left",material=dict(shader="ksPerPixelAT",alpha_ref=.3,
              texture=name,alternate=name,add_backfaces=False,backface_culling=False),
              models=[model],sample_origin_blender=origin.tolist()))
    print("全三角形",len(f),"旧",sum(p['old_faces'] for p in pieces),"個体",len(pieces),"寸法",np.ptp(v,axis=0))


if __name__ == "__main__":
    build()
