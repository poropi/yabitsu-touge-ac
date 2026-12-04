"""P08の折れた各平面を、同じUV写像の両面描画用四角形に切り詰める。"""
import io
import json
import struct
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

ASSET = Path(__file__).resolve().parents[1]
OLD = ASSET.parent / "plants_std_g1v2/export"
OUT = ASSET / "export"
ROOT = ASSET.parents[2]
WORK = ROOT / "export/plants_std/work/p18"
SHAPE_LEVELS = 8  # 2048角から16角まで
PARENT = np.array([[0., 0.], [1., 0.], [0., 1.]])


def read_mips(path):
    data = path.read_bytes()
    size, = struct.unpack_from('<I', data, 12)
    count, = struct.unpack_from('<I', data, 28)
    assert size == 2048 and count == 12 and data[84:88] == b'DXT5'
    offset = 128
    levels = []
    for _ in range(count):
        length = 16 * ((size + 3) // 4) ** 2
        header = bytearray(data[:128])
        struct.pack_into('<III', header, 12, size, size, length)
        struct.pack_into('<I', header, 28, 1)
        with Image.open(io.BytesIO(header + data[offset:offset+length])) as image:
            levels.append(np.array(image.convert('RGBA'))[:, :, 3])
        offset += length
        size = max(1, size // 2)
    assert offset == len(data)
    return levels


def alpha_cells(levels):
    # 全縮小段のテクセル中心が乗る半テクセル格子。各小区画内で
    # 双線形補間の最大は四隅のどれかにある。境界を含む区画全体を残す。
    grid = levels[0].shape[0] * 2
    nodes = np.zeros((grid+1, grid+1), bool)
    for alpha in levels:
        axis = np.clip(np.arange(grid+1) * (len(alpha)/grid) - .5, 0, len(alpha)-1)
        lo = axis.astype(int)
        hi = np.minimum(lo+1, len(alpha)-1)
        t = axis-lo
        horizontal = alpha[:, lo] * (1-t) + alpha[:, hi] * t
        for i in range(0, grid+1, 64):
            s = slice(i, i+64)
            sampled = horizontal[lo[s]] * (1-t[s,None]) + horizontal[hi[s]] * t[s,None]
            nodes[s] |= sampled > .3*255
    return nodes[1:, 1:] | nodes[1:, :-1] | nodes[:-1, 1:] | nodes[:-1, :-1]


def support_hull(cells, uv):
    # UV三角形内の各走査行について、最初と最後の可視区画を包む。
    # 凸包しか使わないため、行の途中の透明画素は境界に影響しない。
    grid = len(cells)
    tri = uv.copy() * grid
    tri[:, 1] = grid - tri[:, 1]
    poly = shapely.Polygon(tri)
    rows = np.arange(max(0, int(tri[:,1].min())), min(grid, int(np.ceil(tri[:,1].max()))))
    strips = shapely.intersection(poly, shapely.box(0, rows, grid, rows+1))
    bounds = shapely.bounds(strips)
    rects = []
    for y, bounds_row in zip(rows, bounds, strict=True):
        lo = max(0, int(np.floor(bounds_row[0])))
        hi = min(grid, int(np.ceil(bounds_row[2])))
        used = np.flatnonzero(cells[y, lo:hi])
        if len(used):
            rects.append((lo+used[0], y, lo+used[-1]+1, y+1))
    bounds = np.array(rects)
    points = shapely.get_coordinates(shapely.intersection(poly, shapely.box(*bounds.T)))
    points = points[ConvexHull(points).vertices] / grid
    points[:,1] = 1-points[:,1]
    return (points-uv[0]) @ np.linalg.inv(uv[1:]-uv[0])


def det(a, b):
    return a[...,0]*b[...,1] - a[...,1]*b[...,0]


def tangent_envelope(h):
    # 凸包の辺・元の3辺・中間方位の支持線の交点から、元面の内側に
    # 収まる外接四角形を比較する。小さいものを連続最適化の初期値にする。
    directions = []
    for polygon in (h, PARENT):
        edge = np.roll(polygon,-1,axis=0)-polygon
        directions.extend(np.arctan2(-edge[:,0],edge[:,1]))
    directions.extend(np.deg2rad(np.arange(0,360,10)))
    angles = np.unique(np.round(np.mod(directions,2*np.pi),11))
    n = np.column_stack((np.cos(angles),np.sin(angles)))
    d = (n@h.T).max(1)
    den = det(n[:,None],n[None])
    valid = den>1e-9
    den = np.where(valid,den,1.)
    corners = np.stack(((d[:,None]*n[None,:,1]-n[:,None,1]*d[None])/den,
                        (n[:,None,0]*d[None]-d[:,None]*n[None,:,0])/den),axis=-1)
    valid &= (corners.min(2)>-1e-9) & (corners.sum(2)<1+1e-9)
    best, smallest = None, 1.000001
    for i,j in zip(*np.nonzero(np.triu(valid,1)),strict=True):
        k,l = np.nonzero(np.triu(valid,1) & valid[j,:,None] & valid[None,:,i])
        use = k>j
        if not use.any():
            continue
        k,l = k[use],l[use]
        p = np.stack((np.broadcast_to(corners[i,j],(len(k),2)),corners[j,k],
                      corners[k,l],corners[l,i]),axis=1)
        area = det(p,np.roll(p,-1,axis=1)).sum(1)
        choice = area.argmin()
        if area[choice] < smallest:
            best, smallest = p[choice], area[choice]
    return best


def enclose(support, pinned):
    cloud = np.vstack([support, PARENT[list(pinned)]])
    hull = ConvexHull(cloud)
    h = cloud[hull.vertices]
    area_floor = 2*hull.volume
    # 軽微な数値誤差だけを許容し、元三角形と全支持点の間に4辺を置く。
    def edges(v):
        q = v.reshape(4,2)
        return det((np.roll(q,-1,axis=0)-q)[:,None], h[None]-q[:,None]).ravel()

    def edge_jac(v):
        q = v.reshape(4,2)
        result = np.zeros((4,len(h),4,2))
        for i in range(4):
            j = (i+1)%4
            result[i,:,i,0] = q[j,1]-h[:,1]
            result[i,:,i,1] = h[:,0]-q[j,0]
            result[i,:,j,0] = h[:,1]-q[i,1]
            result[i,:,j,1] = q[i,0]-h[:,0]
        return result.reshape(-1,8)

    def area(v):
        q = v.reshape(4,2)
        return det(q,np.roll(q,-1,axis=0)).sum()

    def area_jac(v):
        q = v.reshape(4,2)
        delta = np.roll(q,-1,axis=0)-np.roll(q,1,axis=0)
        return np.column_stack((delta[:,1],-delta[:,0])).ravel()

    constraints = [
        dict(type='ineq', fun=edges, jac=edge_jac),
        dict(type='ineq', fun=lambda v: area(v)-area_floor, jac=area_jac),
        dict(type='ineq', fun=lambda v: 1-v.reshape(4,2).sum(1),
             jac=lambda v: -np.repeat(np.eye(4),2,axis=1)),
    ]
    starts = []
    tangent = tangent_envelope(h)
    if tangent is not None:
        starts.append(tangent.ravel())
    for edge in range(3):
        mid = .5*(PARENT[edge]+PARENT[(edge+1)%3])
        starts.append(np.insert(PARENT, edge+1, mid, axis=0).ravel())
    candidates = starts.copy()
    for q in starts:
        result = minimize(area, q, jac=area_jac, method='SLSQP', bounds=[(0,1)]*8,
                          constraints=constraints, options=dict(maxiter=200,ftol=1e-11))
        if (area(result.x) >= area_floor-2e-8 and edges(result.x).min() >= -2e-8
                and np.min(1-result.x.reshape(4,2).sum(1)) >= -2e-8):
            candidates.append(result.x)
    q = min(candidates,key=area).reshape(4,2).copy()
    for idx in pinned:
        j = np.argmin(np.linalg.norm(q-PARENT[idx],axis=1))
        assert np.linalg.norm(q[j]-PARENT[idx]) < 1e-5
        q[j] = PARENT[idx]
    assert edges(q.ravel()).min() > -3e-7
    return q


def build(record, cells, masks, envelopes):
    with np.load(OLD / record['npz']) as data:
        old = dict(data)
    name = record['name']
    verts = old['verts']
    uv = old['uvs']
    normals = old['normals_blender']
    faces = old['faces']
    start = record['parts'][1]['face_start']
    lo, hi = verts.min(0), verts.max(0)
    pinned = ((verts==lo) | (verts==hi)).any(1)
    wood = np.unique(faces[:start])
    packed = [np.column_stack((verts[wood],uv[wood],normals[wood]))]
    result_faces = np.searchsorted(wood, faces[:start]).tolist()
    offset = len(wood)
    for i in range(start,len(faces),2):
        f = faces[i]
        assert np.array_equal(f[::-1],faces[i+1])
        tex = uv[f].astype(float)
        key = tuple(tex.ravel())
        if key not in masks:
            masks[key] = support_hull(cells,tex)
        fixed = tuple(np.flatnonzero(pinned[f]))
        if (key,fixed) not in envelopes:
            envelopes[key,fixed] = enclose(masks[key],fixed)
        quad = envelopes[key,fixed]
        w = np.column_stack([1-quad.sum(1),quad])
        xyz = w @ verts[f]
        newuv = w @ tex
        n = w @ normals[f]
        n /= np.linalg.norm(n,axis=1)[:,None]
        packed.append(np.column_stack((xyz,newuv,n)))
        # 片側が三角形の頂点に寄った場合も2枚の面積が正になる対角線を選ぶ。
        options = np.array([[[0,1,2],[0,2,3]],[[1,2,3],[1,3,0]]])
        p = quad[options]
        areas = det(p[:,:,1]-p[:,:,0],p[:,:,2]-p[:,:,0])
        choice = areas.min(1).argmax()
        if areas[choice].min() <= 1e-6:
            # 最小の包絡が三角形になったときは最長辺を二分する。
            hull = ConvexHull(quad)
            for drop in range(4):
                rem = np.delete(quad,drop,axis=0)
                if abs(det(rem[1]-rem[0],rem[2]-rem[0])) >= 2*hull.volume-1e-7:
                    break
            else:
                raise ValueError('退化した四角形')
            side = np.argmax(np.linalg.norm(np.roll(rem,-1,axis=0)-rem,axis=1))
            rem = np.roll(rem,-side,axis=0)
            w3 = np.column_stack((1-rem.sum(1),rem))
            w = np.vstack([w3[0],w3[:2].mean(0),w3[1:]])
            n = w @ normals[f]
            packed[-1] = np.column_stack((w @ verts[f],w @ tex,n/np.linalg.norm(n,axis=1)[:,None]))
            choice = 1
        result_faces.extend((options[choice]+offset).tolist())
        offset += 4
    attributes, inv = np.unique(np.concatenate(packed).astype('f4'),axis=0,return_inverse=True)
    xyz = attributes[:,:3]
    result = inv.ravel()[result_faces].astype('i4')
    tris = xyz[result].astype(float)
    assert np.linalg.norm(np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1).min() > 1e-8
    np.testing.assert_array_equal([xyz.min(0),xyz.max(0)],[lo,hi])
    np.testing.assert_array_equal(xyz[result[:start]],verts[faces[:start]])
    np.savez_compressed(OUT/record['npz'],verts=xyz,uvs=attributes[:,3:5],
                        normals_blender=attributes[:,5:],faces=result)
    record.update(backface_culling=False,triangle_count_includes_backfaces=False,
                  dds=f"near_{record['species']}.dds")
    print(name,len(result),flush=True)


def main():
    catalog = json.loads((OLD/'models.json').read_text())
    catalog['material'].update(backface_culling=False,add_backfaces=False,cull_mode='OFF')
    for species in ('sugi','hinoki','broadleaf'):
        mips = read_mips(OUT/f'near_{species}.dds')
        original = read_mips(OLD/f'near_{species}.dds')
        for a,b in zip(mips,original,strict=True):
            np.testing.assert_array_equal(a,b)
        # 8角以下では隣の枝や樹皮が混ざる。ゲーム相当の12視点で別に評価する。
        cells = alpha_cells(mips[:SHAPE_LEVELS])
        masks, envelopes = {}, {}
        for row in catalog['models']:
            if row['species']==species:
                build(row,cells,masks,envelopes)
    (OUT/'models.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
