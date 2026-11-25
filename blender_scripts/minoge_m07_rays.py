"""KN5から抽出した草の急面を細分し、道路上の両高さから全方位で可視性を調べる。"""
import json
from pathlib import Path
import sys

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

folder, output = map(Path,sys.argv[sys.argv.index("--")+1:])
scene = np.load(folder/"scene.npz")
xyz,faces,uv,mat,grass,eyes,scope = [scene[k] for k in ("xyz","faces","uv","mat","grass","cameras","scope")]
offset = xyz.mean(0).astype(float)
xyz = (xyz-offset).astype("f4")
eyes = eyes-offset
names = json.loads((folder/"names.json").read_text())
masks = [np.load(folder/f"alpha_{i}.npy") for i in range(int(mat.max())+1)]
tree = BVHTree.FromPolygons(xyz.tolist(),faces.tolist(),all_triangles=True)
eye_vectors = [Vector(e) for e in eyes]
rings = np.split(scope-offset[:2],np.cumsum(scene["ring_sizes"])[:-1])
# Flatten edges only after dropping each ring's repeated closing point.
edge_start = np.concatenate([ring[:-1] for ring in rings])
edge_end = np.concatenate([ring[1:] for ring in rings])
# Keep candidates on the inside even where an old, coarse triangle crosses the border.
def inside(p):
    a,b = edge_start,edge_end
    hit = (a[:,1]>p[1])!=(b[:,1]>p[1])
    return np.count_nonzero(a[hit,0]+(p[1]-a[hit,1])*(b[hit,0]-a[hit,0])/(b[hit,1]-a[hit,1])>p[0])%2

tri_xyz = xyz[faces]
tri_start = tri_xyz[:,0]
edge_u, edge_v = tri_xyz[:,1]-tri_start, tri_xyz[:,2]-tri_start
normal = np.cross(edge_u,edge_v)
normal /= np.maximum((normal*normal).sum(1)[:,None],1.e-25)
bary_u,bary_v = np.cross(edge_v,normal),np.cross(normal,edge_u)
tri_uv=uv[faces]
uv_base = tri_uv[:,0]
uv_u,uv_v = tri_uv[:,1]-uv_base,tri_uv[:,2]-uv_base

def visible(eye,target,face):
    line = target-eye
    direction = line.normalized()
    start = eye
    for _ in range(128):
        distance = (target-start).length
        point, _, hit, travel = tree.ray_cast(start,direction,distance+.003)
        if hit is None or hit == face or (abs(travel-distance)<.0006 and grass[hit]>=0):
            return True
        if mat[hit] < 0:
            return False
        delta = np.asarray(point)-tri_start[hit]
        x,y = (uv_base[hit]+(delta@bary_u[hit])*uv_u[hit]+(delta@bary_v[hit])*uv_v[hit])%1
        mask=masks[mat[hit]]
        if mask[int(y*mask.shape[0])%mask.shape[0],int(x*mask.shape[1])%mask.shape[1]]:
            return False
        start = point+direction*.0004
        if (target-start).dot(direction)<=0:
            return True
    return False

rows = []
area = 0.
visible_area = 0.
examined = hidden = 0
hidden_cells = {}
for face in np.flatnonzero(grass>=0):
    t = xyz[faces[face]].astype(float)
    parts = [t]
    while parts:
        tri = parts.pop()
        edge = np.roll(tri,-1,axis=0)-tri
        k = int(np.argmax((edge*edge).sum(1)))
        if edge[k]@edge[k]>1.0:
            a,b,c = np.roll(tri,-k,axis=0)
            mid = (a+b)*.5
            parts.extend((np.array([a,mid,c]),np.array([mid,b,c])))
            continue
        sample = tri.mean(0)
        if not inside(sample):
            continue
        target = Vector(sample)
        plan_area = abs(np.cross(tri[1]-tri[0],tri[2]-tri[0])[2])*.5
        area += plan_area
        examined += 1
        for i in np.argsort(((eyes-sample)**2).sum(1)):
            if visible(eye_vectors[i],target,face):
                rows.append([names[grass[face]],*(sample+offset).tolist(),int(i),plan_area])
                visible_area += plan_area
                break
        else:
            hidden += 1
            east,north,z = sample+offset
            hidden_cells[int(np.floor(east)),int(np.floor(north))] = [east,north,z]
output.write_text(json.dumps(dict(eye_xyz_m=(eyes+offset).tolist(),grass_samples=examined,
    occluded_cells_1m=list(hidden_cells.values()),occluded_samples=hidden,visible_samples=len(rows),sample_max_edge_m=1.,
    sampled_plan_area_m2=area,visible_sample_plan_area_m2=visible_area,
    visible_columns=["node","east_m","north_m","z_m","first_visible_eye","subtriangle_area_m2"],
    visible=rows),ensure_ascii=False),encoding="utf-8")
print("草地の見通し",examined,len(rows),visible_area,flush=True)
