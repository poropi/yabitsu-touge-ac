"""同一カメラの可視画素で広場の家・川筋・上り道を比較する。"""
import json
from pathlib import Path
import sys
from collections import Counter

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

folder, output = map(Path,sys.argv[sys.argv.index("--")+1:])
s=np.load(folder/"scene.npz")
xyz,faces,uv,mat=[s[k] for k in ("xyz","faces","uv","mat")]
origin=xyz.mean(0).astype(float)
xyz=(xyz-origin).astype("f4")
tree=BVHTree.FromPolygons(xyz.tolist(),faces.tolist(),all_triangles=True)
masks=[np.load(folder/f"alpha_{i}.npy") for i in range(int(mat.max())+1)]
names=json.loads((folder/"object_names.json").read_text())
labels=np.load(folder/"labels.npy")
tri=xyz[faces]
a=tri[:,0]
b=tri[:,1]-a
c=tri[:,2]-a
n=np.cross(b,c)
n/=np.maximum((n*n).sum(1)[:,None],1e-25)
du=np.cross(c,n)
dv=np.cross(n,b)
tex=uv[faces]
u0=tex[:,0]
u1=tex[:,1]-u0
u2=tex[:,2]-u0

def hit(eye,d):
    for _ in range(64):
        pt,normal,idx,dist=tree.ray_cast(eye,d,250)
        if idx is None:
            return "空・遠景"
        if mat[idx]<0:
            return names[labels[idx]]
        v=np.asarray(pt)-a[idx]
        u,vv=(u0[idx]+(v@du[idx])*u1[idx]+(v@dv[idx])*u2[idx])%1
        mask=masks[mat[idx]]
        if mask[int(vv*mask.shape[0])%mask.shape[0],int(u*mask.shape[1])%mask.shape[1]]:
            return names[labels[idx]]
        eye=pt+d*.0004
    return "未判定"

width,height=240,160
out={}
for job in json.loads((folder/"cameras.json").read_text()):
    if job["name"] not in ("terminal_reverse","shelter_front","return_bus","nio_summer","bridge_e","bridge_w","shop_inside"):continue
    f=Vector(job["aim"]).normalized()
    r=f.cross(Vector((0,0,1))).normalized()
    up=r.cross(f)
    eye=Vector(np.asarray(job["position"])-origin)
    k=np.tan(np.deg2rad(job["fov"]/2))
    counts=Counter()
    for y in range(height):
        line=f+up*(k*(height-2*y-1)/width)
        for x in range(width):
            name=hit(eye,(line+r*(k*(2*x+1-width)/width)).normalized())
            if "m07_plaza_" in name:
                name = "広場標示" if ("_white" in name or "_ochre" in name) else "広場の植栽・柵等"
            elif name.startswith("1ROAD_m07_nio_lane"):name="上り道"
            elif name.startswith(("hk_m02_streamstones","m02_water")):name="既存の水面と川石"
            elif name.startswith("m07_stream_"):name="追加した岸の草木・石"
            elif name!="H14":name="その他"
            counts[name]+=1
    out[job["name"]]=dict(counts)
output.write_text(json.dumps(dict(width=width,height=height,views=out),ensure_ascii=False,indent=2))
