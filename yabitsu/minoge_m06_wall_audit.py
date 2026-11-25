"""運転席07の草の三角と04の空洞を、保存KN5の面番号・現地座標で追跡する。"""
import json

import numpy as np
import shapely

from . import kn5_patch
from .kominoge_stage import circle_hits, in_bbox
from .minoge_m02_ground import WORK
from .s1_roadside import model_files


def intersections(tri, pos, direction):
    a = tri[:, 1]-tri[:, 0]
    b = tri[:, 2]-tri[:, 0]
    h = np.cross(direction,b)
    determinant = (a*h).sum(1)
    valid = abs(determinant)>1e-9
    determinant[~valid] = 1.
    delta = pos-tri[:, 0]
    u = (delta*h).sum(1)/determinant
    q = np.cross(delta,a)
    v = (q*direction).sum(1)/determinant
    distance = (b*q).sum(1)/determinant
    return np.where(valid&(u>=0)&(v>=0)&(u+v<=1)&(distance>0),distance,np.inf)


def survey_face_visibility(pool, job,expected):
    """石垣の道路側から見える三角面を面積の重心でサンプルし、直前にある新設地面を識別。"""
    all_tri = np.concatenate([row[3] for row in pool])
    names = np.concatenate([np.repeat(row[1],len(row[3])) for row in pool])
    idx = np.concatenate([row[2] for row in pool])
    lo,hi = all_tri[:,:,:2].min(1),all_tri[:,:,:2].max(1)
    tree=shapely.STRtree(shapely.box(lo[:,0],lo[:,1],hi[:,0],hi[:,1]))
    on_wall = names == ("1WALL_m06_"+expected)
    wall_centers=all_tri[on_wall].mean(1)
    pos,aim = np.array(job["position"]),np.array(job["aim"])
    right=np.cross(aim,[0,0,1])
    right/=np.linalg.norm(right)
    up=np.cross(right,aim)
    half=np.tan(np.deg2rad(job["fov"]/2))
    totals = {"visible_masonry":0,"m06_grass_immediately_in_front":0,"other_occluder":0}
    grass_examples=[]
    for target in wall_centers:
        delta=target-pos
        dist=np.linalg.norm(delta)
        forward=delta@aim
        if forward<=0 or not 2.<dist<30:
            continue
        x,y=(delta@right)/(forward*half), (delta@up)*1.5/(forward*half)
        if abs(x)>=.97 or abs(y)>=.97:
            continue
        ids=tree.query(shapely.LineString([pos[:2],target[:2]]),predicate="intersects")
        if not len(ids):
            continue
        distances=intersections(all_tri[ids],pos,delta/dist)
        ray=ids[np.argmin(distances)]
        nearest=distances.min()
        if not np.isfinite(nearest):
            continue
        if names[ray].startswith("1WALL_m06_"+expected):
            totals["visible_masonry"]+=1
        elif names[ray].startswith("1GRASS_m06_") and .001<dist-nearest<.30:
            totals["m06_grass_immediately_in_front"]+=1
            grass_examples.append({"face":int(idx[ray]),"grass_node":str(names[ray]),
                                   "depth_offset_m":float(dist-nearest),"pixel":[round(750+750*x),round(500-500*y)]})
        else:
            totals["other_occluder"]+=1
    return {"camera":job["name"],"wall":expected,**totals,"nearest_grass_example":grass_examples[:10]}


def wall_probes(track, north=False, south=False):
    source = json.loads((WORK/"build_m05.vniag15_/comparison_m05.json").read_text())["camera_jobs"]
    cases = [("04",[(240,630),(230,615),(240,640),(415,575)],"m03_g_west_hedge"),
             ("07",[(330,460),(356,480),(330,533)],"m03_g_west_gatefoot")]
    if north:
        cases = [("15",[(1192,536)],"driver"),("15",[(1097,606)],"photo"),
                 ("16",[(1328,566),(1300,560)],"driver"),("16",[(1195,665),(1211,678)],"photo")]
    if south:
        camera_file=track.parent/"comparison_m06.json"
        if camera_file.exists():
            source=json.loads(camera_file.read_text())["camera_jobs"]
        else:
            from scripts.minoge_m05_preview import detailed
            from .minoge_m02_ground import Ground,Layout
            from .minoge_m04_stage import BASELINE
            job=next(row for row in detailed(Ground(Layout(),BASELINE/"yabitsu"),track)
                     if row["name"]=="m05_south_wall")
            source=[dict(job,name="m06_south_wall")]
        cases=[("south_wall",[(150,680),(300,690),(450,700),(925,810),(1035,800)],"m03_g_east_old")]
    result, visibility = [], []
    for shot, pixels, expected in cases:
        camera_view=expected if north else "driver"
        job_name="m06_south_wall" if south else f"m05_{shot}_f_{camera_view}"
        job = next(j for j in source if j["name"] == job_name)
        pos,direct = np.array(job["position"]), np.array(job["aim"])
        right = np.cross(direct,[0,0,1])
        right /= np.linalg.norm(right)
        up=np.cross(right,direct)
        bounds = tuple(np.r_[pos[:2]-30,pos[:2]+30])
        pool=[]
        for file in model_files((track/"models_s1_up.ini").read_bytes()):
            with kn5_patch.open_flat(track/file) as flat:
                for node in flat.nodes.values():
                    if not node.sphere or not flat.data[node.end-1] or not circle_hits(node.sphere,bounds):
                        continue
                    vertices,faces=node.mesh(flat.data)
                    triangles=kn5_patch.world_vertices(vertices)[faces]
                    ids=np.flatnonzero(in_bbox(triangles[:,:,:2],bounds))
                    if len(ids):
                        pool.append((file,node.name,ids,triangles[ids]))
        for view in (() if north or south else ("driver","photo")):
            survey_job=next(j for j in source if j["name"] == f"m05_{shot}_f_{view}")
            visibility.append(survey_face_visibility(pool,survey_job,expected))
        for x,y in pixels:
            direction=direct+np.tan(np.radians(job["fov"]/2))*((x-750)*right+(500-y)*up)/750
            direction/=np.linalg.norm(direction)
            hits=[]
            for file,name,ids,tri in pool:
                distances=intersections(tri,pos,direction)
                k=distances.argmin()
                if distances[k] < 30:
                    hits.append({"model":file,"node":name,"face":int(ids[k]),"distance_m":float(distances[k]),
                                 "position_m":(pos+direction*distances[k]).tolist()})
            hits.sort(key=lambda row:row["distance_m"])
            if north:
                result.append({"view":f"m06_{shot}_f_{camera_view}","pixel":[x,y],"hits_within_30m":hits[:3]})
                continue
            result.append({"view":job_name.replace("m05_", "m06_"),"pixel":[x,y],"expected_wall":expected,
                           "hits_within_30m":hits[:3],"first_surface_is_surveyed_wall":bool(hits and expected in hits[0]["node"])})
    return result,visibility
