"""急斜面ごとの面積・旧地形との比較・現地写真内の推定位置。"""
import csv
import json
import os
from pathlib import Path

import numpy as np
import shapely

from . import geo
from .kominoge_t04_placement import Height
from .minoge_m02_ground import REFERENCE, WORK


def source_cameras():
    old = json.loads((WORK / "build_m05.vniag15_/comparison_m05.json").read_text())
    cameras = [(Path(j["photo"]), np.array(j["position"]), np.array(j["aim"]), j["fov"])
               for j in old["camera_jobs"] if j["name"].endswith("_photo")]
    around = json.loads((REFERENCE / "around/work/m03_compare_cameras.json").read_text())
    metadata = json.loads((Path(__file__).resolve().parents[1]/"assets/landmarks/minoge_around/layout.json").read_text())
    for row in around:
        if "position" not in row:
            continue
        xy = geo.to_local(row["lat"],row["lon"])
        z = row["position"][2] + metadata["origin"]["elevation_m"]
        yaw,pitch = np.deg2rad([row["heading"],row["pitch_up_deg"]])
        forward = [np.cos(pitch)*np.sin(yaw),np.cos(pitch)*np.cos(yaw),np.sin(pitch)]
        half = np.tan(np.deg2rad(row["vertical_fov_deg"]/2))*row["width"]/row["height"]
        path = Path(__file__).resolve().parents[1] / row["file"]
        if path.is_file():
            cameras.append((path,np.r_[xy,z],np.array(forward),np.rad2deg(2*np.arctan(half))))
    return cameras


class PhotoViews:
    def __init__(self,cameras,opaque_triangles):
        self.cameras = cameras
        opaque_triangles = np.array(opaque_triangles,dtype=float)
        areas = np.linalg.norm(np.cross(opaque_triangles[:,1]-opaque_triangles[:,0],
                                        opaque_triangles[:,2]-opaque_triangles[:,0]),axis=1)
        self.tri = opaque_triangles[areas>1e-8]
        # Rectangles retain vertical walls with zero projection area.
        xy = self.tri[:,:,:2]
        lo,hi = xy.min(1),xy.max(1)
        self.tree = shapely.STRtree(shapely.box(lo[:,0],lo[:,1],hi[:,0],hi[:,1]))

    def blocked(self, origin, target):
        direction = target-origin
        segment = shapely.LineString([origin[:2],target[:2]])
        ids = self.tree.query(segment,predicate="intersects")
        tri = self.tri[ids]
        e1, e2 = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
        h = np.cross(direction,e2)
        det = (e1*h).sum(1)
        keep = abs(det)>1e-8
        if not keep.any():
            return False
        e1,e2,h,det,tri = e1[keep],e2[keep],h[keep],det[keep],tri[keep]
        s = origin-tri[:,0]
        u = (s*h).sum(1)/det
        q = np.cross(s,e1)
        v = (q*direction).sum(1)/det
        t = (e2*q).sum(1)/det
        return bool(np.any((u>=0)&(v>=0)&(u+v<=1)&(t>.001)&(t<1-.05/np.linalg.norm(direction))))

    def choose(self,target):
        matches = []
        for path,pos,direct,fov in self.cameras:
            right = np.cross(direct,[0,0,1])
            right /= np.linalg.norm(right)
            up = np.cross(right,direct)
            vector = target-pos
            forward = float(vector@direct)
            length = float(np.linalg.norm(vector))
            if forward<=0:
                continue
            half = np.tan(np.deg2rad(.5*fov))
            x,y = .5+float(vector@right)/(2*forward*half),.5-float(vector@up)*1.5/(2*forward*half)
            if 0<=x<=1 and 0<=y<=1:
                matches.append((length*(1+.40*abs(x-.5)),len(matches),path,pos,length,x,y))
        nearest = sorted(matches)[:12]
        for entry in nearest:
            _,_,path,pos,distance,x,y = entry
            if not self.blocked(pos,target):
                return path,distance,x,y,"画角内・試験地形と建物による遮蔽なし（実写の草木は未判定）"
        if nearest:
            _,_,path,pos,distance,x,y = nearest[0]
            return path,distance,x,y,"画角内・試験地形または建物で遮蔽（周辺の参考写真）"
        path,pos,_,_ = min(self.cameras,key=lambda r:np.linalg.norm(r[1]-target))
        return path,float(np.linalg.norm(pos-target)),None,None,"画角外（近くの参考写真）"


def fixed_edge_witness(poly,footprints,triangles,road,boundary,old_floor,bridge,obstacles,creek=None,now_floor=None):
    """一様勾配の必要条件を、変更不可の道路面または範囲外地盤上の2点で検査。"""
    candidates = np.unique(triangles[:,:,:2].reshape(-1,2),axis=0)
    near = shapely.points(candidates)
    on_road = (shapely.distance(near,footprints.boundary)<.001) & ~shapely.covers(bridge,near)
    on_limit = shapely.distance(near,boundary.boundary)<.001
    on_creek = np.zeros(len(candidates),dtype=bool)
    if creek is not None:
        on_creek = shapely.distance(near,creek.boundary)<.003
    ids = np.flatnonzero(on_road|on_limit|on_creek)
    if not len(ids):
        return None
    points = candidates[ids]
    road_z = road(points)
    # At a shared polygon edge the reference must be readable from the
    # unmodified road triangle, or from terrain on the other side of scope.
    outer_pt = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(
        shapely.points(points),boundary.buffer(.003).boundary),1))
    border_z = old_floor(outer_pt)
    heights = np.where(on_road[ids],road_z,np.where(on_limit[ids],border_z,np.nan))
    if on_creek.any():
        c = on_creek[ids] & ~on_road[ids] & ~on_limit[ids]
        inner = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(
            shapely.points(points[c]),creek.buffer(-.004)),1))
        original = old_floor(inner)
        saved = now_floor(inner)
        on_edge = old_floor(points[c])
        saved_edge = now_floor(points[c])
        meet = (np.isfinite(original)&np.isfinite(saved)&np.isfinite(on_edge)&np.isfinite(saved_edge)&
                (abs(original-saved)<=.001)&(abs(on_edge-saved_edge)<=.001))
        heights[np.flatnonzero(c)[meet]] = on_edge[meet]
    soil = Height(triangles)(points)
    valid = np.flatnonzero(np.isfinite(heights)&np.isfinite(soil)&(abs(soil-heights)<=.010))
    # A pair constitutes a proof only when its chord stays entirely in this
    # grass patch. A masonry face, pavement or a gap invalidates the witness.
    hit = poly.buffer(.00015)
    best = None
    for idx,i in enumerate(valid):
        j = valid[idx+1:]
        if not len(j):
            continue
        dist = np.linalg.norm(points[j]-points[i],axis=1)
        excess = abs(heights[j]-heights[i])-.5*dist
        for k in np.flatnonzero((dist>.10)&(excess>.025)):
            jj = j[k]
            if best and best[0]>=excess[k]:
                continue
            segment = shapely.LineString([points[i],points[jj]])
            if not hit.covers(segment) or footprints.contains(segment.interpolate(.5,normalized=True)) or segment.intersection(obstacles).length>.001:
                continue
            kind = ["車道・側溝" if on_road[ids[h]] else "変更範囲外の地盤" if on_limit[ids[h]] else "M02保全沢岸" for h in (i,jj)]
            best = (float(excess[k]), *kind, *np.r_[points[i],heights[i],points[jj],heights[jj]])
    return best


def record_components(stage, components, slopes, previous_grades, all_parcels, terrain, objects,masks,fixed,features):
    """各斜面の内側だけに重なる旧勾配区分を、2Dポリゴン断片の面積で計算する。"""
    polygons = shapely.polygons(slopes[:,:,:2])
    tree = shapely.STRtree(polygons)
    floor = Height(all_parcels)
    opaque = [terrain] + [o.triangles for o in objects.values()
                          if o.row.get("kind") not in {"tree","grass","hedge"} and o.key!="east_planting"]
    views = PhotoViews(source_cameras(), np.concatenate(opaque))
    observation_file = stage/"m06_slope_photo_observations.json"
    observed = json.loads(observation_file.read_text()) if observation_file.exists() else {}
    rows = []
    for i, poly in enumerate(components,1):
        center = poly.representative_point()
        xy = np.asarray(center.coords[0])
        z = floor(xy)[0]
        if not np.isfinite(z):
            nearest = tree.nearest(center)
            z = float(slopes[nearest,:,2].mean())
        path, distance,x,y,visibility = views.choose(np.r_[xy,z+.02])
        ids = tree.query(poly,predicate="intersects")
        overlap = shapely.area(shapely.intersection(polygons[ids],poly))
        old = previous_grades[ids]
        parts = {"元も急":float(overlap[old>.5].sum()),"新たに急":float(overlap[old<=.5].sum())}
        threshold = max(.000001, .001*poly.area)
        source = "旧来と新規が混在" if min(parts.values())>threshold else max(parts,key=parts.get)
        witness = fixed_edge_witness(poly,fixed[0],slopes[ids],fixed[1],fixed[2],fixed[3],fixed[6],fixed[7])
        proof = ("固定端点で1対2と両立不能" if witness else "現在の地形に残存。固定条件での両立不能は未証明")
        if not witness:
            witness = fixed_edge_witness(poly,fixed[0],slopes[ids],fixed[1],fixed[2],fixed[3],fixed[6],fixed[7],fixed[4],fixed[5])
            if witness:
                proof = "今回の沢岸保全を条件に1対2と両立不能（設計上の条件）"
        closest = sorted((shape.distance(center),name) for name,shape in features.items())[:2]
        witness_note = ""
        if witness:
            rise, first, second, x0,y0,z0,x1,y1,z1 = witness
            witness_note = (f"{first} ({x0:.4f}, {y0:.4f}, {z0:.4f})・"
                            f"{second} ({x1:.4f}, {y1:.4f}, {z1:.4f})、許容高低差を{rise:.4f} m超過")
        row = {"連番":i, "M05比較区分":source,"固定境界の判定":proof,
               "近い設計要素1":closest[0][1],"距離1_m":closest[0][0],"近い設計要素2":closest[1][1],"距離2_m":closest[1][0],
               "固定端点と不足幅":witness_note,"面積_m2":poly.area,"東_m":xy[0],"北_m":xy[1],
               "M05で1対2超_m2":float(overlap[old>.5].sum()),"M05で1対2以内_m2":float(overlap[old<=.5].sum()),
               "M05地表なし_m2":float(overlap[~np.isfinite(old)].sum()),
               "写真":os.path.relpath(path,stage),"写真との距離_m":distance,
               "写真内の推定横割合":x,"写真内の推定縦割合":y,"写真の扱い":visibility}
        photo_key = f'{row["東_m"]},{row["北_m"]},{row["写真"]},{row["写真内の推定横割合"]},{row["写真内の推定縦割合"]}'
        row["実写の投影位置を原寸で目視"] = observed.get(photo_key,"原寸目視未確認")
        left = poly
        for key, mask in masks.items():
            row[key+"_m2"] = left.intersection(mask).area
            left = left.difference(mask)
        row["それ以外_m2"] = left.area
        rows.append(row)
    if rows:
        with (stage/"m06_slope_regions.csv").open("w",encoding="utf-8",newline="") as output:
            writer=csv.DictWriter(output,list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows
