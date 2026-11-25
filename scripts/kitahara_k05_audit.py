"""保存したK05の形、配置、出力範囲をK04と比較する。"""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
import shapely
from shapely.geometry import Polygon

from scripts.kitahara_k02_audit import compare_surfaces, local_dummies
from scripts.kitahara_k02_build import PROTECTED, protect_driving
from scripts.kitahara_k04_audit import build_ground_audit, k04_scope, traffic_boxes
from scripts.kitahara_k05_build import K04, SOURCE, TARGET, anchor, points
from yabitsu import kn5_patch
from yabitsu.kitahara_k02_scene import FORMAL, MODEL, START, WORK, Surfaces
from yabitsu.kitahara_k04_layout import NEW_MODEL, Place
from yabitsu.kitahara_k05_placement import Placement, low_projections, signed_clearance
from yabitsu.kominoge_stage import checksums, circle_hits, write_json
from yabitsu.s1_roadside import model_files, read_json


def kind(name):
    if name.startswith("sign_wires"):
        return None
    if "lamp" in name or "approach_light" in name or name.endswith("_arm"):
        return "照明"
    if name.startswith(("sign_power", "sign_utility", "electric_")):
        return "電柱"
    if name.startswith("sign_signal"):
        return "信号柱"
    if name.startswith(("sign_", "kitahara_polesign_")) or name.endswith("warning_diamond"):
        return "標識"
    return None


def duplicate_candidates(locations):
    candidates = []
    for a,b in combinations(locations, 2):
        if a["種類"] != b["種類"]:
            continue
        distance = float(np.linalg.norm(np.asarray(a["平面位置"]) - b["平面位置"]))
        if distance <= 3.:
            candidates.append({"部品": [a["部品"],b["部品"]], "距離m": round(distance,3), "種類": a["種類"],
                               "位置": [a["位置"],b["位置"]]})
    return candidates


def read_sections(flat, names):
    for name in names:
        node = flat.nodes.get(name)
        if node is not None and node.sphere:
            v, f = node.mesh(flat.data)
            yield kn5_patch.world_vertices(v), f


def penetrations(placement, sections):
    return sum(placement.violations(v, f) for v, f in sections)


def in_boxes(sections, boxes):
    hits = []
    for name, (shape, low, high) in boxes.items():
        extent = np.array(shape.bounds).reshape(2,2)
        for v, f in sections:
            tri = v[f]
            lo, hi = tri.min(1), tri.max(1)
            local = np.all(lo[:, :2] < extent[1], axis=1) & np.all(hi[:, :2] > extent[0], axis=1)
            local &= (hi[:, 2] > low + .045) & (lo[:, 2] < high)
            if any(shape.intersects(q) for q in low_projections(tri[local], np.full(local.sum(), low),
                                                               low=.045, high=high-low)):
                hits.append(name)
                break
    return hits


def full_inventory(track, placement, objects, boxes):
    equipment, obstacles, dry, traffic = [], {}, {}, {}
    monitored = {}
    with kn5_patch.open_flat(track / NEW_MODEL) as flat:
        for ident, names in objects.items():
            sections = list(read_sections(flat, names))
            if not sections:
                continue
            xyz = points(flat, [n for n in names if n in flat.nodes])
            foot = anchor(xyz)
            hits = penetrations(placement, sections)
            traffic_hits = in_boxes(sections, boxes)
            clearance = None
            label = kind(ident)
            if label is not None:
                bases = xyz[xyz[:,2] < xyz[:,2].min()+.02]
                distances = signed_clearance(placement.carriageway, bases[:, :2])
                along, outward = placement.layout.coordinates(bases[:, :2])
                painted = (along >= 29705.) & (along <= 29883.) & (outward > 0.)
                # LINES_kitahara_001 has its left painted edge at +3.075 m
                # along the through-road, before the marked junction flare.
                distances[painted] = outward[painted] - 3.076
                clearance = float(distances.min())
                s,d = (p[0] for p in placement.layout.coordinates(foot[:2]))
                if (START <= s < 29901 and d > 0. and clearance < .5
                        and ident not in ("sign_park64", "sign_width_w")):
                    dry[ident] = round(clearance,3)
                equipment.append({"部品": ident, "位置": placement.at(foot[:2]), "平面位置": foot[:2].tolist(),
                                  "種類": label, "車道の縁までm": round(clearance,3)})
            if hits:
                obstacles[ident] = hits
            if traffic_hits:
                traffic[ident] = traffic_hits
            monitored[ident] = {"車道の内側の面": hits, "位置": placement.at(foot[:2]),
                                "車道の縁までm": clearance, "発進位置の重なり": traffic_hits}

        for name in flat.nodes:
            if name.startswith(("k04_low_growth_", "k05_undergrowth_")) and not name.endswith("_back"):
                sections = list(read_sections(flat, (name,)))
                hits = in_boxes(sections, boxes)
                if hits:
                    traffic[name] = hits

    # Prior painted equipment remains in the original K02 and K04 model lists.
    for file in ("yabitsu_s5.kn5", "yabitsu_mountain_dress.kn5", "yabitsu_kitahara.kn5", MODEL):
        with kn5_patch.open_flat(track / file) as flat:
            for name, node in flat.nodes.items():
                if not node.sphere or not circle_hits(node.sphere, placement.layout.read_scope.bounds):
                    continue
                if name.startswith("k02_plants_"):
                    if not name.endswith("_back"):
                        hits = in_boxes(list(read_sections(flat, (name,))), boxes)
                        if hits:
                            traffic[name] = hits
                    continue
                if not name.startswith(("r70_lm", "kitahara_obj_", "1WALL_kitahara_polesign", "kitahara_polesign_", "mt_poles_")):
                    continue
                xyz, f = next(read_sections(flat, (name,)))
                used = xyz[np.unique(f)]
                s, _ = placement.layout.coordinates(used[:, :2])
                if s.max() < START:
                    continue
                label = kind(name)
                if label is not None:
                    foot = anchor(used)
                    equipment.append({"部品": name, "位置": placement.at(foot[:2]), "平面位置": foot[:2].tolist(),
                                      "種類": label})
                stock = {"kitahara_obj_pole_grey":"標識の支柱",
                         "kitahara_obj_sign_warning":"標識", "kitahara_obj_sign_bus":"標識"}
                if name in stock:
                    # Group the two sides of inherited equipment into a
                    # single structure by their local footprint.
                    xy = used[:,:2]
                    nearby = np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2) < 1.25
                    number, group = connected_components(nearby,directed=False)
                    for index in range(number):
                        foot = anchor(used[group == index])
                        equipment.append({"部品": f"{name}（{index+1}）", "位置": placement.at(foot[:2]),
                                          "平面位置": foot[:2].tolist(), "種類": stock[name]})
                if name.startswith("mt_poles_"):
                    # All parts of these old poles share the same surveyed station.
                    centroid = xyz[f].mean(1)
                    along = placement.layout.coordinates(centroid[:, :2])[0]
                    clusters = np.unique(np.rint(along[along >= START] / 3) * 3)
                    for station in clusters:
                        idx = np.abs(along-station)<1.5
                        if idx.sum()<30:
                            continue
                        foot = anchor(xyz[np.unique(f[idx])])
                        equipment.append({"部品": f"{name}（{station:.0f} m付近）", "位置": placement.at(foot[:2]),
                                          "平面位置": foot[:2].tolist(), "種類": "電柱"})
                # The side road extends beyond the wall and the photographed
                # junction. Test legacy props only in the evaluated junction area.
                midpoint = xyz[f, :2].mean(1)
                region = placement.layout.north_wall.buffer(18.)
                in_zone = shapely.intersects_xy(region,*midpoint.T)
                region |= placement.layout.ribbon(START,29908,-9.,9.)
                in_zone |= shapely.intersects_xy(region,*midpoint.T)
                count = placement.violations(xyz, f[in_zone])
                if count:
                    obstacles[name] = count
                hits = in_boxes([(xyz, f)], boxes)
                if hits:
                    traffic[name] = hits
    return {"読み戻した組": monitored, "車道の内側": obstacles, "歩道なしで外側線から50cm未満": dry,
            "発進位置の重なり": traffic, "道路設備": equipment, "3m以内の同種候補": duplicate_candidates(equipment)}


def protected_geometry(track, changed, layout):
    origin, normal = layout.road.frame(np.array([START]))
    forward = [normal[0,1],-normal[0,0]]

    def before_limit(flat, node):
        if node is None:
            return Counter()
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        side = (xyz[:, :2]-origin[0]) @ forward < -.002
        return Counter(row.tobytes() for row in v[f[side[f].any(1)]])

    total, different = 0, []
    for filename, edited in changed.items():
        with kn5_patch.open_flat(SOURCE/filename) as old, kn5_patch.open_flat(track/filename) as new:
            for name in old.nodes.keys() | new.nodes.keys():
                if name not in edited:
                    assert old.raw(old.nodes[name]) == new.raw(new.nodes[name])
                    continue
                before = before_limit(old, old.nodes.get(name))
                after = before_limit(new, new.nodes.get(name))
                total += sum(before.values())
                if before != after:
                    different.append(f"{filename}/{name}")
    return {"範囲をまたぐか手前にある同一面": total, "範囲の手前で差分がある部品": different}


def track_surface(track, layout):
    base = compare_surfaces(SOURCE, layout)
    surface = Surfaces(track, layout)
    st, lat = np.meshgrid(np.arange(29503.,29903.,.25),np.arange(-3.4,3.41,.15))
    xy = layout.at(st.ravel(), lat.ravel())
    assert np.array_equal(surface.road(xy), Surfaces(SOURCE,layout).road(xy), equal_nan=True)
    with kn5_patch.open_flat(track/MODEL) as flat:
        names = [n for n in flat.nodes if n.startswith("LINES_k05_green_")]
        verts = np.concatenate([v[np.unique(f)] for v,f in read_sections(flat,names)])
    s,d = layout.coordinates(verts[:,:2])
    offset = verts[:,2] - surface.road_z(verts[:,:2])
    assert d.min() > -3.15 and d.max() < 0.
    assert offset.min() > .013 and offset.max() < .019
    base["green_span_m"] = [float(s.min()),float(s.max())]
    base["green_offset_m"] = [float(d.min()),float(d.max())]
    base["green_surfaces_above_road_m"] = [float(offset.min()),float(offset.max())]
    base["green_count"] = len(names)
    return base


def run(track, output):
    layout = Place()
    build = read_json(track.parent/"k05_build_audit.json")
    info = read_json(K04/"k04_build_audit.json")
    all_dummies = local_dummies(track,layout)
    boxes = traffic_boxes(layout,all_dummies)
    # Test the existing car envelopes and the requested two metres measured
    # from each published start/pit point. Also report the larger car-envelope
    # plus two metres margin, which can include a retaining wall off the road.
    regions = {}
    for name,(shape,low,high) in boxes.items():
        coords = np.asarray(shape.exterior.coords)[:4]
        center = coords.mean(0)
        forward = (coords[0]-coords[3])
        forward = 2.*forward/np.linalg.norm(forward)
        sideways = (coords[0]-coords[1])
        sideways = 2.*sideways/np.linalg.norm(sideways)
        square = Polygon(center+np.array([forward+sideways,forward-sideways,
                                          -forward-sideways,-forward+sideways]))
        regions[f"{name}・車体範囲"] = shape, low, high
        regions[f"{name}・中心から2m"] = square, low, high
        regions[f"{name}・車体範囲の外2m"] = shape.buffer(2,join_style="mitre"), low, high
    center_z = layout.z(layout.at(29826))[0]
    regions["29,821〜29,831 mの車道・前後2m"] = (layout.ribbon(29819,29833,-3.29,3.29),center_z-.40,center_z+2.5)
    before = full_inventory(SOURCE,Placement(SOURCE,layout),info["objects"],regions)
    after = full_inventory(track,Placement(track,layout),info["objects"],regions)
    for p in track.glob("models_*.ini"):
        assert p.read_bytes() == (SOURCE/p.name).read_bytes()
        assert all((track/name).is_file() for name in model_files(p.read_bytes()))
    result = {"K04":before,"K05":after,"発進地点数":len(boxes),
              "路面と計測": protect_driving(track, FORMAL, read_json(PROTECTED), layout),
              "車道の高さ": track_surface(track, layout),
              "路面の上への地面のはみ出し": build_ground_audit(track,layout),
              "範囲": protected_geometry(track, build["changed_nodes"], layout),
              "新規モデルの範囲": k04_scope(track,layout),
              "旧配置を含む接地記録": info["contacts"] | build["contacts"],
              "土台数": build["gap_fill_footings"], "組み込み一覧":build["layouts"],
              "完成品の一致":checksums(FORMAL)==read_json(PROTECTED)}
    write_json(output,result)
    for label in ("K04","K05"):
        print(label,{key:value for key,value in result[label].items() if key not in ("読み戻した組","道路設備")})
    print("範囲",result["範囲"])
    print("面を覆う地面",result["路面の上への地面のはみ出し"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track",type=Path,default=TARGET/"yabitsu")
    p.add_argument("--output",type=Path,default=WORK/"k05_geometry_audit.json")
    args = p.parse_args()
    run(args.track,args.output)
