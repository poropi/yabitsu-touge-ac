"""保存したK06とK05の範囲、車道、発進地点、配置、走行データを比較する。"""
from collections import Counter
from hashlib import sha256

import numpy as np
import shapely
from shapely.geometry import Polygon

from scripts.kitahara_k02_audit import local_dummies
from scripts.kitahara_k02_build import PROTECTED, protect_driving
from scripts.kitahara_k04_audit import build_ground_audit, k04_scope, traffic_boxes
from scripts.kitahara_k05_audit import full_inventory
from scripts.kitahara_k06_build import SOURCE, TARGET
from yabitsu import kn5_patch
from yabitsu.kitahara_k02_scene import FORMAL, MODEL, START, WORK, Surfaces
from yabitsu.kitahara_k04_layout import Place
from yabitsu.kitahara_k05_placement import Placement
from yabitsu.kominoge_stage import checksums, write_json
from yabitsu.s1_roadside import model_files, read_json


def driving_regions(layout, boxes):
    regions = {}
    for name, (shape, low, high) in boxes.items():
        coords = np.asarray(shape.exterior.coords)[:4]
        center = coords.mean(0)
        forward = coords[0] - coords[3]
        forward *= 2. / np.linalg.norm(forward)
        sideways = coords[0] - coords[1]
        sideways *= 2. / np.linalg.norm(sideways)
        square = Polygon(center + np.array([forward+sideways, forward-sideways, -forward-sideways, -forward+sideways]))
        regions[f"{name}・車体範囲"] = shape, low, high
        regions[f"{name}・中心から2m"] = square, low, high
        regions[f"{name}・車体範囲の外2m"] = shape.buffer(2, join_style="mitre"), low, high
    z = layout.z(layout.at(29826))[0]
    regions["29,821〜29,831 mの車道・前後2m"] = layout.ribbon(29819,29833,-3.29,3.29), z-.40, z+2.5
    return regions


def material_signatures(flat):
    textures = {name: sha256(flat.data[a:b]).digest() for name, (a,b) in flat.texture_ranges.items()}
    return [(sha256(flat.data[a:b]).digest(), textures.get(diffuse), textures.get(normal))
            for (a,b), diffuse, normal in zip(flat.material_ranges, flat.diffuse_textures, flat.normal_textures, strict=True)]


def boundary(track, changed, layout):
    origin, normal = layout.road.frame(np.array([START]))
    forward = [normal[0,1], -normal[0,0]]
    area = layout.read_scope.buffer(.002)
    result = {}
    for filename in changed:
        old_faces, new_faces = Counter(), Counter()
        edited = []
        with kn5_patch.open_flat(SOURCE/filename) as old, kn5_patch.open_flat(track/filename) as new:
            skins = {flat: material_signatures(flat) for flat in (old, new)}
            invisible_walls = [n for n,node in old.nodes.items() if n.startswith("1WALL_") and not old.data[node.end-1]]
            assert all(n in new.nodes and old.raw(old.nodes[n]) == new.raw(new.nodes[n]) for n in invisible_walls)
            for name in sorted(old.nodes.keys() | new.nodes.keys()):
                a, b = old.nodes.get(name), new.nodes.get(name)
                if a and b and old.raw(a) == new.raw(b) and (not a.sphere or skins[old][a.material] == skins[new][b.material]):
                    continue
                edited.append(name)
                for flat, node, records in ((old, a, old_faces), (new, b, new_faces)):
                    if node is None or not node.sphere:
                        continue
                    v, f = node.mesh(flat.data)
                    xy = kn5_patch.world_vertices(v)[:, :2]
                    outside = ((xy-origin) @ forward < -.002) | ~shapely.intersects_xy(area, *xy.T)
                    for face in f[outside[f].any(1)]:
                        records[(skins[flat][node.material], v[face].tobytes())] += 1
        result[filename] = {"変更部品": edited, "不可視の壁のバイト一致": len(invisible_walls), "境界外の増加面": sum((new_faces-old_faces).values()),
                            "境界外の減少面": sum((old_faces-new_faces).values()), "境界と外の照合面": sum(old_faces.values())}
    return result


def road_surface(track, layout):
    old, new = Surfaces(SOURCE,layout), Surfaces(track,layout)
    st, lat = np.meshgrid(np.arange(29503.,29903.,.25), np.arange(-3.4,3.41,.15))
    xy = layout.at(st.ravel(), lat.ravel())
    z = new.road(xy)
    np.testing.assert_array_equal(z, old.road(xy))
    intervals, heights, edges = [], [], []
    with kn5_patch.open_flat(track/MODEL) as flat:
        for name, node in flat.nodes.items():
            if "green_" not in name or not name.startswith("LINES_"):
                continue
            v,f = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(v)[np.unique(f)]
            s, lateral = layout.coordinates(xyz[:,:2])
            intervals.append([float(s.min()),float(s.max())])
            heights.extend(xyz[:,2]-new.road_z(xyz[:,:2]))
            edges.extend(lateral)
    assert intervals and min(heights) > .013 and max(heights) < .020 and min(edges) > -3.15 and max(edges) < 0
    return {"路高一致の点": int(np.isfinite(z).sum()), "既存地形の路面上への突出": int((new.land(xy)>z+.012).sum()),
            "緑帯の高さm": [float(min(heights)), float(max(heights))], "横位置m": [float(min(edges)), float(max(edges))],
            "緑帯の区間m": sorted(intervals)}


def run(track=TARGET/"yabitsu"):
    layout = Place()
    boxes = traffic_boxes(layout, local_dummies(track,layout))
    build = read_json(track.parent/"k06_build_audit.json")
    previous = read_json(WORK/"k05_geometry_audit.json")
    objects = read_json(WORK/"build_k04.final/k04_build_audit.json")["objects"]
    inventory = full_inventory(track, Placement(track,layout), objects, driving_regions(layout,boxes))
    files = {}
    for listing in sorted(track.glob("models_*.ini")):
        raw = listing.read_bytes()
        assert raw == (SOURCE/listing.name).read_bytes()
        files[listing.name] = model_files(raw)
        assert all((track/name).is_file() for name in files[listing.name])
    assert len(files) == 12
    textures = {}
    for name in build["changed"]:
        textures[name] = {}
        for label, root in (("K05", SOURCE), ("K06", track)):
            with kn5_patch.open_flat(root/name) as flat:
                textures[name][label] = sum(end-start for start,end in flat.texture_ranges.values())
    checks = {
        "K06": inventory, "発進地点数": len(boxes), "範囲": boundary(track,build["changed"],layout),
        "K04追加モデルの開始境界": k04_scope(track, layout), "路面と計測": protect_driving(track, FORMAL, read_json(PROTECTED),layout),
        "車道の高さ": road_surface(track,layout), "追加地形のはみ出し": build_ground_audit(track,layout),
        "組み込み一覧": files, "モデル別の格納画像バイト数": textures, "完成品の一致": checksums(FORMAL)==read_json(PROTECTED),
        "K05接地記録": previous["旧配置を含む接地記録"], "K06植生・土留め": build["planting"],
        "K05からの発進位置重なりの変化": inventory["発進位置の重なり"] != previous["K05"]["発進位置の重なり"],
    }
    write_json(WORK/"k06_geometry_audit.json", checks)
    print({key: inventory[key] for key in ("車道の内側", "歩道なしで外側線から50cm未満", "発進位置の重なり")})
    print({n: (v["境界外の増加面"],v["境界外の減少面"]) for n,v in checks["範囲"].items()})
    assert checks["完成品の一致"] and not inventory["車道の内側"] and not inventory["歩道なしで外側線から50cm未満"]
    assert not checks["追加地形のはみ出し"]["covering_ground"] and not checks["車道の高さ"]["既存地形の路面上への突出"]
    assert not checks["K04追加モデルの開始境界"]["additions_before_limit"] and not checks["K05からの発進位置重なりの変化"]
    assert all(not (v["境界外の増加面"] or v["境界外の減少面"]) for v in checks["範囲"].values())


if __name__ == "__main__":
    run()
