"""保存したコースから、路面・当たり・配置と組み込みの検査を読み戻す。"""
import argparse
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from scripts.kitahara_k02_audit import compare_surfaces, local_dummies, untouched_approach
from scripts.kitahara_k02_build import protect_driving, PROTECTED
from yabitsu import kn5_patch
from yabitsu.kitahara_k02_scene import FORMAL, MODEL, WORK, START
from yabitsu.kitahara_k04_ground import nodes
from yabitsu.kitahara_k04_layout import NEW_MODEL, TARGET, SOURCE, Place
from yabitsu.kominoge_stage import checksums, write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.s1_roadside import model_files, read_json


def traffic_boxes(layout, dummies):
    footprints = {}
    for data in dummies.values():
        for name, row in data["kitahara"].items():
            if not name.startswith(("AC_PIT_", "AC_START_")):
                continue
            pos = np.asarray(row["absolute_xyz"])
            _, n = layout.road.frame(np.array([row["station_m"]]))
            lateral = n[0] * 1.03
            forward = np.array([n[0,1],-n[0,0]]) * 2.38
            box = Polygon(pos[:2] + np.array([forward+lateral,forward-lateral,-forward-lateral,-forward+lateral]))
            footprints[name] = (box, pos[2]-.3, pos[2]+2.2)
    return footprints


def obstacle_boxes(track, boxes):
    hit = {key: [] for key in boxes}
    for file, pattern in ((NEW_MODEL, lambda n: n.startswith("1WALL_k04_")),
                          (MODEL, lambda n: n.startswith("k02_plants_") and not n.endswith("_back"))):
        for name, vertices, faces, _ in nodes(track/file, pattern):
            points = vertices[faces]
            for key, (shape, low, high) in boxes.items():
                min_z, max_z = points[:,:,2].min(1), points[:,:,2].max(1)
                extent = np.array(shape.bounds).reshape(2,2)
                touched = (min_z < high) & (max_z > low) & np.all(points[:,:,:2].min(1) < extent[1],axis=1)
                touched &= np.all(points[:,:,:2].max(1) > extent[0],axis=1)
                if touched.any() and shapely.intersects(shapely.polygons(points[touched,:,:2]),shape).any():
                    hit[key].append(name)
    return {"locations": len(boxes), "overlaps": {k:v for k,v in hit.items() if v}}


def build_ground_audit(track, layout):
    ground_parts = list(nodes(track/NEW_MODEL, lambda n: n.startswith("1GRASS_k04_")))
    tris = np.concatenate([v[f] for _,v,f,_ in ground_parts])
    mesh = Height(tris)
    st, lat = np.meshgrid(np.arange(29503.,29903.,.25),np.arange(-3.4,3.41,.15))
    xy = layout.at(st.ravel(),lat.ravel())
    ground_z = mesh(xy)
    from yabitsu.kitahara_k02_scene import Surfaces
    typical = Surfaces(track,layout).road(xy)
    delta = ground_z - typical
    # Only count a covering mesh if it is visibly above the driving surface.
    covered = delta > .012
    coordinates = layout.coordinates(xy[covered])[0]
    return {"tested_points": int(np.isfinite(typical).sum()), "covering_ground": int(covered.sum()),
            "station_m": coordinates.tolist(), "largest_height_over_road_m":
            float(delta[covered].max()) if covered.any() else 0.0}


def k04_scope(track, layout):
    origin, normal = layout.road.frame(np.array([START]))
    forward = [normal[0,1],-normal[0,0]]
    changed = {}
    smallest = np.inf
    for name, v, faces, _ in nodes(track/NEW_MODEL, lambda n: True):
        offset = float(((v[np.unique(faces),:2]-origin[0]) @ forward).min())
        smallest = min(smallest,offset)
        if offset < -.002:
            changed[name] = offset
    return {"first_plane_nearest_m": smallest, "additions_before_limit": changed}


def layout_files(track, audit):
    checked = []
    for path in sorted(track.glob("models_*.ini")):
        raw = path.read_bytes()
        assert raw.startswith((SOURCE/path.name).read_bytes())
        files = model_files(raw)
        assert files == audit["model_inis"][path.name] and files.count(NEW_MODEL) == 1
        assert all((track / f).is_file() for f in files)
        checked.append(path.name)
    assert len(checked) == 12
    return checked


def audit(track, output):
    track = Path(track)
    layout = Place()
    build = read_json(track.parent/"k04_build_audit.json")
    transfer = read_json(track.parent/"transfer_k04.json")
    dummies = local_dummies(track, layout)
    shape = compare_surfaces(track, layout)
    protected = read_json(PROTECTED)
    result = {
        "layout_inventories": layout_files(track,build),
        "driving": protect_driving(track,FORMAL,protected,layout),
        "track_surface": shape,
        "additional_ground": build_ground_audit(track,layout),
        "traffic_boxes": obstacle_boxes(track,traffic_boxes(layout,dummies)),
        "new_range": k04_scope(track,layout),
        "unaltered_approach": untouched_approach(track,layout,transfer),
        "formal_byte_equal": checksums(FORMAL) == protected,
        "old_houses_removed": build["source_edit"]["yabitsu_kitahara.kn5"]["houses"]["removed_triangles_by_id"],
    }
    write_json(output,result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", type=Path, default=TARGET/"yabitsu")
    p.add_argument("--output", type=Path, default=WORK/"k04_geometry_audit.json")
    args=p.parse_args()
    data = audit(args.track,args.output)
    for key in ("additional_ground","traffic_boxes","new_range","unaltered_approach"):
        print(key,data[key])
