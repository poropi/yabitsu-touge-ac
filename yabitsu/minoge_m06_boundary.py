"""M05とM06の実KN5について、対象範囲外の面の追加・削除を両方向に調べる。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import shapely

from . import buildings, kn5_patch
from .kominoge_stage import NIGHT, write_json
from .kominoge_surround import SOURCE_BUILDINGS, _face_signature, _house_signatures
from .kominoge_t04_remove import old_parts
from .minoge_m02_ground import FORMAL
from .minoge_m02_stage import TREES
from .minoge_m04_remove import manual_houses
from .minoge_m06_audit import ASSETS, BASELINE, MAIN, MODEL, M05, Height, Layout, circle_hits, read_surfaces, source_placements


def difference(a, b):
    """両側にある重複した面を含め、32ビットの頂点レコードをそのまま比較。"""
    if not a or not b:
        return sum(len(x) for x in a), sum(len(x) for x in b)
    left, ca = np.unique(np.concatenate(a), return_counts=True)
    right, cb = np.unique(np.concatenate(b), return_counts=True)
    _, ia, ib = np.intersect1d(left, right, return_indices=True, assume_unique=True)
    overlap = np.minimum(ca[ia], cb[ib]).sum()
    return int(ca.sum()-overlap), int(cb.sum()-overlap)


def outside_faces(flat, nodes, layout, north, whole):
    by_material = defaultdict(list)
    corners = defaultdict(list)
    for name in nodes:
        node = flat.nodes[name]
        if not node.sphere:
            continue
        area = layout.scope
        if name.startswith(("m04_grass", "hk_m04_copse_", "hk_m04_screen", "tree", "hk_m02_")):
            area = area.union(north)
        if "_approved_" in name or name.endswith("_windows") or "window" in name:
            area = area.union(whole)
        area = area.buffer(.002)
        v, f = node.mesh(flat.data)
        if not len(f):
            continue
        inside_bbox = circle_hits(node.sphere, area.bounds)
        if inside_bbox:
            points = kn5_patch.world_vertices(v)[:, :2]
            in_area = shapely.covers(area, shapely.points(points))
            maybe = np.flatnonzero(~in_area[f].any(1))
            if len(maybe):
                xy = points[f[maybe]]
                maybe = maybe[~shapely.intersects(area, shapely.polygons(xy))]
            mixed = in_area[f].any(1) & ~in_area[f].all(1)
            outside_vertices = v[np.unique(f[mixed][~in_area[f[mixed]]])]
        else:
            maybe = np.arange(len(f))
            outside_vertices = []
        material = flat.materials[node.material]
        group = (material, name.startswith(("1ROAD_", "1WALL_", "1GRASS_")), bool(flat.data[node.end-1]))
        if len(maybe):
            signature = np.ascontiguousarray(v[f[maybe]]).reshape(-1, 33).view("V132").ravel()
            by_material[group].append(signature)
        if len(outside_vertices):
            corners[group].append(np.ascontiguousarray(outside_vertices).view("V44").ravel())
    return by_material, corners


def missing_vertices(flat, candidates, group):
    remaining = np.asarray(candidates)
    for node in flat.nodes.values():
        if not len(remaining):
            break
        if not node.sphere or flat.materials[node.material] != group[0]:
            continue
        v, f = node.mesh(flat.data)
        records = np.ascontiguousarray(v[np.unique(f)]).view("V44").ravel()
        remaining = remaining[~np.isin(remaining, records)]
    return remaining


def read_boundaries(stage, layout):
    baseline_report = json.loads((M05 / "verification_m05.json").read_text())
    placements = source_placements(baseline_report)
    north = layout.ribbon(217., 285., -31., 31.)
    house_keys = set(json.loads((ASSETS.parents[1] / "data/manual/minoge_m05_layout.json").read_text())["boundary_houses"])
    whole = shapely.union_all([placements[key].shape.buffer(.05) for key in house_keys])
    results = {}
    for filename in (MAIN, MODEL, NIGHT, TREES, "yabitsu_s4.kn5"):
        with kn5_patch.open_flat(M05 / "yabitsu" / filename) as a, kn5_patch.open_flat(stage / "yabitsu" / filename) as b:
            common = set(a.nodes) & set(b.nodes)
            identical = {n for n in common if a.raw(a.nodes[n]) == b.raw(b.nodes[n])}
            old, old_corners = outside_faces(a, set(a.nodes)-identical, layout, north, whole)
            new, new_corners = outside_faces(b, set(b.nodes)-identical, layout, north, whole)
            diff = {}
            for key in old.keys() | new.keys():
                removed, added = difference(old[key], new[key])
                if removed or added:
                    diff[str(key)] = {"removed": removed, "added": added}
            corner_diff = {}
            for key in old_corners.keys() | new_corners.keys():
                before = np.unique(np.concatenate(old_corners[key])) if old_corners[key] else np.empty(0, 'V44')
                after = np.unique(np.concatenate(new_corners[key])) if new_corners[key] else np.empty(0, 'V44')
                removed_records = missing_vertices(b, np.setdiff1d(before, after), key)
                added_records = missing_vertices(a, np.setdiff1d(after, before), key)
                removed, added = len(removed_records), len(added_records)
                if removed or added:
                    corner_diff[str(key)] = {"removed": removed, "added": added,
                                             "removed_xyz_m": kn5_patch.world_vertices(removed_records.view("<f4").reshape(-1,11)).tolist(),
                                             "added_xyz_m": kn5_patch.world_vertices(added_records.view("<f4").reshape(-1,11)).tolist()}
            results[filename] = {"identical_nodes": len(identical), "outside_faces": diff,
                                 "boundary_outside_vertices": corner_diff,
                                 "outside_faces_checked": sum(len(values) for group in old.values() for values in group)}
    return results


def terrain_join(stage, layout):
    """外側と内側の地形を境界から6mmずつ離れた位置で読み、元の局所勾配分を引く。"""
    ring = layout.scope.exterior
    step = .05
    chain = np.arange(0.,ring.length,step)
    def sample(distance):
        return shapely.get_coordinates(shapely.line_interpolate_point(ring,np.mod(distance,ring.length)))
    xy = sample(chain)
    tangent = sample(chain+.01)-sample(chain-.01)
    tangent /= np.linalg.norm(tangent,axis=1)[:,None]
    inward = np.c_[-tangent[:,1],tangent[:,0]]*(1 if ring.is_ccw else -1)
    inside,outside = xy+.006*inward,xy-.006*inward
    current = read_surfaces(stage/"yabitsu",layout)[0]
    old = read_surfaces(BASELINE/"yabitsu",layout)[0]
    floor = Height(np.concatenate([v for k,v in current.items() if k!="photo_wall"]))
    all_surfaces = Height(np.concatenate(list(current.values())))
    base = Height(np.concatenate(list(old.values())))
    local_before = base(inside)-base(outside)
    error = floor(inside)-floor(outside)-local_before
    raw = all_surfaces(inside)-all_surfaces(outside)-local_before
    active = np.isfinite(Height(current["parcels"])(inside)) & np.isfinite(error)
    all_floor = np.isfinite(error)
    changed = np.flatnonzero(all_floor & (abs(error)>.08))
    runs = np.split(changed,np.flatnonzero(np.diff(changed)>1)+1)
    regions=[]
    for r in runs:
        if not len(r):
            continue
        i = r[abs(error[r]).argmax()]
        regions.append({"length_m":len(r)*step,"peak_signed_jump_m":float(error[i]),
                        "peak_xy":xy[i].tolist(),"start_xy":xy[r[0]].tolist(),"end_xy":xy[r[-1]].tolist()})
    return {"spacing_m":step,"cross_boundary_distance_m":.012,"parcel_points_checked":int(active.sum()),
            "all_surface_points_checked":int(all_floor.sum()),
            "max_delta_including_photo_wall_tips_m":float(np.nanmax(abs(raw))),
            "max_abs_jump_m":float(abs(error[all_floor]).max()) if all_floor.any() else None,
            "stretches_over_0p08m":regions}


def house_boundary_rays(stage):
    """南端の家の旧空色7画素で、保存KN5の地面が実際に見える距離を計る。"""
    from .minoge_m06_wall_audit import intersections
    record = stage/"comparison_m06.json"
    if not record.exists():
        return []
    job = next(j for j in json.loads(record.read_text())["camera_jobs"] if j["name"]=="m06_foot_m03_g901_m1479")
    pos = np.asarray(job["position"])
    aim = np.asarray(job["aim"])/np.linalg.norm(job["aim"])
    right=np.cross(aim,[0,0,1])
    right/=np.linalg.norm(right)
    up=np.cross(right,aim)
    tri = read_surfaces(stage/"yabitsu",Layout())[0]
    tri = {k:v for k,v in tri.items() if k!="photo_wall"}
    result=[]
    for x,y in ((560,552),(572,545),(540,570),(600,527),(570,518),(600,542),(548,547)):
        direction = aim+np.tan(np.radians(job["fov"]/2))*((x-750)*right+(500-y)*up)/750
        direction /= np.linalg.norm(direction)
        hits = [(float(intersections(v,pos,direction).min()),k) for k,v in tri.items()]
        d,kind = min(hits)
        result.append({"pixel":[x,y],"floor":kind if d<30. else None,"distance_m":d if d<30. else None,
                       "xyz_m":(pos+d*direction).tolist() if d<30. else None})
    return result


def branch_coverage(stage, layout):
    """枝道で更新したノードが旧枝道の内部だけに収まることを確認する。"""
    track = stage / "yabitsu"
    result = {}
    with kn5_patch.open_flat(M05 / "yabitsu" / MAIN) as old, kn5_patch.open_flat(track / MODEL) as new:
        for name, node_id in (("east_incline", "1ROAD_side_stub_020"), ("east_fork", "1ROAD_side_stub_044")):
            nv, nf = old.nodes[node_id].mesh(old.data)
            tri = kn5_patch.world_vertices(nv)[nf, :2]
            allowed = shapely.union_all(shapely.polygons(tri)).intersection(layout.scope)
            triangles = []
            for key, node in new.nodes.items():
                if key.startswith(f"1ROAD_m06_{name}"):
                    v, f = node.mesh(new.data)
                    triangles.append(kn5_patch.world_vertices(v)[f, :2])
            if not triangles:
                continue
            shape = shapely.union_all(shapely.polygons(np.concatenate(triangles)))
            result[name] = {"area_m2":shape.area, "exceeds_original_footprint_and_scope_m2":shape.difference(allowed.buffer(.0002)).area}
    return result


def white_houses(stage, layout):
    """既知の旧家屋の全体と一般建物の白系壁材を全幅の北+50 mまで調べる。"""
    spec = json.loads((M05 / "verification_m05.json").read_text())
    ids = set(spec["boundary_houses"])
    manual = manual_houses(layout)
    signatures = _house_signatures({**old_parts(ids), **{key: manual[key] for key in ids & manual.keys()}})
    area = layout.scope.union(layout.ribbon(235., 285., -85., 85.))
    matches, generic = {}, {}
    with kn5_patch.open_flat(stage / "yabitsu" / MAIN) as flat:
        for name, node in flat.nodes.items():
            if not node.sphere or not circle_hits(node.sphere, area.bounds):
                continue
            material = flat.materials[node.material]
            if material in signatures and ("s2_houses" in name or "_hk_" in name):
                v, f = node.mesh(flat.data)
                faces = _face_signature(v[f])
                for key, src in signatures[material]:
                    count = int(np.isin(faces, src).sum())
                    if count:
                        matches[key] = matches.get(key, 0)+count
            if name.startswith(("1WALL_bld_facade_", "bld_facade_", "bld_roofc_")):
                v, f = node.mesh(flat.data)
                xy = kn5_patch.world_vertices(v)[f, :2]
                hit = shapely.intersects(shapely.polygons(xy), area)
                if hit.any():
                    pts = xy[hit].reshape(-1, 2)
                    generic[name] = {"faces": int(hit.sum()), "bounds": [pts.min(0).tolist(), pts.max(0).tolist()]}
    temple = next(b for b in buildings.load(SOURCE_BUILDINGS) if b.id == "osm775820306")
    temple_source = buildings.building_meshes([temple], lambda x, y: np.zeros_like(x))
    temple_signatures = _house_signatures({temple.id:temple_source})
    temple_report = {}
    for file in (MAIN,"yabitsu_s4.kn5"):
        temple_report[file] = {}
        with kn5_patch.open_flat(M05 / "yabitsu" / file) as baseline, kn5_patch.open_flat(stage / "yabitsu" / file) as final:
            for key in ("1WALL_bld_concrete_trk_00","1WALL_bld_facade_siding_E6E1D8_w_trk_00",
                        "bld_facade_siding_E6E1D8_w_trk_00","bld_roofc_9A9A9A_trk_00"):
                if key not in baseline.nodes:
                    continue
                data = []
                for flat in (baseline,final):
                    node = flat.nodes.get(key)
                    if node is None:
                        data.append(0)
                        continue
                    v,f = node.mesh(flat.data)
                    sig = temple_signatures[flat.materials[node.material]][0][1]
                    data.append(int(np.isin(_face_signature(v[f]),sig).sum()))
                temple_report[file][key] = {"m05_source_faces":data[0],"remaining_faces":data[1]}
    return {"fudo_generic_building": temple_report, "known_removed_ids": sorted(ids), "remaining_source_faces": matches, "generic_facades_roofs": generic}


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def file_audit(stage):
    before = json.loads((M05 / "m05_reviewed_sources.json").read_text())
    dirty = [f"{asset}/{name}" for asset, files in before.items() for name, h in files.items()
             if digest(ASSETS / asset / name) != h]
    transfer = json.loads((stage / "transfer_m06.json").read_text())["files"]
    listed = {row["path"]: row for row in transfer}
    paths = {str(p.relative_to(FORMAL)) for p in FORMAL.rglob("*") if p.is_file()}
    track = stage / "yabitsu"
    trial = {str(p.relative_to(track)) for p in track.rglob("*") if p.is_file()}
    mismatch = []
    for name in sorted(paths | trial):
        old = digest(FORMAL/name) if name in paths else None
        new = digest(track/name) if name in trial else None
        if old != new:
            row = listed.get(name, {})
            if row.get("before_sha256") != old or row.get("after_sha256") != new:
                mismatch.append(name)
        elif name in listed:
            mismatch.append(name)
    return {"source_art_files": sum(len(it) for it in before.values()), "source_files_changed": dirty,
            "formal_file_count": len(paths), "trial_file_count": len(trial), "transfer_entries": len(listed),
            "transfer_errors": mismatch + sorted(set(listed)-paths-trial)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    stage = args.stage.resolve()
    layout = Layout()
    result = {"boundary": read_boundaries(stage, layout), "terrain_join":terrain_join(stage,layout),"g901_previous_hole_rays":house_boundary_rays(stage),"side_road_footprints":branch_coverage(stage,layout), "buildings": white_houses(stage, layout),
              "files": file_audit(stage)}
    write_json(stage / "m06_scope_audit.json", result)
