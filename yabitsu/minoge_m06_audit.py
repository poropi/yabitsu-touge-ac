"""蓑毛試験版の書き出し済みKN5から、舗装・接地・配置と保護対象を検査する。"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import kn5_patch
from .acobjects import DUMMY_Z_OFFSET
from .kominoge_stage import circle_hits, in_bbox, write_json
from .kominoge_t04_placement import Height, parts_by_id
from .minoge_m02_ground import GUTTER, MAIN, ROAD, WORK, Layout
from .minoge_m02_stage import BLOCKS, MODEL
from .minoge_m04_placement import PLANT_CATEGORIES, STATUE, Placement, pit_shapes
from .minoge_m04_stage import ASSETS, BASELINE, scope_triangle_count
from .minoge_m05_driving import positions
from .s1_roadside import model_files

M05 = WORK / "build_m05.vniag15_"


def surface_stats(triangles):
    """各三角面の真勾配と、0.25 m格子の8方位における0.5 m間の高低差。"""
    triangles = np.asarray(triangles, dtype=float)
    e1, e2 = (triangles[:, i] - triangles[:, 0] for i in (1, 2))
    normals = np.cross(e1, e2)
    projected = abs(normals[:, 2])
    valid = projected > 1e-9
    grades = np.hypot(*normals[valid, :2].T) / projected[valid]
    floor = Height(triangles[valid])
    lo, hi = triangles.min((0, 1)), triangles.max((0, 1))
    x, y = np.meshgrid(*(np.arange(lo[i], hi[i]+.25, .25) for i in range(2)))
    points = np.c_[x.ravel(), y.ravel()]
    points = points[np.isfinite(floor(points))]
    centers = triangles[valid].mean(axis=1)
    points = np.concatenate([points, centers[:, :2]])
    z0 = floor(points)
    differences = []
    for angle in np.arange(8)*np.pi/4:
        z1 = floor(points + .5*np.array([np.cos(angle), np.sin(angle)]))
        differences.extend(abs(z1[np.isfinite(z1)] - z0[np.isfinite(z1)]))
    pts = triangles[valid].reshape(-1, 3)
    _, xy_id, counts = np.unique(pts[:, :2], axis=0, return_inverse=True, return_counts=True)
    lowest, highest = np.full(len(counts), np.inf), np.full(len(counts), -np.inf)
    np.minimum.at(lowest, xy_id, pts[:, 2])
    np.maximum.at(highest, xy_id, pts[:, 2])
    peak = int(grades.argmax())
    return {"worst_common_vertex_height_jump_m": float((highest-lowest).max()),
            "triangle_count": int(valid.sum()), "maximum_grade": float(grades[peak]),
            "steepest_triangle_xyz_m": triangles[valid][peak].tolist(),
            "area_above_ten_percent_m2": float(projected[valid][grades > .1].sum()/2),
            "sample_pairs_0p5m": len(differences), "maximum_difference_0p5m": float(max(differences))}


def terrain_kind(name):
    if "_seat_" in name:
        return None
    if ROAD.fullmatch(name):
        return "road"
    if GUTTER.fullmatch(name):
        return "gutter"
    if name.startswith(("1ROAD_m05_yard", "1ROAD_m06_yard")):
        return "yard"
    if name.startswith("1WALL_m06_m03_g_"):
        return "photo_wall"
    if name.startswith("1GRASS_m06_"):
        return "parcels"
    if name.startswith(("1GRASS_s1_terrain_", "1GRASS_track_mid_", "1ROAD_side_stub_",
                        "1GRASS_m02_", "1GRASS_m04_", "1GRASS_m05_", "1GRASS_m06_",
                        "1ROAD_m05_", "1ROAD_m06_")):
        return "terrain"
    return None


def read_surfaces(track, layout):
    surfaces, names = {}, []
    bounds = layout.scope.buffer(100.).bounds
    for file in (MAIN, MODEL):
        with kn5_patch.open_flat(track / file) as flat:
            for node in flat.nodes.values():
                kind = terrain_kind(node.name)
                if not kind or not node.sphere or not circle_hits(node.sphere, bounds):
                    continue
                v, f = node.mesh(flat.data)
                tri = kn5_patch.world_vertices(v)[f].astype(float)
                tri = tri[in_bbox(tri[:, :, :2], bounds)]
                if len(tri):
                    surfaces.setdefault(kind, []).append(tri)
                    names.append(node.name)
    return {key: np.concatenate(parts) for key, parts in surfaces.items()}, names


def driving(track, source, layout, floor, road):
    results = {}
    for ini in sorted(track.glob("models_*.ini")):
        name = ini.stem.removeprefix("models_")
        filename = f"{name}_objects.kn5"
        rows, changed_other = {}, []
        protected = {path: (source / path).read_bytes() == (track / path).read_bytes() for path in
                     (ini.name, f"{name}/ai/fast_lane.ai", f"{name}/data/cameras.ini")}
        with kn5_patch.open_flat(source / filename) as old, kn5_patch.open_flat(track / filename) as new:
            for key, (x, y, neg_z) in positions(new).items():
                before, after = old.raw(old.nodes[key]), new.raw(new.nodes[key])
                if not shapely.contains_xy(layout.scope, x, -neg_z):
                    if before != after:
                        changed_other.append(key)
                    continue
                xy = np.array([[x, -neg_z]])
                gate = key.startswith(("AC_OPEN", "AC_TIME"))
                if gate:
                    station, _ = layout.coordinates(xy)
                    z = road(layout.at(station))[0]
                else:
                    z = floor(xy)[0]
                rows[key] = {"horizontal_and_orientation_byte_equal": before[:-12] == after[:-12] and before[-8:] == after[-8:],
                             "node_m": y, "floor_m": float(z) if np.isfinite(z) else None,
                             "clearance_after_offset_m": float(y-z-DUMMY_Z_OFFSET) if np.isfinite(z) else None}
        results[name] = {"files_byte_equal": protected, "out_of_scope_changed": changed_other, "nodes": rows}
    return results


def foundation_table(stage, model_nodes):
    previous = M05 / "m05_foundations.csv"
    with previous.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 49
    seats = [name for name in model_nodes if "_seat_" in name]
    if seats:
        raise ValueError(f"追加の土台が残っています: {seats}")
    lines = ["|物・箇所|M04 (m)|M05 (m)|M06 (m)|実物写真|", "|---|---:|---:|---:|---|"]
    for row in rows:
        photo = Path(row["写真"])
        target = stage.parent.parent.parent / photo
        assert target.is_file(), target
        lines.append(f'|{row["物"]} `{row["部品"]}/{row["箇所"]}`|{row["旧土台_m"]}|{row["新土台_m"]}|0（撤去）|[{photo.stem}](../../../{photo.as_posix()})|')
    with (stage / "m06_foundations.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["部品", "箇所", "物", "M04土台_m", "M05土台_m", "M06土台_m", "写真", "扱い"]
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([row["部品"],row["箇所"],row["物"],row["旧土台_m"],row["新土台_m"],0,row["写真"],"追加の土台を撤去"])
    records = json.loads((stage / "m06_parcels.json").read_text())["walls"]
    around = json.loads((ASSETS / "minoge_around/layout.json").read_text())
    photos = {r["id"]: r.get("source_photos", []) for r in around["objects"]}
    lines.extend(["", "### 写真から復元した石垣・土留め", "",
                  "|物|最小〜最大の高さ (m)|実物写真|", "|---|---:|---|"])
    for row in records:
        key = row["id"]
        assert any(n.startswith(f"1WALL_m06_{key}") for n in model_nodes), key
        urls = []
        for name in photos[key]:
            for folder in ("around/sv", "sv", "facilities/sv"):
                target = Path(folder) / f"{name}.png"
                if (stage.parent.parent.parent / target).exists():
                    urls.append(f"[{name}](../../../{target.as_posix()})")
                    break
        assert urls, key
        lines.append(f'|{key}|{row["height_min_m"]:.2f}〜{row["height_max_m"]:.2f}|{" · ".join(urls)}|')
    (stage / "m06_foundations_table.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def source_placements(report):
    parts_dir = WORK / "_m04_parts"
    spec = json.loads((parts_dir / "parts.json").read_text())
    with np.load(parts_dir / "parts.npz") as data:
        meshes = parts_by_id(spec["parts"], data)
    metadata = {}
    for asset in ("minoge_around", "minoge_bus"):
        for row in json.loads((ASSETS / asset / "layout.json").read_text())["objects"]:
            metadata[row["id"]] = row
    result = {}
    for key, observed in report["placement"].items():
        row = metadata[key]
        row = {**row, "kind": PLANT_CATEGORIES.get(row.get("category"), row.get("kind"))}
        rotation = np.array(observed["rotation_matrix"])
        local = np.asarray(spec["roots"][key]["enu"])
        vertices = np.concatenate([v[:, :3] for _, v, _ in meshes[key]])
        offset = observed["final_bounds_m"][0] - (vertices @ rotation.T).min(0)
        result[key] = Placement(key, row, meshes[key], local @ rotation.T + offset - observed["move_m"],
                                local, rotation, offset)
    return result


def outside_height_constraint(points, floor, boundary):
    outside = points if boundary is None else points[~shapely.covers(boundary, shapely.points(points[:, :2]))]
    if not len(outside):
        return None
    differences = floor(outside[:, :2]) - outside[:, 2]
    valid = np.isfinite(differences)
    outside = outside[valid]
    finite = differences[valid]
    lower = float(max(finite) - .10) if len(finite) else None
    upper = float(min(finite) + .05) if len(finite) else None
    return {"outside_points": len(valid), "finite_points": len(finite),
            "max_required_shift_point_xyz_m": outside[finite.argmax()].tolist() if len(finite) else None,
            "max_required_shift_ground_m": float(outside[finite.argmax(),2]+finite.max()) if len(finite) else None,
            "min_required_shift_point_xyz_m": outside[finite.argmin()].tolist() if len(finite) else None,
            "min_required_shift_ground_m": float(outside[finite.argmin(),2]+finite.min()) if len(finite) else None,
            "vertical_shift_lower_m": lower, "vertical_shift_upper_m": upper,
            "impossible_by_m": max(0., lower - upper) if len(finite) else None}


def stair_treads(steps, floor, track,markers):
    from .minoge_m06_contacts import connected_solids
    terrain = floor
    extra = []
    with kn5_patch.open_flat(track / MAIN) as flat:
        for n in flat.nodes.values():
            if n.name.startswith("scenery_road_") and n.sphere and circle_hits(n.sphere, steps.shape.bounds):
                v, f = n.mesh(flat.data)
                extra.append(kn5_patch.world_vertices(v)[f])
    if extra:
        scenic = Height(np.concatenate(extra))
        terrain = lambda xy: np.fmax(floor(xy), scenic(xy))
    own = Height(steps.triangles)
    bases = shapely.union_all([shapely.transform(poly,lambda xy:xy.astype("<f4").astype(float))
                               for poly,_ in markers.bases()])
    rows = []
    for part, v, f in steps.parts:
        for component in connected_solids(v[:, :3], f):
            points = steps.vertices(component)
            xy = points[points[:, 2] > points[:, 2].max()-.025, :2]
            if len(xy) < 3:
                continue
            poly = shapely.multipoints(xy).convex_hull
            if poly.area < .001:
                continue
            poly = poly.buffer(-.015)
            outline = shapely.get_coordinates(poly.boundary.segmentize(.18))
            grid = shapely.get_coordinates(shapely.points(outline*.52+np.array(poly.centroid.coords[0])*.48))
            samples = np.r_[outline, grid, np.array(poly.centroid.coords)]
            surface = own(samples)
            actual = terrain(samples)
            d = actual - surface
            finite = np.isfinite(d)
            exposed = finite & ~shapely.covers(bases,shapely.points(samples))
            rows.append({"kind": "踏面" if poly.area>.50 else "縁石",
                         "samples_under_marker_base":int((finite & ~exposed).sum()),
                         "max_earth_above_exposed_top_m":max(0.,float(np.max(d[exposed]))) if exposed.any() else None, "samples": len(samples),
                         "visible_face_samples_without_terrain": int((~finite).sum()),
                         "center_xy": list(poly.centroid.coords[0]),
                         "max_earth_above_top_m": max(0.,float(np.max(d[finite]))) if finite.any() else None})
    return rows


def terrain_above(triangles, level):
    result = []
    for tri in triangles:
        inside = tri[:, 2] >= level
        if inside.all():
            result.append(shapely.Polygon(tri[:, :2]))
        elif inside.any():
            vertices = []
            for a,b in zip(tri,np.roll(tri,-1,axis=0)):
                if a[2] >= level:
                    vertices.append(a[:2])
                if (a[2] >= level) != (b[2] >= level):
                    fraction = (level-a[2])/(b[2]-a[2])
                    vertices.append(a[:2]+fraction*(b[:2]-a[:2]))
            if len(vertices)>=3:
                result.append(shapely.Polygon(vertices))
    return shapely.union_all([g for g in result if g.area>1e-10])


def house_floor_points(obj, floor_polygons, polygons_tree,actual_triangles,boundary):
    rows, outer_rows = [], []
    missing_area = floating_area = buried_area = 0.
    for poly, z in obj.bases():
        poly = shapely.transform(poly,lambda xy:xy.astype("<f4").astype(float))
        z = float(np.float32(z))
        nearby = polygons_tree.query(poly, predicate="intersects")
        triangles = actual_triangles[nearby]
        floating_area += poly.difference(terrain_above(triangles,z-.05)).area
        buried_area += poly.intersection(terrain_above(triangles,z+.10)).area
        intersection = shapely.intersection(poly, floor_polygons[nearby])
        missing_area += poly.difference(shapely.union_all(intersection)).area
        coordinates = shapely.get_coordinates(intersection)
        if len(coordinates):
            rows.append(np.c_[coordinates, np.full(len(coordinates), z)])
        outside = poly.difference(boundary)
        if outside.area > 1e-8:
            coords = shapely.get_coordinates(shapely.intersection(outside, floor_polygons[nearby]))
            if len(coords):
                outer_rows.append(np.c_[coords, np.full(len(coords), z)])
    def unique(points):
        return np.unique(np.vstack(points),axis=0) if points else np.empty((0,3))
    return unique(rows), (missing_area,floating_area,buried_area), unique(outer_rows)


def contact_audit(stage, floor, road, layout, actual_triangles,gutter_triangles, *, report_path=None, support_file=None):
    tag = "m05" if stage == M05 else "m06"
    report = json.loads((report_path or stage / f"verification_{tag}.json").read_text())
    objects = source_placements(report)
    reference = json.loads((M05 / "verification_m05.json").read_text())["placement"]
    with kn5_patch.open_flat(stage / "yabitsu" / MODEL) as flat:
        verts = []
        for name, node in flat.nodes.items():
            if re.fullmatch(r"(1WALL_)?m04_approved_\d+", name):
                v, f = node.mesh(flat.data)
                verts.append(kn5_patch.world_vertices(v)[np.unique(f)])
        tree = cKDTree(np.concatenate(verts))
    platform = Height(objects["east_terrace"].triangles)
    steps = Height(objects["dainichi_steps"].triangles)
    support_file = support_file or stage / "m06_support_points.npz"
    if support_file.exists():
        with np.load(support_file) as data:
            assert set(data.files) == set(objects)
            sites = {key: data[key] for key in data}
    else:
        sites = {key: obj.sites() for key, obj in objects.items()}
    rows, constraints = [], {}
    gutter_region = shapely.union_all(shapely.polygons(gutter_triangles[:,:,:2]))
    floor_polygons = shapely.polygons(actual_triangles[:, :, :2])
    tree_polygons = shapely.STRtree(floor_polygons)
    for key, obj in objects.items():
        row = report["placement"][key]
        # These are points of the saved object. Using source doubles on
        # an exact mesh seam can select the opposite side at 0.03 mm.
        points = np.asarray(sites[key],dtype="<f4").astype(float)
        original_gutter = shapely.covers(gutter_region,shapely.points(points[:,:2]))
        gutter_count = int(original_gutter.sum())
        gutter_area = 0.
        uncovered = float_area = bury_area = 0.
        outside_points = None
        if obj.row.get("category") == "建物・付属棟" or obj.row.get("source_group") == "houses":
            gutter_area = sum(poly.intersection(gutter_region).area for poly,_ in obj.bases())
            extra, (uncovered,float_area,bury_area), outside_points = house_floor_points(
                obj, floor_polygons, tree_polygons,actual_triangles,layout.scope)
            points = np.unique(np.vstack([points, extra]), axis=0)
        z = floor(points[:, :2])
        kind = "地表"
        if key in STATUE:
            z = np.fmax(z, platform(points[:, :2]))
            kind = "像の自然石の石垣・地表"
        elif key == "dainichi_markers":
            z = np.fmax(z, steps(points[:, :2]))
            kind = "石段の縁石と地表"
        elif key.startswith("bridge_"):
            z = road(points[:, :2])
            kind = "橋面"
        ds = points[:, 2] - z
        finite = ds[np.isfinite(ds)]
        before = np.asarray(reference[key]["move_m"])
        used = np.concatenate([obj.vertices(v[np.unique(f)]) for _, v, f in obj.parts])
        nearest, _ = tree.query(used)
        constraint = (outside_height_constraint(points, floor, layout.scope) if outside_points is None
                      else outside_height_constraint(outside_points, floor, None))
        if constraint is not None:
            constraints[key] = constraint
        photos = obj.row.get("source_photos") or obj.row.get("photos", [])
        if isinstance(photos, str):
            photos = photos.split("・")
        photo = photos[0] if photos else ""
        evidence = []
        for folder in ("around/sv", "sv", "facilities/sv"):
            candidate = ASSETS.parents[1] / "export/compare/minoge_bus" / folder / f"{photo}.png"
            if candidate.exists():
                evidence = [str(candidate.relative_to(ASSETS.parents[1]))]
                break
        if not evidence and photo:
            source_file = ASSETS.parents[1]/photo
            if source_file.is_file():
                evidence.append(photo)
        rows.append({"id": key, "name": row["name"], "contact_reference": kind,
                     "support_points": len(points), "fixed_gutter_original_support_count":gutter_count,"fixed_gutter_house_overlap_m2":gutter_area,
                     "house_uncovered_floor_area_m2":uncovered,
                     "house_float_over_tolerance_m2":float_area,"house_embed_over_tolerance_m2":bury_area,
                     "missing_floor": int(len(points)-len(finite)),
                     "maximum_float_m": max(0., float(finite.max())) if len(finite) else None,
                     "maximum_embedding_m": max(0., float(-finite.min())) if len(finite) else None,
                     "up_axis_z": obj.rotation[2, 2], "horizontal_shift_vs_m05_m": float(np.linalg.norm(np.asarray(row["move_m"])[:2]-before[:2])),
                     "source_to_kn5_max_vertex_error_m": float(nearest.max()), "reference_photo": evidence[0] if evidence else photo})
    return rows, constraints, stair_treads(objects["dainichi_steps"], floor, stage / "yabitsu",objects["dainichi_markers"])


def creek_preservation(stage, terrain, objects):
    from shapely.geometry import LineString, Point
    layout = Layout()
    channel = LineString(layout.features["water_G202"])
    center = channel.project(Point(*layout.at(112.23)[0]))
    line = LineString([channel.interpolate(s) for s in np.linspace(center-31,center+30,70)])
    area = line.buffer(9.1).intersection(layout.scope)
    exempt = [o.shape.buffer(3.) for o in objects.values() if o.key!="kanachu_bus" and
              not o.key.startswith("bridge_") and o.row.get("kind")!="tree"]
    for key, distance in (("yard",2.),("road",0.),("gutter",0.)):
        shape = shapely.union_all(shapely.polygons(terrain[key][:,:,:2]),grid_size=.0001)
        exempt.append(shape.buffer(distance))
    with kn5_patch.open_flat(stage/"yabitsu"/MODEL) as flat:
        for key,node in flat.nodes.items():
            if key.startswith("1ROAD_m06_") and "_yard" not in key:
                v,f = node.mesh(flat.data)
                shape = shapely.union_all(shapely.polygons(kn5_patch.world_vertices(v)[f,:2]),grid_size=.0001)
                exempt.append(shape.buffer(1.))
    area = area.difference(shapely.union_all(exempt))
    lo,hi = np.array(area.bounds).reshape(2,2)
    gx,gy = np.meshgrid(*(np.arange(lo[i],hi[i],.4) for i in range(2)))
    xy = np.c_[gx.ravel(),gy.ravel()]
    xy = xy[shapely.contains_xy(area.buffer(-.02),*xy.T)]
    source = read_surfaces(BASELINE/"yabitsu",layout)[0]
    before_floor,after_floor = [Height(np.concatenate(list(t.values()))) for t in (source,terrain)]
    old,new = before_floor(xy), after_floor(xy)
    valid = np.isfinite(old)&np.isfinite(new)
    d = abs(old[valid]-new[valid])
    return {"eligible_plan_area_m2":area.area,"grid_spacing_m":.4,"sample_count":len(xy),
            "both_floor_present":int(valid.sum()),"changed_floor_existence":int((np.isfinite(old)!=np.isfinite(new)).sum()),
            "maximum_abs_delta_vs_m02_m":float(d.max()) if len(d) else None,
            "over_one_mm":int((d>.001).sum())},area,before_floor,after_floor


def steep_ground_regions(stage, tri, normals, grades, wall_triangles):
    mask = grades > .5
    if not mask.any():
        return {"connected_components":0, "classified_plan_area_m2":{}, "largest_exposed_components":[]}
    region = shapely.union_all(shapely.polygons(tri[mask, :, :2]), grid_size=.0001)
    # Same XY and triangle plane on M05. A pre-existing steep bank is still
    # reported above, and separately from new steep banks.
    previous = read_surfaces(M05 / "yabitsu", Layout())[0]
    t0 = np.concatenate(list(previous.values()))
    n0 = np.cross(t0[:, 1]-t0[:, 0], t0[:, 2]-t0[:, 0])
    keep = abs(n0[:, 2]) > 1e-9
    t0, n0 = t0[keep], n0[keep]
    centers = tri[mask].mean(axis=1)
    i, j = shapely.STRtree(shapely.polygons(t0[:, :, :2])).query(shapely.points(centers[:, :2]), predicate="intersects")
    z0 = t0[j, 0, 2] - ((centers[i, :2]-t0[j, 0, :2])*n0[j, :2]).sum(axis=1)/n0[j, 2]
    order = np.lexsort((-z0,i))
    ids = order[np.unique(i[order], return_index=True)[1]]
    old_grade = np.full(len(centers), np.nan)
    old_grade[i[ids]] = np.linalg.norm(n0[j[ids], :2], axis=1)/np.abs(n0[j[ids], 2])
    plan_area = abs(normals[mask, 2])/2
    previous_area = {"既に1対2超":float(plan_area[old_grade>.5].sum()),
                     "M05で1対2以内":float(plan_area[old_grade<=.5].sum()),
                     "M05地表なし":float(plan_area[~np.isfinite(old_grade)].sum())}
    polygons = sorted((p for p in shapely.get_parts(region) if p.geom_type == "Polygon"),
                      key=lambda p: p.area, reverse=True)
    meta = json.loads((stage / "verification_m06.json").read_text())
    objects = source_placements(meta)
    house = shapely.union_all([poly for o in objects.values()
                                  if o.row.get("category") == "建物・付属棟" or o.row.get("source_group") == "houses"
                                  for poly, z in o.bases()])
    masonry = shapely.union_all(shapely.polygons(wall_triangles[:, :, :2])) if len(wall_triangles) else shapely.GeometryCollection()
    stair = objects["dainichi_steps"].shape
    terrace = objects["east_terrace"].shape
    masks = {"家の底面内":house, "石段・像台の内部":stair.union(terrace),
             "写真から復元した石垣の0.5m以内":masonry.buffer(.5)}
    remaining = region
    areas = {}
    for name, region_mask in masks.items():
        areas[name] = remaining.intersection(region_mask).area
        remaining = remaining.difference(region_mask)
    areas["それ以外"] = remaining.area
    structures = {k:o.shape for k,o in objects.items() if o.row.get("kind") not in {"grass","tree","hedge"}}
    exposed = sorted((p for p in shapely.get_parts(remaining) if p.geom_type == "Polygon" and p.area>0),
                     key=lambda p:p.area,reverse=True)
    from .minoge_m06_slopes import record_components
    rocky = read_surfaces(stage / "yabitsu", Layout())[0]
    creek_check,creek_area,m02_floor,now_floor = creek_preservation(stage,rocky,objects)
    protected = np.concatenate([rocky["road"],rocky["gutter"]])
    bridge_deck = shapely.union_all([objects[key].shape for key in ("bridge_ne","bridge_sw")]).convex_hull.buffer(.5)
    physical_obstacles = shapely.union_all([house,stair,terrace,masonry,bridge_deck])
    fixed = (shapely.union_all(shapely.polygons(protected[:,:,:2])),Height(protected),Layout().scope,
             m02_floor,creek_area,now_floor,bridge_deck,physical_obstacles)
    features = {"固定した車道・側溝":fixed[0].boundary,"M02の高さを保つ沢岸":creek_area,
                "折り返し場の舗装縁":shapely.union_all(shapely.polygons(rocky["yard"][:,:,:2])).boundary,
                "地形変更範囲の端":Layout().scope.boundary,"仁王門の石段":stair,"像の自然石の台":terrace}
    for key,o in objects.items():
        if o.row.get("source_group") == "houses" or o.row.get("category") == "建物・付属棟":
            shapes = [shape for shape,_ in o.bases()]
            if shapes:
                features[f'承認済み家敷地 {key}'] = shapely.union_all(shapes)
    with kn5_patch.open_flat(stage/"yabitsu"/MODEL) as flat:
        for name,node in flat.nodes.items():
            if name.startswith("1WALL_m06_m03_g_") or name.startswith(("1ROAD_m06_east","1ROAD_m06_south")):
                v,f=node.mesh(flat.data)
                key = ("写真の石垣 "+name.removeprefix("1WALL_m06_") if name.startswith("1WALL") else
                       "枝道・出入口の舗装 "+name.removeprefix("1ROAD_m06_"))
                features[key] = shapely.union_all(shapely.polygons(kn5_patch.world_vertices(v)[f,:2]))
    rows = record_components(stage, polygons, tri[mask], old_grade, tri, np.concatenate(list(rocky.values())), objects,masks,fixed,features)
    biggest = []
    for poly in exposed[:10]:
        c = poly.representative_point()
        key = min(structures,key=lambda k:structures[k].distance(c))
        biggest.append({"area_m2":poly.area,"xy":c.coords[0],"nearby_object":key,
                        "distance_to_object_m":structures[key].distance(c)})
    from shapely.geometry import LineString
    creek = LineString(Layout().features["water_G202"])
    water_area = {str(dist):region.intersection(creek.buffer(dist)).area for dist in (3,5,8,10,15)}
    return {"preserved_m02_creek":creek_check,"all_regions_with_photos":len(rows),"exposed_components":len(exposed),"river_centerline_buffers_m2":water_area,"comparison_by_centroid_m2":previous_area,"connected_components":len(polygons),"classified_plan_area_m2":areas,"largest_exposed_components":biggest}


def publish_contacts(stage, observed):
    """保存KN5の実測を正とし、制作時の配置・衝突・上向き軸なども同じ表に残す。"""
    source = stage / "m06_contact_layout.csv"
    if not source.is_file():
        # Older drafts predate the explicit separation of build and readback.
        return
    by_id = {r["id"]:r for r in observed}
    with source.open(newline="",encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    if len(records)!=153 or len(by_id)!=153 or set(by_id)!={r["id"] for r in records}:
        raise ValueError("配置表と保存KN5の153組を一対一に照合できません")
    joined = []
    for original in records:
        row = dict(original)
        obs = by_id[row["id"]]
        for key in ("maximum_float_m","maximum_embedding_m","contact_points","missing_ground"):
            row["layout_"+key] = row[key]
        row.update(obs)
        row["contact_points"] = obs["support_points"]
        row["missing_ground"] = obs["missing_floor"]
        joined.append(row)
    target = stage / "m06_contact.csv"
    temporary = stage / "m06_contact.csv.tmp"
    with temporary.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,joined[0].keys())
        writer.writeheader()
        writer.writerows(joined)
    temporary.replace(target)


def diagnosis_table(stage, contacts, constraints):
    import os
    lines = ["# 範囲外の地盤と接地条件が両立しない建物", "",
             "今回の地形変更範囲からはみ出す承認済みの建物底面と、試験KN5の地形三角形を平面上で交差させ、交差点と底面頂点の標高を読み戻した。座標の単位は m、順にローカル東・北・標高。", "",
             "下表の高さ移動量は試験版を0 mとし、上が正。地表高から底面高を引いた差を各点で求めた。最大の差から0.10 mを引いた値が埋まりを守る下限、最小の差に0.05 mを足した値が浮きを守る上限となる。下限が上限を超える敷地には、すべての点を満たす高さがない。", "",
             "|建物と実物写真|範囲外の照合点|埋まり側（東、北、底面、地表）|浮き側（東、北、底面、地表）|移動量の下限〜上限|不足幅|",
             "|---|---:|---|---|---|---:|"]
    by_key = {r["id"]:r for r in contacts}
    for key, r in constraints.items():
        if not r["impossible_by_m"]:
            continue
        def point(label):
            xyz = r[label+"_point_xyz_m"]
            return "、".join(f"{v:.3f}" for v in [*xyz,r[label+"_ground_m"]])
        obj = by_key[key]
        photo = ASSETS.parents[1] / obj["reference_photo"]
        label = f'[{obj["name"]}](<{os.path.relpath(photo,stage)}>)'
        lines.append(f'|{label} `{key}`|{r["finite_points"]}|{point("max_required_shift")}|{point("min_required_shift")}|'
                     f'{r["vertical_shift_lower_m"]:+.3f} 〜 {r["vertical_shift_upper_m"]:+.3f}|{r["impossible_by_m"]:.3f}|')
    lines.extend(["", "座標と数値の全精度は [地表の読戻し](m06_surface_audit.json) の outside_height_constraints に収録した。"])
    (stage/"m06_boundary_houses.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    failures = [r for r in contacts if r["missing_floor"] or r["house_uncovered_floor_area_m2"]>.001 or
                (r["maximum_float_m"] or 0.)>.05 or (r["maximum_embedding_m"] or 0.)>.10]
    lines = ["# 接地検査で基準を超えた物", "", "承認された部品の支持点と、保存したKN5の実際の地面・石垣・橋面を比較した。値は m。", "",
             "|物・実物写真|浮き|埋まり|地表欠測点|判定の根拠|", "|---|---:|---:|---:|---|"]
    for r in failures:
        key = r["id"]
        photo = ASSETS.parents[1]/r["reference_photo"]
        if key in constraints and constraints[key]["impossible_by_m"]:
            why = "[変更範囲外の地盤との両立不能](m06_boundary_houses.md)"
        elif key == "dainichi_steps":
            why = "石段は同じ高さに底があり、階段状の土に入り込む承認形状。踏面と縁石の遮蔽量は地表監査に別記。"
        elif key == "m03_H21":
            why = f'承認済み建物の基礎が固定された車道脇の側溝に水平投影で{r["fixed_gutter_house_overlap_m2"]:.4f} m²重なる。建物全体を下げると写真にある敷地の段差が失われるため、M03の敷地高を優先。'
        elif key in {"m03_g_west_plaster","m03_g_parking_pipe"}:
            why = f'承認された塀または石積み上の柵の支持点のうち{r["fixed_gutter_original_support_count"]}点が、水平位置を固定した側溝の範囲に入る。写真に写る塀・石積み上の高さを優先。'
        elif key == "dainichi_markers":
            why = "承認された石碑の基部が階段の縁石と一部重なる。階段表面と土の両方を比較した。"
        elif key == "east_terrace":
            why = "承認された自然石の擁壁の底を地盤と比較。裏込めに当たる点を含む。"
        elif r["missing_floor"]:
            why = "支持点直下の地表三角形が欠ける。"
        else:
            why = "底面全域で承認形状と地面の標高差が許容値を超える。" if r["house_uncovered_floor_area_m2"] or key.startswith(("m03_H","m03_g8","m03_g9")) else "支持点の標高が実際の支持面から許容値を超える。"
        def measure(v):
            return "欠測" if v is None else f"{v:.3f}"
        lines.append(f'|[{r["name"]}](<{os.path.relpath(photo,stage)}>) `{key}`|{measure(r["maximum_float_m"])}|'
                     f'{measure(r["maximum_embedding_m"])}|{r["missing_floor"]}|{why}|')
    (stage/"m06_contact_exceptions.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def slope_diagnosis(stage, result, contacts):
    import os
    slopes = result["parcel_grades"]
    pictures = {r["id"]:r for r in contacts}
    lines = ["# 石垣と建物の外にある急な草斜面", "",
             "草地の三角形の水平投影面積で集計した。地面の傾きが1:2を超えた箇所から、建物底面内、石段・像台の内部、写真に基づく石垣から0.5 m以内を順に差し引いた。残った連続箇所のうち大きい10か所を示す。写真は最寄りの建物・部品の現地写真で、写真に写らない斜面の傾きは確定できない。", "",
             "|近くの物と元写真|連続する急斜面の面積 (m²)|斜面内の座標（東、北 m）|物までの距離 (m)|",
             "|---|---:|---|---:|"]
    for row in slopes["largest_exposed_components"]:
        obj = pictures[row["nearby_object"]]
        photo = ASSETS.parents[1]/obj["reference_photo"]
        lines.append(f'|[{obj["name"]}](<{os.path.relpath(photo,stage)}>)|{row["area_m2"]:.2f}|'
                     f'{row["xy"][0]:.2f}、{row["xy"][1]:.2f}|{row["distance_to_object_m"]:.2f}|')
    if "river_centerline_buffers_m2" in slopes:
        buffer = slopes["river_centerline_buffers_m2"]
        lines.extend(["",f'石垣付近等を差し引く前の急斜面のうち、金目川の中心線から5 m以内に{buffer["5"]:.1f} m²、10 m以内に{buffer["10"]:.1f} m²がある。'])
    regions = stage/"m06_slope_regions.csv"
    if regions.exists():
        with regions.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        lines.extend(["","## 全連結箇所の写真とM05比較","",
                      "全連結箇所には家の底面内・石段や石垣の周囲も含む。CSVに区画ごとの内訳を載せた。旧来・新規の区分は面積の0.1%以上（かつ0.000001 m²超）を集計した。両立不能という判定は固定された車道・側溝または変更範囲外の地形上の2点を草地内の直線で結び、高低差が距離の半分を0.025 m以上上回るときだけ付けた。別に、M02の高さを保つ設計を選んだ沢岸の縁でも同じ検査を行った。沢岸側の端点はM02と保存KN5の標高が1 mm以内で一致することを判定した。草地側の実際の端点が固定面と1 cm以内で、線が建物・石垣・階段を通らない場合に限った。橋の下の地面は橋面の高さに固定されないため、橋の投影範囲は除いた。こちらを使う証明は今回の沢岸保全を条件とする。どちらの証明も得られない区画は、この形で未解消と記した。距離は区画内代表点から実際の設計要素までの水平距離であり、近いだけで原因や変更不能と断定しない。各区画内の代表点を実写のカメラへ投影した。写真は近い画角内の撮影点を優先した。遮蔽は試験版の地形・建物で判定し、樹木・葉は除いた。撮影位置と目線の高さの誤差があり、実写で草斜面そのものが見えることを保証しない。画角外・遮蔽の写真は周辺の参考資料。M05の面積は各M06面の中心に重なるM05面の勾配で分類し、区画内の投影面積で集計した。", "",
                      "[座標・面積・投影位置の全精度CSV](m06_slope_regions.csv)", "",
                      "|区画|面積 (m²)|東・北 (m)|M05急斜面 / 緩斜面 (m²)|近い設計要素（距離 m）|由来・固定境界|実写|投影と遮蔽|写真の投影位置を目視|","|---:|---:|---|---:|---|---|---|---|---|"])
        for r in rows:
            path = r["写真"]
            lines.append(f'|{r["連番"]}|{float(r["面積_m2"]):.5f}|{float(r["東_m"]):.2f}、{float(r["北_m"]):.2f}|'
                         f'{float(r["M05で1対2超_m2"]):.4f} / {float(r["M05で1対2以内_m2"]):.4f}|'
                         f'{r["近い設計要素1"]} {float(r["距離1_m"]):.2f}、{r["近い設計要素2"]} {float(r["距離2_m"]):.2f}|{r["M05比較区分"]}。{r["固定境界の判定"]}|[{Path(path).stem}](<{path}>)|{r["写真の扱い"]}|{r["実写の投影位置を原寸で目視"]}|')
    (stage/"m06_slope_diagnosis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def audit(stage):
    track = stage / "yabitsu"
    layout = Layout()
    source = M05 / "yabitsu"
    triangles, names = read_surfaces(track, layout)
    yard = Height(triangles["yard"])
    actual_triangles = np.concatenate(list(triangles.values()))
    floor = Height(actual_triangles)
    road = Height(triangles["road"])
    bridge = Height(np.concatenate([triangles["road"], triangles["gutter"]]))
    stations = np.arange(67., 104., .20)
    offsets = layout.width(stations, 1) + .6
    edge = layout.at(stations, offsets-.021)
    gutter_height = Height(triangles["gutter"])(edge)
    yard_height = yard(layout.at(stations, offsets + .04))
    matched = np.isfinite(gutter_height) & np.isfinite(yard_height)
    margin = abs(gutter_height[matched] - yard_height[matched])
    corners = []
    for index, shape in enumerate(pit_shapes(layout), 1):
        xy = shapely.get_coordinates(shape.exterior)[:-1]
        z = yard(xy)
        corners.append({"pit": index, "corner_elevations_m": z.tolist(),
                        "corner_elevation_span_m": float(np.ptp(z)) if np.isfinite(z).all() else None})
    result = {"yard": surface_stats(triangles["yard"]), "pit_corners": corners,
              "ground_nodes": names, "driving": driving(track, source, layout, floor, road)}
    result["yard_to_gutter"] = {"sampled": len(stations), "valid": int(matched.sum()),
                               "maximum_abs_m": float(margin.max()) if len(margin) else None}
    if "parcels" in triangles:
        t = triangles["parcels"]
        normals = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
        valid = abs(normals[:, 2]) > 1e-9
        n = normals[valid]
        grades = np.hypot(*n[:, :2].T)/abs(n[:, 2])
        steep = grades > .5
        result["parcel_grades"] = {"total_triangles": len(t), "over_1_to_2_triangles": int(steep.sum()),
                                   "over_1_to_2_plan_area_m2": float(abs(n[steep, 2]).sum()/2),
                                   "maximum": float(grades.max()), "maximum_triangle": t[valid][grades.argmax()].tolist()}
        result["parcel_grades"].update(steep_ground_regions(stage,t[valid],n,grades,triangles.get("photo_wall",[])))
    with kn5_patch.open_flat(track / MODEL) as flat:
        result["foundation_nodes"] = [name for name in flat.nodes if "_seat_" in name]
        result["south_barrier_hidden"] = not bool(flat.data[flat.nodes["1WALL_m05_south_access_limit"].end-1])
        result["access_surfaces_saved"] = {key: [name for name in flat.nodes if name.startswith(("1ROAD_m05_"+key,"1ROAD_m06_"+key))]
                                           for key in ("east_apron","south_gravel")}
        if stage != M05:
            foundation_table(stage, flat.nodes)
    with kn5_patch.open_flat(track / MAIN) as a, kn5_patch.open_flat(source / MAIN) as b:
        result["existing_access_barriers"] = {}
        for key in BLOCKS.values():
            name = f"1WALL_side_block_{key}"
            n = a.nodes[name]
            result["existing_access_barriers"][name] = {"hidden": not bool(a.data[n.end-1]),
                                                        "unchanged": a.raw(n) == b.raw(b.nodes[name])}
    protected = {}
    for file in (MAIN, MODEL):
        with kn5_patch.open_flat(source / file) as a, kn5_patch.open_flat(track / file) as b:
            selected = [name for name in a.nodes if name.startswith(("LINES_", "1ROAD_", "AC_"))
                        and name not in {"1ROAD_side_stub_020","1ROAD_side_stub_044"}
                        and not name.startswith(("1ROAD_m05_yard", "1ROAD_m05_east_apron", "1ROAD_m05_south_gravel"))]
            protected[file] = {"count": len(selected), "changed": [n for n in selected if n not in b.nodes or a.raw(a.nodes[n]) != b.raw(b.nodes[n])]}
    result["protected_road_nodes"] = protected
    models = sorted({m for ini in track.glob("models_*.ini") for m in model_files(ini.read_bytes())})
    result["scope_triangles"] = scope_triangle_count(track, models, layout.scope)
    contacts, constraints, stairs = contact_audit(stage, floor, bridge, layout, actual_triangles,triangles["gutter"])
    result["stair_tread_visibility"] = stairs
    result["outside_height_constraints"] = constraints
    result["rigid_mesh_max_vertex_error_m"] = max(r["source_to_kn5_max_vertex_error_m"] for r in contacts)
    result["failed_contacts"] = [r for r in contacts if r["missing_floor"] or r["house_uncovered_floor_area_m2"] > .001 or
                                 (r["maximum_float_m"] or 0.) > .05 or (r["maximum_embedding_m"] or 0.) > .10]
    result["checks"] = {
        "contact_all_153": len(contacts) == 153 and not result["failed_contacts"],
        "all_nonbus_upright": all(r["up_axis_z"] >= .999 for r in contacts if r["id"] != "kanachu_bus"),
        "preserved_xy": all(r["horizontal_shift_vs_m05_m"] <= .0002 for r in contacts),
        "approved_geometry_present": result["rigid_mesh_max_vertex_error_m"] < .0002,
        "no_added_footings": not result["foundation_nodes"],
        "triangle_budget": result["scope_triangles"] <= 370666,
        "yard_grade": result["yard"]["maximum_grade"] <= .10,
        "yard_steps": max(result["yard"]["maximum_difference_0p5m"],result["yard"]["worst_common_vertex_height_jump_m"]) <= .08,
        "pit_corners": len(corners) == 4 and all(r["corner_elevation_span_m"] is not None and r["corner_elevation_span_m"] <= .35 for r in corners),
        "protected_road": all(not r["changed"] for r in protected.values()),
        "layout_markers": len(result["driving"]) == 12 and all(
            all(r["files_byte_equal"].values()) and not r["out_of_scope_changed"] and
            all(n["horizontal_and_orientation_byte_equal"] and n["clearance_after_offset_m"] is not None and
                abs(n["clearance_after_offset_m"]) <= .0031 for n in r["nodes"].values())
            for r in result["driving"].values()),
        "access": result["south_barrier_hidden"] and all(result["access_surfaces_saved"].values()) and all(
            b["hidden"] and b["unchanged"] for b in result["existing_access_barriers"].values()),
    }
    if stage != M05:
        from .minoge_m06_wall_audit import wall_probes
        result["roadside_wall_rays"],result["roadside_wall_visibility"] = wall_probes(track)
        result["northern_wall_hole_rays"],_ = wall_probes(track,north=True)
        result["southern_wall_rays"],_ = wall_probes(track,south=True)
    if "parcel_grades" in result:
        areas = result["parcel_grades"]["classified_plan_area_m2"]
        result["checks"]["exposed_grass_slopes"] = areas.get("それ以外", 0.) < .001
    result["checks"]["stair_treads_exposed"] = all((r["max_earth_above_exposed_top_m"] or 0.) <= .003 for r in stairs)
    if stage != M05:
        publish_contacts(stage,contacts)
        diagnosis_table(stage,contacts,constraints)
        if "parcel_grades" in result:
            slope_diagnosis(stage,result,contacts)
        with (stage / "m06_contact_readback.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, contacts[0])
            writer.writeheader()
            writer.writerows(contacts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-pass", action="store_true", help="数値条件に未達があれば終了コード1")
    args = parser.parse_args()
    result = audit(args.stage.resolve())
    write_json(args.output or args.stage / "m06_surface_audit.json", result)
    if args.require_pass and not all(result["checks"].values()):
        raise SystemExit("未達 " + "、".join(key for key, value in result["checks"].items() if not value))
