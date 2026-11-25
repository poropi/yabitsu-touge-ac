"""Make an isolated M04 trial from the M02 trial and the two reviewed Blender assets."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
from PIL import Image
import shapely
from shapely.geometry import LineString

from . import config, kn5, kn5_patch, s1_roadside
from .kominoge_stage import NIGHT, checksums, circle_hits, clone_tree, patch, roots_inside, write_json
from .kominoge_t02b_stage import relocated_material
from .kominoge_t04_intersections import intersects
from .kominoge_t04_placement import Height, footprints, parts_by_id, read
from .kominoge_t04_stage import normal_pixels
from .kominoge_t04b_stage import combine
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, MAIN, REFERENCE, WORK, Layout
from .minoge_m02_scene import granular
from .minoge_m02_stage import GROUP, MODEL, TREES, dummy_report, filter_csp
from .minoge_m04_placement import STATUE, WALL_FENCE, fit_parts, grade, pit_shapes, read_ground, seats
from .minoge_m04_plants import crown_image, objects
from .minoge_m04_remove import main_edits, old_night, scoped_clips, source_houses
from .minoge_m04_utilities import mirror_edits, west_wall

BASELINE = WORK / "build_m02.9rv42r1j"
ASSETS = config.PROJECT_ROOT / "assets/landmarks"
VEGETATION = ("m02_tree_", "m02_grass_", "hk_m02_shrub_", "hk_m02_green_wall_")
COLLIDER_EXCLUSIONS = ("金網_", "net", "curtain", "glass", "のぼり", "葉", "foliage", "leaf_spray", "petal")
WALL_PREFIX = "1WALL_m02_"


def rigid_material(part, row):
    if not row.get("collision"):
        return False
    mat, name = part["material"].lower(), part["object"].lower()
    return not any(s in mat or s in name for s in COLLIDER_EXCLUSIONS)


def add_materials(manifest, source, spec, parts, *, wall_ids=()):
    def png_dds(filename, image, alpha=None):
        (manifest.root / filename).write_bytes(kn5.dds_bytes(image, alpha_ref=alpha))

    used = {part["material"] for obj in parts.values() for part, _, _ in obj.parts}
    # The two finishes come from the approved M03 comparison-only wall surfaces.
    samples = {part["material"] for part in spec["parts"] if part["id"] in
               {"m03_g_east_high", "m03_g_west_hedge", *wall_ids}}
    used |= samples
    names, verified = {}, {}
    for index, name in enumerate(sorted(used)):
        row = spec["materials"][name]
        key = names[name] = f"m04_material_{index:03}"
        rgba = np.array(row["color"])
        rgb = np.where(rgba < .0031308, 12.92 * rgba, 1.055 * rgba ** (1 / 2.4) - .055)
        cutoff = row["alpha_cutoff"]
        tex, normal = None, None
        if row["texture"]:
            tex = Path(row["texture"]).with_suffix(".dds").name
            with Image.open(source / row["texture"]) as im:
                png_dds(tex, im, cutoff)
                verified[tex] = sha256(im.convert("RGBA").tobytes()).hexdigest()
        elif row.get("procedural_color"):
            tex = f"{key}_grain.dds"
            png_dds(tex, granular(rgb * 255, seed=2081 + index))
        if row["detail"]:
            detail = row["detail"]
            normal = f"{key}_nm.dds"
            with Image.open(source / detail["texture"]) as im:
                png_dds(normal, im if detail["kind"] == "NORMAL_MAP" else normal_pixels(im, detail))
                if detail["kind"] == "NORMAL_MAP":
                    verified[normal] = sha256(im.convert("RGBA").tobytes()).hexdigest()
        manifest.add_material(key, texture=tex, color=rgb.tolist(), alpha=cutoff is not None,
                              two_sided=cutoff is not None, normal_texture=normal, alpha_ref=cutoff,
                              opacity=row["opacity"] if row["opacity"] < 1. else None)
    for key, color in (("bark", (.35, .30, .23)), ("grass", (.36, .47, .23))):
        manifest.add_material("m04_" + key, color=color, two_sided=key == "grass")
    png_dds("m04_crown.dds", crown_image(), .30)
    manifest.add_material("m04_crown", texture="m04_crown.dds", alpha=True, alpha_ref=.30, two_sided=True)
    return names, verified


def pack(manifest, parts, names, layout, *, boundary_houses=()):
    batches = defaultdict(list)
    counts = Counter()
    greenery = 0
    for key, obj in sorted(parts.items()):
        cell = tuple(np.floor(obj.origin[:2] / 42).astype(int))
        is_plant = obj.row.get("kind") in {"tree", "hedge", "grass"} or key == "east_planting"
        for part, v, f in obj.parts:
            if key not in boundary_houses and not shapely.covers(layout.scope.buffer(.001), shapely.points(obj.vertices(v)[:, :2])).all():
                raise ValueError(f"{key}: 配置がM02範囲の外に出ています")
            physical = rigid_material(part, obj.row)
            material = names[part["material"]]
            count = len(f) * (2 if manifest.materials[material]["two_sided"] else 1)
            greenery += count if is_plant else 0
            batches[(cell, material, physical, is_plant)].append(
                (key, np.c_[obj.vertices(v), v[:, 3:5], v[:, 5:8] @ obj.rotation.T], f))
            counts[key] += len(f)
    proof = {}
    for i, ((_, material, physical, plant), items) in enumerate(sorted(batches.items())):
        source = np.concatenate([v[f].reshape(-1, 8) for _, v, f in items])
        v, inverse = np.unique(source, axis=0, return_inverse=True)
        name = f"{'1WALL_' if physical else ''}m04_approved_{i:03}"
        joint = inverse.reshape(-1, 3)
        manifest.add_mesh(GROUP, name, v[:, :3], joint, v[:, 3:5], material,
                          normals=v[:, 5:8] @ kn5.C.T, cast_shadows=not plant,
                          lod_out=110. if plant else 0.)
        proof[name] = (source, {k for k, _, _ in items})
    return counts, proof, greenery


def wall_extension(layout, ground, fence, material):
    wall = layout.walls["east_high_south"]
    low = fence.sites()
    stations, _ = layout.coordinates(low[:, :2])
    end = max(stations)
    if abs((end - wall.b) - 8.77) > 1.3:
        raise ValueError(f"白柵と石積みの延長を照合できません: {end - wall.b:.3f} m")
    station = layout.samples(wall.b, end + .05, step=.32)
    foot = layout.at(station, wall.side * wall.offset)
    base = ground.z(foot) - .011
    crest = layout.at(station, wall.side * (wall.offset + wall.batter(np.full(len(station), wall.b))))
    z0 = ground.road_z(layout.edges([wall.b], wall.side))[0] - .065 + wall.height(wall.b)
    t = (station - station[0]) / (station[-1] - station[0])
    order = np.argsort(stations)
    # From the old crest to the bottom of the final fence post.
    cap = np.interp(station, stations[order], low[order, 2])
    cap[0] = z0
    cap[1:] = np.maximum(cap[1:], base[1:] + .18)
    crest[1:] += np.c_[np.interp(station[1:], stations[order], low[order, 0]),
                       np.interp(station[1:], stations[order], low[order, 1])] * t[1:, None] - crest[1:] * t[1:, None]
    upper = np.c_[crest, cap - .008]
    lower = np.c_[foot, base]
    f = np.c_[np.arange(len(station)-1)[:, None] + [0, 1], np.arange(len(station)-1)[:, None] + [1, 0] + len(station)]
    v = np.r_[lower, upper]
    uv = np.c_[np.tile((station - wall.a) / 3.2, 2), np.r_[np.zeros(len(station)), (cap - base) / 2.4]]
    return [("1WALL_m04_east_high_extension", v, f[:, ::-1], uv, material, True)], float(end-wall.b)


def add_window_mesh(manifest, placements):
    rng = np.random.default_rng(11042)
    parts = []
    for key, obj in sorted(placements.items()):
        if obj.row.get("source_group") != "houses":
            continue
        for part, v, faces in obj.parts:
            if not part["material"].endswith("_glass"):
                continue
            xyz = obj.vertices(v)
            for f in faces:
                q = xyz[f]
                if np.ptp(q[:, 2]) < .36 or rng.random() > .20:
                    continue
                normal = np.cross(q[1] - q[0], q[2] - q[0])
                norm = np.linalg.norm(normal)
                if norm < .015 or abs(normal[2] / norm) > .19:
                    continue
                parts.append(q.mean(0) + (q - q.mean(0)) * .91 + normal / norm * .013)
    xyz = np.concatenate(parts)
    image = Image.new("RGBA", (4, 4), (255, 255, 255, 0))
    (manifest.root / "m04_window.dds").write_bytes(kn5.dds_bytes(image))
    manifest.add_material("m04_window_temp", texture="m04_window.dds", alpha=True)
    manifest.add_mesh("windows", "env_window_m04", xyz, np.arange(len(xyz)).reshape(-1, 3),
                      np.tile([[0, 0], [1, 0], [1, 1]], (len(parts), 1)), "m04_window_temp", cast_shadows=False)
    return len(parts)


def kit_placeholder_edits(flat):
    removed = {}
    for node in flat.nodes.values():
        name = node.name
        if name.startswith(VEGETATION) or name.startswith(("m02_cone_", "hk_m02_cones_")):
            removed[name] = b""
        if name.startswith(("1WALL_hk_m02_statue_terrace_",)):
            removed[name] = b""
    return removed


def wall_triangles(flat):
    return {n.name: kn5_patch.world_vertices(n.mesh(flat.data)[0])[n.mesh(flat.data)[1]]
            for n in flat.nodes.values() if n.name.startswith(WALL_PREFIX) and not n.name.endswith("_back")}


def overlay_edits(flat, extra, cut, names, *, yard=False):
    terrain, edges, stats = scoped_clips(flat, [n for n in flat.nodes.values() if n.name.startswith(
        ("1GRASS_m02_verge", "1GRASS_m02_statue_base"))], cut)
    edits = {**terrain, **kit_placeholder_edits(flat)}
    if yard:
        edits.update({n: b"" for n in flat.nodes if n.startswith("1ROAD_m02_yard")})
    wall_material = {side: extra.materials.index(key) + len(flat.materials) for side, key in names.items()}
    for node in flat.nodes.values():
        if node.name.startswith(WALL_PREFIX):
            original = flat.materials[node.material]
            if original in wall_material:
                edits[node.name] = relocated_material(flat, node, wall_material[original] - node.material)
    return edits, edges, stats


def parking_report(layout, ground, parts, *, check_pit_heading=False):
    boxes = pit_shapes(layout)
    bus = parts["kanachu_bus"].shape
    obstructions = {k: obj.shape for k, obj in parts.items() if obj.row.get("collision") and k != "kanachu_bus"}
    terminal = shapely.union_all([p for n, p in obstructions.items() if n.startswith("terminal_")])
    occupied = shapely.union_all([bus, terminal])
    entrance_stations = np.arange(70., 103.1, .70)
    portals = layout.at(entrance_stations, 5.00)
    available = ground.yard.difference(occupied.buffer(1.19))
    result = []
    for i, (p, box) in enumerate(zip(layout.pits[:, :2], boxes, strict=True), start=1):
        paths = [LineString([p, q]) for q in portals]
        if check_pit_heading:
            direction = np.radians(38.4)
            forward = np.array([np.sin(direction), np.cos(direction)])
            paths = [LineString([p, p + 3 * forward, q]) for q in portals]
        connected = [line for line in paths if available.buffer(.018).covers(line)]
        clearance = min((box.distance(poly), key) for key, poly in obstructions.items())
        result.append({"pit": i, "bus_m": box.distance(bus), "facility_m": box.distance(terminal),
                       "nearest_object": clearance[1], "nearest_object_m": clearance[0],
                       "straight_passages": len(connected),
                       "widest_passage_clearance_m": max((line.distance(occupied) for line in connected), default=0.)})
    bus_mesh = parts["kanachu_bus"].triangles
    bus_hits = [k for k, poly in obstructions.items() if poly.intersects(bus)
                and intersects(bus_mesh, parts[k].triangles)]
    return {"pits": result, "bus_carriageway_m": bus.distance(ground.asphalt),
            "bus_facility_m": bus.distance(terminal), "bus_facility_collisions": bus_hits,
            "bus_yard_outside_m2": bus.difference(ground.yard).area}


def scope_triangle_count(track, model_names, scope):
    count = 0
    bounds = scope.bounds
    for filename in model_names:
        with kn5_patch.open_flat(track / filename) as flat:
            for node in flat.nodes.values():
                if not node.sphere or not circle_hits(node.sphere, bounds):
                    continue
                verts, faces = node.mesh(flat.data)
                xy = kn5_patch.world_vertices(verts)[:, :2][faces].mean(1)
                count += int(shapely.contains_xy(scope, *xy.T).sum())
    return count


def audit_objects(parts, notes, ground, patch_height, walls, support):
    report = {}
    platform = Height(parts["east_terrace"].triangles)
    for key, obj in sorted(parts.items()):
        xyz = obj.xyz
        shape = obj.shape
        feet = obj.sites()
        current = patch_height(feet[:, :2])
        if key in STATUE:
            rock = platform(feet[:, :2])
            current = np.fmax(current, rock)
        if key.startswith("bridge_"):
            current = (ground.verge if hasattr(ground,"m06_parcels") else ground.road_z)(feet[:, :2])
        if key in support:
            stone = support[key](feet[:, :2])
            current = np.fmax(current, stone)
        error = feet[:, 2] - current
        contact = error[np.isfinite(error)]
        road_hit = bool(obj.row.get("collision") and shape.intersection(ground.asphalt).area > .002
                        and intersects(obj.triangles, ground.road_triangles))
        wall_hits = [name for name, tri in walls.items() if obj.row.get("collision")
                     and shape.distance(footprints(tri)) < .014 and intersects(obj.triangles, tri)]
        report[key] = {"name": obj.row.get("name_ja", obj.row.get("name")), "placement": notes[key],
                       "move_m": (obj.anchor - obj.origin).tolist(),
                       "rotation_matrix": obj.rotation.tolist(),
                       "final_bounds_m": [xyz.min(0).tolist(), xyz.max(0).tolist()],
                       "plan_road_overlap_m2": shape.intersection(ground.asphalt).area,
                       "road_collision": road_hit, "wall_intersections": wall_hits,
                       "contact_points": len(feet), "missing_ground": int((~np.isfinite(error)).sum()),
                       "maximum_float_m": float(max(0., contact.max())) if len(contact) else None,
                       "maximum_embedding_m": float(max(0., -contact.min())) if len(contact) else None,
                       "collision": obj.row.get("collision", False)}
    return report


def build(source, stage, src_assets, formal, base_sha, formal_sha, *, revision=4):
    src = source / "yabitsu"
    out = stage / "yabitsu"
    clone_tree(src, out)
    layout = Layout()
    revised = revision >= 5
    parcels = revision == 6
    tag = f"m{revision:02}"
    if revised:
        from .minoge_m05_driving import update_driving
        from .minoge_m05_ground import entrances, footing_limit, gate_house, place_on_parcels, prepare_yard, south_barrier

        settings = read(config.DATA_MANUAL / "minoge_m05_layout.json")
        boundary_houses = set(settings["boundary_houses"])
        north_a, north_b = settings["north_vegetation_s2_m"]
        north = layout.ribbon(north_a, north_b, -31., 31.)
        layout.read_scope = layout.scope.union(north)
    else:
        boundary_houses, north = set(), None
    if parcels:
        from types import SimpleNamespace
        from .minoge_m06_gardens import green_fence_edits
        from .minoge_m06_temple import add_temple, remove_old
        from .minoge_m06_yard import prepare_yard
        from .minoge_m06_ground import parcel_grade
        from .minoge_m06_contacts import ParcelPlacement
        # Include the untouched ground beneath the six whole border buildings in readback.
        permitted = layout.read_scope
        layout.read_scope = permitted.buffer(65)
    ground = read_ground(layout, src)
    if parcels:
        layout.read_scope = permitted
    spec = read(src_assets / "parts.json")
    with np.load(src_assets / "parts.npz") as data:
        by_id = parts_by_id(spec["parts"], data)
    around = read(ASSETS / "minoge_around/layout.json")
    bus = read(ASSETS / "minoge_bus/layout.json")
    yard, yard_report, access = [], {}, None
    if revised:
        calibration = read(REFERENCE / "facilities/work/m01_calibration.json")
        yard, yard_report = prepare_yard(ground, by_id, bus, calibration, pit_shapes(layout))
        access = entrances(layout, ground, src / MAIN, settings)
    placements, skipped, notes = fit_parts(by_id, spec, bus, around, layout, ground,
                                            boundary_houses=boundary_houses,
                                            **({"placement_type": ParcelPlacement} if parcels else {}))
    if parcels:
        for key in ('bridge_ne','bridge_sw'):
            part=placements[key]
            toes=part.sites()
            offset=ground.verge(toes[:,:2])-toes[:,2]
            part.delta[2]+=(offset.min()+offset.max())/2-.008
            notes[key].append("欄干の基部31点を既設の橋の側溝に合わせた")
    if revised and not parcels:
        place_on_parcels(placements, ground, access, notes)
    background = {settings["gate_background_house"]["old_id"]} if revised else set()
    manual, kit, retained = source_houses(layout, around, {n for n, reason in skipped.items() if "境界" in reason},
                                          extra=background)
    whole_houses = {f"H{int(ident.split('[')[1][:-1]):02d}" if ident.startswith("s2_minoge.buildings[") else ident
                    for key in boundary_houses for ident in placements[key].row["replaces"]} | background
    with TemporaryDirectory(dir=stage) as directory, kn5_patch.open_flat(src / MODEL) as old:
        scratch = Path(directory)
        manifest = Manifest(scratch)
        names, image_hashes = add_materials(manifest, src_assets, spec, placements,
                wall_ids=[r["id"] for r in around["objects"] if parcels and r.get("wall_profile_lat_lon_height_m")])
        finish = {
            side: names[next(p["material"] for p in spec["parts"] if p["id"] == ident)]
            for side, ident in (("m02_kenchi", "m03_g_east_high"), ("m02_rough", "m03_g_west_hedge"))
        }
        # Copy the exact M02 ground image so the parcel joins use the same grass.
        lo, hi = old.texture_ranges["m02_ground.dds"]
        (scratch / "m04_ground.dds").write_bytes(old.data[lo:hi])
        manifest.add_material("m04_ground", texture="m04_ground.dds")
        if revised:
            for key, source_mat in (("yard", "m02_yard"), ("gravel", "m02_gravel"), ("apron", "m02_concrete")):
                index = old.materials.index(source_mat)
                a, b = old.texture_ranges[old.diffuse_textures[index]]
                name = f"m05_{key}.dds"
                (scratch / name).write_bytes(old.data[a:b])
                manifest.add_material(f"m05_{key}", texture=name)
            barrier = south_barrier(layout, access["south_gravel"])
            manifest.add_mesh(GROUP, "1WALL_m05_south_access_limit", barrier,
                              [[0, 1, 3], [0, 3, 2], [0, 3, 1], [0, 2, 3]], np.zeros((4, 2)),
                              "m05_gravel", False, cast_shadows=False)
            gate_house(manifest, layout, ground, settings["gate_background_house"], GROUP)
        walls = wall_triangles(old)
        sample = next(tri[0] for key, tri in walls.items() if "west" in key)
        manifest.add_mesh(GROUP, "m04_wall_material_reference", sample, [[0, 1, 2]],
                          np.zeros((3, 2)), finish["m02_rough"], False, cast_shadows=False)
        if parcels:
            cut, pads, graded, extension = parcel_grade(placements,layout,ground,access,around,by_id,names,notes)
            reach = None
        else:
            extension, reach = wall_extension(layout, ground, placements[WALL_FENCE], finish["m02_kenchi"])
            cut, pads, graded = grade(placements, layout, ground, passages=access)
        terrain = Height(np.concatenate([v[f] for _, v, f, _, _, _ in (pads + extension if parcels else pads)]))

        def final_height(xy):
            replacement = terrain(xy)
            z = np.where(np.isfinite(replacement), replacement, ground.z(xy))
            if revised:
                paved = ground.yard_mesh(xy)
                z = np.where(np.isfinite(paved), paved, z)
            missing = ~np.isfinite(z)
            z[missing] = ground.terrain_z(xy[missing])
            if access is not None:
                for area, surface in access.values():
                    inside = shapely.covers(area, shapely.points(xy))
                    if inside.any():
                        height = surface(xy[inside])
                        z[inside] = np.where(np.isfinite(height), height, z[inside])
            return z

        if parcels:
            temple_record=add_temple(manifest,layout,SimpleNamespace(z=final_height),GROUP)
        for key, part in placements.items():
            if part.row.get("kind") == "tree":
                sample = part.sites()[0]
                part.delta[2] += final_height(sample[None, :2])[0] - sample[2] - .010
                notes[key].append("整地後の高さに幹の根元を合わせた")
        counts, approved, approved_plants = pack(manifest, placements, names, layout,
                                                  boundary_houses=boundary_houses)
        if counts != Counter({key: sum(len(f) for _, _, f in by_id[key]) for key in placements}):
            raise ValueError("承認済みの面の数が変わりました")
        supports, support_height = seats(placements, layout, ground, final_height, finish["m02_rough"],
                                         limits=footing_limit if revised else None) if not parcels else ([], {})
        fixed_mirror, mirror_stats = mirror_edits(old, layout, ground, final_height, placements["terminal_telephone"])
        fixed_wall, wall_stats = west_wall(old, placements) if not parcels else ({}, {})

        print(f"配置 {len(placements)} 組、整地 {len(graded)} 組、範囲 {cut.area:.1f} m²", flush=True)
        access_area = shapely.union_all([area for area, _ in access.values()]) if revised else None
        if parcels:
            access_area = access_area.union(ground.m06_gardens)
        plants, flora = objects(source, layout, ground, final_height, placements, north=north, access=access_area)
        for group in (yard, pads, extension, supports, plants):
            allowed = layout.read_scope if revised and group is plants else layout.scope
            for name, v, f, uv, material, visible in group:
                finite = np.isfinite(v).all(axis=1)
                inside = shapely.covers(allowed.buffer(.002), shapely.points(v[:, :2]))
                if not finite.all() or not inside.all():
                    raise ValueError(f"{name}: 有限でない頂点 {(~finite).sum()}、変更境界外の頂点 {(~inside).sum()}")
                manifest.add_mesh(GROUP, name, v, f, uv, material, visible,
                                  cast_shadows=group is not plants, lod_out=95. if group is plants else 0.)
        windows = add_window_mesh(manifest, placements)
        path = manifest.save()
        inlay = kn5.write_from_manifest(path, GROUP, scratch / "extra.kn5")
        lighting = kn5.write_from_manifest(path, "windows", scratch / "windows.kn5")

        with kn5_patch.open_flat(inlay) as extra:
            if set(extra.materials) & set(old.materials) or set(extra.textures) & set(old.textures):
                raise ValueError("既存の景観と画像または材質の名前が衝突しました")
            edits, edges, ground_stats = overlay_edits(old, extra, cut, finish, yard=revised)
            for name, payload in fixed_wall.items():
                node = old.nodes[name]
                at = len(payload) - (node.end - node.indices_at - node.index_count * 2)
                mat = extra.materials.index(finish["m02_rough"]) + len(old.materials)
                edits[name] = payload[:at] + mat.to_bytes(4, "little") + payload[at + 4:] if payload else b""
            if parcels:
                for n in old.nodes:
                    if any(n == "1WALL_m02_"+key or n == "1WALL_m02_"+key+"_back" or
                           n == "hk_m02_coping_"+key+"_m02_capping" for key in layout.walls if key != "east_upper"):
                        edits[n] = b""
            edits.update(fixed_mirror)
            new = {**edges, **{n.name: relocated_material(extra, n, len(old.materials))
                               for n in extra.nodes.values()}}
            (out / MODEL).unlink()
            overlay_stats = combine(old, extra, out / MODEL, edits, new)
            overlay_stats["changed_terrain"] = ground_stats
            for name, digest in image_hashes.items():
                a, b = extra.texture_ranges[name]
                with Image.open(BytesIO(extra.data[a:b])) as img:
                    if sha256(img.convert("RGBA").tobytes()).hexdigest() != digest:
                        raise ValueError(f"{name}: 原画が書き出し後に一致しません")
            for name, (original, ids) in approved.items():
                node = extra.nodes[name]
                v, f = node.mesh(extra.data)
                actual = np.c_[kn5_patch.world_vertices(v), v[:, 6:8] * [1, -1] + [0, 1]]
                if not np.allclose(actual[f].reshape(-1, 5), original[:, :5], rtol=0, atol=.00013):
                    raise ValueError(f"{name}: 配置後の頂点・面・絵の座標が一致しません: {ids}")
            op = approved_plants + sum(n.index_count // 3 for n in extra.nodes.values() if n.name.startswith(
                ("hk_m04_copse_", "m04_grass", "hk_m04_screen")))
        with kn5_patch.open_flat(lighting) as light:
            window = light.nodes["env_window_m04"]

            def night(flat):
                return old_night(flat, kit, retained, layout.scope, whole_houses=whole_houses)

            def new_windows(flat):
                target = flat.materials.index("env_window")
                return {window.name: relocated_material(light, window, target - window.material)}

            night_stats = patch(src / NIGHT, out / NIGHT, night, additions_for=new_windows)
    print("共有KN5の旧形状と舗装外の敷地を更新中", flush=True)
    boundaries = {}
    def patch_main(flat):
        edits,stats=main_edits(flat, layout, manual, kit, retained, ground.ground_nodes, cut, boundaries,
                              whole_houses=whole_houses,
                              side_cut={n:access[k][0] for k,n in settings["existing_paved_access"].items()} if parcels else None,
                              stair_plan=placements["dainichi_steps"].shape.buffer(.14) if revised else None)
        if parcels:
            removed,counts=remove_old(flat)
            edits.update(removed)
            stats["former_temple"]=counts
            rail_edits, rail_counts = green_fence_edits(flat, layout)
            edits.update(rail_edits)
            stats["former_green_rail"] = rail_counts
        return edits,stats
    main_stats = patch(src / MAIN,out / MAIN,patch_main,additions_for=lambda flat:boundaries)
    layouts = sorted(out.glob("models_*.ini"))
    extras = set()
    if parcels:
        temple_source="yabitsu_s4.kn5"
        temple_record["old_base"]=patch(src/temple_source,out/temple_source,remove_old)
        extras.add(temple_source)
    if revised:
        driving = update_driving(src, out, layouts, ground)
        extras.update(row["file"] for row in driving.values() if row.get("edited_nodes"))
        transition = layout.ribbon(north_a, north_b - 9., -17., 17.).difference(ground.pavement)
        tree_stats = patch(src / TREES, out / TREES, lambda flat: roots_inside(flat, transition))
        if tree_stats.get("edited_nodes"):
            extras.add(TREES)
        csp = filter_csp(src, out, transition)
        extras.update(csp)
    else:
        driving = dummy_report(src, out, layouts)
    models = sorted({model for ini in layouts for model in s1_roadside.model_files(ini.read_bytes())})
    for filename in models:
        if filename == MODEL:
            continue
        with kn5_patch.open_flat(out / filename) as flat:
            if {n.casefold() for n in flat.textures} & {n.casefold() for n in overlay_stats["new_textures"]}:
                raise ValueError(f"{filename}: 追加の画像名が衝突しました")
    after = checksums(out)
    changed = sorted(k for k, v in after.items() if base_sha.get(k) != v)
    if set(changed) != {MAIN, MODEL, NIGHT} | extras or checksums(src) != base_sha or checksums(formal) != formal_sha:
        raise ValueError(f"想定外のファイル差: {changed}")
    protection = {}
    for filename, prefixes in ((MAIN, ("1ROAD_", "LINES_", "AC_")), (MODEL, ("1ROAD_", "LINES_"))):
        with kn5_patch.open_flat(src / filename) as old, kn5_patch.open_flat(out / filename) as new:
            protected = [n for n in old.nodes if n.startswith(prefixes)
                         and not (revised and n.startswith("1ROAD_m02_yard"))
                         and not (parcels and n in settings["existing_paved_access"].values())]
            if any(old.raw(old.nodes[n]) != new.raw(new.nodes[n]) for n in protected):
                raise ValueError(f"{filename}: 車道か標示のバイトが変わりました")
            protection[filename] = len(protected)
    with kn5_patch.open_flat(src / MODEL) as before, kn5_patch.open_flat(out / MODEL) as new:
        updated_walls = wall_triangles(new)
        stats = {"m02_triangles": sum(n.index_count//3 for n in before.nodes.values()),
                 "m04_triangles": sum(n.index_count//3 for n in new.nodes.values()),
                 "m02_vegetation_triangles": sum(n.index_count//3 for n in before.nodes.values()
                                                 if n.name.startswith(VEGETATION)),
                 "m04_vegetation_triangles": op, "m02_textures": len(before.textures),
                 "m04_textures": len(new.textures)}
    stats["m02_all_scene_triangles_in_scope"] = scope_triangle_count(src, models, layout.scope)
    stats["m04_all_scene_triangles_in_scope"] = scope_triangle_count(out, models, layout.scope)
    report = audit_objects(placements, notes, ground, final_height, updated_walls, support_height)
    for key, row in report.items():
        row["up_axis_z"] = float(placements[key].rotation[2, 2])
        row["horizontal_offset_m"] = float(np.linalg.norm(row["move_m"][:2]))
        feet = placements[key].sites()
        foundation = support_height[key](feet[:, :2]) - final_height(feet[:, :2]) if key in support_height else []
        row["foundation_m"] = max(0., max((float(v) for v in foundation if np.isfinite(v)), default=0.))
    verification = {"file_counts": stats, "placement": report, "skipped": skipped, "save_check": spec["save_check"],
                    "unchanged_files_vs_m02": len(after)-len(changed), "formal_files_unchanged": len(formal_sha),
                    "protected_road_nodes_byte_equal": protection, "driving": driving,
                    "house_and_terrain_patch": main_stats, "night_patch": night_stats, "new_window_triangles": windows,
                    "overlay_patch": overlay_stats, "approved_triangles_by_id": counts,
                    "approved_images_pixel_equal": len(image_hashes), "vegetation": flora,
                    "graded": sorted(graded), "wall_extension_station_m": reach,
                    "support_footings": sorted(support_height), "mirror": mirror_stats, "adjusted_west_wall": wall_stats,
                    "parking": parking_report(layout, ground, placements, check_pit_heading=parcels), "assessed_without_mesh": around["assessed_without_mesh"]}
    if revised:
        stats.update({key.replace("m04_", tag+"_", 1): stats.pop(key)
                      for key in list(stats) if key.startswith("m04_")})
        verification.update(yard=yard_report, boundary_houses=sorted(whole_houses),
                            north_trees=tree_stats, north_csp=csp,
                            access={key: area.area for key, (area, _) in access.items()})
    if parcels:
        verification["fudo_temple"]=temple_record
        np.savez(stage / "m06_support_points.npz", **{k:p.sites() for k,p in placements.items()})
        write_json(stage / "m06_parcels.json", {"plots":ground.m06_parcels,"walls":ground.m06_walls})
    write_json(stage / f"verification_{tag}.json", verification)
    contact_name = "m06_contact_layout.csv" if parcels else f"{tag}_contact.csv"
    with (stage / contact_name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("id", *next(iter(report.values()))))
        writer.writeheader()
        writer.writerows({"id": key, **row} for key, row in report.items())
    transfer = [{"path": key, "before_sha256": formal_sha.get(key), "after_sha256": digest,
                 "bytes": (out / key).stat().st_size} for key, digest in sorted(after.items())
                if formal_sha.get(key) != digest]
    write_json(stage / f"transfer_{tag}.json", {"relative_to": "yabitsu/", "files": transfer})
    return after


def main(revision=4):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--formal", type=Path, default=FORMAL)
    parser.add_argument("--verify-rebuild", action="store_true")
    args = parser.parse_args()
    tag = f"m{revision:02}"
    stage = args.output or Path(mkdtemp(prefix=f"build_{tag}.", dir=WORK))
    if any(stage.resolve().is_relative_to(p.resolve()) for p in (args.formal, args.source)):
        raise ValueError("正式版・M02の内側には出力しません")
    stage.mkdir(parents=True, exist_ok=True)
    if any(stage.iterdir()):
        raise ValueError("空の試験出力先を指定してください")
    print(stage, flush=True)
    base_sha, formal_sha = checksums(args.source / "yabitsu"), checksums(args.formal)
    reviewed = {name: checksums(ASSETS / name) for name in ("minoge_bus", "minoge_around")}
    with TemporaryDirectory(dir=stage) as raw:
        parts = Path(raw)
        def extract():
            subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                            str(config.PROJECT_ROOT / "blender_scripts/export_minoge_m04.py"), "--", str(parts.resolve())], check=True)
        extract()
        first = build(args.source, stage, parts, args.formal, base_sha, formal_sha, revision=revision)
        if args.verify_rebuild:
            with TemporaryDirectory(prefix=f"{tag}_rebuild.", dir=WORK) as second:
                extract()
                other = Path(second)
                rebuilt = build(args.source, other, parts, args.formal, base_sha, formal_sha, revision=revision)
                reports = [f"verification_{tag}.json", f"transfer_{tag}.json",
                           "m06_contact_layout.csv" if revision == 6 else f"{tag}_contact.csv"]
                if revision == 6:
                    reports += ["m06_support_points.npz", "m06_parcels.json"]
                if first != rebuilt or any((stage / p).read_bytes() != (other / p).read_bytes() for p in reports):
                    raise ValueError("再生成でファイルまたは測定結果が変わりました")
                write_json(stage / f"rebuild_{tag}.json", {"matching_files": len(first), "matching_reports": reports})
    if any(checksums(ASSETS / name) != hashes for name, hashes in reviewed.items()):
        raise ValueError("承認済みの制作元ファイルが変化しました")
    if revision >= 5:
        write_json(stage / f"{tag}_reviewed_sources.json", reviewed)
    print(f"{tag.upper()} {len(first)} ファイルを照合しました", flush=True)


if __name__ == "__main__":
    main()
