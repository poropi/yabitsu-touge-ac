"""Replace the hand-placed S1 signals at 上原入口, keeping other junctions intact."""
from collections import Counter
import json
from copy import deepcopy
import re
import shutil
import subprocess

import numpy as np
from shapely import LineString, MultiPoint, Point, Polygon, STRtree, union_all

from . import config, environment_night, kn5, kn5_patch, nagoki_signals, town_objects
from . import s1_roadside as roadside
from . import s1_roadside_asset as bus
from .crosssection import Section

SOURCE = config.PROJECT_ROOT / "assets/landmarks/s1_signal_uehara"
LUA = "s1_uehara_signals.lua"
LAMP_PREFIX = "s1_uehara_lamp_"
INI = f"[SCRIPT_...]\nACTIVE=1\nSCRIPT={LUA}\n"
MARKER = "s1_uehara_signals"
INI += "\n[SHADER_REPLACEMENT_...]\nMATERIALS=s1_uehara_hood\nCULL_MODE=OFF\n"
LEGACY_NOTES = Counter({"s=963 の停止線（上り）": 1, "s=986 の停止線（下り）": 1,
                        "s=967 の横断歩道": 2, "s=982 の横断歩道": 2})
MAIN = "yabitsu_main.kn5"
NIGHT = "yabitsu_environment.kn5"
ATLAS = "s1_uehara_atlas.png"

# X east, Y north, in metres from layout.origin. These refer to the
# released KN5's curbs and paint, so check them against each new build.
POLES_XY = {"NW": (-8.05, 6.15), "NE": (2.15, 6.6), "SE": (7.6, -4.1),
            "SWV": (-4.55, -.65), "SWP": (-1.85, -6.3)}
HEADS_XY = {"V1": (-5.90, 6.93), "V2": (4.6, -6.56), "V3": (-2.45, .18),
            "P1": (-7.0, 6.38), "P2": (.18, 7.12), "P3": (3.72, 3.19),
            "P4": (6.43, -5.25), "P5": (6.35, -.92), "P6": (-.32, -7.28)}
CROSSINGS = {"P1": ("LINES_track_pave_005", 0, -1), "P2": ("LINES_track_pave_005", 0, 1),
             "P3": ("LINES_side_cw_004", 1, 1), "P5": ("LINES_side_cw_004", 1, -1),
             "P4": ("LINES_track_pave_004", 0, 1), "P6": ("LINES_track_pave_004", 0, -1)}
TRIANGLES = 4246


def mark_replacements(rows):
    chosen = [row for row in rows if row["note"] in LEGACY_NOTES]
    if (Counter(row["note"] for row in chosen) != LEGACY_NOTES
            or Counter(row["kind"] for row in chosen) != {"vehicle": 2, "pedestrian": 4}
            or len({tuple(row["at"]) for row in chosen}) != 6):
        raise ValueError("上原入口の旧信号6件を特定できません")
    for row in chosen:
        row["replacement"] = roadside.GROUP


def legacy_signals(rows):
    selected = [row for row in rows if row.get("replacement") == roadside.GROUP and row["note"] in LEGACY_NOTES]
    if Counter(row["note"] for row in selected) != LEGACY_NOTES:
        raise ValueError("上原入口の旧信号6件の置換指定が不一致です")
    return selected


def legacy_geometry(signals):
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    unmarked = [{k: v for k, v in row.items() if k != "replacement"} for row in signals]
    return town_objects.signal_meshes(unmarked, town_objects.road_ground(section), prefix="s3_signal")


def legacy_edits(flat, targets, survivors):
    expected = {}
    for n, v, f, _, mat, _ in legacy_geometry(targets):
        expected[n] = (mat, v[kn5._triangles(f)])
    rest = {n: v[kn5._triangles(f)] for n, v, f, *_ in legacy_geometry(survivors)}
    edit = {}
    for name, (mat, remove) in expected.items():
        node = flat.nodes.get(name)
        if node is None and name not in rest:
            continue
        if node is None or flat.materials[node.material] != mat:
            raise ValueError(f"旧信号の部品または材質がありません: {name}")
        v, f = node.mesh(flat.data)
        actual = kn5_patch.world_vertices(v)[f]
        all_faces = np.arange(len(f))
        keep = (roadside._matched_faces(actual, all_faces, rest[name]) if name in rest
                else np.empty(0, dtype=int))
        if keep is None:
            raise ValueError(f"残す信号の面が一致しません: {name}")
        candidate = np.setdiff1d(all_faces, keep)
        if not len(candidate):
            continue
        if len(candidate) != len(remove) or roadside._matched_faces(actual, candidate, remove) is None:
            raise ValueError(f"外す信号の面が一意に一致しません: {name}")
        edit[name] = kn5_patch.indices_payload(flat, node, f[np.isin(all_faces, keep)])
    if edit and len(edit) != len(expected):
        raise ValueError("古い信号の一部だけが残っています")
    return edit, {name: len(faces) for name, (_, faces) in expected.items()} if edit else {}


def night_geometry(targets):
    for name, v, f, _, mat, _ in legacy_geometry(targets):
        if mat not in ("signal_head", "signal_ped"):
            continue
        pedestrian = mat == "signal_ped"
        for quad in f:
            vertices, faces = environment_night.signal_lens(v[quad], pedestrian)
            yield "env_signal_red" if pedestrian else "env_signal_green", vertices[faces]


def old_street_position(targets, note="s=963 の停止線（上り）"):
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    signal = next(row for row in targets if row["note"] == note)
    xy = town_objects._xy(signal["at"])
    z = town_objects.road_ground(section)(*xy) + signal["height_m"] + .12
    return np.asarray(environment_night.ac_position([*xy, z]))


def exact_faces(actual, expected):
    matches = np.logical_or.reduce([
        (np.abs(np.roll(actual, offset, axis=1)[None] - expected[:, None]) <= [.002, .002, .020]).all((2, 3))
        for offset in range(3)
    ])
    return (matches.sum(0) == 1).all() and (matches.sum(1) == 1).all()


def night_edits(flat, targets, *, street_position=None):
    position = old_street_position(targets) if street_position is None else street_position
    x, z, neg_y = position
    quad = np.array([[-.24, -.14, 0], [.24, -.14, 0], [.24, .14, 0], [-.24, .14, 0]]) + [x, -neg_y, z]
    street = quad[[[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]]]
    expected = [*night_geometry(targets), ("env_lamp", street)]
    meshes = {}
    for node in flat.nodes.values():
        if node.sphere and node.name.startswith(("env_signal_", "env_street_head_")):
            v, f = node.mesh(flat.data)
            meshes[node.name] = flat.materials[node.material], kn5_patch.world_vertices(v)[f]
    edits, counts = {}, {}
    for mat, shape in expected:
        # The street lens is double-sided. Match each cyclic ordering without
        # accepting reverse winding as a second copy of the same triangle.
        hits = [name for name, (material, actual) in meshes.items()
                if material == mat and len(actual) == len(shape) and exact_faces(actual, shape)]
        if len(hits) > 1 or any(name in edits for name in hits):
            raise ValueError("交差点の旧発光面が複数一致します")
        if hits:
            edits[hits[0]] = b""
            counts[hits[0]] = len(shape)
        elif any(np.linalg.norm(actual.mean((0, 1)) - shape.mean((0, 1))) < .15
                 for _, actual in meshes.values()):
            raise ValueError("交差点の旧発光面が座標は近いものの形状に一致しません")
    if edits and len(edits) != len(expected):
        raise ValueError("交差点の旧発光面の一部だけが残っています")
    return edits, counts


def remove_street_position(raw, position, *, required=True):
    section = re.compile(rb"(?m)^\[LIGHT_SERIES_[^\r\n]+\]\r?\nDESCRIPTION=ENV_STREET\r?\n(?:(?!\[)[^\r\n]*\r?\n)*")
    field = re.compile(rb"(?m)^POSITION_\d+=([^\r\n]+)(\r?\n)")
    matches = list(section.finditer(raw))
    if not matches and not required:
        return raw
    if len(matches) != 1:
        raise ValueError("旧柱の ENV_STREET 設定を一意に特定できません")
    block = matches[0]
    index = hits = 0

    def replace(match):
        nonlocal index, hits
        value = np.fromstring(match[1].decode(), sep=",")
        if value.shape == (3,) and np.allclose(value, position, rtol=0, atol=.0001):
            hits += 1
            return b""
        field_bytes = f"POSITION_{index}=".encode() + match[1] + match[2]
        index += 1
        return field_bytes

    result = field.sub(replace, block[0])
    if hits == 0 and not required:
        return raw
    if hits != 1:
        raise ValueError("旧柱の照明位置を一意に特定できません")
    return raw[:block.start()] + result + raw[block.end():]


def lamp_names(layout):
    return [f"{LAMP_PREFIX}{f['group']}_{f['id']}_{hue}"
            for pole in layout["poles"] for f in pole["fixtures"]
            for hue in (("green", "red") if f["kind"] == "pedestrian" else ("green", "yellow", "red"))]


def bundle(mesh_names):
    layout = roadside.read_json(SOURCE / "layout.json")
    expected = Counter(lamp_names(layout))
    actual = Counter(name for name in mesh_names if name.startswith(LAMP_PREFIX))
    if len(expected) != 24 or actual != expected:
        raise ValueError(f"上原入口の灯24面の対応が不一致: {actual - expected}, {expected - actual}")
    program = (SOURCE / "signal_program.lua").read_text()
    groups = {group: re.findall(r"'([^']+)'", heads)
              for group, heads in re.findall(r"id = '([^']+)'.*?heads = \{([^}]+)\}", program)}
    for pole in layout["poles"]:
        for f in pole["fixtures"]:
            if sum(f["id"] in ids for ids in groups.values()) != 1 or f["id"] not in groups[f["group"]]:
                raise ValueError(f"上原入口の灯器グループが不一致: {f['id']}")
    cycle = (nagoki_signals.SOURCES / "signal_cycle.lua").read_text().replace("'lamp_'", repr(LAMP_PREFIX))
    runtime = (nagoki_signals.SOURCES / nagoki_signals.SCRIPT).read_text().replace("Nagoki signals", "Uehara signals")
    return (f"local SignalProgram = (function()\n{program}\nend)()\n"
            f"local SignalCycle = (function()\n{cycle}\nend)()\n" + runtime)


def plan(track, files):
    layout = roadside.read_json(SOURCE / "layout.json")
    placed = deepcopy(layout)
    origin = np.asarray(layout["origin"]["course_local_m"])
    points = [origin + np.asarray(POLES_XY[p["id"]]) for p in placed["poles"]]
    patches = roadside.read_ground(track, files, points, radius=3)
    for pole, xy, ground in zip(placed["poles"], points, patches, strict=True):
        bottom = min(roadside.highest_ground([p for p in ground if not p.wall], xy + delta)[0]
                     for delta in [[0, 0], *[(.10*np.cos(a), .10*np.sin(a)) for a in np.arange(16)*np.pi/8]])
        shift = np.r_[xy, bottom] - pole["base"]
        pole["base"] = [*xy, bottom]
        for fixture in pole["fixtures"]:
            fixture["center"] = (np.asarray(fixture["center"]) + shift).tolist()
            if fixture["id"] == "V3":
                fixture["azimuth"] = 91.3
            if fixture["id"] in HEADS_XY:
                fixture["center"][:2] = (origin + HEADS_XY[fixture["id"]]).tolist()
    return layout, placed


def paint_polygons(patches, name):
    drawn = [p for p in patches if p.node == "visual_" + name] or [p for p in patches if p.node == name]
    return union_all([Polygon(t[:, :2]) for p in drawn for t in p.triangles])


def paint_distance(patches, fixture):
    name, axis, direction = CROSSINGS[fixture["id"]]
    stripes = paint_polygons(patches, name)
    if stripes.geom_type != "MultiPolygon" or len(stripes.geoms) != (4 if axis == 1 else 7):
        raise ValueError(f"{name}: 横断歩道の白帯が想定と異なります")
    end = max(stripes.geoms, key=lambda poly: direction * poly.centroid.coords[0][axis])
    return float(end.distance(Point(fixture["center"][:2])))


def fixture_checks(patches, placed):
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    origin = np.asarray(placed["origin"]["course_local_m"])
    near = np.linalg.norm(np.c_[section.x, section.y] - origin, axis=1) < 35
    centerline = LineString(np.c_[section.x[near], section.y[near]])
    main = [p for p in patches if p.node == "1ROAD_s1_03"]
    branch = union_all([Polygon(t[:, :2]) for p in patches if p.node == "1ROAD_side_stub_053"
                        for t in bus.upward(p.triangles)])
    stop_lines = {"V1": "LINES_track_pave_003", "V2": "LINES_track_pave_006"}
    result = {}
    for pole in placed["poles"]:
        for f in pole["fixtures"]:
            key = f["id"]
            xy = np.asarray(f["center"][:2])
            point = Point(xy)
            row = {"id": key, "xy_m": xy.tolist(), "z_m": f["center"][2],
                   "arm_m": float(np.linalg.norm(xy - pole["base"][:2]))}
            if key in CROSSINGS:
                d = paint_distance(patches, f)
                row.update(crosswalk=CROSSINGS[key][0], crosswalk_end_distance_m=d)
                if d > .85:
                    raise ValueError(f"{key}: 指定横断歩道の端から {d:.3f} m")
            if key in stop_lines:
                line = paint_polygons(patches, stop_lines[key])
                aim = town_objects._heading(f["azimuth"])
                if not line.intersects(LineString([xy, xy + aim * 32])):
                    raise ValueError(f"{key}: 表示面の正面方向が対応する停止線に届きません")
                nearest = centerline.interpolate(centerline.project(point))
                side = np.sign(point.x - nearest.x)
                if not main or side != (-1 if key == "V1" else 1):
                    raise ValueError(f"{key}: 車線が逆です")
                row.update(stop_line=stop_lines[key], stop_line_in_optical_axis=True,
                           stop_line_distance_m=float(line.distance(point)),
                           centreline_distance_m=float(point.distance(nearest)))
            if key == "V3":
                # Trace its east-facing optical axis to the mouth of the side road.
                east = town_objects._heading(f["azimuth"])
                cut = branch.intersection(LineString([origin + [12, -4], origin + [12, 5]]))
                if cut.geom_type != "LineString":
                    raise ValueError("枝道の車幅を特定できません")
                y = xy[1] + (origin[0] + 12 - xy[0]) * east[1] / east[0]
                low, high = cut.bounds[1], cut.bounds[3]
                if not low < y < (low + high) / 2:
                    raise ValueError(f"{key}: 枝道の流入車線の方向が不一致")
                row.update(branch_lane_y_m=y, branch_section_y_m=[low, high])
            if key in ("V1", "V2", "V3"):
                z, source = roadside.highest_ground(main, xy)
                row.update(over_road=source, road_clearance_m=f["center"][2] - z)
            result[key] = row
    return result


def export_geometry(work, manifest, placed):
    work.mkdir()
    (work / "layout.json").write_text(json.dumps(placed), encoding="utf-8")
    scripts = config.PROJECT_ROOT / "blender_scripts"
    subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(scripts / "export_s1_signal_uehara.py"), "--",
                    str(work.resolve()), str(scripts / "s1_signal_uehara.py")], check=True)
    materials = roadside.read_json(work / "materials.json")
    tex = manifest.root / "textures"
    tex.mkdir(exist_ok=True)
    shutil.copyfile(SOURCE / "artwork/signal_atlas.png", tex / ATLAS)
    with np.load(work / "geometry.npz") as batches:
        if set(batches.files) != materials.keys() or sum(len(batches[n]) for n in batches) != TRIANGLES:
            raise ValueError("上原入口モデルの材質または4,246面が不一致です")
        for name in sorted(materials):
            mat = materials[name]
            if mat.get("atlas"):
                manifest.add_material(name, texture=f"textures/{ATLAS}")
            else:
                manifest.add_material(name, color=tuple(c / 255 for c in mat["color"]))
            corners = batches[name]
            values, inv = np.unique(corners.reshape(-1, 8), axis=0, return_inverse=True)
            manifest.add_mesh(roadside.GROUP, name, values[:, :3], inv.reshape(-1, 3), values[:, 3:5],
                              name, normals=values[:, 5:8] @ kn5.C.T,
                              cast_shadows=not name.startswith(LAMP_PREFIX), lod_out=bus.LOD[1])


def inspect_output(output, track, files, original, placed, *, overrides=None):
    positions = [p["base"][:2] for p in placed["poles"]]
    ground = roadside.read_ground(track, files, positions, radius=3, overrides=overrides)
    patches = roadside.read_ground(track, files, [placed["origin"]["course_local_m"]],
                                   radius=18, preview=True, overrides=overrides)[0]
    checks = fixture_checks(patches, placed)
    pole_rows = []
    with kn5_patch.open_flat(output) as flat:
        signal_nodes = [n for n in flat.nodes.values() if "s1_uehara_" in n.name]
        bundle(n.name for n in signal_nodes)
        render_count = sum(bool(flat.data[node.end - 1]) for node in signal_nodes)
        triangles = sum(n.index_count // 3 for n in signal_nodes)
        if triangles != TRIANGLES or sum(n.name.startswith("1WALL_") for n in signal_nodes) != 1:
            raise ValueError("上原入口の頂点数または当たり判定が不一致です")
        node = flat.nodes["1WALL_s1_uehara_poles"]
        verts, indices = node.mesh(flat.data)
        shafts = kn5_patch.world_vertices(verts)[indices]
        for old, pole, near in zip(original["poles"], placed["poles"], ground, strict=True):
            xy = np.asarray(pole["base"][:2])
            dist = np.linalg.norm(shafts[..., :2] - xy, axis=2)
            own = shafts[(dist < .14).all(1)]
            east, north = xy - old["course_local_m"]
            contact = bus.verify_contact(pole["id"], own, xy, near)
            if "sidewalk" not in contact["ground_source"]:
                raise ValueError(f"{pole['id']}: 柱脚が歩道にありません")
            pole_rows.append({
                "id": pole["id"], "xy_m": xy.tolist(), "old_xy_m": old["course_local_m"],
                "delta_east_m": east, "delta_north_m": north, "delta_xy_m": float(np.hypot(east, north)),
                "pole_height_m": float(np.ptp(own[..., 2])),
                "fixtures": [checks[f["id"]] for f in pole["fixtures"]],
                **contact,
            })

        # Use the actual written geometry to check the new hardware against nearby walls
        # and buildings, including parts which extend well beyond the column footprint.
        obstacles = []
        for patch in patches:
            if ((patch.wall and patch.node != "1WALL_s3_signal_poles")
                    or patch.node.startswith(("dress_poles_", "dress_wires_", "barricade_", "GUARDRAIL_"))):
                for t in patch.triangles:
                    poly = MultiPoint(t[:, :2]).convex_hull
                    obstacles.append((poly, float(t[:, 2].min()), float(t[:, 2].max()), patch.source))
        # XY projection alone also intersects objects separated vertically, so constrain
        # candidates to the overlapping triangular Z intervals.
        obstacle_xy = [poly for poly, *_ in obstacles]
        obstacle_tree = STRtree(obstacle_xy)
        closest = None
        lamp_materials = []
        for node in signal_nodes:
            vertices, faces = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(vertices)
            if node.name.startswith(LAMP_PREFIX):
                lamp_materials.append(node.material)
                fixture = checks[node.name.rsplit("_", 2)[-2]]
                if np.linalg.norm(xyz.mean(0)[:2] - fixture["xy_m"]) > .42:
                    raise ValueError(f"{node.name}: 書き出した灯が配置位置から離れています")
            for tri in xyz[faces]:
                hull = MultiPoint(tri[:, :2]).convex_hull
                za, zb = tri[:, 2].min(), tri[:, 2].max()
                for i in obstacle_tree.query(hull.buffer(3)):
                    poly, lo, hi, source = obstacles[i]
                    if hi < za or lo > zb:
                        continue
                    gap = float(hull.distance(poly))
                    if gap < .0005:
                        raise ValueError(f"{node.name}: 既存の壁・建物に接触: {source}")
                    closest = gap if closest is None else min(closest, gap)
        if len(set(lamp_materials)) != 24:
            raise ValueError("灯の材質が共有されています")
        return {"triangles": triangles, "render_meshes": render_count, "unique_lamp_materials": 24,
                "signal_meshes": [n.name for n in signal_nodes], "poles": pole_rows,
                "wall_geometry_intersections": 0, "closest_obstacle_within_3m_m": closest}


def source_signals():
    rows = roadside.read_json(config.DATA_MANUAL / "s3_objects.json")["signals"]
    selected = legacy_signals(rows)
    survivors = [{k: v for k, v in row.items() if k != "replacement"} for row in rows if row not in selected]
    return selected, survivors


def build_overlay(work, output, track, files, *, overrides=None):
    road_stops, town_stops, road = roadside.sources()
    original, placed = plan(track, files)

    def enqueue(manifest):
        export_geometry(work / "uehara", manifest, placed)

    path, _, rows = bus.build_asset(work, output, track, files, road_stops + town_stops, road,
                                   overrides=overrides, enqueue=enqueue)
    return inspect_output(path, track, files, original, placed, overrides=overrides), rows
