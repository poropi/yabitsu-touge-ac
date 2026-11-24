"""Rigidly place the approved S1 signal assemblies and verify the saved KN5."""
from collections import Counter
from dataclasses import dataclass
import json
import re
import shutil
import subprocess

import numpy as np
from shapely import MultiPoint, Point, STRtree

from . import config, kn5, kn5_patch, nagoki_signals
from . import s1_roadside as roadside
from . import s1_roadside_asset as bus
from . import s1_signal_uehara as previous

PALETTE = {
    "steel": (149, 154, 156), "case": (222, 223, 216), "hardware": (131, 136, 134),
    "rubber": (50, 56, 57), "control": (176, 180, 187), "hood": (197, 201, 197),
}


@dataclass(frozen=True)
class Junction:
    key: str
    triangles: int
    lamps: int
    legacy: Counter
    street_note: str
    # East and north offsets from the approved layout origin, clockwise degrees.
    placements: dict
    crossings: dict
    offset_ms: int = 0

    @property
    def source(self):
        return config.PROJECT_ROOT / "assets/landmarks" / f"s1_signal_{self.key}"

    @property
    def prefix(self):
        return f"s1_{self.key}_"

    @property
    def marker(self):
        return self.prefix + "signals"

    @property
    def ini(self):
        return (f"[SCRIPT_...]\nACTIVE=1\nSCRIPT={self.marker}.lua\n\n"
                f"[SHADER_REPLACEMENT_...]\nMATERIALS={self.prefix}hood\nCULL_MODE=OFF\n")


JUNCTIONS = (
    Junction("uehara", 4246, 24, previous.LEGACY_NOTES, "s=963 の停止線（上り）",
             {"NW": (-8.09, 6.69, 0.), "NE": (1.03, 7.31, 0.), "SE": (7.28, -5.2, 0.),
              "SWV": (-4.55, -.65, -3.14), "SWP": (-1.69, -6.1, 0.)},
             previous.CROSSINGS),
    Junction("fujidana", 6600, 30,
             Counter({"s=1570 の停止線（上り）": 1, "s=1597 の停止線（下り）": 1,
                      "s=1574 の横断歩道": 2, "s=1593 の横断歩道": 2}),
             "s=1570 の停止線（上り）",
             {"NW": (-4.93, 10.84, 0.), "NE": (4.05, 10.51, 0.),
              "SE": (4.20, -11.77, 0.), "SW": (-3.53, -11.89, 0.),
              "WS": (-12.65, -2.65, 0.), "WN": (-11.74, 4.06, 0.)},
             {"P1": ("LINES_track_pave_011", 0, -1), "P2": ("LINES_track_pave_011", 0, 1),
              "P3": ("LINES_track_pave_009", 0, 1), "P4": ("LINES_track_pave_009", 0, -1),
              "P5": ("LINES_side_cw_003", 1, -1), "P6": ("LINES_side_cw_003", 1, 1)},
             33000),
)

CROSSWALK_NOTES = Counter({"s=2101 の停止線（上り）": 1, "s=2109 の停止線（下り）": 1,
                           "s=2105 の横断歩道": 2})


def legacy_group(key, notes, rows):
    chosen = [row for row in rows if row["note"] in notes]
    count = sum(notes.values())
    if (Counter(row["note"] for row in chosen) != notes
            or Counter(row["kind"] for row in chosen) != {"vehicle": 2, "pedestrian": count - 2}
            or len({tuple(row["at"]) for row in chosen}) != count):
        raise ValueError(f"{key}: 旧信号{count}件を特定できません")
    return chosen


def legacy_groups(rows, *, include_crosswalk=True):
    groups = {site.key: legacy_group(site.key, site.legacy, rows) for site in JUNCTIONS}
    if include_crosswalk:
        groups["crosswalk"] = legacy_group("crosswalk", CROSSWALK_NOTES, rows)
    return groups


def mark_replacements(rows):
    for group in legacy_groups(rows).values():
        for row in group:
            row["replacement"] = roadside.GROUP


def source_signals(*, include_crosswalk=True):
    rows = roadside.read_json(config.DATA_MANUAL / "s3_objects.json")["signals"]
    groups = legacy_groups(rows, include_crosswalk=include_crosswalk)
    selected = [row for group in groups.values() for row in group]
    if include_crosswalk and [r for r in rows if r.get("replacement") == roadside.GROUP] != [
            r for r in rows if r in selected]:
        raise ValueError("S1の旧信号16件の置換指定が一致しません")
    return groups, [r for r in rows if r not in selected]


def load_layout(site):
    return roadside.read_json(site.source / "layout.json")


def lamp_names(site, layout=None):
    return [name.replace(previous.LAMP_PREFIX, site.prefix + "lamp_", 1)
            for name in previous.lamp_names(layout if layout is not None else load_layout(site))]


def bundle(site, mesh_names):
    layout = load_layout(site)
    prefix = site.prefix + "lamp_"
    expected = Counter(lamp_names(site, layout))
    actual = Counter(name for name in mesh_names if name.startswith(prefix))
    if len(expected) != site.lamps or actual != expected:
        raise ValueError(f"{site.key}: 灯{site.lamps}面の対応が不一致: {actual - expected}, {expected - actual}")
    program = (previous.SOURCE / "signal_program.lua").read_text()
    fixtures = [f for p in layout["poles"] for f in p["fixtures"]]
    bound = []

    def heads(match):
        group, kind = match["group"], match["kind"]
        ids = [f["id"] for f in fixtures if f["group"] == group and f["kind"].removesuffix("_vertical") == kind]
        if not ids:
            raise ValueError(f"{site.key}: 点灯グループが空です: {group}")
        bound.extend(ids)
        return match[1] + ", ".join(map(repr, sorted(ids))) + "}"

    pattern = r"((?:id = '(?P<group>[^']+)', kind = '(?P<kind>[^']+)').*?heads = \{)[^}]+\}"
    program, groups = re.subn(pattern, heads, program)
    if groups != 4 or Counter(bound) != {f["id"]: 1 for f in fixtures}:
        raise ValueError(f"{site.key}: 点灯グループが一致しません")
    cycle = (nagoki_signals.SOURCES / "signal_cycle.lua").read_text().replace("'lamp_'", repr(prefix))
    runtime = (nagoki_signals.SOURCES / nagoki_signals.SCRIPT).read_text().replace("Nagoki signals", site.key)
    if site.offset_ms:
        runtime = runtime.replace("  return tonumber(state.time)",
                                  f"  local time = tonumber(state.time)\n  if time then return time + {site.offset_ms} end")
    return (f"local SignalProgram = (function()\n{program}\nend)()\n"
            f"local SignalCycle = (function()\n{cycle}\nend)()\n" + runtime)


@dataclass(frozen=True)
class Pose:
    source: np.ndarray
    base: np.ndarray
    yaw: float

    @property
    def frame(self):
        c, s = np.cos(np.radians(self.yaw)), np.sin(np.radians(self.yaw))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def world(self, points):
        return (points - self.source) @ self.frame + self.base

    def local(self, points):
        return (points - self.base) @ self.frame.T + self.source


def read_model(site, work):
    work.mkdir()
    script = config.PROJECT_ROOT / "blender_scripts/export_s1_signals.py"
    subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup",
                    str(site.source / f"s1_signal_{site.key}.blend"),
                    "--python-exit-code", "1", "--python", str(script), "--", str(work.resolve())], check=True)
    return load_model(site, work)


def load_model(site, work):
    parts = json.loads((work / "parts.json").read_text())
    with np.load(work / "geometry.npz") as data:
        if set(data.files) != set(parts) or sum(len(data[key]) for key in data.files) != site.triangles:
            raise ValueError(f"{site.key}: 承認済みの三角形数と一致しません")
        return [(part, data[key]) for key, part in parts.items()]


def setup(site, model, track, files, *, overrides=None, layout=None):
    if layout is None:
        layout = load_layout(site)
    origin = np.asarray(layout["origin"]["course_local_m"])
    patches = roadside.read_ground(track, files, [origin], radius=23, preview=True, overrides=overrides)[0]
    poses = {}
    for pole in layout["poles"]:
        key = pole["id"]
        x, y, yaw = site.placements[key]
        xy = origin + [x, y]
        shaft, = (corners[..., :3] for part, corners in model
                  if part["pole"] == key and part["material"] == "poles")
        bottom = bus.underside(shaft)
        pose_xy = Pose(np.asarray(pole["base"]), np.r_[xy, 0.], yaw)
        footprint = pose_xy.world(bottom)[..., :2]
        # Interpolate the actual game surface at all footprint vertices and the pole centre.
        ground = [p for p in patches if not p.wall and p.node.startswith(roadside.GROUND_PREFIXES)]
        z = min(roadside.highest_ground(ground, point)[0]
                for point in np.unique(np.vstack((footprint.reshape(-1, 2), xy)), axis=0))
        poses[key] = Pose(pose_xy.source, np.r_[xy, z], yaw)
    return layout, patches, poses


def mesh_batches(site, model, poses):
    batches = {}
    for part, corners in model:
        name = site.prefix + part["material"]
        if part["material"] == "poles":
            name = f"1WALL_{name}"
        batches.setdefault(name, []).append((part, corners, poses[part["pole"]]))
    return batches


def enqueue(manifest, site, batches):
    folder = manifest.root / "textures"
    folder.mkdir(exist_ok=True)
    atlas = site.prefix + "atlas.png"
    shutil.copyfile(site.source / "artwork/signal_atlas.png", folder / atlas)
    for name, parts in sorted(batches.items()):
        material = parts[0][0]["material"]
        if material.startswith("lamp_") or material == "print":
            manifest.add_material(name, texture=f"textures/{atlas}")
        else:
            default = (167, 165, 157) if site.key == "fujidana" else PALETTE["steel"]
            manifest.add_material(name, color=tuple(c / 255 for c in PALETTE.get(material, default)))
        corners = []
        for _, source, pose in parts:
            world = pose.world(source[..., :3])
            normals = source[..., 5:8] @ pose.frame
            corners.append(np.concatenate((world, source[..., 3:5], normals), axis=-1))
        rendered = np.concatenate(corners).reshape(-1, 8)
        values, inv = np.unique(rendered, axis=0, return_inverse=True)
        manifest.add_mesh(roadside.GROUP, name, values[:, :3], inv.reshape(-1, 3), values[:, 3:5],
                          name, normals=values[:, 5:8] @ kn5.C.T, lod_out=bus.LOD[1],
                          cast_shadows=not material.startswith("lamp_"))


def fixtures(site, pole, pose, patches):
    rows = []
    for fixture in pole["fixtures"]:
        key = fixture["id"]
        center = pose.world(fixture["center"])
        azimuth = (fixture["azimuth"] + pose.yaw) % 360
        row = {"id": key, "xy_m": center[:2].tolist(), "z_m": center[2],
               "azimuth_deg": azimuth, "height_from_base_m": center[2] - pose.base[2],
               "arm_m": float(np.linalg.norm(center[:2] - pose.base[:2])),
               "source_arm_m": float(np.linalg.norm(np.asarray(fixture["center"][:2]) - pose.source[:2]))}
        if key in site.crossings:
            name, axis, sign = site.crossings[key]
            stripes = previous.paint_polygons(patches, name)
            if stripes.geom_type != "MultiPolygon":
                raise ValueError(f"{site.key} {key}: {name} の白帯を特定できません")
            edge = max(stripes.geoms, key=lambda p: sign * p.centroid.coords[0][axis])
            row.update(crosswalk=name, crosswalk_end_distance_m=edge.distance(Point(center[:2])))
        else:
            road = [p for p in patches if p.carriageway and
                    len(roadside.support_heights(p.triangles, center[:2]))]
            if road:
                z, name = roadside.highest_ground(road, center[:2])
                row.update(over_road=name, road_clearance_m=center[2] - z)
            else:
                row.update(over_road=None)
        rows.append(row)
    return rows


def obstacles(patches):
    rows = []
    for patch in patches:
        if ((patch.wall and patch.node != "1WALL_s3_signal_poles") or
                patch.node.startswith(("dress_poles_", "dress_wires_", "dress_fence_", "barricade_",
                                       "GUARDRAIL_", "town_curb_")) or patch.node.endswith("_curb")):
            for tri in patch.triangles:
                rows.append((MultiPoint(tri[:, :2]).convex_hull,
                             float(tri[:, 2].min()), float(tri[:, 2].max()), patch.source))
    return rows, STRtree([row[0] for row in rows])


def inspect(site, flat, batches, layout, patches, poses):
    pole_geometry = {}
    pole_rows, lamp_materials = [], set()
    collision_geometry, tree = obstacles(patches)
    closest = None
    min_source = None
    slack = np.inf
    max_error = 0.
    max_edge_error = 0.
    max_normal_error = 0.
    max_uv_error = 0.
    render_count = 0
    for name, parts in sorted(batches.items()):
        node = flat.nodes[name]
        vertices, faces = node.mesh(flat.data)
        actual = kn5_patch.world_vertices(vertices)[faces]
        if flat.materials[node.material] != name or len(actual) != sum(len(src) for _, src, _ in parts):
            raise ValueError(f"{name}: KN5 材質または面数が不一致")
        render_count += bool(flat.data[node.end - 1])
        if name.startswith(site.prefix + "lamp_"):
            lamp_materials.add(node.material)
        start = 0
        for part, src, pose in parts:
            part_slice = slice(start, start + len(src))
            xyz = actual[part_slice]
            verts = vertices[faces[part_slice]]
            start += len(src)
            recovered = pose.local(xyz)
            max_error = max(max_error, float(abs(recovered - src[..., :3]).max()))
            lengths = lambda tri: np.linalg.norm(np.roll(tri, 1, axis=1) - tri, axis=2)
            max_edge_error = max(max_edge_error, float(abs(lengths(xyz) - lengths(src[..., :3])).max()))
            max_normal_error = max(max_normal_error, float(abs(kn5_patch.world_vertices(
                verts[..., 3:6].reshape(-1, 3)).reshape(-1, 3, 3) - src[..., 5:8] @ pose.frame).max()))
            max_uv_error = max(max_uv_error, float(abs(verts[..., 6:8] * [1, -1] + [0, 1] - src[..., 3:5]).max()))
            if part["material"] == "poles":
                pole_geometry[part["pole"]] = xyz
            for tri in xyz:
                hull = MultiPoint(tri[:, :2]).convex_hull
                low, high = tri[:, 2].min(), tri[:, 2].max()
                for i in tree.query(hull.buffer(3)):
                    poly, lo, hi, source = collision_geometry[i]
                    if hi < low or lo > high:
                        continue
                    gap = float(hull.distance(poly))
                    if gap < .0005:
                        raise ValueError(f"{site.key} {part['pole']} {part['name']}: 既存物と接触: {source}")
                    if gap <= 3 and (closest is None or gap < closest):
                        closest, min_source = gap, source
    if max(max_error, max_edge_error) > .0006 or max(max_normal_error, max_uv_error) > 1e-6:
        raise ValueError(f"{site.key}: 保存した形状・法線・UVが承認モデルと不一致")
    if len(lamp_materials) != site.lamps or render_count != len(batches):
        raise ValueError(f"{site.key}: 描画メッシュまたは灯材質数が不一致")
    if site.lamps:
        bundle(site, batches)
    for pole in layout["poles"]:
        key = pole["id"]
        pose = poses[key]
        xy = pose.base[:2]
        near = [p for p in patches if p.node != "1WALL_s3_signal_poles"
                and p.node.startswith((*roadside.GROUND_PREFIXES, "1WALL_"))]
        cropped = []
        for p in near:
            tri = p.triangles
            inside = ((tri[..., :2].min(1) <= xy + 3) & (tri[..., :2].max(1) >= xy - 3)).all(1)
            if inside.any():
                cropped.append(roadside.GroundPatch(p.source, p.material, tri[inside]))
        base = pole_geometry[key]
        contact = bus.verify_contact(key, base, xy, cropped)
        if site.key == "uehara" and "sidewalk" not in contact["ground_source"]:
            raise ValueError(f"{key}: 柱脚が歩道にありません")
        if site.key == "fujidana" and key == "NW":
            heads = {row["id"]: row for row in fixtures(site, pole, pose, patches)}
            if not (heads["V1"]["over_road"] and heads["V4"]["over_road"]):
                raise ValueError("藤棚の背中合わせの車両灯が車道の上にありません")
        delta = xy - pole["course_local_m"]
        pole_rows.append({"id": key, "xy_m": xy.tolist(), "old_xy_m": pole["course_local_m"],
                          "delta_east_m": delta[0], "delta_north_m": delta[1],
                          "delta_xy_m": float(np.linalg.norm(delta)), "clockwise_delta_deg": pose.yaw,
                          "reference_azimuth_deg": (pole["orientation_azimuth"] + pose.yaw) % 360,
                          "pole_height_m": float(np.ptp(base[..., 2])), "source_pole_height_m": pole["height"],
                          "fixtures": fixtures(site, pole, pose, patches), **contact})
    return {"triangles": site.triangles, "render_meshes": render_count, "source_parts": sum(map(len, batches.values())),
            "unique_lamp_materials": len(lamp_materials), "signal_meshes": sorted(batches), "poles": pole_rows,
            "wall_geometry_intersections": 0, "closest_obstacle_within_3m_m": closest, "closest_obstacle": min_source,
            "max_inverse_vertex_error_m": max_error, "max_triangle_edge_error_m": max_edge_error,
            "max_normal_error": max_normal_error, "max_uv_error": max_uv_error}


def build_overlay(work, output, track, files, *, overrides=None, include_crosswalk=True):
    stops, town, road = roadside.sources()
    builds = []
    for site in JUNCTIONS:
        model = read_model(site, work / site.key)
        layout, patches, poses = setup(site, model, track, files, overrides=overrides)
        builds.append((site, mesh_batches(site, model, poses), layout, patches, poses))
    if include_crosswalk:
        from . import s1_crosswalk
        crosswalk = s1_crosswalk.prepare(work, track, files, overrides=overrides)

    def register(manifest):
        for site, batches, *_ in builds:
            enqueue(manifest, site, batches)
        if include_crosswalk:
            s1_crosswalk.enqueue(manifest, *crosswalk[:2])

    path, _, bus_rows = bus.build_asset(work, output, track, files, stops + town, road,
                                       overrides=overrides, enqueue=register)
    with kn5_patch.open_flat(path) as flat:
        reports = {site.key: inspect(site, flat, batches, layout, patches, poses)
                   for site, batches, layout, patches, poses in builds}
        if include_crosswalk:
            reports["crosswalk"] = s1_crosswalk.inspect(flat, *crosswalk[1:])
    return reports, bus_rows
