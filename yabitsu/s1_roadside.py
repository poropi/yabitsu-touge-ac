"""Placement and surgical replacement of the S1 (data section s3) roadside signs."""
from dataclasses import dataclass, replace
from pathlib import Path
import json
import re
import struct

import numpy as np

from . import config, geo, kn5, kn5_patch, side_roads, town_objects
from .crosssection import Section

GROUP = "yabitsu_s1_roadside"
FILENAME = GROUP + ".kn5"
LEGACY_FILES = {"yabitsu_main.kn5": ("s3_obj", 17), "yabitsu_nagoki.kn5": ("town_obj", 2)}
LEGACY_FACES = {"sign_bus": 4, "pole_grey": 16, "stone": 10}
GROUND_PREFIXES = ("1ROAD_", "1GRASS_", "scenery_road_", "town_lot_", "ngstart_floor_")
DRIVING_SURFACE = re.compile(r"^(1ROAD_(s1_\d|s1_mouth|s1_pad|town_carriageway|side_stub|split_\d)|scenery_road_)")
MODEL_LINE = re.compile(rb"(?mi)^FILE\s*=\s*([^\r\n]+\.kn5)[ \t]*\r?$")
SECTION_LINE = re.compile(rb"(?mi)^\[MODEL_(\d+)\][ \t]*\r?$")


@dataclass(frozen=True)
class SurveyPosition:
    s_m: float
    lat_m: float
    surface: str
    edge: str
    source: str


@dataclass(frozen=True)
class Stop:
    key: str
    name: str
    xy: np.ndarray
    old_facing: float | None = None
    survey: SurveyPosition | None = None
    shape: str = "white_lily"


@dataclass(frozen=True)
class GroundPatch:
    source: str
    material: str
    triangles: np.ndarray

    @property
    def node(self):
        return self.source.split("/")[-1]

    @property
    def wall(self):
        return self.node.startswith(("1WALL_", "GUARDRAIL_"))

    @property
    def carriageway(self):
        return bool(DRIVING_SURFACE.match(self.node))

    @property
    def surface_kind(self):
        if self.carriageway:
            return "road"
        if self.node.startswith(("1ROAD_track_sidewalk", "1ROAD_town_sidewalk",
                                 "1ROAD_s1_sidewalk", "1ROAD_s1_walk")):
            return "shoulder" if self.material == "asphalt" else "sidewalk"
        if self.node.startswith("1ROAD_s1_gutter"):
            return "gutter"
        return "other"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources():
    manual = config.DATA_MANUAL
    spec = read_json(manual / "s1_roadside.json")
    if spec["kn5"] != FILENAME:
        raise ValueError("S1 バス停の置換先が不一致")
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    objects = read_json(manual / "s3_objects.json")["objects"]
    originals = {o["osm_id"]: o for o in objects if o["kind"] == "bus_stop" and o.get("replacement") == GROUP}
    s3_ids = spec["s3_osm_bus_stops"]
    if len(s3_ids) != 17 or len(originals) != 17 or originals.keys() != set(s3_ids):
        raise ValueError("s3 バス停の置換指定が不一致")
    road_stops = []
    for i, obj in enumerate(town_objects.off_road([originals[key] for key in s3_ids], section), 1):
        name = re.fullmatch(r"バス停「(.+)」（OSM）", obj["note"]).group(1)
        road_stops.append(Stop(f"s3_{i:02d}", name, town_objects._xy(obj["points"][0]), obj["facing_deg"]))
    ids = spec["nagoki_osm_bus_stops"]
    elements = {e["id"]: e for e in side_roads.load_elements() if e["type"] == "node" and e["id"] in ids}
    if len(set(ids)) != 2 or len(elements) != 2:
        raise ValueError("町のバス停 ID が不一致")
    town_stops = []
    for osm_id in ids:
        e = elements[osm_id]
        if e["tags"].get("highway") != "bus_stop" or e["tags"].get("name") != "落合入口":
            raise ValueError(f"町のバス停の名称・種別が不一致: {osm_id}")
        town_stops.append(Stop(f"osm_{osm_id}", e["tags"]["name"], np.array(geo.to_local(e["lat"], e["lon"]))))
    positions = spec["positions"]
    if positions.keys() != {stop.key for stop in road_stops + town_stops}:
        raise ValueError("バス停の調査地点と旧標識の ID が一致しません")

    def with_survey(stop):
        row = positions[stop.key]
        s, lat = row["s_m"], row["lat_m"]
        if (not np.isfinite([s, lat]).all() or not section.s[0] <= s <= section.s[-1]
                or lat == 0 or row["surface"] not in {"sidewalk", "shoulder"}
                or row["edge"] not in {"road", "outer", "any"}):
            raise ValueError(f"{stop.key}: 調査位置の指定が不正です")
        return replace(stop, survey=SurveyPosition(s, lat, row["surface"], row["edge"], spec["survey"]),
                       shape=row["shape"])

    return list(map(with_survey, road_stops)), list(map(with_survey, town_stops)), section


def station_frame(section, station):
    """Return the center and tangent of the survey's piecewise-linear station."""
    i = np.clip(np.searchsorted(section.s, station, side="right") - 1, 0, len(section.s) - 2)
    start = np.array([section.x[i], section.y[i]])
    leg = np.array([section.x[i + 1], section.y[i + 1]]) - start
    fraction = (station - section.s[i]) / (section.s[i + 1] - section.s[i])
    return start + fraction * leg, leg / np.linalg.norm(leg)


def approach(road, xy):
    """Front normal points towards incoming vehicles in the lane adjacent to the stop."""
    start = road[:-1]
    legs = np.diff(road, axis=0)
    norm2 = np.einsum("ij,ij->i", legs, legs)
    along = np.einsum("ij,ij->i", xy - start, legs) / np.maximum(norm2, 1e-12)
    delta = xy - (start + np.clip(along, 0, 1)[:, None] * legs)
    dist2 = np.einsum("ij,ij->i", delta, delta)
    i = np.argmin(np.where(norm2 > 1e-12, dist2, np.inf))
    tangent = legs[i] / np.sqrt(norm2[i])
    side = np.dot(delta[i], [-tangent[1], tangent[0]])
    if not np.isfinite(tangent).all() or abs(side) < .01:
        raise ValueError(f"左側通行の進入方向を特定できません: {xy}")
    return -np.sign(side) * tangent


def _legacy_shapes(xy, z, heading):
    normal = np.array([-heading[1], heading[0]])
    center = xy + .05 * heading
    a, b = center - .25 * normal, center + .25 * normal
    front = town_objects._quad(a, b, z + 1.7, z + 2.2)
    back = town_objects._quad(b - .1 * heading, a - .1 * heading, z + 1.7, z + 2.2)
    return {
        "sign_bus": town_objects._merge([front, back]),
        "pole_grey": town_objects._prism(xy, .04, z, z + 2.2),
        "stone": town_objects._box(xy, heading, .4, .4, z, z + .15),
    }


def _matched_faces(triangles, candidate, expected):
    # Compare unordered corners but require a unique triangle for every expected triangle.
    nearby = triangles[candidate]
    deltas = abs(expected[:, None, :, None, :] - nearby[None, :, None, :, :])
    corners = (deltas <= [.002, .002, .020]).all(axis=-1)
    matches = corners.any(axis=2).all(axis=2) & corners.any(axis=3).all(axis=2)
    if not (matches.sum(1) == 1).all() or (matches.sum(0) > 1).any():
        return None
    return candidate[np.argmax(matches, axis=1)]


def legacy_edits(flat, prefix, stops):
    meshes = {}
    for material in LEGACY_FACES:
        name = f"{prefix}_{material}"
        node = flat.nodes.get(name)
        if node is None or flat.materials[node.material] != material:
            raise ValueError(f"旧標識の部品または材質がありません: {name}")
        vertices, faces = node.mesh(flat.data)
        triangles = kn5_patch.world_vertices(vertices)[faces]
        meshes[material] = (node, faces, triangles, np.zeros(len(faces), dtype=bool))
    bases = {}
    for stop in stops:
        near = {m: np.flatnonzero((np.linalg.norm(value[2][..., :2] - stop.xy, axis=2) < .30).all(1))
                for m, value in meshes.items()}
        board = meshes["sign_bus"][2][near["sign_bus"]]
        if len(board) != LEGACY_FACES["sign_bus"]:
            raise ValueError(f"旧標識の板が4面に一致しません: {stop.key} {stop.name}")
        z = float(board[..., 2].min() - 1.7)
        if stop.old_facing is None:
            a, b, c = board[0]
            edge_normal = np.cross(b - a, c - a)[:2]
            inferred = edge_normal / np.linalg.norm(edge_normal)
            headings = (inferred, -inferred)
        else:
            headings = (town_objects._heading(stop.old_facing),)
        for heading in headings:
            selected = {}
            for material, (verts, faces, _) in _legacy_shapes(stop.xy, z, heading).items():
                ids = _matched_faces(meshes[material][2], near[material], verts[kn5._triangles(faces)])
                if ids is None or meshes[material][3][ids].any():
                    break
                selected[material] = ids
            if len(selected) == len(LEGACY_FACES):
                break
        else:
            raise ValueError(f"旧標識の形状・面数が不一致: {stop.key} {stop.name}")
        for material, ids in selected.items():
            meshes[material][3][ids] = True
        bases[stop.key] = float(meshes["stone"][2][selected["stone"], :, 2].min())
    counts = {material: int(mesh[-1].sum()) for material, mesh in meshes.items()}
    if counts != {material: count * len(stops) for material, count in LEGACY_FACES.items()}:
        raise ValueError(f"旧標識の面数が不一致: {counts}")
    edits = {node.name: kn5_patch.indices_payload(flat, node, faces[~mask])
             for node, faces, _, mask in meshes.values()}
    return edits, bases, counts


def support_heights(triangles, xy, *, upward=True):
    """Vertical ray intersections, retaining triangle winding and interpolated Z."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    ok = area > 1e-9 if upward else area < -1e-9
    a, ab, ac, area = a[ok], ab[ok], ac[ok], area[ok]
    dx, dy = (np.asarray(xy) - a[:, :2]).T
    u = (dx * ac[:, 1] - dy * ac[:, 0]) / area
    v = (ab[:, 0] * dy - ab[:, 1] * dx) / area
    inside = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    return (a[:, 2] + u * ab[:, 2] + v * ac[:, 2])[inside]


def highest_ground(patches, xy):
    candidates = []
    for patch in patches:
        heights = support_heights(patch.triangles, xy)
        if len(heights):
            candidates.append((float(heights.max()), patch.source))
    if not candidates:
        raise ValueError(f"ゲームの地面・歩道に接地面がありません: {xy}")
    return max(candidates)


def read_ground(track, files, points, *, radius=1.0, preview=False, overrides=None):
    """Read small neighborhoods out of the same visible KN5s registered in the INIs."""
    points = np.asarray(points)
    patches = [[] for _ in points]
    for filename in files:
        path = (overrides or {}).get(filename, track / filename)
        with kn5_patch.open_flat(path) as flat:
            for node in flat.nodes.values():
                ground = node.name.startswith((*GROUND_PREFIXES, "1WALL_", "GUARDRAIL_"))
                if preview:
                    ground |= node.name.startswith(("LINES_", "town_curb_", "visual_LINES_", "dress_poles_",
                                                    "dress_wires_", "barricade_", "GUARDRAIL_"))
                    ground |= node.name.startswith("dress_fence_") or node.name.endswith("_curb")
                if not ground or not node.sphere or not flat.data[node.vertices_at - 6] or not flat.data[node.end - 1]:
                    continue
                # Ground nodes are in world coordinates. The saved sphere is in AC coordinates.
                cx, _, neg_y, bound = node.sphere
                indices = np.flatnonzero(np.linalg.norm(points - [cx, -neg_y], axis=1) <= bound + radius * 1.415)
                if not len(indices):
                    continue
                vertices, faces = node.mesh(flat.data)
                triangles = kn5_patch.world_vertices(vertices)[faces]
                lower = triangles[:, :, :2].min(1)
                upper = triangles[:, :, :2].max(1)
                for i in indices:
                    include = ((lower <= points[i] + radius) & (upper >= points[i] - radius)).all(1)
                    if include.any():
                        patches[i].append(GroundPatch(f"{filename}/{node.name}", flat.materials[node.material],
                                                      triangles[include]))
    return patches


def model_files(raw):
    return [m.decode("ascii") for m in MODEL_LINE.findall(raw)]


def add_model(raw):
    if FILENAME.lower() in [name.lower() for name in model_files(raw)]:
        raise ValueError(f"モデル登録済み: {FILENAME}")
    ids = [int(num) for num in SECTION_LINE.findall(raw)]
    if not ids or len(ids) != len(set(ids)) or len(ids) != len(model_files(raw)):
        raise ValueError("モデル INI の登録番号またはファイル指定が不正です")
    sep = b"\r\n" if b"\r\n" in raw else b"\n"
    if not raw.endswith(sep):
        raw += sep
    return raw + sep.join([b"", f"[MODEL_{max(ids) + 1}]".encode(), f"FILE={FILENAME}".encode(),
                          b"POSITION=0,0,0", b"ROTATION=0,0,0", b""])


def mesh_lod(data, node):
    return struct.unpack_from("<ff", data, node.end - 25)
