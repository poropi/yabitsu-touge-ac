"""Place the O10 pole assemblies and conductors using their surveyed connections."""
from collections import defaultdict
from math import ceil

import numpy as np
import shapely
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import landmarks, nagoki_start as start

ASSET = "nagoki_start_pole"
CONTACT_TOL = .025
READBACK_TOL = .001
BUILDING_ANCHORS = {
    "B7": ("seven", "店舗"), "BO": ("office", "body"), "BH": ("bldg", "S3"),
    "BG": ("gas", "主屋根"), "BC": ("se", "gsi1495_m5374"), "SUN": ("se", "gsi1495_m5374"),
}


def transform_xyz(points, transform, shift):
    result = points.copy()
    result[..., :2] = points[..., :2] @ transform + shift
    return result


def direction(node):
    angle = np.radians(90 - node.get("arm_heading", 90))
    return np.array([np.cos(angle), np.sin(angle), 0.])


def sagged(endpoints, sag, stations):
    t = np.linspace(0, 1, stations)[None, :, None]
    paths = endpoints[:, :1] * (1 - t) + endpoints[:, 1:] * t
    paths[..., 2] -= 4 * np.broadcast_to(sag, (len(endpoints),))[:, None] * t[..., 0] * (1 - t[..., 0])
    return paths


def distribution_paths(span, nodes):
    a, b = (nodes[span[key]] for key in ("from", "to"))
    direction_a, direction_b = direction(a), direction(b)
    order_b = 1 if direction_a @ direction_b >= 0 else -1
    index = np.arange(span["count"]) - (span["count"] - 1) / 2

    def terminal(node, key, order):
        h = node["base_z"] + span[key + "_height"]
        vertical = span.get(key + "_vertical_spacing", span.get("vertical_spacing", 0))
        lateral = span.get(key + "_spacing", span["spacing"])
        result = np.r_[node["xy"], h] + np.outer(
            order * index * lateral + span.get(key + "_offset", 0), direction(node))
        result[:, 2] += index * vertical
        return result

    endpoints = np.stack((terminal(a, "from", 1), terminal(b, "to", order_b)), axis=1)
    # Conductor offsets can give two wires in one span different Blender vertex counts.
    return [sagged(pair[None], span["sag"], 1 + max(
        2, min(6, ceil(np.linalg.norm(pair[1, :2] - pair[0, :2]) / 13))))[0]
        for pair in endpoints]


def tower_terminals(tower):
    base = np.r_[tower["xy"], tower["base_z"]]
    anchors = []
    for sign, side in ((1, "positive"), (-1, "negative")):
        levels = tower.get("arm_levels_by_side", {}).get(side, tower["arm_levels"])
        widths = tower.get("arm_half_widths_by_side", {}).get(side, tower["arm_half_widths"])
        for level, width in zip(levels, widths):
            anchors.append(base + direction(tower) * sign * width + [0, 0, level - tower["insulator_drop_m"]])
    return np.array([*anchors, base + [0, 0, tower["height"]]])


def deform_paths(paths, transform, shift, moves):
    result = []
    for path in paths:
        weight = np.linspace(0, 1, len(path))[:, None]
        result.append(transform_xyz(path, transform, shift) + moves[0] * (1 - weight) + moves[1] * weight)
    return np.array(result) if len({len(p) for p in result}) == 1 else result


def closest_points(point, triangles):
    """Closest point on each triangle, including its three edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    n2 = np.einsum("ij,ij->i", n, n)
    projected = point - n * (np.einsum("ij,ij->i", point - a, n) / n2)[:, None]
    edges = np.roll(triangles, -1, axis=1) - triangles
    rel = projected[:, None] - triangles
    inside = (np.einsum("ijk,ik->ij", np.cross(edges, rel), n) >= -1e-10).all(axis=1)
    t = np.einsum("ijk,ijk->ij", point - triangles, edges) / np.einsum("ijk,ijk->ij", edges, edges)
    on_edge = triangles + edges * np.clip(t, 0, 1)[..., None]
    closest = np.argmin(np.linalg.norm(on_edge - point, axis=2), axis=1)
    return np.where(inside[:, None], projected, on_edge[np.arange(len(closest)), closest])


class BuildingFaces:
    """3-D line tests with an XY spatial index that includes vertical walls."""

    def __init__(self, meshes):
        triangles = np.concatenate(list(meshes.values())) if meshes else np.empty((0, 3, 3))
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.triangles = triangles[np.linalg.norm(normals, axis=1) > 1e-9]
        limits = [self.triangles[..., :2].min(axis=1), self.triangles[..., :2].max(axis=1)]
        self.index = shapely.STRtree(shapely.box(*(np.c_[*limits] + [-1e-6, -1e-6, 1e-6, 1e-6]).T))

    def terminal(self, point, radius=5.):
        ids = self.index.query(shapely.Point(point[:2]).buffer(radius))
        if not len(ids):
            return None
        on_shell = closest_points(point, self.triangles[ids])
        distance = np.linalg.norm(on_shell - point, axis=1)
        best = np.argmin(distance)
        return on_shell[best] if distance[best] <= radius else None

    def first_hit(self, path, *, margin=CONTACT_TOL):
        for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
            ray = b - a
            ids = self.index.query(shapely.LineString([a[:2], b[:2]]))
            tri = self.triangles[ids]
            u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            h = np.cross(ray, v)
            det = np.einsum("ij,ij->i", u, h)
            nonparallel = abs(det) > 1e-10
            inv = np.divide(1, det, out=np.zeros_like(det), where=nonparallel)
            offset = a - tri[:, 0]
            c = np.einsum("ij,ij->i", offset, h) * inv
            q = np.cross(offset, u)
            d = q @ ray * inv
            t = np.einsum("ij,ij->i", v, q) * inv
            edge = margin / max(np.linalg.norm(ray), 1e-8)
            hits = (nonparallel & (c >= -1e-8) & (d >= -1e-8) & (c + d <= 1 + 1e-8)
                    & (t >= -1e-8) & (t <= 1 + 1e-8))
            if i == 0:
                hits &= t > edge
            if i == len(path) - 2:
                hits &= t < 1 - edge
            if hits.any():
                return i, float(t[hits].min())
        return None


def contact_height(support, xy, fallback):
    height = support.height(np.asarray(xy).reshape(-1, 2))
    missing = ~np.isfinite(height)
    if missing.any() and fallback is not None:
        height[missing] = fallback(np.asarray(xy).reshape(-1, 2)[missing])
    if not np.isfinite(height).all():
        raise ValueError("名古木の電柱・鉄塔・電線の地面高さが見つかりません")
    return height


def cylinder(position, radius, height, support, fallback):
    angle = np.arange(10) * (2 * np.pi / 10)
    ring = position[:2] + radius * np.c_[np.cos(angle), np.sin(angle)]
    bottom = np.c_[ring, contact_height(support, ring, fallback)]
    top = np.c_[ring, np.full(len(ring), position[2] + height)]
    vertices = np.c_[np.r_[bottom, top], np.zeros((20, 2))]
    i = np.arange(10)
    j = (i + 1) % 10
    faces = np.r_[np.c_[i, j, i + 10], np.c_[j, j + 10, i + 10],
                  np.c_[np.full(8, 10), np.arange(11, 19), np.arange(12, 20)]]
    return vertices[faces]


def fitted_path(path, walls, target):
    result = path.copy()
    result += np.linspace(0, 1, len(result))[:, None] * (target - result[-1])
    hit = walls.first_hit(result)
    if hit is not None:
        i, t = hit
        old = result
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(old, axis=0), axis=1))]
        shortened = np.linspace(0, distance[i] + t * (distance[i + 1] - distance[i]), len(result))
        result = np.column_stack([np.interp(shortened, distance, old[:, j]) for j in range(3)])
    return result


def wall_contact(path, walls, width):
    """Check the conductor centre and both sides of the two thin strips."""
    chord = path[-1] - path[0]
    side = np.cross(chord, [0., 0., 1.])
    side /= np.linalg.norm(side)
    upright = np.cross(chord / np.linalg.norm(chord), side)
    for offset in (np.zeros(3), side, -side, upright, -upright):
        probe = path + offset * width / 2
        hit = walls.first_hit(probe, margin=CONTACT_TOL + width)
        if hit is not None:
            i, t = hit
            return probe[i] + t * (probe[i + 1] - probe[i])
    return None


def avoid_building(path, walls, width, sag):
    """Reduce sag or bow around the edge of a roof while preserving the terminals."""
    if wall_contact(path, walls, width) is None:
        return path, {}
    t = np.linspace(0, 1, len(path))
    blend = 4 * t * (1 - t)
    for lift in np.linspace(.05, sag, max(1, ceil(sag / .05))):
        raised = path.copy()
        raised[:, 2] += blend * lift
        if wall_contact(raised, walls, width) is None:
            return raised, {"reduced_sag_m": float(lift)}
    delta = path[-1, :2] - path[0, :2]
    across = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
    for distance in np.arange(.05, .51, .05):
        for side in (-1, 1):
            shifted = path.copy()
            shifted[:, :2] += (blend * distance * side)[:, None] * across
            if wall_contact(shifted, walls, width) is None:
                return shifted, {"sideways_m": float(distance)}
    return path, {}


def check_wires(geometry, underlay, markers, *, fallback=None):
    minimum = np.inf
    distance = 0.
    points = 0
    for bucket, record in markers.items():
        pieces = [v[f].reshape(-1, 3) for name, (v, f) in geometry.items() if f"_{bucket}_" in name]
        if not pieces:
            raise ValueError(f"架線が書き出しにありません: {bucket}")
        actual = np.unique(np.concatenate(pieces), axis=0)
        expected = np.asarray(record["vertices"])
        deviation = max(cKDTree(expected).query(actual)[0].max(),
                        cKDTree(actual).query(expected)[0].max())
        if deviation > READBACK_TOL:
            raise ValueError(f"架線の頂点が配置からずれました: {bucket} {deviation:.4f} m")
        distance = max(distance, deviation)
        probes = []
        for path in record["paths"]:
            for a, b in zip(np.asarray(path)[:-1], np.asarray(path)[1:]):
                count = max(2, 1 + ceil(np.linalg.norm(b[:2] - a[:2]) / .25))
                probes.append(np.linspace(a, b, count))
        xyz = np.concatenate([actual, *probes])
        clearance = xyz[:, 2] - contact_height(underlay, xyz[:, :2], fallback)
        minimum = min(minimum, float(clearance.min()))
        points += len(clearance)
        # Centreline samples include a margin for the small wire cross section.
        if clearance.min() < .025:
            raise ValueError(f"架線が地面に近すぎます: {bucket} {clearance.min():.3f} m")
    return {"wires": len(markers), "ground_points": points,
            "min_ground_clearance_m": minimum, "max_vertex_error_m": distance}


def build(ground, render_support, options, signal_offsets, building_meshes):
    source = start.asset_source("pole")
    asset = start.read(source / "asset.json")
    layout = start.read(source / asset["placement"])
    signal_layout = start.read(start.asset_source("signal") / "layout.json")
    signal_poles = {row["id"]: row for row in signal_layout["poles"]}
    signal_shift, signal_transform = start.frame(start.read(start.asset_source("signal") / "asset.json"))
    index = start.read(landmarks.DIR / ASSET / "index.json")
    shift, transform = start.frame({"origin": asset["origin"], "axes": layout["axis"]})
    poles = {row["id"]: row for row in layout["poles"] + layout["anchors"]}
    towers = {row["id"]: row for row in layout["towers"]}
    bases = {row["id"]: row for row in asset["physics"]["pole_bases"]}
    braces = defaultdict(list)
    for row in asset["physics"]["brace_feet"]:
        braces[row["pole"]].append(row)
    district = {key: tri for key, tri in building_meshes.items() if key[0] != "signal"}
    walls = BuildingFaces(district)
    terminals = {key: BuildingFaces({group: district[group]}) for key, group in BUILDING_ANCHORS.items()}
    lod = options["lod_m"]
    terrain = ground.terrain
    parts = []
    report = {"poles": {}, "collision": [], "road_overlap": [], "signal_alignment": {},
              "terminals": {}, "lod_m": lod, "wire_penetrations": [], "clearance_adjustments": {}}
    moves = {}
    for key, row in (poles | towers).items():
        xy = np.array(row["xy"]) @ transform + shift
        z = contact_height(render_support, xy[None], terrain)[0]
        move = np.array([0., 0., z - row["base_z"]])
        if key in ("NW1", "WU") or row.get("kind") == "O07":
            other = signal_poles[key]
            matched_xy = np.asarray(other["xy"]) @ signal_transform + signal_shift
            mismatch_xy = float(np.linalg.norm(xy - matched_xy))
            if mismatch_xy > .002:
                raise ValueError(f"O07 と O10 の柱芯が違います: {key}")
            matched_z = signal_offsets[key] + other["base_z"]
            move = np.r_[matched_xy - xy, matched_z - row["base_z"]]
            report["signal_alignment"][key] = {
                "source_xy_delta_m": mismatch_xy,
                "xy_delta_m": float(np.linalg.norm(xy + move[:2] - matched_xy)),
                "z_delta_m": abs(float(row["base_z"] + move[2] - matched_z)),
            }
        if row.get("kind") == "mast_extension":
            attachment = np.r_[xy, z + row["start_height"]]
            sign = BuildingFaces({key: tri for key, tri in district.items() if key == ("office", "sign")})
            target = sign.terminal(attachment, 1.)
            if target is None:
                raise ValueError("事務所看板の引込管 OS の固定位置が見つかりません")
            move += target - attachment
            report["terminals"][key] = {"move_m": (target - attachment).tolist()}
        moves[key] = move
        if key in bases or key in towers or row.get("kind") == "mast_extension":
            report["poles"][key] = {"label": row["label"], "xy": (xy + move[:2]).tolist(),
                                    "z_m": float(row["base_z"] + move[2]), "dz_m": float(move[2])}
    wire_records = {}
    for span in layout["spans"]:
        old = distribution_paths(span, poles)
        a, b = span["from"], span["to"]
        world = deform_paths(old, transform, shift, [moves[a], moves[b]])
        anchored = poles[b].get("kind") == "building"
        width = span.get("width_m", asset["wire_geometry"]["width_m"][span["kind"]])
        new = []
        for number, before in enumerate(world, 1):
            after = before
            if anchored:
                target = terminals[b].terminal(before[-1], 6. if b == "BG" else 5.)
                if target is None:
                    raise ValueError(f"引込先の建物表面が見つかりません: {span['id']} {b}")
                after = fitted_path(before, walls, target)
                near = terminals[b].terminal(after[-1], CONTACT_TOL)
                if near is None:
                    raise ValueError(f"別の構造物が引込先との間にあります: {span['id']} {b}")
                report["terminals"][f"{span['id']}/{number}"] = {
                    "anchor": b, "move_from_ground_fit_m": (after[-1] - before[-1]).tolist()}
            after, adjustment = avoid_building(after, walls, width, span["sag"])
            new.append(after)
            if adjustment:
                report["clearance_adjustments"][f"{span['id']}/{number}"] = adjustment
            contact = wall_contact(after, walls, width)
            if contact is not None:
                report["wire_penetrations"].append({"span": span["id"], "wire": number,
                                                    "xyz": contact.tolist()})
        wire_records[span["id"]] = old, new
    power = {}
    for span in layout["tower_spans"]:
        a, b = span["from"], span["to"]
        endpoints = np.stack([tower_terminals(towers[a]), tower_terminals(towers[b])], axis=1)
        sag = span["sag"] * np.r_[np.ones(len(endpoints) - 1), .78]
        old = sagged(endpoints, sag, 7)
        power[f"{a}–{b}"] = old, deform_paths(old, transform, shift, [moves[a], moves[b]])
    for ext in layout.get("tower_view_extensions", []):
        identifier = ext["from"]
        heading = np.radians(ext["heading"])
        chord = ext["length"] * np.array([np.sin(heading), np.cos(heading), 0])
        terminals = tower_terminals(towers[identifier])
        sag = ext["sag"] * np.r_[np.ones(len(terminals) - 1), .78]
        old = sagged(np.stack([terminals, terminals + chord], axis=1), sag, 7)
        power[f"視野端 {identifier}"] = old, deform_paths(
            old, transform, shift, [moves[identifier], moves[identifier]])
    accessories = {}
    for item in layout.get("inline_equipment", []):
        span, = (s for s in layout["spans"] if s["kind"] == item["kind"] and
                 {s["from"], s["to"]} == {item["near"], item["far"]})
        old, new = (paths[0] for paths in wire_records[span["id"]])
        if item["near"] == span["to"]:
            old, new = old[::-1], new[::-1]
        accessories[item["id"]] = (old[:2], new[:2], item["distance_m"])
    markers = {"wires": {}}
    collisions = set()
    materials_used = set()
    for row in index["parts"]:
        name, material = row["object"], row["material"]
        vertices, faces, uv = landmarks.load(ASSET, row["name"], uv_top=False)
        xyz = transform_xyz(vertices, transform, shift)
        foot = None
        distance = lod["pole"]
        if row["collection"].startswith("柱 ") or name.startswith("鉄塔 "):
            key = row["collection"].split()[1] if row["collection"].startswith("柱 ") else name.split()[1]
            xyz += moves[key]
            if key in towers:
                distance = lod["tower"]
            bucket = f"pole_{key}"
            if name.startswith(("柱体 ", "斜柱 ", "鉄塔 ")) and poles.get(key, {}).get("kind") != "mast_extension":
                base = (poles | towers)[key]["base_z"]
                relative = vertices[:, 2] - base
                foot = relative <= .05
                xyz[foot, 2] = contact_height(render_support, xyz[foot, :2], terrain)
            if name.startswith("柱体 ") and key in bases and key not in collisions:
                collisions.add(key)
                for number, body in enumerate([bases[key], *braces[key]]):
                    identifier = f"{key}_brace_{number}" if number else key
                    xy = np.asarray(body["xy"]) @ transform + shift + moves[key][:2]
                    root = shapely.Point(xy).buffer(body["radius_m"])
                    if root.intersects(ground.road_guard):
                        report["road_overlap"].append(identifier)
                    else:
                        z = contact_height(render_support, xy[None], terrain)[0]
                        cylinder_tri = cylinder(np.r_[xy, z], body["radius_m"], body["height_m"],
                                                render_support, terrain)
                        parts.append((0, f"pole_collision_{identifier}", material, "1WALL_", cylinder_tri, None))
                        report["collision"].append(identifier)
        elif name.startswith(("架線 ", "送電線 ")):
            if name.startswith("架線 "):
                key = name.split()[1]
                old, new = wire_records[key]
                distance = lod["wire"]
            else:
                key = name.split(" ", 1)[1]
                old, new = power[key]
                key = key.replace("–", "_").replace("視野端 ", "end_")
                distance = lod["transmission"]
            bucket = f"wire_{key}"
            error, nearest = cKDTree(np.concatenate(old)).query(vertices)
            if error.max() > .09:
                raise ValueError(f"O10 の架線の頂点が元の接続と一致しません: {name}")
            xyz += (np.concatenate(new) - transform_xyz(np.concatenate(old), transform, shift))[nearest]
            if name.startswith("送電線 "):
                for number, path in enumerate(new, 1):
                    contact = wall_contact(path, walls, asset["wire_geometry"]["width_m"]["transmission"])
                    if contact is not None:
                        report["wire_penetrations"].append({"span": key, "wire": number,
                                                            "xyz": contact.tolist()})
            record = markers["wires"].setdefault(bucket, {"paths": [p.tolist() for p in new], "vertices": []})
            record["vertices"].extend(np.unique(xyz[faces].reshape(-1, 3), axis=0).tolist())
        elif name.startswith("継ぎ筒 "):
            old, new, from_end = accessories[name.split(" ", 1)[1]]
            original = transform_xyz(old, transform, shift)
            u, v = original[1] - original[0], new[1] - new[0]
            u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
            angle = np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))
            cross = np.cross(u, v)
            rotation = Rotation.from_rotvec(cross * (angle / np.linalg.norm(cross))) if angle > 1e-10 else Rotation.identity()
            xyz = new[0] + v * from_end + rotation.apply(xyz - (original[0] + u * from_end))
            bucket = "wire_sleeve"
            distance = lod["wire"]
        else:
            raise ValueError(f"O10 の配置部品が判別できません: {name}")
        parts.append((distance, bucket, material, "", np.c_[xyz, uv][faces],
                      None if foot is None else foot[faces]))
        materials_used.add(material)
    if collisions != bases.keys() or len(markers["wires"]) != len(wire_records) + len(power):
        raise ValueError("O10 の柱と架線の指定が NPZ に揃っていません")
    if report["wire_penetrations"]:
        raise ValueError(f"架線が建物を横切ります: {report['wire_penetrations']}")
    report["materials_used"] = sorted(materials_used)
    report["source_triangles"] = sum(len(tri) for _, _, _, kind, tri, _ in parts if not kind)
    report["triangles"] = report["source_triangles"]
    report["two_sided_materials"] = [m for m in report["materials_used"] if index["materials"][m]["two_sided"]]
    report["physics_triangles"] = sum(len(tri) for _, _, _, kind, tri, _ in parts if kind == "1WALL_")
    report["conductor_count"] = sum(len(row["paths"]) for row in markers["wires"].values())
    return parts, report, markers
