"""Identify original parts of Nagoki from the reviewed locations and the saved KN5."""
from collections import Counter, defaultdict
from contextlib import nullcontext

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from . import buildings, config, house_kit, kn5, kn5_patch, nagoki, nagoki_start as start, town_objects
from .crosssection import Section
from .nagoki_surface import AREA_EPS, SurfaceStack, above, surface

XY_BOUNDS = (1220, -5590, 1665, -5140)
SUPPORT_BOUNDS = (1180, -5590, 1665, -5140)
TOL_M = .002


def nearby(node, bounds=XY_BOUNDS):
    if not node.sphere:
        return False
    x, _, z, radius = node.sphere
    x0, y0, x1, y1 = bounds
    return x + radius >= x0 and x - radius <= x1 and -z + radius >= y0 and -z - radius <= y1


def tris(flat, node):
    v, f = node.mesh(flat.data)
    return kn5_patch.world_vertices(v)[f]


def support(package, *, patched_town=None, rebuilt=None, town=None):
    surfaces = defaultdict(list)
    x0, y0, x1, y1 = SUPPORT_BOUNDS
    for filename in (f"{config.TOWN_GROUP}.kn5", "yabitsu_main.kn5"):
        mapped = (nullcontext(patched_town) if patched_town is not None and filename == f"{config.TOWN_GROUP}.kn5"
                  else kn5_patch.open_flat(rebuilt[filename] if rebuilt and filename in rebuilt else package / filename))
        with mapped as flat:
            for n in flat.nodes.values():
                if not nearby(n, SUPPORT_BOUNDS):
                    continue
                name = n.name
                if name.startswith(("1ROAD_town_sidewalk", "1ROAD_s1_sidewalk", "1ROAD_s1_walk", "1ROAD_track_sidewalk")):
                    kind = "walk"
                elif name.startswith(("town_lot_", "town_curb", "1ROAD_i06_seven", "i06_curb")):
                    kind = "lot"
                elif name.startswith(("1ROAD_",)):
                    kind = "road"
                elif name.startswith(("1GRASS_", "mtsplit_s1_terrain", "TERRAIN_MID", "TERRAIN_FAR")):
                    kind = "terrain"
                else:
                    continue
                ts = tris(flat, n)
                low, high = ts.min(1), ts.max(1)
                selected = (high[:, 0] >= x0) & (low[:, 0] <= x1) & (high[:, 1] >= y0) & (low[:, 1] <= y1)
                if selected.any():
                    surfaces[kind].append(ts[selected])
                    if kind == "walk" and not name.endswith("_i03_hidden"):
                        surfaces["visible_walk"].append(ts[selected])
                    if name.startswith("1GRASS_"):
                        surfaces["grass_physics"].append(ts[selected])
    if town is None:
        sec = Section.load_json(config.DATA_PROCESSED / "track_section.json")
        town = nagoki.load_town(sec)
    actual = surface(surfaces["terrain"])
    def ground(x, y):
        height = actual.height(np.column_stack([x, y]))
        return np.where(np.isfinite(height), height, town.ground.z(x, y))
    return start.Ground(*(np.concatenate(surfaces[c]) for c in ("road", "walk", "lot")), ground,
                        actual, surface(surfaces["grass_physics"]),
                        visible_walk=surface(surfaces["visible_walk"]).tri), town


def original_buildings(town, spec):
    selected = set(spec["replacement_buildings"])
    original = nagoki.load_buildings()
    if selected - {b.id for b in original}:
        raise ValueError("旧建物のIDが変わりました")
    kit, rest, line, road = house_kit.split(original, town.sec)
    avoid = town.paved_avoid()
    for b in kit:
        if b.id in selected:
            parts, _ = house_kit.house_meshes([b], town.ground.z, road, near_line=line, avoid=avoid)
            yield b.id, parts
    for b in rest:
        if b.id in selected:
            yield b.id, buildings.building_meshes([b], town.ground.z, avoid)


def original_signals(town, spec):
    positions = start.to_xy(list(spec["old_poles"].values()))
    chosen = []
    for signal in town.signals():
        pt = start.to_xy([signal["at"]])[0]
        if np.min(np.linalg.norm(positions - pt, axis=1)) < .02:
            chosen.append(signal)
    if len(chosen) != len(positions):
        raise ValueError("旧信号の位置が変わりました")
    return town_objects.signal_meshes(chosen, town.ground.z)


def signatures(parts, by_mesh=False):
    out = defaultdict(list)
    for identifier, meshes in parts:
        for name, v, f, uv, mat, render in meshes:
            q = v[kn5._triangles(f)]
            out[name if by_mesh else mat].extend((identifier, triangle) for triangle in q)
    return out


def match(triangles, signature):
    """Match triangles by corners, checking nearest-centroid candidates individually."""
    source = np.array([tri for _, tri in signature])
    tree = cKDTree(source.mean(1))
    hits = tree.query_ball_point(triangles.mean(1), TOL_M)
    removed = set()
    owners = Counter()
    for j, candidates in enumerate(hits):
        q = triangles[j]
        for k in candidates:
            distances = np.linalg.norm(q[:, None] - source[k], axis=2)
            if np.max(distances.min(0)) <= TOL_M and np.max(distances.min(1)) <= TOL_M:
                removed.add(j)
                owners[signature[k][0]] += 1
                break
    return np.array(sorted(removed), int), owners


def select_lots(shapes, spec):
    lots = start.read(config.DATA_MANUAL / "s3_lots.json")
    existing = [Polygon(start.to_xy(lots["lots"][i])).buffer(0) for i in spec["replacement_lots"]]
    # The store's old lot is the manual lot around the shop and the old parking stripes.
    store = shapes["seven_lot"]
    store_lots = [Polygon(start.to_xy(row)).buffer(0) for row in lots["lots"]]
    overlaps = [(i, p.intersection(store).area) for i, p in enumerate(store_lots)]
    index, area = max(overlaps, key=lambda q: q[1])
    if area < 100:
        raise ValueError("セブン旧敷地の対応が変わりました")
    existing.append(store_lots[index])
    return shapely.union_all(existing).intersection(shapes["lots"]).buffer(0), [*spec["replacement_lots"], index]


def clip_edit(flat, node, cut):
    v, f = node.mesh(flat.data)
    data = np.c_[kn5_patch.world_vertices(v), v[:, 3:]]
    triangles = data[f]
    if cut.is_empty:
        return None, 0
    used = start.clip_triangles(triangles, cut, difference=True)
    if len(used) == len(triangles) and np.array_equal(used, triangles):
        return None, 0
    if not len(used):
        return b"", len(triangles)
    vals, indices = np.unique(used.astype("<f4").reshape(-1, 11), axis=0, return_inverse=True)
    if len(vals) > 65535:
        raise ValueError(f"{node.name}: 65,535頂点を超えました")
    xyz = vals[:, [0, 2, 1]] * [1, 1, -1]
    vnew = np.c_[xyz, vals[:, 3:]]
    polys = shapely.polygons(triangles[..., :2])
    degenerate = shapely.area(polys) <= 1e-9
    retained = shapely.disjoint(polys, cut)
    retained[degenerate] = shapely.disjoint(shapely.linestrings(triangles[degenerate, :, :2]), cut)
    before = Counter(t.astype("<f4").tobytes() for t in triangles[retained])
    after = Counter(t.astype("<f4").tobytes() for t in used)
    if before - after:
        raise ValueError(f"{node.name}: 範囲外の三角形が変化しました")
    return kn5_patch.indices_payload(flat, node, indices.reshape(-1, 3), vnew), int((~retained).sum())


def covered_faces(original, replacement, gap):
    """Find whole old triangles covered by a higher support."""
    covered = np.zeros(len(original), dtype=bool)
    if replacement is None or not len(replacement.tri):
        return covered
    polygons = shapely.polygons(original[..., :2])
    shadows = replacement.tree.query(polygons, predicate="intersects")[0]
    support = SurfaceStack(replacement)
    for i in np.unique(shadows):
        if polygons[i].area <= AREA_EPS:
            continue
        area = sum(above(cell, new, original[i], gap).area
                   for cell, new in support.cells(original[i]))
        if area >= polygons[i].area - AREA_EPS:
            covered[i] = True
    return covered


def covered_walk_edit(flat, node, replacement):
    """Only remove complete old faces with higher replacement physics everywhere."""
    v, f = node.mesh(flat.data)
    covered = covered_faces(kn5_patch.world_vertices(v)[f], replacement, .001)
    count = int(covered.sum())
    return (kn5_patch.indices_payload(flat, node, f[~covered]), count) if count else (None, 0)


def hide_covered_floors(flat, floors, edits):
    """Keep old sidewalk contact faces, and stop drawing fully covered old surfaces."""
    additions, report = {}, {}
    for name, node in flat.nodes.items():
        walk = name.startswith("1ROAD_town_sidewalk")
        if not (walk or name.startswith("town_lot_")) or not node.index_count:
            continue
        if name in edits and not edits[name]:
            continue
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)[f]
        covered = covered_faces(xyz, floors, .001)
        if not covered.any():
            continue
        if name in edits:
            raise ValueError(f"{name}: 旧歩道の描画と当たりの編集対象が重なりました")
        edits[name] = kn5_patch.indices_payload(flat, node, f[~covered])
        if walk:
            hidden = name + "_i03_hidden"
            additions[hidden] = kn5_patch.invisible_mesh(flat, node, f[covered], hidden)
        area = shapely.area(shapely.polygons(xyz[covered, :, :2])).sum()
        report[name] = {"triangles": int(covered.sum()), "area_m2": float(area)}
    return edits, additions, report


def changes(flat, town, spec, shapes, *, original=None, keep_lanes=False):
    match_flat, match_town = original or (flat, town)
    signal = signatures([("O07 legacy", original_signals(match_town, spec))], by_mesh=True)
    source = list(original_buildings(match_town, spec))
    bldg = signatures(source)
    cut_lots, lots = select_lots(shapes, spec)
    paint = shapes["road"].union(shapes["walks"]).buffer(.20)
    removed, edits, owners = {}, {}, Counter()
    for name, n in flat.nodes.items():
        if not nearby(n):
            continue
        if name in spec["old_objects"]:
            edits[name] = b""
            removed[name] = n.index_count // 3
            continue
        if name in signal or "bld" in name and flat.materials[n.material] in bldg:
            sig = signal[name] if name in signal else bldg[flat.materials[n.material]]
            found, belonging = match(tris(match_flat, match_flat.nodes[name]), sig)
            owners.update(belonging)
            if len(found):
                _, f = n.mesh(flat.data)
                edits[name] = kn5_patch.indices_payload(flat, n, np.delete(f, found, axis=0))
                removed[name] = len(found)
            continue
        if name.startswith("LINES_town_lot_"):
            cut = cut_lots
        elif name.startswith("1ROAD_town_sidewalk"):
            payload, count = covered_walk_edit(flat, n, shapes.get("replacement_physics"))
            if payload is not None:
                edits[name], removed[name] = payload, count
            continue
        elif name.startswith("LINES_town_"):
            if keep_lanes and name.startswith("LINES_town_000"):
                continue
            cut = paint
        else:
            continue
        payload, count = clip_edit(flat, n, cut)
        if payload is not None:
            edits[name], removed[name] = payload, count
    if spec["old_objects"] and set(spec["old_objects"]) - edits.keys():
        raise ValueError("旧看板・柵の一部がありません")
    signal_expected = sum(map(len, signal.values()))
    # The 2-sided head material can add reverse triangles in the installed KN5.
    if not signal_expected <= owners.pop("O07 legacy", 0) <= signal_expected * 2:
        raise ValueError("対象の旧信号の面を照合できません")
    definitions = Counter(identifier for entries in bldg.values() for identifier, _ in entries)
    missing = {identifier: (definitions[identifier], owners[identifier])
               for identifier in spec["replacement_buildings"]
               if not 0 < definitions[identifier] <= owners[identifier] <= definitions[identifier] * 2}
    if missing:
        raise ValueError(f"旧建物の面を照合できません: {missing}")
    return edits, {"nodes": removed, "buildings": dict(owners), "lots": lots}


def night_changes(flat, town, spec):
    building_parts = list(original_buildings(town, spec))
    windows = [v[kn5._triangles(f)] for _, parts in building_parts for n, v, f, uv, m, r in parts
               if m in ("hk_win_silver", "hk_win_bronze")]
    refs = np.concatenate(windows)
    tree = cKDTree(refs.reshape(-1, 3))
    matches = {}
    targets = set(spec["old_signal_meshes"] + spec["old_street_meshes"])
    if targets - flat.nodes.keys():
        raise ValueError("既存の名古木発光面が一致しません")
    for name, n in flat.nodes.items():
        if name in targets:
            matches[name] = b""
        elif name.startswith("env_window_hk_") and nearby(n):
            v, f = n.mesh(flat.data)
            q = kn5_patch.world_vertices(v)[f]
            # Night windows are 84% of a lit source quad plus 12 mm along its normal.
            first, second = q.reshape(-1, 4, 3, 3)[:, :2].transpose(1, 0, 2, 3)
            corners = np.concatenate([first, second[:, 2:3]], axis=1)
            centers = corners.mean(1, keepdims=True)
            original = centers + (corners - centers) / .84
            distances = tree.query(original.reshape(-1, 3))[0].reshape(-1, 4)
            selected = np.repeat((distances.max(1) < .023), 4)
            if selected.any():
                matches[name] = kn5_patch.indices_payload(flat, n, f[~selected])
    return matches
