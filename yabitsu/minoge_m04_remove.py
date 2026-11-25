"""M02の共有メッシュから、蓑毛の旧家屋・窓・仮設品の面を照合して外す。"""
from collections import Counter
import struct

import numpy as np
import shapely

from . import config, kn5_patch, minoge_area
from .kominoge_stage import clip_triangles
from .kominoge_surround import _face_signature, _house_signatures, _indices_edit
from .kominoge_t04_remove import night_edits, old_parts
from .minoge_m02_stage import exact, faces_in


FACILITIES = {"1WALL_s2_shrine", "s2_shrine_gables", "s2_shrine_roof", "1WALL_s2_monuments",
              # 蓑毛橋の古い欄干（M01 の欄干に置き換え）と、折り返し場の古い案内の箱・板（M01 の施設に置き換え）
              "1WALL_track_parapet_099", "1WALL_track_parapet_100"}
# コース全体で共有している部品。範囲の中の面だけ外す。
SHARED_FACILITIES = {"poi_glass_grey", "poi_pole_grey", "poi_wood", "poi_info_board"}


def manual_houses(layout):
    spec = minoge_area.load(config.DATA_MANUAL / "s2_minoge.json")
    site = minoge_area.build(spec, layout.sec, lambda x, y: np.zeros_like(x))
    master = [(row["center"], row) for row in spec["buildings"]]
    from . import geo
    centers = np.array([geo.to_local(*ll) for ll, _ in master])
    source = {}
    for item in site.houses.items:
        d = np.linalg.norm(centers - item[0].o, axis=1)
        index = int(d.argmin())
        if d[index] > .002:
            raise ValueError(f"旧家屋のソースを特定できません: {item[0].o}")
        original = site.houses.items
        site.houses.items = [item]
        source[f"H{index:02d}"] = site.houses.meshes()
        site.houses.items = original
    return source


def source_houses(layout, around, skipped, *, extra=()):
    old_ids = {ident for row in around["objects"] for ident in row.get("replaces", [])}
    old_ids.update(row["id"] for row in around["assessed_without_mesh"])
    old_ids.update(extra)
    manual = {key: value for key, value in manual_houses(layout).items()
              if key in old_ids or f"s2_minoge.buildings[{int(key[1:])}]" in old_ids}
    kit = old_parts({x for x in old_ids if x.startswith("g")})
    retained = {ident for row in around["objects"] if row["id"] in skipped for ident in row.get("replaces", [])}
    retained = {f"H{int(x.split('[')[1][:-1]):02d}" if x.startswith("s2_minoge.buildings[") else x for x in retained}
    return manual, kit, retained


def scoped_clips(flat, nodes, cut):
    edits, additions, audit = {}, {}, {}
    for node in nodes:
        v, f = node.mesh(flat.data)
        keep, fragments, stats = clip_triangles(v, f, cut, split_boundary=True)
        if len(keep) == len(f):
            continue
        edits[node.name] = kn5_patch.indices_payload(flat, node, keep)
        audit[node.name] = stats
        # Store the newly interpolated edge faces separately. Original
        # vertices and indices of the unaffected faces keep their byte offsets.
        for n, start in enumerate(range(0, len(fragments), 60000)):
            chunk = fragments[start:start+60000]
            faces = np.arange(len(chunk), dtype="<u2").reshape(-1, 3)
            raw = kn5_patch.indices_payload(flat, node, faces, chunk)
            name = f"{node.name}_m04_edge_{n}"
            old_length = len(node.name.encode())
            new_name = name.encode()
            additions[name] = raw[:4] + struct.pack("<i", len(new_name)) + new_name + raw[8+old_length:]
    return edits, additions, audit


def main_edits(flat, layout, manual, kit, retained, ground_nodes, cut, additions, *,
               whole_houses=(), stair_plan=None, side_cut=None):
    scope = layout.scope.buffer(.001)
    remove_fallback = {}
    for node in flat.nodes.values():
        base = node.name.removesuffix("_back")
        if base in FACILITIES:
            remove_fallback[node.name] = None
    edits = exact(flat, remove_fallback, scope)
    for node in flat.nodes.values():
        if node.name.removesuffix("_back") not in SHARED_FACILITIES:
            continue
        _, faces, inside = faces_in(flat, node, scope, strict=False)
        if inside.any():
            kept = faces[~inside]
            edits[node.name] = kn5_patch.indices_payload(flat, node, kept) if len(kept) else b""
            remove_fallback[node.name] = int(inside.sum())
    counts, protected, stats = Counter(), Counter(), {}
    signatures = _house_signatures({**manual, **kit})
    for node in flat.nodes.values():
        if not node.sphere or not ("s2_houses" in node.name or "_hk_" in node.name):
            continue
        material = flat.materials[node.material]
        if material not in signatures:
            continue
        vertices, faces = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(vertices)
        candidates = shapely.covers(scope, shapely.points(xyz[:, :2]))[faces].all(1)
        signature = _face_signature(vertices[faces])
        remove = np.zeros(len(faces), bool)
        for ident, sig in signatures[material]:
            if ident.startswith("H") != ("s2_houses" in node.name):
                continue
            match = np.isin(signature, sig)
            if ident in retained:
                protected[ident] += int(match.sum())
                continue
            if np.any(match & remove):
                raise ValueError(f"複数の旧家屋に一致: {node.name}")
            change = match if ident in whole_houses else match & candidates
            remove |= change
            counts[ident] += int(change.sum())
            protected[ident] += int((match & ~change).sum())
        if remove.any():
            edits[node.name], stats[node.name] = _indices_edit(flat, node, faces, ~remove)
    terrain, edges, terrain_stats = scoped_clips(flat, [flat.nodes[name] for name in ground_nodes], cut)
    if side_cut is not None:
        for name, area in side_cut.items():
            clipped, fragments, details = scoped_clips(flat, [flat.nodes[name]], area)
            terrain.update(clipped)
            edges.update(fragments)
            terrain_stats.update(details)
    if stair_plan is not None:
        roads = [node for node in flat.nodes.values() if node.name.startswith("scenery_road_")]
        clipped, fragments, details = scoped_clips(flat, roads, stair_plan.intersection(scope))
        terrain.update(clipped)
        edges.update(fragments)
        terrain_stats.update(details)
    edits.update(terrain)
    additions.update(edges)
    return edits, {"old_facility_nodes": sorted(remove_fallback), "old_houses": dict(counts),
                   "old_houses_protected_triangles": dict(protected), "shared_houses": stats,
                   "terrain": terrain_stats}


def old_night(flat, kit, retained, scope, *, whole_houses=()):
    # T04 also replaces a former Kominoge-specific node. It belongs to another spot.
    edits, report = night_edits(flat, {k: v for k, v in kit.items() if k not in retained})
    edits.pop("env_window_t02", None)
    report["removed_windows_by_id"].pop("T02", None)
    whole = {k: v for k, v in kit.items() if k in whole_houses}
    whole_edits, _ = night_edits(flat, whole) if whole else ({}, {})
    for name, payload in list(edits.items()):
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        inside = shapely.covers(scope, shapely.points(kn5_patch.world_vertices(v)[:, :2]))[f].all(1)
        if not inside.all():
            start = node.indices_at - node.start
            suffix = node.end - node.indices_at - 2 * node.index_count
            kept = np.frombuffer(payload[start:-suffix], "<u2").reshape(-1, 3)
            whole_payload = whole_edits.get(name, flat.raw(node))
            unselected = np.frombuffer(whole_payload[start:-suffix], "<u2").reshape(-1, 3)
            preserve = (~inside & np.isin(f[:, 0] // 4, unselected[:, 0] // 4))
            keep = np.isin(f[:, 0] // 4, kept[:, 0] // 4) | preserve
            edits[name], report["shared_nodes"][name] = _indices_edit(flat, node, f, keep)
    return edits, report
