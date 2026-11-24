"""Identify the old buildings and lights inside shared KN5 nodes by source geometry."""
from collections import Counter
import json

import numpy as np
from shapely import union_all
from shapely.geometry import Polygon

from . import buildings, config, features, house_kit, kn5, kn5_patch, nagoki, start_lot, track
from .kominoge_stage import FORMAL, MAIN, NIGHT, patch
from .kominoge_surround import (
    MOVED_HOUSES, SOURCE_BUILDINGS, _face_signature, _house_signatures, _house_windows, _indices_edit, _window_quad,
)
from .crosssection import Section


def old_parts(ids):
    all_buildings = {b.id: b for b in buildings.load(SOURCE_BUILDINGS)}
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    _, _, line, road = house_kit.split([], section)
    pads = json.loads((config.DATA_PROCESSED / "track_pads.json").read_text())
    stubs, roadside = nagoki.track_stubs(
        section, pads, features.load_features_rows(track.load_section_rows("features", track.load_bounds())))
    avoid = union_all([start_lot.road_formation(section, 0., float(section.s[-1])).buffer(1.),
                       *(split.area().buffer(.5) for split in nagoki.load_splits(section)),
                       *(stub.surface.buffer(.5) for stub in stubs),
                       union_all(nagoki.sidewalk_polygons(section, roadside)).buffer(.3),
                       *(Polygon(p["polygon"]) for p in pads
                         if p.get("kind") in ("lot", "pass", "site", "plaza", "branch")
                         and "house" not in p["name"] and not p.get("buildings_ok"))])
    parts = {key: house_kit.house_meshes([all_buildings[key]], lambda x, y: np.zeros_like(x),
                                         road, near_line=line, avoid=avoid)[0]
             for key in sorted(ids & all_buildings.keys())}
    return parts


def house_edits(flat, signatures):
    counts, edits, kept = Counter(), {}, {}
    for node in flat.nodes.values():
        if not node.sphere or "_hk_" not in node.name:
            continue
        material = flat.materials[node.material]
        if material not in signatures:
            continue
        v, f = node.mesh(flat.data)
        sig = _face_signature(v[f])
        remove = np.zeros(len(f), dtype=bool)
        for identity, expected in signatures[material]:
            selected = np.isin(sig, expected)
            if np.any(selected & remove):
                raise ValueError(f"{node.name}: 同じ面が複数の家に一致しました")
            counts[identity] += int(selected.sum())
            remove |= selected
        if remove.any():
            edits[node.name], kept[node.name] = _indices_edit(flat, node, f, ~remove)
    return edits, {"removed_triangles_by_id": dict(counts), "shared_nodes": kept}


def night_edits(flat, source):
    edits, kept, counts = {}, {}, Counter()
    owners = [(name, _window_quad(q)[:, :2].mean(0)) for name, parts in source.items()
              for _, q, _ in _house_windows(parts)]
    ids, raw = zip(*owners)
    centers = np.array(raw)
    for node in flat.nodes.values():
        if node.name == "env_window_t02":
            edits[node.name] = b""
            counts["T02"] += node.index_count // 12
        elif node.name.startswith("env_window_hk_"):
            v, f = node.mesh(flat.data)
            if len(v) % 4 or np.any(f // 4 != f[:, :1] // 4):
                raise ValueError(f"{node.name}: 夜窓の形式が変わりました")
            xy = kn5_patch.world_vertices(v).reshape(-1, 4, 3)[:, :, :2].mean(1)
            dist = np.linalg.norm(xy[:, None] - centers[None, :], axis=2)
            closest = dist.argmin(1)
            dropped = dist[np.arange(len(xy)), closest] < .001
            dropped &= np.isin(np.arange(len(xy)), np.unique(f[:, 0] // 4))
            if dropped.any():
                counts.update(ids[i] for i in closest[dropped])
                edits[node.name], kept[node.name] = _indices_edit(flat, node, f, ~dropped[f[:, 0]//4])
    return edits, {"removed_windows_by_id": dict(counts), "shared_nodes": kept}


def replace(source, out, ids):
    parts = old_parts(ids)
    signatures = _house_signatures(parts)
    with kn5_patch.open_flat(FORMAL / MAIN) as flat:
        _, old = house_edits(flat, signatures)
    expected = old["removed_triangles_by_id"]
    if {name for name, count in expected.items() if count} != ids:
        raise ValueError("正式版で置換対象の全家屋を照合できませんでした")
    for name in ids & MOVED_HOUSES.keys():
        expected[name] = 0

    def matched(flat):
        edits, report = house_edits(flat, signatures)
        if report["removed_triangles_by_id"] != expected:
            raise ValueError("T02bで旧家屋の照合面数が変わりました")
        return edits, report

    return {
        MAIN: patch(source / MAIN, out / MAIN, matched),
        NIGHT: patch(source / NIGHT, out / NIGHT, lambda flat: night_edits(flat, parts)),
        "not_in_building_source": sorted(ids - parts.keys()),
        "expected_triangles_in_building_source": {
            name: sum(len(kn5._triangles(f)) for _, _, f, _, _, _ in items)
            for name, items in parts.items()},
    }
