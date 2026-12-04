"""P12の各区分を順に組み立て、元の完成品とのSHA-256差分を出す。"""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.plants_p10_build import ASSET, CONFIG, FORMAL, OUTPUT
from scripts.plants_p11_build import verify_materials
from yabitsu import config, kn5, kn5_patch
from yabitsu.crosssection import Section
from yabitsu.forest_light import CATALOG, load_assets
from yabitsu.kominoge_stage import checksums, clone_tree, write_json
from yabitsu.plants_std_kn5_patch import material_record, patch_with_tables, plant_tables
from yabitsu.plants_std_minoge import Placement, approved_models
from yabitsu.plants_std_p12 import KITAHARA02, KITAHARA04, KOMINOGE, MAIN, TREES, Site, a03, exposed_gravel, kitahara, kominoge, surface_meshes, target_groups
from yabitsu.s1_roadside import model_files


WORK = OUTPUT / "work"
FINAL = OUTPUT / "build_p12.final" / "yabitsu"
FILES = model_files((FORMAL / "models_full_kitahara_up.ini").read_bytes())
MATERIAL_SETTING = {"ksAmbient": .45, "ksDiffuse": .35, "ksAlphaRef": .30}
KEYS = ("t02", "t05", "t06", "t07", "k01", "k02", "k04", "k05", "a03")


def audit_patch(flat, result, groups, additions, hidden):
    before = sum(n.index_count // 3 for n in flat.nodes.values())
    after = sum(n.index_count // 3 for n in result.nodes.values())
    if after > before * 1.15:
        raise ValueError(f"面数上限を超過: {before:,} → {after:,}")
    changed = {name for group in groups.values() for name in group}
    same = flat.nodes.keys() - changed
    for name in same:
        if flat.raw(flat.nodes[name]) != result.raw(result.nodes[name]):
            raise ValueError(f"対象外ノードに差分: {name}")
    totals = {}
    for group, names in groups.items():
        old = Counter(flat.materials[flat.nodes[n].material] for n in names if flat.data[flat.nodes[n].end-1])
        visible_after = sum(n in result.nodes and result.data[result.nodes[n].end-1]
                            and result.materials[result.nodes[n].material] in old for n in names)
        if visible_after:
            raise ValueError(f"旧植生の描画が残っています: {group} {visible_after}件")
        totals[group] = {"nodes": names, "materials": dict(old), "visible_before": sum(old.values()),
                         "visible_after": visible_after, "triangles_before": sum(flat.nodes[n].index_count//3 for n in names)}
    materials = [name for name in result.materials[len(flat.materials):] if name.startswith("plants_p12_")]
    checks = verify_materials(result, len(flat.materials), materials)
    for name in materials:
        start, end = result.material_ranges[result.materials.index(name)]
        record = kn5._In(result.data[start:end])
        record.string()
        record.string()
        record.unpack("B?i")
        values = {record.string(): record.unpack("10f")[0] for _ in range(record.one("i"))}
        if any(abs(values[k] - v) > 1.e-6 for k, v in MATERIAL_SETTING.items()):
            raise ValueError(f"材質プロパティ不一致: {name}")
    for name in hidden:
        old, new = flat.nodes[name], result.nodes[name]
        if result.data[new.end - 1] or any(not np.array_equal(a, b) for a, b in
                                          zip(old.mesh(flat.data), new.mesh(result.data), strict=True)):
            raise ValueError(f"旧当たりの形状または表示が変わりました: {name}")
    return {"triangles_before": before, "triangles_after": after, "verify_patch": "pass",
            "unchanged_nodes_byte_equal": len(same), "old_texture_records_byte_equal": len(flat.textures),
            "old_material_records_byte_equal": len(flat.materials), "groups": totals, "materials": checks,
            "material_properties": MATERIAL_SETTING, "added_draw_nodes": list(additions), "hidden_collision": list(hidden)}


def plant_records(textures):
    images, _, properties = plant_tables(FORMAL / TREES, textures)
    properties.update(MATERIAL_SETTING)
    rows = [material_record("plants_p12_" + t.stem, "plants_" + t.stem + ".dds", properties) for t in textures]
    return images, rows


def finish_placement(flat, file, output, job, sites):
    groups = target_groups(flat, file)
    edits = {}
    hidden = []
    for names in groups.values():
        for name in names:
            if name.startswith("1WALL_"):
                node = flat.nodes[name]
                edits[name] = kn5_patch.invisible_mesh(flat, node, node.mesh(flat.data)[1], name)
                hidden.append(name)
            else:
                edits[name] = b""
    for key in groups:
        if not job.parts[key]:
            raise ValueError(f"{key}: 新しい植生がありません")
    textures = sorted({t for plants in job.parts.values() for p, _, _ in plants for t in p.textures})
    materials = {t: len(flat.materials) + i for i, t in enumerate(textures)}
    additions = Placement.encode(job, materials)
    images, mats = plant_records(textures)
    patch_with_tables(flat, output, edits, additions, images, mats)
    with kn5_patch.open_flat(output) as result:
        audit = audit_patch(flat, result, groups, additions, hidden)
        for key in groups:
            site = sites[key]
            rows = job.stats[key]["accepted"]
            roots = np.asarray([row["root"] for row in rows])
            max_root_gap = float(np.max(abs(roots[:, 2] - site.ground(roots[:, :2])), initial=0))
            blocked = ~site.clear_roots(roots[:, :2])
            if blocked.any() or max_root_gap > .05:
                raise ValueError(f"{key}: 根元の離隔または接地が不正")
            for row, (p, xyz, _) in zip(rows, job.parts[key], strict=True):
                if site.feet_conflict(xyz[p.faces], row["root"]):
                    raise ValueError(f"{key}: 足元が保護範囲と重なります")
            for name in (n for n in additions if n.startswith("plants_" + key + "_")):
                v, f = result.nodes[name].mesh(result.data)
                xyz = kn5_patch.world_vertices(v)
                if any(len(row) for row in site.conflicts(xyz, f)):
                    raise ValueError(f"{name}: 格納後の離隔違反")
            audit["groups"][key].update(job.stats[key], max_root_gap_m=max_root_gap, roots_in_protection=0,
                                      below_4_5_m_conflicts=0, building_conflicts=0, surfaces=site.surface_names)
    return audit


def stage_file(filename, build):
    stage = WORK / "p12_patch"
    stage.mkdir(exist_ok=True)
    temporary = stage / (filename + ".new")
    result = build(temporary)
    temporary.replace(stage / filename)
    write_json(WORK / ("p12_" + Path(filename).stem.removeprefix("yabitsu_") + "_audit.json"), result)
    print(filename, result["triangles_before"], "→", result["triangles_after"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["kominoge", "kitahara", "kitahara-mill", "a03", "g1", "final"])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.step == "kominoge":
        stage_file(KOMINOGE, build_kominoge_output)
    elif args.step == "kitahara":
        for file in (KITAHARA02, KITAHARA04):
            stage_file(file, lambda output: build_kitahara(file, output))
    elif args.step == "kitahara-mill":
        stage_file(KITAHARA04, lambda output: build_kitahara(KITAHARA04, output))
    elif args.step == "a03":
        stage_file(MAIN, build_a03)
    elif args.step == "g1":
        stage_file(TREES, build_g1)
    elif args.step == "final":
        publish(refresh=args.refresh)


def build_kominoge_output(output):
    site = Site(FORMAL, FILES, (1010., -2345., 1115., -2180.))
    approved = approved_models(ASSET, KEYS[:4])
    stock, _ = load_assets(CATALOG)
    with kn5_patch.open_flat(FORMAL / KOMINOGE) as flat:
        job = kominoge(flat, site, approved, stock)
        print([(k, len(v["accepted"]), len(v["rejected"])) for k, v in job.stats.items()], flush=True)
        return finish_placement(flat, KOMINOGE, output, job, {k: site for k in approved})


def build_kitahara(file, output):
    site = Site(FORMAL, FILES, (1040., 9490., 1390., 10160.))
    approved = approved_models(ASSET, (*KEYS[4:8], "m06"))
    with kn5_patch.open_flat(FORMAL / file) as flat:
        job = kitahara(flat, site, approved, file)
        print([(k, len(v["accepted"]), len(v["rejected"])) for k, v in job.stats.items()], flush=True)
        return finish_placement(flat, file, output, job, {k: site for k in approved})


def build_a03(output):
    from scipy.spatial import cKDTree

    approved = approved_models(ASSET, ("a03",))
    with kn5_patch.open_flat(FORMAL / MAIN) as flat:
        job, sites, centers = a03(flat, FORMAL, FILES, approved)
        print([(k, len(v["accepted"]), len(v["rejected"])) for k, v in job.stats.items()], flush=True)
        audit = finish_placement(flat, MAIN, output, job, sites)
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    route = cKDTree(np.c_[section.x, section.y])
    rows = []
    for key, xyz in centers.items():
        suffix = key.rsplit("_", 1)[-1]
        _, index = route.query(xyz[:2])
        rows.append({"name": "hedge_" + suffix, "label": "道沿いの生け垣 " + suffix,
                     "station_m": float(section.s[index] - 8.), "target": xyz[:2]})
    write_json(WORK / "p12_a03_locations.json", rows)
    return audit


def tree_views(section, roots, names):
    from scipy.spatial import cKDTree

    route = np.c_[section.x, section.y]
    spatial = cKDTree(roots[:, :2])
    rows = []
    available = np.array([len(spatial.query_ball_point(x, 32.)) for x in route[::20]])
    network = np.flatnonzero(available >= 5) * 20
    bands = np.array_split(network, 8)
    families = np.array([name.split("_")[1] for name in names])
    for i, band in enumerate(bands, 1):
        best = None
        for index in band:
            xy = route[index]
            near = np.asarray(spatial.query_ball_point(xy, 39.))
            if not len(near):
                continue
            heading = route[min(index + 4, len(route)-1)] - route[max(0, index - 4)]
            heading /= np.linalg.norm(heading)
            offsets = roots[near, :2] - xy
            distance = np.linalg.norm(offsets, axis=1)
            forward = offsets @ heading
            views = [(distance <= 33.) & (distance >= 6.) & (sense * forward >= distance * .60)
                     for sense in (1, -1)]
            distinct = [len(set(families[near[v]])) for v in views]
            counts = [int(v.sum()) for v in views]
            score = (min(distinct), sum(distinct), min(counts), sum(counts))
            if best is None or score > best[0]:
                best = (score, index, [sorted(set(families[near[v]])) for v in views], counts)
        if best is None:
            raise ValueError(f"近景木を撮れる視点がありません: {i}")
        _, index, visible, counts = best
        rows.append({"name": f"forest_{i:02}", "label": f"全線の近景木 {section.s[index]:.0f} m",
                     "station_m": float(section.s[index]), "target": None, "families_in_view": visible,
                     "candidate_tree_counts": counts})
    return rows


def build_g1(output):
    from collections import defaultdict
    import shapely
    from scipy.spatial import cKDTree
    from yabitsu.plants_std_clearance import CLEARANCE, ClearanceSurface, MARGIN
    from yabitsu.plants_std_p12_g1 import NearTrees

    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    route = np.c_[section.x, section.y]
    bounds = (*list(route.min(0)-300.), *list(route.max(0)+300.))
    surfaces, surface_names = surface_meshes(FORMAL, FILES, bounds, include_ground=False)
    gravel = exposed_gravel(surfaces["yard_gravel"], surfaces["raised_bed"])
    road = ClearanceSurface(np.concatenate([surfaces["pavement"], gravel]))
    buildings = ClearanceSurface(surfaces["buildings"])
    stock, _ = load_assets(CATALOG)
    trees = NearTrees(stock, ASSET / "export")
    variants, edits, partial = Counter(), {}, []
    discarded = []
    root_points, kinds = [], []
    unused, maximum_error, conflicts_before, above = 0, 0., 0, 0
    with kn5_patch.open_flat(FORMAL / TREES) as flat:
        groups = target_groups(flat, TREES)
        for index, name in enumerate(groups["g1"]):
            node = flat.nodes[name]
            vertices, faces = node.mesh(flat.data)
            world = kn5_patch.world_vertices(vertices)
            items = list(trees.decode(world, vertices[:, 6:8], faces))
            owner = np.searchsorted([v.start for v in items], faces, side="right") - 1
            if np.any(owner != owner[:, :1]) or sum(t.faces for t in items) != len(faces):
                raise ValueError(f"{name}: 面が近景木の境界をまたぎます")
            used = []
            boxes = []
            for j, item in enumerate(items):
                maximum_error = max(maximum_error, item.residual)
                if item.faces == 0:
                    unused += 1
                    continue
                if item.faces != len(trees.old[item.name].faces):
                    partial.append({"node": name, "index": j, "variant": item.name,
                                    "old_faces": item.faces, "new_faces": len(trees.new[item.name]["faces"])})
                new = ((trees.new[item.name]["verts"] @ item.transform) + item.root).astype("<f4").astype(float)
                lo = np.minimum(new.min(0), item.root)[:2]
                hi = np.maximum(new.max(0), item.root)[:2]
                boxes.append((*list(lo), *list(hi)))
                used.append((j, item, new))
            if not used:
                edits[name] = b""
                continue
            boxes = shapely.box(*np.asarray(boxes).T)
            test = defaultdict(set)
            for surface, key in ((road, "pavement"), (buildings, "building")):
                for j in np.unique(surface.index.query(boxes, predicate="intersects")[0]):
                    test[j].add(key)
            keep = []
            for j, (local_index, item, new) in enumerate(used):
                causes = []
                faces_new = trees.new[item.name]["faces"]
                tri = new[faces_new]
                if "pavement" in test[j]:
                    root_on = shapely.intersects_xy(road.region, *item.root[:2])
                    in_road = road.overlaps(tri)
                    low = road.conflicts(tri, CLEARANCE + MARGIN, in_road)
                    if root_on or len(low):
                        causes.append("舗装上の根元" if root_on else "舗装面上4.5 m以下")
                    else:
                        above += len(np.unique(in_road[0]))
                if "building" in test[j]:
                    root_on = shapely.intersects_xy(buildings.region, *item.root[:2])
                    if root_on or len(buildings.conflicts(tri, MARGIN)):
                        causes.append("建物の範囲内")
                if causes:
                    baseline = world[faces[owner[:, 0] == local_index]]
                    before_bad = bool(shapely.intersects_xy(road.region, *item.root[:2]) or
                                      shapely.intersects_xy(buildings.region, *item.root[:2]) or
                                      len(road.conflicts(baseline, CLEARANCE + MARGIN)) or
                                      len(buildings.conflicts(baseline, MARGIN)))
                    conflicts_before += before_bad
                    discarded.append({"node": name, "index": local_index, "variant": item.name,
                                      "root": item.root.tolist(), "reason": causes, "old_violation": before_bad})
                    continue
                keep.append(item)
                root_points.append(item.root)
                kinds.append(item.name)
                variants[item.name] += 1
            edits[name] = trees.pack(flat, node, keep, len(flat.materials))
            if index % 50 == 0:
                print(f"G1 {index+1}/{len(groups['g1'])} バッチ {len(root_points):,}本", flush=True)
        print(f"G1 変換完了 {len(root_points):,}本、離隔除外 {len(discarded)}本、部分面 {len(partial)}本", flush=True)
        images, materials = plant_records([ASSET / "near_satoyama.png"])
        patch_with_tables(flat, output, edits, {}, images, materials)
        with kn5_patch.open_flat(output) as result:
            audit = audit_patch(flat, result, groups, {}, [])
    index = cKDTree(route)
    for row in discarded:
        d, at = index.query(row["root"][:2])
        row.update(station_m=float(section.s[at]), offset_to_centerline_m=float(d))
    if len(audit["groups"]["g1"]["nodes"]) != len(edits):
        raise ValueError("近景木の対象バッチが一致しません")
    new_triangles = sum(count * len(trees.new[name]["faces"]) for name, count in variants.items())
    old_triangles = audit["groups"]["g1"]["triangles_before"]
    if abs(new_triangles-old_triangles) > old_triangles * .03:
        raise ValueError(f"G1の三角形が3%を超えて変わりました: {old_triangles} → {new_triangles}")
    audit["groups"]["g1"].update(new_triangles=new_triangles, variants=dict(variants),
                              source_visible_trees=len(root_points)+len(discarded),
                              old_hidden_trees=unused, retired_trees=discarded, clipped_old_trees=partial,
                              original_conflicting_trees=conflicts_before, maximum_transform_residual_m=maximum_error,
                              roots_in_protection=0, below_4_5_m_conflicts=0, building_conflicts=0,
                              surfaces=surface_names, pavement_above_clearance_faces=above)
    write_json(WORK / "p12_g1_locations.json", tree_views(section, np.asarray(root_points), kinds))
    return audit


def publish(*, refresh=False):
    source = json.loads((WORK / "p12_baseline.json").read_text())
    expected = {MAIN, KOMINOGE, KITAHARA02, KITAHARA04, TREES, CONFIG}
    if refresh:
        prior = json.loads((OUTPUT / "transfer_p12.json").read_text())
        if not FINAL.is_dir() or checksums(FINAL) != {n: v["after"] for n, v in prior.items()}:
            raise ValueError("組み立て済みのP12が差分台帳から変化しています")
    elif FINAL.parent.exists():
        raise FileExistsError(FINAL.parent)
    if checksums(FORMAL) != source["track"] or checksums(ASSET) != source["assets"]:
        raise ValueError("作業中に基準または承認素材が変わりました")
    stage = WORK / "p12_patch"
    paths = sorted(expected - {CONFIG})
    material_names = set()
    for name in paths:
        with kn5_patch.open_flat(stage / name) as flat:
            material_names.update(m for m in flat.materials if m.startswith("plants_p12_"))
    with TemporaryDirectory(prefix="p12_delivery_", dir=OUTPUT) as directory:
        temp = Path(directory)
        root = temp / "yabitsu"
        clone_tree(FORMAL, root)
        for name in paths:
            clone_tree(stage / name, temp / name)
            (temp / name).replace(root / name)
        original = (root / CONFIG).read_bytes()
        newline = b"\r\n" if b"\r\n" in original else b"\n"
        section = newline.join([b"", b"[SHADER_REPLACEMENT_...]",
                                ("MATERIALS=" + ",".join(sorted(material_names))).encode("ascii"),
                                b"CULL_MODE=OFF", b"BLEND_MODE=ALPHA_TEST", b"IS_TRANSPARENT=0", b""])
        (temp / "ext_config.ini").write_bytes(original + newline + section)
        (temp / "ext_config.ini").replace(root / CONFIG)
        before, after = source["track"], checksums(root)
        if before.keys() != after.keys() or {n for n in before if before[n] != after[n]} != expected:
            raise ValueError("配布一式の差分が対象KN5の5件とCSP設定に一致しません")
        out = temp / "transfer.json"
        write_json(out, {n: {"before": before[n], "after": after[n]} for n in before})
        if refresh:
            previous = temp / "previous"
            FINAL.replace(previous)
            try:
                root.replace(FINAL)
            except OSError:
                previous.replace(FINAL)
                raise
        else:
            FINAL.parent.mkdir()
            root.replace(FINAL)
        out.replace(OUTPUT / "transfer_p12.json")
    print(f"正式ファイル {len(before)}件のうち差分 {len(expected)}件", flush=True)


if __name__ == "__main__":
    main()
