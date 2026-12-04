"""Build and verify the P13 trial course from the P12 package."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import shapely

from scripts.plants_p12_build import ASSET, CONFIG, FILES, FORMAL, OUTPUT, WORK
from yabitsu import config, kn5_patch
from yabitsu.crosssection import Section
from yabitsu.forest_light import CATALOG, load_assets
from yabitsu.kominoge_stage import checksums, clone_tree, write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.plants_std_clearance import ClearanceSurface
from yabitsu.plants_std_p12 import TREES, exposed_gravel, surface_meshes
from yabitsu.plants_std_p12_g1 import NearTrees
from yabitsu.plants_std_p13 import RoadsideClearance, adjust_tree

P12 = OUTPUT / "build_p12.final/yabitsu"
FINAL = OUTPUT / "build_p13.final/yabitsu"
STAGE = WORK / "p13_patch"
MINOGE = "yabitsu_minoge_m02.kn5"
P07_ASSET = config.PROJECT_ROOT / "assets/landmarks/plants_std_p07"
GATE_ASSET = P07_ASSET.parent / "minoge_bus"
YABU_MATERIAL = "plants_p13_kuzu_susuki"
YABU_TEXTURE = YABU_MATERIAL + ".dds"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restored_trees():
    previous = read_json(WORK / "p12_trees_light_audit.json")["groups"]["g1"]
    rejected = defaultdict(dict)
    for row in previous["retired_trees"]:
        rejected[row["node"]][row["index"]] = row
    with (WORK / "p12_removed_plants.csv").open(encoding="utf-8-sig") as stream:
        ids = {(row["旧部品または配置ID"], int(row["近景木の番号"])) for row in csv.DictReader(stream)
               if row["種類"] == "g1"}
    assert ids == {(key, i) for key, rows in rejected.items() for i in rows} and len(ids) == 308

    print("G1: 路面・建物・地表を読み込み", flush=True)
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    route = np.c_[section.x, section.y]
    index = cKDTree(route)
    bounds = (*list(route.min(0) - 300.), *list(route.max(0) + 300.))
    surfaces, surface_names = surface_meshes(P12, FILES, bounds)
    gravel = exposed_gravel(surfaces["yard_gravel"], surfaces["raised_bed"])
    road = ClearanceSurface(np.concatenate([surfaces["pavement"], gravel]))
    buildings = ClearanceSurface(surfaces["buildings"])
    ground = Height(surfaces["ground"])
    local_ground = Height(surfaces["local_ground"])
    clearance = RoadsideClearance(road, buildings)
    del surfaces

    def slope(xy):
        local = local_ground(xy)
        return np.where(np.isfinite(local), local, ground(xy))

    model = NearTrees(load_assets(CATALOG)[0], ASSET / "export")
    records, additions, saved = [], {}, {}
    print(f"G1: {len(ids)} 本を {len(rejected)} バッチから復元", flush=True)
    with kn5_patch.open_flat(FORMAL / TREES) as old, kn5_patch.open_flat(P12 / TREES) as base:
        mat = base.materials.index("plants_p12_near_satoyama")
        for batch, (name, wanted) in enumerate(rejected.items()):
            original = old.nodes[name]
            vertices, faces = original.mesh(old.data)
            items = model.decode(kn5_patch.world_vertices(vertices), vertices[:, 6:8], faces)
            restored, parts = [], []
            record_name = "plants_p13_" + name
            for j, tree in enumerate(items):
                if j not in wanted:
                    continue
                row = wanted[j]
                if row["variant"] != tree.name or not tree.faces:
                    raise ValueError(f"P12 の個体が一致しません: {name}:{j}")
                np.testing.assert_allclose(row["root"], tree.root, atol=1e-8, rtol=0.)
                mesh = model.new[tree.name]

                def tris(item):
                    # Match the KN5 float32 positions before checking clearance.
                    return (mesh["verts"] @ item.transform + item.root).astype("<f4").astype(float)[mesh["faces"]]

                def conflicts(item):
                    return clearance(tris(item), item.root)

                initial = conflicts(tree)
                if not initial:
                    result, method = tree, "original_placement"
                else:
                    result, method = adjust_tree(tree, conflicts, slope, route, index)
                audit = dict(row, action=method, initial_conflicts=initial)
                # At a branch road the full-course centerline can be on
                # the opposite side of the tree from the nearest pavement.
                pavement_distance = road.region.distance(shapely.Point(tree.root[:2]))
                if result is None and 0. < pavement_distance < row["offset_to_centerline_m"] - 20.:
                    result, method = adjust_tree(tree, conflicts, slope, route, index, local_road=road.region)
                    audit.update(action=method, shift_reference="nearest_pavement")
                if result is not None:
                    audit.update(output_node=record_name, new_root=result.root.tolist(),
                                 width=float(np.linalg.norm(result.transform[0]) / np.linalg.norm(tree.transform[0])),
                                 shift_m=float(np.linalg.norm((result.root - tree.root)[:2])),
                                 new_station_m=float(section.s[index.query(result.root[:2])[1]]))
                    parts.append((audit, len(mesh["faces"]), tris(result)))
                    restored.append(result)
                records.append(audit)
            if restored:
                node = replace(original, name=record_name)
                additions[record_name] = model.pack(old, node, restored, mat, nonuniform=True)
                saved[record_name] = parts
            if batch % 10 == 0:
                print(f"G1: {batch+1}/{len(rejected)} バッチ {dict(Counter(r['action'] for r in records))}", flush=True)

        temporary = STAGE / (TREES + ".new")
        base.patch(temporary, {}, additions=additions)
        kn5_patch.verify_patch(base, temporary, {}, additions=additions)
        with kn5_patch.open_flat(temporary) as actual:
            for name, parts in saved.items():
                vertices, faces = actual.nodes[name].mesh(actual.data)
                xyz = kn5_patch.world_vertices(vertices)[faces]
                offset = 0
                for row, count, expected in parts:
                    placed = xyz[offset:offset + count]
                    np.testing.assert_array_equal(placed, expected)
                    if clearance(placed, np.array(row["new_root"])):
                        raise ValueError(f"書き出した木の離隔: {row}")
                    offset += count
                assert offset == len(faces)
            totals = [sum(n.index_count // 3 for n in flat.nodes.values()) for flat in (old, base, actual)]
            assert totals[2] <= totals[0] * 1.15
        temporary.replace(STAGE / TREES)

    result = {"triangles_formal_p12_p13": totals, "unchanged_p12_nodes": len(base.nodes),
              "restored_nodes": len(saved), "surfaces": surface_names,
              "actions": dict(Counter(r["action"] for r in records)), "trees": records}
    write_json(WORK / "p13_g1_audit.json", result)
    print(result["actions"], totals, flush=True)


def publish():
    previous = read_json(OUTPUT / "transfer_p12.json")
    formal = {name: row["before"] for name, row in previous.items()}
    p12 = {name: row["after"] for name, row in previous.items()}
    if checksums(FORMAL) != formal or checksums(P12) != p12:
        raise ValueError("P11 または P12 が記録済みの内容と異なります")
    if FINAL.parent.exists():
        raise FileExistsError(FINAL.parent)

    replacements = {TREES, MINOGE, CONFIG}
    with TemporaryDirectory(prefix="p13_delivery_", dir=OUTPUT) as scratch:
        temp = Path(scratch)
        root = temp / "yabitsu"
        clone_tree(P12, root)
        for name in (TREES, MINOGE):
            clone_tree(STAGE / name, temp / name)
            (temp / name).replace(root / name)
        original = (P12 / CONFIG).read_bytes()
        nl = b"\r\n" if b"\r\n" in original else b"\n"
        addition = nl.join([b"", b"[SHADER_REPLACEMENT_...]", b"MATERIALS=" + YABU_MATERIAL.encode("ascii"),
                            b"CULL_MODE=OFF", b"BLEND_MODE=ALPHA_TEST", b"IS_TRANSPARENT=0", b""])
        (root / CONFIG).write_bytes(original + nl + addition)
        after = checksums(root)
        if after.keys() != p12.keys() or {name for name in p12 if after[name] != p12[name]} != replacements:
            raise ValueError("P12との差分が指定ファイルの範囲を外れています")
        changed = {name for name in formal if after[name] != formal[name]}
        expected = {name for name in formal if p12[name] != formal[name]} | {MINOGE}
        if changed != expected:
            raise ValueError("Mac完成品との差分が想定と違います")
        delivery = temp / "build_p13.final"
        delivery.mkdir()
        root.rename(delivery / "yabitsu")
        delivery.rename(FINAL.parent)
    manifest = {name: {"before": formal[name], "after": after[name]} for name in sorted(after)}
    write_json(OUTPUT / "transfer_p13.json", manifest)
    write_json(WORK / "p13_delivery_check.json", {
        "files": len(after), "changed_from_p12": sorted(replacements), "changed_from_formal": sorted(changed),
        "unchanged_from_p12": len(after) - len(replacements), "unchanged_from_formal": len(after) - len(changed),
        "driving_files_byte_equal": sorted(name for name in after if name.endswith(".ai") or
                                           name.startswith("models_")),
    })
    print(f"{len(after)} ファイル、P12 と {len(replacements)} 件、Mac 完成品と {len(changed)} 件の差分",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("g1", "minoge", "final"))
    args = parser.parse_args()
    STAGE.mkdir(exist_ok=True)
    if args.step == "g1":
        restored_trees()
    elif args.step == "minoge":
        from scripts.plants_p13_minoge import build_minoge

        build_minoge()
    else:
        publish()


if __name__ == "__main__":
    main()
