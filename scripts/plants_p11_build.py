"""Mac完成品からP11の試しKN5と差分台帳を生成する。"""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.plants_p10_build import ASSET, CONFIG, FORMAL, MODEL, OUTPUT, SOURCE
from yabitsu import kn5, kn5_patch
from yabitsu.kominoge_stage import checksums, clone_tree, write_json
from yabitsu.minoge_m02_ground import Layout
from yabitsu.plants_std_clearance import Site
from yabitsu.plants_std_kn5_patch import patch_with_tables, plant_tables
from yabitsu.plants_std_p11 import Placement, assemble, targets
from yabitsu.s1_roadside import model_files


FINAL = OUTPUT / "build_p11.final"


def verify_materials(flat, offset, expected):
    rows = {}
    for i in range(offset, len(flat.materials)):
        name = flat.materials[i]
        start, end = flat.material_ranges[i]
        material = kn5._In(flat.data[start:end])
        assert material.string() == name
        shader = material.string()
        blend, test, depth = material.unpack("B?i")
        texture = flat.diffuse_textures[i]
        a, b = flat.texture_ranges[texture]
        dds = flat.data[a:b]
        mips = int.from_bytes(dds[28:32], "little")
        if (shader, blend, test, depth, dds[84:88]) != ("ksPerPixelAT", 0, True, 0, b"DXT5"):
            raise ValueError(f"アルファテストの材質または画像が不正: {name}")
        if abs(flat.alpha_ref[i] - .3) > 1e-6 or mips <= 1:
            raise ValueError(f"アルファ閾値または縮小画像が不正: {name}")
        rows[name] = {"shader": shader, "blend_mode": blend, "alpha_test": test,
                      "alpha_ref": flat.alpha_ref[i], "depth_mode": depth, "format": "DXT5",
                      "mip_count": mips, "texture": texture}
    if set(rows) != set(expected):
        raise ValueError(f"追加材質が一致しません: {sorted(rows)}")
    return rows


def build_model(output):
    with kn5_patch.open_flat(FORMAL / MODEL) as flat:
        allowed = targets(flat)
        target_names = {name for names in allowed.values() for name in names}
        files = model_files((FORMAL / "models_s2_up.ini").read_bytes())
        site = Site(FORMAL, MODEL, files, (600., -1550., 970., -1190.), target_names)
        job = Placement(flat, site, ASSET, allowed)
        layout = Layout()
        assemble(job, layout, ASSET, SOURCE / "ref/before_samples")
        print("P11 KN5を書き出し", flush=True)
        edits = job.edits()
        textures = sorted({t for parts in job.parts.values() for p, _, _ in parts for t in p.textures})
        materials = {t: len(flat.materials) + i for i, t in enumerate(textures)}
        added = job.encode(materials)
        material_names = ["plants_" + t.stem for t in textures]
        images, material_bytes, props = plant_tables(FORMAL / "yabitsu_trees_light.kn5", textures)
        patch_with_tables(flat, output, edits, added, images, material_bytes)
        print("P11 KN5を読み戻して離隔とバイト一致を確認", flush=True)
        with kn5_patch.open_flat(output) as result:
            before_count = sum(n.index_count // 3 for n in flat.nodes.values())
            after_count = sum(n.index_count // 3 for n in result.nodes.values())
            if after_count > before_count * 1.15:
                raise ValueError(f"三角形数が上限を超過: {before_count} → {after_count}")
            outside = flat.nodes.keys() - edits
            for name in outside:
                if result.raw(result.nodes[name]) != flat.raw(flat.nodes[name]):
                    raise ValueError(f"対象外部品が変化: {name}")
            hidden = []
            before_materials = Counter(flat.materials[flat.nodes[n].material] for n in edits if flat.data[flat.nodes[n].end - 1])
            after_materials = Counter()
            for name in edits:
                if name not in result.nodes:
                    continue
                node = result.nodes[name]
                if result.data[node.end - 1]:
                    after_materials[result.materials[node.material]] += 1
                    continue
                if not name.startswith("1WALL_"):
                    raise ValueError(f"当たり以外の旧部品が残っています: {name}")
                for old, new in zip(flat.nodes[name].mesh(flat.data), node.mesh(result.data), strict=True):
                    if not np.array_equal(old, new):
                        raise ValueError(f"当たりの頂点・面が変化: {name}")
                hidden.append(name)
            if after_materials:
                raise ValueError(f"旧材質で描画される対象が残っています: {after_materials}")
            protected_material_residue = {n: result.materials[v.material] for n, v in result.nodes.items()
                        if v.sphere and result.data[v.end - 1]
                        and result.materials[v.material] in before_materials}
            if any(not n.startswith("1WALL_m04_approved_") for n in protected_material_residue):
                raise ValueError(f"旧材質を使う未照合の描画部品があります: {protected_material_residue}")
            above = 0
            for name in added:
                node = result.nodes[name]
                v, f = node.mesh(result.data)
                xyz = kn5_patch.world_vertices(v)
                pavement, building = site.conflicts(xyz, f)
                if len(pavement) or len(building):
                    raise ValueError(f"格納後の離隔違反: {name}, 舗装{len(pavement)}, 建物{len(building)}")
                above += len(np.unique(site.pavement.overlaps(xyz[f])[0]))
            for key, group in job.stats.items():
                names = group["target_nodes"]
                group["target_before_triangles"] = sum(flat.nodes[n].index_count // 3 for n in names)
                group["retained_triangles"] = 0
                group["target_after_visible_nodes"] = sum(n in result.nodes and bool(result.data[result.nodes[n].end-1]) for n in names)
                for field in ("rejected", "site_removals"):
                    rows = group.get(field, ())
                    if rows:
                        xy = [row["root"][:2] for row in rows]
                        s, d = layout.coordinates(xy)
                        for row, station, offset in zip(rows, s, d, strict=True):
                            row["s2_m"] = float(station)
                            row["road_offset_m"] = float(offset)
            roots, feet_collisions = [], 0
            for key, group in job.stats.items():
                for row, (p, xyz, _) in zip(group["accepted"], job.parts[key], strict=True):
                    if row["attachment"]:
                        continue
                    root = np.asarray(row["root"], dtype="f4").astype(float)
                    roots.append(root)
                    # KN5 stores the same components with an axis permutation.
                    packed = xyz.astype("f4").astype(float)
                    feet_collisions += bool(site.feet_conflict(packed[p.faces], root))
            roots = np.asarray(roots)
            gaps = abs(roots[:, 2] - site.ground(roots[:, :2]))
            blocked_roots = int((~site.clear_roots(roots[:, :2])).sum())
            if not np.isfinite(gaps).all() or gaps.max() > .05 or blocked_roots or feet_collisions:
                raise ValueError(f"接地違反: {gaps.max()} m、根元 {blocked_roots}、足元 {feet_collisions}")
            audit = {
                "triangles_before": before_count, "triangles_after": after_count,
                "verify_patch": "pass", "unchanged_nodes_byte_equal": len(outside),
                "old_texture_records_byte_equal": len(flat.textures),
                "old_material_records_byte_equal": len(flat.materials),
                "old_visible_by_material": {key: {"before": count, "after": after_materials[key]}
                                             for key, count in sorted(before_materials.items())},
                "structural_material_reuse": protected_material_residue,
                "hidden_collision_nodes": hidden, "added_render_nodes": sorted(added),
                "material_properties": props, "material_readback": verify_materials(result, len(flat.materials), material_names),
                "surfaces": site.surface_names, "root_contacts": len(roots), "maximum_root_gap_m": float(gaps.max()),
                "roots_in_protection": blocked_roots, "feet_in_protection": feet_collisions,
                "pavement_below_clearance_faces": 0, "building_conflict_faces": 0,
                "pavement_above_clearance_faces": above, "models": job.stats,
            }
    return audit, material_names


def build():
    if FINAL.exists():
        raise FileExistsError(FINAL)
    with TemporaryDirectory(prefix="p11-", dir=OUTPUT) as scratch:
        stage = Path(scratch)
        patched = stage / MODEL
        audit, materials = build_model(patched)
        track = stage / "yabitsu"
        clone_tree(FORMAL, track)
        patched.replace(track / MODEL)
        config = track / CONFIG
        original = config.read_bytes()
        newline = b"\r\n" if b"\r\n" in original else b"\n"
        section = newline.join([b"", b"[SHADER_REPLACEMENT_...]",
                                ("MATERIALS=" + ",".join(materials)).encode("ascii"),
                                b"CULL_MODE=DOUBLESIDED", b"BLEND_MODE=ALPHA_TEST",
                                b"IS_TRANSPARENT=0", b""])
        out = stage / "ext_config.ini"
        out.write_bytes(original + newline + section)
        out.replace(config)
        before, after = checksums(FORMAL), checksums(track)
        if before.keys() != after.keys() or {n for n in before if before[n] != after[n]} != {MODEL, CONFIG}:
            raise ValueError("変更ファイルがKN5と設定の2件に一致しません")
        write_json(stage / "audit.json", audit)
        write_json(stage / "transfer.json", {n: {"before": before[n], "after": after[n]} for n in before})
        FINAL.mkdir()
        track.replace(FINAL / "yabitsu")
        (stage / "audit.json").replace(OUTPUT / "work/p11_audit.json")
        (stage / "transfer.json").replace(OUTPUT / "transfer_p11.json")
    print(f"P11 KN5 {audit['triangles_before']:,} → {audit['triangles_after']:,} triangles", flush=True)
    for key, data in audit["models"].items():
        print(key, len(data["accepted"]), len(data["rejected"]), data.get("new_triangles", 0), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build()
