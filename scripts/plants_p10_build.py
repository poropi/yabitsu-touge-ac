"""蓑毛P10の試し版と差分台帳をMacの完成品から作る。"""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from yabitsu import config, kn5_patch
from yabitsu.kominoge_stage import checksums, clone_tree, write_json
from yabitsu.minoge_m02_ground import FORMAL, Layout
from yabitsu.plants_std_geometry import Site
from yabitsu.plants_std_kn5_patch import patch_with_tables, plant_tables
from yabitsu.plants_std_minoge import IDS, Placement, render_scope, targets
from yabitsu.s1_roadside import model_files

ROOT = config.PROJECT_ROOT
SOURCE = ROOT / "export/plants_std"
ASSET = ROOT / "assets/landmarks/plants_std"
OUTPUT = SOURCE / "integrate"
FINAL = OUTPUT / "build_p10.final"
MODEL = "yabitsu_minoge_m02.kn5"
CONFIG = "extension/ext_config.ini"


def build_model(output):
    with kn5_patch.open_flat(FORMAL / MODEL) as flat:
        allowed = targets(flat)
        if any(not names for names in allowed.values()):
            raise ValueError("対象17種類をすべて特定できません")
        files = model_files((FORMAL / "models_s2_up.ini").read_bytes())
        site = Site(FORMAL, MODEL, files, (600., -1550., 970., -1190.),
                    {name for names in allowed.values() for name in names})
        job = Placement(flat, site, ASSET, allowed)
        render_scope(job, Layout(), SOURCE / "ref/before_samples")
        edits = job.edits()
        textures = sorted({t for parts in job.parts.values() for p, _, _ in parts for t in p.textures})
        materials = {t: len(flat.materials) + i for i, t in enumerate(textures)}
        added = job.encode(materials) | job.collision_additions
        images, material_bytes, props = plant_tables(FORMAL / "yabitsu_trees_light.kn5", textures)
        patch_with_tables(flat, output, edits, added, images, material_bytes)
        with kn5_patch.open_flat(output) as result:
            before_count = sum(n.index_count // 3 for n in flat.nodes.values())
            after_count = sum(n.index_count // 3 for n in result.nodes.values())
            if after_count > before_count * 1.15:
                raise ValueError(f"三角形数が上限を超過: {before_count} → {after_count}")
            all_names = [n for n in flat.nodes if n not in edits]
            for name in all_names:
                if result.raw(result.nodes[name]) != flat.raw(flat.nodes[name]):
                    raise ValueError(f"元の部品が変化: {name}")
            for name in added.keys() - job.collision_additions.keys():
                node = result.nodes[name]
                v, f = node.mesh(result.data)
                if site.conflicts(kn5_patch.world_vertices(v), f):
                    raise ValueError(f"格納後のメッシュが保護面に侵入: {name}")
            for key in IDS:
                names = allowed[key]
                job.stats[key]["target_before_triangles"] = sum(flat.nodes[n].index_count // 3 for n in names)
                job.stats[key]["retained_triangles"] = sum(result.nodes[n].index_count // 3 for n in names
                                                          if n in result.nodes and result.data[result.nodes[n].end - 1])
            roots = np.array([row["root"] for stat in job.stats.values() for row in stat["accepted"]
                              if not row["attachment"]])
            gaps = abs(roots[:, 2] - site.ground(roots[:, :2]))
            if not len(roots) or not np.isfinite(gaps).all() or gaps.max() > .05:
                raise ValueError("格納する株元の高さが地表から5 cmを超えています")
            audit = {
                "triangles_before": before_count, "triangles_after": after_count,
                "verify_patch": "pass", "unchanged_nodes_byte_equal": len(all_names),
                "old_texture_records_byte_equal": len(flat.textures),
                "old_material_records_byte_equal": len(flat.materials),
                "hidden_collision_nodes": [n for n in edits if n.startswith("1WALL_")] + list(job.collision_additions),
                "added_render_nodes": sorted(added.keys() - job.collision_additions.keys()),
                "material_properties": props, "surfaces": site.surface_names,
                "root_contacts": len(roots), "maximum_root_gap_m": float(gaps.max()),
                "protected_projection_hits_new_kn5": 0, "models": job.stats,
            }
    return audit, ["plants_" + t.stem for t in textures]


def build():
    if FINAL.exists():
        raise FileExistsError(f"出力先が既にあります: {FINAL}")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "work").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="p10-", dir=OUTPUT) as scratch:
        stage = Path(scratch)
        track = stage / "yabitsu"
        clone_tree(FORMAL, track)
        patched = stage / MODEL
        audit, materials = build_model(patched)
        patched.replace(track / MODEL)
        config_path = track / CONFIG
        original = config_path.read_bytes()
        newline = b"\r\n" if b"\r\n" in original else b"\n"
        section = newline.join([b"", b"[SHADER_REPLACEMENT_...]",
                                ("MATERIALS=" + ",".join(materials)).encode("ascii"), b"CULL_MODE=OFF", b""])
        # Replace the inode even when a platform's clone implementation changes.
        config_tmp = stage / "ext_config.ini"
        config_tmp.write_bytes(original + newline + section)
        config_tmp.replace(config_path)
        before, after = checksums(FORMAL), checksums(track)
        if before.keys() != after.keys() or {name for name in before if before[name] != after[name]} != {MODEL, CONFIG}:
            raise ValueError("試し版の差分が指定した2ファイルと一致しません")
        write_json(stage / "audit.json", audit)
        write_json(stage / "transfer.json",
                   {name: {"before": before[name], "after": after[name]} for name in before})
        FINAL.mkdir()
        track.replace(FINAL / "yabitsu")
        (stage / "audit.json").replace(OUTPUT / "work/p10_audit.json")
        (stage / "transfer.json").replace(OUTPUT / "transfer_p10.json")
    print(f"P10 KN5 {audit['triangles_before']:,} → {audit['triangles_after']:,} triangles")
    for key, detail in audit["models"].items():
        print(key, len(detail["accepted"]), len(detail["rejected"]), len(detail["unmapped"]),
              detail["target_before_triangles"], detail["retained_triangles"], detail.get("new_triangles", 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build()
