"""Build and verify a J05 transfer package from the saved J04 course."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from scripts import s1_roadside_j01 as j01, s1_roadside_j02 as j02
from scripts import s1_roadside_j03 as j03, s1_roadside_j04 as j04
from yabitsu import kn5_patch, s1_roadside as roadside, s1_signals as signals
from yabitsu import s1_signal_uehara as legacy
from yabitsu.s1_crosswalk import SITE

J04 = j01.WORK / "build_j04.q45r4289"
RECT_PREFIX = "s1_s3_16_bus_"
CHANGES = {legacy.MAIN, legacy.NIGHT, roadside.FILENAME, j02.NIGHT_CONFIG, j02.EXT_CONFIG}


def verify_overlay(previous, output, report):
    with kn5_patch.open_flat(previous) as old, kn5_patch.open_flat(output) as new:
        prior_bus = {name for name in old.nodes if name.startswith(RECT_PREFIX)}
        new_bus = {name for name in new.nodes if name.startswith(RECT_PREFIX + "rect_")}
        crosswalk = set(report["signal_meshes"])
        unchanged = set(old.nodes) - prior_bus
        if (len(prior_bus) != 4 or not new_bus or set(new.nodes) != unchanged | new_bus | crosswalk
                or any(SITE.prefix not in n for n in crosswalk)):
            raise ValueError("角型バス停と横断歩道の標識以外にノードの追加・削除があります")
        if (old.data[old.count_at + 4:old.children_at] != new.data[new.count_at + 4:new.children_at]
                or old.root != new.root or old.materials != new.materials[:len(old.materials)]):
            raise ValueError("J04 の KN5 ルートまたは材質番号が変わりました")
        for n in unchanged:
            if old.raw(old.nodes[n]) != new.raw(new.nodes[n]):
                raise ValueError(f"J04 の対象外ノードが変わりました: {n}")
        for (a, b), (c, d) in zip(old.material_ranges, new.material_ranges):
            if old.data[a:b] != new.data[c:d]:
                raise ValueError("J04 の材質定義のバイトが変わりました")
        for name, (a, b) in old.texture_ranges.items():
            c, d = new.texture_ranges[name]
            if old.data[a:b] != new.data[c:d]:
                raise ValueError(f"J04 の絵のバイトが変わりました: {name}")
        return {"nodes_byte_equal": len(unchanged), "bus_nodes_byte_equal": len(unchanged) - 70,
                "signal_nodes_byte_equal": len([n for n in unchanged
                                                if "s1_uehara_" in n or "s1_fujidana_" in n]),
                "materials_byte_equal": len(old.materials), "textures_byte_equal": len(old.textures),
                "new_materials": new.materials[len(old.materials):],
                "new_textures": sorted(set(new.textures) - set(old.textures)),
                "old_s3_16_nodes": sorted(prior_bus), "new_s3_16_nodes": sorted(new_bus)}


def verify_stops(old_rows, rows):
    old = {row["id"]: row for row in old_rows}
    new = {row["id"]: row for row in json.loads(json.dumps(rows))}
    if len(new) != 19 or new.keys() != old.keys():
        raise ValueError("バス停19か所が J04 と一致しません")
    for key in old.keys() - {"s3_16"}:
        if old[key] != new[key]:
            diff = {k: (old[key].get(k), new[key].get(k)) for k in old[key].keys() | new[key].keys()
                    if old[key].get(k) != new[key].get(k)}
            raise ValueError(f"{key}: J04 の配置・検査値と一致しません: {diff}")
    base, rect = old["s3_16"], new["s3_16"]
    xy_error = float(np.linalg.norm(np.asarray(rect["position_origin_m"][:2]) - base["xy_m"]))
    z_error = abs(rect["base_bottom_z_m"] - base["base_bottom_z_m"])
    if (rect["shape"] != "rect" or rect["triangles"] != 304 or xy_error > .001 or z_error > .001
            or any(rect[k] != base[k] for k in
                   ("placed_s_m", "placed_lat_m", "front_bearing_deg", "ground_source"))):
        raise ValueError("角型の位置・高さ・向きまたは304三角形が設計と異なります")
    return {"other_stops_equal": 18, "xy_readback_delta_m": xy_error, "bottom_delta_m": z_error,
            "bearing_delta_deg": 0., "previous": base, "rect": rect}


def verify_normal_build(stage, base, previous, output, files):
    with TemporaryDirectory(dir=stage) as temp:
        work = Path(temp)
        for name in files:
            source = output / name if name == legacy.MAIN else previous / name
            if not source.is_file():
                source = base / name
            target = work / name
            if name == legacy.NIGHT:
                shutil.copy2(source, target)
            else:
                target.symlink_to(source.resolve())
        shutil.copytree(previous / "extension", work / "extension")
        report = j03.build_from_clean_models(work, files)
        if set(report) != {"uehara", "fujidana", "crosswalk"}:
            raise ValueError("通常の組み込み経路の交差点・横断歩道が不一致です")
        names = {roadside.FILENAME, legacy.NIGHT}
        names.update(p.relative_to(work).as_posix() for p in (work / "extension").rglob("*") if p.is_file())
        hashes = {n: j01.digest(work / n) for n in sorted(names)}
        if any(checksum != j01.digest(output / name) for name, checksum in hashes.items()):
            raise ValueError("通常の組み込み経路の KN5 または設定が J05 と一致しません")
        return hashes


def assemble(stage, *, track=j01.TRACK, j04_stage=J04):
    source = j04.checksums(track)
    previous = j04_stage / "yabitsu"
    transfer = roadside.read_json(j04_stage / "transfer_j04.json")["files"]
    j04_hashes = {row["path"]: row["after_sha256"] for row in transfer}
    if j04.checksums(previous) != j04_hashes:
        raise ValueError("保存済み J04 が送付一覧と一致しません")
    if any(source.get(row["path"]) != row["before_sha256"] for row in transfer):
        raise ValueError("保存済み J04 の元ファイルが正式版と一致しません")
    out = stage / "yabitsu"
    for name in j04_hashes.keys() - CHANGES:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous / name, target)

    groups, survivors = signals.source_signals()
    if survivors:
        raise ValueError("旧 S1 信号の置換対象から漏れがあります")
    targets = {"crosswalk": groups["crosswalk"]}
    positions = j03.street_positions(targets)
    main = j02.patch_model(previous / legacy.MAIN, out / legacy.MAIN,
                           lambda flat: j03.main_edits(flat, targets, []))
    night = j03.patch_night(previous / legacy.NIGHT, out / legacy.NIGHT, targets, positions)
    if not main["removed_faces"] or not night["removed_faces"]:
        raise ValueError("J04 の旧信号が本体または環境 KN5 に見つかりません")
    with kn5_patch.open_flat(out / legacy.MAIN) as flat:
        if j03.main_edits(flat, groups, survivors)[0] or any("s3_signal" in n for n in flat.nodes):
            raise ValueError("J05 に旧 S1 信号が残っています")
    models, files = j01.read_layouts(previous)
    overrides = {name: out / name for name in files if (out / name).is_file()}
    with TemporaryDirectory(dir=stage) as temp:
        reports, rows = signals.build_overlay(Path(temp), out / roadside.FILENAME, track, files, overrides=overrides)
    overlay = verify_overlay(previous / roadside.FILENAME, out / roadside.FILENAME, reports["crosswalk"])
    j04_placements = roadside.read_json(j04_stage / "verification_j04.json")["placements"]
    stops = verify_stops(j04_placements, rows)
    parts = j03.extension_payloads(previous, reports, positions, night)
    for name, data in parts.items():
        if name in CHANGES:
            if legacy.remove_street_position(data, positions["crosswalk"], required=False) != data:
                raise ValueError(f"{name}: 旧柱の照明位置が残っています")
            (out / name).write_bytes(data)
        elif data != (previous / name).read_bytes():
            raise ValueError(f"上原入口または藤棚の信号設定が変わりました: {name}")

    linked = {file for raw in models.values() for file in roadside.model_files(raw)}
    j03.validate_texture_names(track, linked, out / roadside.FILENAME, overrides)
    normal = verify_normal_build(stage, track, previous, out, files)
    final = j04.checksums(out)
    changed = {n for n in final if final[n] != j04_hashes.get(n)}
    if changed != CHANGES or final.keys() != j04_hashes.keys():
        raise ValueError(f"J04 からのファイル差分が不一致です: {sorted(changed)}")
    if j04.checksums(track) != source or j04.checksums(previous) != j04_hashes:
        raise ValueError("正式版または J04 が実行中に変化しました")
    transfers = [{"path": n, "before_sha256": source.get(n), "j04_sha256": j04_hashes[n],
                  "after_sha256": checksum, "bytes": (out / n).stat().st_size}
                 for n, checksum in final.items()]
    j01.write_json(stage / "transfer_j05.json", {"relative_to": "yabitsu/", "files": transfers})
    j01.write_json(stage / "source_integrity_j05.json", {
        "formal_files_sha256": source, "formal_all_byte_equal": True,
        "j04_files_sha256": j04_hashes, "j04_stage_unchanged": True,
    })
    j01.write_json(stage / "verification_j05.json", {
        "ground_models": files, "layouts": sorted(models), "placements": rows, "rect": stops,
        "removed_legacy_signals": targets["crosswalk"], "legacy_signals_remaining": survivors,
        "removed": {legacy.MAIN: main, legacy.NIGHT: night}, "crosswalk": reports["crosswalk"],
        "overlay_byte_check": overlay, "other_files_byte_equal": len(final) - len(CHANGES),
        "texture_name_collisions": [], "texture_checked_models": sorted(linked),
        "normal_build_sha256": normal,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    parser.add_argument("--j04", type=Path, default=J04)
    args = parser.parse_args()
    stage = Path(mkdtemp(prefix=".j05_pending.", dir=j01.WORK))
    try:
        assemble(stage, track=args.source_track, j04_stage=args.j04)
    except Exception:
        print(f"J05 の途中出力 {stage}", flush=True)
        raise
    ready = stage.with_name(f"build_j05.{stage.name.rsplit('.', 1)[1]}")
    stage.rename(ready)
    print(ready)


if __name__ == "__main__":
    main()
