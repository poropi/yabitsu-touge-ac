"""Stage surveyed S1 bus positions against the saved J03 course."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp

from scripts import s1_roadside_j01 as j01
from scripts import s1_roadside_j03 as j03
from yabitsu import kn5_patch
from yabitsu import s1_roadside as roadside
from yabitsu import s1_roadside_asset as bus

J03 = j01.WORK / "build_j03.4kf4li22"


def checksums(root):
    return {p.relative_to(root).as_posix(): j01.digest(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def replace_bus_nodes(previous, generated, output):
    with kn5_patch.open_flat(previous) as before, kn5_patch.open_flat(generated) as new:
        edits = {name: b"" for name in before.nodes if bus.BUS_NODE.fullmatch(name)}
        if len(edits) != 76 or new.nodes.keys() - edits.keys():
            raise ValueError("J03 のバス停76ノードと新しい部品名が対応しません")
        for name, node in new.nodes.items():
            if before.materials[before.nodes[name].material] != new.materials[node.material]:
                raise ValueError(f"J03 の材質と一致しません: {name}")
            if before.nodes[name].material != node.material:
                raise ValueError(f"J03 の材質番号と一致しません: {name}")
            edits[name] = new.raw(node)
        for name, (start, end) in new.texture_ranges.items():
            a, b = before.texture_ranges[name]
            if before.data[a:b] != new.data[start:end]:
                raise ValueError(f"J03 のバス停テクスチャと一致しません: {name}")
        before.patch(output, edits)
        kn5_patch.verify_patch(before, output, edits)
        return {
            "old_bus_nodes": len(edits), "new_bus_nodes": len(new.nodes),
            "bus_nodes_changed": sum(before.raw(before.nodes[n]) != raw for n, raw in edits.items()),
            "other_nodes_byte_equal": len(before.nodes) - len(edits),
            "textures_materials_and_root_byte_equal": True,
        }


def verify_normal_build(stage, base, previous, files):
    output = stage / "yabitsu"
    expected = j01.digest(output / roadside.FILENAME)
    with TemporaryDirectory(dir=stage) as temp:
        work = Path(temp)
        for name in files:
            source = previous / name
            if not source.is_file():
                source = base / name
            (work / name).symlink_to(source.resolve())
        for path in (previous / "extension").rglob("*"):
            if path.is_file():
                target = work / path.relative_to(previous)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        reports = j03.build_from_clean_models(work, files)
        if j01.digest(work / roadside.FILENAME) != expected:
            raise ValueError("通常の組み込み経路の KN5 が J04 と一致しません")
        for path in (work / "extension").rglob("*"):
            if path.is_file() and j01.digest(path) != j01.digest(previous / path.relative_to(work)):
                raise ValueError(f"通常の組み込み経路で J03 の設定が変わります: {path}")
        for row in reports.values():
            if not row["signal_meshes"]:
                raise ValueError("通常の組み込み経路で信号灯が読めません")
    return expected


def assemble(stage, *, track, j03_stage):
    source_before = checksums(track)
    previous = j03_stage / "yabitsu"
    j03_transfer = roadside.read_json(j03_stage / "transfer_j03.json")["files"]
    j03_hashes = {r["path"]: r["after_sha256"] for r in j03_transfer}
    if checksums(previous) != j03_hashes:
        raise ValueError("保存済み J03 が送付一覧と一致しません")
    if any(source_before.get(r["path"]) != r["before_sha256"] for r in j03_transfer):
        raise ValueError("保存済み J03 の元ファイルが正式版と一致しません")
    out = stage / "yabitsu"
    out.mkdir()
    for name in j03_hashes.keys() - {roadside.FILENAME}:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous / name, target)

    _, files = j01.read_layouts(previous)
    overrides = {name: previous / name for name in files if (previous / name).is_file()}
    road_stops, town_stops, section = roadside.sources()
    with TemporaryDirectory(dir=stage) as temp:
        work = Path(temp)
        model, _, rows = bus.build_asset(work, work / roadside.FILENAME, track, files,
                                        road_stops + town_stops, section, overrides=overrides)
        byte_check = replace_bus_nodes(previous / roadside.FILENAME, model, out / roadside.FILENAME)
    normal_sha = verify_normal_build(stage, track, previous, files)
    final = checksums(out)
    if final.keys() != j03_hashes.keys() or any(final[n] != j03_hashes[n] for n in final if n != roadside.FILENAME):
        raise ValueError("バス停 KN5 以外に J03 との違いがあります")
    if checksums(track) != source_before or checksums(previous) != j03_hashes:
        raise ValueError("元のコースが実行中に変化しました")
    transfers = [{"path": name, "before_sha256": source_before.get(name),
                  "j03_sha256": j03_hashes[name], "after_sha256": checksum,
                  "bytes": (out / name).stat().st_size}
                 for name, checksum in final.items()]
    j01.write_json(stage / "transfer_j04.json", {"relative_to": "yabitsu/", "files": transfers})
    j01.write_json(stage / "source_integrity_j04.json", {
        "formal_files_sha256": source_before, "formal_all_byte_equal": True,
        "j03_files_sha256": j03_hashes, "j03_stage_unchanged": True,
    })
    j01.write_json(stage / "verification_j04.json", {
        "ground_models": files, "placements": rows, "kn5_byte_check": byte_check,
        "other_files_byte_equal": len(final) - 1, "normal_build_sha256": normal_sha,
        "limits_m": {"float": bus.MAX_FLOAT_M, "burial": bus.MAX_BURIAL_M,
                     "road_height_difference": bus.MAX_ROAD_DELTA_M, "lateral_step": bus.LATERAL_STEP_M},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    parser.add_argument("--j03", type=Path, default=J03)
    args = parser.parse_args()
    stage = Path(mkdtemp(prefix=".j04_pending.", dir=j01.WORK))
    try:
        assemble(stage, track=args.source_track, j03_stage=args.j03)
    except Exception:
        print(f"J04 の途中出力 {stage}", flush=True)
        raise
    output = stage.with_name(f"build_j04.{stage.name.rsplit('.', 1)[1]}")
    stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
