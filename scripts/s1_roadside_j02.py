"""Stage the S1 roadside overlay and the upper Uehara junction on this Mac."""
import argparse
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory, mkdtemp

from scripts import s1_roadside_j01 as j01
from yabitsu import config, ext_config, kn5, kn5_patch, layouts
from yabitsu import s1_roadside as roadside
from yabitsu import s1_signal_uehara as uehara

EXT_CONFIG = "extension/ext_config.ini"
NIGHT_CONFIG = "extension/parts/night.ini"
SIGNAL_CONFIG = f"extension/parts/{uehara.MARKER}.ini"
SIGNAL_LUA = f"extension/{uehara.LUA}"


def patch_model(source, output, edits_for):
    with kn5_patch.open_flat(source) as flat:
        edits, removed = edits_for(flat)
        if not edits:
            return {"already_removed": True, "removed_faces": {}}
        output.parent.mkdir(parents=True, exist_ok=True)
        staged = output.with_suffix(".pending")
        flat.patch(staged, edits)
        kn5_patch.verify_patch(flat, staged, edits)
        untouched = len(flat.nodes) - len(edits)
    os.replace(staged, output)
    return {"removed_faces": removed, "untouched_nodes": untouched, "verified_unchanged_bytes": True}


def bus_identity(before, after):
    with kn5_patch.open_flat(before) as old, kn5_patch.open_flat(after) as new:
        bus_nodes = {name: node for name, node in old.nodes.items() if "s1_uehara_" not in name}
        for name, node in bus_nodes.items():
            if name not in new.nodes or old.raw(node) != new.raw(new.nodes[name]):
                raise ValueError(f"J01b バス停のノードが変わりました: {name}")
    old, new = kn5.read_kn5(before), kn5.read_kn5(after)
    bus_mats = [mat for mat in old["materials"] if "s1_uehara_" not in mat["name"]]
    bus_textures = {tex for mat in bus_mats for _, _, tex in mat["textures"]}
    if (new["materials"][:len(bus_mats)] != bus_mats
            or any(new["textures"].get(name) != old["textures"][name] for name in bus_textures)):
        raise ValueError("J01b バス停の材質またはテクスチャが変わりました")
    return len(bus_nodes)


def extension_changes(track, mesh_names, street_position, *, street_exists):
    night = (track / NIGHT_CONFIG).read_bytes()
    original = (track / EXT_CONFIG).read_bytes()
    ini = uehara.INI.encode()
    old_registration = rb"(?:\r?\n)*; ---- " + uehara.MARKER.encode() + rb" ----\r?\n"
    registered = list(re.finditer(old_registration, original))
    if registered:
        if len(registered) != 1 or not original[registered[0].end():].startswith(ini):
            raise ValueError("既存の J02 CSP 設定が想定と異なります")
    cleaned_night = uehara.remove_street_position(night, street_position, required=street_exists)
    cleaned_ext = uehara.remove_street_position(original, street_position, required=street_exists)
    if not street_exists and (cleaned_night != night or cleaned_ext != original):
        raise ValueError("旧柱の KN5 と照明設定で除去状態が一致しません")
    night, original = cleaned_night, cleaned_ext
    if not registered:
        original += f"\n\n; ---- {uehara.MARKER} ----\n".encode() + ini
    return {NIGHT_CONFIG: night, EXT_CONFIG: original, SIGNAL_CONFIG: ini,
            SIGNAL_LUA: uehara.bundle(mesh_names).encode()}


def build_from_clean_models(track, files):
    """Normal make_kn5 entry point after the six marked legacy devices are omitted."""
    with TemporaryDirectory(dir=track) as temp:
        work = Path(temp)
        output = work / roadside.FILENAME
        targets, survivors = uehara.source_signals()
        with kn5_patch.open_flat(track / uehara.MAIN) as main:
            if uehara.legacy_edits(main, targets, survivors)[0]:
                raise ValueError("通常組み立ての本体に旧信号が残っています。先にマニフェストを再生成してください")
        report, _ = uehara.build_overlay(work, output, track, files)
        environment = track / uehara.NIGHT
        if environment.is_file():
            staged_night = work / uehara.NIGHT
            result = patch_model(environment, staged_night, lambda flat: uehara.night_edits(flat, targets))
            if result["removed_faces"]:
                night_text = uehara.remove_street_position((track / NIGHT_CONFIG).read_bytes(),
                                                            uehara.old_street_position(targets))
                os.replace(staged_night, environment)
                (track / NIGHT_CONFIG).write_bytes(night_text)
        ext_config.write_part(track, uehara.MARKER, uehara.INI)
        (track / SIGNAL_LUA).write_text(uehara.bundle(report["signal_meshes"]), encoding="utf-8")
        ext_config.assemble(track)
        os.replace(output, track / roadside.FILENAME)
    return report


def assemble(stage, *, track=j01.TRACK):
    models, files = j01.read_layouts(track)
    before = {name: j01.digest(track / name) for name in sorted(
        {uehara.MAIN, uehara.NIGHT, "yabitsu_nagoki.kn5", EXT_CONFIG, NIGHT_CONFIG, *models})}
    j01.assemble(stage, track=track)
    out = stage / "yabitsu"
    old_bus = out / roadside.FILENAME
    targets, survivors = uehara.source_signals()
    bus_report = roadside.read_json(stage / "verification_j01b.json")
    source = out / uehara.MAIN if (out / uehara.MAIN).is_file() else track / uehara.MAIN
    main_report = patch_model(source, out / uehara.MAIN,
                              lambda flat: uehara.legacy_edits(flat, targets, survivors))
    night_report = patch_model(track / uehara.NIGHT, out / uehara.NIGHT,
                               lambda flat: uehara.night_edits(flat, targets))
    overrides = {name: out / name for name in files if (out / name).is_file()}
    with TemporaryDirectory(dir=stage) as temp:
        work = Path(temp)
        combined = work / roadside.FILENAME
        report, placements = uehara.build_overlay(work, combined, track, files, overrides=overrides)
        bus_count = bus_identity(old_bus, combined)
        if (track / roadside.FILENAME).is_file():
            bus_identity(track / roadside.FILENAME, combined)
        os.replace(combined, old_bus)
    if len(placements) != 19 or bus_count != 76:
        raise ValueError("J01b のバス停19本・76ノードが一致しません")
    for row, old in zip(placements, bus_report["placements"], strict=True):
        if any(row[key] != old[key] for key in row):
            raise ValueError(f"バス停の接地検査が変わりました: {row['id']}")
    for name, payload in extension_changes(
            track, report["signal_meshes"], uehara.old_street_position(targets),
            street_exists=bool(night_report["removed_faces"])).items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    linked = {file for raw in models.values() for file in roadside.model_files(raw)}
    with kn5_patch.open_flat(old_bus) as flat:
        textures = set(map(str.casefold, flat.textures))
        report["textures"] = [name for name in flat.textures if name.startswith("s1_uehara_")]
    for name in sorted(linked - {roadside.FILENAME}):
        with kn5_patch.open_flat(overrides.get(name, track / name)) as flat:
            if textures.intersection(map(str.casefold, flat.textures)):
                raise ValueError(f"{name}: 新しい KN5 とテクスチャ名が重複")
    for name in models:
        on_disk = (out / name).read_bytes()
        layout_name = name.removeprefix("models_").removesuffix(".ini")
        regenerated = layouts.kn5_files(layout_name, track_dir=out)
        # The package is overlaid on the base course; these two optional models
        # are read there when they are not among the replacements.
        expected = layouts.kn5_files(layout_name, track_dir=track)
        if roadside.FILENAME not in expected:
            expected.append(roadside.FILENAME)
        if roadside.model_files(on_disk) != expected or roadside.FILENAME not in regenerated:
            raise ValueError(f"{name}: 組み立て後のモデル登録が不一致です")
    # Compare the final output directly with the released main KN5. The only
    # allowed changes are the three J01b bus nodes and the four J02 signal nodes.
    main_allowed = set(main_report["removed_faces"]) | {
        f"s3_obj_{mat}" for mat in bus_report["removed"][uehara.MAIN].get("removed_faces", {})}
    if (out / uehara.MAIN).is_file():
        with kn5_patch.open_flat(track / uehara.MAIN) as base, kn5_patch.open_flat(out / uehara.MAIN) as final:
            edits = {name: final.raw(final.nodes[name]) if name in final.nodes else b"" for name in main_allowed}
            kn5_patch.verify_patch(base, out / uehara.MAIN, edits)
            main_report["untouched_vs_source"] = len(base.nodes) - len(main_allowed)
    if any(j01.digest(track / name) != checksum for name, checksum in before.items()):
        raise ValueError("組み立て中に入力ファイルが変わりました")
    transfer = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            name = path.relative_to(out).as_posix()
            base = track / name
            transfer.append({"path": name, "before_sha256": j01.digest(base) if base.is_file() else None,
                             "after_sha256": j01.digest(path), "bytes": path.stat().st_size})
    (stage / "transfer_j01b.json").unlink()
    j01.write_json(stage / "transfer_j02.json", {"relative_to": "yabitsu/", "files": transfer})
    j01.write_json(stage / "verification_j02.json", {
        "source_files_sha256": before, "ground_models": files, "layouts": sorted(models),
        "removed": {uehara.MAIN: main_report, uehara.NIGHT: night_report},
        "street_position_removed_ac": None if night_report.get("already_removed")
        else uehara.old_street_position(targets).tolist(), "bus_stops": 19, "bus_nodes_byte_equal": bus_count,
        "texture_name_collisions": [], **report,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    args = parser.parse_args()
    stage = Path(mkdtemp(prefix=".j02_pending.", dir=j01.WORK))
    try:
        assemble(stage, track=args.source_track)
    except Exception:
        print(f"J02の検査が停止。途中出力 {stage}", flush=True)
        raise
    output = stage.with_name(f"build_j02.{stage.name.rsplit('.', 1)[1]}")
    stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
