"""Build the two S1 signal junctions and the existing roadside signs on this Mac."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from scripts import s1_roadside_j01 as j01
from scripts import s1_roadside_j02 as j02
from yabitsu import ext_config, kn5_patch
from yabitsu import s1_roadside as roadside
from yabitsu import s1_signal_uehara as legacy
from yabitsu import s1_signals as signals


def street_positions(groups):
    notes = {site.key: site.street_note for site in signals.JUNCTIONS}
    notes["crosswalk"] = "s=2101 の停止線（上り）"
    return {key: legacy.old_street_position(rows, notes[key]) for key, rows in groups.items()}


def main_edits(flat, groups, survivors):
    return legacy.legacy_edits(flat, [row for group in groups.values() for row in group], survivors)


def update_lighting(raw, positions, removed):
    for key, position in positions.items():
        cleaned = legacy.remove_street_position(raw, position, required=key in removed)
        if key not in removed and cleaned != raw:
            raise ValueError(f"{key}: 旧街灯の面と設定の除去状態が異なります")
        raw = cleaned
    return raw


def register_sections(raw, parts):
    for site in signals.JUNCTIONS:
        name = site.marker
        ini = parts[f"extension/parts/{name}.ini"]
        marker = f"; ---- {name} ----\n".encode()
        if marker in raw:
            if raw.count(marker) != 1 or not raw.split(marker)[1].startswith(ini):
                raise ValueError(f"既存の CSP 設定が想定と異なります: {name}")
        else:
            raw += b"\n\n" + marker + ini
    return raw


def extension_payloads(track, reports, positions, night_report):
    removed_sites = set(night_report["positions_removed"])
    result = {}
    for site in signals.JUNCTIONS:
        result[f"extension/parts/{site.marker}.ini"] = site.ini.encode()
        result[f"extension/{site.marker}.lua"] = signals.bundle(site, reports[site.key]["signal_meshes"]).encode()
    for name in (j02.NIGHT_CONFIG, j02.EXT_CONFIG):
        path = track / name
        if path.is_file():
            raw = update_lighting(path.read_bytes(), positions, removed_sites)
            result[name] = register_sections(raw, result) if name == j02.EXT_CONFIG else raw
        elif name == j02.NIGHT_CONFIG and removed_sites:
            raise ValueError(f"旧街灯の設定がありません: {path}")
    return result


def patch_night(source, output, groups, positions):
    positions_removed = {}

    def inspect(flat):
        edits, counts = {}, {}
        for key, group in groups.items():
            changes, faces = legacy.night_edits(flat, group, street_position=positions[key])
            if changes.keys() & edits.keys():
                raise ValueError("旧信号の夜間面が重複しています")
            edits.update(changes)
            counts.update(faces)
            if changes:
                positions_removed[key] = positions[key].tolist()
        return edits, counts

    return {**j02.patch_model(source, output, inspect), "positions_removed": positions_removed}


def put_extension(out, payloads):
    for name, raw in payloads.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if j02.EXT_CONFIG not in payloads:
        ext_config.assemble(out)


def validate_texture_names(track, files, overlay, overrides):
    with kn5_patch.open_flat(overlay) as flat:
        textures = set(map(str.casefold, flat.textures))
        if len(textures) != len(flat.textures):
            raise ValueError("S1の道ばた用KN5で絵の名前が重複しています")
        result = {site.key: [name for name in flat.textures if name.startswith(site.prefix)]
                  for site in signals.JUNCTIONS}
    for name in sorted(files - {roadside.FILENAME}):
        with kn5_patch.open_flat(overrides.get(name, track / name)) as flat:
            if textures.intersection(map(str.casefold, flat.textures)):
                raise ValueError(f"{name}: 新KN5と絵の名前が重複しています")
    return result


def build_from_clean_models(track, files, *, include_crosswalk=True):
    """Normal make_kn5 path, using the current bus placements and clean main model."""
    groups, survivors = signals.source_signals(include_crosswalk=include_crosswalk)
    positions = street_positions(groups)
    with kn5_patch.open_flat(track / legacy.MAIN) as main:
        if main_edits(main, groups, survivors)[0]:
            raise ValueError("本体に旧信号が残っています。先にマニフェストを再生成してください")
    with TemporaryDirectory(dir=track) as temp:
        work = Path(temp)
        output = work / roadside.FILENAME
        staged_night = work / legacy.NIGHT
        night_report = {"positions_removed": {}}
        night = track / legacy.NIGHT
        if night.is_file():
            night_report = patch_night(night, staged_night, groups, positions)
        overrides = {legacy.NIGHT: staged_night} if staged_night.is_file() else {}
        report, _ = signals.build_overlay(work, output, track, files, overrides=overrides,
                                          include_crosswalk=include_crosswalk)
        validate_texture_names(track, set(files), output, overrides)
        payloads = extension_payloads(track, report, positions, night_report)
        if staged_night.is_file():
            os.replace(staged_night, night)
        put_extension(track, payloads)
        os.replace(output, track / roadside.FILENAME)
    return report


def assemble(stage, *, track=j01.TRACK):
    models, files = j01.read_layouts(track)
    before = {name: j01.digest(track / name) for name in sorted(
        {legacy.MAIN, legacy.NIGHT, "yabitsu_nagoki.kn5", j02.EXT_CONFIG, j02.NIGHT_CONFIG, *models})}
    j01.assemble(stage, track=track)
    out = stage / "yabitsu"
    overlay = out / roadside.FILENAME
    groups, survivors = signals.source_signals(include_crosswalk=False)
    positions = street_positions(groups)
    source = out / legacy.MAIN if (out / legacy.MAIN).is_file() else track / legacy.MAIN
    main_report = j02.patch_model(source, out / legacy.MAIN, lambda flat: main_edits(flat, groups, survivors))
    night_report = patch_night(track / legacy.NIGHT, out / legacy.NIGHT, groups, positions)
    overrides = {name: out / name for name in files if (out / name).is_file()}
    bus_report = roadside.read_json(stage / "verification_j01b.json")
    with TemporaryDirectory(dir=stage) as temp:
        work = Path(temp)
        combined = work / roadside.FILENAME
        report, placements = signals.build_overlay(work, combined, track, files, overrides=overrides,
                                                   include_crosswalk=False)
        bus_count = j02.bus_identity(overlay, combined)
        os.replace(combined, overlay)
    if len(placements) != 19 or bus_count != 76:
        raise ValueError("J01b のバス停19本・76ノードが一致しません")
    for row, old in zip(placements, bus_report["placements"], strict=True):
        if any(row[key] != old[key] for key in row):
            raise ValueError(f"バス停の接地検査が変わりました: {row['id']}")
    put_extension(out, extension_payloads(track, report, positions, night_report))
    linked = {file for raw in models.values() for file in roadside.model_files(raw)}
    textures = validate_texture_names(track, linked, overlay, overrides)
    for name, raw in models.items():
        expected = raw if roadside.FILENAME in roadside.model_files(raw) else roadside.add_model(raw)
        if (out / name).read_bytes() != expected:
            raise ValueError(f"{name}: 元のモデル登録に変更があります")
    allowed = set(main_report["removed_faces"]) | {
        f"s3_obj_{mat}" for mat in bus_report["removed"][legacy.MAIN].get("removed_faces", {})}
    if (out / legacy.MAIN).is_file():
        with kn5_patch.open_flat(track / legacy.MAIN) as base, kn5_patch.open_flat(out / legacy.MAIN) as final:
            edits = {name: final.raw(final.nodes[name]) if name in final.nodes else b"" for name in allowed}
            kn5_patch.verify_patch(base, out / legacy.MAIN, edits)
            main_report["untouched_vs_source"] = len(base.nodes) - len(allowed)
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
    j01.write_json(stage / "transfer_j03.json", {"relative_to": "yabitsu/", "files": transfer})
    j01.write_json(stage / "verification_j03.json", {
        "source_files_sha256": before, "ground_models": files, "layouts": sorted(models),
        "removed": {legacy.MAIN: main_report, legacy.NIGHT: night_report},
        "retained_legacy_signals": survivors, "bus_stops": len(placements), "bus_nodes_byte_equal": bus_count,
        "texture_name_collisions": [], "signal_textures": textures, "junctions": report,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    args = parser.parse_args()
    stage = Path(mkdtemp(prefix=".j03_pending.", dir=j01.WORK))
    try:
        assemble(stage, track=args.source_track)
    except Exception:
        print(f"J03の検査が停止。途中出力 {stage}", flush=True)
        raise
    output = stage.with_name(f"build_j03.{stage.name.rsplit('.', 1)[1]}")
    stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
