"""Stage the S1 roadside overlay and precisely patch the two released base KN5s."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from yabitsu import acdata, config, kn5_patch, layouts
from yabitsu import s1_roadside as roadside
from yabitsu import s1_roadside_asset as asset

TRACK = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
WORK = config.COMPARE_DIR / "s1_signals_bus/integrate/work"
LAYOUTS = {f"models_{course}_{direction}.ini"
           for course in ("s1", "s2", "s3", "s4", "s5", "full_kitahara")
           for direction in ("up", "down")}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_layouts(track):
    paths = {p.name: p for p in track.glob("models_*.ini")}
    if paths.keys() != LAYOUTS:
        raise ValueError(f"12 レイアウトの構成が不一致: {sorted(paths.keys() ^ LAYOUTS)}")
    models = {name: p.read_bytes() for name, p in sorted(paths.items())}
    file_sets = [set(roadside.model_files(raw)) for raw in models.values()]
    common = set.intersection(*file_sets)
    if (not all(name.endswith("_objects.kn5") for name in set.union(*file_sets) - common)
            or not set(roadside.LEGACY_FILES) <= common):
        raise ValueError("12 レイアウトの共通 KN5 が不一致")
    return models, sorted(common - {roadside.FILENAME})


def remove_legacy(track, trackdir, road_stops, town_stops):
    """Patch only legacy KN5s that still contain the old bus-stop boards."""
    old_base, report = {}, {}
    for (name, (prefix, expected)), stops in zip(roadside.LEGACY_FILES.items(),
                                                 (road_stops, town_stops), strict=True):
        if len(stops) != expected:
            raise ValueError(f"{name}: 旧標識の本数が不一致です")
        with kn5_patch.open_flat(track / name) as flat:
            if f"{prefix}_sign_bus" not in flat.nodes:
                # A full regeneration skips the marked legacy objects.
                report[name] = {"already_removed": True}
                continue
            edit, heights, counts = roadside.legacy_edits(flat, prefix, stops)
            if {roadside.mesh_lod(flat.data, flat.nodes[n]) for n in edit} != {asset.LOD}:
                raise ValueError(f"{name}: 旧標識の描画距離が揃っていません")
            old_base.update(heights)
            output = trackdir / name
            flat.patch(output, edit)
            kn5_patch.verify_patch(flat, output, edit)
            report[name] = {
                "removed_faces": counts,
                "removed_nodes": [node for node, payload in edit.items() if not payload],
                "untouched_nodes": len(flat.nodes) - len(edit),
                "verified_unchanged_bytes": True,
            }
    return old_base, report


def assemble(stage, *, check=False, track=TRACK):
    start = perf_counter()
    models, files = read_layouts(track)
    originals = {*roadside.LEGACY_FILES, *(name for name in files if name == "yabitsu_nagoki_start.kn5")}
    before = {name: digest(track / name) for name in sorted(originals)}
    road_stops, town_stops, road = roadside.sources()
    trackdir = stage / "yabitsu"
    trackdir.mkdir()
    old_base, old_rows = ({}, {}) if check else remove_legacy(track, trackdir, road_stops, town_stops)
    overrides = {name: trackdir / name for name in roadside.LEGACY_FILES if (trackdir / name).is_file()}
    with TemporaryDirectory(dir=stage) as scratch:
        new, loaded, rows = asset.build_asset(Path(scratch), trackdir / roadside.FILENAME,
                                             track, files, road_stops + town_stops, road, overrides=overrides)
    textures = {name.casefold() for name in loaded["textures"]}
    for name in sorted({model for raw in models.values() for model in roadside.model_files(raw)} - {new.name}):
        with kn5_patch.open_flat(overrides.get(name, track / name)) as flat:
            collisions = textures & {texture.casefold() for texture in flat.textures}
            if collisions:
                raise ValueError(f"{name}: テクスチャ名が重複します: {sorted(collisions)}")
    for row in rows:
        z = old_base.get(row["id"])
        row["old_stone_z_m"] = z
        if z is not None:
            row["new_minus_old_m"] = row["base_bottom_z_m"] - z
    transfer = [{"path": new.name, "before_sha256": digest(track / new.name) if (track / new.name).is_file() else None,
                 "after_sha256": digest(new)}]
    if not check:
        for name in overrides:
            transfer.append({"path": name, "before_sha256": before[name], "after_sha256": digest(trackdir / name)})
        for name, raw in models.items():
            original_files = roadside.model_files(raw)
            payload = raw if roadside.FILENAME in original_files else roadside.add_model(raw)
            target = trackdir / name
            # Exercise the same writer used by full and partial course builds.
            layout_name = name.removeprefix("models_").removesuffix(".ini")
            expected_files = [model for model in original_files if model != roadside.FILENAME]
            regenerated = layouts.kn5_files(layout_name, track_dir=track)
            if [model for model in regenerated if model != roadside.FILENAME] != expected_files:
                raise ValueError(f"{name}: 通常の組み立て直しでモデル一覧が変わります")
            acdata.write_models_ini(target, [*expected_files, roadside.FILENAME])
            written = target.read_bytes()
            if written != payload:
                raise ValueError(f"{name}: 通常の組み立て直しで INI のバイト列が変わります")
            transfer.append({"path": name, "before_sha256": sha256(models[name]).hexdigest(),
                             "after_sha256": sha256(written).hexdigest()})
        if {p.name for p in trackdir.iterdir()} != {row["path"] for row in transfer}:
            raise ValueError("送付一覧と試験フォルダの内容が異なります")
        write_json(stage / "transfer_j01b.json", {"relative_to": "yabitsu/", "files": transfer})
    if any(digest(track / name) != digest0 for name, digest0 in before.items()):
        raise ValueError("実行中に元 KN5 が変わりました")
    if any((track / name).read_bytes() != raw for name, raw in models.items()):
        raise ValueError("実行中に元 INI が変わりました")
    write_json(stage / "verification_j01b.json", {
        "check_only": check, "elapsed_s": perf_counter() - start,
        "base_files_sha256": before, "ground_models": files,
        "removed": old_rows, "layouts_checked": 0 if check else len(models), "lod": asset.LOD,
        "limits_m": {"max_float": asset.MAX_FLOAT_M, "max_burial": asset.MAX_BURIAL_M,
                     "max_road_delta": asset.MAX_ROAD_DELTA_M},
        "sites": len(road_stops) + len(town_stops), "signs": len(rows), "placements": rows,
        "triangles": sum(row["triangles"] for row in rows), "textures": list(loaded["textures"]),
        "texture_name_collisions": [],
        "kn5_size_bytes": new.stat().st_size,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="新KN5と検査結果だけを出し、既存KN5とモデルINIの写しを作らない")
    parser.add_argument("--source-track", type=Path, default=TRACK,
                        help="地面とモデルINIを読むコースフォルダ")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    # Publish a build_j01b directory only after all checks have passed.
    pending = Path(mkdtemp(prefix=".j01b_pending.", dir=WORK))
    try:
        assemble(pending, check=args.check, track=args.source_track)
    except Exception:
        print(f"J01b の検査が止まりました。途中出力: {pending}", flush=True)
        raise
    tag = "check" if args.check else "build"
    out = pending.with_name(f"{tag}_j01b.{pending.name.rsplit('.', 1)[1]}")
    pending.rename(out)
    print(out)


if __name__ == "__main__":
    main()
