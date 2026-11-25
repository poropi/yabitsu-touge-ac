"""M08の試験コースに、蓑毛の倉庫前と広場入口の配置修正を適用する。"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .kominoge_stage import checksums, clone_tree, write_json
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, MAIN, WORK, Layout
from .minoge_m02_stage import MODEL
from .minoge_m04_stage import ASSETS, NIGHT
from .minoge_m06_audit import source_placements
from .minoge_m08_stage import insert

BASE = WORK / "build_m08.final"
STAGE = WORK / "build_m09.final"


def sources():
    return {
        "m08": checksums(BASE / "yabitsu"),
        "formal": checksums(FORMAL),
        "approved": {name: checksums(ASSETS / name) for name in ("minoge_around", "minoge_bus")},
    }


def placements(stage, changes, *, base=BASE, previous="m08", version="m09"):
    record = json.loads((base / f"{previous}_placement.json").read_text())
    objects = source_placements(record)
    with np.load(base / f"{previous}_support_points.npz") as archive:
        supports = dict(archive)
    for section in changes.values():
        transforms = {
            key: (np.eye(3), np.asarray(shift))
            for field in ("placement_shifts", "placement_moves_enu_m")
            for key, shift in section.get(field, {}).items()
        }
        for key, transform in section.get("placement_transforms", {}).items():
            transforms[key] = np.array(transform["matrix"]), np.array(transform["translation"])
        for key, (rotation, translation) in transforms.items():
            old = objects[key]
            moved = replace(old, rotation=rotation @ old.rotation, delta=old.delta @ rotation.T + translation)
            record["placement"][key].update(
                rotation_matrix=moved.rotation.tolist(),
                final_bounds_m=[moved.xyz.min(0).tolist(), moved.xyz.max(0).tolist()],
                move_m=(moved.anchor - old.origin).tolist(),
            )
            supports[key] = supports[key] @ rotation.T + translation
        for key, points in section.get("support_replacements", {}).items():
            supports[key] = np.asarray(points)
        for key in section.get("removed_placements", []):
            del record["placement"][key]
            del supports[key]
    write_json(stage / f"{version}_placement.json", record)
    np.savez(stage / f"{version}_support_points.npz", **supports)


def build(stage):
    from . import minoge_m09_central, minoge_m09_warehouse

    initial = json.loads((stage / "protected_before.json").read_text())
    final = stage / "yabitsu"
    if final.exists():
        raise FileExistsError(final)
    layout = Layout()
    with TemporaryDirectory(dir=stage, prefix="assembly_") as temp:
        scratch = Path(temp)
        track = scratch / "yabitsu"
        clone_tree(BASE / "yabitsu", track)
        mesh_dir = scratch / "meshes"
        mesh_dir.mkdir()
        manifest = Manifest(mesh_dir)
        changes = {}
        for label, part in (("warehouse", minoge_m09_warehouse), ("central", minoge_m09_central)):
            print("組み込み", label, flush=True)
            changes[label] = part.apply(track, layout, manifest, "minoge_m09")
        if manifest.meshes:
            insert(track, manifest, "minoge_m09", alias_prefix="m09_ref_")
        checks = checksums(track)
        changed = sorted(key for key, digest in checks.items() if initial["m08"].get(key) != digest)
        if checks.keys() != initial["m08"].keys() or set(changed) - {MAIN, MODEL, NIGHT}:
            raise ValueError(f"試験版の想定外の変更 {changed}")
        if sources() != initial:
            raise ValueError("M08・正式版・承認モデルのハッシュが開始時と異なります")
        placements(stage, changes)
        write_json(stage / "m09_build.json", changes)
        write_json(stage / "protected_after.json", {
            "changed_vs_m08": changed, "file_count": len(checks), "formal_files": len(initial["formal"]),
            "approved_files": sum(map(len, initial["approved"].values())),
            "protected_hashes_match": True,
        })
        track.rename(final)
    print("生成済み", final, changed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "build"))
    parser.add_argument("--stage", type=Path, default=STAGE)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage.parent != WORK.resolve() or not stage.name.startswith("build_m09."):
        raise ValueError("出力先は work/build_m09.* に限ります")
    if args.action == "snapshot":
        stage.mkdir(exist_ok=True)
        output = stage / "protected_before.json"
        if output.exists():
            raise FileExistsError(output)
        write_json(output, sources())
    else:
        build(stage)
