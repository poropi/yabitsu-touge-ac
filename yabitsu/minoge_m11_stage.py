"""M10 のコピーに蓑毛 M11 の南・中央・北の変更を組み込む。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .kominoge_stage import checksums, clone_tree, write_json
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, MAIN, WORK, Layout
from .minoge_m02_stage import MODEL
from .minoge_m04_stage import ASSETS, NIGHT
from .minoge_m08_stage import insert
from .minoge_m09_stage import placements

BASE = WORK / "build_m10.final"
STAGE = WORK / "build_m11.final"


def sources():
    return {"m10": checksums(BASE / "yabitsu"), "formal": checksums(FORMAL),
            "approved": {name: checksums(ASSETS / name) for name in ("minoge_bus", "minoge_around")}}


def build(stage):
    from . import minoge_m11_south, minoge_m11_central, minoge_m11_north

    initial = json.loads((stage / "protected_before.json").read_text())
    if (stage / "yabitsu").exists():
        raise FileExistsError(stage / "yabitsu")
    layout = Layout()
    with TemporaryDirectory(dir=stage, prefix="assembly_") as directory:
        scratch = Path(directory)
        track = scratch / "yabitsu"
        clone_tree(BASE / "yabitsu", track)
        root = scratch / "meshes"
        root.mkdir()
        manifest = Manifest(root)
        changes = {}
        for name, part in (("south", minoge_m11_south), ("central", minoge_m11_central), ("north", minoge_m11_north)):
            print("組み込み", name, flush=True)
            changes[name] = part.apply(track, layout, manifest, "minoge_m11")
        insert(track, manifest, "minoge_m11", alias_prefix="m11_ref_")
        actual = checksums(track)
        changed = sorted(k for k in actual if actual[k] != initial["m10"].get(k))
        allowed = {MODEL, MAIN, NIGHT, "yabitsu_s3_dress.kn5", "yabitsu_trees_light.kn5"}
        if actual.keys() != initial["m10"].keys() or set(changed) - allowed:
            raise ValueError(f"変更対象ファイルを確認してください {changed}")
        if sources() != initial:
            raise ValueError("M10・正式版・承認モデルのハッシュが開始時と異なります")
        placements(stage, changes, base=BASE, previous="m10", version="m11")
        write_json(stage / "m11_build.json", changes)
        write_json(stage / "protected_after.json", {"changed_vs_m10": changed, "file_count": len(actual),
                   "protected_hashes_match": True, "formal_files": len(initial["formal"]),
                   "approved_files": sum(map(len, initial["approved"].values()))})
        track.rename(stage / "yabitsu")
    print("生成済み", stage / "yabitsu", changed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "build"))
    parser.add_argument("--stage", type=Path, default=STAGE)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage.parent != WORK.resolve() or not stage.name.startswith("build_m11."):
        raise ValueError("M11 の試験版フォルダを指定してください")
    if args.action == "snapshot":
        stage.mkdir(exist_ok=True)
        path = stage / "protected_before.json"
        if path.exists():
            raise FileExistsError(path)
        write_json(path, sources())
    else:
        build(stage)
