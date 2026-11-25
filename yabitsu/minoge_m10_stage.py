"""M09の複製に、蓑毛の宅地・東の石積み・北の林を組み込む。"""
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

BASE = WORK / "build_m09.final"
STAGE = WORK / "build_m10.final"


def sources():
    return {"m09": checksums(BASE / "yabitsu"), "formal": checksums(FORMAL),
            "approved": {name: checksums(ASSETS / name) for name in ("minoge_bus", "minoge_around")}}


def build(stage):
    from . import minoge_m10_east, minoge_m10_forest, minoge_m10_west

    initial = json.loads((stage / "protected_before.json").read_text())
    final = stage / "yabitsu"
    if final.exists():
        raise FileExistsError(final)
    layout = Layout()
    with TemporaryDirectory(dir=stage, prefix="assembly_") as directory:
        scratch = Path(directory)
        track = scratch / "yabitsu"
        clone_tree(BASE / "yabitsu", track)
        root = scratch / "meshes"
        root.mkdir()
        manifest = Manifest(root)
        changes = {}
        for name, part in (("west", minoge_m10_west), ("east", minoge_m10_east), ("forest", minoge_m10_forest)):
            print("区間の組み込み", name, flush=True)
            changes[name] = part.apply(track, layout, manifest, "minoge_m10")
        insert(track, manifest, "minoge_m10", alias_prefix="m10_ref_")
        actual = checksums(track)
        changed = sorted(k for k in actual if actual[k] != initial["m09"].get(k))
        if actual.keys() != initial["m09"].keys() or set(changed) - {MODEL, MAIN, NIGHT, "yabitsu_s3_dress.kn5"}:
            raise ValueError(f"変更対象ファイルを確認してください {changed}")
        if sources() != initial:
            raise ValueError("保護対象のハッシュが開始時と異なります")
        placements(stage, changes, base=BASE, previous="m09", version="m10")
        write_json(stage / "m10_build.json", changes)
        write_json(stage / "protected_after.json", {"changed_vs_m09": changed, "file_count": len(actual),
                   "protected_hashes_match": True, "formal_files": len(initial["formal"]),
                   "approved_files": sum(map(len, initial["approved"].values()))})
        track.rename(final)
    print("生成済み", final, changed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "build"))
    parser.add_argument("--stage", type=Path, default=STAGE)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage.parent != WORK.resolve() or not stage.name.startswith("build_m10."):
        raise ValueError("M10試験版の保存場所を指定してください")
    if args.action == "snapshot":
        stage.mkdir(exist_ok=True)
        path = stage / "protected_before.json"
        if path.exists():
            raise FileExistsError(path)
        write_json(path, sources())
    else:
        build(stage)
