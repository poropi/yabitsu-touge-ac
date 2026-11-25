"""蓑毛M11の複製に、写真で特定した3箇所の変更を組み込む。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.minoge_m02_preview import read
from .kominoge_stage import checksums, clone_tree, write_json
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, WORK, Layout
from .minoge_m02_stage import MODEL
from .minoge_m04_stage import ASSETS, NIGHT
from .minoge_m08_stage import insert
from .minoge_m09_stage import placements

BASE = WORK / "build_m11.final"
STAGE = WORK / "build_m12.final"


def sources():
    return {"m11": checksums(BASE / "yabitsu"), "formal": checksums(FORMAL),
            "approved": {name: checksums(ASSETS / name) for name in ("minoge_bus", "minoge_around")}}


def build():
    from . import minoge_m12_trees, minoge_m12_board, minoge_m12_warehouse

    initial = read(STAGE / "protected_before.json")
    if (STAGE / "yabitsu").exists():
        raise FileExistsError(STAGE / "yabitsu")
    layout = Layout()
    with TemporaryDirectory(dir=STAGE, prefix="assembly_") as tmp:
        folder = Path(tmp)
        track = folder / "yabitsu"
        clone_tree(BASE / "yabitsu", track)
        root = folder / "meshes"
        root.mkdir()
        manifest = Manifest(root)
        changes = {}
        for name, part in (("A", minoge_m12_trees), ("B", minoge_m12_board), ("C", minoge_m12_warehouse)):
            print(name, flush=True)
            changes[name] = part.apply(track, layout, manifest, "minoge_m12")
        if manifest.meshes:
            insert(track, manifest, "minoge_m12", alias_prefix="m12_ref_")
        actual = checksums(track)
        changed = sorted(k for k in actual if actual[k] != initial["m11"].get(k))
        if actual.keys() != initial["m11"].keys() or (MODEL not in changed or set(changed) - {MODEL, NIGHT}):
            raise ValueError(f"想定外の変更 {changed}")
        if sources() != initial:
            raise ValueError("保護対象のハッシュが開始時と異なります")
        placements(STAGE, changes, base=BASE, previous="m11", version="m12")
        write_json(STAGE / "m12_build.json", changes)
        write_json(STAGE / "protected_after.json", {"changed_vs_m11": changed, "file_count": len(actual),
                   "protected_hashes_match": True, "formal_files": len(initial["formal"]),
                   "approved_files": sum(map(len, initial["approved"].values()))})
        track.rename(STAGE / "yabitsu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "build"))
    if parser.parse_args().action == "snapshot":
        STAGE.mkdir(exist_ok=True)
        path = STAGE / "protected_before.json"
        if path.exists():
            raise FileExistsError(path)
        write_json(path, sources())
    else:
        build()
