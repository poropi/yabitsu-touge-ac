"""K05の試験コースを複製し、北原のK06を組み立てる。"""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.kitahara_k02_build import PROTECTED, face_counts
from scripts.kitahara_k04_build import digest_sources
from scripts.kitahara_k05_build import TARGET as K05
from yabitsu.kitahara_k02_scene import FORMAL, WORK
from yabitsu.kitahara_k04_layout import Place
from yabitsu.kitahara_k05_placement import Placement
from yabitsu.kominoge_stage import checksums, clone_tree, write_json
from yabitsu.s1_roadside import read_json

SOURCE = K05 / "yabitsu"
TARGET = WORK / "build_k06.final"


def build(target, *, comparison=None):
    from yabitsu.kitahara_k06_optimize import optimize_track
    from yabitsu.kitahara_k06_planting import apply_planting
    from yabitsu.kitahara_k06_road import apply_road

    target = Path(target).resolve()
    for folder in (target, comparison):
        if folder is None:
            continue
        if folder.exists() or folder.parent.resolve() != WORK.resolve() or not folder.name.startswith("build_k06."):
            raise ValueError(f"北原作業フォルダ内の未使用のK06出力先を指定してください {folder}")
    if comparison is not None and comparison.resolve() == target:
        raise ValueError("比較用と最終版の保存先が重複しています")
    formal = read_json(PROTECTED)
    assert checksums(FORMAL) == formal
    base = checksums(SOURCE)
    assets = digest_sources()
    layout = Place()
    placement = Placement(SOURCE, layout)
    with TemporaryDirectory(dir=WORK, prefix="k06_stage_") as folder:
        work = Path(folder)
        stage = work / "result"
        stage.mkdir()
        track = stage / "yabitsu"
        clone_tree(SOURCE, track)
        temporary = work / "patches"
        temporary.mkdir()
        print("路面と信号", flush=True)
        road = apply_road(track, temporary, placement)
        print("斜面と植え込み", flush=True)
        planting = apply_planting(track, placement)
        intermediate_hashes = {}
        for name in sorted(road["changed_nodes"].keys() | planting["changed_nodes"].keys()):
            with (track/name).open("rb") as model:
                intermediate_hashes[name] = hashlib.file_digest(model, "sha256").hexdigest()
        if comparison is not None:
            comparison.mkdir()
            clone_tree(track, comparison / "yabitsu")
        print("軽量化", flush=True)
        optimization = optimize_track(track, temporary)
        current = checksums(track)
        assert current.keys() == base.keys()
        changed = [name for name in base if current[name] != base[name]]
        assert changed and all(name.endswith(".kn5") for name in changed)
        counts = face_counts(track, layout)
        print("対象範囲の面数", sum(counts.values()), flush=True)
        assert checksums(SOURCE) == base and checksums(FORMAL) == formal and digest_sources() == assets
        write_json(stage / "k06_build_audit.json", {
            "road": road, "planting": planting, "optimization": optimization,
            "軽量化直前の変更モデルSHA256": intermediate_hashes,
            "triangle_counts": counts, "changed": changed,
            "K05コースの一致": len(base), "Mac完成品の一致": len(formal), "K01・K03制作元の一致": len(assets),
        })
        write_json(stage / "transfer_k06.json", {"base": "K05", "files": [
            {"path": name, "before": base[name], "after": current[name]} for name in changed]})
        stage.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TARGET)
    parser.add_argument("--comparison", type=Path, help="軽量化直前の状態も保存する試験用フォルダ")
    args = parser.parse_args()
    print(build(args.output, comparison=args.comparison))
