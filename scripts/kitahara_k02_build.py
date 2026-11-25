"""正式コースを読み取り元に、北原K02の独立した試験版を作る。"""
import argparse
import csv
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import shapely

from yabitsu import kn5, kn5_patch
from yabitsu.kitahara_k02_scene import FORMAL, GROUP, MODEL, START, WORK, Layout
from yabitsu.kitahara_k02_surface import build_surfaces
from yabitsu.kominoge_stage import checksums, circle_hits, clone_tree, in_bbox, write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.manifest import Manifest
from yabitsu.s1_roadside import model_files, read_json

PROTECTED = WORK / "k02_source_checksums.json"
TRIAL = WORK / "build_k02.final"
MODELS = re.compile(rb"^\[MODEL_(\d+)\]", re.M)


def register(track):
    records = {}
    for path in sorted(track.glob("models_*.ini")):
        raw = path.read_bytes()
        models = model_files(raw)
        assert MODEL not in models
        sequence = [int(m[1]) for m in MODELS.finditer(raw)]
        eol = b"\r\n" if b"\r\n" in raw else b"\n"
        block = eol.join([f"[MODEL_{max(sequence)+1}]".encode(), b"FILE=" + MODEL.encode(),
                          b"POSITION=0,0,0", b"ROTATION=0,0,0", b""])
        updated = raw + (eol if raw.endswith(eol) else eol * 2) + block
        path.write_bytes(updated)
        assert updated.startswith(raw) and model_files(updated) == [*models, MODEL]
        assert all((track / p).is_file() for p in models)
        records[path.name] = models
    if len(records) != 12:
        raise ValueError(f"12レイアウトが必要です: {len(records)}")
    return records


def protect_driving(track, formal, originals, layout):
    road = re.compile(r"^1ROAD_(s1_\d+(?:_tun)?|kitahara_carriageway_\d+)(?:_back)?$")
    safety = re.compile(r"^1WALL_kitahara_block_")
    result = {}
    for file in ("yabitsu_s5.kn5", "yabitsu_kitahara.kn5"):
        with kn5_patch.open_flat(formal / file) as a, kn5_patch.open_flat(track / file) as b:
            names = [n for n in a.nodes if road.match(n) or safety.match(n)]
            assert all(a.raw(a.nodes[n]) == b.raw(b.nodes[n]) for n in names)
            result[file] = len(names)
    after = checksums(track)
    driving = [name for name in originals if name.endswith("_objects.kn5") or "/ai/" in name
               or name.endswith(("surfaces.ini", "map.ini", "ai_hints.ini"))]
    assert all(after[name] == originals[name] for name in driving)
    return {"layout_paths_byte_equal": driving, "road_and_collision_nodes_byte_equal": result,
            "timing_station_m": 29653, "start_station_m": [29821, 29831]}


def face_counts(track, layout):
    domain = layout.read_scope
    counts = {}
    for name in model_files((track / "models_s5_up.ini").read_bytes()):
        count = 0
        with kn5_patch.open_flat(track / name) as flat:
            for node in flat.nodes.values():
                if not node.sphere or not circle_hits(node.sphere, domain.bounds):
                    continue
                v, f = node.mesh(flat.data)
                p = kn5_patch.world_vertices(v)
                tri = p[f, :2]
                affected = in_bbox(tri, domain.bounds)
                touched = shapely.intersects_xy(domain, *tri[affected].mean(1).T)
                count += int(touched.sum())
        if count:
            counts[name] = count
    return counts


def contact_surface(manifest, previous):
    top = []
    for name, info in manifest.meshes.items():
        if name.startswith(("1ROAD_k02_right_walk_0", "1ROAD_k02_left_drain", "1ROAD_k02_bridge_left_edge",
                            "1GRASS_k02_left_verge", "1GRASS_k02_wall_bank")):
            with np.load(manifest.root / info["file"]) as mesh:
                top.append(mesh["verts"][mesh["faces"]])
    height = Height(np.concatenate(top))

    def sample(x, y):
        h = height(np.column_stack((np.ravel(x), np.ravel(y)))).reshape(np.shape(np.atleast_1d(x)))
        return np.where(np.isfinite(h), h, previous(x, y))

    return sample


def write_profile(path, before, after):
    rows = before.station_profile(after)
    with path.open("w", encoding="utf-8", newline="") as out:
        table = csv.writer(out)
        table.writerow(["全線距離m", "左を正とする横位置m", "緯度", "経度", "地理院標高m", "修正前m", "修正後m"])
        table.writerows([[f"{x:.7f}" if 2 <= j <= 3 else f"{x:.3f}" for j, x in enumerate(row)] for row in rows])
    return len(rows)


def build(target, *, surfaces_only=False):
    if target.exists():
        raise FileExistsError(target)
    source = read_json(PROTECTED)
    if checksums(FORMAL) != source:
        raise ValueError("Mac基準コースが開始時と異なります")
    layout = Layout()
    before_count = face_counts(FORMAL, layout)
    with TemporaryDirectory(dir=WORK, prefix="k02_assembly_") as temp:
        temp = Path(temp)
        track = temp / "yabitsu"
        clone_tree(FORMAL, track)
        manifest = Manifest(temp / "overlay")
        before, after, terrain = build_surfaces(track, layout, manifest, FORMAL)
        print("地形・歩道・路面・湖", terrain["water"], flush=True)
        sample = contact_surface(manifest, after.ground_z)
        result = {"surface": terrain}
        if not surfaces_only:
            from yabitsu import kitahara_k02_infra, kitahara_k02_plants
            result["infra"] = kitahara_k02_infra.apply(track, layout, manifest, sample)
            print("壁・柵・差し替え位置", flush=True)
            result["plants"] = kitahara_k02_plants.apply(track, layout, manifest, sample)
            print("植生", flush=True)
        kn5.write_from_manifest(manifest.save(), GROUP, track / MODEL)
        register(track)
        result["driving"] = protect_driving(track, FORMAL, source, layout)
        trial = checksums(track)
        if checksums(FORMAL) != source:
            raise ValueError("Mac基準コースが組み立て開始時と異なります")
        if source.keys() - trial.keys() or set(trial) - set(source) != {MODEL}:
            raise ValueError("試験コースのファイル追加や削除が想定と異なります")
        after_count = face_counts(track, layout)
        result["triangle_counts"] = {"before": before_count, "after": after_count,
                                     "before_total": sum(before_count.values()), "after_total": sum(after_count.values())}
        result["profile_rows"] = write_profile(temp / "k02_terrain_sections.csv", before, after)
        result["new_nodes"] = {n: m["faces"] for n, m in manifest.meshes.items()}
        result["safety_scope_m"] = [START, layout.end]
        write_json(temp / "k02_build_audit.json", result)
        changes = [{"path": name, "before": source.get(name), "after": trial[name]} for name in sorted(trial)
                   if trial[name] != source.get(name)]
        write_json(temp / "transfer_k02.json", {"sha256_unchanged_count": len(trial) - len(changes),
                                              "source_file_count": len(source), "trial_file_count": len(trial),
                                              "files": changes})
        target.mkdir()
        for name in ("yabitsu", "k02_terrain_sections.csv", "k02_build_audit.json", "transfer_k02.json"):
            (temp / name).replace(target / name)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TRIAL)
    parser.add_argument("--surfaces-only", action="store_true")
    args = parser.parse_args()
    print(build(args.output, surfaces_only=args.surfaces_only))
