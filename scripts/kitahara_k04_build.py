"""K02を読み取り元に、北原K04の独立した試験版と差分台帳を作る。"""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from shapely.geometry import LineString

from scripts.kitahara_k02_audit import local_dummies
from scripts.kitahara_k02_build import face_counts, protect_driving, PROTECTED
from yabitsu import buildings, config, house_kit, kn5, kn5_patch, nagoki
from yabitsu.kitahara_k02_infra import BASE_WALL, _mesh_payload
from yabitsu.kitahara_k02_scene import FORMAL, MODEL, WORK
from yabitsu.kitahara_k04_ground import Ground, export_profiles
from yabitsu.kitahara_k04_layout import ASSETS, GROUP, NEW_MODEL, Place, SOURCE, TARGET, obsolete_overlay
from yabitsu.kitahara_k04_parts import add_materials, pack, place, supplemental_utilities
from yabitsu.kitahara_k04_plants import plant
from yabitsu.kominoge_stage import checksums, clone_tree, material_from_track, patch, write_json
from yabitsu.kominoge_surround import _house_signatures
from yabitsu.kominoge_t04_remove import house_edits, night_edits
from yabitsu.manifest import Manifest
from yabitsu.s1_roadside import model_files, read_json

BRIDGE_OLD = re.compile(r"^(?:1WALL_)?bridge_(?:131561911|131561916)_(?:rail|post|plate)_")
MOUNTAIN_OLD = ("mt_r70_bridge_34_", "mt_r70_bridge_35_", "mt_kitahara_poles",
                "mt_kitahara_wires", "mt_kitahara_cover_")


def blender_extract(dest, profile_file=None):
    cmd = [str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", str(Path(__file__).with_name("kitahara_k04_export.py").resolve()), "--", str(dest)]
    if profile_file is not None:
        cmd.append(str(profile_file))
    subprocess.run(cmd, check=True)


def old_houses(layout):
    junction = nagoki.JUNCTIONS["kitahara"]
    town = nagoki.load_town(layout.sec, junction=junction)
    ids = {old for row in layout.assets["around"]["objects"] if row["placed"] for old in row["replaces"]}
    ids.add(layout.assets["around"]["existing_open_lot"])
    kit, boxes, line, road = house_kit.split(nagoki.load_buildings(junction), layout.sec)
    zero = lambda x, y: np.zeros_like(x)
    avoid = town.paved_avoid()
    parts = {b.id: house_kit.house_meshes([b], zero, road, near_line=line, avoid=avoid)[0]
             for b in kit if b.id in ids}
    parts.update({b.id: buildings.building_meshes([b], zero, avoid) for b in boxes if b.id in ids})
    absent = ids - parts.keys()
    if absent:
        raise ValueError(f"旧家屋を配置表から照合できません: {absent}")
    return parts


def remove_town_houses(flat, signatures):
    # The town's merged nodes have _hk_ in their names like the house-kit
    # models elsewhere. Match exact XY triangle records for each source ID.
    edits, report = house_edits(flat, signatures)
    pending = signatures.keys() & {flat.materials[n.material] for n in flat.nodes.values()
                                   if n.sphere and n.name not in edits and "bld_" in n.name and "_hk_" not in n.name}
    if pending:
        from yabitsu.kominoge_surround import _face_signature
        counts = Counter(report["removed_triangles_by_id"])
        for name, node in flat.nodes.items():
            if not node.sphere or "_hk_" in name or "bld_" not in name or flat.materials[node.material] not in pending:
                continue
            v, f = node.mesh(flat.data)
            signatures_here = _face_signature(v[f])
            remove = np.zeros(len(f), bool)
            for ident, match in signatures[flat.materials[node.material]]:
                cut = np.isin(signatures_here, match)
                counts[ident] += int(cut.sum())
                remove |= cut
            if remove.any():
                edits[name] = kn5_patch.indices_payload(flat, node, f[~remove])
        report["removed_triangles_by_id"] = dict(counts)
    return edits, report


def update_town(flat, layout, signatures):
    edits, report = remove_town_houses(flat, signatures)
    old_signs = {f"kitahara_polesign_{i}" for i in layout.design["old_polesigns"]}
    for name in flat.nodes:
        if name.startswith(("1WALL_kitahara_signal_poles", "kitahara_signal_")) or name in old_signs:
            edits[name] = b""
    node = flat.nodes["1WALL_kitahara_polesign_poles"]
    v, f = node.mesh(flat.data)
    xy = kn5_patch.world_vertices(v)[f, :2].mean(1)
    near = np.linalg.norm(xy - layout.at(29910)[0],axis=1) < 25.
    edits[node.name] = kn5_patch.indices_payload(flat, node, f[~near])
    return edits, report


def strip_old_wall(flat, path, layout, profiles):
    old = "visual_" + BASE_WALL if path == "yabitsu_visual_updates.kn5" else BASE_WALL
    node = flat.nodes[old]
    v, f = node.mesh(flat.data)
    centers = kn5_patch.world_vertices(v)[f, :2].mean(1)
    fronts = [LineString(profiles[k]["xy"]).buffer(1.02)
              for k in ("wall_west_end", "wall_junction_front") if k != "wall_junction_front" or not old.startswith("visual_")]
    selected = shapely.intersects_xy(shapely.union_all(fronts), *centers.T)
    station, lateral = layout.coordinates(centers)
    selected |= (station >= 29842.46) & (station < 29901.4) & (lateral > 5.40) & (lateral < 8.5)
    return {old: kn5_patch.indices_payload(flat, node, f[~selected])}


def replace_overlay(flat, ground, excluded):
    edits = {n: b"" for n in flat.nodes if obsolete_overlay(n)}
    cut_front = set(("1GRASS_k02_wall_bank_2", "1GRASS_k02_wall_bank_4", "1GRASS_k02_wall_bank_6"))
    for n in flat.nodes:
        if n.removesuffix("_back") in cut_front or n.startswith(("k02_sawmill_gravel_", "k02_route64_walk_")):
            edits[n] = b""
    edits.update(ground.recolor_water(flat, MODEL))
    area = shapely.union_all(ground.areas)
    for name, node in flat.nodes.items():
        if not name.startswith("k02_plants_"):
            continue
        v, f = node.mesh(flat.data)
        points = kn5_patch.world_vertices(v)
        remove = shapely.intersects_xy(excluded, *points[f, :2].mean(1).T)
        if remove.all():
            edits[name] = b""
            continue
        used = np.unique(f[~remove])
        used = used[shapely.intersects_xy(area, *points[used,:2].T)]
        changed = v.copy()
        if len(used):
            xy = points[used,:2]
            changed[used,1] += ground.base(xy) - ground.before(xy)
        if remove.any() or len(used):
            edits[name] = _mesh_payload(flat, node, f[~remove], changed)
    return edits


def apply(track, layout, env, profiles, excluded):
    house_parts = old_houses(layout)
    signatures = _house_signatures(house_parts)
    reports = {}
    edited_files = (MODEL, "yabitsu_s5.kn5", "yabitsu_kitahara.kn5", "yabitsu_mountain_dress.kn5",
                    "yabitsu_visual_updates.kn5", "yabitsu_environment.kn5")
    for name in edited_files:
        with kn5_patch.open_flat(SOURCE/name) as flat:
            edits, added, details = {}, {}, {}
            if name == MODEL:
                edits = replace_overlay(flat, env, excluded)
            elif name == "yabitsu_s5.kn5":
                edits, added, details = env.terrain_edits(flat)
                edits.update(env.recolor_water(flat, name))
                edits.update({k:b"" for k in flat.nodes if BRIDGE_OLD.match(k)})
            elif name == "yabitsu_kitahara.kn5":
                edits, added, details = env.terrain_edits(flat)
                town, report = update_town(flat, layout, signatures)
                details["houses"] = report
                edits.update(town)
                edits.update(strip_old_wall(flat, name, layout, profiles))
            elif name == "yabitsu_visual_updates.kn5":
                edits = strip_old_wall(flat, name, layout, profiles)
            elif name == "yabitsu_mountain_dress.kn5":
                edits = {k: b"" for k in flat.nodes if k.startswith(MOUNTAIN_OLD)}
            elif name == "yabitsu_environment.kn5":
                edits, details = night_edits(flat, house_parts)
                edits = {k: v for k, v in edits.items() if k.startswith("env_window_hk_")}
            details.update(edited_nodes=sorted(edits), added_nodes=sorted(added))
            details["removed_faces_by_node"] = {k: flat.nodes[k].index_count//3 for k, v in edits.items() if not v}
            if edits or added:
                temporary = track / f"{name}.tmp"
                flat.patch(temporary, edits, additions=added)
                kn5_patch.verify_patch(flat, temporary, edits, additions=added)
                temporary.replace(track / name)
                details["unchanged_nodes"] = len(flat.nodes) - len(edits)
            reports[name] = details
    return reports


def register(track):
    names = {}
    for path in sorted(track.glob("models_*.ini")):
        raw = path.read_bytes()
        original = model_files(raw)
        seq = [int(x) for x in re.findall(rb"^\[MODEL_(\d+)\]", raw, re.M)]
        eol = b"\r\n" if b"\r\n" in raw else b"\n"
        path.write_bytes(raw + eol.join((b"", f"[MODEL_{max(seq)+1}]".encode(),
                                        b"FILE=" + NEW_MODEL.encode(), b"POSITION=0,0,0", b"ROTATION=0,0,0", b"")))
        names[path.name] = model_files(path.read_bytes())
        assert names[path.name] == [*original, NEW_MODEL]
        assert all((track / name).is_file() for name in names[path.name])
    assert len(names) == 12
    return names


def digest_sources():
    paths = [p for name in ("goal", "around") for p in (ASSETS / f"kitahara_{name}").rglob("*") if p.is_file()]
    import hashlib
    return {str(p.relative_to(ASSETS)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def build(target, *, extract=None):
    target = Path(target).resolve()
    if target.exists() or target.parent != WORK.resolve() or not target.name.startswith("build_k04."):
        raise ValueError(f"K04の未使用の試験版出力先が必要です: {target}")
    start = read_json(PROTECTED)
    if checksums(FORMAL) != start:
        raise ValueError("Macの完成品がK02の記録と一致しません")
    origin_sources = digest_sources()
    reused = checksums(SOURCE)
    layout = Place()
    with TemporaryDirectory(dir=WORK, prefix="k04_build_") as temp:
        tmp = Path(temp)
        track = tmp / "yabitsu"
        clone_tree(SOURCE, track)
        manifest = Manifest(tmp / "overlay")
        (manifest.root / "textures").mkdir()
        material_from_track(manifest, SOURCE, "ground", ("yabitsu_s5.kn5",))
        material_from_track(manifest, SOURCE, "k02_gravel", (MODEL,))
        manifest.materials["k04_ground"] = manifest.materials["ground"]
        manifest.materials["k04_gravel"] = manifest.materials["k02_gravel"]
        material_from_track(manifest, SOURCE, "k02_walk", (MODEL,))
        manifest.materials["k04_walk"] = manifest.materials["k02_walk"]
        env = Ground(layout, manifest)
        env.water_material()
        extract = Path(extract) if extract else tmp / "original_assets"
        if not extract.exists():
            blender_extract(extract)
        _, original = layout.source_parts(extract)
        profiles = env.walls()
        grade, excluded = env.sawmill(original)
        env.shore()
        print("壁の線・地形・造成", env.grading, flush=True)
        shape_file = tmp / "wall_profiles.json"
        write_json(shape_file, export_profiles(layout, profiles))
        staged = tmp / "adjusted_assets"
        blender_extract(staged, shape_file)
        spec, source = layout.source_parts(staged)
        parts, contacts = place(layout, env, source, profiles)
        utility = supplemental_utilities(layout, env, parts, manifest)
        materials = add_materials(manifest, staged, spec["materials"])
        objects = pack(layout, manifest, parts, materials)
        foliage = plant(layout, env, profiles, manifest, excluded)
        print("部品", len(objects), "接地検査点", sum(p["contact_count"] for p in contacts.values()), flush=True)
        changes = apply(track, layout, env, profiles, excluded)
        kn5.write_from_manifest(manifest.save(), GROUP, track / NEW_MODEL)
        layouts = register(track)
        current = checksums(track)
        if checksums(FORMAL) != start or checksums(SOURCE) != reused or digest_sources() != origin_sources:
            raise ValueError("入力側の部品、またはコースが組み立て中に変わりました")
        if set(start) - current.keys() or set(current) - set(reused) != {NEW_MODEL}:
            raise ValueError("コースの追加・削除が想定と異なります")
        transfer = [{"path": n, "before": start.get(n), "after": current[n]}
                    for n in sorted(current) if current[n] != start.get(n)]
        driving = protect_driving(track, FORMAL, start, layout)
        with kn5_patch.open_flat(track / NEW_MODEL) as flat:
            assert all(p in flat.nodes for names in objects.values() for p in names)
        face_sets = {key: face_counts(path, layout) for key, path in
                     (("formal", FORMAL), ("k02", SOURCE), ("k04", track))}
        data = {"source_edit": changes, "layout_dummies": local_dummies(track, layout), "model_inis": layouts,
                "driving": driving, "objects": objects, "places": grade, "ground_area_m2": env.grading,
                "wall_profiles": export_profiles(layout, profiles), "utilities": utility, "contacts": contacts,
                "vegetation_contact_points": len(foliage), "triangle_counts": face_sets, "gap_fill_footings": 0,
                "replacement_targets": {k: row["replaces"] for k,row in layout.rows.items() if row["replaces"]},
                "formal_and_asset_sources_byte_equal": True}
        write_json(tmp/"k04_build_audit.json", data)
        write_json(tmp/"transfer_k04.json", {"source_file_count": len(start), "trial_file_count": len(current),
                                            "files": transfer})
        target.mkdir()
        for name in ("yabitsu", "k04_build_audit.json", "transfer_k04.json"):
            (tmp / name).replace(target / name)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TARGET)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    print(build(args.output, extract=args.extract))
