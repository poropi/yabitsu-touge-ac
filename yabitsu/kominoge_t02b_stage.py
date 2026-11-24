"""T02を基準に、景観と道ばたの付属物だけを更新した試験版を作る。"""
import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np

from . import config, kn5, kn5_patch, kominoge_t02b_greenery as greenery, kominoge_t02b_roadside as roadside
from . import landmarks, nagoki, s1_roadside
from .crosssection import Section
from .forest_ground import TriSoup
from .kominoge_split import KominogeSplit, load_features
from .kominoge_stage import FORMAL, GROUP, MAIN, MODEL, WORK, Terrain, checksums, clone_tree, write_json
from .manifest import Manifest

SURVEY = config.DATA_MANUAL / "kominoge_t02b_roadside.json"
T02 = WORK / "build_t02.4k3y9mne"
REMOVE = ("kominoge_leaves", "kominoge_sakura_", "kominoge_meadow_blades_", "t02_field_east_", "t02_crops_east_")
RETEXTURE = {"t02_gravel.dds": ({"kominoge_gravel_00"}, lambda: greenery.ground_texture("gravel")),
             "t02_wall_kenchi.dds": ({"1WALL_kominoge_west", "1WALL_kominoge_west_back"}, greenery.stone_texture)}


def make_new_parts(scratch, track, files):
    spec = json.loads(SURVEY.read_text(encoding="utf-8"))
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    old, = nagoki.load_splits(section)
    split = KominogeSplit(old, load_features())
    # Use the same pre-T02 height input as the original inlay.
    terrain = Terrain(FORMAL / MAIN, split, old)
    split.terrain_z = terrain.z
    supporting_models = [f for f in files if f in (MAIN, MODEL, "yabitsu_town.kn5")]
    bases, report = roadside.support_bases(track, split, terrain, spec["supports"], supporting_models)
    manifest = Manifest(scratch)
    rng = np.random.default_rng(34142)
    supports = np.array([s["xy"] for s in spec["supports"].values()])
    plants = list(greenery.island_planting(split, rng, supports))
    sign_centers = np.array([spec["supports"][name]["xy"] for name in ("entry_east", "curves")])
    plants += list(greenery.surroundings(split, terrain, rng, sign_centers))
    signs = roadside.place_signs(spec["supports"], bases)
    utilities = list(roadside.utility(spec["supports"], bases))

    def textured(name, image, *, cutout=False, two_sided=False):
        filename = name + ".dds"
        (scratch / filename).write_bytes(kn5.dds_bytes(image, alpha_ref=.30 if cutout else None))
        manifest.add_material(name, texture=filename, alpha=cutout, two_sided=two_sided)

    textured("t02b_tree_leaf", greenery.leaf_picture(tree=True), cutout=True, two_sided=True)
    textured("t02b_bark", greenery.bark_texture())
    textured("t02b_azalea_leaf", greenery.leaf_picture(), cutout=True, two_sided=True)
    textured("t02b_bamboo_leaf", greenery.leaf_picture(bamboo=True), cutout=True, two_sided=True)
    textured("t02b_field_soil", greenery.ground_texture("field"))
    textured("t02b_wood_floor", greenery.ground_texture("forest"))
    for name, color in (("t02b_grass", (.38,.50,.14)), ("t02b_light_grass", (.54,.64,.24)),
                        ("t02b_culm", (.33,.40,.19)), ("t02b_wire", (.101,.102,.095))):
        manifest.add_material(name, color=color, two_sided=name != "t02b_culm")
    for name, color in ((roadside.SIGN_METAL, (.45,.47,.44)), (roadside.SIGN_POST, (.65,.66,.63)),
                        ("t02b_mirror_rim", (.68,.32,.12))):
        manifest.add_material(name, color=color)
    for part, mat in (("concrete", "t02b_concrete_pole"), ("concrete_transformer", "t02b_transformer")):
        filename = f"{mat}.png"
        (scratch / filename).write_bytes(landmarks.texture("r70_utility_pole", part).read_bytes())
        manifest.add_material(mat, texture=filename)
    for key, image in roadside.signs():
        textured(f"t02b_sign_{key}", image)
    for name, mesh, glyph in roadside.road_paint(split, spec["paint"]):
        material = name.rsplit("_", 1)[0]
        if material not in manifest.materials:
            textured(material, roadside.marking_image(glyph), cutout=True)
        manifest.add_mesh(GROUP, name, *mesh, material, cast_shadows=False)
    for name, v, f, uv, material, visible in plants + signs + utilities:
        casts_shadow = False if "grass" in name else None
        manifest.add_mesh(GROUP, name, v, f, uv, material, visible, cast_shadows=casts_shadow)
    path = scratch / MODEL
    kn5.write_from_manifest(manifest.save(), GROUP, path)
    return path, report


def texture_records(flat):
    for name, (start, end) in flat.texture_ranges.items():
        yield name, flat.data[start - 12 - len(name.encode("utf-8")):start - 4], flat.data[start:end]


def material_records(flat):
    return [flat.data[start:end] for start, end in flat.material_ranges]


def relocated_material(flat, node, offset):
    at = node.indices_at + node.index_count*2 - node.start
    raw = flat.raw(node)
    return raw[:at] + struct.pack("<i", node.material + offset) + raw[at+4:]


def merge_inlay(source, additions, output):
    # Copy every unmodified texture, material and node verbatim, preserving its index.
    textures_to_change = {name: kn5.dds_bytes(make()) for name, (_, make) in RETEXTURE.items()}
    with kn5_patch.open_flat(source) as old, kn5_patch.open_flat(additions) as new:
        if set(old.textures) & set(new.textures) or set(old.materials) & set(new.materials):
            raise ValueError("追加部品とT02で名前が重複しました")
        removed = {name for name in old.nodes if name.startswith(REMOVE)}
        if not removed:
            raise ValueError("差し替える景観部品がありません")
        retained = {name: node for name, node in old.nodes.items() if name not in removed}
        for tex, (allowed, _) in RETEXTURE.items():
            users = {node.name for node in retained.values() if old.diffuse_textures[node.material] == tex}
            if users != allowed:
                raise ValueError(f"対象外の部品が材質を共有しています: {tex} {users}")
        if retained.keys() & new.nodes.keys():
            raise ValueError("追加部品の名前が既存部品と重複しました")
        expected_textures = {}
        with output.open("wb") as stream:
            stream.write(old.data[:10])
            stream.write(struct.pack("<i", len(old.textures) + len(new.textures)))
            for name, header, original in [*texture_records(old), *texture_records(new)]:
                payload = textures_to_change.get(name, original)
                stream.write(header + struct.pack("<i", len(payload)))
                stream.write(payload)
                expected_textures[name] = payload
            mats = material_records(old) + material_records(new)
            stream.write(struct.pack("<i", len(mats)))
            for mat in mats:
                stream.write(mat)
            root_at = old.material_ranges[-1][1]
            stream.write(old.data[root_at:old.count_at])
            stream.write(struct.pack("<i", len(retained) + len(new.nodes)))
            stream.write(old.data[old.count_at + 4:old.children_at])
            for node in retained.values():
                stream.write(old.raw(node))
            for node in new.nodes.values():
                stream.write(relocated_material(new, node, len(old.materials)))
        with kn5_patch.open_flat(output) as result:
            if list(result.nodes) != [*retained, *new.nodes] or material_records(result) != mats:
                raise ValueError("出来上がったKN5の部品表・材質表が一致しません")
            if any(result.raw(result.nodes[name]) != old.raw(node) for name, node in retained.items()):
                raise ValueError("対象外の部品のバイトが変わりました")
            if any(result.raw(result.nodes[name]) != relocated_material(new, node, len(old.materials))
                   for name, node in new.nodes.items()):
                raise ValueError("追加部品の照合が一致しません")
            if any(content != expected_textures[name] for name, _, content in texture_records(result)):
                raise ValueError("テクスチャの照合が一致しません")
            road = [name for name in retained if name.startswith(("1ROAD_", "LINES_", "kominoge_curb", "1WALL_kominoge_curb"))]
            woods = [node for name, node in new.nodes.items() if any(k in name for k in ("_bamboo", "_wood_"))]
            surface = old.nodes["1ROAD_kominoge_00"]
            v, f = surface.mesh(old.data)
            height = TriSoup(kn5_patch.world_vertices(v), f)
            deviations = []
            for name in new.nodes:
                if not name.startswith("t02b_paint_"):
                    continue
                v, f = result.nodes[name].mesh(result.data)
                world = kn5_patch.world_vertices(v)[f]
                points = np.concatenate([world.reshape(-1, 3), world.mean(1)])
                ground = height(*points[:, :2].T).filled(np.nan)
                deviations.extend(points[:, 2] - ground)
            lift = np.asarray(deviations)
            if not len(lift) or not np.isfinite(lift).all() or lift.min() < .002 or lift.max() > .025:
                raise ValueError("路面文字・矢印がT02の路面から外れました")
            return {"paint_samples": len(lift), "paint_lift_m": [float(lift.min()), float(lift.max())],
                    "unchanged_nodes_byte_equal": len(retained), "unchanged_road_nodes": road,
                    "unchanged_texture_count": len(old.textures)-len(textures_to_change),
                    "unchanged_material_count": len(old.materials), "retextured": sorted(textures_to_change),
                    "removed_nodes": sorted(removed), "new_nodes": list(new.nodes),
                    "added_forest_triangles_including_back_faces": sum(n.index_count//3 for n in woods),
                    "added_forest_triangles_front_faces": sum(n.index_count//3 for n in woods if not n.name.endswith("_back"))}


def assemble(baseline, stage, baseline_sha, formal_sha):
    track = baseline / "yabitsu"
    source_report = json.loads((baseline / "verification_t02.json").read_text(encoding="utf-8"))
    if baseline_sha != source_report["all_trial_sha256"]:
        raise ValueError("T02が記録された試験版と一致しません")
    out = stage / "yabitsu"
    clone_tree(track, out)
    files = s1_roadside.model_files((track / "models_s1_up.ini").read_bytes())
    with TemporaryDirectory(dir=stage) as temp:
        extra, supports = make_new_parts(Path(temp), track, files)
        (out / MODEL).unlink()
        report = merge_inlay(track / MODEL, extra, out / MODEL)
    after = checksums(out)
    if set(after) != set(baseline_sha) or [p for p in after if after[p] != baseline_sha[p]] != [MODEL]:
        raise ValueError("T02との照合で対象外のファイルに差が出ました")
    with kn5_patch.open_flat(out / MODEL) as result:
        installed_textures = {t.casefold() for t in result.textures}
    for filename in files:
        if filename == MODEL:
            continue
        with kn5_patch.open_flat(out / filename) as reference:
            duplicate = installed_textures & {t.casefold() for t in reference.textures}
            if duplicate:
                raise ValueError(f"テクスチャ名が他の部品と衝突しました: {filename} {duplicate}")
    original_delta = sorted(p for p in after if after[p] != formal_sha.get(p))
    transfer = [{"path": p, "before_sha256": formal_sha.get(p), "after_sha256": after[p],
                 "bytes": (out / p).stat().st_size} for p in original_delta]
    write_json(stage / "transfer_t02b.json", {"relative_to": "yabitsu/", "files": transfer,
               "t02_increment": [{"path": MODEL, "before_sha256": baseline_sha[MODEL],
                                  "after_sha256": after[MODEL], "bytes": (out / MODEL).stat().st_size}]})
    write_json(stage / "verification_t02b.json", {
        "formal_files_hashed": len(formal_sha), "all_trial_sha256": after,
        "t02_files_byte_equal": len(after)-1, "t02_driving_files_byte_equal": sum(
            p.endswith(("/fast_lane.ai", "/cameras.ini")) for p in baseline_sha),
        "model_settings_byte_equal": sum(p.startswith("models_") for p in baseline_sha),
        "supports": supports, "inlay": report,
    })
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=T02)
    parser.add_argument("--verify-rebuild", action="store_true")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    start = perf_counter()
    formal_sha, baseline_sha = checksums(FORMAL), checksums(baseline / "yabitsu")
    stage = Path(mkdtemp(prefix=".t02b_pending.", dir=WORK))
    print(f"試験版を組み立て中 {stage}", flush=True)
    after = assemble(baseline, stage, baseline_sha, formal_sha)
    seconds = perf_counter()-start
    if args.verify_rebuild:
        start = perf_counter()
        with TemporaryDirectory(prefix=".t02b_repeat.", dir=WORK) as temp:
            again = assemble(baseline, Path(temp), baseline_sha, formal_sha)
        if after != again:
            raise ValueError("再生成した試験版の照合が一致しません")
        write_json(stage / "rebuild_t02b.json", {"all_trial_sha256_equal": len(after),
                                                "first_seconds": seconds,
                                                "rebuild_seconds": perf_counter()-start})
    if checksums(FORMAL) != formal_sha or checksums(baseline / "yabitsu") != baseline_sha:
        raise ValueError("正式版またはT02試験版の照合値が変化しました")
    ready = stage.with_name(f"build_t02b.{stage.name.rsplit('.', 1)[-1]}")
    stage.rename(ready)
    print(ready)


if __name__ == "__main__":
    main()
