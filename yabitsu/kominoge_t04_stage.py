"""Build a reproducible T04 trial from build_t02b.ajfhwzpy."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import argparse
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np
from PIL import Image
import shapely

from . import config, kn5, kn5_patch, s1_roadside
from .kominoge_stage import FORMAL, GROUP, MAIN, MODEL, NIGHT, WORK, clone_tree, checksums, write_json
from .kominoge_t02b_stage import material_records, relocated_material, texture_records
from .kominoge_t04_intersections import intersects
from . import kominoge_t04_utilities as utilities
from .kominoge_t04_placement import EAST_WALLS, fit, footprints, parts_by_id, read
from .kominoge_t04_remove import replace, _indices_edit
from .manifest import Manifest

T02B = WORK / "build_t02b.ajfhwzpy"
OLD_STONES = {"1WALL_kominoge_torii_0", "kominoge_lantern_1", "kominoge_lantern_2", "kominoge_stones"}
WEST_NODES = {"1WALL_kominoge_west", "1WALL_kominoge_west_back"}
VEG_PREFIX = ("t02b_field_grass_", "t02b_west_grass_")


def export_parts(destination):
    subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(config.PROJECT_ROOT / "blender_scripts/export_kominoge_t04.py"),
                    "--", str(destination)], check=True)


def normal_pixels(image, detail):
    pixels = np.asarray(image.convert("RGB"), dtype=float) / 255.
    if detail["kind"] == "NORMAL_MAP":
        normal = pixels * 2 - 1
        normal[:, :, :2] *= detail["strength"]
    else:
        height = pixels @ [.2126, .7152, .0722]
        du = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * (image.width / 2.)
        dv = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * (image.height / 2.)
        factor = detail["strength"] * detail["distance"]
        normal = np.stack((-du * factor, -dv * factor, np.ones_like(du)), axis=2)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-8)
    return Image.fromarray(np.uint8(np.clip(np.round((normal + 1.) * 127.5), 0, 255)))


def materials(manifest, source, spec):
    names, stats = {}, {}
    for index, (name, row) in enumerate(sorted(spec.items())):
        key = f"t04_mat_{index:02d}"
        cutoff = row["alpha_cutoff"]
        relative, normal = None, None
        if row["texture"]:
            relative = Path(row["texture"]).with_suffix(".dds").name
            with Image.open(source / row["texture"]) as im:
                data = kn5.dds_bytes(im, alpha_ref=cutoff)
                stats[relative] = {"size": list(im.size), "bytes": len(data),
                                   "art_pixels_sha256": sha256(im.convert("RGBA").tobytes()).hexdigest()}
            (manifest.root / relative).write_bytes(data)
        if row["detail"]:
            normal = f"{key}_nm.dds"
            with Image.open(source / row["detail"]["texture"]) as im:
                data = kn5.dds_bytes(normal_pixels(im, row["detail"]))
                stats[normal] = {"size": list(im.size), "bytes": len(data), "normal_map": True}
            (manifest.root / normal).write_bytes(data)
        rgb = [12.92*c if c < .0031308 else 1.055*c**(1/2.4)-.055 for c in row["color"]]
        double = cutoff is not None or name in {"畑_film", "畑_glass", "T03_road_紙垂"}
        manifest.add_material(key, texture=relative, color=rgb, alpha=cutoff is not None,
                              two_sided=double, normal_texture=normal, alpha_ref=cutoff,
                              opacity=row["opacity"] if row["opacity"] < 1. else None)
        names[name] = key
    return names, stats


def contact(part, rows):
    identity, name, material = part["id"], part["object"], part["material"]
    if identity in EAST_WALLS or identity == "stele":
        return True
    if identity == "torii":
        return "柱" in name and "楔" not in name
    if identity.startswith("lantern_"):
        return "_plinth_" in name
    if not rows[identity].get("collision", False):
        return False
    return not any(material.endswith("_" + suffix) for suffix in (
        "glass", "curtain", "net", "frame", "smoke", "soffit", "trim", "solar", "shutter", "sill"))


def detail_lod(part):
    material = part["material"]
    if material.startswith("t03_house_") and material.rsplit("_", 1)[-1] in {
        "glass", "curtain", "net", "frame", "smoke", "soffit", "trim", "sill", "shutter"
    }:
        return 190.
    if part["id"].startswith(("road_grass_", "road_east_low_")):
        return 125.
    return 0.


def pack_parts(parts, manifest, names, rows, placements):
    counts = Counter()
    batches = defaultdict(list)
    for identity, subset in parts.items():
        if identity not in placements:
            continue
        rotation, translation = placements[identity]
        for part, v, f in subset:
            material = names[part["material"]]
            xy = (v[:, :3].mean(0) @ rotation.T + translation)[:2]
            cell = tuple(np.floor((xy - [1040, -2280]) / 42.).astype(int))
            physical = contact(part, rows)
            lod = 0. if physical else detail_lod(part)
            batches[material, cell, physical, lod].append((
                np.c_[v[:, :3] @ rotation.T + translation, v[:, 3:5], v[:, 5:8] @ rotation.T], f))
            counts[identity] += len(f)
    for i, ((name, _, physical, lod), items) in enumerate(sorted(batches.items())):
        raw = np.concatenate([v[f].reshape(-1, 8) for v, f in items])
        v, inv = np.unique(raw, axis=0, return_inverse=True)
        prefix = "1WALL_" if physical else ""
        manifest.add_mesh(GROUP, f"{prefix}t04_{i:03d}", v[:, :3], inv.reshape(-1, 3), v[:, 3:5], name,
                          normals=v[:, 5:8] @ kn5.C.T, lod_out=lod,
                          cast_shadows=False if lod == 125. else None)
    return counts


def west_material(flat, node, material):
    vertices, faces = node.mesh(flat.data)
    v = vertices.copy()
    # Old UV axes are height/2 m and station/4 m. T03 uses distance/3.8 m
    # and height/3.8 m. Keep positions, normals and indices from T02b.
    v[:, 6] = (1. - vertices[:, 7]) * (4. / 3.8)
    v[:, 7] = 1. - vertices[:, 6] * (2. / 3.8)
    tan = kn5._tangents(v[:, :3], v[:, 6:8], v[:, 3:6], faces)
    v[:, 8:11] = tan
    raw = kn5_patch.indices_payload(flat, node, faces, v)
    at = len(raw) - (node.end - (node.indices_at + node.index_count * 2))
    return raw[:at] + struct.pack("<i", material) + raw[at+4:]


def clear_grass(flat, regions):
    edits, report = {}, {}
    for name, node in flat.nodes.items():
        if not name.startswith(VEG_PREFIX):
            continue
        v, f = node.mesh(flat.data)
        world = kn5_patch.world_vertices(v)
        if len(v) % 5 or np.any(f // 5 != f[:, :1] // 5):
            raise ValueError(f"{name}: 草の頂点構造が変わりました")
        roots = world.reshape(-1, 5, 3)[:, :2, :2].mean(1)
        region = regions[0 if name.startswith("t02b_field_") else 1]
        dropped = shapely.contains_xy(region, *roots.T)[f[:, 0] // 5]
        if dropped.any():
            edits[name], report[name] = _indices_edit(flat, node, f, ~dropped)
            report[name]["removed_triangles"] = int(dropped.sum())
    return edits, report


def exact_edits(flat, ids):
    removed = OLD_STONES | {name for name in ids if name.startswith("t02_")}
    # Eastern placeholder crops were already removed in T02b.
    missing = removed - flat.nodes.keys()
    if missing != {"t02_crops_east_0_0", "t02_crops_east_1_0"}:
        raise ValueError(f"差し替える仮部品の照合が合いません: {missing}")
    moved_houses = {n for n in flat.nodes if any(f"t02_hk_{key}_" in n for key in ids)}
    return {name: b"" for name in (removed & flat.nodes.keys()) | moved_houses}


def merge(source, additions, output, west_key, edits_for):
    with kn5_patch.open_flat(source) as old, kn5_patch.open_flat(additions) as new:
        if {n.casefold() for n in old.textures} & {n.casefold() for n in new.textures}:
            raise ValueError("画像名が重複しました")
        if set(old.materials) & set(new.materials) or old.nodes.keys() & new.nodes.keys():
            raise ValueError("T04とT02bで部品名か材質名が重複しました")
        edits, report = edits_for(old)
        mats = material_records(old) + material_records(new)
        west_mat = len(old.materials) + new.materials.index(west_key)
        for w in sorted(WEST_NODES):
            edits[w] = west_material(old, old.nodes[w], west_mat)
        added = {n: relocated_material(new, node, len(old.materials)) for n, node in new.nodes.items()
                 if n != "t04_west_material_reference"}
        records = [*texture_records(old), *texture_records(new)]
        expected = {}
        with output.open("wb") as stream:
            stream.write(old.data[:10])
            stream.write(struct.pack("<i", len(records)))
            for name, header, payload in records:
                expected[name] = payload
                stream.write(header + struct.pack("<i", len(payload)))
                stream.write(payload)
            stream.write(struct.pack("<i", len(mats)))
            for row in mats:
                stream.write(row)
            stream.write(old.data[old.material_ranges[-1][1]:old.count_at])
            stream.write(struct.pack("<i", len(old.nodes) - sum(not b for b in edits.values()) + len(added)))
            stream.write(old.data[old.count_at + 4:old.children_at])
            for n, node in old.nodes.items():
                stream.write(edits[n] if n in edits else old.raw(node))
            for payload in added.values():
                stream.write(payload)
        with kn5_patch.open_flat(output) as result:
            kept = [n for n in old.nodes if n not in edits or edits[n]]
            if list(result.nodes) != [*kept, *added] or material_records(result) != mats:
                raise ValueError("書き戻した名前または材質表が変わりました")
            for n in kept:
                value = edits[n] if n in edits else old.raw(old.nodes[n])
                if result.raw(result.nodes[n]) != value:
                    raise ValueError(f"{n}: 予定されていないバイト差があります")
            for n, value in added.items():
                if result.raw(result.nodes[n]) != value:
                    raise ValueError(f"{n}: 追加部品の読み戻しが不一致")
            for n in WEST_NODES:
                v0, f0 = old.nodes[n].mesh(old.data)
                v1, f1 = result.nodes[n].mesh(result.data)
                if v0[:, :6].tobytes() != v1[:, :6].tobytes() or f0.tobytes() != f1.tobytes():
                    raise ValueError("西壁の形・法線が変わりました")
            if {n: payload for n, _, payload in texture_records(result)} != expected:
                raise ValueError("テクスチャの照合が不一致")
            report.update({"unchanged_nodes": len(old.nodes) - len(edits), "unchanged_textures": len(old.textures),
                           "old_triangles": sum(n.index_count // 3 for n in old.nodes.values()),
                           "new_triangles": sum(n.index_count // 3 for n in result.nodes.values()),
                           "unchanged_materials": len(old.materials), "added_meshes": len(added),
                           "added_triangles": sum(new.nodes[n].index_count//3 for n in added),
                           "removed_nodes": sorted(n for n, b in edits.items() if not b),
                           "edited_nodes": sorted(n for n, b in edits.items() if b),
                           "contact_nodes": [n for n in added if n.startswith("1WALL_")]})
            stats = {}
            for name in new.textures:
                lo, hi = result.texture_ranges[name]
                payload = result.data[lo:hi]
                with Image.open(BytesIO(payload)) as im:
                    stats[name] = {"size": list(im.size), "bytes": hi-lo,
                                   "pixels_sha256": sha256(im.convert("RGBA").tobytes()).hexdigest()}
            report["new_textures"] = stats
            report["road_island_nodes_unchanged"] = [
                n for n in kept if n.startswith(("1ROAD_kominoge_", "LINES_kominoge_", "kominoge_curb",
                                                 "1WALL_kominoge_curb", "kominoge_gravel", "kominoge_island_grass",
                                                 "t02b_paint_")) and n not in edits]
    return report


def assemble(source_stage, stage, parts_dir, baseline_sha, formal_sha):
    source = source_stage / "yabitsu"
    out = stage / "yabitsu"
    clone_tree(source, out)
    spec = read(parts_dir / "parts.json")
    with np.load(parts_dir / "parts.npz") as arrays:
        parts = parts_by_id(spec["parts"], arrays)
    rows, placements, placement_report, surface, obstruction = fit(source, parts)
    for name, (shape, triangles) in obstruction.items():
        item = placement_report[name]
        if item["road_plan_overlap_m2"] > .002 and intersects(triangles, surface.by_type["road"]):
            raise ValueError(f"{name}: 車道に入り込んでいます")
        item["crosses_west_wall"] = (item["west_wall_plan_overlap_m2"] > .002
                                     and intersects(triangles, surface.by_type["west"]))
        if item["crosses_west_wall"]:
            raise ValueError(f"{name}: 西の石垣に入り込んでいます")
    for name, item in placement_report.items():
        if item["missing"]:
            raise ValueError(f"{name}: 確認できない足元があります")
    utility_state = utilities.adjust(source_stage, surface, obstruction)
    conflicts = utilities.audit(source_stage, utility_state, obstruction)
    old_ids = {name for row in rows.values() for name in row.get("replaces", [])}
    replaced = replace(source, out, {n for n in old_ids if not n.startswith("t02_")})
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        manifest = Manifest(scratch)
        names, image_sources = materials(manifest, parts_dir, spec["materials"])
        counts = pack_parts(parts, manifest, names, rows, placements)
        source_counts = {n: sum(len(f) for _, _, f in subset) for n, subset in parts.items()}
        if counts != {n: source_counts[n] for n in placements}:
            raise ValueError("承認済みの三角形が欠落しました")
        # Include the western wall appearance in the material table, without
        # rendering the separate T03 sample.
        west_key = names["T03_road_west_blocks"]
        v, f = surface.by_type["west"][0], np.array([[0, 1, 2]])
        manifest.add_mesh(GROUP, "t04_west_material_reference", v, f, np.zeros((3, 2)), west_key, False)
        extra = kn5.write_from_manifest(manifest.save(), GROUP, scratch / "extra.kn5")
        visible = {name: footprints(np.concatenate([
            v[f, :3] @ placements[name][0].T + placements[name][1] for _, v, f in parts[name]]))
                   for name in placements if name.startswith(("farm_", "road_grass_w"))}
        east = shapely.union_all([shape.convex_hull for n, shape in visible.items() if n.startswith("farm_")]).buffer(.20)
        west = shapely.union_all([shape.convex_hull for n, shape in visible.items() if n.startswith("road_grass_w")]).buffer(.18)
        def edits(flat):
            vegetation, trimmed = clear_grass(flat, (east, west))
            return {**exact_edits(flat, old_ids), **vegetation, **utilities.edits(flat, utility_state)}, {"trimmed_grass": trimmed}
        (out / MODEL).unlink()
        inlay = merge(source / MODEL, extra, out / MODEL, west_key, edits)
        for filename, item in inlay["new_textures"].items():
            original = image_sources.get(filename, {}).get("art_pixels_sha256")
            if original and original != item["pixels_sha256"]:
                raise ValueError(f"{filename}: 画像の原寸ピクセルが変わりました")
    all_models = sorted({f for p in out.glob("models_*.ini") for f in s1_roadside.model_files(p.read_bytes())})
    added_images = {n.casefold() for n in inlay["new_textures"]}
    for filename in all_models:
        if filename == MODEL:
            continue
        with kn5_patch.open_flat(out / filename) as shared:
            if added_images & {name.casefold() for name in shared.textures}:
                raise ValueError(f"{filename}: T04の画像名が衝突しました")
    after = checksums(out)
    delta = {n for n in after if after[n] != baseline_sha.get(n)}
    if after.keys() != baseline_sha.keys() or delta != {MAIN, MODEL, NIGHT}:
        raise ValueError(f"T02bから許可されていない変更がありました: {delta}")
    transfer = [{"path": n, "before_sha256": formal_sha.get(n), "after_sha256": after[n],
                 "bytes": (out / n).stat().st_size}
                for n in sorted(after) if after[n] != formal_sha.get(n)]
    write_json(stage / "transfer_t04.json", {"relative_to": "yabitsu/", "files": transfer,
               "t02b_increment": [{**row, "before_sha256": baseline_sha[row["path"]]}
                                 for row in transfer if row["path"] in delta]})
    write_json(stage / "verification_t04.json", {
        "formal_files_hashed": len(formal_sha), "all_trial_sha256": after, "t02b_files_byte_equal": len(after)-len(delta),
        "driving_files_byte_equal": sum(p.endswith(("/fast_lane.ai", "/cameras.ini")) for p in baseline_sha),
        "old_houses_and_windows": replaced, "old_ids": sorted(old_ids), "inlay": inlay,
        "source_triangles": dict(counts), "placements": placement_report, "supports_vs_objects": conflicts,
        "model_files_name_checked": len(all_models)-1, "moved_utilities": utility_state[3],
    })
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=T02B, type=Path)
    parser.add_argument("--verify-rebuild", action="store_true")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    before = checksums(baseline / "yabitsu")
    if before != read(baseline / "verification_t02b.json")["all_trial_sha256"]:
        raise ValueError("T02bが報告のSHA-256に一致しません")
    formal = checksums(FORMAL)
    stage = Path(mkdtemp(prefix=".t04_pending.", dir=WORK))
    start = perf_counter()
    print(f"試験版を組み立て中 {stage}", flush=True)
    with TemporaryDirectory(dir=stage) as temp:
        parts = Path(temp)
        export_parts(parts)
        after = assemble(baseline, stage, parts, before, formal)
    if args.verify_rebuild:
        first_time = perf_counter() - start
        start = perf_counter()
        with TemporaryDirectory(prefix=".t04_repeat.", dir=WORK) as temp:
            path = Path(temp)
            parts = path / "parts"
            export_parts(parts)
            again = assemble(baseline, path, parts, before, formal)
        if after != again:
            raise ValueError(f"再生成の結果が異なります: {[n for n in after if after[n] != again.get(n)]}")
        write_json(stage / "rebuild_t04.json", {"sha256_equal": len(after), "first_seconds": first_time,
                                               "repeat_seconds": perf_counter()-start})
    if checksums(FORMAL) != formal or checksums(baseline / "yabitsu") != before:
        raise ValueError("正式版またはT02bの内容が変わりました")
    ready = stage.with_name(f"build_t04.{stage.name.rsplit('.', 1)[-1]}")
    stage.rename(ready)
    print(ready, flush=True)


if __name__ == "__main__":
    main()
