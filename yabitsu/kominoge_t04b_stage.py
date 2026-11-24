"""Make the small Kominoge T04b trial, byte-audited against the T04 course."""
import argparse
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from PIL import Image

from . import kn5, kn5_patch, s1_roadside
from .kominoge_split import SURVEY, load_features
from .kominoge_stage import FORMAL, GROUP, MAIN, MODEL, NIGHT, WORK, checksums, clip_triangles, clips, clone_tree, patch, write_json
from .kominoge_t02b_stage import material_records, relocated_material, texture_records
from .kominoge_t04_placement import Height
from .kominoge_t04_stage import T02B, export_parts, fit, materials, pack_parts, parts_by_id, read
from .kominoge_t04_remove import house_edits, night_edits, old_parts
from .kominoge_surround import _house_signatures, _house_windows
from . import kominoge_t04b_ground as support, kominoge_t04b_plants as plants
from .manifest import Manifest

T04 = WORK / "build_t04.npklzvm0"
OLD_SHED = "g1053_m2286"
RAIL_TRIM_M = 5.70
FIELD_PREFIX = {"west": ("t02_field_west_",), "east": ("t02b_east_field_",)}
MEADOW_BLADES = ("t02b_west_grass_", "t02b_field_grass_")


def with_material(flat, node, vertices, faces, material):
    blob = kn5_patch.indices_payload(flat, node, faces, vertices)
    offset = len(blob) - (node.end - node.indices_at - node.index_count*2)
    return blob[:offset] + struct.pack("<i", material) + blob[offset+4:]


def mesh_payload(name, vertices, faces, uv, material, *, visible=True, shadow=True):
    pos = vertices @ kn5.C.T
    coords = np.c_[uv[:, 0], 1-uv[:, 1]]
    triangles = kn5._triangles(faces)
    norm = kn5.vertex_normals({}, pos, triangles)
    t = kn5._tangents(pos, coords, norm, triangles)
    out = kn5._Out()
    kn5._write_mesh(out, name, pos, norm, coords, t, triangles, material, visible, cast_shadows=shadow)
    return out.b.getvalue()


def soil_textures(scratch):
    spec = Manifest(scratch)
    for key in ("west", "east"):
        name = f"t04b_field_{key}"
        (scratch / f"{name}.dds").write_bytes(kn5.dds_bytes(plants.field_image(key)))
        spec.add_material(name, texture=f"{name}.dds")
        # The two materials are used by the existing terrain meshes in the merged file.
        spec.add_mesh(GROUP, name, [[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]],
                      [[0,0],[1,0],[0,1]], name, False)
    spec.add_material("t04b_masonry", color=(.51, .49, .43))
    spec.add_mesh(GROUP, "t04b_masonry", [[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]],
                  [[0,0],[1,0],[0,1]], "t04b_masonry", False)
    return kn5.write_from_manifest(spec.save(), GROUP, scratch / "grounds.kn5")


def fields(flat, cut, new_materials):
    matrix = np.asarray(read(SURVEY)["calibration"]["pixel_to_local"])
    width, height = read(SURVEY)["calibration"]["image_size_px"]
    inverse = np.linalg.inv(np.vstack([matrix, [0., 0., 1.]]))
    result = {}
    for side, prefixes in FIELD_PREFIX.items():
        for name, node in flat.nodes.items():
            if not name.startswith(prefixes):
                continue
            vertices, faces = node.mesh(flat.data)
            vertices, faces, _ = clip_triangles(vertices, faces, cut)
            xy = kn5_patch.world_vertices(vertices)[:, :2]
            px = np.c_[xy, np.ones(len(xy))] @ inverse.T
            v = vertices.copy()
            v[:, 6:8] = px[:, :2] / [width, height]
            v[:, 8:11] = kn5._tangents(v[:, :3], v[:, 6:8], v[:, 3:6], faces)
            result[name] = with_material(flat, node, v, faces, new_materials[f"t04b_field_{side}"])
    return result


def trim_rail(flat, ground):
    rail = LineString(load_features()["guardrail_ne"])
    result = {}
    beam = flat.nodes["t02_guardrail_beam"]
    ring_s = np.linspace(0., rail.length, beam.vertex_count//9)
    first = int(np.searchsorted(ring_s, RAIL_TRIM_M))
    for name, node in flat.nodes.items():
        if name.removesuffix("_back") not in {"t02_guardrail_beam", "t02_guardrail_posts", "1WALL_t02_guardrail"}:
            continue
        v, f = node.mesh(flat.data)
        world = kn5_patch.world_vertices(v).astype(float)
        is_post = "posts" in name
        if is_post:
            # Reuse the old southern post at the new end and keep the rest
            # of the northern support pattern intact.
            n = 23
            assert len(world) % n == 0 and np.all(f // n == f[:, :1] // n)
            center = world.reshape(-1, n, 3)[:, :, :2].mean(1)
            s = shapely.line_locate_point(rail, shapely.points(center))
            move = int(np.argsort(s)[1])
            endpoint = ring_s[first] + .46
            a = np.asarray(rail.interpolate(s[move]).coords[0])
            b = np.asarray(rail.interpolate(endpoint).coords[0])
            xy = center[move] + b-a
            shift = np.r_[b-a, ground([xy])[0]-ground([center[move]])[0]]
            v = v.copy()
            v[move*n:(move+1)*n, :3] += shift @ kn5.C.T
            keep = (s[f[:, 0]//n] >= endpoint) | (f[:, 0]//n == move)
            result[name] = kn5_patch.indices_payload(flat, node, f[keep], v)
            continue
        n = 2 if name.startswith("1WALL") else 9
        assert len(world) % n == 0
        assert len(world)//n == len(ring_s)
        keep = (f >= first*n).all(1)
        # Recreate the rolled-out end on the first two rings. The further rings,
        # posts and all unaffected material and index records remain original.
        near = np.flatnonzero((ring_s >= ring_s[first]) & (ring_s < ring_s[first]+.65))
        p = shapely.get_coordinates(shapely.line_interpolate_point(rail, ring_s[near]))
        direction = (np.asarray(rail.interpolate(ring_s[first]+.75).coords[0])
                     - np.asarray(rail.interpolate(ring_s[first]-.30).coords[0]))
        outward = np.array([direction[1], -direction[0]])/np.linalg.norm(direction)
        v = v.copy()
        amount = .14*(1-(ring_s[near]-ring_s[first])/.65)**2
        selected = (near[:, None]*n + np.arange(n)).ravel()
        v[selected, 0] += np.repeat(amount * outward[0], n)
        v[selected, 2] -= np.repeat(amount * outward[1], n)
        result[name] = kn5_patch.indices_payload(flat, node, f[keep], v)
    if len(result) != 6:
        raise ValueError("防護柵6部品が一致しません")
    end = rail.interpolate(ring_s[first])
    return result, {"retreat_m": float(ring_s[first]), "old_xy": list(rail.coords[0]),
                    "new_xy": list(end.coords[0]), "photo": "farm_ne.png"}


def packed_vegetation(scratch, source_parts, spec, edited, parts, rows, placements):
    export = Manifest(scratch)
    names, _ = materials(export, source_parts, spec["materials"])
    pack_parts(parts, export, names, rows, placements)
    original = kn5.write_from_manifest(export.save(), GROUP, scratch / "original.kn5")
    old_files = export.meshes.copy()
    export.meshes.clear()
    export.groups.clear()
    pack_parts({**parts, **edited}, export, names, rows, placements)
    if list(old_files) != list(export.meshes) or any(
        old_files[n]["material"] != row["material"] for n, row in export.meshes.items()
    ):
        raise ValueError("承認済み部品の組み分けが変わりました")
    revised = kn5.write_from_manifest(export.save(), GROUP, scratch / "adjusted.kn5")
    return original, revised, names


def combine(flat, extra, output, edits, additions):
    mats = material_records(flat) + material_records(extra)
    textures = [*texture_records(flat), *texture_records(extra)]
    expected = [name for name in flat.nodes if edits.get(name, True)] + list(additions)
    with output.open("wb") as stream:
        stream.write(flat.data[:10])
        stream.write(struct.pack("<i", len(textures)))
        for _, header, payload in textures:
            stream.write(header + struct.pack("<i", len(payload)))
            stream.write(payload)
        stream.write(struct.pack("<i", len(mats)))
        for mat in mats:
            stream.write(mat)
        stream.write(flat.data[flat.material_ranges[-1][1]:flat.count_at])
        stream.write(struct.pack("<i", len(expected)))
        stream.write(flat.data[flat.count_at+4:flat.children_at])
        for node in flat.nodes.values():
            stream.write(edits[node.name] if node.name in edits else flat.raw(node))
        for blob in additions.values():
            stream.write(blob)
    with kn5_patch.open_flat(output) as built:
        if list(built.nodes) != expected or material_records(built) != mats or list(texture_records(built)) != textures:
            raise ValueError("景観ファイルの再読込が一致しません")
        for name, node in built.nodes.items():
            value = additions[name] if name in additions else edits[name] if name in edits else flat.raw(flat.nodes[name])
            if built.raw(node) != value:
                raise ValueError(f"{name}: 意図しないバイト差")
    return {"unchanged_nodes": len(flat.nodes)-len(edits), "edited_nodes": sorted(edits),
            "added_nodes": list(additions), "unchanged_textures": len(flat.textures),
            "new_textures": list(extra.textures), "unchanged_materials": len(flat.materials)}


def marking_audit(flat):
    """Fit each KN5 DDS axis in the driver's southbound frame before any edits."""
    glyphs = "速度おとせ"
    positions = []
    for i, glyph in enumerate(glyphs):
        node = flat.nodes[f"t02b_paint_letter_{i}_0"]
        v, f = node.mesh(flat.data)
        v = v[np.unique(f)]
        xy = kn5_patch.world_vertices(v)[:, :2]
        uv = np.linalg.lstsq(np.c_[xy-xy.mean(0), np.ones(len(xy))], v[:, 6:8], rcond=None)[0]
        # DDS image right is west and image bottom is north when read from a car pointing south.
        if uv[0, 0] >= 0 or uv[1, 1] <= 0 or np.linalg.det(uv[:2]) >= 0:
            raise ValueError(f"路面の文字 {glyph} の向きが正しくありません")
        texture = flat.diffuse_textures[node.material]
        lo, hi = flat.texture_ranges[texture]
        with Image.open(BytesIO(flat.data[lo:hi])) as im:
            if not np.any(np.asarray(im.convert("RGBA"))[:, :, 3] > 127):
                raise ValueError(f"路面の文字 {glyph} の画像が空です")
        center = xy.mean(0) + np.linalg.solve(uv[:2].T, [.5,.5]-uv[2])
        positions.append({"glyph": glyph, "xy": center.tolist(), "node": node.name, "dds": texture,
                          "image_axes": uv[:2].tolist()})
    if not np.all(np.diff([x["xy"][1] for x in positions]) > 0.):
        raise ValueError("下りの路面文字の並びが正しくありません")
    return positions


def assemble(baseline, stage, source_parts, formal, incoming):
    source, out = baseline / "yabitsu", stage / "yabitsu"
    clone_tree(source, out)
    spec = read(source_parts / "parts.json")
    with np.load(source_parts / "parts.npz") as arrays:
        parts = parts_by_id(spec["parts"], arrays)
    rows, placements, before, surface, obstacles = fit(T02B / "yabitsu", parts)
    if before.keys() != read(baseline / "verification_t04.json")["placements"].keys():
        raise ValueError("T04の部品台帳が再生成と一致しません")
    pads, extensions, audit = support.supports(parts, rows, placements, surface, obstacles)
    cut, land = support.pad_meshes(pads, surface)
    new_surface = Height(np.concatenate([v[f] for v, f, _ in land]))
    old_ground = surface.ground["ground"]
    def ground(xy):
        revised = new_surface(xy)
        return np.where(np.isfinite(revised), revised, old_ground(xy))
    contact = support.contact_report(audit, surface, ground)
    for key, item in before.items():
        if key not in contact:
            continue
        contact[key]["t04_report_m"] = item["clearance_m"]
    changed, plant_report = plants.adjust(parts, rows, placements, ground, old_ground)
    for key, values in plant_report.items():
        values["t04_report_m"] = before[key]["clearance_m"]
    contact.update(plant_report)
    old_shed = old_parts({OLD_SHED})
    signatures = _house_signatures(old_shed)
    def main_edits(flat):
        nodes = [node for node in flat.nodes.values() if node.name.startswith("1GRASS_") and
                 node.sphere and shapely.distance(Point(node.sphere[0], -node.sphere[2]), cut) <= node.sphere[3]]
        terrain, terrain_report = clips(flat, nodes, cut)
        houses, old_report = house_edits(flat, signatures)
        if not old_report["removed_triangles_by_id"].get(OLD_SHED):
            raise ValueError("白い別棟を署名で確認できません")
        return {**terrain, **houses}, {"terrain": terrain_report, "old_shed": old_report}
    test_main = patch(source / MAIN, out / MAIN, main_edits)
    old_windows = list(_house_windows(old_shed[OLD_SHED]))
    test_night = (patch(source / NIGHT, out / NIGHT, lambda flat: night_edits(flat, old_shed))
                  if old_windows else {"source_windows": 0})
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        original, adjusted, names = packed_vegetation(scratch, source_parts, spec, changed, parts, rows, placements)
        grounds = soil_textures(scratch)
        with (kn5_patch.open_flat(source / MODEL) as old, kn5_patch.open_flat(original) as regenerated,
              kn5_patch.open_flat(adjusted) as adjusted, kn5_patch.open_flat(grounds) as extra):
            if regenerated.nodes.keys() != adjusted.nodes.keys():
                raise ValueError("植生の部品単位が変わりました")
            node_names = {n: i for i, n in enumerate(old.materials)}
            new_mats = {n: i + len(old.materials) for i, n in enumerate(extra.materials)}
            edits, rail = trim_rail(old, ground)
            terrain, scenery_clip = clips(old, [n for n in old.nodes.values() if n.name.startswith("1GRASS_kominoge_verge")], cut)
            edits.update(terrain)
            edits.update(fields(old, cut, new_mats))
            planting_nodes = []
            for name, node in regenerated.nodes.items():
                index = node_names[regenerated.materials[node.material]]
                payload = relocated_material(regenerated, node, index-node.material)
                if old.raw(old.nodes[name]) != payload:
                    raise ValueError(f"{name}: T04の形が生成元から再現できません")
                new = adjusted.nodes[name]
                if adjusted.raw(new) != regenerated.raw(node):
                    new = relocated_material(adjusted, new, index-new.material)
                    edits[name] = new
                    planting_nodes.append(name)
            for name, n in old.nodes.items():
                if name.startswith(MEADOW_BLADES):
                    v, contact[name] = plants.ground_blades(old, n, ground, old_ground)
                    _, f = n.mesh(old.data)
                    edits[name] = kn5_patch.indices_payload(old, n, f, v)
            additions = {}
            for i, (v, f, uv) in enumerate(land):
                name = f"1GRASS_t04b_grade_{i:02d}"
                additions[name] = mesh_payload(name, v, f, uv, node_names["ground"])
            for i, (key, (v, f, uv), style, collision) in enumerate(extensions):
                mat = new_mats["t04b_masonry"] if style == "masonry" else node_names[names[style]]
                name = f"{'1WALL_' if collision else ''}t04b_foot_{key}_{i:02d}"
                additions[name] = mesh_payload(name, v, f, uv, mat)
            dense, leaves, shrubs = plants.hedge_screen(ground, surface.road)
            for name, (v, f, uv), material in (
                ("t04b_east_hedge_inner", dense, node_names[names["T03_road_clip"]]),
                ("t04b_east_hedge_leaf", leaves, node_names["t02b_azalea_leaf"]),
                ("t04b_east_hedge_leaf_back", leaves, node_names["t02b_azalea_leaf"]),
            ):
                if name.endswith("_back"):
                    f = f[:, ::-1]
                additions[name] = mesh_payload(name, v, f, uv, material)
            markings = marking_audit(old)
            protections = ("1ROAD_", "LINES_", "kominoge_curb", "1WALL_kominoge_curb", "kominoge_gravel",
                           "kominoge_island_grass", "t02b_paint_", "t02b_sign_", "t02b_utility_", "t02b_mirror")
            if any(n.startswith(protections) for n in edits):
                raise ValueError("道・島・路面標示・標識に変更があります")
            if any(n not in old.nodes for n in edits) or additions.keys() & old.nodes.keys():
                raise ValueError("部品名が一致しません")
            (out / MODEL).unlink()
            inlay = combine(old, extra, out / MODEL, edits, additions)
            inlay.update(planting_nodes=planting_nodes, unchanged_protected=sum(n.startswith(protections) for n in old.nodes),
                         terrain=scenery_clip)
    result = checksums(out)
    changed_files = {n for n in set(result) | incoming.keys() if incoming.get(n) != result.get(n)}
    if changed_files - {MAIN, MODEL, NIGHT} or result.keys() != incoming.keys():
        raise ValueError(f"T04の範囲外のファイルが変わりました {changed_files}")
    transfer = [{"path": n, "before_sha256": formal.get(n), "after_sha256": result[n],
                 "bytes": (out / n).stat().st_size} for n in result if result[n] != formal.get(n)]
    write_json(stage / "transfer_t04b.json", {"relative_to": "yabitsu/", "files": transfer,
               "t04_increment": [{**row, "before_sha256": incoming[row["path"]]} for row in transfer
                                 if row["path"] in changed_files]})
    write_json(stage / "verification_t04b.json", {"all_trial_sha256": result,
        "formal_files_hashed": len(formal), "unchanged_files_from_t04": len(result)-len(changed_files),
        "changed_files": sorted(changed_files), "driving_files_byte_equal": sum(
            name.endswith(("/fast_lane.ai", "/cameras.ini")) for name in incoming),
        "ground_m2": cut.area, "pad_count": len(pads), "extensions": len(extensions), "contact": contact,
        "main": test_main, "night": test_night, "model": inlay, "rail": rail, "markings": markings,
        "white_objects": {"removed": OLD_SHED, "retained": ["house_solar", "house_garden_outbuildings"],
                          "new_hedge_plants": shrubs}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=T04)
    parser.add_argument("--verify-rebuild", action="store_true")
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    incoming = checksums(baseline / "yabitsu")
    if incoming != read(baseline / "verification_t04.json")["all_trial_sha256"]:
        raise ValueError("T04試験版が記録と一致しません")
    formal = checksums(FORMAL)
    def run(stage):
        with TemporaryDirectory(dir=stage) as location:
            path = args.parts.resolve() if args.parts else Path(location)
            if args.parts is None:
                export_parts(path)
            return assemble(baseline, stage, path, formal, incoming)
    stage = Path(mkdtemp(prefix=".t04b_pending.", dir=WORK))
    print(stage, flush=True)
    start = perf_counter()
    result = run(stage)
    first = perf_counter()-start
    if args.verify_rebuild:
        with TemporaryDirectory(prefix=".t04b_repeat.", dir=WORK) as other:
            if run(Path(other)) != result:
                raise ValueError("作り直したファイルのバイトが違います")
            for filename in ("verification_t04b.json", "transfer_t04b.json"):
                if (stage / filename).read_bytes() != (Path(other) / filename).read_bytes():
                    raise ValueError(f"{filename}: 作り直しで変わりました")
        write_json(stage / "rebuild_t04b.json", {"files_equal": len(result), "first_seconds": first,
                                              "repeat_seconds": perf_counter()-start-first})
    if checksums(FORMAL) != formal or checksums(baseline / "yabitsu") != incoming:
        raise ValueError("正式版かT04のファイルが変わりました")
    ready = stage.with_name(f"build_t04b.{stage.name.rsplit('.', 1)[1]}")
    stage.rename(ready)
    print(ready, flush=True)


if __name__ == "__main__":
    main()
