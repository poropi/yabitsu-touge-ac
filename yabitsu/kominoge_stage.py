"""Assemble the Kominoge trial from the formal course without editing its source."""
import hashlib
import json
from pathlib import Path
from PIL import Image
import shutil
import subprocess
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, MultiPoint
from shapely.ops import unary_union

from . import config, kn5, kn5_patch, nagoki, s1_roadside
from .crosssection import Section
from .forest_ground import TriSoup
from .kominoge_split import (KominogeSplit, STONE_WALL_BATTER, TREE_ROOT, WALL_TOE, load_features, pieces, taper)
from .manifest import Manifest

REFERENCE = config.COMPARE_DIR / "kominoge_torii"
WORK = REFERENCE / "integrate/work"
FORMAL = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
GROUP = "yabitsu_kominoge_t02"
MODEL = GROUP + ".kn5"
MAIN = "yabitsu_main.kn5"
DRESS = "yabitsu_s3_dress.kn5"
TREES = "yabitsu_trees_light.kn5"
NIGHT = "yabitsu_environment.kn5"
SOURCE_MATERIALS = {"island_tree": (TREES, "yabitsu_treelight_61"),
                    "island_grass": (MAIN, "ground"),
                    "t02_green_shoulder": (DRESS, "dress_green")}
OLD_SPLIT = ("1ROAD_split_", "LINES_split_", "1WALL_split_", "split_")
GRASS_COLORS = {"t02_grass_green": (.35, .48, .18),
                "t02_grass_yellow": (.48, .53, .24),
                "t02_grass_shadow": (.26, .35, .14)}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def checksums(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    res = {}
    for p in files:
        with p.open("rb") as f:
            res[p.relative_to(root).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return res


def clone_tree(source, target):
    # APFS clone-on-write avoids duplicating the full course. Explicitly unlink
    # replaced files before writing so that the portable copy has its own inode.
    try:
        subprocess.run(["/bin/cp", "-cR", str(source), str(target)], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        shutil.copytree(source, target, dirs_exist_ok=True)


def in_bbox(triangles, bounds):
    bounds = np.asarray(bounds)
    return ((triangles.max(1) >= bounds[:2]) & (triangles.min(1) <= bounds[2:])).all(1)


def clip_triangles(vertices, faces, cut, *, split_boundary=False):
    """Preserve old records verbatim and re-triangulate only pieces touching the cut."""
    xy = kn5_patch.world_vertices(vertices)[:, :2]
    triangles = xy[faces]
    affected = np.flatnonzero(in_bbox(triangles, cut.bounds))
    shapes = shapely.polygons(triangles[affected])
    touched = shapely.intersects(shapes, cut)
    affected, shapes = affected[touched], shapes[touched]
    retained = np.ones(len(faces), dtype=bool)
    added_vertices, added_faces = [], []
    clips, removed = 0, 0
    base = len(vertices)
    for index, shape in zip(affected, shapes, strict=True):
        area = shape.area
        if area < 1e-9:
            continue
        remainder = shape.difference(cut)
        if remainder.area >= area - 1e-9:
            continue
        retained[index] = False
        if remainder.is_empty or remainder.area < 1e-9:
            removed += 1
            continue
        clips += 1
        p = triangles[index]
        basis = np.array([p[1] - p[0], p[2] - p[0]]).T
        ccw = np.linalg.det(basis) > 0
        for piece in shapely.get_parts(remainder):
            if piece.geom_type != "Polygon":
                continue
            for t in shapely.constrained_delaunay_triangles(piece).geoms:
                if t.area < 1e-9:
                    continue
                pt = np.asarray(t.exterior.coords)[:3]
                if shapely.is_ccw(t.exterior) != ccw:
                    pt = pt[::-1]
                u, v = np.linalg.solve(basis, (pt - p[0]).T)
                values = np.c_[1 - u - v, u, v] @ vertices[faces[index]]
                # Original corners survive clipping. Preserve all eleven fields
                # exactly, including tangents too small to survive interpolation.
                out_idx, source_idx = np.nonzero((pt[:,None,:] == p[None,:,:]).all(axis=2))
                values[out_idx] = vertices[faces[index, source_idx]]
                added_vertices.append(values)
                added_faces.append(np.arange(base, base + 3))
                base += 3
    if split_boundary:
        return (faces[retained], np.concatenate(added_vertices) if added_vertices else vertices[:0],
                {"untouched_triangles": int(retained.sum()), "clipped_triangles": clips,
                 "removed_triangles": removed, "new_triangles": len(added_faces)})
    if base > 65535:
        raise ValueError(f"既存の部品が頂点番号の上限を超えました: {base}")
    result = np.concatenate([vertices, *added_vertices]).astype("<f4") if added_vertices else vertices
    indices = np.concatenate([faces[retained], *[x[None, :] for x in added_faces]]).astype("<u2")
    untouched = int(retained.sum())
    if (result[:len(vertices)].tobytes() != vertices.tobytes()
            or indices[:untouched].tobytes() != faces[retained].tobytes()):
        raise ValueError("範囲外の頂点または三角形のバイトが変わりました")
    return result, indices, {"untouched_triangles": untouched, "clipped_triangles": clips,
                             "removed_triangles": removed, "new_triangles": len(added_faces)}


def clips(flat, nodes, cut):
    edits, checks = {}, {}
    for node in nodes:
        vertices, faces = node.mesh(flat.data)
        new, triangles, report = clip_triangles(vertices, faces, cut)
        if report["clipped_triangles"] or report["removed_triangles"]:
            edits[node.name] = kn5_patch.indices_payload(flat, node, triangles, new)
            checks[node.name] = report
    return edits, checks


def patch(source, output, edits_for, *, additions_for=None):
    with kn5_patch.open_flat(source) as flat:
        edits, checks = edits_for(flat)
        additions = additions_for(flat) if additions_for else {}
        if not edits and not additions:
            return {"unchanged": True, **checks}
        if output.exists():
            output.unlink()
        flat.patch(output, edits, additions=additions)
        kn5_patch.verify_patch(flat, output, edits, additions=additions)
        return {"unchanged_nodes_byte_equal": len(flat.nodes) - len(edits),
                "edited_nodes": sorted(edits), "added_nodes": sorted(additions), **checks}


class Terrain:
    def __init__(self, source, split, old):
        self.split = split
        self.station, self.base, self.top, self.floor, self.coping = split.wall()
        wall = Polygon(np.r_[self.base, self.top[::-1]])
        self.face = wall
        self.cut = unary_union([old.area().buffer(1.25), split.area().buffer(1.25), wall.buffer(8)]).intersection(split.window)
        self.area = self.cut.difference(split.area()).difference(wall)
        points = np.concatenate([split.features[k] for k in ("woods_east", "fields_east", "fields_west",
                                                               "house_se_dark", "house_se_orange", "house_sw_blue")])
        grid_scope = self.cut.union(MultiPoint(points).envelope).buffer(15).bounds
        verts, faces = [], []
        with kn5_patch.open_flat(source) as flat:
            self.ground_nodes = [n.name for n in flat.nodes.values() if n.name.startswith("1GRASS_")
                                 and n.sphere and circle_hits(n.sphere, grid_scope)]
            for name in self.ground_nodes:
                v, f = flat.nodes[name].mesh(flat.data)
                p = kn5_patch.world_vertices(v)
                f = f[in_bbox(p[f, :2], grid_scope)]
                if not len(f):
                    continue
                used, inverse = np.unique(f, return_inverse=True)
                faces.append(inverse.reshape(-1, 3) + sum(map(len, verts)))
                verts.append(p[used])
        self.original = TriSoup(np.concatenate(verts), np.concatenate(faces))

    def z(self, x, y):
        s, lateral = self.split.ground.coordinates(x, y)
        ground = self.original(x, y).filled(np.nan)
        road = self.split.ground.z(x, y)
        ground = np.where(np.isfinite(ground), ground, road - .09)
        left, right = self.split.edge(s, 1), self.split.edge(s, -1)
        a, b = self.split.ground.stations[[0, -1]]
        edit_limit = shapely.distance(shapely.points(np.c_[x, y]), self.cut.boundary)
        fade = taper(np.minimum(np.minimum((s - a), (b - s)) / 2, edit_limit / 1.25))
        verge = taper(1 - np.maximum(lateral - left - .6, right - lateral - .6) / 1.0)
        result = ground + (road - .055 - ground) * verge * fade
        crown = np.interp(s, self.station, self.coping)
        wall_fade = taper(np.minimum((s - self.station[0]) / 3, (self.station[-1] - s) / 3))
        top_edge = left + WALL_TOE + STONE_WALL_BATTER
        above = lateral >= top_edge - .09
        meadow = crown + np.clip((lateral - top_edge) * .105, 0., .85)
        blend = fade * wall_fade * taper((8. - (lateral - top_edge)) / 5.5) * above
        return result + blend * (meadow - result)

    def meshes(self):
        return pieces("1GRASS_kominoge_verge", self.area, self.z, 0., "ground", cell=.8, uv_scale=8.)


def meadow_grass(split, terrain):
    rng = np.random.default_rng(3414)
    s, _, top, _, _ = split.wall()
    n = split.ground.frame(s)[1]
    valid = (s > s[0] + 2.) & (s < s[-1] - 2.)
    top, n = top[valid], n[valid]
    rows = []
    for d in (.26, .57, .98, 1.44, 2.03, 2.74):
        points = top + (d + rng.uniform(-.14, .14, len(top)))[:, None] * n
        rows.append(points)
    xy = np.concatenate(rows)
    z = terrain.z(*xy.T) - .02
    widths = rng.uniform(.014, .040, (len(xy), 12))
    heights = rng.uniform(.24, .67, (len(xy), 12))
    yaw = rng.uniform(0, 2 * np.pi, widths.shape)
    wing = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    spread = rng.uniform(-.22, .22, (*widths.shape, 2))
    stem = xy[:, None, :] + spread
    narrow, wide = stem - widths[..., None] * wing, stem + widths[..., None] * wing
    z0 = np.broadcast_to(z[:, None], heights.shape)
    tip = stem + wing * heights[..., None] * .43
    v = np.stack([np.dstack((narrow, z0)), np.dstack((wide, z0)),
                  np.dstack((tip, z0 + heights))], axis=2).reshape(-1, 3)
    v = v.reshape(-1, 3, 3)
    meshes = []
    for i, mat in enumerate(GRASS_COLORS):
        co = v[i::len(GRASS_COLORS)].reshape(-1, 3)
        faces = np.arange(len(co)).reshape(-1, 3)
        uv = np.tile([[0, 0], [1, 0], [.5, 1]], (len(faces), 1))
        meshes.append((f"kominoge_meadow_blades_{i:02d}", co, faces, uv, mat, True))
    return meshes


def circle_hits(sphere, bounds):
    x, _, neg_y, r = sphere
    p = np.array([x, -neg_y])
    closest = np.clip(p, bounds[:2], bounds[2:])
    return np.linalg.norm(p - closest) <= r


def exact_edits(flat, prefixes, names=()):
    return {n: b"" for n in flat.nodes if n.startswith(prefixes) or n.removesuffix("_back") in names}


def material_from_track(m, track, name, files):
    specified_file, source = SOURCE_MATERIALS.get(name, (None, name))
    if name == "island_tree":
        # The formal asset uses the atlas entry; allow its versioned material name.
        files = [TREES]
    if specified_file:
        files = [specified_file]
    for filename in files:
        with kn5_patch.open_flat(track / filename) as flat:
            if source in flat.materials:
                i = flat.materials.index(source)
            elif name == "island_tree":
                i = next(i for i, tex in enumerate(flat.diffuse_textures) if tex and "treelight" in tex)
            else:
                continue
            texture = flat.diffuse_textures[i]
            lo, hi = flat.texture_ranges[texture]
            rel = f"textures/t02_{Path(texture).stem}.dds"
            path = m.root / rel
            if not path.exists():
                path.write_bytes(flat.data[lo:hi])
            m.add_material(name, texture=rel, alpha=flat.alpha_tested[i], two_sided=(name == "guardrail"))
            return
    raise ValueError(f"正式コースに材質がありません: {name}")


def sakura_atlas():
    catalog = json.loads((TREE_ROOT / "export/models.json").read_text(encoding="utf-8"))
    model = next(m for m in catalog["models"] if m["name"] == "near_broadleaf_a")
    with np.load(TREE_ROOT / "export" / model["npz"]) as asset:
        foliage = next(p for p in model["parts"] if p["name"] == "foliage")
        faces = asset["faces"][foliage["face_start"]:foliage["face_end"]]
        bounds = asset["uvs"][faces].reshape(-1, 2)
    with Image.open(TREE_ROOT / "trees_light.png") as source:
        atlas = np.array(source.convert("RGBA"))
    lo = np.floor(bounds.min(0) * [atlas.shape[1], atlas.shape[0]]).astype(int)
    hi = np.ceil(bounds.max(0) * [atlas.shape[1], atlas.shape[0]]).astype(int)
    leaves = atlas[atlas.shape[0] - hi[1]:atlas.shape[0] - lo[1], lo[0]:hi[0], :3]
    luminance = leaves @ [.22, .65, .13]
    leaves[:] = np.clip(luminance[..., None] * .65 + [135, 104, 129], 0, 255).astype("uint8")
    return kn5.dds_bytes(Image.fromarray(atlas), alpha_ref=.30)


def write_overlay(track, output, meshes, files, scratch, surround):
    m = Manifest(scratch)
    (scratch / "textures").mkdir()
    generated = surround.texture_images()
    sakura = "textures/t02_sakura_atlas.dds"
    (scratch / sakura).write_bytes(sakura_atlas())
    m.add_material("island_sakura", texture=sakura, alpha=True)
    for name, color in GRASS_COLORS.items():
        m.add_material(name, color=color, two_sided=True)
    rel = "textures/t02_wall_kenchi.dds"
    shutil.copyfile(track / "extension/dress_wall_kenchi.dds", scratch / rel)
    m.add_material("stone_wall", texture=rel, two_sided=True)
    for name in sorted({row[4] for row in meshes} - m.materials.keys()):
        if name in generated:
            rel = f"textures/t02_{name}.png"
            generated[name].save(scratch / rel)
            m.add_material(name, texture=rel)
        else:
            material_from_track(m, track, name, files)
    for name, v, f, uv, material, visible in meshes:
        m.add_mesh(GROUP, name, v, f, uv, material, visible)
    kn5.write_from_manifest(m.save(), GROUP, output)
    with kn5_patch.open_flat(output) as new:
        names = {t.casefold() for t in new.textures}
    for file in files:
        with kn5_patch.open_flat(track / file) as original:
            collisions = names & {n.casefold() for n in original.textures}
            if collisions:
                raise ValueError(f"{file}: テクスチャ名が衝突: {collisions}")


def register_model(raw):
    ids = [int(n) for n in s1_roadside.SECTION_LINE.findall(raw)]
    files = s1_roadside.model_files(raw)
    if len(ids) != len(set(ids)) or len(ids) != len(files) or MODEL in files:
        raise ValueError("既存のモデル一覧が不正です")
    sep = b"\r\n" if b"\r\n" in raw else b"\n"
    extra = sep.join((b"", f"[MODEL_{max(ids) + 1}]".encode(), f"FILE={MODEL}".encode(),
                      b"POSITION=0,0,0", b"ROTATION=0,0,0", b""))
    return raw + (b"" if raw.endswith(sep) else sep) + extra


def tree_edits(flat, split):
    regions = [split.area().buffer(.7)]
    for key in ("fields_east", "fields_west"):
        regions.append(Polygon(split.features[key]).buffer(0))
    # The meshes group a number of trees. Drop entire connected trees by
    # matching their roots, leaving all unrelated vertices and faces untouched.
    return roots_inside(flat, unary_union(regions))


def roots_inside(flat, region):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edits, checks = {}, {}
    for node in flat.nodes.values():
        if not node.sphere or not circle_hits(node.sphere, region.bounds):
            continue
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        # Exported cards may duplicate each corner for normals and UVs.
        vertices, corners = np.unique(np.round(xyz, 4), axis=0, return_inverse=True)
        tri = corners[f]
        graph = coo_matrix((np.ones(3 * len(f), dtype=bool), (tri.ravel(), np.roll(tri, 1, axis=1).ravel())),
                           shape=(len(vertices), len(vertices)))
        count, labels = connected_components(graph, directed=False)
        ids = labels[corners]
        zlo = np.full(count, np.inf)
        np.minimum.at(zlo, ids, xyz[:, 2])
        is_base = xyz[:, 2] <= zlo[ids] + .075
        c = np.bincount(ids[is_base], minlength=count)
        roots = np.column_stack([np.bincount(ids[is_base], xyz[is_base, i], minlength=count) / c
                                 for i in (0, 1)])
        drop = shapely.contains_xy(region, *roots.T)
        # Roots are the stable anchor for whole trees with trunk/leaf cards.
        # Independently packed leaf cards are culled only when every corner
        # is in the same footprint, avoiding cutting canopy across a border.
        belongs = ids[f[:, 0]]
        keep = ~drop[belongs]
        if (~keep).any():
            edits[node.name] = kn5_patch.indices_payload(flat, node, f[keep])
            checks[node.name] = {"removed_triangles": int((~keep).sum()), "retained_triangles": int(keep.sum())}
    return edits, {"vegetation": checks}


def assemble(stage, track):
    from . import kominoge_ai, kominoge_surround

    before = checksums(track)
    out = stage / "yabitsu"
    clone_tree(track, out)
    layouts = sorted(out.glob("models_*.ini"))
    files = sorted({model for layout in layouts for model in s1_roadside.model_files(layout.read_bytes())})
    sec = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    old, = nagoki.load_splits(sec)
    split = KominogeSplit(old, load_features())
    terrain = Terrain(track / MAIN, split, old)
    split.terrain_z = terrain.z
    extra_meshes = []

    def patch_main(flat):
        edits = exact_edits(flat, OLD_SPLIT, ("1WALL_s1_retaining_076", "1WALL_s1_retaining_077"))
        ground, stats = clips(flat, (flat.nodes[n] for n in terrain.ground_nodes), terrain.cut)
        houses, meshes, report = kominoge_surround.house_edits(flat, split.features, terrain.z)
        extra_meshes.extend(meshes)
        return {**edits, **ground, **houses}, {"terrain_triangles": stats, "houses": report,
                                           "replaced_split_and_walls": sorted(edits)}

    result = {
        MAIN: patch(track / MAIN, out / MAIN, patch_main),
        DRESS: patch(track / DRESS, out / DRESS, lambda f: (exact_edits(f, ("dress_split_",)), {})),
        TREES: patch(track / TREES, out / TREES, lambda f: tree_edits(f, split)),
    }
    night_meshes = []

    def patch_night(flat):
        edits, meshes, report = kominoge_surround.window_edits(flat, extra_meshes)
        night_meshes.extend(meshes)
        return edits, report

    def night_additions(flat):
        result = {}
        for name, xyz, faces, uv, material, visible in night_meshes:
            v = xyz @ kn5.C.T
            uv = uv * [1, -1] + [0, 1]
            n = kn5.vertex_normals({}, v, faces)
            t = kn5._tangents(v, uv, n, faces)
            out = kn5._Out()
            kn5._write_mesh(out, name, v, n, uv, t, faces, flat.materials.index(material), visible)
            result[name] = out.b.getvalue()
        return result

    result[NIGHT] = patch(track / NIGHT, out / NIGHT, patch_night, additions_for=night_additions)

    meshes = split.road_meshes() + terrain.meshes() + [split.wall_mesh()] + extra_meshes
    meshes += meadow_grass(split, terrain)
    meshes += list(kominoge_surround.surround_meshes(
        split.features, terrain.z, exclude=split.area().union(terrain.face).buffer(.15),
        existing_tree_kn5=track / TREES))
    with TemporaryDirectory(dir=stage) as temp:
        write_overlay(track, out / MODEL, meshes, files, Path(temp), kominoge_surround)
    for layout in layouts:
        raw = (track / layout.name).read_bytes()
        new = register_model(raw)
        if not new.startswith(raw):
            raise ValueError(f"既設モデルの設定が変わりました: {layout}")
        layout.write_bytes(new)

    ai_report = kominoge_ai.update(out, track, split, road_models=(MAIN, MODEL))
    after = checksums(out)
    changed = sorted(p for p in after if after[p] != before.get(p))
    allowed = {MAIN, DRESS, TREES, NIGHT, MODEL, *[p.name for p in layouts]}
    allowed.update(p for p in before if p.endswith(("/fast_lane.ai", "/cameras.ini")))
    if set(changed) - allowed or set(before) - set(after):
        raise ValueError(f"T02 の許可範囲の外でファイルが変化しました: {set(changed) - allowed}")
    if before != checksums(track):
        raise ValueError("正式版の照合値が変化しました")
    transfer = [{"path": n, "before_sha256": before.get(n), "after_sha256": after[n],
                 "bytes": (out / n).stat().st_size} for n in changed]
    write_json(stage / "transfer_t02.json", {"relative_to": "yabitsu/", "files": transfer})
    write_json(stage / "verification_t02.json", {
        "formal_files_unchanged": len(before), "trial_files_unchanged": len(after) - len(changed),
        "all_trial_sha256": after, "changed_kn5": result, "driving": ai_report,
        "surface_area_m2": split.carriageway.area, "island_area_m2": split.island.area,
        "red_area_m2": split.red.area, "hatch_area_m2": [area.area for area in split.hatches],
        "wall_length_m": LineString(terrain.base).length,
        "terrain_replaced_area_m2": terrain.cut.area, "old_and_new_join_rows": split.end_rows,
        "overlay_meshes": [row[0] for row in meshes],
    })
    return after


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-track", type=Path, default=FORMAL)
    parser.add_argument("--verify-rebuild", action="store_true")
    parser.add_argument("--north-exit", type=Path, metavar="OUTPUT",
                        help="W02完成品から小蓑毛の北出口を直線に組み直す")
    parser.add_argument("--native-track", type=Path,
                        help="W02で変形する前の元の中央線を持つKN5の場所")
    parser.add_argument("--north-exit-lines", type=Path, metavar="OUTPUT",
                        help="W04完成品の舗装に北出口の白線と斜線を引き直す")
    parser.add_argument("--south-entry", type=Path, metavar="OUTPUT",
                        help="W05完成品から小蓑毛の南入口を組み直す")
    args = parser.parse_args()
    if args.south_entry:
        from .kominoge_entry import assemble_south_entry

        print(assemble_south_entry(args.source_track, args.south_entry))
        return
    if args.north_exit_lines:
        from .kominoge_exit_lines import assemble_exit_lines

        print(assemble_exit_lines(args.source_track, args.north_exit_lines, args.native_track))
        return
    if args.north_exit:
        from .kominoge_exit import assemble_north_exit

        print(assemble_north_exit(args.source_track, args.north_exit, args.native_track))
        return
    start = perf_counter()
    stage = Path(mkdtemp(prefix=".t02_pending.", dir=WORK))
    print(f"試験版を組み立て中 {stage}", flush=True)
    after = assemble(stage, args.source_track.resolve())
    assembly_seconds = perf_counter() - start
    if args.verify_rebuild:
        start = perf_counter()
        with TemporaryDirectory(prefix=".t02_repeat.", dir=WORK) as temp:
            repeated = assemble(Path(temp), args.source_track.resolve())
        if after != repeated:
            raise ValueError(f"再生成結果が一致しません: {[key for key in after if after[key] != repeated.get(key)]}")
        write_json(stage / "rebuild_t02.json", {"all_trial_sha256_equal": len(after),
                                                "first_seconds": assembly_seconds,
                                                "rebuild_seconds": perf_counter() - start})
    ready = stage.with_name(f"build_t02.{stage.name.rsplit('.', 1)[-1]}")
    stage.rename(ready)
    print(ready)


if __name__ == "__main__":
    main()
