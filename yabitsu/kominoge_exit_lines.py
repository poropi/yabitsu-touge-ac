"""Rebuild the white paint on the assembled north exit, using its actual pavement."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from . import kn5, kn5_patch
from .kominoge_exit import ORANGE, RAIL, ROAD, WHITE, mesh, payload, trace
from .kominoge_split import load_features, polygon, stripe_parts, taper
from .split import EDGE_INSET, LINE_W, LIFT

# Existing mesh rows across the white paint. Nothing outside these rows is cut.
NORTH, SOUTH = 2206.5, 2260.5


def painted_intervals(vertices, faces, station):
    used = np.unique(faces)
    row = vertices[used[(vertices[used, 2] == station)], 0].astype(float)
    # The end rows meet separate ribbons. Interior cell vertices may lie between the rims.
    x = np.unique(row)
    return np.split(x, np.flatnonzero(np.diff(x) > .40) + 1)


def north_hatch(flat, base_row):
    features = load_features()
    original = polygon(features["hatch_north"]).difference(polygon(features["island"]))
    tip_z = -original.bounds[3]
    tip_x = trace(*mesh(flat, ORANGE), [tip_z]).mean()
    tip = np.array([tip_x, -tip_z])
    # Extend both sides past the joining row before buffering, so there is no white bar
    # across the base. These endpoints come from the preserved south half of the hatch.
    base = np.array([[base_row[1].min(), -SOUTH], [base_row[-2].max(), -SOUTH]])
    extended = tip + (base - tip) * 1.10
    triangle = Polygon([tip, *extended])
    rim = triangle.difference(triangle.buffer(-LINE_W, join_style="mitre"))
    bands = stripe_parts(triangle, -np.pi / 3, reference=original)
    return rim.union(bands).intersection(box(1030., -SOUTH, 1060., -NORTH))


def sidelines(flat, north_row, south_row):
    road = mesh(flat, ROAD)
    z = np.linspace(NORTH, SOUTH, int((SOUTH - NORTH) * 4) + 1)
    edges = trace(*road, z)
    result = []
    for side, index, sign in ((0, 0, 1), (1, -1, -1)):
        caps = [np.array([row[index].min(), row[index].max()]) for row in (north_row, south_row)]
        # The inherited line on the native road is farther in than the local line.
        # Join it on the straight part, outside the two photographed bends.
        inset = EDGE_INSET + (sign * (caps[0].mean() - edges[0, side]) - EDGE_INSET) * taper(
            (2235. - z) / (2235. - NORTH))
        center = edges[:, side] + sign * inset
        half_width = LINE_W * .5 * np.sqrt(1 + np.gradient(center, z)**2)
        rims = np.column_stack((center - half_width, center + half_width))
        # Match the original four cut edges down to the float32 coordinates at the joins.
        for end, distance, cap in ((0, z - NORTH, caps[0]), (-1, SOUTH - z, caps[1])):
            rims += taper(1. - distance / 2.)[:, None] * (cap - rims[end])
        result.append(Polygon(np.r_[np.c_[rims[:, 0], -z], np.c_[rims[::-1, 1], -z[::-1]]]))
    return result


def draped_paint(flat, footprint, old_cap_points):
    """Intersect each physical road triangle so the paint follows every change of grade."""
    vertices, indices = mesh(flat, ROAD)
    xyz = kn5_patch.world_vertices(vertices)[indices]
    xyz = xyz[(xyz[:, :, 1].min(1) <= -NORTH) & (xyz[:, :, 1].max(1) >= -SOUTH)]
    pavement = shapely.polygons(xyz[:, :, :2])
    keep = (shapely.area(pavement) > 0) & shapely.intersects(pavement, footprint)
    patches = shapely.intersection(pavement[keep], footprint)
    records = []
    for road, patch in zip(xyz[keep], patches, strict=True):
        normal = np.cross(road[1] - road[0], road[2] - road[0])
        for piece in shapely.get_parts(patch):
            if piece.geom_type != "Polygon" or piece.area == 0:
                continue
            for triangle in shapely.constrained_delaunay_triangles(piece).geoms:
                xy = np.asarray(triangle.exterior.coords)[:3].astype("<f4").astype(float)
                a, b = xy[1:] - xy[0]
                area = a[0] * b[1] - a[1] * b[0]
                if area == 0:
                    continue
                if area < 0:
                    xy = xy[::-1]
                height = road[0, 2] - ((xy - road[0, :2]) @ normal[:2]) / normal[2]
                z = -xy[:, 1]
                lift = LIFT + .002 + .003 * taper(1 - (z - NORTH)) + .001 * taper(1 - (SOUTH - z))
                height += lift
                # Snap the joining row to the paint that remains on the other side.
                for station, cap in old_cap_points.items():
                    at = z == station
                    height[at] = np.interp(xy[at, 0], cap[:, 0], cap[:, 1])
                records.extend(np.c_[xy[:, 0], height, z])
    pos, inv = np.unique(np.asarray(records).astype("<f4"), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    uv = pos[:, [0, 2]] / 4. + [0., 1.]
    normals = kn5.vertex_normals({}, pos.astype(float), faces)
    return np.c_[pos, normals, uv, kn5._tangents(pos, uv, normals, faces)], faces


def roadside_offsets(flat, native, roots, anchor):
    from .kominoge_t04_placement import Height

    x, _, z = np.asarray(roots).T
    dx = trace(*mesh(flat, anchor), z)[:, 1] - trace(*mesh(native, anchor), z)[:, 1]

    def floor_height(course, east):
        vertices, indices = mesh(course, "t02b_wood_floor_00")
        ground = Height(kn5_patch.world_vertices(vertices)[indices])
        return ground(np.c_[east, -z])

    dy = floor_height(flat, x + dx) - floor_height(native, x)
    if not np.all(np.isfinite(dy)):
        raise ValueError("植栽の移設前後の林床が見つかりません")
    return dx, dy


def bamboo_edits(flat, native):
    """Move each of the 14 culms with its four leaf cards, preserving its root depth."""
    stem_name = "t04_031"
    stem, faces = mesh(flat, stem_name)
    roots = []
    # tree() builds 14 five-sided rods and four leaf quads per rod in matching order.
    for cluster in faces.reshape(14, 10, 3):
        pts = np.unique(stem[cluster, :3].reshape(-1, 3), axis=0).astype(float)
        roots.append(pts[pts[:, 1] < pts[:, 1].min() + .25].mean(0))
    dx, dy = roadside_offsets(flat, native, roots, ROAD)
    edits = {}
    for name, nfaces in ((stem_name, 10), ("t04_029", 8), ("t04_029_back", 8)):
        vertices, triangles = mesh(flat, name)
        moved = vertices.copy()
        for group, sx, sy in zip(triangles.reshape(14, nfaces, 3), dx, dy, strict=True):
            used = np.unique(group)
            moved[used, 0] = vertices[used, 0] + sx
            moved[used, 1] = vertices[used, 1] + sy
        edits[name] = payload(flat, name, moved, triangles)
    return edits


def north_tree_edits(flat, native, main):
    """Carry the roadside broadleaf, including its trunk, with the north guardrail."""
    from .kominoge_t04_placement import Height

    trunk = "t04_025"
    vertices, faces = mesh(flat, trunk)
    used = np.unique(faces)
    bottom = used[vertices[used, 1] < vertices[used, 1].min() + .30]
    feet = np.unique(vertices[bottom, :3], axis=0).astype(float)
    if len(feet) != 8:
        raise ValueError("北の広葉樹の幹の基部が一致しません")
    x, y, z = feet.T
    root_z = [z.mean()]
    dx = (trace(*mesh(flat, RAIL), root_z) - trace(*mesh(native, RAIL), root_z))[0, 1]

    def soil(course, name, east):
        v, f = mesh(course, name)
        return Height(kn5_patch.world_vertices(v)[f])(np.c_[east, -z])

    # The moved foot straddles the edge of the woodland floor. Use the exposed
    # main terrain wherever the local forest surface ends.
    old = soil(native, "t02b_wood_floor_00", x)
    new = np.fmax(soil(flat, "t02b_wood_floor_00", x + dx),
                  soil(main, "G03_surf_main_07_ground_16_35_00", x + dx))
    rises = new - old
    if not np.isfinite(rises).all():
        raise ValueError("北の広葉樹の接地箇所が見つかりません")
    edits = {}
    for name in ("t04_017", "t04_017_back", trunk, "t04_039"):
        v, f = mesh(flat, name)
        moved = v.copy()
        moved[:, 0] = v[:, 0].astype(float) + dx
        moved[:, 1] = v[:, 1].astype(float) + rises.mean()
        if name == trunk:
            for foot, rise in zip(feet, rises, strict=True):
                matches = (v[bottom, :3] == foot).all(axis=1)
                moved[bottom[matches], 1] = foot[1] + rise
        edits[name] = payload(flat, name, moved, f)
    return edits


def verge_grass_edits(main, flat, native):
    # Seven individual grass cards crossed the rail as its beam followed the widening.
    # Other plants share these large tile meshes and retain their original records.
    edits = {}
    for tile, starts in ((70, (30, 49, 81, 117, 119, 129)), (71, (40,))):
        name = f"G03_veg_07_32_{tile}_0_foliage_00"
        vertices, faces = mesh(main, name)
        roots, groups = [], []
        for start in starts:
            indices = np.unique(faces[start:start + 2])
            card = np.unique(vertices[indices, :3], axis=0)
            feet = card[card[:, 1] == card[:, 1].min()]
            if len(card) != 4 or len(feet) != 2:
                raise ValueError(f"草の面が元の配置と一致しません: {name} {start}")
            roots.append(feet.astype(float).mean(0))
            groups.append(indices)
        dx, dy = roadside_offsets(flat, native, roots, RAIL)
        moved = vertices.copy()
        for group, sx, sy in zip(groups, dx, dy, strict=True):
            moved[group, 0] = vertices[group, 0] + sx
            moved[group, 1] = vertices[group, 1] + sy
        edits[name] = payload(main, name, moved, faces)
    return edits, {}


def rebuild_paint_and_asphalt(flat):
    vertices, faces = mesh(flat, WHITE)
    north_row, south_row = (painted_intervals(vertices, faces, z) for z in (NORTH, SOUTH))
    if len(north_row) != 2 or len(south_row) != 6:
        raise ValueError("白線の切断面がW04の形状と一致しません")
    z = vertices[faces, 2]
    if np.any((z.min(1) < NORTH) & (z.max(1) > NORTH) | (z.min(1) < SOUTH) & (z.max(1) > SOUTH)):
        raise ValueError("既存の白線三角形が接続断面をまたいでいます")
    keep = (z.min(1) < NORTH) | (z.max(1) > SOUTH)
    footprint = shapely.union_all([north_hatch(flat, south_row), *sidelines(flat, north_row, south_row)])
    used = vertices[np.unique(faces)]
    caps = {z: np.unique(used[used[:, 2] == z, :2], axis=0) for z in (NORTH, SOUTH)}
    new, new_faces = draped_paint(flat, footprint, caps)
    # Compact only referenced vertices. Retained triangles keep all eleven original fields.
    old, remap = np.unique(faces[keep], return_inverse=True)
    joined = np.concatenate([vertices[old], new])
    if len(joined) > 65535:
        raise ValueError("白線の頂点数がKN5の上限を超えています")
    triangles = np.concatenate([remap.reshape(-1, 3), new_faces + len(old)])
    edits = {WHITE: payload(flat, WHITE, joined, triangles)}
    # The original asphalt is tiled in world space. W04 moved the road vertices
    # while keeping their old U, visibly stretching the gravel on the east side.
    road, road_faces = mesh(flat, ROAD)
    textured = road.copy()
    used = np.unique(road_faces)
    textured[used, 6] = road[used, 0] / 4.
    if not np.array_equal(road, textured):
        edits[ROAD] = kn5_patch.indices_payload(flat, flat.nodes[ROAD], road_faces, textured)
    return edits, {}


def assemble_exit_lines(track, output, original=None):
    from .kominoge_exit_ground import restore_exit_ground
    from .kominoge_stage import FORMAL, MAIN, MODEL, checksums, clone_tree, patch, write_json

    track, output = track.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(track):
        raise ValueError(f"未使用の試し版出力先を指定してください: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    native_track = original or FORMAL.parent / "_backups/road_w02_before_20261201"
    before = checksums(track)
    with TemporaryDirectory(prefix="w05_pending_", dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        out = stage / "yabitsu"
        clone_tree(track, out)
        with (kn5_patch.open_flat(native_track / MODEL) as native,
              kn5_patch.open_flat(track / MAIN) as main):
            def restore(flat):
                records, checks = rebuild_paint_and_asphalt(flat)
                records.update(bamboo_edits(flat, native))
                records.update(north_tree_edits(flat, native, main))
                records.update(restore_exit_ground(flat, native))
                return records, checks
            edits = {MODEL: patch(track / MODEL, out / MODEL, restore)}
            with kn5_patch.open_flat(track / MODEL) as local:
                edits[MAIN] = patch(track / MAIN, out / MAIN,
                                    lambda main: verge_grass_edits(main, local, native))
        after = checksums(out)
        if checksums(track) != before or before.keys() != after.keys() or {
                k for k in before if before[k] != after[k]} != edits.keys():
            raise ValueError("試し版の変更対象または完成品のハッシュが一致しません")
        stage.rename(output)
    write_json(output.parent / "transfer_w05.json", {
        "relative_to": "yabitsu/", "file_count": len(before),
        "files": [{"path": name, "before_sha256": before[name], "after_sha256": after[name],
                   "bytes": (output / "yabitsu" / name).stat().st_size, **edits[name]}
                  for name in sorted(edits)],
    })
    return output
