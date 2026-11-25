"""北原調査表から既存橋を移し、仮設の擁壁・防護柵・電柱を試験コースに載せる。"""
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString

from . import config, dress_mountain, dress_parts, geo, kn5, kn5_patch, textures
from .house_kit import Parts
from .kitahara_k02_scene import FORMAL, GROUP
from .kominoge_stage import patch
from .kominoge_t04_placement import Height

ALIGNMENT = config.DATA_MANUAL / "kitahara_k02_alignment.json"
TOWN = config.DATA_MANUAL / "s5_kitahara.json"
BASE_WALL = "1WALL_kitahara_obj_retaining"
MESH = "kitahara_obj_railing_bars"
FRONT_POINTS = "front_wall"
CABLING = ("mt_poles_044", "mt_wires_044", "mt_wires_044_back")
CABLE_JOIN_M = 29563.16
RIGHT_OLD_CABLING = {"mt_poles_061", "mt_wires_061", "mt_wires_061_back"}
STANDARD_RAIL_OFFSET = 4.10


def read_alignment():
    return json.loads(ALIGNMENT.read_text(encoding="utf-8"))


def retaining_profile(layout, row, stations):
    side = row["side"]
    edge = layout.width(stations, side)
    toe_offset = edge + row["edge_extra_m"]
    heights = np.interp(stations, *np.asarray(row["profile_s_height_m"]).T)
    toe = layout.at(stations, side * toe_offset)
    crest = layout.at(stations, side * (toe_offset + row["batter"] * heights))
    base = layout.z(layout.edges(stations, side)) + row["floor_delta_m"]
    return np.c_[toe, base], np.c_[crest, base + heights]


def ridge_points(xy, radius):
    a = np.arange(8) * np.pi / 4
    ring = radius * np.c_[np.cos(a), np.sin(a)]
    return xy[:, None, :] + np.r_[[[0., 0.]], ring]


def feet(xy, radius, ground):
    """使用する足元の中心と周り8点を同じ面で採り、浮きと埋まりを記録する。"""
    xy = np.asarray(xy, float)
    points = ridge_points(xy, radius)
    values = np.asarray(ground(*points.reshape(-1, 2).T)).reshape(points.shape[:2])
    if not np.isfinite(values).all():
        raise ValueError("接地の高さを取得できません")
    # A slope can sit between the two tolerances without requiring a pad.
    base = np.maximum(values.min(1) - .020, values.max(1) - .099)
    base = np.minimum(base, values.min(1) + .049)
    return np.c_[xy, base], contact_result(values, base, xy)


def contact_result(ground_heights, bases, xy):
    dz = np.asarray(ground_heights).reshape(len(xy), -1) - bases[:, None]
    float_m = np.maximum(0., -dz.min(1))
    sink_m = np.maximum(0., dz.max(1))
    failing = (float_m > .05) | (sink_m > .10)
    return {
        "contact_count": len(xy),
        "maximum_gap_m": float(float_m.max(initial=0.)),
        "maximum_burial_m": float(sink_m.max(initial=0.)),
        "outside_tolerance": int(failing.sum()),
        "failures": [{"at": [float(a), float(b)], "gap_m": float(g), "burial_m": float(d)}
                     for a, b, g, d in np.c_[xy[failing], float_m[failing], sink_m[failing]]],
    }


def _vector_azimuth(points):
    return np.arctan2(points[:, 1], points[:, 0])


def _turn_xy(xy, turn):
    c, s = np.cos(turn), np.sin(turn)
    return np.c_[c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]]


def bridge_vertices(layout, row, world, *, kind, raise_right):
    station, offset = layout.coordinates(world[:, :2])
    a0, b0 = row["old_s_m"]
    a1, b1 = row["s_m"]
    new_s = a1 + (station - a0) * ((b1 - a1) / (b0 - a0))
    shift_right, shift_left = np.subtract(row["existing_rail_target_offset_m"],
                                          [-STANDARD_RAIL_OFFSET, STANDARD_RAIL_OFFSET])
    shift = np.where(offset < 0., shift_right, shift_left)
    if kind != "rail":
        shift *= np.clip(np.abs(offset) / STANDARD_RAIL_OFFSET, 0., 1.) if kind == "girder" else 0.
    new_offset = offset + shift
    before = layout.at(station + .08) - layout.at(station - .08)
    after = layout.at(new_s + .08) - layout.at(new_s - .08)
    turn = _vector_azimuth(after) - _vector_azimuth(before)
    delta_from_frame = world[:, :2] - layout.at(station, offset)
    xy = layout.at(new_s, new_offset) + _turn_xy(delta_from_frame, turn)
    edge = np.where(offset < 0., -3.5, 3.5)
    z = world[:, 2] + layout.z(layout.at(new_s, edge)) - layout.z(layout.at(station, edge))
    if kind == "rail":
        z += (offset < 0.) * raise_right
    if kind == "girder":
        z += np.clip((-offset - 3.5) / .6, 0., 1.) * raise_right
    return np.c_[xy, z], turn


def _moved_mesh(flat, node, layout, row, raise_right):
    vertices, faces = node.mesh(flat.data)
    kind = ("girder" if "girder" in node.name else "pier" if "_pier_" in node.name else "rail")
    moved, turn = bridge_vertices(layout, row, kn5_patch.world_vertices(vertices), kind=kind, raise_right=raise_right)
    edited = vertices.copy()
    edited[:, :3] = moved @ kn5.C.T
    for start in (3, 8):
        direction = kn5_patch.world_vertices(edited[:, start:start + 3])
        direction[:, :2] = _turn_xy(direction[:, :2], turn)
        edited[:, start:start + 3] = direction @ kn5.C.T
    return _mesh_payload(flat, node, faces, edited)


def _mesh_payload(flat, node, faces, edited):
    blob = bytearray(kn5_patch.indices_payload(flat, node, faces, edited))
    xyz = edited[:, :3]
    center = (xyz.min(0) + xyz.max(0)) / 2.
    radius = np.linalg.norm(xyz - center, axis=1).max() * 1.0001 + .0001
    struct.pack_into("<4f", blob, len(blob) - 17, *center, radius)
    return bytes(blob)


def _mesh(manifest, name, material, geometry, *, shadow=None):
    manifest.add_mesh(GROUP, name, *geometry, material, cast_shadows=shadow)


def _parts(manifest, prefix, part, *, wall_mat="", shadow=None):
    for name, v, f, uv, material, _ in part.items(prefix, wall_mat):
        _mesh(manifest, name, material, (v, f, uv), shadow=shadow)


def _ribbon(bottom, top, longitudinal, transverse, *, flip=False):
    n = len(bottom)
    i = np.arange(n - 1)
    faces = np.c_[i, i + 1, i + 1 + n, i + n]
    if flip:
        faces = faces[:, ::-1]
    v = np.r_[bottom, top]
    if np.isscalar(transverse):
        transverse = np.full(n, transverse)
    uv = np.c_[np.tile(longitudinal, 2), np.r_[np.zeros(n), transverse]]
    return v, faces, uv


def _wall(manifest, name, row, layout, sample, contact):
    axis = np.asarray(row["profile_s_height_m"])[:, 0]
    stations = np.unique(np.r_[axis, layout.samples(*axis[[0, -1]], .25)])
    toe, crest = retaining_profile(layout, row, stations)
    existing = np.asarray(sample(*toe[:, :2].T))
    if not np.isfinite(existing).all():
        raise ValueError(f"{name}: 擁壁足元の高さを取得できません")
    toe[:, 2] = existing - .02
    contact[name] = contact_result(existing, toe[:, 2], toe[:, :2])
    longitudinal = (stations - stations[0]) / 2.
    dy = np.linalg.norm(crest - toe, axis=1) / 2.
    _mesh(manifest, f"1WALL_k02_{name}", "k02_masonry",
          _ribbon(toe, crest, longitudinal, dy, flip=row["side"] < 0))

    section = crest.copy()
    setback = np.subtract(layout.at(stations, row["side"]), layout.at(stations))
    section[:, :2] += setback * .11
    # Thin coping strip is part of the wall. Its upper face runs directly
    # into the hillside and covers the masonry's top edge.
    _mesh(manifest, f"k02_{name}_coping", "k02_coping",
          _ribbon(crest, section, longitudinal, .055, flip=row["side"] > 0))


def _station_line(layout, row, step):
    stations = layout.samples(*row["s_m"], step)
    return stations, layout.at(stations, row["offset_m"])


def _beam(manifest, name, row, layout, sample, contact):
    stations, _ = _station_line(layout, row, .65)
    side = np.sign(row["offset_m"])
    flare = np.maximum(1. - np.minimum(stations - stations[0], stations[-1] - stations) / 1.2, 0.) ** 2
    offset = row["offset_m"] + side * .19 * flare
    center = layout.at(stations, offset)
    z = np.asarray(sample(*center.T))
    if not np.isfinite(z).all():
        raise ValueError(f"{name}: ガードレールの高さを取得できません")
    profile = np.asarray(dress_mountain.BEAM)
    xyz = np.stack([np.c_[layout.at(stations, offset + side * o), z + h] for o, h in profile], axis=1)
    n = len(profile)
    i = np.arange(len(stations) - 1)[:, None] * n + np.arange(n - 1)
    faces = np.stack((i, i + n, i + n + 1, i + 1), axis=-1).reshape(-1, 4)
    if side < 0:
        faces = faces[:, ::-1]
    uvs = np.c_[np.tile((profile[:, 1] - profile[0, 1]) / .5, len(stations)),
                np.repeat((stations - stations[0]) / 16., n)]
    _mesh(manifest, f"1WALL_k02_{name}", "k02_beam", (xyz.reshape(-1, 3), faces, uvs))
    s_posts = np.linspace(stations[0] + .30, stations[-1] - .30,
                          max(2, int(np.ceil((stations[-1] - stations[0]) / 3.9)) + 1))
    post_xy = layout.at(s_posts, np.interp(s_posts, stations, offset) + side * .075)
    base, readback = feet(post_xy, .052, sample)
    post = Parts()
    for x, y, zb in base:
        post.cyl("k02_white_steel", [x, y, zb], [x, y, zb + .74], .052, 8)
    _parts(manifest, f"k02_{name}_posts", post)
    contact[name] = readback


def _bars(manifest, name, xy, z, height, material, *, step=.145, top_rail=.038,
          lower_rail=.028, contact_log=None):
    line = LineString(xy)
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    lng = stations / 2.
    for q, thickness, suffix in ((height, top_rail, "top"), (.12, lower_rail, "bottom")):
        _mesh(manifest, f"k02_{name}_{suffix}", material,
              _ribbon(np.c_[xy, z + q - thickness], np.c_[xy, z + q], lng, thickness))
    s_posts = np.linspace(0., line.length, 1 + int(np.ceil(line.length / 1.95)))
    s_bars = np.arange(step, line.length, step)
    loc_post = shapely.get_coordinates(shapely.line_interpolate_point(line, s_posts))
    loc_bar = shapely.get_coordinates(shapely.line_interpolate_point(line, s_bars))
    elevation = np.interp(np.r_[s_posts, s_bars], stations, z)
    base = elevation - .023
    parts = Parts()
    for p, h, b in zip(loc_post, elevation[:len(loc_post)], base[:len(loc_post)], strict=True):
        parts.cyl(material, [*p, b], [*p, h + height + .005], .029, 6)
    for p, h in zip(loc_bar, elevation[len(loc_post):], strict=True):
        parts.cyl(material, [*p, h + .105], [*p, h + height - .023], .012, 4)
    _parts(manifest, f"k02_{name}_bars", parts)
    if contact_log is not None:
        contact_log[name] = contact_result(elevation[:len(loc_post)], base[:len(loc_post)], loc_post)


def _net(manifest, name, xy, z, height, *, color, contact=None):
    material = f"k02_{color}_mesh"
    axis = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    _mesh(manifest, f"k02_{name}_mesh", material,
          _ribbon(np.c_[xy, z], np.c_[xy, z + height], axis / 2., height / 1.5), shadow=False)
    line = LineString(xy)
    s = np.linspace(0., line.length, 1 + int(np.ceil(line.length / 2.1)))
    coords = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    base = np.interp(s, axis, z)
    p = Parts()
    for pos, level in zip(coords, base, strict=True):
        p.cyl(f"k02_{color}_steel", [*pos, level - .025], [*pos, level + height + .014], .027, 6)
    _parts(manifest, f"k02_{name}_posts", p)
    if contact is not None:
        contact[name] = contact_result(base, base - .025, coords)


def _rail_barriers(manifest, layout, spec, ground, contacts):
    for name, row in spec.items():
        kind = row["kind"]
        if kind == "beam":
            _beam(manifest, name, row, layout, ground, contacts)
            continue
        s, xy = _station_line(layout, row, .45)
        z = np.asarray(ground(*xy.T))
        if kind == "bridge_bars":
            z = layout.z(layout.edges(s, -1)) + .125
        if not np.isfinite(z).all():
            raise ValueError(f"{name}: 柵の高さを取得できません")
        if kind == "white_mesh":
            _net(manifest, name, xy, z, row["height_m"], color="white", contact=contacts)
        else:
            mat = "k02_bridge_steel" if kind == "bridge_bars" else "k02_dark_steel"
            _bars(manifest, name, xy, z, row["height_m"], mat,
                  step=.132 if kind == "bridge_bars" else .148, contact_log=contacts)


def _utility_base(layout, row, radius, sample_ground):
    origin = np.array(geo.to_local(*row["at"]))
    base, readback = feet(origin[None, :], radius, sample_ground)
    if not readback["outside_tolerance"]:
        return base[0], readback, 0.

    shifts = np.array([(s, o) for s in (0., -.45, .45, -.9, .9, -1.35, 1.35, 1.75)
                       for o in (0., -.23, .23, -.41, .41, -.65, .65, -.92, .92, 1.2)])
    order = np.argsort(np.linalg.norm(shifts, axis=1), kind="stable")
    ds, dl = shifts[order].T
    s = row["s_m"] + ds
    lateral = row["offset_m"] + np.sign(row["offset_m"]) * dl
    plausible = (s >= 29503.15) & (np.abs(lateral) >= 3.5 + radius + .04)
    candidates = layout.at(s[plausible], lateral[plausible])
    points = ridge_points(candidates, radius)
    values = np.asarray(sample_ground(*points.reshape(-1, 2).T)).reshape(points.shape[:2])
    valid = np.flatnonzero(np.isfinite(values).all(1) & (np.ptp(values, axis=1) <= .148))
    if not len(valid):
        return base[0], readback, 0.
    nearest = candidates[valid[[0]]]
    fitted, readback = feet(nearest, radius, sample_ground)
    return fitted[0], readback, float(np.linalg.norm(nearest[0] - origin))


def _utility(manifest, layout, spec, sample_ground, contacts, old_cable_start):
    positions = {}
    parts = Parts()
    replacement = {}
    for name, row in spec["utility_and_signs"].items():
        if row["kind"] == "sign":
            continue
        is_pole = row["kind"] == "utility"
        base, readback, moved = _utility_base(layout, row, .14 if is_pole else .055, sample_ground)
        contacts[name] = readback
        height = row["height_m"]
        top = base + [0., 0., height]
        angle = np.radians(row["facing_deg"])
        side = np.array([np.cos(angle), -np.sin(angle), 0.])
        side *= np.sign(row["offset_m"])
        if is_pole:
            parts.cyl("k02_poles", base, top, .14, 8)
            center = top - [0., 0., .94]
            parts.cyl("k02_steel", center - .83 * side, center + .83 * side, .033, 6)
            positions[name] = [*base]
        else:
            path = (base, top - [0., 0., .55], top - .30 * side - [0., 0., .18],
                    top - .76 * side, top - 1.59 * side)
            for a, b in zip(path[:-1], path[1:], strict=True):
                parts.cyl("k02_poles", a, b, .055 if a is base else .039, 8)
            parts.cyl("k02_lamp_cap", path[-1] + .16 * side, path[-1] - .20 * side, .093, 10)
        replacement[name] = {"z_m": float(base[2]), "heading_compass_deg": row["facing_deg"],
                             "latlon": [float(c) for c in geo.from_local(*base[:2])],
                             "ground_fit_shift_m": moved}
    _parts(manifest, "k02_utilities", parts)
    for i, route in enumerate(spec["wire_routes"]):
        chain = [positions[name] for name in route]
        if i == 0:
            chain.insert(0, old_cable_start)
        v, f, uv = dress_parts.wire_mesh(chain, n_wires=4, top=9.05, sag=.66, width=.018)
        _mesh(manifest, f"k02_wires_{i}", "k02_wire", (v, f, uv), shadow=False)
    return replacement


def _material(manifest):
    path = manifest.root / "textures"
    path.mkdir(exist_ok=True)
    mason = textures._kenchi_moss(w=512, h=512, seed=214, stones=4)
    Image.fromarray(mason).save(path / "k02_masonry.png")
    dress_mountain.guardrail_texture(seed=107, aged=False).save(path / "k02_beam.png")
    manifest.add_material("k02_masonry", texture="textures/k02_masonry.png", two_sided=True)
    manifest.add_material("k02_beam", texture="textures/k02_beam.png", two_sided=True)
    for color, rgb in (
        ("coping", (.34, .32, .27)), ("white_steel", (.66, .66, .59)),
        ("dark_steel", (.088, .094, .074)), ("bridge_steel", (.21, .16, .116)),
        ("green_steel", (.18, .29, .142)), ("poles", (.47, .454, .40)),
        ("steel", (.21, .206, .18)), ("wire", (.088, .086, .070)),
        ("lamp_cap", (.46, .293, .14)),
    ):
        manifest.add_material(f"k02_{color}", color=rgb, two_sided=True)
    argent = dress_mountain.chainlink_texture()
    for key, rgb in (("white", (178, 178, 156)), ("green", (70, 102, 63))):
        image = Image.new("RGBA", argent.size, (*rgb, 255))
        image.putalpha(argent.getchannel("A"))
        image.save(path / f"k02_{key}_mesh.png")
        manifest.add_material(f"k02_{key}_mesh", texture=f"textures/k02_{key}_mesh.png",
                              alpha=True, alpha_ref=.20, two_sided=True)


def _path_lattice(town):
    row = town["objects"][0]
    axis = LineString(np.c_[*geo.to_local(*np.asarray(row["points"]).T)])
    return np.asarray(axis.segmentize(.65).coords), axis


def _along_wall(axis, xy):
    s = shapely.line_locate_point(axis, shapely.points(xy))
    point = shapely.get_coordinates(shapely.line_interpolate_point(axis, s))
    ahead = shapely.get_coordinates(shapely.line_interpolate_point(axis, np.minimum(s + .15, axis.length)))
    behind = shapely.get_coordinates(shapely.line_interpolate_point(axis, np.maximum(s - .15, 0.)))
    tangent = ahead - behind
    normal = tangent[:, [1, 0]] * [-1, 1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return s, point, normal


def _cap_height(xy, triangles):
    cap = Height(triangles)(xy)
    if not np.isfinite(cap).all():
        idx = np.flatnonzero(np.isfinite(cap))
        if len(idx) < len(cap) / 2:
            raise ValueError("交差点正面の壁天端を取得できません")
        cap = np.interp(np.arange(len(cap)), idx, cap[idx])
    return cap


def _front_wall_patch(flat, axis, xy, spec, manifest, ground, contact):
    # The baseline groups three stretches of wall into one KN5 node.
    # Change only the boxes along the northern wall and preserve all others.
    node = flat.nodes[BASE_WALL]
    vertices, faces = node.mesh(flat.data)
    all_xyz = kn5_patch.world_vertices(vertices)
    front = _triangles_near_axis(all_xyz, faces, axis, .5)
    surface = all_xyz[faces[front]]
    cap = _cap_height(xy, surface)
    path_s, _, path_norm = _along_wall(axis, xy)
    toe_shift = np.interp(path_s, *np.asarray(spec["shift_profile_s_m"]).T)
    toe = xy + path_norm * toe_shift[:, None]
    crest = toe + path_norm * spec["top_batter_m"]
    toe_ground = np.asarray(ground(*toe.T))
    if not np.isfinite(toe_ground).all():
        raise ValueError("交差点正面の壁足元を取得できません")

    ids = np.unique(faces[front])
    source_xyz = all_xyz[ids]
    s, _, normal = _along_wall(axis, source_xyz[:, :2])
    maximum = np.interp(s, path_s, cap)
    height_factor = np.clip((source_xyz[:, 2] - maximum + spec["height_m"]) / spec["height_m"], 0., 1.)
    shift = np.interp(s, path_s, toe_shift) + height_factor * spec["top_batter_m"]
    pos = source_xyz.copy()
    pos[:, :2] += normal * shift[:, None]
    # Keep the crest at its measured height. Bring the bottom edge to the
    # new shoulder without leaving the old concrete bases below the verge.
    is_top = height_factor > .86
    base_xy = pos[~is_top, :2]
    existing = np.asarray(ground(*base_xy.T))
    if not np.isfinite(existing).all():
        raise ValueError("交差点正面の壁の接地面を取得できません")
    pos[~is_top, 2] = existing - .024
    contact["intersection_wall"] = contact_result(existing, pos[~is_top, 2], base_xy)

    edited = vertices.copy()
    edited[ids, :3] = pos @ kn5.C.T
    visual_faces = np.searchsorted(ids, faces[front])
    uv = np.c_[s / 2., pos[:, 2] / 2.]
    _mesh(manifest, "k02_intersection_wall_front", "k02_masonry", (pos, visual_faces, uv))

    _net(manifest, "intersection_white", crest, cap, spec["coping_fence_height_m"],
         color="white", contact=contact)
    back = crest + path_norm * spec["back_fence_offset_m"]
    z = np.asarray(ground(*back.T))
    if not np.isfinite(z).all():
        raise ValueError("正面奥の金網の高さを取得できません")
    _net(manifest, "intersection_green", back, z, spec["back_fence_height_m"],
         color="green", contact=contact)
    return _mesh_payload(flat, node, faces, edited), {
        "original_cap_m_range": [float(cap.min()), float(cap.max())],
        "shift_from_original_wall_m": [float(toe_shift.min()), float(toe_shift.max())],
        "relaid_wall_faces": int(front.sum()), "non_front_wall_faces": int((~front).sum()),
        "toe_m": [float(toe_ground.min()), float(toe_ground.max())],
    }


def _triangles_near_axis(xyz, faces, axis, distance):
    centers = xyz[faces, :2].mean(1)
    return shapely.distance(shapely.points(centers), axis) < distance


def _remove_near_axis(flat, name, axis, distance=.65):
    if name not in flat.nodes:
        return None, 0
    node = flat.nodes[name]
    vertices, faces = node.mesh(flat.data)
    xyz = kn5_patch.world_vertices(vertices)
    remove = _triangles_near_axis(xyz, faces, axis, distance)
    if not remove.any():
        return None, 0
    return kn5_patch.indices_payload(flat, node, faces[~remove]), int(remove.sum())


def _keep_cabling(flat, edits, layout, name):
    node = flat.nodes[name]
    vertices, faces = node.mesh(flat.data)
    xyz = kn5_patch.world_vertices(vertices)
    station, _ = layout.coordinates(xyz[:, :2])
    keep = (station[faces] <= CABLE_JOIN_M).all(1)
    edits[name] = kn5_patch.indices_payload(flat, node, faces[keep])
    return xyz[np.unique(faces[keep])]


def _kitahara_patch(flat, spec, axis):
    names = spec["junction"]["closures"]["remove_visible_suffixes"] + ["cone_000", "cone_001"]
    names = [f"kitahara_{name}" for name in names]
    if set(names) - flat.nodes.keys():
        raise ValueError("北原の見える仮設柵を照合できません")
    collision = spec["junction"]["closures"]["keep_collision"]
    if collision not in flat.nodes:
        raise ValueError("既存の交差点の見えない壁がありません")
    edits = dict.fromkeys(names, b"")
    counts = {}
    for name in (MESH, MESH + "_back"):
        payload, removed = _remove_near_axis(flat, name, axis)
        if payload is not None:
            edits[name] = payload
        counts[name] = removed
    return edits, {"retained_collision": collision, "removed_visible_closures": names, "fence_triangles_removed": counts}


def _mountain_patch(flat, layout, spec, axis):
    edits = {}
    for name, row in spec["bridges"].items():
        prefix = row.get("existing_rail_mesh_prefix")
        if not prefix:
            continue
        nodes = [n for n in flat.nodes.values() if n.name.startswith(prefix + "_")]
        if not nodes:
            raise ValueError(f"{name}: 旧欄干を照合できません")
        for node in nodes:
            edits[node.name] = _moved_mesh(flat, node, layout, row, .125 if name == "yamanokami" else 0.)
    old_fence_counts = {}
    for name in ("mt_kitahara_chainlink", "mt_kitahara_chainlink_back", "mt_kitahara_fence_posts"):
        payload, removed = _remove_near_axis(flat, name, axis)
        if payload is not None:
            edits[name] = payload
        old_fence_counts[name] = removed
    original = {name: _keep_cabling(flat, edits, layout, name) for name in CABLING}
    edge_xyz = original["mt_wires_044"]
    station, _ = layout.coordinates(edge_xyz[:, :2])
    endpoints = edge_xyz[station > station.max() - .21]
    old_cable_end = np.r_[endpoints[:, :2].mean(0), endpoints[:, 2].max() - 9.05]
    edits.update(dict.fromkeys(RIGHT_OLD_CABLING, b""))
    return edits, {"front_fence_removed_triangles": old_fence_counts, "old_cable_start": old_cable_end.tolist()}


def _bridge_patch(flat, layout, spec):
    edits = {}
    for name, row in spec["bridges"].items():
        if "osm_way" not in row:
            continue
        marker = f"bridge_{row['osm_way']}_"
        nodes = [n for n in flat.nodes.values() if n.name.startswith((marker, "1WALL_" + marker))]
        if not nodes:
            raise ValueError(f"{name}: 旧橋を照合できません")
        for n in nodes:
            edits[n.name] = _moved_mesh(flat, n, layout, row, .125 if name == "yamanokami" else 0.)
    return edits, {}


def apply(track, layout, manifest, sample_ground):
    track = config.assert_writable(Path(track)).resolve()
    if track == FORMAL.resolve():
        raise ValueError("Macの完成品は書き換えません")
    survey = read_alignment()
    origin = json.loads(TOWN.read_text(encoding="utf-8"))
    xy, axis = _path_lattice(origin)
    _material(manifest)
    contact_log = {}
    m0 = sum(2 * m["faces"] for m in manifest.meshes.values())
    for name, row in survey["walls"].items():
        _wall(manifest, name, row, layout, sample_ground, contact_log)
    _rail_barriers(manifest, layout, survey["fences"], sample_ground, contact_log)

    def kitahara_edits(flat):
        edits, changes = _kitahara_patch(flat, survey, axis)
        edits[BASE_WALL], changes["intersection_wall"] = _front_wall_patch(
            flat, axis, xy, survey["junction"][FRONT_POINTS], manifest, sample_ground, contact_log)
        return edits, changes

    def front_visual_edits(flat):
        name = "visual_" + BASE_WALL
        payload, removed = _remove_near_axis(flat, name, axis, .5)
        if payload is None:
            raise ValueError("交差点正面の元の見た目の壁を照合できません")
        return {name: payload}, {"replaced_front_wall_triangles": removed}

    with TemporaryDirectory(dir=track.parent, prefix="k02_infra_") as raw_tmp:
        tmp = Path(raw_tmp)
        reports = {}
        names = (
            ("yabitsu_kitahara.kn5", kitahara_edits),
            ("yabitsu_mountain_dress.kn5", lambda f: _mountain_patch(f, layout, survey, axis)),
            ("yabitsu_s5.kn5", lambda f: _bridge_patch(f, layout, survey)),
            ("yabitsu_visual_updates.kn5", front_visual_edits),
        )

        for filename, edits in names:
            reports[filename] = patch(track / filename, tmp / filename, edits)
        positions = _utility(manifest, layout, survey, sample_ground, contact_log,
                             reports["yabitsu_mountain_dress.kn5"]["old_cable_start"])
        for filename, _ in names:
            (tmp / filename).replace(track / filename)

    return {"kn5": reports, "contact": contact_log, "placed_utilities": positions,
            "triangles_new_infra_before_backfaces":
                sum(2 * m["faces"] for m in manifest.meshes.values()) - m0,
            "gap_fill_footings": 0}
