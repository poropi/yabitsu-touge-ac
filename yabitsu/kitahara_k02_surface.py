"""路面、右歩道と左側溝、地形・湖面を試験コースに加える。"""
from io import BytesIO
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import Polygon

from . import kn5_patch
from .kitahara_k02_scene import (
    BASE_SURFACES, GROUP, GROUND_PREFIX, START, WALK_PREFIX, Surfaces,
    fit_terrain, gap_water, paint_stations, terrain_edit,
)
from .kominoge_stage import circle_hits, clip_triangles, clips, in_bbox, patch
from .town import grid_drape


def add_materials(track, manifest):
    sources = {
        "deck": ("yabitsu_visual_updates.kn5", "visual_concrete_plain"),
        "walk": ("yabitsu_s5.kn5", "asphalt"),
        "curb": ("yabitsu_s5.kn5", "concrete"),
        "gutter": ("yabitsu_minoge_m02.kn5", "m07_plaza_grate"),
        "gravel": ("yabitsu_minoge_m02.kn5", "m10_west_light_gravel"),
        "orange": ("yabitsu_s5.kn5", "line_orange"),
        "white": ("yabitsu_s5.kn5", "line_white"),
        "green": ("yabitsu_visual_updates.kn5", "visual_paint_green"),
        "water": ("yabitsu_s5.kn5", "water"),
        "bank": ("yabitsu_s5.kn5", "ground"),
    }
    folder = manifest.root / "textures"
    folder.mkdir(exist_ok=True)
    for name, (filename, material) in sources.items():
        with kn5_patch.open_flat(track / filename) as source:
            i = source.materials.index(material)
            texture_path = source.diffuse_textures[i]
            color = (.91, .91, .91)
            texture = None
            if texture_path:
                lo, hi = source.texture_ranges[texture_path]
                texture = str(Path("textures") / f"k02_{name}_{Path(texture_path).name}")
                data = source.data[lo:hi]
                if name in ("gravel", "deck"):
                    with Image.open(BytesIO(data)) as image:
                        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
                    gain = [0.77, 0.69, 0.58] if name == "gravel" else [0.83, 0.80, 0.75]
                    texture = str(Path(texture).with_suffix(".png"))
                    Image.fromarray(np.clip(rgb * gain, 0, 255).astype("u1")).save(manifest.root / texture)
                else:
                    (manifest.root / texture).write_bytes(data)
                color = None
            manifest.add_material(f"k02_{name}", texture=texture, color=color,
                                  alpha=source.alpha_tested[i], alpha_ref=source.alpha_ref[i])


def _names(flat, prefixes):
    return {n: b"" for n in flat.nodes if n.startswith(prefixes)}


def _sections(mesh, names):
    return [node for node in mesh.nodes.values() if node.sphere and node.name.startswith(names)]


def modify_course(track, layout, baseline):
    bounds = layout.read_scope.bounds
    centre = layout.spec["junction_centre"]
    stop = min(29905.0, layout.end)
    left_cut = layout.ribbon(29698, stop, 3.48, 6.8)
    right_cut = layout.ribbon(29698, 29897.9, -7., -3.48)
    # Existing left pavement around the actual junction remains connected to route 64.
    paint_cut = layout.ribbon(centre["start_m"], centre["end_m"] + 2., -.20, .20)
    cut = left_cut.union(right_cut)
    road_void = layout.ribbon(29717.5, 29895.5, -3.51, 3.82)
    wall_faces = []
    for wall in layout.walls:
        axis, heights = np.asarray(wall["profile_s_height_m"]).T
        side = wall["side"]
        crest = lambda s: 3.5 + wall["edge_extra_m"] + wall["batter"] * np.interp(s, axis, heights) + .24
        if side > 0:
            wall_faces.append(layout.ribbon(axis[0], axis[-1], 3.46, crest, step=.55))
        else:
            wall_faces.append(layout.ribbon(axis[0], axis[-1], lambda s: -crest(s), -3.46, step=.55))
    ground_cut = shapely.union_all([road_void, *wall_faces])
    bridge_roads = shapely.union_all([layout.ribbon(*b.get("main_span", b["span"]), -3.27, 3.27)
                                     for b in layout.spec["bridge_decks"]])
    application = {}

    def clipping(flat, candidates, domain):
        return clips(flat, [n for n in _sections(flat, candidates) if circle_hits(n.sphere, domain.bounds)], domain)

    def edits(flat, file):
        out, names, old_faces = {}, {}, {}
        for node in _sections(flat, GROUND_PREFIX):
            if node.name.startswith("TERRAIN_FAR_") or not circle_hits(node.sphere, bounds):
                continue
            v, f = node.mesh(flat.data)
            corrected = terrain_edit(v, f, layout, lambda xy, z: fit_terrain(layout, baseline, xy, z))
            count = int(np.count_nonzero(v[:, 1] != corrected[:, 1]))
            if count:
                names[node.name] = count
            if circle_hits(node.sphere, ground_cut.bounds):
                corrected, f, report = clip_triangles(corrected, f, ground_cut)
                if report["clipped_triangles"] or report["removed_triangles"]:
                    old_faces[node.name] = report
            if count or node.name in old_faces:
                out[node.name] = kn5_patch.indices_payload(flat, node, f, corrected)
        if file == "yabitsu_s5.kn5":
            out.update(_names(flat, ("1WALL_s1_retaining_389", "1WALL_s1_retaining_390", "LINES_track_pave_043")))
        elif file == "yabitsu_kitahara.kn5":
            labels = tuple(f"bld_sign_{key}_" for key in layout.spec["blank_building_sign_ids"])
            out.update(_names(flat, labels))
            for candidates, domain in ((WALK_PREFIX, cut), (("LINES_kitahara_000",), paint_cut)):
                result, changed = clipping(flat, candidates, domain)
                out.update(result)
                old_faces.update(changed)
        elif file == "yabitsu_visual_updates.kn5":
            out.update(_names(flat, ("visual_LINES_track_pave_043",)))
        elif file == "yabitsu_mountain_dress.kn5":
            result, changed = clipping(flat, ("mt_leaves_lane", "mt_leaves_edge"), bridge_roads)
            out.update(result)
            old_faces.update(changed)
        return out, {"height_vertices": names, "clipping": old_faces}

    for file in (*BASE_SURFACES, "yabitsu_visual_updates.kn5", "yabitsu_mountain_dress.kn5"):
        path = track / file
        out = path.with_suffix(".k02.tmp")
        application[file] = patch(path, out, lambda flat: edits(flat, file))
        if out.exists():
            out.replace(path)
    return application


def _add(manifest, name, geometry, sample, material, *, cell, lift=0., uv_scale=4.):
    for i, (v, f, uv) in enumerate(grid_drape(geometry, sample, lift, cell=cell, uv_scale=uv_scale)):
        manifest.add_mesh(GROUP, f"{name}_{i:02d}", v, f, uv, f"k02_{material}",
                          cast_shadows=False)


def _ribbon_strip(manifest, name, bottom, top, material, *, twist=False):
    n = len(bottom)
    vertices = np.vstack((bottom, top))
    row = np.arange(n - 1)
    a = np.c_[row, row + n, row + 1]
    b = np.c_[row + 1, row + n, row + n + 1]
    faces = np.vstack((a, b))
    if twist:
        faces = faces[:, ::-1]
    along = np.r_[0., np.linalg.norm(np.diff(bottom[:, :2], axis=0), axis=1).cumsum()]
    uv = np.column_stack((np.r_[along, along] / 2., np.repeat([0., 1.], n)))
    manifest.add_mesh(GROUP, name, vertices, faces, uv, f"k02_{material}", cast_shadows=False)


def wall_banks(layout, surface, manifest):
    # Start the real hillside at the back of the crest. The strip is part of
    # the ground surface and reconnects to the clipped original terrain.
    for i, wall in enumerate(layout.walls):
        axis, heights = np.asarray(wall["profile_s_height_m"]).T
        s = np.unique(np.r_[axis, layout.samples(axis[0], axis[-1], step=.5)])
        height = np.interp(s, axis, heights)
        side = wall["side"]
        road_width = layout.width(s, side)
        crest_offset = road_width + wall["edge_extra_m"] + wall["batter"] * height
        inner = layout.at(s, side * (crest_offset - .015))
        outer = layout.at(s, side * (crest_offset + .31))
        crest = layout.z(layout.edges(s, side)) + wall["floor_delta_m"] + height
        outer_z = surface.land(outer)
        outer_z = np.where(np.isfinite(outer_z), outer_z, crest + .06)
        _ribbon_strip(manifest, f"1GRASS_k02_wall_bank_{i}", np.c_[inner, crest - .023],
                      np.c_[outer, outer_z], "bank", twist=side == 1)


def junction_verge(layout, surface, manifest):
    axis = layout.north_wall
    # Pave the shoulder between the old raised walk and the surveyed wall toe.
    # This uses the finished ground directly, with no solid filler underneath.
    old = layout.old_north_wall
    paved = Polygon([*old.coords, *list(axis.coords)[::-1]]).buffer(0)
    _add(manifest, "k02_route64_walk", paved, surface.ground_z, "walk", cell=.6, lift=.004)
    area = axis.buffer(-.66, single_sided=True).difference(axis.buffer(-.48, single_sided=True))
    _add(manifest, "k02_route64_drain", area, surface.ground_z, "gutter", cell=.7, lift=.008)


def walking_surface(layout, surface, manifest):
    s = layout.samples(START, 29898.4, step=.7)
    s = np.unique(np.r_[s, *[r["span"] for r in layout.spec["bridge_decks"]]])
    width = layout.walk_width(s) * taper_at_entry(s)
    road_edge = -layout.width(s, -1)
    inner = layout.at(s, road_edge - .035)
    outer = layout.at(s, road_edge - width - .035)
    edge = surface.edge_z(s, -1)
    step = layout.walk_step(s) * taper_at_entry(s)
    top_inner = np.c_[inner, edge + step]
    top_outer = np.c_[outer, edge + step - width * .013]
    for i, (a, b) in enumerate(((top_outer, top_inner), (np.c_[inner, edge - .025], top_inner),
                                (top_outer, np.c_[outer, top_outer[:, 2] - .22]))):
        _ribbon_strip(manifest, f"1ROAD_k02_right_walk_{i}", a, b, "walk" if i == 0 else "curb",
                      twist=i == 0)

    # The sides facing the open stream are the edge of the bridge superstructure.
    for i, bridge in enumerate(layout.spec["bridge_decks"]):
        start, end = bridge["span"]
        selected = (s >= start) & (s <= end)
        lo = top_outer[selected].copy()
        lo[:, 2] -= .62
        hi = top_outer[selected].copy()
        hi[:, 2] -= .18
        _ribbon_strip(manifest, f"k02_walk_deck_fascia_{i}", hi, lo, "curb")
        if i == 0:
            v = layout.at(s[selected], layout.width(s[selected], 1) + .56)
            u = layout.at(s[selected], layout.width(s[selected], 1))
            h = surface.edge_z(s[selected], 1)
            _ribbon_strip(manifest, "1ROAD_k02_bridge_left_edge", np.c_[u, h + .035],
                          np.c_[v, h + .042], "curb", twist=True)

    a, b = layout.spec["bridge_decks"][0]["span"]
    for i, start in enumerate(np.arange(a + 1.10, b - .6, 2.6)):
        mark = layout.ribbon(start, start + .65, -4.39, -4.29, step=.27)
        def walk_z(x, y):
            st, o = layout.coordinates(np.column_stack((x, y)))
            return surface.edge_z(st, -1) + layout.walk_step(st) + (o + 3.535) * .013
        _add(manifest, f"LINES_k02_bridge_walk_{i:02d}", mark, walk_z, "white", cell=.5, lift=.004)
    left = layout.samples(29703., 29901., step=.7)
    edge = surface.edge_z(left, 1)
    l0 = layout.width(left, 1)
    # Preserve the drivable road and give the narrow ditch a continuous cover.
    _ribbon_strip(manifest, "1ROAD_k02_left_drain", np.c_[layout.at(left, l0-.03), edge-.012],
                  np.c_[layout.at(left, l0+.54), edge-.045], "curb", twist=True)
    _ribbon_strip(manifest, "k02_left_grate", np.c_[layout.at(left, l0+.09), edge-.015],
                  np.c_[layout.at(left, l0+.29), edge-.027], "gutter", twist=True)
    land = layout.samples(layout.spec["bridge_decks"][1]["span"][1], left[-1], step=.7)
    l0 = layout.width(land, 1)
    edge = surface.edge_z(land, 1)
    _ribbon_strip(manifest, "1GRASS_k02_left_verge", np.c_[layout.at(land, l0+.52), edge-.05],
                  np.c_[layout.at(land, l0+1.67), edge-.045], "gravel", twist=True)


def taper_at_entry(station):
    return np.clip((station - START) / 2.5, .005, 1.)


def bridge_wearing_surface(manifest, name, area, surface):
    """The overlay follows the existing road's triangulation, including its crown."""
    triangles = np.concatenate(surface.road_triangles)
    selected = in_bbox(triangles[:, :, :2], area.bounds)
    clipped = shapely.intersection(shapely.polygons(triangles[selected, :, :2]), area)
    parts = []
    for piece in shapely.get_parts(clipped):
        if piece.geom_type != "Polygon" or piece.area < 1e-8:
            continue
        for triangle in shapely.constrained_delaunay_triangles(piece).geoms:
            p = np.asarray(triangle.exterior.coords)[:3]
            if not shapely.is_ccw(triangle.exterior):
                p = p[::-1]
            parts.append(p)
    xy = np.concatenate(parts)
    vertices = np.c_[xy, surface.road_z(xy) + .0035]
    faces = np.arange(len(vertices)).reshape(-1, 3)
    manifest.add_mesh(GROUP, name, vertices, faces, xy / 8., "k02_deck", cast_shadows=False)


def road_paint(layout, surface, manifest):
    def road(x, y):
        return surface.road_z(np.column_stack((x, y)))

    for i, br in enumerate(layout.spec["bridge_decks"]):
        a, b = br.get("main_span", br["span"])
        area = layout.ribbon(a, b, -3.48, 3.48, step=.5)
        bridge_wearing_surface(manifest, f"k02_bridge_wearing_{i}", area, surface)
        for j, s in enumerate((a, b)):
            seam = layout.ribbon(s-.036, s+.036, -3.49, 3.49)
            _add(manifest, f"k02_bridge_seam_{i}_{j}", seam, road, "walk", cell=1., lift=.0045)
    for i, (a, b, low, high) in enumerate(paint_stations(layout.spec)["green"]):
        _add(manifest, f"LINES_k02_green_{i:02d}", layout.ribbon(a, b, low, high), road,
             "green", cell=1.0, lift=.013)
    centre = layout.spec["junction_centre"]
    half = centre["width_m"] / 2.
    sections = ((centre["start_m"], centre["white_from_m"], 1.25, .48, "orange"),
                (centre["white_from_m"], centre["end_m"], 2.55, 1.40, "white"))
    for a, b, pitch, length, color in sections:
        for i, s in enumerate(np.arange(a, b, pitch)):
            area = layout.ribbon(s, min(b, s+length), -half, half)
            _add(manifest, f"LINES_k02_centre_{color}_{i}", area, road, color, cell=.6, lift=.009)


def build_surfaces(track, layout, manifest, original):
    add_materials(track, manifest)
    before = Surfaces(original, layout)
    edits = modify_course(track, layout, before)
    current = Surfaces(track, layout)
    wall_banks(layout, current, manifest)
    junction_verge(layout, current, manifest)
    walking_surface(layout, current, manifest)
    road_paint(layout, current, manifest)
    inside = layout.yard.intersection(layout.ribbon(29824.5, 29886., -34.5, -4.9))
    inside = inside.difference(layout.houses)
    # The gravel is a wear surface over the finished ground, with no foundation slab.
    _add(manifest, "k02_sawmill_gravel", inside, current.ground_z, "gravel", cell=1.0, lift=.012)
    level, lake, water = gap_water(layout, current)
    if not lake.is_empty:
        _add(manifest, "k02_miyagase_water", lake, lambda x, y: np.full_like(x, level + .02), "water",
             cell=5., uv_scale=4.)
    return before, current, {"patches": edits, "water": water, "yard_m2": float(inside.area),
                             "yard_aerial_fit": layout.aerial_fit}
