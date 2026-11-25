"""蓑毛橋の両岸、仁王門右の上り道。M06 の KN5 地表に合わせて作る。"""
import json
from collections import Counter

import numpy as np
import shapely
from PIL import Image
from scipy.ndimage import uniform_filter
from shapely.geometry import LineString, Point, Polygon

from . import config, geo, kn5, kn5_patch
from .forestmap import ForestMap
from .kominoge_stage import clip_triangles, in_bbox
from .kominoge_t02b_greenery import blade_clumps, ground_texture, leaf_cluster, leaf_picture
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, REFERENCE, WORK
from .minoge_m06_slopes import source_cameras
from .minoge_m06_audit import terrain_kind, read_surfaces


class Stream:
    def __init__(self, layout):
        self.line = LineString(layout.features["water_G202"])
        self.origin = self.line.project(Point(*layout.at(112.23)[0]))

    def xy(self, chain, offset):
        chain = np.atleast_1d(chain) + self.origin
        xy = shapely.get_coordinates(shapely.line_interpolate_point(self.line, chain))
        delta = (shapely.get_coordinates(shapely.line_interpolate_point(self.line, chain + .12))
                 - shapely.get_coordinates(shapely.line_interpolate_point(self.line, chain - .12)))
        normal = delta[:, [1, 0]] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
        return xy + np.broadcast_to(offset, len(xy))[:, None] * normal

    def strip(self, a, b, left, right):
        station = np.linspace(a, b, int(np.ceil((b - a) / .45)) + 1)
        return Polygon(np.r_[self.xy(station, left), self.xy(station, right)[::-1]]).buffer(0)


def _materials(flat, manifest):
    for dest, src in (("m07_bank_masonry", "m02_rough"), ("m07_bank_rock", "m02_bed"),
                      ("m07_nio_paving", "m05_apron"), ("m07_bank_blade", "m04_grass")):
        old = flat.materials.index(src)
        tex = flat.diffuse_textures[old]
        a, b = flat.texture_ranges[tex]
        new = dest + ".dds"
        (manifest.root / new).write_bytes(flat.data[a:b])
        manifest.add_material(dest, texture=new, two_sided=dest.endswith("blade"))
    for name, image, alpha in (("m07_bank_soil", ground_texture("forest"), False),
                               ("m07_bank_leaf", leaf_picture(), True)):
        tex = name + ".dds"
        (manifest.root / tex).write_bytes(kn5.dds_bytes(image, alpha_ref=.33 if alpha else None))
        manifest.add_material(name, texture=tex, alpha=alpha, alpha_ref=.33 if alpha else None,
                              two_sided=alpha)


def _ground(flat, overrides=None):
    triangles = []
    for node in flat.nodes.values():
        if terrain_kind(node.name) not in ("terrain", "parcels"):
            continue
        vertices, faces = node.mesh(flat.data)
        vertices = (overrides or {}).get(node.name, vertices)
        triangles.append(kn5_patch.world_vertices(vertices)[faces])
    return np.concatenate(triangles)


def _paint_surface(manifest, group, triangles, region, name, mat, uv_axis=None):
    """Clip original ground triangles so no inserted corner bridges a change of slope."""
    local = triangles[in_bbox(triangles[:, :, :2], region.bounds)]
    normals = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
    local = local[np.abs(normals[:, 2]) > 1e-8]
    polygons = shapely.polygons(local[:, :, :2])
    inside = shapely.covers(region, polygons)
    data = [local[inside].copy()]
    cut = np.flatnonzero(~inside & shapely.intersects(region, polygons))
    for index, clip in zip(cut, shapely.intersection(polygons[cut], region), strict=True):
        if clip.area < 1e-8:
            continue
        fragments = shapely.get_parts(shapely.constrained_delaunay_triangles(clip))
        if not len(fragments):
            continue
        points = shapely.get_coordinates(fragments).reshape(-1, 4, 2)[:, :3]
        tri = local[index]
        gradient = np.linalg.solve(tri[1:, :2] - tri[0, :2], tri[1:, 2] - tri[0, 2])
        levels = (points - tri[0, :2]) @ gradient + tri[0, 2]
        data.append(np.dstack((points, levels)))
    xyz = np.concatenate(data)
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]
    xyz[cross < 0] = xyz[cross < 0, ::-1]
    # Only the painted upper skin is exported. All lower KN5 ground remains intact.
    xyz[:, :, 2] += .012
    for i, batch in enumerate(np.array_split(xyz, max(1, int(np.ceil(len(xyz) / 13000))))):
        if not len(batch):
            continue
        v = batch.reshape(-1, 3)
        uv = (np.c_[v[:, :2] @ uv_axis, v[:, 2] + .25 * (v[:, :2] @ uv_axis[::-1])]
              if uv_axis is not None else v[:, :2])
        manifest.add_mesh(group, f"{name}_{i:02d}", v, np.arange(len(v)).reshape(-1, 3),
                          uv / (2.5 if uv_axis is not None else 3.0), mat, cast_shadows=False)
    return float(np.sum(abs(cross)) / 2)


def _nio(layout):
    # Points on the right edge of the lane (850×566 reference) at (845,480),
    # (680,427) locate the wall toe. The far end is behind the tree in nio_summer.
    right = np.array([[778.0, -1317.9], [777.32, -1315.08], [776.45, -1312.30],
                      [776.00, -1309.85], [775.72, -1306.35], [775.60, -1304.80]])
    left = np.array([[773.28, -1317.15], [773.76, -1315.13], [774.72, -1313.26],
                     [774.48, -1310.70], [773.78, -1307.45], [773.64, -1304.80]])
    lane = Polygon(np.r_[right, left[::-1]]).difference(layout.gutter_area)
    return lane, LineString(right[1:])


def patch_nio_road(track, layout):
    """Clip the old decorative asphalt strictly inside the photographed driveway."""
    from tempfile import TemporaryDirectory
    stage = track.resolve().parent
    if stage.parent != WORK.resolve() or not stage.name.startswith("build_m07."):
        raise ValueError("仁王門右の旧舗装はM07の試験版でのみ差し替えられます")
    lane, _ = _nio(layout)
    name = "scenery_road_01"
    with TemporaryDirectory(dir=stage) as directory:
        from pathlib import Path
        patched = Path(directory)/MAIN
        with kn5_patch.open_flat(track / MAIN) as road:
            node = road.nodes[name]
            v, f = node.mesh(road.data)
            new_v, new_f, report = clip_triangles(v, f, lane)
            edits = {name: kn5_patch.indices_payload(road, node, new_f, new_v)}
            road.patch(patched, edits)
            kn5_patch.verify_patch(road, patched, edits)
        patched.replace(track / MAIN)
    return report


def _clear(flat, lane, stream):
    """Remove whole procedural trees; never split an approved M01/M03 part."""
    edits, roots = {}, []
    river = stream.strip(-29., -4.1, -7.5, 9.2)
    cleared = lane.buffer(.38).union(river)
    for name, node in flat.nodes.items():
        if not name.startswith("hk_m04_copse_") or not name.endswith("_m04_bark"):
            continue
        vertices, _ = node.mesh(flat.data)
        # M04 uses five quads for the straight trunk, in generation order.
        trunks = kn5_patch.world_vertices(vertices).reshape(-1, 20, 3)
        centers = trunks.mean(axis=1)[:, :2]
        take = shapely.covers(cleared, shapely.points(centers))
        if not take.any():
            continue
        roots.extend(centers[take].tolist())
        for suffix in ("bark", "crown", "crown_back"):
            target = name.removesuffix("bark") + suffix
            leaf = flat.nodes[target]
            v, f = leaf.mesh(flat.data)
            if suffix == "bark":
                ids = np.repeat(take, 20)
            else:
                # Each branch has three crossed quads. First branch elevation
                # is 0.86 of tree height, decreasing for the following branches.
                quads = kn5_patch.world_vertices(v).reshape(-1, 4, 3)
                centers_z = quads.mean(axis=1)[::3, 2]
                bottom = trunks[:, :, 2].min(axis=1) + .012
                top = trunks[:, :, 2].max(axis=1)
                tree_tops = bottom + (top - bottom) * .86 / .73
                starts = []
                branch = 0
                for idx, z in enumerate(tree_tops):
                    if abs(centers_z[branch] - z) > .001:
                        raise ValueError(f"{target}: 木の始点の標高が一致しません")
                    starts.append(branch * 12)
                    if idx + 1 < len(tree_tops):
                        branch = next(j for j in (branch + 3, branch + 5)
                                      if j < len(centers_z) and abs(centers_z[j] - tree_tops[idx + 1]) < .001)
                ids = np.repeat(take, np.diff([*starts, len(v)]))
            keep = ~ids[f[:, 0]]
            edits[target] = kn5_patch.indices_payload(flat, leaf, f[keep])
    # A whole clump is six crossed leaf cards or three grass stems. These
    # are confined to the photographed lane mouth, away from the steps.
    for name in ("hk_m04_screen_m04_crown", "hk_m04_screen_m04_crown_back", "m04_grass", "m04_grass_back"):
        if name not in flat.nodes:
            continue
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        stride = 15 if name.startswith("m04_grass") else 24
        clumps = kn5_patch.world_vertices(v).reshape(-1, stride, 3)
        overlap = shapely.intersects(shapely.convex_hull(shapely.multipoints(clumps[:, :, :2])),
                                     lane.buffer(.10))
        if overlap.any():
            edits[name] = kn5_patch.indices_payload(flat, node, f[~np.repeat(overlap, stride)[f[:, 0]]])
    return edits, roots


def _plants(manifest, group, floor, points, foliage, rng, name):
    if not len(points):
        return
    points = np.asarray(points)
    levels = floor(points)
    finite = np.isfinite(levels)
    points, levels = points[finite], levels[finite]
    if foliage:
        vertices, texcoords = [], []
        for xy, z in zip(points, levels, strict=True):
            width, h = rng.uniform([.45, .38], [.83, .88])
            for v, _, uv in leaf_cluster([*xy, z + h * .46], [width, width * .9, .63 * h], rng, 7):
                vertices.extend(v)
                texcoords.extend(uv)
        for i, start in enumerate(range(0, len(vertices), 48000)):
            v = vertices[start:start + 48000]
            manifest.add_mesh(group, f"{name}_shrubs_{i}", v, np.arange(len(v)).reshape(-1, 4),
                              texcoords[start:start+len(v)], "m07_bank_leaf", cast_shadows=False)
    else:
        for i, start in enumerate(range(0, len(points), 1050)):
            batch = points[start:start+1050]
            for n, v, f, uv, mat, visible in blade_clumps(batch, rng.uniform(.35, .80, len(batch)),
                    lambda x,y: floor(np.c_[x,y]) + .005, rng, "m07_bank_blade",
                    f"{name}_grass_{i}", wide=True, stems=11):
                # The two sides of every stem touch the sampled slope. Keep the
                # original blade bend by carrying its base correction upward.
                stems = v.reshape(-1, 5, 3)
                bases = stems[:, :2]
                base_z = floor(bases[:, :, :2].reshape(-1, 2)).reshape(-1, 2)
                shifts = base_z - .012 - bases[:, :, 2]
                valid = np.isfinite(shifts).all(axis=1)
                stems[:, :, 2] += np.c_[shifts, shifts, shifts.mean(axis=1)]
                vertices = stems[valid].reshape(-1, 3)
                if not len(vertices):
                    continue
                indices = np.arange(len(vertices)).reshape(-1, 5)
                faces = np.vstack([indices[:, part] for part in ([0,1,3],[0,3,2],[2,3,4])])
                manifest.add_mesh(group, n, vertices, faces, uv.reshape(-1,5,2)[valid].reshape(-1,2),
                                  mat, visible, cast_shadows=False)


def _stones(manifest, group, samples, name, rng):
    """Rounded irregular stones, each with a differently oriented face."""
    verts, faces, uv = [], [], []
    for center, lengths, angle in samples:
        n = 7
        theta = np.arange(n) * (2 * np.pi / n) + rng.uniform(-.10, .10, n)
        outline = np.c_[np.cos(theta), np.sin(theta)] * rng.uniform(.89, 1.08, n)[:, None]
        c, s = np.cos(angle), np.sin(angle)
        ring = (outline * lengths[:2]) @ np.array([[c, s], [-s, c]])
        base = len(verts)
        for scale, height in ((.83, -.46), (1., .05), (.65, .66)):
            rr = ring * scale
            verts.extend(np.c_[rr + center[:2], center[2] + lengths[2] * (height + rng.uniform(-.09, .09, n))])
            uv.extend((rr / .7).tolist())
        verts.append([*center[:2], center[2] + lengths[2] * .79])
        uv.append([.5, .5])
        for j in range(n):
            k = (j+1) % n
            for layer in (0, n):
                start = base + layer
                faces.extend([[start+j, start+k, start+k+n], [start+j, start+k+n, start+j+n]])
            faces.append([base+2*n+j, base+2*n+k, base+3*n])
    if verts:
        manifest.add_mesh(group, name, verts, faces, uv, "m07_bank_rock")


def _nio_wall(manifest, group, floor, toe, rng):
    stations = np.linspace(0, toe.length, 34)
    xyz = shapely.get_coordinates(shapely.line_interpolate_point(toe, stations))
    tangent = np.gradient(xyz, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    outside = tangent[:, [1, 0]] * [1, -1]
    base = floor(xyz)
    height = np.interp(stations, [0., 2., 4.1, 6., toe.length], [.31, .68, 1.03, 1.23, .56])
    topxy = xyz + outside * .50
    crest = np.c_[topxy, base + height]
    inner = np.c_[xyz - .015 * outside, base - .025]
    # Return the built-up side to the intact garden ground; no standing wall
    # with an open back is left between the path and the orchard.
    backxy = topxy + outside * 1.05
    back = np.c_[backxy, floor(backxy) - .035]
    n = len(xyz)
    idx = np.arange(n - 1)
    faces = np.c_[idx, idx+n, idx+n+1, idx+1]
    v = np.r_[inner, crest]
    manifest.add_mesh(group, "m07_nio_stone_wall", v, faces,
                      np.c_[np.tile(stations / 2.5, 2), v[:, 2] / 1.8], "m07_bank_masonry")
    v = np.r_[crest, back]
    manifest.add_mesh(group, "m07_nio_stone_bank_top", v, faces,
                      v[:, :2] / 3, "m07_bank_soil")
    samples = []
    for level in range(4):
        for chain in np.arange(.12 + .24 * (level % 2), toe.length, .47):
            i = int(np.abs(stations-chain).argmin())
            z = .13 + .27 * level
            if z > height[i] - .02:
                continue
            xy = xyz[i] + outside[i] * ((z/height[i])*.49 - .05)
            sizes = rng.uniform([.22, .13, .22], [.33, .21, .32])
            samples.append((np.r_[xy, base[i]+z], sizes, np.arctan2(*tangent[i, ::-1])))
    _stones(manifest, group, samples, "m07_nio_rough_stones", rng)
    _plants(manifest, group, floor, backxy[2:-1:2] + outside[2:-1:2] * .20, True, rng, "m07_nio_verge")
    return {"visible_wall_length_m": float(toe.length), "wall_height_m": [float(height.min()), float(height.max())],
            "projecting_stones": len(samples)}


def _stream_banks(manifest, group, layout, stream, triangles, floor, rng):
    rows = []
    for tag, a, b, sign, extent in (("up_left", -28.0, -4.3, -1, 9.0),
                                    ("up_right", -28.0, -4.3, 1, 8.2),
                                    ("down_right", 4.2, 29., -1, 10.1),
                                    ("down_left", 4.2, 29., 1, 9.3)):
        # bridge_w: tall stone face below the house with the red shutters.
        # bridge_e: stones at the waterline, tall reeds left and vines right.
        masonry_to = 8.8 if tag == "down_right" else (3.45 if tag == "up_right" else 2.60)
        bank = stream.strip(a, b, sign * 1.57, sign * extent).difference(layout.gutter_area)
        stone = stream.strip(a, b, sign * 1.57, sign * masonry_to).intersection(bank)
        soil = bank.difference(stone)
        # Do not cover an M06 flat building lot, paved court, or the bed itself.
        used = _paint_surface(manifest, group, triangles, stone, f"m07_stream_{tag}_stones", "m07_bank_masonry",
                              np.array([.44, .898]))
        green = _paint_surface(manifest, group, triangles, soil, f"m07_stream_{tag}_soil", "m07_bank_soil")
        s, d = np.meshgrid(np.arange(a+.20,b,.46), np.arange(1.86,extent,.45))
        stations = s.ravel() + rng.uniform(-.17, .17, s.size)
        offsets = d.ravel() + rng.uniform(-.17, .17, s.size)
        xy = stream.xy(stations, sign * offsets)
        sample = shapely.covers(bank, shapely.points(xy)) & np.isfinite(floor(xy))
        # Leave the tall bank face visible. Vines trail over sections of its lip.
        meadow = (tag == "up_left") | ((np.sin(stations * .67 + offsets * .90) > .55) & (tag != "down_right"))
        planted = sample & (offsets > masonry_to - (.35 if tag=="down_right" else .65))
        # All leaf-card corners must remain river-side of the bridge and
        # gutter. Root clearance also leaves both concrete end posts readable.
        planted &= shapely.distance(layout.gutter_area, shapely.points(xy)) > 1.85
        bushes = planted & ~meadow & (rng.random(len(xy)) < .64)
        grasses = planted & (meadow | (rng.random(len(xy)) < .18))
        _plants(manifest, group, floor, xy[bushes], True, rng, f"m07_stream_{tag}")
        _plants(manifest, group, floor, xy[grasses], False, rng, f"m07_stream_{tag}")
        if tag=="up_left":
            _sedge(manifest,group,floor,xy[grasses],rng)
        projecting = sample & (offsets < masonry_to - .20) & (rng.random(len(xy)) < (.23 if tag == "down_right" else .32))
        samples = []
        for point, z in zip(xy[projecting], floor(xy[projecting]), strict=True):
            samples.append((np.r_[point,z+.02], rng.uniform([.18,.13,.23],[.35,.26,.36]), rng.uniform(0., np.pi)))
        _stones(manifest, group, samples, f"m07_stream_{tag}_relief", rng)
        rows.append({"bank":tag,"masonry_m2":used,"planted_soil_m2":green,
                     "shrubs":int(bushes.sum()),"grass_clumps":int(grasses.sum()),"projecting_stones":len(samples)})
    return rows


def banks_edits(flat, layout, manifest, group, *, visibility_file=None, track=None):
    """Add surfaces to manifest and return index-payload edits against the M06 MODEL."""
    _materials(flat, manifest)
    stream = Stream(layout)
    # All M06 parcel triangles are used for exact pavement clipping. Restrict bank
    # cladding to original open soil, keeping flat house and facility lots intact.
    seam_edits, overrides, seam = _river_join(flat, manifest, group)
    terrain = _ground(flat, overrides)
    floor = Height(terrain)
    lane, toe = _nio(layout)
    edits, trees = _clear(flat, lane, stream)
    edits.update(seam_edits)
    rng = np.random.default_rng(70704)
    _paint_surface(manifest, group, terrain, lane, "1ROAD_m07_nio_lane", "m07_nio_paving")
    area = float(lane.area)
    wall = _nio_wall(manifest, group, floor, toe, rng)
    bank_ground = []
    for node in flat.nodes.values():
        if node.name.startswith(("1GRASS_m06_parcels", "1GRASS_m02_verge")):
            v, f = node.mesh(flat.data)
            bank_ground.append(kn5_patch.world_vertices(overrides.get(node.name,v))[f])
    banks = _stream_banks(manifest, group, layout, stream, np.concatenate(bank_ground), floor, rng)
    roadsides = (_roadside_cover(manifest, group, flat, layout, lane, stream, visibility_file, track, rng)
                 if visibility_file is not None else {})
    cobbles = _foreground_stones(flat, manifest, group, stream, floor, rng)
    wood = _woodland(manifest, group, layout, track, rng) if track is not None else {}
    return edits, {"m06_terrain_join":seam, "upstream_cobbles":cobbles,
                   "woodland":wood, "roadsides": roadsides, "removed_procedural_tree_xy":trees, "nio_lane_paved_m2":area,
                   "nio_lane_plan":shapely.geometry.mapping(lane), "nio":wall, "banks":banks,
                   "photos":["facilities/sv/bridge_e.png", "facilities/sv/bridge_w.png",
                             "facilities/sv/nio_summer.png", "facilities/sv/nio_summer_e.png"],
                   "estimated":"護岸の張り出し・高さと舗装幅、葉で隠れる上り道奥の線形は写真とM06の地形から推定"}


def _survey_cameras(layout):
    cameras = source_cameras()
    included = {p.stem for p, *_ in cameras}
    # The additional same-panorama side views measure the ground off the side
    # of the road. Leave out remote shots whose eye elevation is unavailable.
    shots = json.loads((REFERENCE / "around/work/m03_shots.json").read_text())
    for row in shots:
        if row["id"] in included:
            continue
        xy = np.asarray(geo.to_local(row["lat"], row["lon"]))
        if abs(layout.coordinates(xy)[1][0]) > 3.8:
            continue
        yaw, pitch = np.deg2rad([row["heading"], row["pitch_up_deg"]])
        aim = np.array([np.sin(yaw)*np.cos(pitch), np.cos(yaw)*np.cos(pitch), np.sin(pitch)])
        fov = np.rad2deg(2*np.arctan(np.tan(np.deg2rad(row["vertical_fov_deg"] / 2)) * 1.5))
        cameras.append((REFERENCE / "around/sv" / row["file"], np.r_[xy, layout.z(xy)[0]+2.1], aim, fov))
    return cameras


def _photographed_foliage(layout, xyz, eyes):
    """Use the actual pixels of the projected ground in the nearest available view.

    The separate GSI check rejects houses masked by foliage in the street
    photograph. Photos are only used for position and identification.
    """
    green = np.zeros(len(xyz), dtype=bool)
    score = np.full(len(xyz), np.inf)
    sources = np.full(len(xyz), "", dtype=object)
    for path, origin, aim, fov in _survey_cameras(layout):
        q = xyz - origin
        baseline = np.linalg.norm(origin - eyes, axis=1)
        dist = np.linalg.norm(q, axis=1)
        right = np.cross(aim, [0,0,1])
        right /= np.linalg.norm(right)
        up = np.cross(right, aim)
        forward = q @ aim
        half = np.tan(np.deg2rad(fov / 2))
        x = .5 + (q @ right) / (2*forward*half)
        y = .5 - 1.5 * (q @ up) / (2*forward*half)
        # Exclude the Maps panels, attribution and the sky near the viewport rim.
        valid = ((forward>0) & (x>.065) & (x<.94) & (y>.15) & (y<.91)
                 & ~((x<.33) & (y<.26)) & ~((x<.20) & (y>.78))
                 & (baseline<8.) & (baseline / np.maximum(dist,.1)<.21))
        ids = np.flatnonzero(valid)
        cost = baseline[ids] + 5*(abs(x[ids]-.5) + abs(y[ids]-.5))
        better = cost < score[ids]
        ids, cost = ids[better], cost[better]
        if not len(ids):
            continue
        with Image.open(path) as pic:
            rgb = np.asarray(pic.convert("RGB").resize((375,250)),dtype=float)
        r,g,b = rgb.transpose(2,0,1)
        patch = uniform_filter(((g>r*1.015) & (g>b*1.11) & (g>28)).astype(float),5)
        green[ids] = patch[(y[ids]*250).astype(int),(x[ids]*375).astype(int)] > .54
        score[ids] = cost
        sources[ids] = str(path.relative_to(REFERENCE))
    with Image.open(WORK / "build_m06.finish/m06_top_compare.jpg") as im:
        r,g,b = np.asarray(im.crop((0,53,1562,1615)).convert("RGB"),dtype=float).transpose(2,0,1)
    leafy = uniform_filter(((g>r*1.015) & (g>b*1.01) & (g>20)).astype(float),11)
    xy = np.rint((xyz[:,:2] - layout.at([95])[0])*[1562/400,-1562/400]+781).astype(int)
    in_aerial = ((xy>=0) & (xy<1562)).all(axis=1)
    green &= in_aerial
    ids = np.flatnonzero(green)
    green[ids] &= leafy[xy[ids,1],xy[ids,0]] > .30
    return green, sources


def _roadside_cover(manifest, group, flat, layout, lane, stream, visibility_file, track, rng):
    before = json.loads(visibility_file.read_text())
    rows = before["visible"]
    samples = np.array([r[1:] for r in rows])
    source_nodes = np.array([r[0] for r in rows])
    xyz = samples[:,:3]
    eyes = np.array(before["eye_xyz_m"])[samples[:,3].astype(int)]
    green, photos = _photographed_foliage(layout, xyz, eyes)
    # The banks have independent before/after photo matches. Keep the photographed
    # lane, terminal and channel open, and leave newly regraded house yards alone.
    keepout = lane.buffer(1.75).union(stream.strip(-29.1,30.,-10.,10.)).union(layout.gutter_area.buffer(1.85))
    keepout = keepout.union(layout.yard.buffer(.42))
    allowed = layout.scope.buffer(-1.20).difference(keepout)
    green &= shapely.covers(allowed, shapely.points(xyz[:,:2]))
    candidates = np.flatnonzero(green)
    fall, accepted = [], []
    used_photos = Counter()
    used_area = 0.
    with kn5_patch.open_flat(track / MAIN) as main:
        for source in np.unique(source_nodes[candidates]):
            data = flat if source in flat.nodes else main
            if source not in data.nodes:
                continue
            node = data.nodes[source]
            v, f = node.mesh(data.data)
            tri = kn5_patch.world_vertices(v)[f]
            tri = tri[in_bbox(tri[:,:,:2],layout.scope.bounds)]
            if not len(tri):
                continue
            ids = candidates[source_nodes[candidates] == source]
            floor = Height(tri)
            unchanged = abs(floor(xyz[ids,:2]) - xyz[ids,2]) < .045
            ids = ids[unchanged]
            if not len(ids):
                continue
            # Avoid planting many identical clumps on tiny adjacent triangles.
            _, first = np.unique(np.rint(xyz[ids,:2]/.58).astype(int), axis=0, return_index=True)
            roots = xyz[ids[first],:2]
            fall.extend(tri[in_bbox(tri[:,:,:2],(*roots.min(0)-1.,*roots.max(0)+1.))])
            accepted.extend(ids)
            used_photos.update(photos[ids].tolist())
            used_area += float(samples[ids,4].sum())
    if not fall or not used_photos:
        return {"photo_matched_before_area_m2":0., "sources":{}}
    floor = Height(np.array(fall))
    ids = np.asarray(accepted)
    ids = ids[abs(floor(xyz[ids,:2])-xyz[ids,2]) < .045]
    _, first = np.unique(np.rint(xyz[ids,:2]/.58).astype(int), axis=0, return_index=True)
    roots = xyz[ids[first],:2]
    near = roots[np.abs(layout.coordinates(roots)[1])<32]
    far = roots[np.abs(layout.coordinates(roots)[1])>=32]
    _plants(manifest, group, floor, near, True, rng, "m07_roadside")
    _plants(manifest, group, floor, near[::3], False, rng, "m07_roadside")
    _plants(manifest, group, floor, far, True, rng, "m07_woodland")
    return {"photo_matched_before_area_m2":used_area, "shrubs":len(roots), "grass_clumps":len(near[::3]),
            "sources":dict(sorted(used_photos.items())), "survey":"道から見通せたM06急面の投影位置の地上写真と空中写真で植生を照合。作り込み範囲内の同じ地面の上に残る点にだけ配置"}


def _river_join(flat, manifest, group):
    """Close the M06-to-M02 seam exposed by lifting the occluding crown."""
    line = LineString([(816.16492,-1325.05798),(816.62836,-1324.30518),(817.09210,-1323.55286)])
    local = []
    for n in flat.nodes.values():
        if not n.name.startswith("1GRASS_m02_verge"):
            continue
        v,f = n.mesh(flat.data)
        t = kn5_patch.world_vertices(v)[f]
        t = t[in_bbox(t[:,:,:2],line.buffer(.12).bounds)]
        if len(t):
            local.extend(t)
    inner = Height(np.asarray(local))
    edits, overrides, shifts = {}, {}, []
    for name in ("1GRASS_m06_parcels_00", "1GRASS_m06_parcels_01"):
        node = flat.nodes[name]
        v,f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        ids = np.flatnonzero(np.linalg.norm(xyz[:,:2] - [816.628,-1324.305],axis=1) < .006)
        if not len(ids):
            continue
        # Sample a millimetre towards the stream to avoid rounding a seam
        # vertex into the other parcel when reading float32 KN5 coordinates.
        z = inner(xyz[ids,:2] + [-.001,.0006])
        if not np.isfinite(z).all():
            raise ValueError("蓑毛橋東の整地境界で既存の川岸標高が読めません")
        updated = v.copy()
        updated[ids,1] = z
        affected = np.unique(f[np.isin(f,ids).any(axis=1)])
        normals = kn5._normals(updated[:,:3],f)
        updated[affected,3:6] = normals[affected]
        shifts.extend((xyz[ids,2]-z).tolist())
        edits[name] = kn5_patch.indices_payload(flat,node,f,updated)
        overrides[name] = updated
    if len(shifts)!=1 or not .84 < shifts[0] < .92:
        raise ValueError(f"蓑毛橋東の継ぎ目がM06の測定位置と異なります: {shifts}")
    # M02 has many fine segments here, M06 only two. Close the remaining
    # centimetre-scale interpolation difference with the same bank material.
    points = shapely.get_coordinates(line.segmentize(.035))
    norm = np.array([-.852,.524])
    z0 = inner(points+.002*norm)
    outer = []
    for name in ("1GRASS_m06_parcels_00", "1GRASS_m06_parcels_01"):
        n=flat.nodes[name];v,f=n.mesh(flat.data)
        t=kn5_patch.world_vertices(overrides.get(name,v))[f]
        outer.extend(t[in_bbox(t[:,:,:2],line.buffer(.12).bounds)])
    z1 = Height(np.asarray(outer))(points-.002*norm)
    ok = np.isfinite(z0)&np.isfinite(z1)
    ids = np.flatnonzero(ok[:-1]&ok[1:])
    if len(ids):
        v=np.r_[np.c_[points+.002*norm,np.nan_to_num(z0)-.0003],np.c_[points-.002*norm,np.nan_to_num(z1)-.0003]]
        f=np.c_[ids,ids+len(points),ids+len(points)+1,ids+1]
        # A neighbour can be higher on either side where the grades cross.
        faces=np.r_[f,f[:,::-1]]
        manifest.add_mesh(group,"m07_stream_up_right_ground_join",v,faces,v[:,:2]/2.5,
                          "m07_bank_masonry",cast_shadows=False)
    return edits, overrides, {"single_vertex_drop_m":shifts[0],"join_length_m":line.length,
                              "fine_edge_max_delta_m":float(np.max(abs(z1[ok]-z0[ok])))}


def _foreground_stones(flat, manifest, group, stream, ground, rng):
    n=flat.nodes["m02_water_00"];v,f=n.mesh(flat.data)
    water=Height(kn5_patch.world_vertices(v)[f])
    # bridge_e: from near to far, chosen stone, lateral position across
    # the existing narrow flow and photographed proportions of the stone.
    survey = [(-13.5,-.67,.44,.36,.40),(-13.8,.82,.36,.28,.38),
              (-14.4,-.36,.45,.35,.64),(-14.8,-.94,.30,.23,.30),
              (-14.9,.63,.27,.23,.33),(-15.3,-.58,.36,.28,.34),
              (-15.5,.96,.31,.26,.30),(-15.7,-.94,.31,.24,.30),
              (-17.4,.57,.31,.23,.27),(-17.6,.80,.35,.28,.28),
              (-17.9,.31,.26,.21,.25),(-18.2,.70,.24,.19,.22),
              (-18.4,-.14,.24,.17,.22),(-19.6,.47,.26,.18,.24),
              (-21.7,.34,.29,.24,.30),(-23.1,.11,.33,.26,.33),
              (-24.9,-.15,.23,.18,.23),(-26.0,.04,.22,.16,.21)]
    samples=[]
    for chain,side,rx,ry,height in survey:
        xy=stream.xy(chain,side)[0]
        z0=ground(xy)[0]
        zw=water(xy)[0]
        if not np.isfinite([z0,zw]).all():
            continue
        center=np.r_[xy,max(z0,zw-.10)]
        samples.append((center, np.array([rx,ry,height]), rng.uniform(0.,np.pi)))
    _stones(manifest,group,samples,"m07_stream_up_front_boulders",rng)
    return {"count":len(samples),"source":"facilities/sv/bridge_e.png",
            "extent_station_from_bridge_m":[-26.,-13.5],
            "method":"上流向き写真の大石・石群を川幅に対する比で、同じ水面の上流側に配置。石の寸法・水面上の高さは推定。"}


def _woodland(manifest, group, layout, track, rng):
    """Tree-crown boundaries traced on the aerial; project only the standing woods.

    North views p150_right, fit01_3, p110_right (and p150_left across the
    road); downstream views bridge_w / p025_left. The photographed house,
    individual sheds, gravel parking and paths stay outside these outlines.
    """
    zones = [
        [(662,-1285),(671,-1291),(681,-1289),(689,-1291),(697,-1284),(694,-1274),
         (695,-1257),(691,-1250),(690,-1244),(681,-1244),(670,-1247),(664,-1245)],
        [(733,-1294),(744,-1299),(754,-1299),(754,-1289),(750,-1281),(752,-1274),
         (745,-1269),(742,-1260),(748,-1257),(745,-1248),(739,-1244),(726,-1243),
         (723,-1249),(726,-1264),(731,-1267),(729,-1278)],
        [(686,-1305),(694,-1302),(702,-1304),(708,-1303),(709,-1310),(705,-1318),
         (700,-1321),(690,-1320),(688,-1313)],
        [(769,-1368),(776,-1352),(777,-1346),(784,-1346),(788,-1353),(785,-1360),
         (780,-1369),(773,-1376)],
        [(788,-1368),(794,-1357),(796,-1355),(799,-1355),(799,-1361),(794,-1371)]]
    base=WORK/"build_m06.finish"
    original=json.loads((base/"verification_m06.json").read_text())
    roots=list(np.asarray(original["vegetation"]["tree_roots"])[:,:2])
    footprints=[]
    # Keep the entire projected footprints clear, also catching overhanging
    # eaves and small garden structures not classified in the woodland map.
    for row in original["placement"].values():
        low,high=np.asarray(row["final_bounds_m"])
        if high[2]-low[2]>.35:
            footprints.append(shapely.box(*low[:2],*high[:2]))
    exclusion=shapely.union_all(footprints).buffer(1.8).union(layout.gutter_area.buffer(1.6))
    survey=ForestMap.load(config.DATA_PROCESSED/"forest_map.npz")
    surfaces,_=read_surfaces(track,layout)
    floor=Height(np.concatenate([v for k,v in surfaces.items() if k!="photo_wall"]))
    woods = [Polygon(z).intersection(layout.scope).difference(exclusion) for z in zones]
    canopy, trunks, greens = [], [], []
    for area in woods:
        if area.is_empty:
            continue
        xmin,ymin,xmax,ymax=area.bounds
        for y in np.arange(ymin+1,ymax,3.4):
            for x in np.arange(xmin+1,xmax,3.4):
                pt=np.array([x,y])+rng.uniform(-.73,.73,2)
                size=rng.uniform(1.7,2.65)
                if not area.covers(Point(*pt).buffer(size+.32)) or survey.at(pt[None])[0] not in (1,2,4):
                    continue
                if np.linalg.norm(np.asarray(roots)-pt,axis=1).min()<2.85:
                    continue
                z=floor(pt)[0]
                if not np.isfinite(z):
                    continue
                roots.append(pt)
                ht=rng.uniform(4.7,7.7)
                trunks.append((np.r_[pt,z-.028],np.r_[pt,z+ht*.70],rng.uniform(.09,.16)))
                # Convex crown lobes close the irregular foliage silhouette.
                # The quiet interior colour is bounded by textured sprays.
                for j in range(4):
                    ang = j*2.4 + rng.uniform(-.22,.22)
                    shift = size*(.0 if j==0 else .39)*np.array([np.cos(ang),np.sin(ang)])
                    center=np.r_[pt+shift, z+ht*(.80-.087*j)]
                    radius=size*(.70 if j==0 else .68)*rng.uniform(.84,1.03)
                    canopy.append((center,radius,ht*.28))
                    greens.extend(leaf_cluster(center,[radius*.98,radius*.98,ht*.22],rng,7))
    if not trunks:
        return {"trees":0}
    # Self-authored, small-scale layered leaf pattern with dark branch gaps.
    leaf = leaf_picture(tree=True)
    core = Image.new("RGBA",leaf.size,(46,72,39,255))
    core.alpha_composite(leaf)
    name="m07_woodland_canopy"
    (manifest.root/(name+".dds")).write_bytes(kn5.dds_bytes(core.convert("RGB")))
    manifest.add_material(name,texture=name+".dds")
    vertices, faces, uv = [], [], []
    for center,rx,rz in canopy:
        n=9
        step=len(vertices)
        angles=np.arange(n)*2*np.pi/n+rng.uniform(0,np.pi)
        radii=rng.uniform(.87,1.0,n)
        for z,scale in ((-.93,.26),(-.66,.77),(-.12,1.),(.47,.88),(.83,.52),(.97,.16)):
            offsets=np.c_[np.cos(angles),np.sin(angles)]*(scale*rx*radii[:,None])
            vertices.extend(center+np.c_[offsets,rz*(z+rng.uniform(-.05,.05,n))])
            uv.extend(np.c_[np.arange(n)/n*2.,np.full(n,z)])
        for layer in range(5):
            for j in range(n):
                a=step+layer*n+j;b=step+layer*n+(j+1)%n
                faces.append([a,b,b+n,a+n])
        # Ragged cap with tapered sides, hidden below by angular leaf sprays.
        for j in range(1,n-1):
            faces.append([step,step+j+1,step+j,step])
            faces.append([step+5*n,step+5*n+j,step+5*n+j+1,step+5*n])
    manifest.add_mesh(group,"m07_woodland_crowns",vertices,faces,uv,name)
    from .house_kit import Parts
    wood=Parts()
    for a,b,r in trunks:
        wood.cyl("m04_bark",a,b,r,seg=5)
    for n,v,f,uv,mat,visible in wood.items("m07_woodland",""):
        manifest.add_mesh(group,n,v,f,uv,mat,visible)
    vertices=np.concatenate([v for v,_,_ in greens]);uv=np.concatenate([u for _,_,u in greens])
    manifest.add_mesh(group,"m07_woodland_twigs",vertices,np.arange(len(vertices)).reshape(-1,4),uv,
                      "m07_bank_leaf",cast_shadows=False)
    return {"trees":len(trunks),"outlines_enu_m":zones,
            "source_photos":["around/sv/p150_right.png","around/sv/fit01_3.png","around/sv/p110_right.png",
                             "around/sv/p150_left.png","facilities/sv/bridge_w.png","around/sv/p025_left.png"]}


def _sedge(manifest,group,floor,points,rng):
    """Thick riverside tussocks below the projecting long blade tips in bridge_e."""
    from PIL import ImageDraw
    texture=Image.new("RGBA",(256,256),(0,0,0,0))
    pen=ImageDraw.Draw(texture)
    for _ in range(560):
        x=rng.uniform(17,239)
        spread=(x-128)*.38
        top=rng.uniform(11,105)+abs(x-128)*.42
        dx=spread+rng.uniform(-31,31)
        shade=rng.uniform(.72,1.26)
        color=tuple((np.array([74,109,45])*shade).astype(int))+(255,)
        width=rng.uniform(2.,5.9)
        pen.polygon([(x-width,255),(x-1+.35*dx,top+48),(x+dx,top),(x+2+.35*dx,top+57),
                     (x+width,255)],fill=color)
    tex="m07_stream_sedge.dds"
    (manifest.root/tex).write_bytes(kn5.dds_bytes(texture,alpha_ref=.36))
    manifest.add_material("m07_stream_sedge",texture=tex,alpha=True,two_sided=True,alpha_ref=.36)
    vertices,uvs=[],[]
    for point in points:
        angle=rng.uniform(0,np.pi)
        radius=rng.uniform(.32,.54)
        height=rng.uniform(.45,.75)
        for a in angle+np.arange(3)*np.pi/3:
            across=radius*np.array([np.cos(a),np.sin(a)])
            ends=np.array([point-across,point+across])
            base=floor(ends)
            if not np.isfinite(base).all():
                continue
            low=np.c_[ends,base-.013]
            atop=low+np.r_[.12*across[::-1],height]
            vertices.extend([low[0],low[1],atop[1],atop[0]])
            uvs.extend([[0,0],[1,0],[1,1],[0,1]])
    if vertices:
        manifest.add_mesh(group,"m07_stream_up_left_sedges",vertices,np.arange(len(vertices)).reshape(-1,4),
                          uvs,"m07_stream_sedge",cast_shadows=False)
