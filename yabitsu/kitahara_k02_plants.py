"""北原の樹林と下草を地表に沿って入れ替え、二つの橋から湖への眺めを空ける。"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import shapely
from shapely.geometry import LineString, Polygon

from . import config, geo, kn5, kn5_patch
from .forest_light import CATALOG, keep_other_lines, load_assets, read_tile
from .kominoge_stage import circle_hits, patch
from .minoge_m10_forest import UV, _materials

DATA = config.DATA_MANUAL / "kitahara_k02_plants.json"
TILE = re.compile(rb"^tree: ([^;]+)\.zip;")
START = 29443.
FULL = 29503.
END = 29912.89395144682
GROUP = "kitahara_k02"
LEAF = "k02_broadleaf"
BRIGHT = "k02_broadleaf_sun"
NEEDLES = "k02_sugi_branch"
BARK = "k02_bark"
SPRIG = "m10_ref_forest_sprig"
GRASS = "m10_ref_forest_grass"


def _ramp(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def forest_probability(station, lateral):
    fade_in = _ramp((station - START) / (FULL - START))
    far_limit = np.where(lateral > 0., 42., 57.)
    fade_far = _ramp((far_limit - np.abs(lateral)) / 16.)
    return fade_in * fade_far * (station <= END)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lake_windows():
    return tuple(Polygon(row["xy_m"]) for row in _read(DATA)["lake_windows"])


def _wall_lines():
    objects = _read(config.DATA_MANUAL / "s5_kitahara.json")["objects"]
    walls = [item for item in objects if item["kind"] == "retaining_wall" and item["height_m"] > 0]
    return tuple(LineString(np.column_stack(geo.to_local(*np.asarray(wall["points"]).T))) for wall in walls)


def _random_by_xy(xy):
    # Same spot gets the same decision, across both stock variants and both faces.
    cell = np.rint(xy * 11.).astype(np.int64)
    return ((cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663) & 0xFFFFFF) / float(0x1000000)


def stock_trees(vertices, faces, models, kind):
    """Decode model-sized records exactly as forest_light.geometry wrote them."""
    index, trees = 0, []
    xyz = kn5_patch.world_vertices(vertices)
    catalog = defaultdict(list)
    for name, model in models.items():
        if name.startswith(kind + "_"):
            catalog[model.uvs[:4].tobytes()].append((name, model))
    owners = np.empty(len(vertices), dtype=np.int32)
    names = []
    while index < len(vertices):
        stem = vertices[index:index + 4, 6:8].tobytes()
        match = next(((name, model) for name, model in catalog[stem]
                      if np.array_equal(vertices[index:index + len(model.verts), 6:8], model.uvs)), None)
        if match is None:
            raise ValueError(f"北原の元の木の絵の座標が既存モデルと異なります（頂点 {index}）")
        name, model = match
        stop = index + len(model.verts)
        block = xyz[index:stop]
        floor = np.isclose(block[:, 2], block[:, 2].min(), rtol=0., atol=.004)
        ring = block[floor]
        trees.append((ring.min(axis=0) + ring.max(axis=0)) * .5)
        names.append(name.rsplit("_", 1)[0] if name[-2:] in ("_a", "_b") else name)
        owners[index:stop] = len(names) - 1
        index = stop
    if not (owners[faces] == owners[faces[:, :1]]).all():
        raise ValueError("北原の元の木をまたぐ三角形があります")
    return np.asarray(trees), owners[faces[:, 0]], names


def _inside_triangles(scope, xy):
    triangles = shapely.polygons(xy)
    vertical = shapely.area(triangles) < 1e-9
    in_scope = np.zeros(len(xy), dtype=bool)
    in_scope[~vertical] = shapely.covers(scope, triangles[~vertical])
    in_scope[vertical] = shapely.covers(scope, shapely.linestrings(xy[vertical][:, [0, 1, 2, 0]]))
    return in_scope


def _prune_grouped(flat, node, xyz, faces, scope, owners, selected):
    wanted = selected[owners]
    candidate = np.flatnonzero(wanted)
    contained = _inside_triangles(scope, xyz[faces[candidate], :2])
    groups_at_boundary = np.unique(owners[candidate][~contained])
    selected[groups_at_boundary] = False
    drop = selected[owners]
    kept = faces[~drop]
    payload = kn5_patch.indices_payload(flat, node, kept) if drop.any() else None
    return payload, {"removed": int(drop.sum()), "retained": len(kept),
                     "scope_boundary_faces_retained": int(np.count_nonzero(wanted & ~drop)),
                     "boundary_trees_retained": len(groups_at_boundary)}


def prune_legacy(flat, node, scope, choose):
    vertices, faces = node.mesh(flat.data)
    xyz = kn5_patch.world_vertices(vertices)
    parts = xyz.reshape(-1, 8, 3)
    roots = parts[:, [0, 1, 4, 5], :].mean(axis=1)
    owners = faces[:, 0] // 8
    return _prune_grouped(flat, node, xyz, faces, scope, owners, choose(roots))


def _strip_track(track, layout, scope, windows, yard, junction):
    def choose(roots):
        points = shapely.points(roots[:, :2])
        allowed = shapely.covers(scope, points)
        s, d = layout.coordinates(roots[:, :2])
        weight = forest_probability(s, d)
        opening = shapely.covers(windows, points)
        leaf_wall = shapely.covers(junction, points)
        yard_open = shapely.covers(yard, points)
        return allowed & ((_random_by_xy(roots[:, :2]) < weight) | opening | leaf_wall | yard_open)

    models, _ = load_assets(CATALOG)

    def edits_for(flat, legacy):
        edits, report = {}, {}
        for name, node in flat.nodes.items():
            prefix = "TREES_s1_" if legacy else "treelight_"
            if not name.startswith(prefix) or not circle_hits(node.sphere, scope.bounds):
                continue
            if legacy:
                payload, stats = prune_legacy(flat, node, scope, choose)
                if payload is not None:
                    edits[name], report[name] = payload, stats
                continue
            vertices, faces = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(vertices)
            roots, owners, names = stock_trees(vertices, faces, models, name.split("_")[1])
            remove = choose(roots)
            payload, stats = _prune_grouped(flat, node, xyz, faces, scope, owners, remove)
            if payload is not None:
                edits[name] = payload
                stats["models_removed"] = dict(Counter(name for name, yes in zip(names, remove) if yes))
                report[name] = stats
        return edits, {"nodes": report}

    track = Path(track)
    result = {}
    with TemporaryDirectory(dir=track.parent, prefix="k02_plant_patch_") as tmp:
        for filename, legacy in (("yabitsu_trees_light.kn5", False), ("yabitsu_s5.kn5", True)):
            target = track / filename
            staged = Path(tmp) / filename
            result[filename] = patch(target, staged, lambda flat: edits_for(flat, legacy))
            if staged.exists():
                staged.replace(target)
    x0, y0, x1, y1 = np.floor(np.asarray(scope.bounds) / 1000).astype(int)
    csp = {}
    for i in range(x0, x1 + 1):
        for j in range(y0, y1 + 1):
            relative = Path("extension/trees") / f"forest_{i}_{j}.txt"
            target = track / relative
            lines, indices, names, values = read_tile(target, TILE)
            positions = values[:, [0, 2, 1]] * [1., -1., 1.]
            drop = choose(positions)
            if drop.any():
                target.write_bytes(keep_other_lines(lines, indices[drop]))
                csp[str(relative)] = dict(Counter(n.decode() for n, yes in zip(names, drop) if yes))
    return result, csp


def _foliage_materials(manifest):
    _materials(manifest)
    source = config.PROJECT_ROOT / "assets/landmarks/minoge_around/textures"
    for name, filename, lift in (
        (LEAF, "m03_crown.png", (1.06, 1.13, 1.03)),
        (BRIGHT, "m03_broadleaf.png", (1.24, 1.23, 1.04)),
        (NEEDLES, "m03_needles.png", (1.06, 1.14, .98)),
    ):
        with Image.open(source / filename) as image:
            rgba = np.array(image.convert("RGBA"))
        rgba[:, :, :3] = np.clip(rgba[:, :, :3] * lift, 0, 255)
        texture = name + ".dds"
        (manifest.root / texture).write_bytes(kn5.dds_bytes(Image.fromarray(rgba), alpha_ref=.29))
        manifest.add_material(name, texture=texture, alpha=True, two_sided=True, alpha_ref=.29)
    manifest.add_material(BARK, color=(.26, .23, .15))


def _card(xyz, yaw, width, height, tilt=0.):
    side = .5 * width * np.array([np.cos(yaw), np.sin(yaw), 0.])
    up = height * np.array([-tilt*np.sin(yaw), tilt*np.cos(yaw), 1.])
    return np.array([xyz-side, xyz+side, xyz+side+up, xyz-side+up])


def _stem(rng, foot, top, radius, ground, *, primary=False):
    theta = rng.uniform(0, np.pi) + np.arange(5) * (2.*np.pi/5.)
    offsets = radius * np.column_stack((np.cos(theta), np.sin(theta)))
    bottom = foot[:2] + offsets
    if primary:
        z = np.asarray(ground(*bottom.T), dtype=float) - .016
        if not np.isfinite(z).all():
            return [], []
    else:
        z = np.full(5, foot[2])
    lower = np.column_stack((bottom, z))
    upper = np.column_stack((top[:2] + offsets*.42, np.full(5, top[2])))
    quads = [[lower[i], lower[(i+1)%5], upper[(i+1)%5], upper[i]] for i in range(5)]
    return quads, lower.tolist() if primary else []


def _crown(xy, z, height, radius, rng, floor, *, needles=False, distant=False):
    phase = rng.uniform(0., 2.*np.pi)
    foot = np.r_[xy, z]
    bias = rng.uniform(-.37, .37, 2)
    top = np.r_[xy + bias, z + height*.94]
    quads, contacts = _stem(rng, foot, top, height*(.012 if needles else .016), floor, primary=True)
    if not contacts:
        return {}, []
    parts = defaultdict(list, {BARK: quads})
    for j in range(8 if needles or distant else 9):
        yaw = phase + j*2.399963
        unit = np.array([np.cos(yaw), np.sin(yaw)])
        if needles:
            fraction = .46 + j*.058
            span = radius * (1.02 - j*.087)
        else:
            fraction = [.37, .47, .50, .52, .61, .66, .70, .76, .84][j]
            span = radius * rng.uniform(.53, .96) * (1. if j < 6 else .70)
        fork = np.r_[xy + bias*fraction, z + height*fraction]
        branch = fork + np.r_[unit * span, height*(.065 if needles else rng.uniform(.09, .18))]
        if j < (4 if distant else 6):
            twigs, _ = _stem(rng, fork, branch, height*(.004 if needles else .007), floor)
            parts[BARK].extend(twigs)
        mat = NEEDLES if needles else (BRIGHT if j > 5 or j % 3 == 0 else LEAF)
        for k in range(2 if needles or distant else 3):
            yaw_card = yaw + k * 1.08 + rng.uniform(-.32, .32)
            anchor = fork*.40 + branch*.60 + np.r_[rng.uniform(-.18, .18, 2)*span, -.04*height]
            width = span * rng.uniform(1.48, 2.28)
            tall = height * (rng.uniform(.09, .15) if needles else rng.uniform(.18, .29))
            parts[mat].append(_card(anchor, yaw_card, width, tall, rng.uniform(-.70, .70)))
    return parts, contacts


def _ground_cover(xy, height, radius, rng, floor, grass):
    cards, support = defaultdict(list), []
    angle = rng.uniform(0., np.pi)
    n = 3 if grass else 7
    for i, a in enumerate(angle + np.arange(n) * (2.*np.pi / n) + rng.uniform(-.3, .3, n)):
        unit = np.array([np.cos(a), np.sin(a)])
        spread = radius if grass else radius * rng.uniform(.32, .86)
        anchor = xy if grass else xy + radius*rng.uniform(.16, .62)*unit
        lateral = spread * np.array([-unit[1], unit[0]])
        endpoints = np.array([anchor-lateral, anchor+lateral])
        base = np.asarray(floor(*endpoints.T), dtype=float) - .015
        if not np.isfinite(base).all():
            continue
        baseline = np.column_stack((endpoints, base))
        rise = height*rng.uniform(.35, 1.10)
        target = baseline + np.r_[spread * rng.uniform(.12, .55) * unit, rise]
        mat = GRASS if grass else (BRIGHT if i == 3 else SPRIG)
        cards[mat].append(np.array([*baseline, target[1], target[0]]))
        if not grass and i in (2, 4, 6):
            # A second shorter leaf spray across the top breaks the thin edges
            # of the rooted sprays. Lower stems remain connected to the ground.
            upper = np.r_[anchor + unit*spread*.27, base.mean() + rise*.40]
            cards[LEAF].append(_card(upper, a+.75, spread*2.0, rise*.45, .42))
        support.extend(baseline.tolist())
    return cards, support


def _old_footprints():
    rows = _read(config.DATA_MANUAL / "s5_kitahara_buildings.json")
    outlines = [Polygon(np.column_stack(geo.to_local(*np.asarray(row["footprint"]).T))).buffer(1.3)
                for row in rows if len(row["footprint"]) >= 3]
    return shapely.union_all(outlines)


def _plant(layout, manifest, floor, scope, windows, yard, north_wall, west_wall, plan):
    rng = np.random.default_rng(29653202507)
    blocked = _old_footprints()
    _foliage_materials(manifest)
    batches = defaultdict(list)
    contacts, types = [], Counter()

    def add(s, xy, height, radius, kind, *, inside_yard=False, side=None):
        if shapely.contains_xy(blocked, *xy) or (not inside_yard and shapely.contains_xy(yard, *xy)):
            return
        z = float(np.asarray(floor(*xy)).reshape(-1)[0])
        if not np.isfinite(z) or z < 285.8:
            return
        if shapely.contains_xy(windows, *xy):
            clearance = float(layout.z(layout.at(s))[0]) - z - 2.3
            if kind in ("broadleaf", "sugi") or clearance <= .35:
                return
            height = min(height, clearance, .72)
        if kind in ("broadleaf", "sugi"):
            distant = abs(layout.coordinates(xy)[1][0]) > 16.
            parts, support = _crown(xy, z, height, radius, rng, floor, needles=kind == "sugi", distant=distant)
        else:
            parts, support = _ground_cover(xy, height, radius, rng, floor, kind == "grass")
        if not support:
            return
        if side is not None:
            sxyz = np.concatenate([np.asarray(v).reshape(-1, 3) for v in parts.values() if len(v)])
            check, d = layout.coordinates(sxyz[:, :2])
            # The road and the right-hand sidewalk must stay clear below 4.7 m.
            pavement = layout.width(check, side) + (.48 if side == 1 else 1.58)
            if np.any((d * side < pavement) & (sxyz[:, 2] < layout.z(sxyz[:, :2]) + 4.7)):
                return
        boundary = np.concatenate([np.asarray(q).reshape(-1, 3) for q in parts.values()])
        if not shapely.covers(scope, shapely.points(boundary[:, :2])).all():
            return
        types[kind] += 1
        batch = int((s - START) // 32)
        for mat, cards in parts.items():
            batches[batch, mat].extend(cards)
        contacts.append({"id": f"k02_{kind}_{types[kind]:04}", "xyz": support,
                         "root_xy_m": xy.tolist(), "station_m": round(float(s), 3)})

    # Left wall and slope. Three densities overlap with individually tilted branches.
    # k02_L, k07_L, k13_L, k19_L, k25_L: canopy, tangled shrubs and low grass.
    grove_start, grove_end = plan["conifer_grove"]["station_bounds_m"]
    grove_right, grove_left = plan["conifer_grove"]["offset_bounds_m"]
    for side, cutoff, bands in (
        (1, 29897., ((2.5, 1.15, "grass"), (3.7, 2.2, "shrub"), (5.9, 1.75, "shrub"),
                     (8.75, 2.2, "shrub"), (12.9, 3.4, "shrub"),
                     (6.9, 3.65, "broadleaf"), (11.2, 4.2, "broadleaf"),
                     (18.6, 5.7, "broadleaf"), (27.4, 6.4, "broadleaf"),
                     (35.0, 7.9, "broadleaf"))),
        (-1, 29826., ((3.05, 1.8, "grass"), (5.2, 2.5, "shrub"),
                      (8.05, 2.95, "shrub"), (12.9, 3.7, "shrub"),
                      (7.6, 4.1, "broadleaf"), (12.5, 5.2, "broadleaf"),
                      (18.3, 5.3, "broadleaf"), (26.2, 6.3, "broadleaf"),
                      (35.2, 7.7, "broadleaf"), (44.0, 8.3, "broadleaf"))),
    ):
        for distance, step, typ in bands:
            for marker in np.arange(START + step, cutoff, step):
                s = marker + rng.uniform(-.4, .4) * step
                d = side * (float(layout.width(s, side)[0]) + distance + rng.uniform(-.36, .36)*min(4., distance))
                xy = layout.at(s, d)[0]
                taper = _ramp((s - START)/(FULL - START))
                if rng.random() > taper:
                    continue
                if typ == "grass":
                    height, radius = rng.uniform(.22, .71), rng.uniform(.37, .74)
                elif typ == "shrub":
                    height, radius = rng.uniform(.72, 3.25), rng.uniform(.67, 1.65)
                    if side < 0 and 29755 < s < 29812 and int(s) % 3:
                        height *= .54
                else:
                    height = rng.uniform(8., 14.) if distance > 10. else rng.uniform(6.0, 11.2)
                    radius = height*rng.uniform(.20, .31)
                grove = grove_start < s < grove_end and grove_right < d < grove_left
                kind = "sugi" if typ == "broadleaf" and grove and rng.random() < .50 else typ
                if kind == "sugi":
                    height = rng.uniform(9.3, 15.4)
                    radius = height*rng.uniform(.11, .15)
                add(s, xy, height, radius, kind, side=side)

    # Several small shoots hang over the crest in k06_L, k10_L and k25_L.
    # Place their feet on the lip from the terrain table, leaving the joints exposed.
    for wall in layout.walls:
        station, heights = np.asarray(wall["profile_s_height_m"]).T
        side = wall["side"]
        for s in np.arange(station[0] + 1., station[-1] - 1., .73):
            h = np.interp(s, station, heights)
            d = side * (3.5 + wall["edge_extra_m"] + wall["batter"]*h + rng.uniform(.19, .51))
            kind = "shrub" if .78 < np.sin(s * .27) else "grass"
            add(s, layout.at(s, d)[0], rng.uniform(.25, .67), rng.uniform(.19, .42), kind, side=side)

    # Low cover on the two inlets' banks below the drivers' view of the water.
    for (lo, hi), offsets in (((29524., 29566.), (18., 23., 28., 34., 39.)),
                              ((29674., 29715.), (18., 25., 33., 41., 48.))):
        for offset in offsets:
            for s in np.arange(lo, hi, 2.6):
                station = s + rng.uniform(-.65, .65)
                xy = layout.at(station, -offset + rng.uniform(-1.15, 1.15))[0]
                add(station, xy, rng.uniform(.42, .76), rng.uniform(.60, 1.26), "shrub", side=-1)

    # The stump planter and two bushes in photographs k22–k25. The open gravel
    # apron and access are left available for the K03 parts.
    plantings = plan["timberyard_planting"]["tree_station_offset_height_m"]
    for s, d, height in plantings:
        add(s, layout.at(s, d)[0], height, height*.21, "broadleaf", inside_yard=True, side=-1)
    for a, b, d in ((29841., 29851.5, -7.1), (29871.7, 29877.0, -7.4),
                    (29883.8, 29900.5, -9.5)):
        for s in np.arange(a, b, .9):
            xy = layout.at(s, d + rng.uniform(-.60, .40))[0]
            add(s, xy, rng.uniform(.4, 1.4), .55, "shrub", inside_yard=True, side=-1)

    # Route 64. Plant along the actual back of the wall, preserving the
    # plateau's cleared middle and the visibility of both branches.
    for line, offsets, sign, kinds in (
        (north_wall, (2.3, 4.7, 7.1), 1, ("grass", "shrub", "broadleaf")),
        (west_wall, (2.4, 5.2), 1, ("shrub", "broadleaf")),
    ):
        for d, kind in zip(offsets, kinds, strict=True):
            for u in np.arange(1.0, line.length - 1., 4.8 if kind == "broadleaf" else 1.25):
                p = np.asarray(line.interpolate(u).coords[0])
                tan = np.asarray(line.interpolate(u + .35).coords[0]) - p
                xy = p + sign*d*np.array([-tan[1], tan[0]])/np.linalg.norm(tan)
                h = rng.uniform(3.3, 5.25) if kind == "broadleaf" else rng.uniform(.39, 1.33)
                add(END, xy, h, rng.uniform(.42, .85) if kind != "broadleaf" else h*.22, kind)

    nodes, triangles = {}, 0
    for (batch, mat), quads in sorted(batches.items()):
        if not quads:
            continue
        points = np.asarray(quads).reshape(-1, 3)
        name = f"k02_plants_{batch:02}_{mat}"
        manifest.add_mesh(GROUP, name, points, np.arange(len(points)).reshape(-1, 4),
                          np.tile(UV, (len(quads), 1)), mat, cast_shadows=mat in (BARK, LEAF, BRIGHT),
                          lod_out=155. if mat in (GRASS, SPRIG) else 0.)
        nodes[name] = len(quads) * (4 if manifest.materials[mat]["two_sided"] else 2)
        triangles += nodes[name]
    return {"plants": dict(types), "contacts": contacts, "added_nodes_triangles": nodes,
            "added_triangles": triangles}


def apply(track, layout, manifest, sample_ground):
    plan = _read(DATA)
    windows = shapely.union_all(lake_windows())
    yard = layout.yard
    _, west_wall = _wall_lines()
    north_wall = layout.north_wall
    junction = north_wall.buffer(9., single_sided=True).union(west_wall.buffer(9., single_sided=True))
    scope = shapely.union_all([layout.ribbon(START, END, -69., 49.), windows, yard, junction])
    shapely.prepare(scope)
    originals, csp = _strip_track(track, layout, scope, windows, yard, junction)
    replacements = _plant(layout, manifest, sample_ground, scope, windows, yard, north_wall, west_wall, plan)
    old = sum(row["removed"] for file in originals.values() for row in file["nodes"].values())
    return {"removed_triangles": old, "kn5": originals, "csp_rows_removed": csp,
            "scope_wkt": scope.wkt, **replacements}
