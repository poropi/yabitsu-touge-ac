"""P12 placement against the road, paving and ground stored in the course KN5s."""
from collections import defaultdict
import re

import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import kn5_patch
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t04_placement import Height
from .plants_std_clearance import BUILDING, MARGIN, ClearanceSurface, Site as P11Site
from .plants_std_geometry import fit, triangles


KOMINOGE = "yabitsu_kominoge_t02.kn5"
KITAHARA02 = "yabitsu_kitahara_k02.kn5"
KITAHARA04 = "yabitsu_kitahara_k04.kn5"
MAIN = "yabitsu_main.kn5"
TREES = "yabitsu_trees_light.kn5"
T06 = {"t04_001", "t04_004", "t04_005", "t04_034", "t04_043", "t04_048", "t04_060"}
T02 = {"t02b_azaleas", "t02b_wood_undergrowth", "t04b_east_hedge_inner", "t04b_east_hedge_leaf"}
HEDGES = ("014", "041", "075", "079")
# T04 meshes are packed by material index. These slots are the imported
# roofs, eaves and upper covers in the sorted Blender material table.
T04_COVER = {f"t04_mat_{i:02d}" for i in (7, 15, 29, 37, 38, 39, 41, 44, 45, 47, 49, 54, 56, 57, 58, 62)}


def target_groups(flat, file):
    groups = defaultdict(list)
    for name, node in flat.nodes.items():
        if not node.sphere:
            continue
        base = name.removesuffix("_back")
        key = None
        if file == KOMINOGE:
            if base in T02:
                key = "t02"
            elif base.startswith("t02_woods_") or base == "hk_t02_bamboo_t02_bamboo_stem":
                key = "t05"
            elif base in T06:
                key = "t06"
            elif base == "t04_007":
                key = "t07"
        elif file == KITAHARA02 and base.startswith("k02_plants_"):
            key = "k01"
        elif file == KITAHARA04:
            if base.startswith("k04_low_growth_"):
                key = "k02"
            elif base.startswith("k05_undergrowth_"):
                key = "k05"
            elif re.fullmatch(r"k04_yard_border_0[45678]_0", base):
                key = "k04"
        elif file == MAIN and base in {"1WALL_track_hedge_" + i for i in HEDGES}:
            key = "a03_" + name.rsplit("_", 1)[-1]
        elif file == TREES and base.startswith("treelight_near_"):
            if flat.materials[node.material] != "yabitsu_treelight_61":
                raise ValueError(name)
            key = "g1"
        if key:
            groups[key].append(name)
    return dict(groups)


def surface_meshes(track, files, bounds, *, road_only=False, include_ground=True):
    """Select triangulated surfaces by their names/materials, as in P11."""
    found = defaultdict(list)
    names = defaultdict(list)
    for file in files:
        with kn5_patch.open_flat(track / file) as flat:
            for name, node in flat.nodes.items():
                if (not node.sphere or name.endswith("_back") or not flat.data[node.end - 1]
                        or not circle_hits(node.sphere, bounds)):
                    continue
                material = flat.materials[node.material]
                lane = name.startswith("1ROAD_")
                paving = lane or name.startswith(("kominoge_curb", "kitahara_curb", "k02_bridge_wearing"))
                paving |= (name.startswith(("1GRASS_", "1WALL_", "park", "parking"))
                           and (material in {"k04_walk", "k04_gravel", "asphalt", "k02_walk"}
                                or bool(re.search(r"parking|sidewalk|driveway|pavement|forecourt|bridge_deck", name))))
                building = bool(BUILDING.search(name) and (
                    "roof" in name or "_hkr_" in name or "_hkr_" in material or name.startswith("bld_hk_base")))
                building |= file == KOMINOGE and material in T04_COVER
                building |= name.startswith("1WALL_") and bool(re.search(r"(?:mill_.*(?:shed|store|office)|yard_.*(?:shed|store|office))", name))
                soil = ((name.startswith("1GRASS_") and material != "k06_slope_ivy_overhang")
                        or name.startswith(("kominoge_island_grass", "kominoge_gravel_", "t02b_east_field_",
                                            "t02_field_west_", "k04_yard_border_01_")))
                categories = (["yard_gravel"] if material == "k04_gravel" else ["pavement"]) if paving else []
                if lane and material in {"asphalt", "paint_red"}:
                    categories.append("lane")
                if not road_only:
                    if building:
                        categories.append("buildings")
                    if include_ground and soil and not paving:
                        categories.append("ground")
                    if include_ground and name.startswith(("kominoge_island_grass", "k04_yard_border_01_", "1GRASS_k02_wall_bank",
                                        "1GRASS_k02_left_verge", "1GRASS_k04_")) and soil and not paving:
                        categories.append("local_ground")
                    if name.startswith("k04_yard_border_01_"):
                        categories.append("raised_bed")
                if not categories:
                    continue
                xyz = triangles(flat, node)
                xyz = xyz[in_bbox(xyz[:, :, :2], bounds)]
                if len(xyz):
                    for key in categories:
                        names[key].append(f"{file}/{name}")
                        found[key].append(xyz)
    return {k: np.concatenate(v) for k, v in found.items()}, dict(names)


def exposed_gravel(gravel, bed):
    """The retaining curb encloses a raised soil bed above the mill apron."""
    bed_region = ClearanceSurface(bed).region
    xy = gravel[:, :, :2]
    shapes = shapely.polygons(xy)
    overlap = shapely.intersects(shapes, bed_region)
    result = [gravel[~overlap]]
    for surface, planar in zip(gravel[overlap], shapes[overlap], strict=True):
        d = shapely.difference(planar, bed_region)
        pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(d))
        if len(pieces):
            world_xy = shapely.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3]
            slope = np.linalg.solve(np.c_[surface[:, :2] - surface[0, :2], np.ones(3)], surface[:, 2])
            height = (world_xy - surface[0, :2]) @ slope[:2] + slope[2]
            result.append(np.dstack([world_xy, height]))
    return np.concatenate(result)


class Site(P11Site):
    def __init__(self, track, files, bounds):
        surfaces, self.surface_names = surface_meshes(track, files, bounds)
        self.base_ground = Height(surfaces["ground"])
        self.local_ground = Height(surfaces["local_ground"]) if "local_ground" in surfaces else None
        pavement = [surfaces["pavement"]]
        if "yard_gravel" in surfaces:
            gravel = surfaces["yard_gravel"]
            if "raised_bed" in surfaces:
                gravel = exposed_gravel(gravel, surfaces["raised_bed"])
            pavement.append(gravel)
        self.pavement = ClearanceSurface(np.concatenate(pavement))
        self.buildings = ClearanceSurface(surfaces.get("buildings", np.empty((0, 3, 3))))
        self.protected = shapely.union(self.pavement.region, self.buildings.region)
        self.root_exclusion = self.protected.buffer(MARGIN)
        shapely.prepare(self.protected)
        shapely.prepare(self.root_exclusion)

    def ground(self, xy):
        z = self.base_ground(xy)
        if self.local_ground is not None:
            local = self.local_ground(xy)
            z = np.where(np.isfinite(local), local, z)
        return z


class Planting:
    def __init__(self, approved):
        self.approved = approved
        self.parts = defaultdict(list)
        self.stats = defaultdict(lambda: {"accepted": [], "rejected": [], "new_triangles": 0})

    def stock(self, key, text="", *, group=None):
        return [p for p in self.approved[key][1] if text in p.label and (group is None or p.group == group)]

    def place(self, site, key, stock, root=None, old=None, tag=None):
        direct = root is None
        root = stock.root if direct else np.asarray(root)
        if direct:
            offset = stock.xyz - stock.root
            normals = stock.normals
            yaw = 0.
        else:
            # Keep the dimensions of each old individual. The orientation is
            # fixed by its principal horizontal axis where that axis is observable.
            v = old[:, :2] - old[:, :2].mean(0)
            _, _, basis = np.linalg.svd(v, full_matrices=False)
            yaw = np.arctan2(*basis[0, ::-1])
            width = np.maximum(np.ptp(old[:, :2], axis=0), .08)
            height = max(old[:, 2].max() - root[2], .09)
            offset, normals = fit(stock.xyz, stock.normals, stock.root, np.zeros(3), width, height, yaw)

        ident = tag or f"{key}:{stock.number}"
        def attempt(at, factors):
            for factor in factors:
                scale = np.array([factor, factor, 1.])
                xyz = (offset * scale + at).astype("<f4").astype(float)
                if site.blocked(xyz, stock.faces, at):
                    continue
                normal = normals / scale
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-8)
                self.parts[key].append((stock, xyz, normal))
                self.stats[key]["accepted"].append({
                    "id": ident, "root": at.tolist(), "old_root": root.tolist(),
                    "root_shift_xy_m": float(np.linalg.norm(at[:2] - root[:2])), "width_scale": factor,
                    "mode": "sample" if direct else "fit", "yaw_rad": float(yaw),
                    "approved_individual": stock.number,
                    "approved_label": stock.label,
                })
                return True
            return False

        origin_z = site.ground(root[:2])[0]
        if np.isfinite(origin_z) and site.clear_roots(root[None, :2])[0]:
            if attempt(np.r_[root[:2], origin_z], (1., .9, .8, .7, .55, .4, .25)):
                return
        phi = np.arange(24) * np.pi / 12
        shifts = np.array([.1, .2, .35, .5, .65, .8])[:, None, None] * np.c_[np.cos(phi), np.sin(phi)]
        xy = root[:2] + shifts.reshape(-1, 2)
        zs = site.ground(xy)
        available = np.flatnonzero(np.isfinite(zs) & site.clear_roots(xy))
        for i in available:
            if attempt(np.r_[xy[i], zs[i]], (1., .8, .65, .45, .25, .12)):
                return
        self.stats[key]["rejected"].append({"id": ident, "root": root.tolist(), "approved_label": stock.label,
                                           "reason": "離隔" if len(available) else "0.8 m以内に保護範囲外の接地面なし"})


def closest(stock, root, old):
    sizes = np.array([np.r_[np.ptp(p.xyz[:, :2], axis=0), p.xyz[:, 2].max()-p.root[2]] for p in stock])
    size = np.r_[np.ptp(old[:, :2], axis=0), old[:, 2].max()-root[2]]
    return stock[np.linalg.norm(np.log(np.maximum(sizes, .05) / np.maximum(size, .05)), axis=1).argmin()]


def model_vertices(flat, name):
    n = flat.nodes[name]
    v, f = n.mesh(flat.data)
    return kn5_patch.world_vertices(v), f


def extend_individuals(job, site, key, candidates, plants, *, tolerance):
    anchors = cKDTree([p.root[:2] for p in plants])
    for tag, root, xyz in candidates:
        if anchors.query(root[:2])[0] <= tolerance:
            continue
        job.place(site, key, closest(plants, root, xyz), root, xyz, tag)


def kominoge(flat, site, approved, stock_models):
    job = Planting(approved)
    for key in ("t02", "t05", "t06", "t07"):
        for plant in job.stock(key):
            job.place(site, key, plant)

    key = "t02"
    plants = job.stock(key, group=0)
    shell, _ = model_vertices(flat, "t04b_east_hedge_inner")
    leaves, _ = model_vertices(flat, "t04b_east_hedge_leaf")
    assert shell.shape == (910, 3) and leaves.shape == (4680, 3)
    extra = [(f"東の刈り込み:{i}", xyz[:13].mean(0), np.vstack([xyz, cards]))
             for i, (xyz, cards) in enumerate(zip(shell.reshape(10, 91, 3), leaves.reshape(10, 468, 3), strict=True))]
    extend_individuals(job, site, key, extra, plants, tolerance=.44)

    plants = job.stock(key, group=2)
    name = "t02b_wood_undergrowth"
    xyz, _ = model_vertices(flat, name)
    if len(xyz) % 24:
        raise ValueError(name)
    extra = [(f"{name}:{i}", np.r_[points[:, :2].mean(0), points[:, 2].min()], points)
             for i, points in enumerate(xyz.reshape(-1, 24, 3))]
    extend_individuals(job, site, key, extra, plants, tolerance=.10)

    key = "t05"
    trees = job.stock(key, "広葉樹")
    bamboo = job.stock(key, "竹")
    anchors = cKDTree([p.root[:2] for p in trees + bamboo])
    culms, _ = model_vertices(flat, "hk_t02_bamboo_t02_bamboo_stem")
    culm_patches = culms.reshape(-1, len(culms) // 11, 3)
    culm_roots = np.array([np.r_[xyz[:, :2].mean(0), xyz[:, 2].min()] for xyz in culm_patches])
    for name in target_groups(flat, KOMINOGE)[key]:
        if not name.startswith("t02_woods_"):
            continue
        xyz, faces = model_vertices(flat, name)
        variant = "a" if int(name.rsplit("_", 1)[-1]) % 2 == 0 else "b"
        model = stock_models["near_broadleaf_" + variant]
        template = model.verts
        if len(template) == len(xyz):
            stock = trees
        else:
            stock = bamboo
            f = model.faces[np.all(model.verts[model.faces, 2] > model.height * .27, axis=1)]
            template = template[np.unique(f)]
        if len(template) != len(xyz):
            raise ValueError(name)
        basis = np.c_[template, np.ones(len(template))]
        tr = np.linalg.lstsq(basis, xyz, rcond=None)[0]
        if np.max(abs(basis @ tr - xyz)) > .0015:
            raise ValueError(f"{name}: 旧モデルの位置を復元できません")
        root = tr[-1]
        if anchors.query(root[:2])[0] <= 1.25:
            continue
        old = xyz[faces].reshape(-1, 3)
        if stock is bamboo:
            old = np.vstack([old, culm_patches[np.argmin(np.linalg.norm(culm_roots[:, :2]-root[:2], axis=1))]])
        job.place(site, key, closest(stock, root, old), root, old, name)
    return job


def rooted_kitahara(flat, site, names):
    """Recover stem rings and rooted leaf cards from the original generated batches."""
    from .minoge_m06_contacts import connected_solids

    batches = defaultdict(dict)
    for name in names:
        if name.endswith("_back"):
            continue
        batch, material = re.split(r"_(?=k02_|m10_ref_)", name, maxsplit=1)
        node = flat.nodes[name]
        vertices, faces = node.mesh(flat.data)
        batches[batch][material] = kn5_patch.world_vertices(vertices), faces, vertices[:, 6:8]

    for batch, parts in batches.items():
        trunks = []
        if "k02_bark" in parts:
            xyz, faces, _ = parts["k02_bark"]
            for points in connected_solids(xyz, faces):
                h = np.ptp(points[:, 2])
                if len(points) < 6 or h < (2.7 if batch.startswith("k02_plants_") else 1.95) or np.linalg.norm(np.ptp(points[:, :2], axis=0)) > h * .48:
                    continue
                lower = points[points[:, 2] <= points[:, 2].min() + min(.44, h*.24)]
                upper = points[points[:, 2] >= points[:, 2].max() - min(.44, h*.24)]
                if len(lower) < 3 or len(upper) < 3:
                    continue
                root = lower.mean(0)
                ground = site.ground(root[:2])[0]
                if abs(root[2]-ground) <= .65 or not np.isfinite(ground):
                    trunks.append((root, points))
        canopy, ground_cards = [], []
        for material, (xyz, faces, uv) in parts.items():
            if material == "k02_bark":
                continue
            if not len(faces):
                continue
            # Original per-card winding is kept even when a later stage clips a
            # triangle or welds duplicate vertices. UV seams identify remaining cards.
            cards = connected_solids(xyz, faces)
            cards = [p for p in cards if len(p) >= 3 and np.ptp(p[:, 2]) > .03]
            if not cards:
                continue
            search = cKDTree(xyz)
            feet = []
            for c in cards:
                texels = uv[search.query(c)[1]]
                base = c[texels[:, 1] > .9]
                if len(base) != 2:
                    base = c[np.argsort(c[:, 2])[:2]]
                feet.append(base.mean(0))
            feet = np.asarray(feet)
            terrain = site.ground(feet[:, :2])
            for card, foot, floor in zip(cards, feet, terrain, strict=True):
                if material == "k02_sugi_branch" or (np.isfinite(floor) and foot[2] > floor + 2.15):
                    canopy.append(card)
                elif material in {"m10_ref_forest_grass", "m10_ref_forest_sprig", "k02_broadleaf_sun"}:
                    ground_cards.append((foot, card, material == "m10_ref_forest_grass"))
        tree_geometry = [[p] for _, p in trunks]
        if trunks and canopy:
            anchors = cKDTree([root[:2] for root, _ in trunks])
            for points in canopy:
                dist, i = anchors.query(points[:, :2].mean(0))
                if dist < max(2.5, .65*np.ptp(trunks[i][1][:, 2])):
                    tree_geometry[i].append(points)
        for i, ((root, points), geometry) in enumerate(zip(trunks, tree_geometry, strict=True)):
            if len(geometry) == 1:
                radius = np.ptp(points[:, 2]) * .23
                top = points[np.argmax(points[:, 2])]
                geometry.extend([top + [-radius, -radius, 0.], top + [radius, radius, 0.]])
                geometry = [np.atleast_2d(v) for v in geometry]
            yield f"{batch}:幹{i}", root, np.concatenate(geometry), "tree"

        # _ground_cover stores six rooted sprays for a shrub, with the extra
        # sunlit card in a different material. Recover each group by base proximity.
        for grass in (True, False):
            rows = [(root, card) for root, card, is_grass in ground_cards if is_grass == grass]
            if not rows:
                continue
            points = np.array([root for root, _ in rows])
            search = cKDTree(points[:, :2])
            used = np.zeros(len(rows), dtype=bool)
            spacing = .29 if grass else 1.65
            for i, point in enumerate(points):
                if used[i]:
                    continue
                selected = np.asarray(search.query_ball_point(point[:2], spacing))
                selected = selected[(~used[selected]) & (np.abs(points[selected, 2] - point[2]) <= (.34 if grass else .70))]
                used[selected] = True
                root = points[selected].mean(0)
                yield f"{batch}:{'草' if grass else '低木'}{i}", root, np.concatenate([rows[j][1] for j in selected]), "grass" if grass else "shrub"


def kitahara(flat, site, approved, file):
    job = Planting(approved)
    for key, names in target_groups(flat, file).items():
        stock = job.stock(key)
        for plant in stock:
            job.place(site, key, plant)
        if key == "k04":
            # The approved planting covers the full bed; the underlying soil
            # mesh and curb have their own records and remain in the course.
            continue
        tree = [p for p in stock if "広葉樹" in p.label or "若木" in p.label]
        if not tree:
            tree = job.stock("k01", "広葉樹")
        short = [p for p in stock if not any(p is x for x in tree)] if key == "k02" else [
            p for p in stock if "下草" in p.label or "草" in p.label]
        grass = [p for p in short if len(p.faces) <= 18] or short
        shrub = [p for p in short if len(p.faces) > 18] or short
        if key == "k01":
            # The full slope has far more individuals than the approved
            # sample. Reuse lighter approved counterparts for its extension.
            grass = job.stock("k05", "草")
            shrub = job.stock("m06")
        anchor = {"tree": cKDTree(np.array([p.root[:2] for p in stock if any(p is x for x in tree)]).reshape(-1, 2)),
                  "short": cKDTree([p.root[:2] for p in short])}
        for ident, root, xyz, kind in rooted_kitahara(flat, site, names):
            anchors = anchor["tree" if kind == "tree" else "short"]
            if anchors.query(root[:2])[0] < (.8 if kind == "tree" else .43):
                continue
            pool = {"tree": tree, "grass": grass, "shrub": shrub}[kind]
            job.place(site, key, closest(pool, root, xyz), root, xyz, ident)
    return job


def a03(flat, track, files, approved):
    job = Planting(approved)
    entries = approved["a03"][0]["individuals"]
    sites = {}
    centers = {}
    for i, suffix in enumerate(HEDGES):
        name = "1WALL_track_hedge_" + suffix
        xyz, faces = model_vertices(flat, name)
        used = xyz[np.unique(faces)]
        lo = used[:, :2].min(0) - 20.
        hi = used[:, :2].max(0) + 20.
        site = Site(track, files, (*lo, *hi))
        key = "a03_" + suffix
        centers[key] = used.mean(0).tolist()
        sites[key] = site
        for p in job.stock("a03", group=i):
            if entries[p.number].get("collision"):
                if entries[p.number]["object_name"] != name or not np.allclose(
                        np.sort(used, axis=0), np.sort(p.xyz, axis=0), atol=.001, rtol=0):
                    raise ValueError(f"{name}: 元当たりと承認済み当たりの座標が一致しません")
                continue
            job.place(site, key, p, tag=f"{name}:{p.number}")
    return job, sites, centers
