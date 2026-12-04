"""承認個体で蓑毛の旧植生をすべて差し替える。"""
from collections import defaultdict
import json
import re

import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import geo, kn5_patch
from .minoge_m06_contacts import connected_solids
from .plants_std_geometry import blade_roots, fit
from . import plants_std_minoge as old


P06 = ("m03_shuro", "m03_fence_shuro", "m03_fence_canopy")
M03_MATERIALS = {77, 80, 86, 87, 97, 152, 153, 154, 155, 157, 158,
                 170, 171, 172, 173, 174, 177, 178, 179, 180, 181, 182}


def targets(flat):
    allowed = old.targets(flat)
    allowed.update({k: [] for k in P06})
    material_names = {f"m04_material_{n:03}" for n in M03_MATERIALS}
    for name, node in flat.nodes.items():
        if not node.sphere:
            continue
        stem = name.removesuffix("_back")
        key = None
        if re.fullmatch(r"m04_approved_\d+", stem) and flat.materials[node.material] in material_names:
            key = "m03"
        elif stem in {"m08_central_notice_hedge_m04_bark", "m08_central_notice_hedge_m07_plaza_hedge",
                      "m08_central_notice_hedge_m07_plaza_shoot"}:
            key = "m13"
        elif stem in {"m10_east_leaf_sprays", "m10_east_m10_ref_forest_sprig",
                      "m10_east_m10_ref_forest_grass", "m10_east_shrub_stems"}:
            key = "m16"
        if key and name not in allowed[key]:
            allowed[key].append(name)
    return allowed


def dimensions(xyz, root):
    return np.r_[np.ptp(xyz[:, :2], axis=0), xyz[:, 2].max() - root[2]]


class Placement(old.Placement):
    def __init__(self, flat, site, asset, allowed):
        super().__init__(flat, site, asset, allowed)
        p06 = old.approved_models(asset, P06)
        self.models.update(p06)
        for key, (entry, _) in p06.items():
            self.stats[key] = {"accepted": [], "rejected": [], "unmapped": [],
                               "approved_triangles": entry["triangles"], "target_nodes": []}
        self.seen = defaultdict(list)
        self.claimed = {}
        self.stock_keys = {id(plant): key for key, (_, ps) in self.models.items() for plant in ps}
        self.stock_sizes = {id(p): dimensions(p.xyz, p.root) for _, ps in self.models.values() for p in ps}
        self.generic = {
            "tree": self.select("m01", "広葉樹") + self.select("m10", "広場の庭木")
                    + self.select("m12", "広葉樹") + self.select("m17", "中央の広葉樹"),
            "shrub": self.select("m02") + self.select("m06") + self.select("m11") + self.select("m14", group=0),
            "hedge": self.select("m03", "庭の刈り込み") + self.select("m10", "折り返し場のツツジ")
                     + self.select("m14", group=1) + self.select("m16", group=0) + self.select("m17", "石垣沿いのツツジ類"),
            "grass": self.select("m03", "庭の下草") + self.select("m05") + self.select("m07")
                     + self.select("m16", "林床から垂れる長草"),
            "vine": self.select("m13", "橋ぎわのつるの垂れ幕") + self.select("m16", "林床のつるとシダ"),
        }

    def place(self, key, name, stock, root, blocks, *, attachment=False, direct=False):
        for node, start, end in blocks:
            self.seen[node].append((start, end))
        return super().place(key, name, stock, root, blocks, attachment=attachment, direct=direct)

    def from_old(self, key, name, stock, root, blocks, *, sample_radius=.09, attachment=False):
        xyz = [self.batch(n).span(a, b) for n, a, b in blocks]
        if not any(len(x) for x in xyz):
            return
        self.fit_source(key, name, stock, np.asarray(root), np.concatenate(xyz), blocks,
                        attachment=attachment, sample_radius=sample_radius)

    def fit_source(self, key, name, stock, root, xyz, blocks=(), *, attachment=False, sample_radius=0.):
        stock = [p for p in stock if "切り出し端" not in p.label]
        target = np.maximum(dimensions(xyz, root), .05)
        # A missing support height is handled by the ground search in check().
        target[2] = target[2] if np.isfinite(target[2]) else max(float(np.ptp(xyz[:, 2])), .05)
        distance = np.linalg.norm(np.array([p.root for p in stock]) - root, axis=1)
        if sample_radius and np.nanmin(distance, initial=np.inf) <= sample_radius:
            picked = stock[distance.argmin()]
        else:
            sizes = np.array([self.stock_sizes[id(p)] for p in stock])
            picked = stock[np.linalg.norm(np.log(np.maximum(sizes, .05) / target), axis=1).argmin()]
        for node, start, end in blocks:
            self.seen[node].append((start, end))
        result = self.check(key, name, picked, root, xyz, attachment=attachment)
        if result:
            self.accept(key, picked, result, [])

    def check(self, key, name, stock, root, source, *, direct=False, attachment=False):
        root = np.array(root, float)
        width, height = self.stock_sizes[id(stock)][:2], self.stock_sizes[id(stock)][2]
        if not direct:
            width = np.maximum(np.ptp(source[:, :2], axis=0), .07)
            height = max(source[:, 2].max() - root[2], .08) if np.isfinite(root[2]) else max(np.ptp(source[:, 2]), .08)

        angle = len(self.stats[key]["accepted"]) * 2.399963 % (2 * np.pi)
        angles = (0., np.pi / 2, np.pi, -np.pi / 2) if direct else tuple(angle + np.arange(4) * np.pi / 2)
        relative = stock.xyz - stock.root
        # Keep the approved orientation and scale at its surveyed position first.
        samples = [(relative, stock.normals, 0.)] if direct else []
        if not direct:
            for yaw in angles:
                xy, normal = fit(stock.xyz, stock.normals, stock.root, np.zeros(3), width, height, yaw)
                samples.append((xy, normal, yaw))
        reasons = set()

        def try_at(at, options, factors):
            for factor in factors:
                for offset, normals, yaw in options:
                    transformed = offset * [factor, factor, 1.] + at
                    # Test the float32 positions that will actually be written to KN5.
                    packed = transformed.astype("f4").astype(float)
                    if self.site.blocked(packed, stock.faces, None if attachment else at):
                        reasons.add("枝葉・幹の離隔")
                        continue
                    n = normals / [factor, factor, 1.]
                    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
                    return transformed, n, {
                        "id": name, "root": at.tolist(),
                        "old_root": [float(x) if np.isfinite(x) else None for x in root],
                        "root_gap_m": None if attachment else 0.,
                        "height_m": float(height), "width_scale": factor,
                        "root_shift_xy_m": float(np.linalg.norm(at[:2] - root[:2])),
                        "approved_model": self.stock_keys[id(stock)], "approved_individual": stock.number,
                        "mode": "sample" if direct else "fit", "yaw_rad": float(yaw), "attachment": attachment,
                    }
            return None

        if attachment:
            result = try_at(root, samples, (1., .85, .65, .45, .25))
            if result:
                return result
        else:
            directions = np.arange(24) * np.pi / 12
            offsets = np.c_[np.cos(directions), np.sin(directions)]
            home_height = self.site.ground(root[:2])[0]
            if np.isfinite(home_height) and self.site.clear_roots(root[None, :2])[0]:
                result = try_at(np.r_[root[:2], home_height], samples, (1., .9, .8, .7))
                if result:
                    return result
            # Try full width at each feasible root, then progressively narrow
            # only this plant. All widths keep their original vertical scale.
            radii = [.10, .2, .35, .5, .65, .8]
            if key == "m03_fence_canopy":
                radii += [1., 1.25, 1.5, 1.75, 2.]
            elif height > 4.5 and (self.stock_keys[id(stock)] == "m01" or any(stock is p for p in self.generic["tree"])):
                radii += [1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4.]
            xy = np.vstack([root[:2], root[:2] + (np.asarray(radii)[:, None, None] * offsets).reshape(-1, 2)])
            zs = self.site.ground(xy)
            clear = self.site.clear_roots(xy)
            valid = np.isfinite(zs) & clear
            if not valid.any():
                reasons.add(f"{radii[-1]:g} m以内に舗装・建物外の接地面がない")
            for i in np.flatnonzero(valid & (np.arange(len(xy)) > 0)):
                at = np.r_[xy[i], zs[i]]
                result = try_at(at, samples, (1.,))
                if result:
                    return result
            # Search a reduced set of the nearest positions where the plant can stand.
            for i in np.flatnonzero(valid)[::2][:32]:
                at = np.r_[xy[i], zs[i]]
                result = try_at(at, samples, (.9, .8, .7, .6, .5, .4, .3, .2, .1))
                if result:
                    return result
        self.stats[key]["rejected"].append({
            "id": name, "root": [float(x) if np.isfinite(x) else None for x in root],
            "height_m": float(height), "reason": sorted(reasons)})
        return None

    def mark_faces(self, name, rows):
        if name not in self.claimed:
            self.claimed[name] = np.zeros(len(self.batch(name).faces), bool)
        if self.claimed[name][rows].any():
            raise ValueError(f"同じ旧面を2回割り当てました: {name}")
        self.claimed[name][rows] = True

    def remaining(self, name):
        block = self.batch(name)
        used = np.zeros(len(block.xyz), bool)
        for start, end in self.seen.get(name, ()):
            used[start:end] = True
        mask = ~used[block.faces].all(1)
        if name in self.claimed:
            mask &= ~self.claimed[name]
        return np.flatnonzero(mask)

    def edits(self):
        edits = {}
        for key, names in self.allowed.items():
            for name in names:
                batch = self.batch(name)
                payload = (kn5_patch.invisible_mesh(self.flat, batch.node, batch.faces, name)
                           if name.startswith("1WALL_") else b"")
                edits[name] = payload
        return edits


def face_points(job, name, indices):
    batch = job.batch(name)
    return batch.xyz[batch.faces[indices]]


def apply_p06(job):
    for key in P06:
        entry, (plant,) = job.models[key]
        for span in entry["source_face_spans"]:
            name = span["node"]
            start, end = span["first"], span["end"]
            if not 0 <= start < end <= len(job.batch(name).faces):
                raise ValueError(f"P06 の旧面範囲が一致しません: {name}")
            job.mark_faces(name, slice(start, end))
            job.stats[key]["target_nodes"].append(name)
        result = job.check(key, key, plant, plant.root, None, direct=True)
        if not result:
            raise ValueError(f"配置必須の P06 個体が入りません: {key} {job.stats[key]['rejected']}")
        job.accept(key, plant, result, [])
    for name, end in (("m04_approved_091", 264), ("m04_approved_090", 160)):
        job.mark_faces(name, slice(0, end))
    job.stats["m03"]["site_removals"] = [{"id": "m03_g_cedar_rise",
        "reason": "P06で現地写真を確認済み。仁王門の右の舗装通路に木なし。",
        "root": old.base(face_points(job, "m04_approved_091", slice(0, 264)).reshape(-1, 3)).tolist()}]


def group_by_roots(job, key, names, roots, ids, stock, *, attachment=False):
    all_xyz = [[] for _ in roots]
    for name in names:
        rows = job.remaining(name)
        if not len(rows):
            continue
        tri = face_points(job, name, rows)
        owner = cKDTree(np.asarray(roots)[:, :2]).query(tri.mean(1)[:, :2])[1]
        for i in np.unique(owner):
            all_xyz[i].append(tri[owner == i].reshape(-1, 3))
        job.mark_faces(name, rows)
    for i, parts in enumerate(all_xyz):
        if parts:
            job.fit_source(key, ids[i], stock, np.asarray(roots[i]), np.concatenate(parts), attachment=attachment)


def roots_from_solids(job, names, *, minimum_height=.1):
    roots = []
    for name in names:
        rows = job.remaining(name)
        if not len(rows):
            continue
        points = face_points(job, name, rows)
        for solid in connected_solids(points.reshape(-1, 3), np.arange(points.size // 3).reshape(-1, 3)):
            if len(solid) >= 5 and np.ptp(solid[:, 2]) > minimum_height:
                roots.append(old.base(solid, limit=.045))
    return roots


def gardens(job, asset):
    key = "m03"
    source = json.loads((asset.parent / "minoge_around/layout.json").read_text())
    origin = geo.to_local(source["origin"]["lat"], source["origin"]["lon"])
    trees = [r for r in source["objects"] if r.get("category") == "庭木・大木"
             and not r.get("preview_only") and r["id"] not in
             {"m03_g_shrine_palm", "m03_g_small_palm", "m03_g_cedar_rise", "m03_g_west_canopy"}]
    tree_nodes = [n for n in job.allowed[key] if not n.endswith("_back")
                  and int(job.flat.materials[job.flat.nodes[n].material].split("_")[-1]) in
                  {170, 171, 172, 173, 174, 178, 179}]
    # The M04 batches use identical XY coordinates to the approved garden
    # placements, with local changes around the road. Read the old trunk bases
    # where present, grouped around those authored XY anchors.
    anchors = np.array([np.array(origin) + [r["east_m"], r["north_m"]] for r in trees])
    parts = [[] for _ in trees]
    trunks = [[] for _ in trees]
    for name in tree_nodes:
        rows = job.remaining(name)
        if not len(rows):
            continue
        xyz = face_points(job, name, rows)
        mid = xyz.mean(1)
        mat = job.flat.materials[job.flat.nodes[name].material]
        family = {
            "170": "cherry", "171": "cherry", "178": "lawn", "179": "lawn",
        }.get(mat[-3:], "regular")
        select = np.array([i for i, r in enumerate(trees) if
            ({"m03_g_east_lane_cherry": "cherry", "m03_g_east_lane_lawn": "lawn"}.get(r["id"], "regular")) == family])
        owner = select[cKDTree(anchors[select]).query(mid[:, :2])[1]]
        for i in np.unique(owner):
            points = xyz[owner == i].reshape(-1, 3)
            parts[i].append(points)
            if mat[-3:] in {"170", "174", "178"}:
                trunks[i].append(points)
        job.mark_faces(name, rows)
    for i, layers in enumerate(parts):
        if not layers:
            continue
        xyz = np.concatenate(layers)
        root = old.base(np.concatenate(trunks[i])) if trunks[i] else np.r_[anchors[i], job.site.ground(anchors[i])[0]]
        stock = job.generic["tree"]
        if trees[i]["id"] == "m03_g_stone_maple":
            stock = job.select(key, "段を残した庭木") or stock
        job.fit_source(key, trees[i]["id"], stock, root, xyz)

    def nodes(materials):
        return [n for n in job.allowed[key] if not n.endswith("_back") and
                int(job.flat.materials[job.flat.nodes[n].material].split("_")[-1]) in materials]

    # Planted ledge: the reviewed sample has one root per actual plant, and
    # the other M04 gardens expose explicitly modeled stems.
    sample = job.select(key)
    ledge = [p for p in sample if p.root[1] >= -1338.8 and p.label != "段を残した庭木"]
    ledge_names = [f"m04_approved_{i}" for i in (221, 224, 228, 229, 235)]
    for name in ledge_names:
        job.mark_faces(name, job.remaining(name))
    for plant in ledge:
        result = job.check(key, f"east_planting:{plant.number}", plant, plant.root, None, direct=True)
        if result:
            job.accept(key, plant, result, [])
    hedges = nodes({155, 158, 177})
    roots = roots_from_solids(job, nodes({177}), minimum_height=.20)
    roots += [p.root for p in sample if p.root[1] < -1338.8 and p.label == "庭の刈り込み"
              and min((np.linalg.norm(r[:2]-p.root[:2]) for r in roots), default=np.inf) > .7]
    group_by_roots(job, key, hedges, roots, [f"M04の刈り込み:{i}" for i in range(len(roots))], job.generic["hedge"])
    # P06 covers both old palms, including all their old fronds.
    grass_nodes = nodes({180, 181, 182})
    grass_anchors = [r for r in source["objects"] if r.get("category") == "草株" and not r.get("preview_only")]
    grass_xy = np.array([np.array(origin) + [r["east_m"], r["north_m"]] for r in grass_anchors])
    roots = np.c_[grass_xy, job.site.ground(grass_xy)]
    group_by_roots(job, key, grass_nodes, roots, [r["id"] for r in grass_anchors], job.generic["grass"])
    for name in ("1WALL_m04_approved_382", "1WALL_m04_approved_384", "1WALL_m04_approved_388"):
        rows = job.remaining(name)
        xyz = face_points(job, name, rows)
        # Vegetation on the exposed tops of the stone grouping. Keep the old
        # physical triangles as invisible contact surfaces.
        job.mark_faces(name, rows)
        for i, group in enumerate(np.array_split(xyz, max(1, int(np.ptp(xyz[:,:,0])/.45)))):
            root = old.base(group.reshape(-1, 3))
            job.fit_source(key, f"{name}:{i}", job.generic["grass"], root, group.reshape(-1, 3))


def east_plants(job):
    key = "m16"
    wood = "m10_east_shrub_stems"
    leaf = "m10_east_m10_ref_forest_sprig"
    stock = job.select(key, "林床のつるとシダ")
    stems = job.batch(wood).blocks(36)
    # _thicket emits 4 stems with 3 triangles and 8 cards per shrub.
    # The 15 shrubs under the field nets were emitted after rocky_bank.
    rows_of_crops = 15
    ivy_start = (len(stems) - rows_of_crops) * 32
    ivy_end = len(job.batch(leaf).xyz) - rows_of_crops * 32
    if ivy_end <= ivy_start or (ivy_end - ivy_start) % 16:
        raise ValueError("東斜面の旧ツタの面順が一致しません")
    for i, xyz in enumerate(stems):
        root = xyz.reshape(4, 3, 3, 3)[:, 0, :2].mean((0, 1))
        offset = i * 32 + (ivy_end - ivy_start if i >= len(stems) - rows_of_crops else 0)
        center = job.batch(leaf).xyz[offset:offset+32, :2].mean(0)
        if np.linalg.norm(center - root[:2]) > .7:
            raise ValueError(f"東斜面の枝葉が旧幹と対応しません: {i}")
        job.from_old(key, f"{wood}:{i}", stock, root,
                     [(wood, i*36, (i+1)*36), (leaf, offset, offset+32)])
    for i in range(ivy_start, ivy_end, 16):
        xyz = job.batch(leaf).xyz[i:i+16]
        root = xyz[:2].mean(0)
        job.from_old(key, f"{leaf}:岩のツタ:{i//16}", stock, root, [(leaf,i,i+16)])

    vine = "m10_east_leaf_sprays"
    cards = job.batch(vine).blocks(4)
    pot_soil = job.batch("hk_m10_east_border_m07_bank_soil").blocks(27)
    xyz = cards[:-len(pot_soil)*5]
    for i, soil in enumerate(pot_soil):
        start = (len(xyz) + i*5) * 4
        root = soil.mean(0)
        job.from_old(key, f"{vine}:鉢:{i}", job.select("m03", "庭の下草"), root,
                     [(vine,start,start+20)], attachment=True)
    centers = xyz.mean(1)
    step = np.diff(centers, axis=0)
    edges = np.r_[0, np.flatnonzero((step[:, 2] > .075) | (np.linalg.norm(step[:, :2], axis=1) > .8)) + 1, len(xyz)]
    # Consecutive cards descend down one wall face. A rise or a jump
    # in the original stream marks the next rooted strand.
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        points = xyz[a:b].reshape(-1, 3)
        root = old.base(points, limit=.07)
        job.from_old(key, f"{vine}:{i}", stock, root, [(vine, a*4, b*4)], attachment=True)


def recover_known_batches(job):
    for name in ("m07_woodland_shrubs_0", "m07_woodland_shrubs_1"):
        if name in job.flat.nodes:
            for i, points in enumerate(job.batch(name).blocks(28)):
                root = np.r_[points[:, :2].mean(0), points[:, 2].min()]
                job.from_old("m08", f"{name}:{i}", job.generic["shrub"], root, [(name, i*28, (i+1)*28)])
    north = ("hk_m08_north_m04_bark", "hk_m08_north_m04_crown")
    job.from_old("m13", "m08_north_parking_sapling", job.generic["tree"], old.base(job.batch(north[0]).xyz),
                 [job.whole("m13", n) for n in north])
    north = ("hk_m11_north_m04_bark", "m11_north_leaves_m10_ref_forest_sprig")
    for i, (wood, leaf) in enumerate(zip(job.batch(north[0]).blocks(20), job.batch(north[1]).blocks(28), strict=True)):
        blocks = [(n, i*w, (i+1)*w) for n,w in zip(north, (20,28), strict=True)]
        job.from_old("m18", f"{north[0]}:{i}", job.generic["shrub"], old.cylinder(wood), blocks)
    for key, names in (
        ("m13", ("m08_central_notice_hedge_m04_bark", "m08_central_notice_hedge_m07_plaza_hedge",
                 "m08_central_notice_hedge_m07_plaza_shoot")),
        ("m18", ("hk_m11_south_m04_bark", "hk_m11_south_m07_bank_leaf")),
        ("m16", ("m10_west_m04_bark", "m10_west_m07_plaza_hedge", "m10_west_m07_bank_leaf")),
    ):
        roots = roots_from_solids(job, [names[0]], minimum_height=.25)
        if roots:
            group_by_roots(job, key, names, roots, [f"{names[0]}:追加:{i}" for i in range(len(roots))],
                           job.generic["tree" if key == "m16" else "hedge"])
    name = "m10_east_m10_ref_forest_grass"
    for i, xyz in enumerate(job.batch(name).blocks(16)):
        root = xyz.reshape(4, 4, 3)[:, :2].mean((0, 1))
        job.from_old("m16", f"{name}:{i}", job.generic["grass"], root, [(name, i*16, (i+1)*16)])
    screen = "hk_m04_screen_m04_crown"
    for start in range(0, len(job.batch(screen).xyz), 24):
        if not np.isin(job.batch(screen).faces[job.remaining(screen)], np.arange(start, start+24)).all(1).any():
            continue
        xyz = job.batch(screen).xyz[start:start+24]
        root = np.r_[xyz[:, :2].mean(0), xyz[:, 2].min()]
        job.from_old("m02", f"{screen}:{start//24}", job.select("m02"), root, [(screen,start,start+24)])
    for key, names in job.allowed.items():
        if key not in {"m05", "m09"}:
            continue
        for name in names:
            if name.endswith("_back") or "_grass_" not in name:
                continue
            batch = job.batch(name)
            for a, b, xy in blade_roots(batch.blocks(5)):
                if xy is None:
                    stem = batch.xyz[a*5:b*5]
                    root = stem[:2].mean(0)
                    job.from_old(key, f"{name}:{a}:残存1枚", job.generic["grass"], root, [(name,a*5,b*5)])


def recover_residual(job):
    for key, names in job.allowed.items():
        for name in names:
            if name.endswith("_back"):
                continue
            rows = job.remaining(name)
            if not len(rows):
                continue
            xyz = face_points(job, name, rows)
            mid = xyz.mean(1)
            # Both east M10 streams are mixed long batches with independently
            # emitted cards. Group their local footprint at the scale of one
            # tuft, or one shrub for the wood/foliage batches.
            kind = ("vine" if "leaf_sprays" in name or "vine" in name else
                    "shrub" if "sprig" in name or "shrubs" in name or "shrub_stems" in name else
                    "hedge" if "hedge" in name else "grass" if "grass" in name else
                    "tree" if key in {"m01", "m03", "m17"} else "shrub")
            cell = {"vine": .65, "shrub": .95, "grass": .45, "hedge": .8, "tree": 3.}[kind]
            _, group = np.unique(np.floor(mid[:, :2] / cell), axis=0, return_inverse=True)
            job.mark_faces(name, rows)
            job.stats[key].setdefault("residual_batched_triangles", {})[name] = len(rows)
            for i in np.unique(group):
                cluster = xyz[group == i].reshape(-1, 3)
                root = old.base(cluster, limit=.12)
                attachment = kind == "vine" and "leaf_sprays" in name
                if attachment:
                    root = cluster[cluster[:, 2] > cluster[:, 2].max() - .06].mean(0)
                job.fit_source(key, f"{name}:補完:{i}", job.generic[kind], root, cluster, attachment=attachment)
    incomplete = {n: len(job.remaining(n)) for names in job.allowed.values() for n in names
                  if not n.endswith("_back") and len(job.remaining(n))}
    if incomplete:
        raise ValueError(f"処理先のない旧面があります: {incomplete}")


def assemble(job, layout, asset, references):
    print("P11 元形状との対応を読み込み", flush=True)
    old.render_scope(job, layout, references, include_m03=False)
    for name in ("m07_plaza_hedge", "m07_plaza_twig", "m07_plaza_shoot"):
        job.mark_faces(name, job.remaining(name))
    print("P11 仁王門と旧庭の個体を配置", flush=True)
    apply_p06(job)
    gardens(job, asset)
    print("P11 残る旧バッチを個別に配置", flush=True)
    recover_known_batches(job)
    east_plants(job)
    print("P11 未分割の小区画を配置", flush=True)
    recover_residual(job)
    for stats in job.stats.values():
        # P10 emits diagnostic notices before the fallback pass.
        stats.pop("unmapped", None)
