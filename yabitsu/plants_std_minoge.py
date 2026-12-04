"""蓑毛の旧植生ノードと承認済み個体を対応付ける。"""
from collections import defaultdict
from dataclasses import dataclass
import json
import re

import numpy as np
from scipy.spatial.distance import cdist

from . import kn5_patch
from .plants_std_geometry import blade_roots, fit
from .plants_std_kn5_patch import mesh_record

IDS = tuple(f"m{i:02}" for i in (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19))
M3_TEXTURES = {f"m04_img_{i}.dds" for i in (12, 13, 64, 65, 67)} | {"m04_material_086.dds", "m04_material_087.dds"}

# Mixed batches (M04 approved, M07 plaza and M08/M11 structures) need exact material/name guards.
TARGETS = {
    "m01": r"hk_m04_copse_.+_m04_(bark|crown)",
    "m02": r"hk_m04_screen_m04_crown",
    "m03": r"(?:1WALL_)?m04_approved_\d+",
    "m05": r"m07_stream_.+_grass_\d+",
    "m06": r"m07_stream_.+_shrubs_\d+",
    "m07": r"m07_stream_up_left_sedges",
    "m08": r"m07_woodland_(?:shrubs_\d+|crowns|twigs)|hk_m07_woodland_m04_bark",
    "m09": r"m07_roadside_(?:shrubs|grass)_\d+",
    "m10": r"m07_plaza_(?:hedge|twig|shoot|wood|broad|pine|tree_twig)",
    "m11": r"m07_nio_verge_shrubs_\d+",
    "m12": r"m08_(?:south_tree|bridge_tree|h08_garden_tree)_\d+",
    "m13": r"hk_m08_(?:vine_stems|north_undergrowth|south_bushes|south_woodland|north)_m04_(?:bark|crown)|"
           r"hk_m08_south_woodland_m07_woodland_canopy|m08_(?:vine_leaves|north_undergrowth_leaf|south_bush_leaves|"
           r"south_woodland_twigs|central_fork_shrubs_m04_bark|central_fork_shrubs_m07_bank_leaf)",
    "m14": r"m09_gate_plant_(?:m04_bark|m07_bank_leaf)|m09_warehouse_(?:m04_bark|m07_bank_leaf|m07_plaza_hedge)",
    "m16": r"m10_forest_(?:stems|m10_ref_forest_(?:grass|sprig))|m10_west_(?:m04_bark|m07_plaza_hedge|m07_bank_leaf)",
    "m17": r"m11_central_(?:broadleaf_(?:\d+|crowns|twigs)|hedges|stems)",
    "m18": r"hk_m11_north_(?:m04_bark|m11_north_bamboo)|m11_north_leaves_(?:m11_north_bamboo_leaf|m10_ref_forest_sprig)|"
           r"hk_m11_south_(?:m04_bark|m04_material_172|m07_bank_leaf)",
    "m19": r"m12_north_corner_(?:m10_ref_forest_sprig|m07_plaza_tree_twig)",
}
TARGETS = {key: re.compile(pattern) for key, pattern in TARGETS.items()}


def targets(flat):
    found = {key: [] for key in IDS}
    for node in flat.nodes.values():
        if not node.sphere:
            continue
        for key, regex in TARGETS.items():
            if regex.fullmatch(node.name.removesuffix("_back")):
                if key != "m03" or flat.diffuse_textures[node.material] in M3_TEXTURES:
                    found[key].append(node.name)
                break
    return found


@dataclass
class Plant:
    number: int
    root: np.ndarray
    label: str
    group: int
    xyz: np.ndarray
    uv: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    textures: np.ndarray


def approved_models(asset, keys=IDS):
    folder = asset / "export"
    catalog = json.loads((folder / "models.json").read_text())
    result = {}
    for entry in catalog["models"]:
        key = entry["name"]
        if key not in keys:
            continue
        origin = np.array(entry.get("sample_origin_blender", catalog["sample_origin_blender"]))
        with np.load(folder / entry["npz"]) as data:
            textures = np.full(len(data["faces"]), (folder / entry["texture"]).resolve(), dtype=object)
            for part in entry.get("parts", ()):
                if "texture" in part:
                    textures[part["face_start"]:part["face_end"]] = (folder / part["texture"]).resolve()
            plants = []
            for number, item in enumerate(entry["individuals"]):
                start, end = item["start"], item["end"]
                used, remap = np.unique(data["faces"][start:end], return_inverse=True)
                plants.append(Plant(number, np.asarray(item["root"]) + origin,
                                    item.get("label", "広葉樹" if item["bark"] else "切り出し端の枝葉")
                                    if key == "m01" else item["label"],
                                    item.get("group", 0), data["verts"][used] + origin, data["uvs"][used],
                                    data["normals_blender"][used], remap.reshape(-1, 3), textures[start:end]))
        result[key] = entry, plants
    return result


def base(points, *, limit=.025):
    lowest = points[:, 2].min()
    return np.r_[np.unique(points[points[:, 2] < lowest + limit, :2], axis=0).mean(0), lowest]


def cylinder(points):
    root = points[::4].mean(0)
    tip = points[3::4].mean(0)
    return root if root[2] <= tip[2] else tip


class Batch:
    def __init__(self, flat, name):
        self.node = flat.nodes[name]
        v, self.faces = self.node.mesh(flat.data)
        self.xyz = kn5_patch.world_vertices(v)
        self.used = np.zeros(len(v), bool)
        self.used[self.faces] = True

    def span(self, start, end):
        return self.xyz[start:end][self.used[start:end]]

    def blocks(self, stride):
        if len(self.xyz) % stride:
            raise ValueError(f"{self.node.name}: {len(self.xyz)} 頂点を {stride} 頂点に分けられません")
        return self.xyz.reshape(-1, stride, 3)


class Placement:
    def __init__(self, flat, site, asset, allowed):
        self.flat, self.site, self.allowed = flat, site, allowed
        self.models = approved_models(asset)
        self.batches = {}
        self.remove = defaultdict(list)
        self.face_remove = {}
        self.collision_additions = {}
        self.parts = defaultdict(list)
        self.stats = {key: {"accepted": [], "rejected": [], "unmapped": [],
                            "approved_triangles": self.models[key][0].get("triangles"),
                            "sample_before_triangles": self.models[key][0].get("before_triangles", 970),
                            "input_groups": self.models[key][0].get("input_groups"),
                            "sample_origin_blender": self.models[key][0].get(
                                "sample_origin_blender", [793.7439173380534, -1315.5410257975261, 320.8612365722656]),
                            "target_nodes": allowed[key]} for key in IDS}

    def batch(self, name):
        if name not in self.batches:
            self.batches[name] = Batch(self.flat, name)
        return self.batches[name]

    def select(self, key, label=None, group=None):
        return [p for p in self.models[key][1] if (label is None or p.label == label)
                and (group is None or p.group == group)]

    def check(self, key, name, stock, root, old, *, direct=False, attachment=False):
        root = np.asarray(root, dtype=float)
        z = float(root[2]) if attachment else self.site.ground(root[None, :2])[0]
        if not np.isfinite(z) or (not attachment and abs(z - root[2]) > .85):
            self.stats[key]["rejected"].append({"id": name, "root": [float(v) if np.isfinite(v) else None for v in root], "reason": ["接地面を特定できず"]})
            return None
        at = np.r_[root[:2], z]
        if direct:
            xyz, normals = stock.xyz + (at - stock.root), stock.normals
            yaw = 0.
        else:
            if not len(old):
                raise ValueError(name)
            width, height = np.ptp(old[:, :2], axis=0), old[:, 2].max() - root[2]
            if min(*width, height) < .045:
                self.stats[key]["rejected"].append({"id": name, "root": root.tolist(), "reason": ["元の幅・高さを特定できず"]})
                return None
            # Start with a different yaw for each tree. Check other rotations at the
            # same root, old width/depth and height when the first one crosses paving.
            for index in range(8):
                yaw = (len(self.stats[key]["accepted"]) * 2.399963 + index * np.pi / 4) % (2 * np.pi)
                xyz, normals = fit(stock.xyz, stock.normals, stock.root, at, width, height, yaw)
                if not self.site.conflicts(xyz, stock.faces):
                    break
        conflicts = self.site.conflicts(xyz, stock.faces)
        if conflicts:
            self.stats[key]["rejected"].append({"id": name, "root": root.tolist(), "reason": sorted(conflicts)})
            return None
        return xyz, normals, {"id": name, "root": at.tolist(), "old_root": root.tolist(),
                              "root_gap_m": None if attachment else float(at[2] - z),
                              "root_shift_z_m": float(at[2] - root[2]), "approved_individual": stock.number,
                              "mode": "sample" if direct else "fit", "yaw_rad": yaw, "attachment": attachment}

    def accept(self, key, stock, checked, blocks):
        xyz, normals, record = checked
        self.stats[key]["accepted"].append(record)
        self.parts[key].append((stock, xyz, normals))
        for name, start, end in blocks:
            self.remove[key, name].append((start, end))

    def place(self, key, name, stock, root, blocks, *, attachment=False, direct=False):
        visible = [self.batch(n).span(i, j) for n, i, j in blocks]
        if not any(len(v) for v in visible):
            return
        checked = self.check(key, name, stock, root, np.concatenate(visible), direct=direct, attachment=attachment)
        if checked:
            self.accept(key, stock, checked, blocks)

    def from_old(self, key, name, stock, root, blocks, *, sample_radius=.09, attachment=False):
        visible = [self.batch(n).span(i, j) for n, i, j in blocks]
        if not any(len(v) for v in visible):
            return
        xyz = np.concatenate(visible)
        eligible = [p for p in stock if "切り出し端" not in p.label]
        if not eligible:
            return
        distances = np.linalg.norm(np.array([p.root for p in eligible]) - root, axis=1)
        closest = distances.argmin()
        if distances[closest] > sample_radius:
            target = np.r_[np.ptp(xyz[:, :2], axis=0), xyz[:, 2].max() - root[2]]
            sizes = np.array([np.r_[np.ptp(p.xyz[:, :2], axis=0), p.xyz[:, 2].max() - p.root[2]]
                              for p in eligible])
            closest = np.linalg.norm(np.log(np.maximum(sizes, .03) / np.maximum(target, .03)), axis=1).argmin()
        self.place(key, name, eligible[closest], root, blocks, attachment=attachment)

    def strides(self, key, names, strides, root_fn, *, label=None, group=None, attachment=False):
        blocks = [self.batch(name).blocks(stride) for name, stride in zip(names, strides, strict=True)]
        stock = self.select(key, label, group)
        for index, vertices in enumerate(zip(*blocks, strict=True)):
            self.from_old(key, f"{names[0]}:{index}", stock, root_fn(*vertices),
                          [(name, index * stride, (index + 1) * stride)
                           for name, stride in zip(names, strides, strict=True)], attachment=attachment)

    def whole(self, key, name):
        return name, 0, len(self.batch(name).xyz)

    def edits(self):
        edits = {}
        for key, name in dict.fromkeys([*self.remove, *self.face_remove]):
            spans = self.remove[key, name]
            for target in (name, name + "_back"):
                if target not in self.flat.nodes:
                    continue
                if target not in self.allowed[key] or target in edits:
                    raise ValueError(f"対象外または重複したノード: {target}")
                work = self.batch(target)
                vertex = np.zeros(len(work.xyz), bool)
                for a, b in spans:
                    vertex[a:b] = True
                membership = vertex[work.faces]
                if np.any(membership.any(1) != membership.all(1)):
                    raise ValueError(f"{target}: 個体境界を横断する面")
                take = membership.all(1)
                reference = self.face_remove.get((key, name))
                if reference is not None:
                    front = self.batch(name)
                    if not np.array_equal(front.xyz, work.xyz):
                        raise ValueError(f"{target}: 表裏で頂点が異なります")
                    picked = front.faces[reference] if reference.ndim == 1 else reference
                    code = lambda f: np.sort(f, axis=1).astype(np.uint64) @ np.array([1, 65536, 65536**2], dtype=np.uint64)
                    signatures = code(picked)
                    if not np.isin(signatures, code(front.faces)).all():
                        raise ValueError(f"{name}: 元の三角形が参照と異なります")
                    take |= np.isin(code(work.faces), signatures)
                if take.any():
                    node = work.node
                    remaining = work.faces[~take]
                    edits[target] = kn5_patch.indices_payload(self.flat, node, remaining)
                    # Entire 1WALL node: retaining its name keeps the collision
                    # surface setting. Partial replacement keeps the same surface
                    # type via a separately named invisible copy of its original faces.
                    if target.startswith("1WALL_"):
                        name_hidden = target if not len(remaining) else target + "_p10_collision"
                        invisible = kn5_patch.invisible_mesh(self.flat, node, work.faces[take], name_hidden)
                        if len(remaining):
                            self.collision_additions[name_hidden] = invisible
                        else:
                            edits[target] = invisible
                    self.stats[key].setdefault("removed_triangles", {})[target] = int(take.sum())
        return edits

    def encode(self, materials):
        additions = {}
        for key, plants in self.parts.items():
            for texture, material in materials.items():
                current, count, number = [], 0, 0

                def flush(items, index):
                    xyz, normals, uv, faces = zip(*items, strict=True)
                    offsets = np.cumsum([0, *[len(p) for p in xyz[:-1]]])
                    triangles = np.concatenate([f + offset for f, offset in zip(faces, offsets, strict=True)])
                    name = f"plants_{key}_{texture.stem}_{index:02d}"
                    additions[name] = mesh_record(name, np.concatenate(xyz), np.concatenate(normals),
                                                  np.concatenate(uv), triangles, material,
                                                  shadows=key not in {"m05", "m06", "m07", "m09", "m11"})
                    self.stats[key]["new_triangles"] = self.stats[key].get("new_triangles", 0) + len(triangles)

                for stock, xyz, normals in plants:
                    faces = stock.faces[stock.textures == texture]
                    if not len(faces):
                        continue
                    used, remap = np.unique(faces, return_inverse=True)
                    if count + len(used) > 60000:
                        flush(current, number)
                        number += 1
                        current, count = [], 0
                    current.append((xyz[used], normals[used], stock.uv[used], remap.reshape(-1, 3)))
                    count += len(used)
                if current:
                    flush(current, number)
        return additions


def copse(job):
    key = "m01"
    stock = job.select(key, "広葉樹")
    for bark in (n for n in job.allowed[key] if n.endswith("_bark")):
        crown = bark.removesuffix("bark") + "crown"
        stems = job.batch(bark).blocks(20)
        xyz = job.batch(crown).xyz
        centers_z = xyz.reshape(-1, 4, 3).mean(1)[::3, 2]
        bottom = stems[:, :, 2].min(1) + .012
        top = stems[:, :, 2].max(1)
        tree_tops = bottom + (top - bottom) * .86 / .73
        starts = [0]
        for z in tree_tops[1:]:
            previous = starts[-1]
            match = [i for i in (previous + 3, previous + 5)
                     if i < len(centers_z) and abs(centers_z[i] - z) < .001]
            if len(match) != 1:
                job.stats[key]["unmapped"].append({"nodes": [bark, crown], "reason": "幹と樹冠の順序が一致しない"})
                break
            starts.append(match[0])
        if len(starts) != len(stems):
            continue
        ends = [*starts[1:], len(xyz) // 12]
        for i, (stem, a, b) in enumerate(zip(stems, starts, ends, strict=True)):
            job.from_old(key, f"{bark}:{i}", stock, cylinder(stem),
                         [(bark, i * 20, (i + 1) * 20), (crown, a * 12, b * 12)])


def screens(job, layout):
    from scipy.optimize import linear_sum_assignment

    key, name = "m02", "hk_m04_screen_m04_crown"
    stock = job.select(key)
    xyz = job.batch(name).blocks(24)
    centers = xyz.mean(1)
    corridors = (
        (-47.5, -16.5, -5.1), (-41., -18., -6.45), (-4., 24., -5.6),
        (39., 55., -5.3), (11.5, 28.6, 5.1), (138.5, 147., -5.1),
        (161., 181., -5.75), (122., 133.5, -5.5), (226., 275., -5.8),
        (226., 269., 6.1), (151., 159., -6.75),
    )
    candidates = np.concatenate([layout.at(layout.samples(a, b, step=.83), d) for a, b, d in corridors])
    distance = cdist(centers[:, :2], candidates)
    row, column = linear_sum_assignment(distance)
    for i, j in zip(row, column, strict=True):
        if not job.batch(name).used[i * 24:(i + 1) * 24].any():
            continue
        x, y = candidates[j]
        if distance[i, j] > .50 or np.count_nonzero(distance[i] < .45) > 1:
            job.stats[key]["unmapped"].append({"nodes": [name], "unit": int(i), "reason": "株元候補が一意に決まらない"})
            continue
        z = job.site.ground([[x, y]])[0]
        job.from_old(key, f"{name}:{i}", stock, [x, y, z], [(name, i * 24, (i + 1) * 24)])


def grass(job, key, name):
    stock = job.select(key, "河岸の長草")
    batch = job.batch(name)
    for a, b, xy in blade_roots(batch.blocks(5)):
        if xy is None:
            job.stats[key]["unmapped"].append({"nodes": [name], "unit": a, "reason": "残った1枚の葉から株元を復元できず"})
            continue
        z = job.site.ground(xy[None])[0]
        job.from_old(key, f"{name}:{a}", stock, [*xy, z], [(name, a * 5, b * 5)])


def sedges(job):
    key, name = "m07", "m07_stream_up_left_sedges"
    cards = job.batch(name).blocks(4)
    roots = cards[:, :2, :2].mean(1)
    splits = np.r_[0, np.flatnonzero(np.linalg.norm(np.diff(roots, axis=0), axis=1) > .0002) + 1, len(cards)]
    for a, b in zip(splits[:-1], splits[1:], strict=True):
        root = np.r_[roots[a:b].mean(0), cards[a:b, :2, 2].mean()]
        job.from_old(key, f"{name}:{a}", job.select(key), root, [(name, a * 4, b * 4)])


def shrubs(job, key, name):
    for i, vertices in enumerate(job.batch(name).blocks(28)):
        # Original _plants() has seven random leaf cards per shrub.
        root = np.r_[vertices[:, :2].mean(0), vertices[:, 2].min()]
        label = "河畔の低木とつる" if key == "m09" else None
        job.from_old(key, f"{name}:{i}", job.select(key, label), root, [(name, i * 28, (i + 1) * 28)])


def local_trees(job, key, names, label):
    stock = job.select(key, label)
    for name in names:
        batch = job.batch(name)
        root = base(batch.xyz)
        job.from_old(key, name, stock, root, [job.whole(key, name)])


def whole_meshes(job, key, names, plants, *, by_foot=False):
    # Accept independent plants when the old triangles can be assigned to
    # individuals by position within the verified part of the old mesh.
    roots = np.array([p.root for p in plants])
    for p in plants:
        result = job.check(key, f"{names[0]}:{p.number}", p, p.root, None, direct=True)
        if result:
            job.accept(key, p, result, [])
    accepted_ids = {row["approved_individual"] for row in job.stats[key]["accepted"]}
    good = np.array([p.number in accepted_ids for p in plants])
    for name in names:
        batch = job.batch(name)
        if good.all():
            job.remove[key, name].append((0, len(batch.xyz)))
        else:
            # A shared vertex can belong to triangles on both sides of the
            # boundary. Keep whole original triangles when their owner failed.
            triangles = batch.xyz[batch.faces]
            anchors = triangles[np.arange(len(triangles)), triangles[:, :, 2].argmin(1)] if by_foot else triangles.mean(1)
            choice = cdist(anchors[:, :2], roots[:, :2]).argmin(1)
            job.face_remove[key, name] = np.flatnonzero(good[choice])


def render_scope(job, layout, references, *, include_m03=True):
    copse(job)
    screens(job, layout)
    for key in ("m05", "m06", "m09", "m11"):
        for name in job.allowed[key]:
            if name.endswith("_back"):
                continue
            if "_grass_" in name:
                grass(job, key, name)
            else:
                shrubs(job, key, name)
    sedges(job)

    key = "m08"
    job.strides(key, ("hk_m07_woodland_m04_bark", "m07_woodland_crowns", "m07_woodland_twigs"),
                (20, 216, 112), lambda w, *_: cylinder(w))
    # The separate shrubs are planted in a much broader river-bank belt than
    # the approved M08 grove. Use the approved M08 skirt area only where a
    # low-growing individual can be extracted independently.
    job.stats[key]["unmapped"].append({"nodes": ["m07_woodland_shrubs_0", "m07_woodland_shrubs_0_back"],
        "reason": "単独の低木に対応する承認済み個体がなく、林冠と一体の23本のみ収録"})

    key = "m12"
    local_trees(job, key, [n for n in job.allowed[key] if not n.endswith("_back")], "広葉樹")
    mixed_batches(job, references, include_m03=include_m03)


def p10_gardens(job, references):
    key = "m03"
    # P02 provides an intact garden and a second, separately clipped garden.
    garden = ["m04_approved_224", "m04_approved_228", "m04_approved_229", "m04_approved_235"]
    crop = ["m04_approved_263", "m04_approved_265", "m04_approved_267"]
    plants = job.select(key)
    split = -1338.8
    whole_meshes(job, key, garden[1:3], [p for p in plants if p.label == "庭の下草"], by_foot=True)
    shrubs = [p for p in plants if p.root[1] >= split and p.label == "庭の刈り込み"]
    checked = [job.check(key, f"{garden[0]}:{p.number}", p, p.root, None, direct=True) for p in shrubs]
    if all(checked):
        for p, result in zip(shrubs, checked, strict=True):
            job.accept(key, p, result, [])
        for name in (garden[0], garden[3]):
            _, start, end = job.whole(key, name)
            job.remove[key, name].append((start, end))
    else:
        job.stats[key]["unmapped"].append({"nodes": [garden[0], garden[3]],
            "reason": "刈り込みの葉が一体で、条件を満たさない株の葉を残すため全体を保持"})
    # Per-part reference face arrays preserve the vertex indexing of the three
    # clipped nodes. Only these faces can be attributed to the second garden.
    with np.load(references / "m03.npz") as sample:
        ids = [4, 5, 6]
        for name, part in zip(crop, ids, strict=True):
            batch = job.batch(name)
            expected = kn5_patch.world_vertices(sample[f"v{part}"])
            if not np.allclose(batch.xyz, expected, atol=.0001, rtol=0):
                raise ValueError(f"M3 の切り出し元が異なります: {name}")
        sub = [p for p in plants if p.root[1] < split]
        checked = [job.check(key, f"{crop[0]}:{p.number}", p, p.root, None, direct=True) for p in sub]
        if all(checked):
            for p, result in zip(sub, checked, strict=True):
                job.accept(key, p, result, [])
            for name, part in zip(crop, ids, strict=True):
                job.face_remove[key, name] = sample[f"f{part}"].copy()
        else:
            job.stats[key]["unmapped"].append({"nodes": crop, "reason": "一部個体が接地・離隔条件を満たせず、切り出し区画を保持"})
    job.stats[key]["unmapped"].append({"nodes": [n for n in job.allowed[key] if
        n.removesuffix("_back") not in {*garden, *crop}], "reason": "混合材質の他区画で個体の根元・部位対応を確認できず"})

def mixed_batches(job, references, *, include_m03=True):
    if include_m03:
        p10_gardens(job, references)

    key = "m10"
    whole_meshes(job, key, [f"m07_plaza_{n}" for n in ("hedge", "twig", "shoot")],
                 job.select(key, "折り返し場のツツジ"))
    wood = "m07_plaza_wood"
    sequence = ("broad", "pine", "pine", "tree_twig", "broad", "tree_twig", "pine", "broad")
    for i, leaf in enumerate(sequence):
        name = f"m07_plaza_{leaf}"
        j = sequence[:i].count(leaf)
        root = job.batch(wood).xyz[i*1056:i*1056+24:4].mean(0)
        label = "仕立てた松" if leaf == "pine" else "広場の庭木"
        job.from_old(key, f"{wood}:{i}", job.select(key, label), root,
                     [(wood, i*1056, (i+1)*1056), (name, j*208, (j+1)*208)])

    key = "m13"
    job.strides(key, ("hk_m08_north_undergrowth_m04_bark", "m08_north_undergrowth_leaf"),
                (20, 28), lambda w, _: cylinder(w), group=2)
    job.strides(key, ("m08_central_fork_shrubs_m04_bark", "m08_central_fork_shrubs_m07_bank_leaf"),
                (20, 96), lambda w, _: cylinder(w), group=3)
    job.strides(key, ("hk_m08_south_bushes_m04_bark", "m08_south_bush_leaves"),
                (16, 36), lambda w, _: cylinder(w), label="道側の長草と低木")
    bark, leaves = "hk_m08_vine_stems_m04_bark", "m08_vine_leaves"
    for i, (a, b, width, label) in enumerate([(20*i, 140*i, 20, "橋ぎわのつるの垂れ幕") for i in range(31)] +
                     [(620+24*i, 4340+160*i, 24, "林床の草と低木") for i in range(12)]):
        bs = [(bark, a, a+width), (leaves, b, b + (140 if width == 20 else 160))]
        job.from_old(key, f"{bark}:{i}", job.select(key, label), cylinder(job.batch(bark).xyz[a:a+width]), bs)
    south_woodland = ("hk_m08_south_woodland_m04_bark", "hk_m08_south_woodland_m07_woodland_canopy",
                      "m08_south_woodland_twigs")
    # The six lower branches per tree are emitted immediately after each
    # m08_south_tree_N, and have the same root as its main trunk.
    widths = (120, 1200, 192)
    for i, name in enumerate(south_woodland):
        if len(job.batch(name).xyz) != widths[i] * 7:
            raise ValueError(f"南の木の下枝と幹の順序を確認できません: {name}")
    for i in range(7):
        trunk = job.batch(f"m08_south_tree_{i}")
        job.from_old(key, f"{south_woodland[0]}:{i}", job.select(key, "林縁の低い枝とつる"),
                     base(trunk.xyz), [(n, i*w, (i+1)*w) for n, w in zip(south_woodland, widths, strict=True)])
    job.stats[key]["unmapped"].append({"nodes": ["hk_m08_north_m04_bark", "hk_m08_north_m04_crown"],
        "reason": "北の駐車場わきの独立した若木に対応する承認個体を確認できず"})

    key = "m14"
    bark, leaf = "m09_gate_plant_m04_bark", "m09_gate_plant_m07_bank_leaf"
    a = b = 0
    for i, branches in enumerate([6, 6, 6, 10, 10, 10, 10, 10, 10, 10, 10]):
        shoots = int(i in (4, 7))
        aw = 20 * (branches + shoots)
        bw = 160 * branches + 156 * shoots
        root = cylinder(job.batch(bark).xyz[a:a+20])
        job.from_old(key, f"{bark}:{i}", job.select(key, group=0), root,
                     [(bark, a, a+aw), (leaf, b, b+bw)])
        a, b = a+aw, b+bw
    if a != len(job.batch(bark).xyz) or b != len(job.batch(leaf).xyz):
        raise ValueError("M14 の門の枝数が旧バッチと異なります")
    job.strides(key, ("m09_warehouse_m04_bark", "m09_warehouse_m07_plaza_hedge", "m09_warehouse_m07_bank_leaf"),
                (24, 276, 108), lambda w, *_: cylinder(w), group=1)

    key = "m16"
    job.strides(key, ("m10_forest_stems", "m10_forest_m10_ref_forest_sprig"),
                (36, 32), lambda w, _: w.reshape(-1, 3, 3)[:, :2].mean((0, 1)), label="林床のつるとシダ")
    name = "m10_forest_m10_ref_forest_grass"
    job.strides(key, (name,), (12,), lambda v: v.reshape(3, 4, 3)[:, :2].mean((0, 1)), label="林床から垂れる長草")
    west = ("m10_west_m04_bark", "m10_west_m07_plaza_hedge", "m10_west_m07_bank_leaf")
    # M10 emits 25 rooted shrubs followed by eight crowns at the branch tips
    # of two trees. The first 25 use fixed 20/171/72 vertex records.
    for i in range(25):
        blocks = [(n, i*w, (i+1)*w) for n, w in zip(west, (20, 171, 72), strict=True)]
        w = job.batch(west[0]).xyz[i*20:(i+1)*20]
        job.from_old(key, f"{west[0]}:{i}", job.select(key, group=0), cylinder(w), blocks)
    job.stats[key]["unmapped"].append({"nodes": list(west),
        "reason": "二本の大木と枝先の刈り込み8房は、承認済みの西の低い生け垣と対応せず保持"})

    key = "m17"
    crowns, twigs = "m11_central_broadleaf_crowns", "m11_central_broadleaf_twigs"
    for i in range(9):
        name = f"m11_central_broadleaf_{i}"
        blocks = [job.whole(key, name)]
        if i >= 2:
            # M12 removed the initial seven corner lobes; its vertex records
            # are retained. Each bank tree follows with four lobes.
            blocks.extend([(crowns, 924 + (i-2)*288, 924 + (i-1)*288),
                           (twigs, 224 + (i-2)*80, 224 + (i-1)*80)])
        root = base(job.batch(name).xyz)
        job.from_old(key, name, job.select(key, "中央の広葉樹"), root, blocks)

    job.strides(key, ("m11_central_stems", "m11_central_hedges"), (18, 32),
                lambda w, _: w.reshape(-1, 3, 3)[:, :2].mean((0, 1)), label="石垣沿いのツツジ類")

    key = "m18"
    job.strides(key, ("hk_m11_north_m11_north_bamboo", "m11_north_leaves_m11_north_bamboo_leaf"),
                (28, 36), lambda w, _: w[:16:4].mean(0), group=1)
    south = ("hk_m11_south_m04_bark", "hk_m11_south_m04_material_172")
    for i in range(7):
        a, b = i * 544, i * 792
        root = job.batch(south[0]).xyz[a:a + 32:4].mean(0)
        job.from_old(key, f"{south[0]}:{i}", job.select(key, group=0), root,
                     [(south[0], a, a + 544), (south[1], b, b + 792)])
    job.stats[key]["unmapped"].append({"nodes": ["hk_m11_north_m04_bark", "m11_north_leaves_m10_ref_forest_sprig",
        "hk_m11_south_m07_bank_leaf", south[0]], "reason": "竹・仕立て木と異なる低木は承認個体の対応が未確認"})

    key = "m19"
    plants = job.select(key)
    # Seven branch tips follow the positions in M12, where they attach to the
    # crowns of the adjacent M17 broadleaf trees rather than to the ground.
    leaves = "m12_north_corner_m10_ref_forest_sprig"
    twigs = "m12_north_corner_m07_plaza_tree_twig"
    for i, p in enumerate(plants):
        if i < 38:
            blocks = [(leaves, i*32, (i+1)*32)]
        else:
            j = i - 38
            blocks = [(leaves, (304+18*j)*4, (304+18*(j+1))*4),
                      (twigs, j*12, (j+1)*12)]
        job.place(key, f"{leaves}:{i}", p, p.root, blocks,
                  direct=True, attachment=i >= 38)
