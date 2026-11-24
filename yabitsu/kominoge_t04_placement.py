"""Fit the reviewed rigid objects to surfaces read back from the T02b trial."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely import affinity
from shapely.geometry import MultiPoint, Polygon

from . import config, geo, kn5_patch, s1_roadside
from .kominoge_split import load_features
from .kominoge_stage import MAIN, MODEL, REFERENCE

ASSETS = config.PROJECT_ROOT / "assets/landmarks"
TORII = ASSETS / "kominoge_torii/layout.json"
AROUND = ASSETS / "kominoge_around/layout.json"
WEST = "road_wall_west"
EAST_WALLS = {"road_east_wall_north", "road_east_wall_south"}
TERRACE = "road_shrine_terrace"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def origin():
    return np.asarray(geo.to_local(**read(TORII)["origin"]))


def footprints(triangles):
    shapes = shapely.polygons(triangles[:, :, :2])
    return shapely.union_all(shapes[shapely.area(shapes) > 1e-8], grid_size=.001)


class Height:
    def __init__(self, triangles):
        a, b, c = triangles.transpose(1, 0, 2)
        ab, ac = b - a, c - a
        den = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        valid = np.abs(den) > 1e-9
        self.a, self.ab, self.ac, self.den = a[valid], ab[valid], ac[valid], den[valid]
        self.tree = shapely.STRtree(shapely.polygons(triangles[valid, :, :2]))

    def __call__(self, xy):
        xy = np.atleast_2d(xy)
        out = np.full(len(xy), -np.inf)
        i, j = self.tree.query(shapely.points(xy))
        dx, dy = (xy[i] - self.a[j, :2]).T
        ab, ac = self.ab[j], self.ac[j]
        u = (dx * ac[:, 1] - dy * ac[:, 0]) / self.den[j]
        v = (ab[:, 0] * dy - ab[:, 1] * dx) / self.den[j]
        keep = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001)
        z = self.a[j, 2] + u * ab[:, 2] + v * ac[:, 2]
        np.maximum.at(out, i[keep], z[keep])
        return np.where(np.isfinite(out), out, np.nan)


class Surface:
    """Sample the actual ground triangles, excluding walls and overlays being removed."""

    def __init__(self, track, centers):
        files = s1_roadside.model_files((track / "models_s1_up.ini").read_bytes())
        files = [f for f in files if f in (MAIN, MODEL, "yabitsu_town.kn5")]
        patches = s1_roadside.read_ground(track, files, [centers.mean(0)], radius=95., preview=True)[0]
        with kn5_patch.open_flat(track / MODEL) as flat:
            for node in flat.nodes.values():
                if node.name.startswith(("kominoge_gravel", "kominoge_island_grass",
                                         "t02b_east_field_", "t02_field_west_")):
                    v, f = node.mesh(flat.data)
                    patches.append(s1_roadside.GroundPatch(node.name, "", kn5_patch.world_vertices(v)[f]))
        self.by_type = {}
        for key, predicate in {
            "ground": lambda p: not p.wall and not p.node.startswith(
                ("LINES_", "visual_LINES_", "town_curb_", "t02_")),
            "road": lambda p: p.carriageway or p.node.startswith(("1ROAD_kominoge_00", "1ROAD_kominoge_red")),
            "island": lambda p: p.node.startswith(("kominoge_gravel", "kominoge_island_grass")),
            "west": lambda p: p.node == "1WALL_kominoge_west",
        }.items():
            self.by_type[key] = np.concatenate([p.triangles for p in patches if predicate(p)])
        self.ground = {key: Height(tris) for key, tris in self.by_type.items()}
        routes = self.by_type["road"]
        self.road = footprints(routes)
        self.west = footprints(self.by_type["west"])

    def z(self, xy, kind="ground"):
        return self.ground[kind](xy)


def parts_by_id(parts, arrays):
    result = defaultdict(list)
    for part in parts:
        key = part["key"]
        result[part["id"]].append((part, arrays[key], arrays[key + "_faces"]))
    return result


def toes(parts, row):
    """Lower silhouette of each rigid item and a downward sample through its footprint."""
    vertices = np.concatenate([v[:, :3] for _, v, _ in parts])
    if row["id"] in ("farm_beds_dark", "farm_garden", "farm_west_rows"):
        bare = np.concatenate([v[:, :3] for p, v, _ in parts if p["material"] in ("畑_earth", "畑_mulch")])
        return bare[bare[:, 2] < np.median(bare[:, 2])]
    if row.get("kind") in ("wall", "grass"):
        # The designed slope is already part of these meshes. Use the modeled feet.
        if row["kind"] == "wall":
            points = np.array([n for n, _ in row["section"]])
            a = np.radians(-row["heading"])
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            points[:, :2] = points[:, :2] @ rot.T + [row["east_m"], row["north_m"]]
            points[:, 2] += row["ground_m"]
            mids = (points[:-1] + points[1:]) / 2
            return np.r_[points, mids]
        # The modeled blades use a continuous longitudinal slope. Keep the
        # lowest vertex in each small patch of the strip as a ground sample.
        cells, inverse = np.unique(np.floor(vertices[:, :2] / .5), axis=0, return_inverse=True)
        return vertices[[np.flatnonzero(inverse == i)[vertices[inverse == i, 2].argmin()]
                         for i in range(len(cells))]]
    if row.get("kind") in ("tree", "hedge", "hedge_strip") or row.get("type") in ("tree", "hedge"):
        if row.get("kind") == "tree":
            vertices = vertices[vertices[:, 2] <= vertices[:, 2].min() + .25]
    if row.get("source_group") == "houses":
        low = [v[:, :3] for p, v, _ in parts if p["material"] in ("t03_house_concrete", "t03_house_railwhite")]
        if low:
            vertices = np.concatenate(low)
    threshold = .12 if row.get("source_group") == "houses" else .085
    base = vertices[vertices[:, 2] <= vertices[:, 2].min() + threshold]
    return np.unique(np.round(base, 5), axis=0)


def visible_shape(parts, origin_at, *, solid=False):
    tris = []
    for p, v, f in parts:
        if solid and any(s in p["material"] for s in ("_glass", "_curtain", "_net", "_mesh", "_leaf")):
            continue
        tris.append(v[f, :3] + origin_at)
    triangles = np.concatenate(tris)
    return footprints(triangles), triangles


def ground_fit(surface, samples, translation, *, kind="ground", strip=False):
    points = samples + translation
    heights = surface.z(points[:, :2], kind)
    offset = heights - points[:, 2]
    observed = offset[np.isfinite(offset)]
    if not len(observed):
        raise ValueError(f"設置先の地面が見つかりません: {points.mean(0)}")
    target = (observed.min() + observed.max()) * .5
    if strip:
        target = float(np.median(observed))
    # A small embed at the support prevents the typical numerical hairline.
    dz = target - .02
    gap = dz - observed
    return dz, {"samples": len(samples), "missing": int(len(samples) - len(observed)),
                "clearance_m": [float(gap.min()), float(gap.max())]}


def clearance_shift(outline, road):
    if outline.is_empty or outline.intersection(road).area < .001:
        return np.zeros(2)
    trials = np.arange(0, 360, 5) * np.pi / 180
    directions = np.c_[np.cos(trials), np.sin(trials)]
    for length in np.arange(.025, 2.026, .025):
        for u in directions:
            x, y = u * length
            if affinity.translate(outline, x, y).distance(road) >= .008:
                return u * length
    return np.zeros(2)


def tilt_on_trend(surface, samples, center, translation, enabled, *, kind="ground", strip=False):
    if not enabled or len(samples) < 5:
        return np.eye(3)
    points = samples + translation
    ground = surface.z(points[:, :2], kind)
    good = np.isfinite(ground)
    if good.sum() < 5:
        return np.eye(3)
    v = (samples - center)[good]
    dz = ground[good] - points[good, 2]
    xy = v[:, :2]
    if strip:
        _, _, axes = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        along = xy @ axes[0]
        coeff = np.r_[np.linalg.lstsq(np.c_[along, np.ones(len(v))], dz, rcond=None)[0][0] * axes[0], 0.]
    else:
        coeff = np.linalg.lstsq(np.c_[xy, np.ones(len(v))], dz, rcond=None)[0]
    tilt = np.r_[coeff[1], -coeff[0], 0.]
    angle = np.linalg.norm(tilt)
    limit = np.radians(4. if strip or kind == "island" else 12.)
    if angle > limit:
        tilt *= limit / angle
    return Rotation.from_rotvec(tilt).as_matrix()


def fit(track, by_id):
    anchor = origin()
    base = np.r_[anchor, read(AROUND)["origin"]["ground_altitude_reference_m"]]
    rows = {row["id"]: row for row in read(AROUND)["objects"]}
    tree_rows = read(REFERENCE / "around/trees_table.json")["trees"]
    if {row["id"] for row in tree_rows} - rows.keys():
        raise ValueError("樹木台帳に書き出し対象外の木があります")
    landmarks = read(TORII)["objects"]
    landmarks = {name: {**row, "id": name, "east_m": row["east"], "north_m": row["north"], "ground_m": row["z"]}
                 for name, row in landmarks.items()}
    rows.update(landmarks)
    centers = np.array([[row["east_m"], row["north_m"]] for row in rows.values()]) + anchor
    surface = Surface(track, centers)
    features = load_features()
    island = Polygon(features["island"])
    target = features["torii"][0]
    datum = np.r_[target - [landmarks["torii"]["east_m"], landmarks["torii"]["north_m"]], base[2]]
    # Use the island surface for the whole assembly, preserving the four relative offsets.
    island_toes = {}
    for name, row in landmarks.items():
        island_toes[name] = toes(by_id[name], row)
    all_feet = np.concatenate(list(island_toes.values()))
    pivot = np.array([landmarks["torii"][k] for k in ("east_m", "north_m", "ground_m")])
    rotation_group = tilt_on_trend(surface, all_feet, pivot, datum, True, kind="island")
    datum += pivot - pivot @ rotation_group.T
    shapes = [footprints(np.concatenate([v[f, :3] @ rotation_group.T + datum for _, v, f in by_id[name]]))
              for name in landmarks]
    envelope = shapely.union_all(shapes)
    datum[:2] += clearance_shift(envelope, island.envelope.buffer(.5).difference(island))
    dz, _ = ground_fit(surface, all_feet @ rotation_group.T, datum, kind="island")
    datum[2] += dz

    placements, audit, obstructions = {}, {}, {}
    for name, row in rows.items():
        if name in (WEST, TERRACE):
            continue
        parts = by_id[name]
        feet = island_toes[name] if name in landmarks else toes(parts, row)
        trans = datum.copy() if name in landmarks else base.copy()
        footprint, triangles = visible_shape(parts, trans)
        center = np.array([row["east_m"], row["north_m"], row["ground_m"]])
        rotation = np.eye(3)
        if name in landmarks:
            rotation = rotation_group
            feet = feet @ rotation.T
            if not island.buffer(.005).covers(MultiPoint((feet + trans)[:, :2])):
                raise ValueError(f"島の縁から台がはみ出します: {name}")
            _, detail = ground_fit(surface, feet, trans, kind="island")
            gap = (feet + trans)[:, 2] - surface.z((feet + trans)[:, :2], "island")
            detail["clearance_m"] = [float(np.nanmin(gap)), float(np.nanmax(gap))]
        else:
            if name in ("house_white_rail", "road_hedge_tall", "farm_wire"):
                trans[:2] += clearance_shift(footprint, surface.road)
            west_grass = name.startswith("road_grass_w")
            if west_grass:
                for distance in np.arange(0., 1.51, .05):
                    if np.isfinite(surface.z(feet[:, :2] + trans[:2] - [distance, 0.])).all():
                        trans[0] -= distance
                        break
            tilt = row.get("kind") == "grass" or name.startswith("farm_") or name == "house_white_rail"
            rotation = tilt_on_trend(surface, feet, center, trans, tilt, strip=west_grass)
            feet = (feet - center) @ rotation.T + center
            if name == "farm_wire":
                in_place = np.concatenate([((v[f, :3] - center) @ rotation.T) + center + trans
                                           for _, v, f in parts])
                trans[:2] += clearance_shift(footprints(in_place), surface.road)
            d, detail = ground_fit(surface, feet, trans, strip=west_grass)
            if name in ("farm_beds_dark", "farm_garden", "farm_west_rows"):
                # The bottom of the model furrow is designed to go 16 cm under the soil.
                d -= .16
                detail["clearance_m"] = [x - .16 for x in detail["clearance_m"]]
            trans[2] += d
            trans += center - center @ rotation.T
        triangles = np.concatenate([values[faces, :3] @ rotation.T + trans for _, values, faces in parts])
        footprint = footprints(triangles)
        overlap = footprint.intersection(surface.road)
        west_overlap = footprint.intersection(surface.west)
        if name in landmarks and footprint.difference(island.buffer(.005)).area > .001:
            raise ValueError(f"島の縁から形がはみ出します: {name}")
        nominal = center + base
        center = center @ rotation.T + trans
        detail.update({"name": row["name"], "center": center.tolist(), "delta_m": (center-nominal).tolist(),
                       "tilt_deg": Rotation.from_matrix(rotation).as_rotvec(degrees=True).tolist(),
                       "road_plan_overlap_m2": overlap.area, "west_wall_plan_overlap_m2": west_overlap.area,
                       "z_extent": [float(triangles[:, :, 2].min()), float(triangles[:, :, 2].max())]})
        placements[name] = (rotation, trans)
        audit[name] = detail
        if (row.get("collision") or name in EAST_WALLS or name in landmarks
                or row.get("kind") in ("tree", "hedge", "hedge_strip")
                or name in ("farm_tunnel", "farm_hut", "farm_hoop", "farm_rack")):
            obstructions[name] = (footprint, triangles)
    return rows, placements, audit, surface, obstructions
