"""Ground preparation and footing extensions for the fixed T04 object positions."""
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString

from . import town
from .kominoge_t04_placement import EAST_WALLS, toes

ISLAND = {"torii", "lantern_west", "lantern_east", "stele"}
CROPS = {"farm_west_rows", "farm_garden", "farm_beds_dark"}


def span(values):
    values = np.asarray(values)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("接地を測れない点があります")
    return [round(float(values.min()), 5), round(float(values.max()), 5)]


def bottom_faces(subset):
    """Find horizontal, downward-facing bases of each separately modelled building wing."""
    objects = defaultdict(list)
    for part, v, f in subset:
        objects[part["object"]].append(v[f, :3])
    patches = []
    for triangles in objects.values():
        triangles = np.concatenate(triangles)
        low = triangles[:, :, 2].min()
        base = triangles[triangles[:, :, 2].max(1) <= low + .012]
        if not len(base):
            continue
        area = np.cross(base[:, 1]-base[:, 0], base[:, 2]-base[:, 0])[:, 2]
        polygons = shapely.polygons(base[area < -1e-7, :, :2])
        for p in shapely.get_parts(shapely.union_all(polygons, grid_size=.00001)):
            patches.append((shapely.orient_polygons(p), low))
    return patches


def plane(coordinates, rotation, translation, height):
    normal = rotation[:, 2]
    at = translation + height * normal
    return at[2] - (np.asarray(coordinates) - at[:2]) @ (normal[:2] / normal[2])


def surface_polygon(poly, rotation, translation, height):
    pts = shapely.get_coordinates(poly)
    xyz = np.c_[pts, np.full(len(pts), height)] @ rotation.T + translation
    return shapely.set_coordinates(poly, xyz[:, :2])


def skirt(points, top, ground):
    """Make an extension only at exposed foundation edges."""
    line = LineString(points)
    if line.length < .001:
        return None
    intervals = max(2, int(np.ceil(line.length / .14)) + 1)
    distances = np.unique(np.r_[np.linspace(0., line.length, intervals),
                                np.cumsum(np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1)])])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, distances))
    a = top(xy)
    b = ground(xy) - .012
    keep = np.flatnonzero((a[:-1] > b[:-1] + .017) | (a[1:] > b[1:] + .017))
    if not len(keep):
        return None
    # Collapse the extension where the old foundation is already underground.
    b = np.minimum(a, b)
    v = np.stack((np.c_[xy, a+.001], np.c_[xy, b]), axis=1).reshape(-1, 3)
    f = np.concatenate([2*keep[:, None]+[0, 1, 3], 2*keep[:, None]+[0, 3, 2]])
    uv = np.c_[np.repeat(distances, 2)/2.2, v[:, 2]*.7]
    return v, f, uv


def supports(parts, rows, placements, surface, obstacles):
    """Cut land only within buffered footprints, or support the existing plinth from below."""
    pads, extensions, audit = [], [], {}
    protected = surface.road.buffer(.45).union(surface.west.buffer(.40))
    protected = protected.union(shapely.union_all([obstacles[k][0] for k in EAST_WALLS]).buffer(.27))
    for key, (rotation, translation) in placements.items():
        row = rows[key]
        if key in CROPS or row.get("kind") in {"grass", "hedge_strip", "hedge", "tree"}:
            continue
        if key == "farm_wire":
            continue
        island = key in ISLAND
        ground = surface.ground["island" if island else "ground"]
        subset = parts[key]
        feet = toes(subset, row) @ rotation.T + translation
        style = "masonry"
        if key in EAST_WALLS:
            # The stone model consists of a ruled face. Extend the bottom edge only.
            endpoints = feet[:(len(feet)+1)//2]
            edge = LineString(endpoints[:, :2])
            dz = lambda xy: np.interp(shapely.line_locate_point(edge, shapely.points(xy)),
                                      np.r_[0., np.linalg.norm(np.diff(endpoints[:, :2], axis=0), axis=1).cumsum()],
                                      endpoints[:, 2])
            # Present the new face towards the road, on the west side of the wall.
            ordered = endpoints if endpoints[0, 1] > endpoints[-1, 1] else endpoints[::-1]
            shape = skirt(ordered[:, :2], dz, ground)
            if shape:
                extensions.append((key, shape, subset[0][0]["material"], True))
            audit[key] = (feet, [(feet, "石積み下端の延長", shape)])
            continue
        if key.startswith("farm_"):
            # The pipe arches and reed hut have several feet on the same tilted plane.
            base = shapely.convex_hull(shapely.MultiPoint(feet[:, :2]))
            if key == "farm_rack":
                base = shapely.minimum_rotated_rectangle(base)
            z0 = np.median((feet-translation) @ rotation[:, 2])
            candidates = [(base, z0)]
        else:
            lowest = min(float(v[:, 2].min()) for _, v, _ in subset)
            candidates = [(surface_polygon(poly, rotation, translation, z0), z0)
                          for poly, z0 in bottom_faces(subset) if not island or z0 < lowest+.06]
        actual = []
        for poly, z0 in candidates:
            if poly.is_empty or poly.area < .0001:
                continue
            points = np.asarray(poly.exterior.coords)
            z = plane(points, rotation, translation, z0)
            existing = ground(points)
            if not np.isfinite(existing).all() or np.max(abs(z-existing)) > .95:
                continue  # Eaves and other separately modelled pieces above the footing.
            test_points = shapely.get_coordinates(shapely.line_interpolate_point(
                poly.exterior, np.linspace(0, poly.length, 1 + max(5, int(poly.length / .25)))))
            test = np.c_[test_points, plane(test_points, rotation, translation, z0)]
            margin = .46 + min(.70, float(np.max(abs(z-existing))))
            region = poly.buffer(margin, quad_segs=3)
            can_grade = (not island and key not in {"house_wall_red", "house_white_rail", "road_shrine_stones"}
                         and not region.intersects(protected) and poly.area > .035)
            if can_grade:
                pads.append((key, poly, region, rotation, translation, z0, margin))
                center = np.asarray(poly.representative_point().coords)
                middle = np.c_[center, plane(center, rotation, translation, z0)]
                actual.append((np.r_[test, middle], "敷地を整地", None))
                continue
            if key == "stele" or key.startswith("lantern"):
                style = next(part["material"] for part, _, _ in subset
                             if "footing" in part["object"] or "_plinth_1_" in part["object"])
            elif key == "torii":
                style = subset[0][0]["material"]
            shape = skirt(points, lambda xy: plane(xy, rotation, translation, z0), ground)
            if shape:
                extensions.append((key, shape, style, bool(row.get("collision", True))))
            actual.append((test, "基礎を延長" if shape else "既存の接地", shape))
        audit[key] = (feet, actual)
    return pads, extensions, audit


def pad_meshes(pads, surface):
    """Drape continuous grass transitions around the fixed footing elevations."""
    cut = shapely.union_all([entry[2] for entry in pads])
    ground = surface.ground["ground"]
    expanded = [poly.buffer(.12, quad_segs=3).intersection(region) for _, poly, region, *_ in pads]
    def height(x, y):
        xy = np.c_[x, y]
        points = shapely.points(xy)
        old = ground(xy)
        weight = np.zeros(len(xy))
        target = old.copy()
        for (_, poly, region, rot, trans, z0, margin), flat in zip(pads, expanded, strict=True):
            nearby = shapely.intersects(region, points)
            if not nearby.any():
                continue
            d = shapely.distance(points[nearby], flat)
            amount = np.clip(1-d / (margin-.12), 0, 1)
            amount *= amount*(3.-2.*amount)
            indices = np.flatnonzero(nearby)[amount > weight[nearby]]
            target[indices] = plane(xy[indices], rot, trans, z0) - .009
            weight[nearby] = np.maximum(amount, weight[nearby])
        return old + (target-old)*weight
    meshes = town.grid_drape(cut, height, cell=.28, uv_scale=5.)
    if not all(np.isfinite(v).all() for v, _, _ in meshes):
        raise ValueError("整地の境に地面が見つかりません")
    return cut, meshes


def contact_report(audit, source, target):
    report = {}
    for key, (feet, checks) in audit.items():
        old = source.ground["island" if key in ISLAND else "ground"]
        new = old if key in ISLAND else target
        before = feet[:, 2] - old(feet[:, :2])
        checks = checks or [(feet, "既存の接地", None)]
        same_points, result, legacy_depth = [], [], []
        for points, how, shape in checks:
            same_points.extend(points[:, 2] - old(points[:, :2]))
            difference = points[:, 2] - new(points[:, :2])
            if shape:
                v, faces, _ = shape
                live = np.unique(faces)
                lower = v[live[live % 2 == 1]]
                relief = lower[:, 2] - new(lower[:, :2])
                # Where original masonry already reaches the ground, record its
                # burial separately from the measured height of the new end.
                legacy_depth.extend(difference[difference < 0.])
                uncovered = shapely.distance(shapely.points(points[:, :2]), shapely.MultiPoint(v[::2, :2]))
                if (uncovered > .08).any():
                    raise ValueError(f"{key}: 基礎の確認点が延長した線から外れています")
                result.extend(relief)
            else:
                result.extend(difference)
        if max(result) > .05:
            raise ValueError(f"{key}: 最終的なすき間 {span(result)} m")
        report[key] = {"before_m": span(before), "after_m": span(result), "samples": len(result),
                       "checked_points_before_m": span(same_points),
                       "method": "・".join(sorted({how for _, how, _ in checks}))}
        if legacy_depth:
            report[key]["original_foundation_embedded_m"] = span(legacy_depth)
    return report
