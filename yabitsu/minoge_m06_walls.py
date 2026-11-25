"""Surveyed Minoge wall faces and the two terrain breaklines along each wall."""

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from . import geo


# These pairings follow the shared M03 survey stations, materials and reference photos.
SUPPORTS = {
    "east_low": ("east_mesh",),
    "east_drive_return": ("east_return_mesh", "east_mesh"),
    "east_high": ("east_mesh", "east_white_a"),
    "east_old": ("east_black", "east_white_b"),
    "west_hedge": ("west_garden1",),
    "west_red": ("west_garden2",),
    "west_gatefoot": ("west_plaster",),
    "parking_low": ("parking_pipe",),
    "parking_rear": ("parking_block",),
}
WALL_SUPPORTED = {"m03_g_" + part for group in SUPPORTS.values() for part in group}


def survey_pairs(row, vertices, origin):
    profile = np.asarray(row["wall_profile_lat_lon_height_m"])
    xy = np.column_stack(geo.to_local(*profile[:, :2].T))
    # The M03 profile lat/lon and its mesh use slightly different EN frames.
    # Both ends of each section can be 1.4 m from the geographical station.
    # Assign vertices to their nearest station before choosing high and low.
    xyz = np.unique(vertices[:, :3], axis=0) + origin
    station = np.argmin(np.linalg.norm(xyz[:, None, :2] - xy[None], axis=2), axis=1)
    sections = [xyz[station == i] for i in range(len(xy))]
    if any(len(section) != 2 for section in sections):
        raise ValueError(f"{row['id']}: 石垣の断面頂点を2点ずつ取得できません")
    return np.asarray([section[np.argsort(section[:, 2])] for section in sections])


def interpolate_line(distance, source, xyz):
    return np.column_stack([np.interp(distance, source, values) for values in xyz.T])


def breaklines(row, vertices, origin, parts, layout, ground):
    key = row["id"].removeprefix("m03_g_")
    section = survey_pairs(row, vertices, origin)
    toe, crest = section.transpose(1, 0, 2)
    rail = LineString(crest[:, :2])
    run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(crest[:, :2], axis=0), axis=1))]
    samples = [run, np.arange(0.0, run[-1], 0.36)]
    groups = []
    for name in SUPPORTS.get(key, ()):
        part = parts.get("m03_g_" + name)
        if part is None:
            continue
        feet = part.sites()
        feet = feet[shapely.distance(rail, shapely.points(feet[:, :2])) < 1.7]
        if not len(feet):
            continue
        along = shapely.line_locate_point(rail, shapely.points(feet[:, :2]))
        basis = interpolate_line(along, run, section[:, 1, :2] - section[:, 0, :2])
        basis /= np.linalg.norm(basis, axis=1)[:, None]
        offset = (
            (feet[:, :2] - interpolate_line(along, run, crest[:, :2])) * basis
        ).sum(1)
        # The nearest road-side foot at each post or hedge stem fixes the
        # crest. Allow 44 mm along the surveyed cross-section for continuous soil.
        idx = np.argsort(along)
        clusters = np.split(idx, np.flatnonzero(np.diff(along[idx]) > 0.16) + 1)
        stations = np.array([along[c].mean() for c in clusters])
        side = np.array([offset[c].min() - 0.044 for c in clusters])
        heights = np.array([np.median(feet[c, 2]) + 0.005 for c in clusters])
        groups.append((stations, side, heights))
        samples.append(stations)
    distance = np.unique(np.concatenate(samples))
    bottom = interpolate_line(distance, run, toe)
    top = interpolate_line(distance, run, crest)
    outward = top[:, :2] - bottom[:, :2]
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    for stations, side, heights in groups:
        edge = np.maximum(stations[0] - distance, distance - stations[-1])
        weight = np.clip(1 - np.maximum(edge - 0.16, 0) / 0.85, 0.0, 1.0)
        move = weight * np.interp(distance, stations, side)
        top[:, :2] += move[:, None] * outward
        top[:, 2] += weight * (np.interp(distance, stations, heights) - top[:, 2])
        # Narrow the original batter if needed without folding it over the top.
        width = ((top[:, :2] - bottom[:, :2]) * outward).sum(1)
        bottom[:, :2] -= np.maximum(0.07 - width, 0.0)[:, None] * outward
    # Clipping a sloping face at the gutter can remove its entire toe and
    # leave a visible hole under the stone. Place the complete surveyed
    # cross-section beyond the gutter, including wherever a fence stands.
    for edge, clearance in ((bottom, 0.004), (top, 0.016)):
        exclusion = ground.pavement.buffer(clearance)
        hits = shapely.covers(exclusion, shapely.points(edge[:, :2]))
        if hits.any():
            segments = shapely.shortest_line(
                shapely.points(edge[hits, :2]), exclusion.boundary
            )
            edge[hits, :2] = shapely.get_coordinates(shapely.get_point(segments, 1))
    if key not in ("parking_rear", "east_drive_return"):
        station, lateral = layout.coordinates(bottom[:, :2])
        base = ground.road_z(layout.edges(station, int(np.sign(np.mean(lateral)))))
        verge = shapely.distance(ground.pavement, shapely.points(bottom[:, :2])) < 0.08
        if verge.any():
            near = shapely.get_point(
                shapely.shortest_line(
                    shapely.points(bottom[verge, :2]), ground.pavement.buffer(-0.02)
                ),
                1,
            )
            sample = ground.verge(shapely.get_coordinates(near))
            base[verge] = np.where(np.isfinite(sample), sample, base[verge])
        bottom[:, 2] = np.minimum(top[:, 2] - 0.085, base - 0.04)
    return bottom, top


def photo_walls(around, by_id, layout, ground, names, parts):
    """Build faces only outside immutable road/gutter triangles and inside the M06 scope."""
    origin = np.r_[
        geo.to_local(around["origin"]["lat"], around["origin"]["lon"]),
        around["origin"]["elevation_m"],
    ]
    meshes, areas, wall_samples, table = [], [], [], []
    allowed = layout.scope.difference(ground.pavement)
    for row in around["objects"]:
        if not row.get("wall_profile_lat_lon_height_m"):
            continue
        key = row["id"]
        meta, vertex, _ = by_id[key][0]
        bottom, top = breaklines(row, vertex, origin, parts, layout, ground)
        vertices, faces, samples, heights = [], [], [], []
        for a, b, c, d in zip(bottom[:-1], bottom[1:], top[:-1], top[1:], strict=True):
            for tri in (np.array([a, b, d]), np.array([a, d, c])):
                mask = Polygon(tri[:, :2])
                if mask.area < 1e-9:
                    continue
                clipped = mask.intersection(allowed)
                for region in shapely.get_parts(clipped):
                    if region.geom_type != "Polygon" or region.area < 1e-8:
                        continue
                    areas.append(region)
                    # Clipping can cross a bend in the gutter. Triangulate the
                    # result exactly rather than fanning a concave polygon.
                    sub = shapely.constrained_delaunay_triangles(region)
                    for patch in shapely.get_parts(sub):
                        xy = np.asarray(patch.exterior.coords)[:3]
                        uv = np.linalg.solve(
                            (tri[1:, :2] - tri[0, :2]).T, (xy - tri[0, :2]).T
                        ).T
                        z = tri[0, 2] + uv @ (tri[1:, 2] - tri[0, 2])
                        xyz = np.c_[xy, z]
                        if np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])[2] < 0:
                            xyz = xyz[::-1]
                        start = len(vertices)
                        vertices.extend(xyz)
                        faces.append([start, start + 1, start + 2])
                        samples.extend(xyz)
            if allowed.intersects(LineString([c[:2], d[:2]])):
                heights.extend((c[2] - a[2], d[2] - b[2]))
        if not faces:
            continue
        xyz = np.asarray(vertices)
        toe_line = LineString(bottom[:, :2])
        distance = shapely.line_locate_point(toe_line, shapely.points(xyz[:, :2]))
        run = np.r_[
            0.0, np.linalg.norm(np.diff(bottom[:, :2], axis=0), axis=1).cumsum()
        ]
        # M03 stone() defines UV from cumulative distance along the toe and
        # elevation above it. Match the photographed courses at their original scale.
        repeat = 3.14 if row["wall_texture"].endswith("_rubble.png") else 3.67
        uv = (
            np.c_[distance, xyz[:, 2] - np.interp(distance, run, bottom[:, 2])] / repeat
        )
        meshes.append(
            (
                "1WALL_m06_" + key,
                xyz,
                np.asarray(faces),
                uv,
                names[meta["material"]],
                True,
            )
        )
        wall_samples.append(np.asarray(samples))
        table.append(
            {
                "id": key,
                "height_min_m": float(min(heights, default=0.0)),
                "height_max_m": float(max(heights, default=0.0)),
                "photo": row["photos"],
            }
        )
    return meshes, shapely.union_all(areas), np.vstack(wall_samples), table
