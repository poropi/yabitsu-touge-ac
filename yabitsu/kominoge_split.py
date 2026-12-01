"""Photographic layout of the divided road at Kominoge and its raised island."""
from dataclasses import replace
import json

import numpy as np
import shapely
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import linemerge, substring, unary_union

from . import config, geo
from .branches import ISLAND_H, _island_wall, island_objects
from .crosssection import GUTTER_WIDTH, surface_height
from .split import EDGE_INSET, LINE_W, LIFT, Split
from .town import grid_drape

SURVEY = config.DATA_MANUAL / "kominoge_t02_layout.json"
TREE_ROOT = config.PROJECT_ROOT / "assets/landmarks/trees_light"
STONE_WALL_HEIGHT = 1.55
STONE_WALL_BATTER = .60
WALL_TOE = .75
LANE_WIDTH = 3.0
EXIT_SOUTH_Z, EXIT_JOIN_Z = 2261., 2204.
EXIT_SLOPE = .0168


def load_features(path=SURVEY):
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: np.stack(geo.to_local(*np.asarray(points).T[::-1]), axis=-1)
            for name, points in data["features"].items() if isinstance(points, list) and points}


def taper(values):
    values = np.clip(values, 0., 1.)
    return values * values * (3. - 2. * values)


def survey_x(features, key, z):
    points = features[key]
    order = np.argsort(-points[:, 1])
    return np.interp(z, -points[order, 1], points[order, 0])


def north_exit_center(features, z):
    """Extend the native centre southwards and meet the surveyed island tip."""
    observed = survey_x(features, "centerline_north", z)
    original = 1045.340 + (EXIT_JOIN_Z - z) * EXIT_SLOPE
    island_tip = -features["centerline_north"][:, 1].min()
    return observed + taper((island_tip - z) / 4.) * (original - observed)


def north_exit_edges(features, z, measured=None):
    """Blend each measured pavement edge onto its parallel native extension."""
    edges = []
    for i, (key, join_x, start, end) in enumerate((
        ("road_west_edge", 1041.835, 2257., 2235.),
        ("road_east_edge", 1048.837, 2254., 2240.),
    )):
        observed = survey_x(features, key, z) if measured is None else measured[:, i]
        original = join_x + (EXIT_JOIN_Z - z) * EXIT_SLOPE
        edges.append(observed + taper((start - z) / (start - end)) * (original - observed))
    return np.stack(edges, axis=-1)


def road_height(z, lateral, slope, crown):
    return surface_height(lateral, z, slope, crown)


def calibrated_edge(stations, measured, original, joins):
    stations_raw, widths = measured.T
    station, ind = np.unique(stations_raw, return_index=True)
    observed = PchipInterpolator(station, widths[ind])(np.clip(stations, station[0], station[-1]))
    # Keep the original ribbon at both joins and wherever the photo has no coverage.
    entry, exit = joins
    blend = taper(np.minimum((stations - entry) / 8, (exit - stations) / 8))
    blend *= taper(np.minimum((stations - station[0] + 5) / 5, (station[-1] + 5 - stations) / 5))
    return original + blend * (observed - original)


def polygon(points):
    return orient(Polygon(points).buffer(0), sign=1.)


def paint_line(points, width=LINE_W):
    return LineString(points).buffer(width / 2, cap_style="flat", join_style="round")


def dashes(points, length=.65, pitch=1.55):
    line = LineString(points)
    return unary_union([substring(line, s, min(s + length, line.length)).buffer(
        LINE_W * .65, cap_style="flat") for s in np.arange(.12, line.length, pitch)])


def stripe_parts(area, angle, spacing=1.65, *, reference=None):
    layout = area if reference is None else reference
    center = np.asarray(layout.centroid.coords[0])
    extent = np.linalg.norm(np.subtract(layout.bounds[2:], layout.bounds[:2])) + 2.
    direction = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-direction[1], direction[0]])
    stripes = []
    for offset in np.arange(-extent, extent, spacing):
        p = center + offset * normal
        stripes.append(paint_line([p - direction * extent, p + direction * extent], .33))
    return unary_union(stripes).intersection(area)


def pieces(name, region, z, dz, material, *, cell=1., uv_scale=4.):
    return [(f"{name}_{i:02d}", v, f, uv, material, True)
            for i, (v, f, uv) in enumerate(grid_drape(region, z, dz, cell=cell, uv_scale=uv_scale))]


class RoadGround:
    def __init__(self, sec, rows):
        self.sec = sec
        self.rows = rows
        self.stations = sec.s[rows]
        self.xy = np.c_[sec.x[rows], sec.y[rows]]
        self.center = LineString(self.xy)

    def coordinates(self, x, y):
        points = np.column_stack((np.atleast_1d(x).ravel(), np.atleast_1d(y).ravel()))
        s = self.stations[0] + shapely.line_locate_point(self.center, shapely.points(points))
        pos, normal = self.frame(s)
        lateral = np.einsum("ij,ij->i", points - pos, normal)
        return s, lateral

    def frame(self, stations):
        s = self.sec.s
        h = np.interp(stations, self.stations, np.unwrap(self.sec.heading[self.rows]))
        x, y = (np.interp(stations, s, a) for a in (self.sec.x, self.sec.y))
        return np.column_stack((x, y)), np.column_stack((-np.sin(h), np.cos(h)))

    def z(self, x, y):
        s, lateral = self.coordinates(x, y)
        sec = self.sec
        z, slope, crown = (np.interp(s, sec.s, array) for array in (sec.z, sec.slope, sec.crown))
        return road_height(z, lateral, slope, crown).reshape(np.shape(np.atleast_1d(x)))


class KominogeSplit:
    """Locally replace the OSM-buffer surface using surveyed features and existing end rows."""

    def __init__(self, old, features):
        self.sec = sec = old.sec
        self.spec = old.spec
        self.end_rows = a, b = old.end_rows
        self.main_skip = old.main_skip
        self.window = old.window
        self.features = features
        self.ground = RoadGround(sec, slice(a, b + 1))
        self.station = np.linspace(sec.s[a], sec.s[b], 2 * (b - a) + 1)
        self.center, self.normal = self.ground.frame(self.station)
        joins = self.station[[0, -1]]
        w, e = [np.column_stack(self.ground.coordinates(*features[key].T))
                for key in ("road_west_edge", "road_east_edge")]
        widths = [np.interp(self.station, sec.s, arr) for arr in (sec.hw_left, -sec.hw_right)]
        self.left = calibrated_edge(self.station, w, widths[0], joins)
        self.right = calibrated_edge(self.station, e, widths[1], joins)
        self.west_edge = self.center + self.normal * self.left[:, None]
        self.east_edge = self.center + self.normal * self.right[:, None]
        self.outline = polygon(np.r_[self.west_edge, self.east_edge[::-1]])
        self.island = polygon(features["island"])
        self.carriageway = self.outline.difference(self.island)
        self.red = polygon(features["red_east"]).intersection(self.carriageway)
        self.shoulder_outer = polygon(np.r_[self.west_edge + GUTTER_WIDTH * self.normal,
                                            (self.east_edge - GUTTER_WIDTH * self.normal)[::-1]])
        self.shoulder = self.shoulder_outer.difference(self.outline)
        self.hatches = [polygon(features[key]).difference(self.island).intersection(self.carriageway)
                        for key in ("hatch_north", "hatch_south")]
        if self.island.geom_type != "Polygon" or not self.outline.covers(self.island):
            raise ValueError("写真の島が舗装外周に収まっていません")

    def area(self):
        return self.shoulder_outer

    def edge(self, s, side):
        return np.interp(s, self.station, self.left if side > 0 else self.right)

    def wall(self):
        """Toe and coping of the battered masonry wall following the surveyed west edge."""
        points = self.features["wall_west"]
        limits, _ = self.ground.coordinates(*points.T)
        lo, hi = np.min(limits), np.max(limits)
        s = np.linspace(lo, hi, max(2, round((hi - lo) * 2)))
        center, normal = self.ground.frame(s)
        edge = self.edge(s, 1)
        base = center + normal * (edge + WALL_TOE)[:, None]
        top = center + normal * (edge + WALL_TOE + STONE_WALL_BATTER)[:, None]
        height = STONE_WALL_HEIGHT * taper(np.minimum((s - lo) / 3, (hi - s) / 3))
        ground = self.ground.z(*base.T) - .04
        return s, base, top, ground, ground + height

    def wall_mesh(self):
        s, base, top, bottom, high = self.wall()
        verts = np.stack((np.c_[base, bottom - .20], np.c_[top, high]), axis=1).reshape(-1, 3)
        faces = np.arange(0, len(verts) - 2, 2)[:, None] + [0, 2, 3, 1]
        uv = np.stack((np.c_[np.zeros_like(s), s / 4.],
                       np.c_[(high - bottom + .20) / 2., s / 4.]), axis=1).reshape(-1, 2)
        return "1WALL_kominoge_west", verts, faces, uv, "stone_wall", True

    def road_meshes(self):
        z = self.ground.z
        out = pieces("1ROAD_kominoge", self.carriageway.difference(self.red), z, 0., "asphalt", cell=.65)
        out += pieces("1ROAD_kominoge_red", self.red, z, 0., "paint_red", cell=.65)
        east_shoulder = polygon(np.r_[self.east_edge,
                                      (self.east_edge - GUTTER_WIDTH * self.normal)[::-1]])
        green = east_shoulder.intersection(self.shoulder)
        out += pieces("1ROAD_kominoge_shoulder", self.shoulder.difference(green), z, -.025, "concrete", cell=.75)
        out += pieces("1ROAD_kominoge_green", green, z, -.025, "t02_green_shoulder", cell=.75)
        out += self.markings()
        out += self.island_meshes()
        return out

    def markings(self):
        features = self.features
        z = self.ground.z
        west = self.west_edge - EDGE_INSET * self.normal
        east = self.east_edge + EDGE_INSET * self.normal
        white = [paint_line(west), paint_line(east)]
        red = np.asarray(polygon(features["red_east"]).exterior.coords)
        delta = np.abs(np.diff(red, axis=0))
        longitudinal = delta[:, 1] > delta[:, 0] * .65
        sides = linemerge([LineString(red[i:i + 2]) for i in np.flatnonzero(longitudinal)], directed=True)
        red_markings = [dashes(np.asarray(side.offset_curve(.14).coords))
                        for side in shapely.get_parts(sides) if side.length > 2.]
        white[1] = white[1].difference(self.red.buffer(.15))
        west_island = features.get("island_west_edge", np.asarray(self.island.exterior.coords))
        white.append(paint_line(west_island).buffer(.10).difference(self.island)
                     .intersection(self.carriageway))
        for area in self.hatches:
            white.extend([area.boundary.buffer(LINE_W / 2), stripe_parts(area, -np.pi / 3)])
        white = unary_union(white + red_markings).intersection(self.carriageway)
        orange = []
        for key, i in (("centerline_south", 0), ("centerline_north", -1)):
            p = features[key]
            endpoint = p[np.argmin(p[:, 1])] if i == 0 else p[np.argmax(p[:, 1])]
            orange += [paint_line(p), paint_line([endpoint, self.center[i]])]
        orange = unary_union(orange).intersection(self.carriageway)
        white = white.difference(orange)
        return (pieces("LINES_kominoge_white", white, z, LIFT + .003, "line_white", cell=.75)
                + pieces("LINES_kominoge_orange", orange, z, LIFT + .004, "line_orange", cell=.75))

    def island_meshes(self):
        z = self.ground.z
        shrubs = self.features["shrubs"]
        grass = unary_union([Point(p).buffer(.75) for p in shrubs])
        grass = grass.union(self.island.difference(self.island.buffer(-.33))).intersection(self.island)
        out = pieces("kominoge_gravel", self.island.difference(grass), z, ISLAND_H, "gravel", cell=.55)
        out += pieces("kominoge_island_grass", grass, z, ISLAND_H + .001, "island_grass", cell=.55)
        ring = np.asarray(self.island.exterior.segmentize(.65).coords)
        heights = z(*ring.T)
        v = np.stack((np.c_[ring, heights - .10], np.c_[ring, heights + ISLAND_H]), axis=1).reshape(-1, 3)
        faces = np.arange(0, len(v) - 2, 2)[:, None] + [0, 2, 3, 1]
        uv = np.c_[np.repeat(np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))], 2),
                   np.tile([0., ISLAND_H + .10], len(ring))]
        out += [("kominoge_curb", v, faces, uv, "concrete", True),
                ("1WALL_kominoge_curb", *_island_wall(self.island, z), "concrete", False)]
        out.extend(self.island_props())
        return out

    def island_props(self):
        features = self.features
        z = self.ground.z
        old = self.spec["objects"]
        lookup = {kind: iter([obj for obj in old if obj["kind"] == kind])
                  for kind in ("torii", "lantern", "stele")}
        placements = []
        for key, kind in (("torii", "torii"), ("lanterns", "lantern"), ("monument", "stele")):
            for p in features[key]:
                placements.append({**next(lookup[kind]), "at": geo.from_local(*p)})
        for i, p in enumerate(features["shrubs"]):
            placements.append({"kind": "shrub", "at": geo.from_local(*p),
                               "r_m": .43 + .10 * (i % 4), "h_m": .42 + .13 * (i % 4)})
        out = island_objects(placements, lambda x, y: z(x, y) + ISLAND_H, "kominoge")
        with np.load(TREE_ROOT / "export/near_broadleaf_a.npz") as f:
            positions = [*features["sakura"], *features.get("trees_additional", [])]
            for i, point in enumerate(positions):
                v = f["verts"].copy()
                v[:, :2] *= [.45, .50] if i == 0 else .24
                v[:, 2] *= (7.0 if i == 0 else 4.2) / np.max(v[:, 2])
                v += [*point, z(*point)[0] + ISLAND_H]
                material = "island_sakura" if i == 0 else "island_tree"
                out.append((f"kominoge_sakura_{i:02d}", v, f["faces"], f["uvs"], material, True))
        return out

    def drive_section(self, direction):
        sec = self.sec
        a, b = self.end_rows
        m = slice(a, b + 1)
        stations = sec.s[m]
        left, right = self.edge(stations, 1), self.edge(stations, -1)
        center, n = self.ground.frame(stations)
        in_split = self.island.union(self.hatches[0]).union(self.hatches[1])
        boundary = (left + right) / 2
        for i, (p, nx) in enumerate(zip(center, n, strict=True)):
            divider = shapely.get_coordinates(in_split.intersection(LineString([p - 20 * nx, p + 20 * nx])))
            distances = (divider - p) @ nx
            if distances.size:
                boundary[i] = distances.max() if direction > 0 else distances.min()
        blend = taper(np.minimum((stations - stations[0]) / 17, (stations[-1] - stations) / 17))
        inner = np.where(direction > 0, right, left) * (1 - blend) + boundary * blend
        outer = left if direction > 0 else right
        ideal = outer - direction * np.minimum(LANE_WIDTH, abs(outer - inner)) / 2
        lane = gaussian_filter1d(ideal, sigma=2., mode="nearest") * blend
        minimum, maximum = np.minimum(inner, outer) + .25, np.maximum(inner, outer) - .25
        lane = np.clip(lane, minimum, maximum)
        pos = center + n * lane[:, None]
        new = {key: getattr(sec, key).copy() for key in ("x", "y", "z", "hw_left", "hw_right", "heading", "curvature")}
        new["x"][m], new["y"][m] = pos.T
        new["z"][m] = self.ground.z(*pos.T)
        new["hw_left"][m] = (left if direction > 0 else np.minimum(left, inner)) - lane
        new["hw_right"][m] = lane - (np.maximum(right, inner) if direction > 0 else right)
        dx, dy = np.gradient(new["x"], sec.s), np.gradient(new["y"], sec.s)
        heading = np.unwrap(np.arctan2(dy, dx))
        interior = slice(a + 1, b)
        new["heading"][interior] = heading[interior]
        new["curvature"][interior] = np.gradient(heading, sec.s)[interior]
        return replace(sec, **new)
