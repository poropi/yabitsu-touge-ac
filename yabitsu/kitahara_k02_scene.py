"""北原の試験版に使う全線距離、既存コースの地表および路肩の高さ。"""
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box

from . import config, geo, gsi, kn5_patch, water
from .crosssection import Section, surface_height
from .kominoge_split import RoadGround, taper
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t04_placement import Height
from .town import grid_drape

WORK = config.COMPARE_DIR / "kitahara_goal/integrate/work"
FORMAL = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
SPEC = config.DATA_MANUAL / "kitahara_k02_surface.json"
START = 29503.
GROUP = "kitahara_k02"
MODEL = "yabitsu_kitahara_k02.kn5"
BASE_SURFACES = ("yabitsu_s5.kn5", "yabitsu_kitahara.kn5")
GROUND_PREFIX = ("1GRASS_", "TERRAIN_FAR_")
ROAD_PREFIX = ("1ROAD_s1_", "1ROAD_kitahara_carriageway")
WALK_PREFIX = ("1ROAD_kitahara_sidewalk", "kitahara_curb")


class Layout:
    def __init__(self):
        self.spec = json.loads(SPEC.read_text(encoding="utf-8"))
        alignment = json.loads(SPEC.with_name("kitahara_k02_alignment.json").read_text(encoding="utf-8"))
        self.walls = tuple(alignment["walls"].values())
        self.sec = Section.load_json(config.DATA_PROCESSED / "track_section.json")
        self.end = float(self.sec.s[-1])
        self.road = RoadGround(self.sec, self.sec.s >= START - 160)
        self.arc = np.r_[0., np.linalg.norm(np.diff(self.road.xy, axis=0), axis=1).cumsum()]
        self.scope = self.ribbon(START, self.end, -48., 48.)
        self.read_scope = self.scope.union(box(940., 9970., 1310., 10230.))
        self.yard = self.yard_polygon()
        lot = json.loads((config.DATA_MANUAL / "s5_kitahara.json").read_text(encoding="utf-8"))
        self.old_north_wall = LineString(np.column_stack(geo.to_local(*np.asarray(lot["objects"][0]["points"]).T)))
        front = alignment["junction"]["front_wall"]
        self.north_wall = LineString(np.column_stack(geo.to_local(*np.asarray(front["toe_latlon"]).T)))
        houses = json.loads((config.DATA_MANUAL / "s5_kitahara_buildings.json").read_text(encoding="utf-8"))
        self.houses = shapely.union_all([Polygon(np.column_stack(geo.to_local(*np.asarray(h["footprint"]).T))).buffer(.3)
                                        for h in houses if len(h["footprint"]) >= 3])

    @staticmethod
    def samples(a, b, step=.48):
        return np.linspace(a, b, max(2, 1 + int(np.ceil((b - a) / step))))

    def at(self, s, lateral=0.):
        p, n = self.road.frame(np.atleast_1d(s))
        return p + n * np.broadcast_to(lateral, (len(p),))[:, None]

    def coordinates(self, points):
        points = np.atleast_2d(points)
        distance = shapely.line_locate_point(self.road.center, shapely.points(points))
        station = np.interp(distance, self.arc, self.road.stations)
        p, n = self.road.frame(station)
        return station, np.einsum("ij,ij->i", points - p, n)

    def on_or_after_start(self, points):
        # Keep the actual normal at the entry so that neither side curves into the cut.
        p, normal = self.road.frame(np.array([START]))
        forward = np.array([normal[0, 1], -normal[0, 0]])
        return (np.atleast_2d(points) - p[0]) @ forward >= -1e-7

    def width(self, s, side):
        return np.interp(np.atleast_1d(s), self.sec.s, self.sec.hw_left if side > 0 else self.sec.hw_right)

    def z(self, points):
        s, lateral = self.coordinates(points)
        z, slope, crown = (np.interp(s, self.sec.s, a) for a in (self.sec.z, self.sec.slope, self.sec.crown))
        return surface_height(lateral, z, slope, crown)

    def ribbon(self, a, b, right, left, step=.48):
        s = self.samples(a, b, step)
        r = self.at(s, right(s) if callable(right) else right)
        l = self.at(s, left(s) if callable(left) else left)
        return Polygon(np.r_[r, l[::-1]]).buffer(0)

    def edges(self, s, side):
        return self.at(s, side * self.width(s, side))

    def walk_width(self, s):
        width = np.interp(s, *np.asarray(self.spec["shoulder_right"]).T)
        for bridge in self.spec["bridge_decks"]:
            a, b = bridge["span"]
            width = np.where((s >= a) & (s <= b), bridge["walk_width_m"], width)
        return width

    def walk_step(self, s):
        step = np.full_like(np.asarray(s, float), .125)
        for a, b in self.spec["sawmill_access_m"]:
            inset = np.minimum(np.asarray(s) - a, b - np.asarray(s))
            step -= .095 * taper((inset + 1.25) / 1.25)
        return step

    def yard_polygon(self):
        rows = np.asarray(self.spec["yard_photo_control"])
        measured = self.at(rows[:, 0])
        # Orthorectified north-up image: shared x/y scale, plus a translation.
        px = rows[:, 1:] * [1, -1]
        centered = px - px.mean(0)
        scale = float((centered * (measured - measured.mean(0))).sum() / (centered ** 2).sum())
        shift = measured.mean(0) - scale * px.mean(0)
        self.aerial_fit = {"metres_per_pixel": scale,
                           "control_error_m": np.linalg.norm(scale * px + shift - measured, axis=1).tolist()}
        official = self.spec["sawmill_outline_lat_lon"]
        return Polygon(np.column_stack(geo.to_local(*np.asarray(official).T))).buffer(0)


def paint_stations(spec):
    row = spec["green_stripes"]
    starts = np.arange(row["first_m"], row["last_m"], row["pitch_m"])
    lo, hi = row["offsets_m"]
    return {"green": [(float(a), float(a + row["length_m"]), lo, hi) for a in starts]}


def terrain_edit(vertices, faces, layout, target):
    world = kn5_patch.world_vertices(vertices)
    side = layout.on_or_after_start(world[:, :2])
    # A triangle straddling the station limit keeps all of its records.
    frozen = np.unique(faces[~side[faces].all(1)])
    eligible = side & shapely.intersects_xy(layout.read_scope, *world[:, :2].T)
    eligible[frozen] = False
    out = vertices.copy()
    out[eligible, 1] = target(world[eligible, :2], world[eligible, 2])
    return out


class Surfaces:
    def __init__(self, track, layout):
        self.layout = layout
        self.bounds = layout.read_scope.buffer(8.).bounds
        self.road_triangles, terrain, paved = [], [], []
        self.lake_triangles = []
        for filename in BASE_SURFACES:
            with kn5_patch.open_flat(Path(track) / filename) as flat:
                for name, node in flat.nodes.items():
                    if not node.sphere or not circle_hits(node.sphere, self.bounds):
                        continue
                    if name.startswith(("1ROAD_s1_gutter", *WALK_PREFIX)):
                        group = paved
                    elif name.startswith(ROAD_PREFIX):
                        group = self.road_triangles
                    elif name.startswith(GROUND_PREFIX):
                        group = terrain
                    elif name.startswith("lake_"):
                        group = self.lake_triangles
                    else:
                        continue
                    vertices, faces = node.mesh(flat.data)
                    tri = kn5_patch.world_vertices(vertices)[faces]
                    inside = in_bbox(tri[:, :, :2], self.bounds)
                    if inside.any():
                        group.append(tri[inside])
        self.land = Height(np.concatenate(terrain))
        self.road = Height(np.concatenate(self.road_triangles))
        self.paved = Height(np.concatenate(paved))
        self.dem = gsi.default_sampler(gsi.TileCache(offline=True))

    def road_z(self, xy):
        h = self.road(xy)
        return np.where(np.isfinite(h), h, self.layout.z(xy))

    def edge_z(self, station, side):
        return self.road_z(self.layout.at(station, side * (self.layout.width(station, side) - .025)))

    def ground_z(self, x, y):
        xy = np.column_stack((np.ravel(x), np.ravel(y)))
        h = np.fmax(self.land(xy), np.fmax(self.road(xy), self.paved(xy)))
        if not np.isfinite(h).all():
            missing = ~np.isfinite(h)
            h[missing] = self.dem.sample(*geo.from_local(*xy[missing].T))
        return h.reshape(np.shape(np.atleast_1d(x)))

    def station_profile(self, other):
        table = []
        for s in np.arange(START, self.layout.end, 5.):
            offsets = np.array([20., 12., 8., 5.7, 4., 0., -4., -5.5, -9., -16., -30., -65.])
            pts = self.layout.at(np.full(len(offsets), s), offsets)
            dem = self.dem.sample(*geo.from_local(*pts.T))
            for o, d, a, b in zip(offsets, dem, self.land(pts), other.land(pts), strict=True):
                la, lo = map(float, geo.from_local(*pts[int(np.flatnonzero(offsets == o)[0])]))
                table.append((s, o, la, lo, d, a, b))
        return table


def fit_terrain(layout, surface, xy, original):
    s, offset = layout.coordinates(xy)
    if not len(xy):
        return original
    l = np.abs(offset)
    side = np.sign(offset)
    edge = np.where(side > 0, surface.edge_z(s, 1), surface.edge_z(s, -1))
    use_dem = taper((l - 6.) / 7.) * taper((40. - l) / 12.) * taper((29838. - s) / 10.)
    bridges = np.zeros(len(s))
    for bridge in layout.spec["bridge_decks"]:
        a, b = bridge["span"]
        bridges = np.maximum(bridges, taper(np.minimum((s - a) / 5., (b - s) / 5.)))
    use_dem = np.maximum(use_dem * .8, bridges * taper((41. - l) / 12.))
    dem = surface.dem.sample(*geo.from_local(*xy.T))
    desired = original + np.where(np.isfinite(dem), np.clip(dem - original, -8., 6.) * use_dem, 0.)
    for wall in layout.walls:
        axis, h = np.asarray(wall["profile_s_height_m"]).T
        height = np.interp(s, axis, h)
        base = 3.5 + wall["edge_extra_m"]
        top = base + wall["batter"] * height
        rise_from_toe = np.clip((l - base) / wall["batter"], 0., height)
        rise_after_top = np.clip((l - top) * .48, 0., 3.8)
        target = edge + wall["floor_delta_m"] - .035 + rise_from_toe + rise_after_top
        weight = (side == wall["side"]) * taper(np.minimum((s - axis[0]) / 3., (axis[-1] - s) / 3.))
        weight *= taper((top + 8. - l) / 6.) * taper((l - 3.55) / .45)
        desired += weight * (target - desired)
    # At the lake side, the outer edge of the walk has an immediate slope down.
    verge = np.abs(offset) - (3.5 + layout.walk_width(s))
    descending = (side < 0) & (s < 29814.) & (verge > -.25)
    wall_range = np.zeros(len(s), bool)
    for wall in layout.walls:
        if wall["side"] < 0:
            wall_range |= (s >= wall["profile_s_height_m"][0][0]) & (s <= wall["profile_s_height_m"][-1][0])
    limit = edge + .075 - np.maximum(verge, 0.) * .49
    desired -= (descending & ~wall_range) * np.maximum(desired - limit, 0.) * taper((11. - verge) / 6.)
    # The existing foundations stay at their elevation. Only the open yard and
    # its entrances are regraded across the 15 m next to the road.
    lot = shapely.intersects_xy(layout.yard, *xy.T)
    blend = np.zeros(len(xy))
    blend[lot] = taper(shapely.distance(shapely.points(xy[lot]), layout.yard.boundary) / 2.7)
    blend *= taper((28. - l) / 11.) * (offset < -3.55)
    desired += blend * (edge + .015 + .013 * np.maximum(l - 5., 0.) - desired)
    house_distance = shapely.distance(shapely.points(xy), layout.houses)
    desired = original + (desired - original) * taper(house_distance / 1.7)
    fade = taper((s - START) / 3.) * taper((46. - l) / 5.) * taper((29903. - s) / 7.)
    result = original + (desired - original) * fade

    for zone in layout.spec["shore_smoothing"]:
        a, b = zone["span_m"]
        near, far = zone["offset_m"]
        across = taper(np.minimum((l - near) / 6., (far - l) / 18.))
        along = taper(np.minimum((s - a) / 8., (b - s) / 8.))
        blend = (offset < 0) * across * along
        active = blend > 0
        if active.any():
            # DEM cells on water-side seams mix lake values and older terrain.
            # Average the neighbouring measurements before joining the bank.
            stencil = np.array([[0., 0.], [5., 0.], [-5., 0.], [0., 5.], [0., -5.],
                                [4., 4.], [-4., 4.], [4., -4.], [-4., -4.]])
            taps = xy[active, None, :] + stencil
            sampled = surface.dem.sample(*geo.from_local(*taps.reshape(-1, 2).T)).reshape(-1, len(stencil))
            valid = np.isfinite(sampled)
            count = valid.sum(1)
            mean = np.divide(np.nansum(sampled, axis=1), count, out=result[active].copy(), where=count > 0)
            crest = zone["crest_m"] + .035 * (l[active] - near)
            softened = np.minimum(mean, crest)
            result[active] += blend[active] * (softened - result[active])
    # A gradual rise from the low retaining-wall crest restores the high lot
    # without raising the adjacent route 64 or foundations.
    points = shapely.points(xy)
    distance = shapely.line_locate_point(layout.north_wall, points)
    p = shapely.get_coordinates(shapely.line_interpolate_point(layout.north_wall, distance))
    q = shapely.get_coordinates(shapely.line_interpolate_point(layout.north_wall, distance + .07))
    d = q - p
    d /= np.maximum(np.linalg.norm(d, axis=1), .0001)[:, None]
    n = np.column_stack((-d[:, 1], d[:, 0]))
    inward = ((xy - p) * n).sum(1)
    taper_ends = taper(np.minimum(distance / 2., (layout.north_wall.length - distance) / 2.))
    weight = taper((inward - .48) / .78) * taper((18. - inward) / 12.) * taper_ends
    trim = taper((inward + 4.) / 2.1) * taper((.62 - inward) / .7) * taper_ends
    active = (weight + trim > 0) & ~np.isfinite(surface.road(xy))
    if active.any():
        old = shapely.line_interpolate_point(layout.old_north_wall,
                                              distance[active] / layout.north_wall.length,
                                              normalized=True)
        toe = surface.land(shapely.get_coordinates(old))
        height = toe + 2.43 + np.maximum(inward[active] - 2., 0.) * .035
        result[active] += np.nan_to_num(np.maximum(height - result[active], 0.)) * weight[active]
        result[active] -= np.nan_to_num(np.maximum(result[active] - toe, 0.)) * trim[active]
    return result


def gap_water(layout, surfaces):
    """Where the mapped lake is open but the existing lake triangles end at a bridge."""
    lake, level = water.load_lake()
    if lake is None:
        raise ValueError("宮ヶ瀬湖の元データが必要です")
    near = shapely.union_all([layout.ribbon(29521, 29570, -97, -7.5),
                              layout.ribbon(29672, 29716, -106, -8.4)])
    # The map's main outline skips low pockets at the mouths of small creeks.
    # Extend the sheet into pockets where both the surveyed bed and the trial
    # land surface are below the same lake level.
    geo_wet = []
    for verts, faces, _ in grid_drape(near, lambda x, y: np.zeros_like(x), cell=2.5):
        xy = verts[:, :2]
        dem = surfaces.dem.sample(*geo.from_local(*xy.T))
        ground = surfaces.land(xy)
        depth = level + .015 - np.maximum(ground, dem)
        depth = np.nan_to_num(depth, nan=-1.)
        for tri, heights in zip(xy[faces], depth[faces], strict=True):
            if np.max(heights) > 0.:
                geo_wet.extend(Polygon(part) for part in water._clip_water(tri, heights))
    old = shapely.union_all([shapely.union_all(shapely.polygons(t[:, :, :2]), grid_size=.001)
                             for t in surfaces.lake_triangles])
    map_domain = lake.intersection(near)
    pools = shapely.union_all(geo_wet, grid_size=.005)
    pools = pools.difference(map_domain)
    domain = map_domain.union(pools)
    missing = domain.difference(old.buffer(.035))
    # Thin alignment slivers are already covered by the existing water.
    patches = [p for p in shapely.get_parts(missing) if p.geom_type == "Polygon" and p.area >= 3.]
    return level, shapely.union_all(patches), {
        "mapped_m2": round(map_domain.area, 2), "dem_supplement_m2": round(pools.area, 2),
        "existing_m2": round(domain.intersection(old).area, 2),
        "additional_m2": round(sum(p.area for p in patches), 2)}
