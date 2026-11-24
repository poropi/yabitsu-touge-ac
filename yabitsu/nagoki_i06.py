"""Nagoki-only grading and geometry used for the I06 trial package."""
from dataclasses import dataclass
import io
import hashlib
import re
import struct

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, substring

from . import ailine, gsi, kn5, kn5_patch, meshgen, nagoki, nagoki_legacy as legacy, nagoki_start as start
from . import town, town_ground, town_objects
from .acobjects import DUMMY_Z_OFFSET
from .crosssection import GUTTER_DEPTH, GUTTER_WIDTH, Section, smoothstep
from . import config
from .nagoki_surface import surface

MAIN = "yabitsu_main.kn5"
TOWN = "yabitsu_nagoki.kn5"
DRESS = "yabitsu_s3_dress.kn5"
ENV = "yabitsu_environment.kn5"
TREES = "yabitsu_trees_light.kn5"
WEST = 488626606
VEHICLE_HALF_WIDTH = 1.1
GEOMETRY_TOL = .001  # float32 KN5 XY at Nagoki, plus a margin for clipped edges


def trunk_axis(model):
    roads = [line for way, line, *_ in model._roads if way["tags"].get("ref") == "246"]
    axis = linemerge(roads)
    if axis.geom_type != "LineString":
        raise ValueError("名古木の国道246号を一本の軸にできません")
    return axis


def fade(value):
    return smoothstep(np.clip(value, 0, 1))


def trunk_running_axis(model):
    axis = trunk_axis(model)
    center = axis.project(Point(*model.center))
    east_to_west = axis.coords[0][0] > axis.coords[-1][0]
    return substring(axis, center - (22 if east_to_west else 48),
                     center + (48 if east_to_west else 22))


def trunk_running_surface(model, parking):
    south, half_width = next((line, width / 2) for way, line, width, *_ in model._roads
                             if way["tags"].get("ref") == "704")
    arms = trunk_running_axis(model).buffer(5, cap_style="flat").union(
        south.buffer(half_width, cap_style="flat"))
    return arms.intersection(model.carriageway).intersection(parking.drivable)


def grade_weight(region, xy):
    return 1 - fade(shapely.distance(shapely.points(xy), region) / 30)


def trunk_grade(ground, road, xy, running_surface):
    """Fit longitudinal grade and crossfall from the saved road corridor."""
    station = np.arange(0., road.length, 1.)
    center = shapely.get_coordinates(shapely.line_interpolate_point(road, station))
    center = gaussian_filter1d(center, 2.2, axis=0, mode="nearest")
    tangent = np.gradient(center, axis=0)
    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    within = ((center[:, 0] >= ground.xs[0] + 10) & (center[:, 0] <= ground.xs[-1] - 10)
              & (center[:, 1] >= ground.ys[0] + 10) & (center[:, 1] <= ground.ys[-1] - 10))
    station, center, heading = station[within], center[within], heading[within]
    frame = town_ground.SectionFrame(station, center, heading)
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    left, right = (ground.z(*(center + 4 * side * normal).T) for side in (1, -1))
    z = gaussian_filter1d((left + right + 2 * ground.z(*center.T)) / 4, 12., mode="nearest")
    slope = gaussian_filter1d((left - right) / 8., 10., mode="nearest")
    s, lat, _ = frame.frame(xy)
    fitted = np.interp(s, station, z) + np.interp(s, station, slope) * np.clip(lat, -6, 6)
    raw = ground.Z.ravel()
    # Keep the road profile while tapering its influence through adjacent
    # land. Bound the adjustment continuously on steep terrain outside it.
    return raw + 1.1 * np.tanh((fitted - raw) / 1.1) * grade_weight(running_surface, xy)


def ground_for_nagoki(model, *, sampler=None):
    """Keep the section to the north and blend a smooth grade through the crossing."""
    sec = model.sec
    sampler = sampler or gsi.default_sampler(gsi.TileCache(offline=True))
    ground = town_ground.build(sec, sampler, model.center)
    x, y = np.meshgrid(ground.xs, ground.ys)
    xy = np.column_stack((x.ravel(), y.ravel()))
    profile = town_ground.RoadProfile(sec)
    s, lat, end = profile.frame(xy)
    _, width = profile.surface(s, lat, end)
    z = ground.Z.ravel().copy()
    crown = np.interp(s, sec.s, sec.crown)
    # Round the crest over 1.2 m on either side. Keep the exact section at the
    # join to the existing ribbon and retain the grade beyond the rounded crest.
    z -= crown * .6 * np.maximum(1 - abs(lat) / 1.2, 0) ** 2 * fade((model.main_skip[1] - s) / 25)
    running_surface = trunk_running_surface(model, parking_layout(model))
    grade = trunk_grade(ground, trunk_axis(model), xy, running_surface)
    main_weight = fade((s + np.minimum(end, 0) + 8) / 58) * (1 - fade((abs(lat) - width - 1) / 10))
    ground.Z = (grade + (z - grade) * main_weight).reshape(x.shape)
    if not np.isfinite(ground.Z).all():
        raise ValueError("名古木の地面に欠測があります")
    return ground


def segment_at(sec, station, reach=12):
    h = np.interp(station, sec.s, np.unwrap(sec.heading))
    center = np.array([np.interp(station, sec.s, v) for v in (sec.x, sec.y)])
    normal = np.array([-np.sin(h), np.cos(h)])
    return LineString([center - reach * normal, center + reach * normal])


def beyond_section(sec, station):
    a, b = np.asarray(segment_at(sec, station, reach=1000).coords)
    forward = np.array([b[1] - a[1], a[0] - b[0]])
    return Polygon([a, b, b + forward, a + forward])


@dataclass
class Entrance:
    name: str
    mouth: LineString
    apron: Polygon
    axis: LineString


@dataclass
class Parking:
    floor: Polygon
    entrances: list
    opened: Polygon
    drivable: Polygon
    wall_lines: list


def parking_layout(model):
    asset = start.read(start.asset_source("seven") / "asset.json")
    shift, transform = start.frame(asset)
    spec = asset["layout_m"]
    lot = Polygon(np.asarray(spec["perimeter"]) @ transform + shift)
    entrances = []
    for name, local in spec["entrances"].items():
        ends = np.asarray(local) @ transform + shift
        mouth = LineString(ends)
        mid = ends.mean(axis=0)
        normal = np.diff(ends, axis=0)[0] / mouth.length
        normal = np.array([-normal[1], normal[0]])
        if not lot.covers(Point(mid + .25 * normal)):
            normal *= -1
        # Project the surveyed opening into the game road along the normal to
        # the opening. Its edge follows the true carriageway after subtraction.
        roadward = ends - 12 * normal
        apron = Polygon([*ends, *roadward[::-1]])
        entry = LineString([mid - 12 * normal, mid + 7 * normal])
        support = [line for line in town._lines(entry.intersection(model.carriageway))
                   if line.distance(Point(mid)) < 8]
        if not support:
            raise ValueError(f"セブンの出入口が車道に接続しません: {name}")
        edge = min((np.array(point) for line in support for point in line.coords),
                   key=lambda point: np.linalg.norm(point - mid))
        axis = LineString([edge - 1.6 * normal, mid + 6 * normal])
        # Do not project onto the opposite sidewalk on the far side of the road.
        apron = apron.intersection(Polygon([*ends, *(ends - (np.linalg.norm(edge - mid) + 1.9) * normal)[::-1]]))
        entrances.append(Entrance(name, mouth, apron, axis))
    yard = shapely.union_all([lot, *(entry.apron for entry in entrances)]).buffer(0)
    floor = yard.difference(model.carriageway)
    west = next(entry for entry in entrances if entry.name == "国道246号")
    _, road, width, left_walk, right_walk = next(row for row in model._roads if row[0]["id"] == WEST)
    # Move only the west arm's closure to the far side of the real opening.
    extent = max(road.project(Point(end)) for end in west.mouth.coords) + 4.0
    west_approach = substring(road, 0, extent).buffer(width / 2 + max(left_walk, right_walk), cap_style="flat")
    west_approach = west_approach.intersection(model.carriageway.union(model.sidewalk))
    previous = model.drivable()
    drivable = shapely.union_all([previous, west_approach, yard]).buffer(0)
    if drivable.geom_type != "Polygon" or not drivable.buffer(GEOMETRY_TOL).covers(yard):
        raise ValueError(f"セブンと交差点の走行範囲がつながりません: {drivable.geom_type}")
    # Keep the original boundary and closure walls where they still bound the
    # drivable area. Attach the new boundary along the yard and west approach.
    interior = drivable.buffer(-GEOMETRY_TOL)
    old_walls = model.boundary_walls()
    old_walls += [LineString(town._xy([c["a"], c["b"]])) for c in model.closures]
    old_walls = [line.difference(interior) for line in old_walls]
    added = drivable.boundary.difference(previous.boundary.buffer(GEOMETRY_TOL))
    wall_lines = [line for g in [*old_walls, added] for line in town._lines(g) if line.length > 1e-5]
    return Parking(floor, entrances, yard, drivable, wall_lines)


def lane_polygons(model, *, join_trunk=False):
    """Lane paint from the same geometry that defines the game carriageway."""
    by_material = {}
    trunk = {str(way["id"]) for way, *_ in model._roads if way["tags"].get("ref") == "246"}
    for mark in model.markings:
        if mark["kind"] not in ("centre_line", "lane_line"):
            continue
        if join_trunk and mark.get("road") in trunk:
            continue
        for poly, mat in town.marking_polygons({"markings": [mark]}):
            by_material.setdefault(mat, []).append(poly)
    if join_trunk:
        axis = trunk_axis(model)
        other_roads = shapely.union_all([line.buffer(width / 2 - .4, cap_style="flat")
                                         for way, line, width, *_ in model._roads if str(way["id"]) not in trunk])
        exclusion = Point(*model.center).buffer(town.R_BOX, 128)
        for line in town._lines(axis.difference(exclusion)):
            by_material["line_orange"].append(line.buffer(.075, cap_style="flat"))
        for offset in (-4.5, 4.5):
            for line in town._lines(axis.offset_curve(offset).difference(other_roads.union(exclusion))):
                if line.length >= 3:
                    by_material["line_white"].append(line.buffer(.075, cap_style="flat"))
    return {mat: shapely.union_all(polys).intersection(model.carriageway) for mat, polys in by_material.items()}


def rebuilt_lanes(model, lanes):
    end = model.main_skip[1]
    sec = model.sec
    begin = end - 8
    inside = beyond_section(sec, begin)
    outside = beyond_section(sec, end)
    white = lanes["line_white"].difference(inside)
    s = np.linspace(begin, end, 33)
    h = np.interp(s, sec.s, np.unwrap(sec.heading))
    xy = np.column_stack([np.interp(s, sec.s, axis) for axis in (sec.x, sec.y)])
    normal = np.column_stack((-np.sin(h), np.cos(h)))
    inset = town.EDGE_INSET - .25 * fade((s - begin) / (end - begin))
    joined_edges = [LineString(xy + sign * normal * (np.interp(s, sec.s, width) - inset)[:, None])
                    .buffer(.075, cap_style="flat")
                    for sign, width in ((1, sec.hw_left), (-1, sec.hw_right))]
    return {"line_orange": lanes["line_orange"].difference(outside),
            "line_white": shapely.union_all([white, *joined_edges]).difference(outside)}


def fit_arrows(triangles, stripes, road, axes):
    """Keep each arrow whole and move only arrows that straddle a lane stripe."""
    polygon = shapely.polygons(triangles[..., :2])
    components = town._polys(shapely.union_all(polygon, grid_size=.0001))
    output = triangles.copy()
    occupied = shapely.union_all(components)
    for shape in components:
        if shape.disjoint(stripes):
            continue
        center = shape.centroid
        axis = min(axes, key=lambda line: line.distance(center))
        direction = town._tangent(axis, center)
        normal = np.array([-direction[1], direction[0]])
        lane_side = np.dot(np.asarray(center.coords[0]) - np.asarray(axis.interpolate(axis.project(center)).coords[0]), normal)
        occupied = occupied.difference(shape)
        for shift in np.arange(.05, 2.51, .05):
            choices = (shift, -shift) if lane_side >= 0 else (-shift, shift)
            for amount in choices:
                if (lane_side + amount) * lane_side < 0:
                    continue
                move = normal * amount
                moved = translate(shape, *move)
                if (stripes.disjoint(moved) and occupied.distance(moved) > .04
                        and road.covers(moved)):
                    select = shapely.covers(shape, shapely.centroid(polygon))
                    output[select, :, :2] += move
                    occupied = occupied.union(moved)
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"進行方向の矢印が車線内に収まりません: {list(center.coords[0])}")
    return output


def mesh_payload(name, verts, faces, uv, material, *, visible=True):
    pos = verts @ kn5.C.T
    faces = kn5._triangles(faces)
    if len(pos) > 65535:
        raise ValueError(f"{name}: KN5の頂点数上限を超えました")
    tex = np.column_stack((uv[:, 0], 1 - uv[:, 1]))
    normal = kn5._normals(pos, faces)
    out = io.BytesIO()
    kn5._write_mesh(kn5._Out(out), name, pos, normal, tex, kn5._tangents(pos, tex, normal, faces), faces, material,
                    visible, cast_shadows=False)
    return out.getvalue()


def displaced_payload(flat, node, vertices, faces):
    """Refresh the sphere after changing vertex positions or faces."""
    raw = bytearray(kn5_patch.indices_payload(flat, node, faces, vertices))
    if raw:
        pos = vertices[np.unique(faces), :3]
        center = (pos.min(0) + pos.max(0)) / 2
        radius = np.linalg.norm(pos - center, axis=1).max()
        struct.pack_into("<4f", raw, len(raw) - 17, *center, radius * 1.0001 + .0001)
    return bytes(raw)


def grade_node(flat, node, height_delta, cut=None, *, faces=None):
    v, f = node.mesh(flat.data)
    if faces is not None:
        f = faces
    v = v.astype(float)
    xy = kn5_patch.world_vertices(v)[:, :2]
    delta = height_delta(*xy.T)
    if cut is not None:
        keep_cut = shapely.intersects_xy(cut, xy[:, 0], xy[:, 1]).any()
        if not keep_cut:
            # A narrow cut can cross a triangle without covering a corner.
            tri_xy = xy[f]
            keep_cut = shapely.intersects(shapely.polygons(tri_xy), cut).any()
        if not keep_cut:
            cut = None
    if np.max(abs(delta), initial=0) < .00005 and cut is None:
        return None
    v[:, 1] += delta
    if cut is not None:
        tri = np.column_stack((kn5_patch.world_vertices(v), v[:, 3:]))[f]
        tri = start.clip_triangles(tri, cut, difference=True)
        if not len(tri):
            return b""
        v, f = np.unique(tri.reshape(-1, 11).astype("<f4"), axis=0, return_inverse=True)
        if len(v) > 65535:
            raise ValueError(f"{node.name}: KN5の頂点数上限を超えました")
        v[:, :3] = v[:, [0, 2, 1]] * [1, 1, -1]
        f = f.reshape(-1, 3)
    if node.name.startswith(("1ROAD_", "1GRASS_", "town_lot_")):
        v[:, 3:6] = kn5._normals(v[:, :3], f)
        v[:, 8:11] = kn5._tangents(v[:, :3], v[:, 6:8], v[:, 3:6], f)
    return displaced_payload(flat, node, v, f)


def lane_meshes(polygons, road):
    support = start.surfaces.SurfaceStack(surface(road))
    for material, polygon in polygons.items():
        for i, (v, f, uv) in enumerate(town.grid_drape(polygon, lambda x, y: np.zeros_like(x))):
            tri = start.surfaces.place(np.column_stack((v, uv))[f], support, town.MARK_LIFT, seam_margin=.00034)
            # Placement may subdivide each grid triangle at support edges.
            for chunk, faces in enumerate(np.array_split(tri, max(1, int(np.ceil(len(tri) / 20000))))):
                if not len(faces):
                    continue
                v = faces.reshape(-1, 5)
                name = "LINES_town_000" if material == "line_orange" and i == chunk == 0 else f"LINES_i06_{material}_{i}_{chunk}"
                yield name, v[:, :3], np.arange(len(v)).reshape(-1, 3), v[:, 3:], material


class Grading:
    def __init__(self, model, new_ground):
        self.original = model
        self.ground = new_ground
        self.model = nagoki.load_town(model.sec, new_ground)
        self.parking = parking_layout(model)
        self.end = model.main_skip[1]
        self.seam_start = self.end - 4.0
        self.seam_cut = beyond_section(model.sec, self.seam_start)
        self.seam = beyond_section(model.sec, self.end)
        self.old_lanes = lane_polygons(self.model)
        self.lanes = rebuilt_lanes(self.model, lane_polygons(self.model, join_trunk=True))
        self.lane_keepout = shapely.union_all(list(self.lanes.values())).buffer(.012)

    def fit_marking(self, name, triangles):
        if name.startswith("進行方向の矢印"):
            sec = self.model.sec
            main = LineString(np.column_stack((sec.x, sec.y))[sec.s <= self.end])
            south = next(line for way, line, *_ in self.model._roads if way["tags"].get("ref") == "704")
            return fit_arrows(triangles, self.lane_keepout, self.model.carriageway,
                              (main, trunk_axis(self.model), south))
        if name.startswith(("横断歩道", "停止線", "右折待機線", "導流帯")):
            return start.clip_triangles(triangles, self.lane_keepout, difference=True)
        return triangles

    def delta(self, x, y):
        return self.ground.z(x, y) - self.original.ground.z(x, y)

    def local_delta(self, x, y):
        distance = np.hypot(x - self.model.center[0], y - self.model.center[1])
        if np.ndim(distance) == 0 and distance >= self.model.radius + 10:
            return 0.
        return self.delta(x, y) * (1 - fade((distance - self.model.radius) / 10))

    def main_edits(self, flat):
        cut = self.parking.opened
        edits = {}
        for name, node in flat.nodes.items():
            if not legacy.nearby(node, self.model.region.buffer(10).bounds):
                continue
            # The main ribbon and its markings start at the join. Its angular
            # section (including the gutter) is the anchor for the town mesh.
            if name.startswith(("1ROAD_s1_", "LINES_s1_", "LINES_track_centre", "track_sidewalk_")):
                continue
            clearing = cut if name.startswith("1GRASS_") and legacy.nearby(node, cut.bounds) else None
            raw = grade_node(flat, node, self.local_delta, clearing)
            if raw is not None:
                edits[name] = raw
        return edits

    def dress_edits(self, flat):
        inside = shapely.box(*self.model.region.bounds).difference(self.seam)
        edits = {}
        for name, node in flat.nodes.items():
            if not legacy.nearby(node, inside.bounds):
                continue
            if name.startswith(("dress_centre_", "dress_edge", "dress_flank")):
                cut = inside if name.startswith(("dress_centre_", "dress_edge")) else None
                raw = grade_node(flat, node, self.local_delta if cut is None else zero, cut)
                if raw is not None:
                    edits[name] = raw
        return edits

    def seam_mesh(self, road):
        """Tie the town carriageway to the first cross section of the main KN5."""
        sec = self.model.sec
        # A 3 mm lap at each end covers float32 rounding of separately
        # tessellated edges. Match the contact height on both sides of the lap.
        s = np.r_[self.seam_start - .003, np.linspace(self.seam_start, self.end, 17), self.end + .003]
        h = np.interp(s, sec.s, np.unwrap(sec.heading))
        x, y = (np.interp(s, sec.s, axis) for axis in (sec.x, sec.y))
        fractions = np.linspace(-1, 1, 17)
        left = np.interp(s, sec.s, sec.hw_left)
        right = np.interp(s, sec.s, sec.hw_right)
        inner = fractions * np.where(fractions < 0, right[:, None], left[:, None])
        gutters = [GUTTER_WIDTH, GUTTER_WIDTH / 2]
        lat = np.c_[-right[:, None] - gutters, inner, left[:, None] + gutters[::-1]]
        profile = town_ground.RoadProfile(sec)
        z, _ = profile.surface(s[:, None], lat)
        z[:, [1, -2]] -= np.array([GUTTER_DEPTH, GUTTER_DEPTH]) * fade((s - s[0]) / (s[-1] - s[0]))[:, None]
        xy = np.stack([x[:, None] - lat * np.sin(h)[:, None], y[:, None] + lat * np.cos(h)[:, None]], axis=-1)
        # Sample the mesh a fraction inside the cut, so open triangle edges
        # round-tripped through float32 cannot hide a boundary vertex.
        p = xy[0] - .002 * np.array([np.cos(h[0]), np.sin(h[0])])
        edge = road.height(p)
        old_z = self.ground.z(*xy[0].T)
        contact = np.where(np.isfinite(edge), edge, old_z)
        delta = contact - z[0]
        z += (1 - fade((s - s[0]) / (s[-1] - s[0])))[:, None] * delta
        return meshgen.ribbon(x, y, h, lat, z, s)

    def town_edits(self, flat):
        edits, additions, road = {}, {}, []
        floor = self.parking.floor
        primary = ("1ROAD_town_carriageway", "1ROAD_town_sidewalk", "town_lot_")
        for name, node in flat.nodes.items():
            if not node.index_count:
                continue
            if name.startswith(("1WALL_town_block_", "town_curb_")) or name == "LINES_town_000":
                edits[name] = b""
                continue
            cut = None
            if name.startswith(primary[0]):
                cut = self.seam_cut
            elif name.startswith(primary[1:]) and legacy.nearby(node, floor.bounds):
                cut = floor
            elif name == "LINES_town_001":
                cut = self.old_lanes["line_white"].buffer(.00035)
            payload = grade_node(flat, node, self.delta, cut)
            if payload is not None:
                edits[name] = payload
            if name.startswith(primary[0]):
                v, f = node.mesh(flat.data)
                xyz = kn5_patch.world_vertices(v)
                xyz[:, 2] += self.delta(*xyz[:, :2].T)
                road.append(xyz[f])
        road_material = next(n.material for n in flat.nodes.values() if n.name.startswith(primary[0]))
        curb_material = next(n.material for n in flat.nodes.values() if n.name.startswith("town_curb_"))
        seam = self.seam_mesh(surface(road))
        additions["1ROAD_i06_town_join"] = mesh_payload("1ROAD_i06_town_join", *seam, road_material)
        rebuilt_road = [start.clip_triangles(tri, self.seam_cut, difference=True) for tri in road]
        rebuilt_road.append(seam[0][kn5._triangles(seam[1])])
        for name, v, f, uv, mat in lane_meshes(self.lanes, rebuilt_road):
            payload = mesh_payload(name, v, f, uv, flat.materials.index(mat))
            (edits if name in flat.nodes else additions)[name] = payload
        # Render the cut down walk across each apron and keep curb risers on
        # either side of the opening.
        prior_walk = self.model.sidewalk
        for kind, region, mat in (("asphalt", floor.difference(prior_walk), road_material),
                                  ("concrete", floor.intersection(prior_walk), curb_material)):
            for i, mesh in enumerate(town.grid_drape(region, self.ground.z)):
                name = f"1ROAD_i06_seven_{kind}_{i:02}"
                additions[name] = mesh_payload(name, *mesh, mat)
        self.model.sidewalk = prior_walk.difference(floor)
        try:
            curb = self.model._curbs()
        finally:
            self.model.sidewalk = prior_walk
        if curb:
            additions["town_curb_00"] = mesh_payload("town_curb_00", *curb, curb_material)
            edits["town_curb_00"] = additions.pop("town_curb_00")
        sides = floor.boundary.intersection(prior_walk.buffer(-.003))
        for name, v, f, uv, _, _ in town_objects.wall_meshes(town._lines(sides), self.ground.z,
                                                             height=town.CURB_H, prefix="i06_curb", step=.5):
            pairs = v.reshape(-1, 4, 3)
            pairs[:, :2, 2] += .5
            additions[name] = mesh_payload(name, v, f, uv, curb_material)
        for name, v, f, uv, _, _ in town_objects.wall_meshes(self.parking.wall_lines, self.ground.z,
                                                             prefix="1WALL_i06_town"):
            additions[name] = mesh_payload(name, v, f, uv, curb_material, visible=False)
        return edits, additions


def zero(x, y):
    return np.zeros_like(x)


def local_mesh_edits(flat, grade, edits):
    bounds = grade.model.region.buffer(10).bounds
    for name, node in flat.nodes.items():
        if not legacy.nearby(node, bounds) or edits.get(name) == b"":
            continue
        existing = edits.get(name)
        faces = None
        if existing is not None:
            # Environment and forest changes remove complete indexed triangles.
            offset = node.indices_at - node.start
            n = struct.unpack_from("<i", existing, offset - 4)[0]
            faces = np.frombuffer(existing, "<u2", n, offset).reshape(-1, 3)
        raw = grade_node(flat, node, grade.local_delta, faces=faces)
        if raw is not None:
            edits[name] = raw
    return edits


def dummy_edits(flat, grade, roads):
    edits = {}
    for name, node in flat.nodes.items():
        if node.index_count or not name.startswith("AC_"):
            continue
        raw = bytearray(flat.raw(node))
        x, y, z = struct.unpack_from("<3f", raw, len(raw) - 16)
        if not grade.model.region.covers(Point(x, -z)):
            continue
        if name.startswith(("AC_START_", "AC_HOTLAP_START_", "AC_PIT_")):
            height = roads.height(np.array([[x, -z]]))[0]
            if not np.isfinite(height):
                raise ValueError(f"{name}: グリッド・ピットの下に車道がありません")
            height += DUMMY_Z_OFFSET
        else:
            height = y + float(grade.local_delta(x, -z))
        if abs(height - y) > .00005:
            struct.pack_into("<f", raw, len(raw) - 12, height)
            edits[name] = bytes(raw)
    return edits


def regrade_ai(raw, grade, roads):
    """Move the v7 points to contact height while keeping the XY search grid."""
    data = bytearray(raw)
    version, n, _, _ = struct.unpack_from("<4i", data)
    extra_at = 16 + n * ailine.POINT.itemsize + 4
    if version != ailine.VERSION or struct.unpack_from("<i", data, extra_at - 4)[0] != n:
        raise ValueError("名古木のAIラインが既存のv7形式ではありません")
    points = np.frombuffer(data, ailine.POINT, count=n, offset=16)
    extra = np.frombuffer(data, "<f4", count=n * 18, offset=extra_at).reshape(n, 18)
    pos = points["pos"]
    xy = pos[:, [0, 2]] * [1, -1]
    within = shapely.covers(grade.model.region.buffer(GEOMETRY_TOL), shapely.points(xy))
    target = roads.height(xy[within])
    if not np.isfinite(target).all():
        raise ValueError("名古木のAIラインの下に車道がありません")
    if np.max(abs(pos[within, 1] - target), initial=0) <= .00005:
        return raw
    pos[within, 1] = target
    direction = np.roll(pos.astype(float), -1, axis=0) - pos
    lengths = np.linalg.norm(direction, axis=1)
    points["length"] = np.r_[0., np.cumsum(lengths[:-1])]
    touched = within | np.roll(within, -1)
    tangents = direction[:-1] / lengths[:-1, None]
    forward = np.vstack((tangents, tangents[-1]))
    touched[-1] |= touched[-2]
    # The last stored forward vector is a copy of the preceding one.
    transverse = np.column_stack((forward[:, 2], np.zeros(n), -forward[:, 0]))
    transverse /= np.linalg.norm(transverse, axis=1, keepdims=True)
    transverse[:, 1] = np.tan(extra[:, 7])
    normal = np.cross(forward, transverse)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    extra[touched, 9:12] = normal[touched]
    extra[touched, 12] = lengths[touched]
    extra[touched, 13:16] = forward[touched]
    extra[touched, 17] = forward[touched, 1]
    return bytes(data)


CAM_POS = re.compile(rb"(?m)^(POSITION|FORWARD|UP)=([^\r\n]+)")


def regrade_cameras(raw, grade, roads, direction):
    sec = grade.model.sec
    sections = re.split(rb"(?=\[CAMERA_\d+\])", raw)
    for i, block in enumerate(sections[1:]):
        fields = {m[1]: np.array(m[2].split(b","), float) for m in CAM_POS.finditer(block)}
        pos = fields[b"POSITION"]
        if not grade.model.region.covers(Point(pos[0], -pos[2])):
            continue
        station = 150. * i if direction > 0 else sec.s[-1] - 150. * i
        target_s = np.clip(station + direction * 20, 0, sec.s[-1])
        target_xy = np.array([[np.interp(target_s, sec.s, v) for v in (sec.x, sec.y)]])
        target = roads.height(target_xy)[0] if target_s <= grade.end else -np.inf
        target_delta = target - np.interp(target_s, sec.s, sec.z) if np.isfinite(target) else 0.
        camera_delta = float(grade.local_delta(pos[0], -pos[2]))
        forward = fields[b"FORWARD"]
        scale = np.linalg.norm(target_xy[0] - pos[[0, 2]] * [1, -1]) / np.linalg.norm(forward[[0, 2]])
        forward[1] += (target_delta - camera_delta) / scale
        forward /= np.linalg.norm(forward)
        up = np.array([0., 1., 0.]) - forward[1] * forward
        fields[b"UP"] = up / np.linalg.norm(up)
        pos[1] += camera_delta
        sections[i + 1] = CAM_POS.sub(lambda m: m[1] + b"=" + ",".join(
            f"{v:.6f}" for v in fields[m[1]]).encode(), block)
    return b"".join(sections)


def read_grading(work, *, create=False):
    """Use a per-run copy of the input NPZ and replace only the Nagoki field."""
    from shutil import copy2

    filename = nagoki.NAGOKI.ground
    original = work / "track_town_ground.before_i06.npz"
    changed = work / filename
    if create:
        copy2(config.DATA_PROCESSED / filename, original)
    sec = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    model = nagoki.load_town(sec, town_ground.TownGround.load(original))
    if create:
        ground_for_nagoki(model).save(changed)
    return Grading(model, town_ground.TownGround.load(changed))


def patch_file(source, target, edit):
    with kn5_patch.open_flat(source) as flat:
        changes, additions = edit(flat)
        if not (changes or additions):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        flat.patch(target, changes, additions=additions)
        kn5_patch.verify_patch(flat, target, changes, additions=additions)
    return True


def road_support(package, rebuilt):
    buffers = []
    for rel in (TOWN, MAIN):
        with kn5_patch.open_flat(rebuilt.get(rel, package / rel)) as flat:
            for node in flat.nodes.values():
                if node.name.startswith("1ROAD_") and legacy.nearby(node, legacy.SUPPORT_BOUNDS):
                    buffers.append(legacy.tris(flat, node))
    return surface(buffers)


def rebuild(base, work, grade, layouts):
    """Build the scoped base before attaching the I01 landmark groups."""
    root = work / "base_i06"
    rebuilt = {}
    for rel, edit in ((TOWN, grade.town_edits), (MAIN, lambda f: (grade.main_edits(f), {})),
                      (DRESS, lambda f: (grade.dress_edits(f), {}))):
        if patch_file(base / rel, root / rel, edit):
            rebuilt[rel] = root / rel
    roads = road_support(base, rebuilt)
    ai_cache = {}
    for layout in layouts:
        rel = layout + "_objects.kn5"
        if patch_file(base / rel, root / rel, lambda f: (dummy_edits(f, grade, roads), {})):
            rebuilt[rel] = root / rel
        for asset in ("ai/fast_lane.ai", "data/cameras.ini"):
            rel = f"{layout}/{asset}"
            original = (base / rel).read_bytes()
            if asset.startswith("ai/"):
                key = hashlib.sha256(original).digest()
                if key not in ai_cache:
                    ai_cache[key] = regrade_ai(original, grade, roads)
                after = ai_cache[key]
            else:
                direction = 1 if layout.endswith("_up") else -1
                after = regrade_cameras(original, grade, roads, direction)
            if after != original:
                out = root / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(after)
                rebuilt[rel] = out
    return rebuilt


def regrade_lights(raw, grade):
    def translate(m):
        vals = m[2].split(b",")
        if len(vals) != 3:
            return m[0]
        x, y, z = map(float, vals)
        delta = float(grade.local_delta(x, -z))
        if abs(delta) <= .00005:
            return m[0]
        vals[1] = f"{y + delta:.4f}".encode()
        return m[1] + b",".join(vals)

    return re.sub(rb"(?m)^(POSITION_\d+=)([^\r\n]+)", translate, raw)
