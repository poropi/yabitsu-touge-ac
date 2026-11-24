"""Read back the assembled KN5s and check contact, paint and closures."""
from collections import defaultdict
import re
import struct

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from . import kn5_patch, nagoki_i06 as i06, nagoki_legacy as legacy, nagoki_start as start
from . import town, town_ground
from .acobjects import DUMMY_Z_OFFSET
from .ailine import POINT
from .nagoki_surface import surface

PITCH = .10
ROUGH_SPAN = 4.
ROAD_ROUGH = .003
ROAD_STEP = .002
ENTRANCE_STEP = .005
ENTRANCE_FOLD = 6.
WALL_HEIGHT = 1.5
DESIGN_LIMIT = .005
SPEEDS = {"road": 60, "junction": 20, "entrance": 15, "access": 60, "join": 60,
          "edge_diagnostic": 60, "diagnostic": 60}


def detrend(heights):
    return heights - np.linspace(heights[0], heights[-1], len(heights))


def vertical_acceleration(heights, speed_kmh):
    """Gaussian smoothing at 1 m sigma, then central differences at 10 cm."""
    residual = detrend(heights)
    pad = round(4 / PITCH) + 2
    padded = np.pad(residual, pad, mode="reflect", reflect_type="odd")
    smooth = gaussian_filter1d(padded, 1 / PITCH)
    curvature = (smooth[pad + 1:-pad + 1] - 2 * smooth[pad:-pad]
                 + smooth[pad - 1:-pad - 1]) / PITCH ** 2
    return abs(curvature) * (speed_kmh / 3.6) ** 2


def design_wave(residual):
    """Difference of centered 5 m and 40 m box filters."""
    pad = round(20 / PITCH)
    padded = np.pad(detrend(residual), pad, mode="reflect", reflect_type="odd")
    small, large = (uniform_filter1d(padded, round(span / PITCH) + 1) for span in (5, 40))
    return (small - large)[pad:-pad]


def package_geometry(package, model, *, layout="s3_up", historical=False):
    raw = (package / f"models_{layout}.ini").read_bytes()
    files = re.findall(rb"(?m)^FILE=([^\r\n]+)", raw)
    if not files:
        raise ValueError(f"{layout} のKN5一覧がありません")
    props = defaultdict(list)
    x0, y0, x1, y1 = model.region.buffer(10).bounds
    for rel in files:
        with kn5_patch.open_flat(package / rel.decode()) as flat:
            for name, node in flat.nodes.items():
                if not legacy.nearby(node, (x0, y0, x1, y1)):
                    continue
                collision = next((k for k in ("ROAD", "GRASS", "WALL") if name.startswith(f"1{k}_")), None)
                if collision:
                    kind = collision
                elif name.startswith(("LINES_", "dress_centre_", "dress_edge")):
                    mat = flat.materials[node.material]
                    if mat in ("line_orange", "dress_line_orange"):
                        kind = "orange"
                    elif mat in ("nagoki_start_road_005", "nagoki_start_road_020"):
                        kind = "orange" if historical else "detail_paint"
                    elif mat in ("line_white", "dress_line_white") or name.startswith("LINES_i06_line_white"):
                        kind = "white"
                    else:
                        continue
                else:
                    continue
                tri = legacy.tris(flat, node)
                lo, hi = tri.min(1), tri.max(1)
                keep = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
                if keep.any():
                    props[kind].append(tri[keep])
                    if name.startswith(("1ROAD_i06_seven_", "1WALL_i06_town_", "LINES_town_000", "LINES_i06_")):
                        props[name].append(tri[keep])
    return props


def sample_line(path, pitch=PITCH):
    distance = np.r_[np.arange(0., path.length, pitch), path.length]
    xy = shapely.get_coordinates(shapely.line_interpolate_point(path, distance))
    return distance, xy


def smooth_tire_path(line):
    _, xy = sample_line(line)
    return LineString(gaussian_filter1d(xy, sigma=2.2 / PITCH, axis=0, mode="nearest"))


def section_path(profile, begin, end, lane, wheel):
    sec = profile.sec
    s = np.r_[np.arange(begin, end, PITCH), end]
    heading = np.interp(s, sec.s, profile.heading)
    xy = np.column_stack([np.interp(s, sec.s, f) for f in (sec.x, sec.y)])
    width = np.interp(s, sec.s, sec.hw_left if lane >= 0 else sec.hw_right)
    offset = lane * width / 2 + wheel
    return LineString(xy + offset[:, None] * np.column_stack((-np.sin(heading), np.cos(heading))))


def offset_path(path, offset):
    """Create a wheel trace following the driver's XY heading."""
    _, xy = sample_line(path)
    direction = np.gradient(xy, axis=0)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return LineString(xy + offset * np.column_stack((-direction[:, 1], direction[:, 0])))


def lane_paths(grade):
    model = grade.model
    profile = town_ground.RoadProfile(model.sec)
    for lane in (-1, 1):
        for wheel in (-.85, .85):
            path = section_path(profile, model.main_skip[0], grade.end + 3, lane, wheel)
            yield f"r70_{lane:+}_{wheel:+}", "road", path
    yield "r70_centre_diagnostic", "diagnostic", section_path(profile, model.main_skip[0], grade.end + 3, 0, 0)
    axis = i06.trunk_axis(model)
    # The intended rounded trajectory goes through OSM polyline bends. At
    # either end the physical road stops with the polygon at the town circle.
    center = axis.project(Point(*model.center))
    arms = [line for line in town._lines(axis.intersection(model.region)) if line.distance(Point(*model.center)) < 1]
    if len(arms) != 1:
        raise ValueError("国道の検査線が町の中でつながりません")
    cut = arms[0]
    for lane in (-1, 1):
        for wheel in (-.85, .85):
            path = smooth_tire_path(cut.offset_curve(lane * 2.5 + wheel))
            d, xy = sample_line(path)
            station = shapely.line_locate_point(axis, shapely.points(xy)) - center
            is_east = station > 0
            if axis.coords[0][0] > axis.coords[-1][0]:
                is_east = ~is_east
                station = -station
            for label, select in (("east", is_east), ("west", ~is_east)):
                valid = select & (station >= -48) & (station <= 22)
                valid &= shapely.covers(grade.parking.drivable, shapely.points(xy))
                if valid.sum() < 2:
                    raise ValueError(f"国道の{label}側の検査線がありません")
                yield f"r246_{label}_{lane:+}_{wheel:+}", "road", LineString(xy[valid])


def join_paths(grade):
    sec = grade.model.sec
    profile = town_ground.RoadProfile(sec)
    left, right = (np.interp(grade.end, sec.s, widths) for widths in (sec.hw_left, sec.hw_right))
    for offset in np.linspace(-right - .55, left + .55, 23):
        kind = "join" if -right <= offset <= left else "edge_diagnostic"
        yield (f"north_join_{offset:+.3f}", kind,
               section_path(profile, grade.end - 4.6, grade.end + .6, 0, offset))


def junction_paths(grade):
    model = grade.model
    sec = model.sec
    axis = i06.trunk_axis(model)
    click = Point(*model.center)
    station = axis.project(click)
    south = next(line for way, line, *_ in model._roads if way["tags"].get("ref") == "704")
    south_s = south.project(click)
    # End points on each arm, inside the old closures. The lateral offsets
    # follow left-hand traffic. Curves are tangent to the arms at each end.
    ends = {
        "north": (np.array([np.interp(13., sec.s, a) for a in (sec.x, sec.y)]),
                  np.array([np.interp(14., sec.s, a) for a in (sec.x, sec.y)])),
        "south": tuple(np.asarray(south.interpolate(south_s - d).coords[0]) for d in (10., 11.)),
        "east": tuple(np.asarray(axis.interpolate(station - d).coords[0]) for d in (14., 15.)),
        "west": tuple(np.asarray(axis.interpolate(station + d).coords[0]) for d in (14., 15.)),
    }
    if ends["east"][0][0] < ends["west"][0][0]:
        ends["east"], ends["west"] = ends["west"], ends["east"]
    for first, (a, a1) in ends.items():
        outward = (a1 - a) / np.linalg.norm(a1 - a)
        for last, (b, b1) in ends.items():
            if first == last:
                continue
            arrive = (b1 - b) / np.linalg.norm(b1 - b)
            p0 = a + 1.7 * np.array([outward[1], -outward[0]])
            p3 = b + 1.7 * np.array([-arrive[1], arrive[0]])
            control = min(np.linalg.norm(p3 - p0) * .48, 13.)
            p1 = p0 - control * outward
            p2 = p3 - control * arrive
            t = np.linspace(0, 1, 241)[:, None]
            curve = LineString((1-t)**3 * p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3)
            for wheel in (-.85, .85):
                yield f"junction_{first}_{last}_{wheel:+}", "junction", offset_path(curve, wheel)


def parking_paths(grade):
    for entry in grade.parking.entrances:
        for wheel in (-.85, .85):
            yield f"seven_{entry.name}_{wheel:+}", "entrance", offset_path(entry.axis, wheel)
    # Include the road segment that was on the other side of the old 246 gate.
    west = next(e for e in grade.parking.entrances if e.name == "国道246号")
    axis = i06.trunk_axis(grade.model)
    mouth = axis.project(west.mouth.centroid)
    junction = axis.project(Point(*grade.model.center))
    approach = substring(axis, min(mouth, junction), max(mouth, junction))
    yield "seven_246_approach", "access", smooth_tire_path(approach)


def intervals(path, layer):
    """Stations at exactly the KN5 triangle edges met by the path."""
    coords = np.asarray(path.coords)
    segment = shapely.linestrings(np.stack((coords[:-1], coords[1:]), axis=1))
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    i, j = layer.tree.query(segment, predicate="intersects")
    hits = shapely.intersection(segment[i], layer.tree.geometries[j])
    vertices, owners = shapely.get_coordinates(hits, return_index=True)
    at = i[owners]
    along = distance[at] + np.linalg.norm(vertices - coords[at], axis=1)
    return np.unique(np.r_[0., along, distance[-1]].round(7))


def drive_profile(path, contact, *, speed=None):
    d, xy = sample_line(path)
    z = contact.height(xy)
    valid = np.isfinite(z)
    pairs = valid[1:] & valid[:-1]
    changes = np.diff(np.where(valid, z, 0.))
    rise = abs(changes[pairs]).max(initial=0)
    grade = np.arctan2(changes, np.diff(d))
    fold = np.degrees(abs(np.diff(grade))[pairs[1:] & pairs[:-1]]).max(initial=0)
    window = round(ROUGH_SPAN / PITCH) + 1
    kernel = np.full(window, 1 / window)
    rough_xy = None
    if len(z) >= window:
        centered = np.where(valid, z, 0.)
        rough = centered[window // 2:-(window // 2)] - np.convolve(centered, kernel, mode="valid")
        selected = np.flatnonzero(np.convolve(valid, np.ones(window), mode="valid") == window)
        if len(selected):
            worst = selected[abs(rough[selected]).argmax()]
            rough_xy = xy[worst + window // 2].tolist()
            rough = abs(rough[worst])
        else:
            rough = 0.
    else:
        rough = 0.
    edge = intervals(path, contact)
    length = np.diff(edge)
    interior = length > .0001
    # Interpolate the one-sided planes from interior points rather than
    # counting normal grade as a step over 10 cm.
    positions = np.concatenate((edge[:-1] + .25 * length, edge[:-1] + .75 * length))
    h1, h2 = np.split(contact.height(shapely.get_coordinates(shapely.line_interpolate_point(path, positions))), 2)
    ok = np.isfinite(h1) & np.isfinite(h2) & interior
    with np.errstate(invalid="ignore"):
        left, right = h1 - (h2-h1)/2, h2 + (h2-h1)/2
    retained = np.flatnonzero(interior)
    i, j = retained[:-1], retained[1:]
    common = ok[i] & ok[j]
    jumps = abs(left[j[common]] - right[i[common]])
    step = jumps.max(initial=0)
    step_xy = (list(path.interpolate(edge[j[common][jumps.argmax()]]).coords[0]) if len(jumps) else None)
    hole_len = length[interior & ~ok].sum()
    result = {"samples": len(z), "missing_samples": int((~valid).sum()), "hole_length_m": float(hole_len),
            "adjacent_delta_m": float(rise), "step_m": float(step), "step_xy": step_xy,
            "roughness_4m_m": float(rough), "roughness_xy": rough_xy,
              "fold_deg": float(fold)}
    # The endpoint is sampled for continuity but can be less than one pitch
    # from its neighbor. Derivatives only use the regular grid.
    uniform = len(d) if len(d) < 2 or abs(d[-1] - d[-2] - PITCH) < 1e-8 else len(d) - 1
    regular = z[:uniform]
    if speed is not None:
        indices = np.split(np.flatnonzero(np.isfinite(regular)),
                           np.flatnonzero(np.diff(np.flatnonzero(np.isfinite(regular))) > 1) + 1)
        candidates = [(run, vertical_acceleration(regular[run], speed)) for run in indices if len(run) >= 3]
        if candidates:
            run, accel = max(candidates, key=lambda row: row[1].max())
            peak = accel.argmax()
            result.update(acceleration_mps2=float(accel[peak]), acceleration_xy=xy[run[peak]].tolist())
        else:
            result.update(acceleration_mps2=None, acceleration_xy=None)
    for span in (1., 2.5):
        n = round(span / PITCH)
        with np.errstate(invalid="ignore"):
            angle = np.arctan2(regular[n:] - regular[:-n], span)
            difference = abs(angle[n:] - angle[:-n])
        result[f"fold_{span:g}m_deg"] = float(np.degrees(difference[np.isfinite(difference)].max(initial=0)))
    return result


def section_design_checks(grade, old, new):
    sec = grade.model.sec
    profile = town_ground.RoadProfile(sec)
    stations = np.arange(50., grade.end + 20, PITCH)
    heading = np.interp(stations, sec.s, profile.heading)
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    axis = np.column_stack([np.interp(stations, sec.s, values) for values in (sec.x, sec.y)])
    selected = (stations >= 75.) & (stations <= grade.end)
    result = {}
    for lane, widths in ((-1, sec.hw_right), (1, sec.hw_left)):
        for wheel in (-.85, .85):
            lateral = lane * np.interp(stations, sec.s, widths) / 2 + wheel
            xy = axis + lateral[:, None] * normal
            expected, _ = profile.surface(stations, lateral)
            rows = {}
            for name, contact in (("before", old), ("after", new)):
                residual = contact.height(xy) - expected
                missing = int((~np.isfinite(residual)).sum())
                band = abs(design_wave(residual))[selected] if not missing else None
                rows[name] = {"band_m": float(band.max()) if band is not None else None,
                              "station_m": float(stations[selected][band.argmax()]) if band is not None else None,
                              "missing_samples": missing}
            result[f"r70_{lane:+}_{wheel:+}"] = rows
    return result


def compare_profiles(grade, before, after):
    # WALL includes overhead traffic signals and gantries. Check their swept
    # body clearance separately from the two surfaces that support tires.
    old = surface([*before["ROAD"], *before["GRASS"]])
    new = surface([*after["ROAD"], *after["GRASS"]])
    profiles, bad = {}, []
    for name, kind, path in [*lane_paths(grade), *join_paths(grade), *junction_paths(grade), *parking_paths(grade)]:
        prior = drive_profile(path, old, speed=SPEEDS[kind])
        current = drive_profile(path, new, speed=SPEEDS[kind])
        profiles[name] = {"kind": kind, "before": prior, "after": current}
        step = ENTRANCE_STEP if kind == "entrance" else ROAD_STEP
        if (current["missing_samples"] or current["hole_length_m"] > i06.GEOMETRY_TOL
                or current["step_m"] > step
                or kind == "road" and current["roughness_4m_m"] > ROAD_ROUGH
                or kind == "entrance" and current["fold_deg"] > ENTRANCE_FOLD):
            bad.append(name)
    return profiles, bad


def wall_projections(walls):
    return shapely.convex_hull(shapely.multipoints(walls[..., :2]))


def obstructing_walls(walls, area, roads):
    projected = wall_projections(walls)
    hits = shapely.intersection(projected, area)
    vertices, owner = shapely.get_coordinates(hits, return_index=True)
    if not len(vertices):
        return 0
    road = roads.height(vertices)
    lower = np.full(len(walls), np.inf)
    upper = np.full(len(walls), -np.inf)
    np.minimum.at(lower, owner, road)
    np.maximum.at(upper, owner, road)
    return int(((walls[..., 2].min(1) <= upper + WALL_HEIGHT)
                & (walls[..., 2].max(1) >= lower - .002)).sum())


def parking_checks(grade, geometry):
    plan = grade.parking
    roads = surface(geometry["ROAD"])
    grass = start.footprint(np.concatenate(geometry["GRASS"])) if geometry["GRASS"] else Polygon()
    walls = np.concatenate(geometry["WALL"]) if geometry["WALL"] else np.empty((0, 3, 3))
    road_plan = start.footprint(roads.tri)
    paving = [tri for name, parts in geometry.items() if name.startswith("1ROAD_i06_seven_") for tri in parts]
    footprint = start.footprint(np.concatenate(paving)) if paving else Polygon()
    floor_gap = plan.floor.buffer(-.001).difference(footprint.buffer(.001)).area
    floor_grass = plan.floor.buffer(-.001).intersection(grass).area
    name, _, path = next(row for row in parking_paths(grade) if row[1] == "access")
    corridor = path.buffer(i06.VEHICLE_HALF_WIDTH, cap_style="flat")
    entrances = {name: {"wall_triangles": obstructing_walls(walls, corridor, roads)}}
    for entry in plan.entrances:
        corridor = entry.axis.buffer(i06.VEHICLE_HALF_WIDTH, cap_style="flat")
        entrances[entry.name] = {
            "wall_triangles": obstructing_walls(walls, corridor, roads),
            "grass_m2": float(corridor.buffer(-.001).intersection(grass).area),
            "missing_road_m2": float(corridor.buffer(-.001).difference(road_plan.buffer(.001)).area),
        }
    outside = plan.drivable.boundary.difference(grade.original.drivable().boundary.buffer(i06.GEOMETRY_TOL))
    wall_faces = [t for name, parts in geometry.items() if name.startswith("1WALL_i06_town_") for t in parts]
    outlines = shapely.union_all(wall_projections(np.concatenate(wall_faces))) if wall_faces else Polygon()
    missing = outside.difference(outlines.buffer(.002))
    return {"entrances": entrances, "floor_gap_m2": float(floor_gap), "grass_on_floor_m2": float(floor_grass),
            "open_boundary_m": float(missing.length),
            "wall_height_m": float(town_objects_height(wall_faces))}


def town_objects_height(walls):
    if not walls:
        return 0.
    faces = np.concatenate(walls)
    z = np.sort(faces[..., 2], axis=1)
    return float((z[:, -1] - z[:, 0]).min())


def paint_shapes(geometry, key):
    return start.footprint(np.concatenate(geometry[key])) if geometry[key] else Polygon()


def line_profile(axis, paint, first, last, *, half_width=.9):
    s = np.r_[np.arange(first, last, .2), last]
    xy = shapely.get_coordinates(shapely.line_interpolate_point(axis, s))
    tangent = shapely.get_coordinates(shapely.line_interpolate_point(axis, s + .05)) - shapely.get_coordinates(
        shapely.line_interpolate_point(axis, s - .05))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    crosses = shapely.linestrings(np.stack((xy - half_width * normal, xy + half_width * normal), axis=1))
    slices = shapely.intersection(crosses, paint)
    offsets, blank, double = [], [], []
    for i, cut in enumerate(slices):
        bands = [part for part in town._lines(cut) if part.length > .01]
        if len(bands) > 1:
            double.append(float(s[i]))
        if not bands:
            blank.append(float(s[i]))
        else:
            offsets.extend(abs((np.asarray(band.interpolate(.5, normalized=True).coords[0]) - xy[i]) @ normal[i])
                           for band in bands)
    longest = 0.
    if blank:
        runs = np.split(blank, np.flatnonzero(np.diff(blank) > .21) + 1)
        longest = max(part[-1] - part[0] + .2 for part in runs)
    return {"samples": len(s), "worst_offset_m": float(max(offsets)) if offsets else None,
            "missing_samples": len(blank), "max_gap_m": float(longest), "double_samples": len(double)}


def line_checks(grade, before, after):
    sec = grade.model.sec
    relevant = (sec.s >= grade.model.main_skip[0]) & (sec.s <= grade.end + 6)
    main = LineString(np.column_stack((sec.x, sec.y))[relevant])
    old_orange, new_orange = (paint_shapes(data, "orange").buffer(.0015) for data in (before, after))
    profiles = {}
    # Use the continuous part of the orange line through the join. Its
    # southern end starts outside the intersection's no-line polygon.
    axes = {"県道70号北": (main, 31, grade.end + 2)}
    for label, predicate in (("国道246号東", lambda p: p.x > grade.model.center[0]),
                             ("国道246号西", lambda p: p.x < grade.model.center[0])):
        roads = [ln for ln in town._lines(i06.trunk_axis(grade.model).intersection(grade.model.region)
                                        .difference(Point(*grade.model.center).buffer(town.R_BOX + 1)))
                 if predicate(ln.interpolate(.5, normalized=True))]
        line = max(roads, key=lambda ln: ln.length)
        axes[label] = line, .5, line.length - .5
    south = next(line for way, line, *_ in grade.model._roads if way["tags"].get("ref") == "704")
    parts = town._lines(south.intersection(grade.model.region).difference(
        Point(*grade.model.center).buffer(town.R_BOX + 1)))
    s = max(parts, key=lambda ln: ln.length)
    axes["南の腕"] = s, .5, s.length - .5
    for name, (axis, lo, hi) in axes.items():
        profiles[name] = {key: line_profile(axis, shape, lo, hi)
                          for key, shape in (("before", old_orange), ("after", new_orange))}
    old_white, new_white = (paint_shapes(data, "white").buffer(.0015) for data in (before, after))
    stations = np.linspace(grade.end - 6, grade.end + 2, 41)
    xy = np.column_stack([np.interp(stations, sec.s, f) for f in (sec.x, sec.y)])
    heading = np.interp(stations, sec.s, np.unwrap(sec.heading))
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    inset = town.EDGE_INSET - .25 * i06.fade((stations - grade.end + 8) / 8)
    edges = {}
    for name, side, widths in (("left", 1, sec.hw_left), ("right", -1, sec.hw_right)):
        anchor = LineString(xy + side * normal * (np.interp(stations, sec.s, widths) - inset)[:, None])
        edges[name] = {
            key: line_profile(anchor, paint, .05, anchor.length - .05, half_width=.6)
            for key, paint in (("before", old_white), ("after", new_white))
        }
    native = {"line_orange": ["LINES_town_000"], "line_white": [
        name for name in after if name.startswith("LINES_i06_line_white")]}
    coverage = {}
    for material, names in native.items():
        actual = shapely.union_all([paint_shapes(after, name) for name in names])
        expected = grade.lanes[material]
        coverage[material] = {
            "missing_m2": float(expected.buffer(-.012).difference(actual.buffer(.001)).area),
            "off_axis_m2": float(actual.difference(expected.buffer(.002)).area),
        }
    native_lane = shapely.union_all(list(grade.lanes.values()))
    paint_conflict = paint_shapes(after, "detail_paint").intersection(native_lane).area
    return {"centerlines": profiles, "north_edge_join": edges, "native_lane_coverage": coverage,
            "detail_paint_overlap_m2": float(paint_conflict)}


def surface_clearance(tri, support):
    """Check the interior and three points near the corners of each face."""
    weights = np.array([[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
    points = (weights @ tri).reshape(-1, 3)
    below = support.height(points[:, :2])
    valid = np.isfinite(below)
    delta = points[valid, 2] - below[valid]
    return {"points": len(points), "unsupported": int((~valid).sum()),
            "min_m": float(delta.min()) if len(delta) else None,
            "max_m": float(delta.max()) if len(delta) else None}


def layout_contacts(package, grade, road, layout_names):
    region = grade.model.region.buffer(i06.GEOMETRY_TOL)
    result = {}
    for layout in layout_names:
        ai_file = package / layout / "ai/fast_lane.ai"
        with ai_file.open("rb") as f:
            _, count, _, _ = struct.unpack("<4i", f.read(16))
            points = np.fromfile(f, POINT, count=count)["pos"]
        xy = points[:, [0, 2]] * [1, -1]
        inside = shapely.covers(region, shapely.points(xy))
        ai_error = abs(points[inside, 1] - road.height(xy[inside]))
        objects = {}
        with kn5_patch.open_flat(package / f"{layout}_objects.kn5") as flat:
            for name, node in flat.nodes.items():
                if name.startswith(("AC_START_", "AC_HOTLAP_START_", "AC_PIT_")):
                    x, y, z = struct.unpack_from("<3f", flat.data, node.end - 16)
                    if region.covers(Point(x, -z)):
                        height = road.height(np.array([[x, -z]]))[0]
                        objects[name] = float(y - height - DUMMY_Z_OFFSET) if np.isfinite(height) else None
        result[layout] = {"ai_points": int(inside.sum()), "ai_missing": int((~np.isfinite(ai_error)).sum()),
                          "ai_max_abs_m": float(ai_error[np.isfinite(ai_error)].max(initial=0)),
                          "dummy_errors_m": objects}
    return result


def compare_packages(grade, before_path, after_path, layout_names):
    before = package_geometry(before_path, grade.model, historical=True)
    after = package_geometry(after_path, grade.model)
    profiles, bad = compare_profiles(grade, before, after)
    parking = parking_checks(grade, after)
    lines = line_checks(grade, before, after)
    roads = surface(after["ROAD"])
    layouts = layout_contacts(after_path, grade, roads, layout_names)
    for name, row in layouts.items():
        if (not row["ai_points"] or row["ai_missing"] or row["ai_max_abs_m"] > .01
                or any(error is None or abs(error) > .01 for error in row["dummy_errors_m"].values())):
            bad.append(name + " AI/grid")
    if (parking["floor_gap_m2"] > 1e-4 or parking["grass_on_floor_m2"] > 1e-4
            or parking["open_boundary_m"] > .02 or parking["wall_height_m"] < WALL_HEIGHT
            or any(any(value > 1e-4 for value in result.values()) for result in parking["entrances"].values())):
        bad.append("seven_collision")
    for name, metrics in {**lines["centerlines"], **lines["north_edge_join"]}.items():
        current = metrics["after"]
        if (current["worst_offset_m"] is None or current["worst_offset_m"] > .1
                or current["max_gap_m"] > .21 or current["double_samples"]):
            bad.append(name)
    for name, row in lines["native_lane_coverage"].items():
        if row["missing_m2"] > .01 or row["off_axis_m2"] > .01:
            bad.append(name)
    if lines["detail_paint_overlap_m2"] > .001:
        bad.append("lane_marking_overlap")
    lane_tri = [tri for name, parts in after.items() if name.startswith(("LINES_town_000", "LINES_i06_")) for tri in parts]
    line_height = surface_clearance(np.concatenate(lane_tri) if lane_tri else np.empty((0, 3, 3)), roads)
    lines["clearance"] = line_height
    if (line_height["unsupported"] or not line_height["points"]
            or line_height["min_m"] < .002 or line_height["max_m"] > .008):
        bad.append("lane_height")
    return {"paths": profiles, "parking": parking, "lane_markings": lines, "failures": bad,
            "layout_contacts": layouts,
            "limits": {"sample_m": PITCH, "roughness_window_m": ROUGH_SPAN, "road_roughness_m": ROAD_ROUGH,
                       "road_step_m": ROAD_STEP, "entrance_step_m": ENTRANCE_STEP,
                       "entrance_fold_deg": ENTRANCE_FOLD, "vehicle_width_m": 2 * i06.VEHICLE_HALF_WIDTH,
                       "vehicle_height_m": WALL_HEIGHT}}
