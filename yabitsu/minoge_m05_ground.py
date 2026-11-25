"""Paving and parcel constraints for the revised Minoge trial."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPoint, Point

from . import geo, kn5_patch
from .kominoge_split import pieces, taper
from .kominoge_t04_placement import Height, footprints

# The visible masonry is supported by photographs of these specific parcels.
# Other gaps are resolved by changing ground or the elevation of the object.
STONE = {
    "m03_H21": (2.95, "h21_drive"),
    "m03_g_east_white_a": (3.70, "m110_f"),
    "m03_g_east_white_b": (3.10, "m050_b"),
    "m03_g_west_white_a": (1.15, "m150_f"),
    "m03_g_west_white_b": (1.30, "m080_b"),
    "m03_g_east_black": (2.00, "m080_right"),
    "m03_g_west_drive_upper": (1.95, "m110_b"),
    "m03_g_west_garden1": (2.10, "m050_b"),
    "m03_g_bridge_yard": (2.35, "bridge_house"),
    "m03_g_east_mesh": (2.50, "m150_right"),
    "m03_g_parking_block": (2.80, "p110_right"),
}


def footing_limit(key):
    return STONE.get(key, (0., ""))[0]


class YardSurface:
    def __init__(self, ground, points, levels):
        self.ground = ground
        self.center = points.mean(0)
        self.estimate = RBFInterpolator(points - self.center, levels, smoothing=.7)
        self.patches = []

    def __call__(self, points):
        xy = np.atleast_2d(points)
        layout = self.ground.layout
        station, lateral = layout.coordinates(xy)
        edge = layout.width(station, 1) + .60
        rim_xy = layout.at(station, edge - .014)
        rim = self.ground.verge(rim_xy)
        rim = np.where(np.isfinite(rim), rim, self.ground.road_z(layout.at(station, edge - .60)) - .018)
        blend = taper((lateral - edge) / 3.7)
        level = rim + blend * (self.estimate(xy - self.center) - rim)
        surface = level.copy()
        prior = np.zeros(len(xy))
        points = shapely.points(xy)
        for area, center, reference, slope, margin in self.patches:
            dist = shapely.distance(area, points)
            influence = taper(1 - dist / margin)
            influence *= taper((lateral - edge) / .65)
            # A patch over a footing takes priority over the transition
            # apron around a neighboring footprint.
            depth = np.where(dist == 0, shapely.distance(area.boundary, points), 0.)
            rank = influence + .1 * np.minimum(depth, .70)
            update = rank > prior
            target = reference + (xy[update] - center) @ slope
            surface[update] = level[update] + influence[update] * (target - level[update])
            prior[update] = rank[update]
        return surface


def real_bus_position(bus_layout, calibration, wheels):
    """Convert photographed axle centers to the origin of the approved bus."""
    origin = bus_layout["origin"]
    center = np.asarray(geo.to_local(origin["lat"], origin["lon"]))
    a, b = (np.array(calibration["points"][f"bus_{end}_hub"])[:2] for end in ("front", "rear"))
    along = (a - b) / np.linalg.norm(a - b)
    wheel_center = np.mean(wheels[:, 1])
    return center + (a + b) / 2 - along * wheel_center


def bus_position(layout, ground, vertices, wheels, bus_layout, calibration, facilities, pits):
    heading = np.radians(layout.spec["bus_heading_deg"])
    forward = np.array([np.sin(heading), np.cos(heading)])
    yaw = Rotation.from_euler("z", -heading).as_matrix()
    outline = MultiPoint(vertices @ yaw[:2, :2].T).convex_hull
    real = real_bus_position(bus_layout, calibration, wheels)
    entries = layout.at(np.arange(69., 103.5, .5), 4.4)
    reserved = []
    obstacles = shapely.union_all(facilities)
    for xy, pit in zip(layout.pits[:, :2], pits, strict=True):
        # Reserve the swept width in the direction the car is facing until
        # it can turn toward a road entrance.
        clear = [LineString([xy, xy + forward * 3.0, exit_xy]) for exit_xy in entries]
        clear = [path for path in clear if ground.yard.buffer(.20).covers(path)
                 and path.distance(obstacles) >= 1.20]
        if not clear:
            raise ValueError("ピットの正面から道路への通路を確保できません")
        reserved.append((pit, clear))
    forbidden = shapely.union_all([obstacles.buffer(.28), ground.pavement.buffer(.16),
                                 *(pit.buffer(.25) for pit, _ in reserved)])
    offset = np.arange(-11., 11.01, .10)
    dx, dy = np.meshgrid(offset, offset)
    offsets = np.c_[dx.ravel(), dy.ravel()]
    # Sort by displacement in the horizontal plane, then use the first pose
    # which keeps each pit and at least one width-checked egress open.
    for delta in offsets[np.argsort(np.linalg.norm(offsets, axis=1), kind="stable")]:
        pos = real + delta
        if not ground.yard.covers(Point(pos)):
            continue
        candidate = translate(outline, *pos)
        if (not ground.yard.covers(candidate) or candidate.intersects(forbidden)
                or any(not any(path.distance(candidate) >= 1.20 for path in paths)
                       for _, paths in reserved)):
            continue
        return pos, real, candidate
    raise ValueError("広場内に写真の方位を保ったバスとピットの通路を確保できません")


def prepare_yard(ground, by_id, layout_data, calibration, pits):
    layout = ground.layout
    baseline = ground.z
    src = np.r_[geo.to_local(layout_data["origin"]["lat"], layout_data["origin"]["lon"]),
                layout_data["origin"]["reference_profile_elevation_m"]]
    terminal_shapes = []
    flat_groups = []
    hard = []
    rows = {row["id"]: row for row in layout_data["objects"]}
    for key, parts in by_id.items():
        if key not in rows or not key.startswith("terminal_"):
            continue
        vertices = np.concatenate([v[:, :3] for _, v, _ in parts]) + src
        base = vertices[vertices[:, 2] <= vertices[:, 2].min() + .027]
        anchor = np.asarray(rows[key]["root_enu_m"]) + src
        if not ground.yard.covers(Point(anchor[:2])):
            continue
        if rows[key].get("collision"):
            terminal_shapes.append(MultiPoint(vertices[:, :2]).convex_hull)
        # Map boards sit near the associated stonework. Their own vertical
        # offsets are checked during placement, not used as pavement surveys.
        if key in {"terminal_toilet", "terminal_lantern", "terminal_enclosure",
                   "terminal_park_wall", "terminal_telephone", "terminal_register",
                   "terminal_bins", "terminal_cone_4"}:
            hard.append([*anchor[:2], float(np.median(base[:, 2]))])
        if key not in {"terminal_alight", "terminal_postbox", "terminal_vending", "terminal_shop_eave"}:
            pad = MultiPoint(base[:, :2]).convex_hull.buffer(.30, quad_segs=3)
            flat_groups.append((key, pad, anchor[:2]))
    bus = by_id["kanachu_bus"]
    bus_vertices = np.concatenate([v[:, :2] for _, v, _ in bus])
    wheels = np.array([np.concatenate([v[:, :3] for p, v, _ in bus if p["object"] == name]).mean(0)
                       for name in sorted({p["object"] for p, _, _ in bus if p["object"].startswith("Bus_wheel_")})])
    pos, real, bus_outline = bus_position(layout, ground, bus_vertices, wheels,
                                          layout_data, calibration, terminal_shapes, pits)
    layout.features["bus_candidate"] = np.array([pos])
    # GSI samples provide the wide shape. Photogrammetric feet carry
    # greater weight around structures, where the grid smooths short slope changes.
    lo, hi = np.asarray(ground.yard.bounds).reshape(2, 2)
    x, y = np.meshgrid(np.arange(lo[0], hi[0], 3.3), np.arange(lo[1], hi[1], 3.3))
    points = np.c_[x.ravel(), y.ravel()]
    points = points[shapely.contains_xy(ground.yard, *points.T)]
    anchors = np.asarray(hard)
    away = shapely.distance(MultiPoint(anchors[:, :2]), shapely.points(points)) > 2.15
    points = points[away]
    dem = ground.dem(points)
    keep = np.isfinite(dem)
    surface = YardSurface(ground, np.r_[points[keep], anchors[:, :2]],
                          np.r_[dem[keep] + .20, anchors[:, 2]])
    levels = surface(np.array([q for _, _, q in flat_groups]))
    anchor_levels = {tuple(p[:2]): float(p[2]) for p in anchors}
    for (key, area, center), level in zip(flat_groups, levels, strict=True):
        if key in {"terminal_toilet", "terminal_enclosure", "terminal_bins"}:
            level = anchor_levels[tuple(center)]
        surface.patches.append((area, center, level, np.zeros(2), 1.25))
    level = surface(pos[None])[0]
    # The measured hub difference is 0.132 m across a 4.39 m wheelbase.
    heading = np.radians(layout.spec["bus_heading_deg"])
    slope = .030 * np.array([np.sin(heading), np.cos(heading)])
    surface.patches.append((bus_outline.buffer(.20), pos, level, slope, 2.4))
    rows = pieces("1ROAD_m05_yard", ground.yard, lambda x, y: surface(np.c_[x, y]), 0.,
                  "m05_yard", cell=.39, uv_scale=3.2)
    floor = Height(np.concatenate([v[f] for _, v, f, _, _, _ in rows]))
    ground.yard_z = surface
    ground.yard_mesh = floor
    ground.before_m05 = baseline

    def height(xy):
        xy = np.atleast_2d(xy)
        old = baseline(xy)
        z = floor(xy)
        return np.where(np.isfinite(z), z, old)

    ground.z = height
    report = {"model_reference_xy_m": real.tolist(), "bus_xy_m": pos.tolist(),
              "bus_lat_lon": [float(v) for v in geo.from_local(*pos)],
              "bus_shift_m": float(np.linalg.norm(pos - real)),
              "reference_feet": [{"xy_m": p[:2].tolist(), "m01_m": float(p[2]),
                                  "dem_m": float(ground.dem(p[None, :2])[0]),
                                  "new_m": float(surface(p[None, :2])[0])} for p in anchors]}
    return rows, report


def entrances(layout, ground, main, settings):
    """Expose the two existing inclined side roads and join the southern gravel apron."""
    passages = {}
    with kn5_patch.open_flat(main) as flat:
        for key, node_name in settings["existing_paved_access"].items():
            node = flat.nodes[node_name]
            v, f = node.mesh(flat.data)
            tri = kn5_patch.world_vertices(v)[f]
            passages[key] = (footprints(tri).intersection(layout.scope).difference(ground.pavement),
                             Height(tri))
    choice = settings["south_gravel_access"]
    station = np.array(choice["station_lateral_m"])[:, 0]
    local = np.array(choice["station_lateral_m"])[:, 1]
    points = layout.at(station, local)
    south = shapely.Polygon(points).difference(ground.pavement.buffer(.006)).intersection(layout.scope)
    start, end = np.array(choice["center_station_lateral_m"]).T
    line_xy = layout.at(start, end)
    z = ground.road_z(layout.edges(start, -1)) + np.array(choice["height_above_road_m"])
    center = LineString(line_xy)
    run = np.r_[0, np.linalg.norm(np.diff(line_xy, axis=0), axis=1).cumsum()]

    def gravel(xy):
        s, lateral = layout.coordinates(xy)
        t = shapely.line_locate_point(center, shapely.points(xy))
        y = np.interp(t, run, z)
        edge = layout.width(s, -1) + .60
        edge_z = ground.road_z(layout.edges(s, -1)) - .022
        return edge_z + taper((-lateral - edge) / 1.8) * (y - edge_z)

    passages["south_gravel"] = (south, gravel)
    origin = np.asarray(geo.to_local(35.41571, 139.2285))
    apron = shapely.Polygon(origin + [[22.36, -10.85], [23.26, -5.10], [30.11, -4.92],
                                      [35.47, -6.48], [34.25, -10.34], [26.64, -11.69]])
    road = passages["east_fork"][0]
    apron = apron.difference(ground.pavement.union(road))
    def concrete(xy):
        return 316.87 + .126 * (xy[:, 0] - origin[0] - 23.0) + .021 * (xy[:, 1] - origin[1] + 8.)
    passages["east_apron"] = (apron, concrete)
    return passages


def place_on_parcels(parts, ground, passages, notes):
    """Seat whole objects near the existing terrain before grading their plots."""
    from .minoge_m04_placement import PAVED, STATUE

    for key, part in parts.items():
        if (key in STATUE | PAVED | STONE.keys()
                or key == "east_terrace" or key.startswith(("bridge_", "dainichi_"))
                or part.row.get("kind") == "tree"):
            continue
        feet = part.sites()
        xy = feet[:, :2]
        if ground.yard.covers(Point(part.anchor[:2])):
            continue
        surface = ground.z(xy)
        if key in {"m03_g_east_entry_l", "m03_g_east_entry_r"}:
            _, grade = passages["east_apron"]
            surface = grade(xy)
        difference = surface - feet[:, 2]
        finite = difference[np.isfinite(difference)]
        if not len(finite):
            continue
        delta = float(np.clip(np.median(finite), -2.45, 1.50))
        if abs(delta) > .11:
            part.delta[2] += delta - .012
            notes[key].append("敷地の地盤と部品の足元を照合して高さを調整")


def south_barrier(layout, passage):
    """Retain the driving limit behind the visible southern entrance."""
    p = layout.at([-22.4, -17.5], [-8.45, -6.15])
    _, height = passage
    z = height(p)
    return np.r_[np.c_[p, z - .18], np.c_[p, z + 2.85]]


def gate_house(manifest, layout, ground, settings, group):
    from . import buildings, house_kit, kn5
    from .kominoge_surround import SOURCE_BUILDINGS
    from PIL import Image

    ident = settings["old_id"]
    house = next(b for b in buildings.load(SOURCE_BUILDINGS) if b.id == ident)
    items, palette = house_kit.house_parts(
        "m05_gate_house", house.footprint, lambda x, y: ground.z(np.c_[x, y]),
        layout.road.xy, storeys=1, near=False, wall=settings["wall"], roof=settings["roof"],
        roof_type="gable", clad="siding")
    house_kit.write_textures([palette], manifest.root)
    for name, vertices, faces, uv, material, visible in items:
        if not shapely.covers(layout.scope, shapely.points(vertices[:, :2])).all():
            raise ValueError(f"{ident}: 建物が許可された範囲を越えます")
        key = f"m05_gate_{material}"
        if key not in manifest.materials:
            filename = key + ".dds"
            with Image.open(manifest.root / (material + ".png")) as image:
                (manifest.root / filename).write_bytes(kn5.dds_bytes(image))
            manifest.add_material(key, texture=filename)
        manifest.add_mesh(group, name, vertices, faces, uv, key, visible)
