"""承認済みの部品を剛体のまま配置し、M02の車道と敷地の高さに合わせる。"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely.affinity import translate
from shapely.geometry import Polygon

from . import geo, kn5_patch
from .kominoge_split import pieces, taper
from .kominoge_t04_intersections import intersects
from .kominoge_t04_placement import Height, footprints
from .kominoge_t04b_ground import bottom_faces
from .minoge_m02_ground import Ground
from .minoge_m02_stage import MODEL


TERRAIN = ("1GRASS_m02_verge", "1GRASS_m02_statue_base", "1ROAD_m02_yard")
PAVED = {"kanachu_bus", "terminal_cone_1", "terminal_cone_2", "terminal_cone_3",
         "terminal_cone_4", "terminal_vending", "terminal_alight", "terminal_postbox"}
PLANTS = {"tree", "hedge", "grass"}
PLANT_CATEGORIES = {"庭木・大木": "tree", "生け垣": "hedge", "草株": "grass"}
STATUE = {"east_boulder", "east_boy", "east_stele", "east_planting"}
WALL_FENCE = "m03_g_east_white_a"


def read_ground(layout, source):
    ground = Ground(layout, source)
    areas = []
    with kn5_patch.open_flat(source / MODEL) as flat:
        for node in flat.nodes.values():
            if node.name.startswith(TERRAIN):
                v, f = node.mesh(flat.data)
                areas.append(kn5_patch.world_vertices(v)[f])
    ground.finished = Height(np.concatenate(areas))
    return ground


@dataclass
class Placement:
    key: str
    row: dict
    parts: list
    origin: np.ndarray
    source_root: np.ndarray
    rotation: np.ndarray
    delta: np.ndarray

    def vertices(self, v):
        return v[:, :3] @ self.rotation.T + self.delta

    @property
    def anchor(self):
        return self.source_root @ self.rotation.T + self.delta

    @property
    def xyz(self):
        return np.concatenate([self.vertices(v) for _, v, _ in self.parts])

    @property
    def triangles(self):
        return np.concatenate([self.vertices(v)[f] for _, v, f in self.parts])

    @property
    def shape(self):
        return footprints(self.triangles)

    def sites(self):
        xyz = self.xyz
        if self.key == "kanachu_bus":
            groups = defaultdict(list)
            for part, v, _ in self.parts:
                if part["object"].startswith("Bus_wheel_"):
                    groups[part["object"]].append(self.vertices(v))
            if len(groups) != 4:
                raise ValueError(f"バスの車輪を4個照合できません: {list(groups)}")
            return np.array([lower(np.concatenate(v), .020).mean(0) for v in groups.values()])
        if self.key.startswith("bridge_"):
            # The accepted bridge rail has one full-length concrete toe at this level.
            src = np.concatenate([v[:, :3] for _, v, _ in self.parts])
            angle = self.row["root_rotation_xyz_rad"][2]
            axis = np.array([-np.sin(angle), np.cos(angle)])
            along = (src[:, :2] - self.source_root[:2]) @ axis
            bottom = self.source_root[2] - .045 - .039229 * along
            toes = src[np.abs(src[:, 2] - bottom) < .007]
            ends = np.array([toes[along_side @ (toes[:, :2] - self.source_root[:2]).T > 6.9]
                             for along_side in (-axis, axis)])
            centerline = np.stack([pair.mean(0) for pair in ends])
            return self.vertices(np.linspace(centerline[0], centerline[1], 31))
        if self.row.get("category", "") == "建物・付属棟" or self.row.get("source_group") == "houses":
            patches = self.bases()
            if patches:
                return np.concatenate([np.c_[shapely.get_coordinates(p.exterior), np.full(len(p.exterior.coords), z)]
                                       for p, z in patches])
        if self.row.get("kind") in PLANTS or self.key == "east_planting":
            xy = self.anchor[:2]
            if self.row.get("kind") == "tree":
                return np.r_[xy, lower(xyz, .08)[:, 2].min()][None]
            return lower_along(xyz, .80)
        if self.key in {"terminal_park_wall", "east_terrace", "dainichi_steps"} or self.key.startswith("m03_g_"):
            return lower_along(xyz, .65)
        return lower(xyz, .025)

    def bases(self):
        local = bottom_faces(self.parts)
        if not local:
            return []
        low = min(v[:, 2].min() for _, v, _ in self.parts)
        return [(shapely.transform(p, lambda xy: self.vertices(np.c_[xy, np.full(len(xy), z)])[:, :2]),
                 float(self.vertices(np.array([[0., 0., z]]))[0, 2]))
                for p, z in local if z < low + .24 and p.area > .03]


def lower(xyz, margin):
    chosen = xyz[xyz[:, 2] < xyz[:, 2].min() + margin]
    return np.unique(chosen, axis=0)


def lower_along(xyz, step):
    center = xyz[:, :2].mean(0)
    _, _, axes = np.linalg.svd(xyz[:, :2] - center, full_matrices=False)
    distance = (xyz[:, :2] - center) @ axes[0]
    bands = np.floor((distance - distance.min()) / step).astype(int)
    return np.concatenate([lower(xyz[bands == band], .022) for band in np.unique(bands)])


def fit_bus(bus, layout, ground, *, max_grade=None):
    xy = np.asarray(layout.features["bus_candidate"][0])
    heading = np.radians(float(layout.spec["bus_heading_deg"]))
    bus.rotation = Rotation.from_euler("z", -heading).as_matrix()
    bus.delta = np.r_[xy, 0.]
    feet = bus.sites()
    surface = ground.yard_mesh if hasattr(ground, "yard_mesh") else ground.finished
    yard = surface(feet[:, :2])
    if not np.isfinite(yard).all():
        raise ValueError("バスのタイヤが折り返し場に乗りません")
    east, north, z = np.linalg.lstsq(np.c_[feet[:, :2] - xy, np.ones(4)], yard - feet[:, 2], rcond=None)[0]
    if max_grade is not None and np.hypot(east, north) > max_grade:
        raise ValueError(f"バスの足元の勾配が大きすぎます: {np.hypot(east, north):.3f}")
    up = np.array([-east, -north, 1.])
    up /= np.linalg.norm(up)
    forward = np.r_[np.sin(heading), np.cos(heading), east * np.sin(heading) + north * np.cos(heading)]
    forward /= np.linalg.norm(forward)
    bus.rotation = np.column_stack((np.cross(forward, up), forward, up))
    bus.delta[2] = z
    for _ in range(2):
        feet = bus.sites()
        bus.delta[2] += np.mean(surface(feet[:, :2]) - feet[:, 2]) - .005
    return f"方位{layout.spec['bus_heading_deg']:g}°と4輪の接地勾配"


def bridge_level(part, ground):
    """欄干は立てたまま、橋の縦の勾配にだけ合わせる（横には倒さない）。

    以前は足もとの点（一直線に並ぶ）に面を当てはめて傾きを出していたが、
    直線の点からは横方向の傾きが決まらず、欄干が外側へ倒れた。
    """
    center = part.anchor.copy()
    part.rotation = np.eye(3)
    part.delta = center - part.source_root
    feet = part.sites()
    run = feet[-1, :2] - feet[0, :2]
    length = float(np.linalg.norm(run))
    along = run / length
    floor = ground.road_z(feet[[0, -1], :2])
    angle = float(np.arctan2(floor[1] - floor[0], length) - np.arctan2(feet[-1, 2] - feet[0, 2], length))
    if abs(angle) > .12:
        raise ValueError(f"欄干の縦の傾きが大きすぎます: {part.key} {np.degrees(angle):.1f}°")
    part.rotation = Rotation.from_rotvec(angle * np.array([along[1], -along[0], 0.])).as_matrix()
    part.delta = center - part.source_root @ part.rotation.T
    feet = part.sites()
    part.delta[2] += float(np.max(ground.road_z(feet[:, :2]) - feet[:, 2])) - .008
    if part.rotation[2, 2] < .99:
        raise ValueError(f"欄干が立っていません: {part.key}")


def road_clearance(part, layout, ground):
    if not part.row.get("collision") or not part.shape.intersects(ground.asphalt):
        return 0.
    if not intersects(part.triangles, ground.road_triangles) and part.sites()[:, 2].min() > ground.road_z(part.origin[:2])[0] + 2.5:
        return 0.
    station, side = layout.coordinates(part.origin[:2])
    left = layout.road.frame(station + layout.s0)[1][0] * np.sign(side[0])
    before = part.delta.copy()
    for move in np.arange(.10, 2.01, .10):
        part.delta[:2] = before[:2] + move * left
        if part.shape.intersection(ground.asphalt).area < .002:
            return float(move)
    part.delta[:] = before
    return 0.


def pit_shapes(layout):
    heading = np.radians(38.4)
    forward = np.array([np.sin(heading), np.cos(heading)])
    across = np.array([forward[1], -forward[0]])
    return [Polygon([p+a*forward*2.55+b*across*1.19 for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])
            for p in layout.pits[:, :2]]


def clear_bus(parts, layout, ground, notes):
    bus = parts["kanachu_bus"].shape.buffer(.14)
    fixed = {name: part.shape for name, part in parts.items()
             if name.startswith(("terminal_", "m03_H")) and part.row.get("collision")}
    pit_buffer = shapely.union_all(pit_shapes(layout)).buffer(.10)
    for names in (("terminal_toilet", "terminal_lantern", "terminal_notice", "terminal_route_map",
                   "terminal_enclosure", "terminal_park_wall", "terminal_park_map", "terminal_park_notice"),):
        moving = shapely.union_all([fixed[name] for name in names])
        if not moving.intersects(bus):
            continue
        other = shapely.union_all([p for n, p in fixed.items() if n not in names])
        original_overlap = moving.intersection(other).area
        away = np.array(moving.centroid.coords[0]) - np.array(bus.centroid.coords[0])
        angle = np.arctan2(away[1], away[0])
        directions = np.r_[angle, np.arange(0., 2*np.pi, np.pi/36)]
        for distance in np.arange(.05, 3.51, .05):
            for a in directions:
                dx, dy = distance * np.array([np.cos(a), np.sin(a)])
                trial = translate(moving, dx, dy)
                if (trial.intersects(bus) or trial.intersects(pit_buffer) or trial.intersects(ground.asphalt)
                        or not layout.scope.covers(trial)
                        or trial.intersection(other).area > original_overlap + .025):
                    continue
                for name in names:
                    parts[name].delta[:2] += [dx, dy]
                    fixed[name] = translate(fixed[name], dx, dy)
                    notes[name].append("指定のバス置き場を守り、施設の干渉を回避")
                break
            else:
                continue
            break
        else:
            raise ValueError(f"指定座標のバスと施設の離隔を確保できません: {names}")


def fit_parts(by_id, spec, bus_spec, around, layout, ground, *, boundary_houses=(), placement_type=Placement):
    rows = {o["id"]: o for o in bus_spec["objects"] + around["objects"]}
    if set(rows) != set(by_id):
        raise ValueError("配置表と承認済みモデルの部品が一致しません")
    scene_origin = np.r_[geo.to_local(bus_spec["origin"]["lat"], bus_spec["origin"]["lon"]),
                        bus_spec["origin"]["reference_profile_elevation_m"]]
    skipped, result, notes = {}, {}, {}
    for key, subset in by_id.items():
        row, root = rows[key], spec["roots"][key]
        if row.get("category") in PLANT_CATEGORIES:
            row = {**row, "kind": PLANT_CATEGORIES[row["category"]]}
        if row.get("preview_only") or key == "m03_H06":
            skipped[key] = "石積み材質の見本" if row.get("preview_only") else "M01の仁王門を使用"
            continue
        delta = scene_origin.copy()
        if root["asset"] == "m03":
            delta[2] = around["origin"]["elevation_m"]
        position = delta + root["enu"]
        part = placement_type(key, row, subset, position, np.array(root["enu"]), np.eye(3), delta)
        if key == "kanachu_bus":
            row = {**row, "collision": True}
            part.row = row
            notes[key] = [fit_bus(part, layout, ground, max_grade=.045 if hasattr(ground, "yard_mesh") else None)]
        elif key not in boundary_houses and not shapely.covers(layout.scope.buffer(.001), shapely.points(part.xyz[:, :2])).all():
            skipped[key] = "M02の変更境界を越えるため旧配置を保持"
            continue
        else:
            notes[key] = []
        move = road_clearance(part, layout, ground)
        if move:
            notes[key].append("既設の車道との重なりを解消")
        result[key] = part

    # All four parts of the statue group share an approved horizontal seating plane.
    terrace = result["east_terrace"]
    revised = hasattr(ground, "yard_mesh")
    if revised:
        station, _ = layout.coordinates(terrace.origin[:2])
        platform = ground.road_z(layout.edges(station, -1))[0] + 1.39
    else:
        platform = ground.terrace_height(terrace.origin[:2][None])[0]
    dz = platform - (scene_origin[2] + 2.68)
    for key in STATUE | {"east_terrace"}:
        result[key].delta[2] += dz
        notes[key].append("M02の像台上面に石垣と像をそろえた")
    for key in sorted(result):
        part = result[key]
        if key == "kanachu_bus" or key in STATUE:
            continue
        sites = part.sites()
        if key.startswith("bridge_"):
            bridge_level(part, ground)
            notes[key].append("橋面の高さと縦断勾配に欄干の底を合わせた")
        elif key in PAVED:
            floor = ground.z(sites[:, :2])
            part.delta[2] += float(np.median(floor - sites[:, 2])) - .006
            notes[key].append("舗装・地際の高さに初回の配置を合わせた")
        elif ground.yard.buffer(.3).contains(shapely.Point(*part.shape.centroid.coords[0])):
            # 折り返し場の中の施設は、広場の舗装に下ろす（高い石の台に載せない）。
            floor = ground.z(sites[:, :2]) if revised else ground.yard_z(sites[:, :2])
            part.delta[2] += float(np.median(floor - sites[:, 2])) - .006
            notes[key].append("折り返し場の舗装の高さに下ろした")

    # The separate M01 shutter and awning fit against the north-facing wall of M03 H20.
    shop = result["m03_H20"]
    eave = result["terminal_shop_eave"]
    # Find opaque vertical planes whose north face is near the awning rear edge.
    tri = shop.triangles
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centers = tri.mean(1)
    source = eave.xyz
    rear = source[source[:, 1] < np.quantile(source[:, 1], .18)]
    candidate = (n[:, 1] > .25 * np.linalg.norm(n, axis=1)) & (abs(n[:, 2]) < .015)
    candidate &= (centers[:, 2] > shop.xyz[:, 2].min() + .55)
    pick = np.flatnonzero(candidate & (np.linalg.norm(centers[:, :2] - rear[:, :2].mean(0), axis=1) < 12))
    if len(pick):
        k = pick[np.argmax(np.linalg.norm(n[pick], axis=1) /
                          (1 + np.linalg.norm(centers[pick, :2] - rear[:, :2].mean(0), axis=1)))]
        normal = n[k, :2] / np.linalg.norm(n[k, :2])
        distance = (rear[:, :2] - centers[k, :2]) @ normal
        shift = normal * (.015 - np.quantile(distance, .1))
        if np.linalg.norm(shift) < 5.:
            for key in ("terminal_shop_eave", "terminal_vending", "terminal_postbox"):
                result[key].delta[:2] += shift
                notes[key].append("商店の北側外壁に部品を合わせた")
            for key in ("terminal_vending", "terminal_postbox"):
                part = result[key]
                feet = part.sites()
                part.delta[2] += float(np.max(ground.z(feet[:, :2]) - feet[:, 2])) - .008
    for key, distance in (("m03_g_west_white_a", .13), ("m03_g_west_white_b", .20),
                          ("m03_g_west_drive_upper", .21), ("m03_g_west_garden1", .45),
                          ("dainichi_steps", .16)):
        part = result[key]
        station, lateral = layout.coordinates(part.anchor[:2])
        outward = layout.road.frame(station + layout.s0)[1][0] * np.sign(lateral[0])
        part.delta[:2] += distance * outward
        notes[key].append("車道の縁から外に寄せて石積みの足元をつないだ")
    if not revised:
        clear_bus(result, layout, ground, notes)
    return result, skipped, notes


def grade(parts, layout, ground, *, passages=None):
    """Footing plateaus join the untouched verge within each affected parcel."""
    candidate = []
    revised = passages is not None
    passages = passages or {}
    protected = ground.pavement.buffer(.015).union(ground.yard).union(ground.channel.buffer(1.75))
    # 石積みの壁の前（道の縁から壁の上端の線まで）は M02 の地面のまま残す。
    # ここをならすと、壁の面が草の斜面に埋もれて見えなくなる。
    fronts = []
    for wall in layout.walls.values():
        along = layout.samples(wall.a, wall.b)
        near = layout.at(along, wall.side * (layout.width(along, wall.side) - .05))
        far = layout.at(along, wall.side * (wall.offset + wall.batter(along) + .30))
        fronts.append(shapely.Polygon(np.r_[near, far[::-1]]).buffer(0))
    protected = protected.union(shapely.union_all(fronts))
    allowed = layout.scope.difference(protected)
    for key, part in sorted(parts.items()):
        if (key in PAVED | STATUE or key.startswith("bridge_") or part.row.get("kind") == "tree"
                or (revised and key in {"dainichi_steps", "dainichi_gate", "dainichi_markers"})):
            continue
        feet = part.sites()
        if not len(feet):
            continue
        old = ground.z(feet[:, :2])
        if not np.isfinite(old).all() or np.max(abs(old - feet[:, 2])) < .025:
            continue
        bases = part.bases() if part.row.get("source_group") == "houses" or key == "terminal_toilet" else []
        if not bases:
            # Narrow stone and fence plinths track the line of the separate foot points.
            poly = shapely.concave_hull(shapely.MultiPoint(feet[:, :2]), ratio=.30).buffer(.12)
            center = feet[:, :2].mean(0)
            _, _, rows = np.linalg.svd(feet[:, :2] - center, full_matrices=False)
            axis = rows[0]
            stop = (feet[:, :2] - center) @ axis
            order = np.argsort(stop)
            levels = lambda xy, q=center, v=axis, s=stop[order], z=feet[order, 2]: np.interp((xy-q) @ v, s, z)
            bases = [(poly, levels)]
        else:
            bases = [(p, lambda xy, z=z: np.full(len(xy), z)) for p, z in bases]
        for poly, height in bases:
            plateau = poly.buffer(.28 if revised else .21, quad_segs=2).intersection(allowed)
            error = float(np.max(abs(old - feet[:, 2])))
            margin = min(3.9, .70 + .88 * error) if revised else min(3.1, .52 + .64 * error)
            region = plateau.buffer(margin, quad_segs=3).intersection(allowed)
            if region.area > .018:
                candidate.append((key, plateau, region, height, margin))
    cut = shapely.union_all([region for _, _, region, _, _ in candidate])
    if revised:
        for key, (area, elevation) in {**passages, "yard_join": (ground.yard, ground.yard_z)}.items():
            expanded = area.buffer(2.3).difference(protected).intersection(layout.scope)
            def slope(xy, polygon=area, elevation=elevation):
                line = shapely.shortest_line(shapely.points(xy), polygon)
                near = shapely.get_coordinates(shapely.get_point(line, 1))
                return np.fmax(elevation(near), elevation(xy)) - .025
            candidate.append((key, area, expanded, slope, 2.3))
        terrace = parts["east_terrace"]
        behind = layout.terrace.union(terrace.shape).buffer(.9).difference(protected).intersection(layout.scope)
        stone = Height(terrace.triangles)
        def terrace_floor(xy):
            s, d = layout.coordinates(xy)
            toe = ground.road_z(layout.edges(s, -1)) - .06
            crest = terrace.anchor[2] + 1.30
            # Within the stone footprint the backing stays inside the wall.
            z = np.where(d < -7.8, crest, toe + taper((-d - 5.6) / 2.2) * (crest - toe))
            top = stone(xy)
            return np.where(np.isfinite(top), np.minimum(z, top - .045), z)
        candidate.append(("east_terrace", layout.terrace, behind, terrace_floor, .80))
        steps = parts["dainichi_steps"]
        gate = parts["dainichi_gate"]
        stair_plan = steps.shape
        temple = stair_plan.union(gate.shape).union(parts["dainichi_markers"].shape).convex_hull
        temple_zone = temple.buffer(2.5).intersection(allowed)
        stair_top = Height(steps.triangles)
        gate_z = gate.sites()[:, 2].min()
        stair_bottom = steps.xyz[:, 2].min()

        def temple_grade(xy):
            _, lateral = layout.coordinates(xy)
            platform = stair_bottom + taper((-lateral - 4.05) / 6.5) * (gate_z - stair_bottom)
            stair = stair_top(xy)
            return np.where(np.isfinite(stair), stair - .075, platform)

        candidate.append(("dainichi_steps", temple, temple_zone, temple_grade, 2.5))
        cut = cut.union(shapely.union_all([area for _, _, area, _, _ in candidate]))

    def height(x, y):
        xy = np.c_[x, y]
        points = shapely.points(xy)
        old = ground.z(xy)
        missing = ~np.isfinite(old)
        old[missing] = ground.terrain_z(xy[missing])
        scores = np.zeros(len(xy))
        target = old.copy()
        boundary_distance = shapely.distance(layout.scope.boundary, points) / .40
        boundary_weight = taper(boundary_distance) if revised else np.clip(boundary_distance, 0., 1.)
        protected_weight = np.clip(shapely.distance(protected, points) / .06, 0., 1.)
        for key, plateau, area, surface, margin in candidate:
            nearby = np.flatnonzero(shapely.covers(area, points))
            if not len(nearby):
                continue
            distance = shapely.distance(plateau, points[nearby])
            weight = np.clip(1 - distance / margin, 0., 1.)
            weight = weight * weight * (3 - 2 * weight)
            # Never leave a step at a seam against the fixed road.
            if key not in passages and key not in {"east_terrace", "yard_join"}:
                weight *= protected_weight[nearby]
            weight *= boundary_weight[nearby]
            if key in passages or key == "yard_join":
                # Match the paving edge even where two parcels approach it.
                weight = np.maximum(weight, taper(1 - distance / .44) * boundary_weight[nearby])
            dominant = weight > scores[nearby]
            at = nearby[dominant]
            measured = surface(xy[at])
            target[at] = np.where(np.isfinite(measured), measured - .010, old[at])
            scores[at] = weight[dominant]
        z = old + (target - old) * scores
        for pavement, surface in passages.values():
            at = np.flatnonzero(shapely.covers(pavement, points))
            if len(at):
                level = surface(xy[at])
                z[at] = np.where(np.isfinite(level), level - .045, z[at])
        return z

    meshes = list(pieces("1GRASS_m04_footings", cut, height, 0., "m04_ground",
                         cell=.72 if revised else .47, uv_scale=7.))
    if revised:
        for key, material in (("south_gravel", "m05_gravel"), ("east_apron", "m05_apron")):
            area, level = passages[key]
            meshes.extend(pieces("1ROAD_m05_" + key, area, lambda x, y: level(np.c_[x, y]),
                                 0., material, cell=.56, uv_scale=3.2))
    return cut, meshes, {key for key, *_ in candidate}


def seats(parts, layout, ground, height, material, *, limits=None):
    """Close remaining exposed footing edges with stone set into the graded parcel."""
    from .kominoge_t04b_ground import skirt
    from scipy.interpolate import NearestNDInterpolator

    support = {}
    meshes = []
    for key, part in sorted(parts.items()):
        if limits is not None and not limits(key):
            continue
        plants = part.row.get("kind") in {"hedge", "grass"} or key == "east_planting"
        skirts_by_road = key in {"m03_g_west_white_a", "m03_g_west_white_b", "m03_g_west_garden1"}
        if (not part.row.get("collision") and not plants) or key in (STATUE - {"east_planting"}) or key == "kanachu_bus":
            continue
        sites = part.sites()
        surface = ground.road_z if key.startswith("bridge_") else height
        before = surface(sites[:, :2])
        if key == "east_planting":
            before = np.fmax(before, Height(parts["east_terrace"].triangles)(sites[:, :2]))
        high = sites[np.isfinite(before) & (sites[:, 2] - before > .035)]
        if not len(high):
            continue
        bases = part.bases() if part.row.get("source_group") == "houses" or key == "terminal_toilet" else []
        if bases:
            surfaces = [(p.buffer(.018), lambda xy, z=z: np.full(len(xy), z)) for p, z in bases]
        else:
            margin = .17 if skirts_by_road else .15 if plants else .07
            plan = shapely.concave_hull(shapely.MultiPoint(high[:, :2]), ratio=.33).buffer(margin)
            match = NearestNDInterpolator(sites[:, :2], sites[:, 2])
            surfaces = [(plan, match)]
        records = []
        for i, (plan, level) in enumerate(surfaces):
            plan = plan.intersection(layout.scope.buffer(-.002)).difference(ground.asphalt.buffer(.025))
            for j, polygon in enumerate(shapely.get_parts(plan)):
                if polygon.geom_type != "Polygon" or polygon.area < 1e-5:
                    continue
                polygon = shapely.orient_polygons(polygon)
                settlement = .014 if skirts_by_road else -.008
                top = lambda xy: np.maximum(level(xy) + settlement, surface(xy))
                ident = f"{'1GRASS' if plants else '1WALL'}_m04_seat_{key}_{i}_{j}"
                finish = "m04_ground" if plants else material
                cap = pieces(ident + "_top", polygon, lambda x, y: top(np.c_[x, y]), 0., finish,
                             cell=.12 if skirts_by_road else .26)
                lower = skirt(shapely.get_coordinates(polygon.exterior), top, surface)
                if lower:
                    meshes.append((ident, *lower, finish, True))
                for row in cap:
                    meshes.append(row)
                    _, v, f, _, _, _ = row
                    records.append(v[f])
        if records:
            support[key] = Height(np.concatenate(records))
    return meshes, support
