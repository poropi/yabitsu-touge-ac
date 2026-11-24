"""Place the reviewed I01 models against the saved road and terrain."""
from collections import defaultdict
import json

import numpy as np
from PIL import Image
import shapely

from . import config, geo, kn5, landmarks
from .manifest import Manifest
from . import nagoki_surface as surfaces
from .valley_fit import Surfaces

GROUP = f"{config.TOWN_GROUP}_start"
SOURCE = config.PROJECT_ROOT / "assets/landmarks"
LIFT = .008
ROAD_BUFFER = .025


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings():
    town = read(config.DATA_MANUAL / "s3_nagoki.json")
    return read(config.DATA_MANUAL / town["start_integration"])


def asset_source(key):
    return SOURCE / f"nagoki_start_{key}"


def to_xy(lat_lon):
    return np.column_stack(geo.to_local(*np.asarray(lat_lon, float).T))


def frame(asset):
    origin = asset.get("origin_wgs84_lat_lon")
    if origin is None:
        origin = [asset["origin"]["lat"], asset["origin"]["lon"]]
    bearing = np.radians(asset["axes"].get("X_true_heading_deg", 90)
                         if isinstance(asset["axes"], dict) else 90)
    # Project both axes into the course CRS, including its meridian convergence.
    model_to_en = np.array([[np.sin(bearing), np.cos(bearing)], [-np.cos(bearing), np.sin(bearing)]])
    scale = np.array([90865., 110950.])
    base = to_xy([origin])[0]
    axes = to_xy(np.asarray(origin) + (model_to_en / scale)[:, ::-1]) - base
    return base, axes


def footprint(tri):
    shapes = shapely.polygons(tri[..., :2])
    return shapely.union_all(shapes[shapely.area(shapes) > 1e-8])


def clip_triangles(tri, keep, *, difference=False):
    """Clip in plan, interpolating Z and any other per-corner attributes."""
    if not len(tri) or keep.is_empty:
        return tri if difference else tri[:0]
    flat = tri[..., :2]
    poly = shapely.polygons(flat)
    area = shapely.area(poly)
    vertical = area <= 1e-9
    lines = shapely.linestrings(flat[vertical])
    inside = shapely.covers(keep, poly)
    hit = shapely.intersects(keep, poly) & ~inside
    inside[vertical] = shapely.covers(keep, lines)
    hit[vertical] = False
    chunks = [tri[~(inside | hit) if difference else inside]]
    for i in np.flatnonzero(hit):
        clipped = poly[i].difference(keep) if difference else poly[i].intersection(keep)
        if clipped.area <= 1e-9:
            continue
        pieces = [g for g in shapely.get_parts(clipped) if g.geom_type == "Polygon"]
        for piece in pieces:
            coords = shapely.get_coordinates(shapely.get_parts(shapely.constrained_delaunay_triangles(piece)))
            if not len(coords):
                continue
            coords = coords.reshape(-1, 4, 2)[:, :3]
            matrix = flat[i, 1:] - flat[i, 0]
            weights = (coords - flat[i, 0]) @ np.linalg.inv(matrix)
            attrs = tri[i, 0] + weights @ (tri[i, 1:] - tri[i, 0])
            cross = ((coords[:, 1, 0] - coords[:, 0, 0]) * (coords[:, 2, 1] - coords[:, 0, 1])
                     - (coords[:, 1, 1] - coords[:, 0, 1]) * (coords[:, 2, 0] - coords[:, 0, 0]))
            orientation = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
            reverse = cross * orientation < 0
            attrs[reverse] = attrs[reverse, ::-1]
            chunks.append(attrs)
    return np.concatenate(chunks)


def cut_surface(triangles, cut):
    """Subtract a driveway in plan, including kerb faces with zero XY area."""
    if not len(triangles):
        return triangles
    xy = triangles[..., :2]
    vertical = shapely.area(shapely.polygons(xy)) <= 1e-9
    kept = [clip_triangles(triangles[~vertical], cut, difference=True)]
    for tri in triangles[vertical]:
        a, b, c = tri[:, :2]
        edges = np.stack((b-a, c-b, a-c))
        lengths = np.linalg.norm(edges, axis=1)
        longest = lengths.argmax()
        length = lengths[longest]
        if length <= 1e-8:
            if not shapely.intersects_xy(cut, *a):
                kept.append(tri[None])
            continue
        origin = tri[longest, :2]
        axis = edges[longest] / length
        line = shapely.LineString([origin, origin + axis * length])
        if line.disjoint(cut):
            kept.append(tri[None])
            continue
        coords = np.column_stack(((tri[:, :2] - origin) @ axis, tri[:, 2], tri))
        for part in shapely.get_parts(line.difference(cut)):
            if part.geom_type != "LineString" or part.length <= 1e-8:
                continue
            lo, hi = sorted((np.asarray(part.coords)[[0, -1]] - origin) @ axis)
            span = shapely.box(lo, tri[:, 2].min() - 1, hi, tri[:, 2].max() + 1)
            kept.append(clip_triangles(coords[None], span)[..., 2:])
    return np.concatenate(kept)


def project_onto(triangles, surface, lift):
    """Retain source triangles on planar road and cut only where needed to follow bends."""
    if not len(triangles):
        return triangles
    xy = triangles[..., :2]
    z = surface.height(xy.reshape(-1, 2)).reshape(-1, 3) + lift
    mid = (xy + np.roll(xy, 1, axis=1)) / 2
    samples = np.concatenate([xy.mean(axis=1, keepdims=True), mid], axis=1)
    estimate = np.c_[z.mean(axis=1), (z + np.roll(z, 1, axis=1)) / 2]
    actual = surface.height(samples.reshape(-1, 2)).reshape(-1, 4) + lift
    fit = np.isfinite(z).all(axis=1) & (np.abs(estimate - actual) <= .0075).all(axis=1)
    triangles[fit, :, 2] = z[fit]
    result = [triangles[fit]]
    triangles = triangles[~fit]
    pairs = surface.tree.query(shapely.polygons(triangles[..., :2]), predicate="intersects")
    for i, j in pairs.T:
        base = surface.tri[j, 0]
        normal = surface.normal[j]
        clipped = clip_triangles(triangles[i:i+1], surface.tree.geometries[j])
        if len(clipped):
            xy = clipped[..., :2] - base[:2]
            clipped[..., 2] = base[2] - xy @ normal[:2] / normal[2] + lift
            result.append(clipped)
    return np.concatenate(result) if result else triangles[:0]


class Ground:
    def __init__(self, road_tri, walk_tri, lot_tri, natural, exposed=None, grass_physics=None,
                 *, visible_walk=None):
        self.road = Surfaces(road_tri)
        self.walk = Surfaces(walk_tri)
        self.lot = Surfaces(lot_tri)
        self.natural = natural
        visual_walk = walk_tri if visible_walk is None else visible_walk
        self.visible = surfaces.SurfaceStack(surfaces.surface([road_tri, visual_walk, lot_tri]), exposed)
        self.physics = surfaces.SurfaceStack(surfaces.surface([road_tri, walk_tri]), grass_physics)
        self.carriageway = footprint(road_tri)
        self.road_guard = self.carriageway.buffer(ROAD_BUFFER)

    def terrain(self, xy):
        return self.natural(*xy.T)

    def base(self, xy):
        z = self.visible.height(xy)
        missing = ~np.isfinite(z)
        z[missing] = self.terrain(xy[missing])
        if not np.isfinite(z).all():
            raise ValueError("地面の高さが見つかりません")
        return z


def source_grade(key, asset):
    if key == "road":
        field = read(asset_source(key) / "layout.json")["height_field"]
        z = np.asarray(field["z_m"])
        start = np.array([field["x0"], field["y0"]])
        def grade(xy):
            uv = (xy - start) / field["step_m"]
            uv = np.clip(uv, 0, np.array(z.shape[::-1]) - 1.000001)
            i, j = uv.astype(int).T
            a, b = (uv - np.column_stack((i, j))).T
            return (z[j, i] * (1 - np.maximum(a, b)) + z[j+1, i+1] * np.minimum(a, b)
                    + z[j, i+1] * np.maximum(a-b, 0) + z[j+1, i] * np.maximum(b-a, 0))
        return grade
    if key == "se":
        def grade(xy):
            x, y = xy.T
            station = (x + 5) * .795 + (y + 4.4) * .606
            return .02227 * (x - 3) + .05791 * (y - 6) - .51938 + .28 * np.clip((-station - 4) / 8, 0, 1)
        return grade
    if key in {"seven", "gas"}:
        slopes = asset["layout_m"].get("grade", [0., 0.])
        if isinstance(slopes, list):
            return lambda xy: xy @ slopes
    return lambda xy: np.zeros(len(xy))


def role(key, name, collection, options):
    if key == "gas" and name.startswith(("構内の区画線", "給油レーンの停止線")):
        return "mixed_marks"
    if key == "seven" and name.startswith("排水溝"):
        return "mixed_marks"
    if any(token in name for token in ("点字", "蓋", "ふた")):
        return "cover"
    if key == "seven" and name.startswith(("駐車白線", "店頭西端の斜線", "路面")):
        return "paint"
    if key == "se" and "舗装補修" in name:
        return "paint"
    if name.startswith(tuple(options.get("drive", []))):
        return "drive"
    if key == "road":
        if name.startswith(("路面", "路肩", "横断歩道", "停止線", "進行方向", "右折", "導流帯", "舗装の補修")):
            return "paint"
        if any(token in name for token in ("点字", "蓋")):
            return "cover"
        return "drape"
    if key == "se" and collection == "O05 地表":
        return "paint" if name.startswith(("赤茶色の側道", "側道の止まれ", "側道の減速表示")) else "drape"
    if key == "seven" and name.startswith(("路面", "駐車白線", "店頭西端の斜線", "排水溝", "国道沿いの歩道",
                                             "車止め", "波形の白柵", "縦格子の白柵", "県道側の低い境界壁")):
        return "drape"
    if key == "gas" and name.startswith(("構内の区画線", "給油レーンの停止線", "境の縁石と歩道",
                                         "外周 西", "県道側 擁壁", "道路との境の白柵")):
        return "drape"
    return "rigid"


def building_centers(key):
    if key != "se":
        return {}
    rows = read(asset_source(key) / "buildings.json")["buildings"]
    return {id_: np.mean(row["outline_local_xy_m"], axis=0) for id_, row in rows.items()}


def group_of(key, name, collection, bounds, known):
    if key == "signal":
        return collection.split()[0]
    if key == "bldg":
        return collection.split()[1]
    if key == "se":
        if collection == "O05 看板" and not name.startswith(("地区案内", "小案内", "道標", "関東", "黒と緑", "分電箱", "植え込みの分電箱")):
            return "丸太"
        if collection == "O05 建物":
            if name.startswith("本社"):
                return "gsi1495_m5374"
            return min((k for k in known if k.startswith("gsi")),
                       key=lambda k: np.linalg.norm(known[k] - bounds.mean(0)[:2]))
    if key == "office":
        if collection == "角の看板":
            return "sign"
        if collection in ("道路境界の柵・縁", "のぼり"):
            return name
        return "body"
    if key == "seven":
        if collection in ("店舗", "店頭設備"):
            return "店舗"
        if collection == "独立看板":
            return name[:3] if name.startswith("駐車案内") else name.split()[0]
    if key == "gas":
        if collection == "大屋根と支柱":
            return "主屋根"
        if name.startswith("副屋根"):
            return "副屋根"
        if name.startswith("価格塔"):
            return "価格塔"
        if name.startswith("事務所"):
            return "事務所"
    return name


def collidable(key, name, options):
    if key == "bldg":
        return any(s in name for s in ("外壁", "住棟", "切妻", "壁と屋根", "側店舗", "国道側の店舗",
                                       "水色の横張り", "外階段", "独立看板の支柱", "鋼板の二つ"))
    return name.startswith(tuple(options["solid"])) or any(token in name for token in options.get("solid_tokens", []))


def register_material(out, mat, spec, source_dir):
    source = spec["texture"]
    alpha = spec["alpha"]
    if spec.get("lamp_art"):
        # Mask only the symbol. The separate dark backing is already in the source model.
        with Image.open(source_dir / spec["lamp_art"]) as artwork:
            image = artwork.convert("RGB")
        a = np.asarray(image, dtype=np.int16)
        mask = (a.max(axis=2) > 55) & (a.max(axis=2) - a.min(axis=2) > 22)
        if not mask.any() or mask.all():
            raise ValueError(f"灯の図柄を抽出できません: {mat}")
        rgb = tuple(round(c * 255) for c in spec["color"])
        image = Image.new("RGBA", image.size, (*rgb, 255))
        image.putalpha(Image.fromarray(np.uint8(mask) * 255))
        alpha = True
    else:
        # Keep type and linework lossless at the capped game resolution.
        tmp = out.root / "textures" / f"{mat}.png"
        landmarks.copy_texture(source_dir / source, tmp)
        with Image.open(tmp) as resized:
            image = resized.convert("RGBA")
        tmp.unlink()
    cap = landmarks.GAME_MAX_PX
    if max(image.size) > cap:
        size = tuple(max(1, round(v * cap / max(image.size))) for v in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    lettering = any(word in spec["source"].lower() for word in
                    ("sign", "logo", "text", "案内", "看板", "文字", "標識", "ロゴ", "価格", "銘板", "表示面",
                     "名古木", "board.png", "consultation.png", "prices.png", "tower.png", "tower_west.png",
                     "fascia_word.png", "fascia.png", "止まれ"))
    pixel_format = None if lettering else "DXT5" if alpha else "DXT1"
    if pixel_format:
        size = tuple(max(4, round(v / 4) * 4) for v in image.size)
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
    rel = f"textures/{mat}.dds"
    alpha_ref = spec.get("alpha_ref")
    (out.root / rel).write_bytes(kn5.dds_bytes(image, pixel_format=pixel_format, alpha_ref=alpha_ref))
    out.add_material(mat, texture=rel, color=spec["color"], alpha=alpha, two_sided=spec["two_sided"])
    if alpha_ref is not None:
        out.materials[mat]["alpha_ref"] = alpha_ref


def color_atlas(out, batches, colors, street_lens_material, two_sided_materials=()):
    """No mip chain: the sampled colour must never mix with another swatch."""
    palette = sorted(set(color for color, _, _ in colors.values()))
    n = int(np.ceil(np.sqrt(len(palette))))
    tile = 4
    image = Image.new("RGB", (n * tile, n * tile))
    uv = {}
    for i, color in enumerate(palette):
        x, y = i % n * tile, i // n * tile
        image.paste(color, (x, y, x + tile, y + tile))
        uv[color] = ((x + tile / 2) / image.width, 1 - (y + tile / 2) / image.height)
    rel = "textures/nagoki_i02_palette.dds"
    (out.root / rel).write_bytes(kn5.dds_bytes(image, mipmaps=False))
    combined = defaultdict(list)
    for (lod, bucket, mat, kind), parts in batches.items():
        if mat in colors:
            color, alpha, two_sided = colors[mat]
            if not bucket.startswith("lamp_") and mat != street_lens_material and mat not in two_sided_materials:
                mat = f"nagoki_i02_color_{int(alpha)}{int(two_sided)}"
            out.add_material(mat, texture=rel, alpha=alpha, two_sided=two_sided)
            for part in parts:
                part[..., 3:5] = uv[color]
        combined[lod, bucket, mat, kind].extend(parts)
    return combined

def write_meshes(out, batches):
    feet = {}
    floors = []
    for (lod, bucket, mat, kind), parts in sorted(batches.items()):
        triangles = np.concatenate(parts)
        # Keep separate light names, and combine static meshes by material and spatial cell.
        name = bucket if bucket.startswith("lamp_") else f"{kind}nagoki_{lod}_{bucket}_{mat}"
        for index, start in enumerate(range(0, len(triangles), 21000)):
            chunk = triangles[start:start + 21000]
            vals, idx = np.unique(chunk[..., :5].reshape(-1, 5), axis=0, return_inverse=True)
            node = name if index == 0 else f"{name}_{index}"
            drawable = kind != "1ROAD_" and not bucket.startswith("pole_collision_")
            out.add_mesh(GROUP, node, vals[:, :3], idx.reshape(-1, 3), vals[:, 3:], mat,
                         cast_shadows=drawable and kind not in ("FLOOR_", "LINES_")
                         and not bucket.startswith(("lamp_", "wire_")),
                         lod_out=lod if drawable else 0, renderable=drawable)
            selected = np.unique(idx[chunk[..., 5].ravel() != 0])
            if len(selected):
                feet[node] = selected.tolist()
            if kind == "FLOOR_":
                floors.append(node)
    return {"feet": feet, "floors": floors}


def walking_floor(name):
    return name.startswith(("歩道舗装", "国道沿いの歩道", "境の縁石と歩道", "島の歩道",
                            "島の西側歩行面", "建物前の歩道"))


def tops(tri):
    a, b, c = tri[..., :3].transpose(1, 0, 2)
    return tri[np.cross(b-a, c-a)[:, 2] > 2 * surfaces.AREA_EPS]


def compatible_physics(visible, support):
    """Keep only pavement close to already drivable ground; offset the collider 4 mm."""
    chunks = []
    for tri in visible:
        for cell, old in support.cells(tri):
            cell = surfaces.above(cell, old, tri, -.040)
            if cell.area <= surfaces.AREA_EPS:
                continue
            cell = surfaces.above(cell, tri, old, .004)
            if cell.area <= surfaces.AREA_EPS:
                continue
            patch = clip_triangles(tri[None], cell)
            patch[..., 2] = surfaces.plane(old, patch[..., :2]) + .004
            chunks.append(patch)
    return np.concatenate(chunks) if chunks else visible[:0]


def build(out_dir, ground, spec, *, publish_manifest=True, parking=None, fit_marking=None):
    out = Manifest(out_dir) if publish_manifest else None
    if out:
        (out.root / "textures").mkdir(exist_ok=True)
    batches = defaultdict(list)
    report, shapes = {}, defaultdict(list)
    street_lights = []
    floor_parts, physics_parts, markings = [], [], []
    building_meshes = defaultdict(list)
    colors = {}
    def queue(lod, bucket, material, kind, tri, feet=None):
        if not len(tri):
            return
        marked = np.zeros(tri.shape[:2]) if feet is None else feet
        batches[lod, bucket, material, kind].append(np.dstack((tri, marked)))
    street_lens_material = None
    road_lot_overlap = 0.
    for key, options in spec["assets"].items():
        if key == "pole":
            continue
        src = asset_source(key)
        asset = read(src / "asset.json")
        shift, transform = frame(asset)
        old_grade = source_grade(key, asset)
        source_dir = landmarks.DIR / src.name
        index = read(source_dir / "index.json")
        shared_poles = {}
        if key == "signal" and "pole" in spec["assets"]:
            shared_poles = {row["id"]: row for row in read(src / "layout.json")["poles"]
                            if row["id"] in {"NW1", "WU"}}
        objects = defaultdict(list)
        for row in index["parts"]:
            v, f, uv = landmarks.load(src.name, row["name"], uv_top=False)
            objects[row["object"], row["collection"]].append((row["material"], np.c_[v, uv][f]))
        known = building_centers(key)
        grouped = defaultdict(list)
        offsets, contacts, suppressed, collision = {}, {}, [], []
        used = set()
        source_faces = sum(len(tri) for parts in objects.values() for _, tri in parts)
        counts = defaultdict(int)
        for (name, collection), parts in objects.items():
            if fit_marking and key == "road" and name.startswith(("路面の線 ", "路肩の白線")):
                continue
            data = np.concatenate([t for _, t in parts])
            bounds = np.array([data.min(axis=(0, 1)), data.max(axis=(0, 1))])
            category = role(key, name, collection, options)
            group = group_of(key, name, collection, bounds, known)
            if category == "rigid":
                grouped[group].append((name, collection, parts))
            else:
                grouped[name].append((name, collection, parts))
        for group, rows in grouped.items():
            name, collection, _ = rows[0]
            category = role(key, name, collection, options)
            all_vertices = np.concatenate([tri for _, _, parts in rows for _, tri in parts]).reshape(-1, 5)
            if category == "rigid":
                low_z = all_vertices[:, 2].min()
                feet = all_vertices[all_vertices[:, 2] <= low_z + .035, :3]
                # Use mesh contact points. Several survey elevations refer to the road
                # next to the building, and some pole groups contain a separate fixture.
                if group in shared_poles:
                    # These O07 groups contain fixtures but no pole body.
                    # Ground the surveyed pole centre, not the bottom of a fixture.
                    anchor = shared_poles[group]
                    feet = np.array([(*anchor["xy"], anchor["base_z"])])
                foot_z = ground.base(feet[:, :2] @ transform + shift)
                offsets[group] = float(np.median(foot_z - feet[:, 2]))
                if key == "se" and group == "丸太":
                    foot = to_xy([min(asset["signs"]["support_lat_lon"])])
                    offsets[group] = float(ground.base(foot)[0])
                errors = feet[:, 2] + offsets[group] - foot_z
                contacts[group] = [round(float(errors.min()), 4), round(float(errors.max()), 4)]
            for name, collection, parts in rows:
                solid = collidable(key, name, options)
                shell = np.concatenate([t for _, t in parts])
                xy = shell[..., :2] @ transform + shift
                low = shell[..., 2] <= shell[..., 2].min() + .35
                plan = footprint(np.concatenate((xy, shell[..., 2:3]), axis=2))
                if plan.is_empty:
                    plan = shapely.convex_hull(shapely.multipoints(xy.reshape(-1, 2)))
                obstacle = plan
                if key == "signal" or " lamp_" in name or key == "gas" and "柱" in name:
                    obstacle = shapely.convex_hull(shapely.multipoints(xy[low])) if low.any() else plan
                intersects = obstacle.intersects(ground.road_guard)
                if intersects and (solid or category == "cover" and "点字" in name):
                    suppressed.append(name)
                if solid and not intersects:
                    collision.append(name)
                if category in ("drive", "drape"):
                    if key == "road" and category == "drive":
                        shapes["road"].append(plan)
                    elif category == "drive":
                        shapes["lots"].append(plan)
                        if key == "seven":
                            shapes["seven_lot"].append(plan)
                    elif "歩道" in name or "縁石" in name:
                        shapes["walks"].append(plan)
                if solid and (category == "rigid" or "柵" in name):
                    shapes["built"].append(obstacle)
                for mat, original in parts:
                    tri = original.copy()
                    local = tri[..., :2].reshape(-1, 2).copy()
                    p = local @ transform + shift
                    tri[..., :2] = p.reshape(-1, 3, 2)
                    on_foot = None
                    floor = category == "drive" or walking_floor(name)
                    if category == "rigid":
                        tri[..., 2] += offsets[group]
                        if group not in shared_poles and (
                            solid or any(token in name for token in ("脚", "支柱", "柱", "基礎", "外壁"))
                        ):
                            height = tri[..., 2].ravel()
                            support = ground.base(p)
                            relative = original[..., 2].ravel() - low_z
                            weight = np.clip(1 - (relative - .035) / .8, 0, 1)
                            # Grade only the feet of rigid structures. Their upper geometry stays rigid.
                            height += weight * np.where((relative <= .035) | (support > height), support - height, 0)
                            tri[..., 2] = height.reshape(-1, 3)
                            on_foot = (relative <= .035).reshape(-1, 3)
                    elif floor:
                        surface = tops(tri)
                        if parking is not None:
                            surface = clip_triangles(surface, parking.floor, difference=True)
                        if category == "drive":
                            surface = clip_triangles(surface, ground.carriageway, difference=True)
                            if key == "road":
                                lot_overlap = shapely.union_all(shapes["lots"])
                                road_lot_overlap += footprint(surface).intersection(lot_overlap).area
                                surface = clip_triangles(surface, lot_overlap, difference=True)
                        tri = surfaces.place_floor(surface, ground.visible, LIFT)
                        # The old road and walk still carry the car wherever the visible
                        # model does not supply a compatible replacement.
                        if category == "drive" or solid and not intersects:
                            physics_parts.append((spec["lod_m"][key], mat, tri))
                        floor_parts.append(tri[..., :3].astype("<f4").astype(float))
                    elif category == "mixed_marks" and index["materials"][mat]["source"] in (
                            "打設コンクリート", "歩道と出入口の舗装", "灰色の細い目地"):
                        tri = surfaces.place(tops(tri), ground.visible, LIFT)
                        floor_parts.append(tri[..., :3].astype("<f4").astype(float))
                        floor = True
                    elif category in ("paint", "cover", "mixed_marks"):
                        # Thin covers and decals are laid out after all pavement is present.
                        top = tops(tri)
                        if fit_marking and key == "road":
                            top = fit_marking(name, top)
                        if len(top):
                            markings.append((key, mat, top))
                            used.add(mat)
                        continue
                    else:
                        z = ground.base(p)
                        dz = tri[..., 2].ravel() - old_grade(local)
                        tri[..., 2] = (z + dz).reshape(-1, 3)
                        if solid and " lamp_" in name:
                            low_contact = original[..., 2].ravel() <= shell[..., 2].min() + .035
                            tri[..., 2].ravel()[low_contact] = z[low_contact]
                            on_foot = low_contact.reshape(-1, 3)
                    if parking is not None and not floor and (
                            key == "road" and name.startswith(("縁石", "側溝")) or
                            key == "seven" and name.startswith(("県道側の低い境界壁", "国道沿いの歩道"))):
                        tri = cut_surface(tri, parking.floor)
                    if not len(tri):
                        continue
                    if "pole" in spec["assets"] and category == "rigid":
                        building_meshes[key, group].append(tri[..., :3].astype("<f4").astype(float))
                    if index["materials"][mat]["source"] == "O09 lens":
                        xyz = np.unique(tri[..., :3].reshape(-1, 3), axis=0).mean(axis=0)
                        street_lights.append([float(xyz[0]), float(xyz[2] - .03), float(-xyz[1])])
                        street_lens_material = mat
                    kind = "FLOOR_" if floor else "1WALL_" if solid and not intersects else ""
                    bucket = name if name.startswith("lamp_") else "_".join(map(str, np.floor(xy.mean((0, 1)) / 90).astype(int)))
                    queue(spec["lod_m"][key], bucket, mat, kind, tri, on_foot)
                    counts["triangles"] += len(tri) * (2 if index["materials"][mat]["two_sided"] else 1)
                    if kind == "1WALL_":
                        counts["physics_triangles"] += len(tri)
                    used.add(mat)
        if out:
            for mat in sorted(used):
                material = index["materials"][mat]
                if material["texture"] or material.get("lamp_art"):
                    register_material(out, mat, material, source_dir)
                else:
                    colors[mat] = (tuple(round(c * 255) for c in material["color"]),
                                   material["alpha"], material["two_sided"])
        report[key] = dict(counts, source_triangles=source_faces, materials=len(used),
                           textures=sum(bool(index["materials"][m]["texture"] or index["materials"][m].get("lamp_art")) for m in used),
                           road_overlap=sorted(set(suppressed)), collision=sorted(set(collision)),
                           rigid_anchor_residual_before_foot_fit_m=contacts, height_offsets_m=offsets)
    render_support = surfaces.SurfaceStack(
        surfaces.surface([ground.visible.paved.tri, *floor_parts]), ground.visible.exposed)
    for key, mat, top in markings:
        placed = surfaces.place(top, render_support, .010, seam_margin=.00034)
        bucket = "_".join(map(str, np.floor(top[..., :2].mean((0, 1)) / 90).astype(int)))
        queue(spec["lod_m"][key], bucket, mat, "LINES_", placed)
        report[key]["triangles"] += len(placed)

    physical = []
    # Keep the already drivable bands at the old walk edges. The outside of
    # an existing kerb or the drop to exposed ground then stays outside the
    # edge of the new collision polygons.
    old_walk_plan = footprint(ground.walk.tri)
    old_walk_outline = old_walk_plan.buffer(.002).buffer(-.002).boundary
    old_road_outline = ground.carriageway.buffer(.002).buffer(-.002).boundary
    legacy_edge_band = old_walk_outline.union(old_road_outline).buffer(.16)
    # Only make a ROAD collider where the new pavement takes the place of GRASS.
    # The existing asphalt and sidewalk already have the required surface key.
    keep_legacy = legacy_edge_band.union(old_walk_plan).union(ground.carriageway)
    for lod, mat, visible in physics_parts:
        # Use only patches that agree with the old drivable grade. This preserves
        # kerbs and avoids introducing a ramp over an old sidewalk or across a lot lip.
        visible = clip_triangles(visible, keep_legacy, difference=True)
        triangles = compatible_physics(visible, ground.physics)
        if len(triangles):
            physical.append(triangles[..., :3])
            bucket = "_".join(map(str, np.floor(triangles[..., :2].mean((0, 1)) / 90).astype(int)))
            queue(lod, bucket, mat, "1ROAD_", triangles)
    pole_markers = {}
    two_sided_materials = []
    if "pole" in spec["assets"]:
        from . import nagoki_poles
        options = spec["assets"]["pole"]
        buildings = {key: np.concatenate(parts) for key, parts in building_meshes.items()}
        parts, report["pole"], pole_markers = nagoki_poles.build(
            ground, render_support, options, report["signal"]["height_offsets_m"], buildings)
        two_sided_materials = report["pole"]["two_sided_materials"]
        for lod, bucket, material, kind, tri, feet in parts:
            if bucket.startswith("pole_collision_"):
                material = "nagoki_i03_pole_collision"
                colors[material] = ((128, 128, 128), False, False)
            queue(lod, bucket, material, kind, tri, feet)
        if out:
            source_dir = landmarks.DIR / asset_source("pole").name
            materials = read(source_dir / "index.json")["materials"]
            for mat in report["pole"]["materials_used"]:
                material = {**materials[mat], "two_sided": False}
                if material["texture"]:
                    register_material(out, mat, material, source_dir)
                else:
                    colors[mat] = (tuple(round(c * 255) for c in material["color"]),
                                   material["alpha"], material["two_sided"])
    if out:
        report["height_checks"] = write_meshes(
            out, color_atlas(out, batches, colors, street_lens_material, two_sided_materials))
        report["height_checks"].update(pole_markers)
        out.save()
    o05_shift, _ = frame(read(asset_source("se") / "asset.json"))
    se = read(asset_source("se") / "asset.json")
    foot = to_xy([min(se["signs"]["support_lat_lon"])])
    report["o05_origin"] = {"xy_origin": o05_shift.tolist(), "south_foot_xy": foot[0].tolist(),
                            "base_z_m": float(ground.base(foot)[0]),
                            "model_z_m": 0.0, "sign_rigid_offset_m": report["se"]["height_offsets_m"]["丸太"]}
    report["street_lights_ac"] = street_lights
    report["street_lens_material"] = street_lens_material
    report["new_road_cut_at_lots_m2"] = road_lot_overlap
    zones = {name: shapely.union_all(geoms) for name, geoms in shapes.items()}
    zones["replacement_physics"] = surfaces.surface(physical)
    zones["floor_surface"] = surfaces.surface(floor_parts)
    return report, zones
