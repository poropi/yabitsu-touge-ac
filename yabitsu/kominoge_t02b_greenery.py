"""小蓑毛の夏の植生と、現地写真を参考に描いた地表模様。"""
import numpy as np
from PIL import Image, ImageDraw
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import textures
from .branches import ISLAND_H
from .house_kit import Parts
from .kominoge_split import pieces
from .start_lot import _merge


def stone_texture():
    # 壁の既存UVは縦2 m・横4 m。斜めの目地をこの実寸に合わせる。
    rng = np.random.default_rng(3441)
    y, x = np.mgrid[:512, :256] / 256
    u, v = (x + y) * 4, (x - y) * 4
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    d = np.minimum.reduce([u - i, i + 1 - u, v - j, j + 1 - v])
    mottling = textures.periodic_noise(512, 22, rng)[:, :256]
    weather = textures.periodic_noise(512, 87, rng)[:, :256]
    grit = rng.normal(0, .018, d.shape)
    value = (rng.uniform(.84, 1.08, (8, 8))[i % 8, j % 8]
             + (mottling - .5) * .23 + (weather - .5) * .29 + grit)
    value *= np.interp(d, [0, .025, .055, .105], [.71, .78, .98, 1.])
    return Image.fromarray(np.uint8(np.clip(value[..., None] * [156, 144, 124], 0, 255)))


def ground_texture(kind):
    rng = np.random.default_rng({"gravel": 3414, "field": 3434, "forest": 3460}[kind])
    n = 512
    low = textures.periodic_noise(n, 57, rng)
    high = textures.periodic_noise(n, 4, rng) - .5
    if kind == "gravel":
        base = np.array([111, 108, 101])
        amplitude = 71
    elif kind == "field":
        base = np.array([111, 94, 73])
        amplitude = 45
    else:
        base = np.array([73, 87, 48])
        amplitude = 53
    color = base + (38 * (low - .5) + amplitude * high + rng.normal(0, 5, (n, n)))[..., None]
    green = np.clip((low - .52) * (3. if kind == "gravel" else 2.), 0, .67)
    color = color * (1 - green[..., None]) + np.array([91, 103, 57]) * green[..., None]
    image = Image.fromarray(np.uint8(np.clip(color, 0, 255)))
    if kind == "gravel":
        draw = ImageDraw.Draw(image)
        for _ in range(5900):
            x, y = rng.integers(0, n, 2)
            r = rng.integers(1, 4)
            tint = int(rng.choice([75, 98, 119, 146, 162], p=[.15, .24, .25, .24, .12]))
            draw.polygon([(x-r, y), (x, y-r), (x+r+1, y), (x+1, y+r)],
                         fill=(tint + 3, tint + 2, tint))
        for _ in range(300):
            x, y = rng.integers(0, n, 2)
            r = int(rng.integers(2, 6))
            draw.polygon([(x-r, y+2), (x-1, y-r), (x+r, y-2), (x+1, y+2)],
                         fill=tuple(rng.integers([81, 57, 34], [122, 92, 58]).tolist()))
    return image


def leaf_picture(bamboo=False, tree=False):
    """羽根状の竹の小枝、またはつつじの丸い葉の束を透過画像に描く。"""
    rng = np.random.default_rng(76 if tree else 71 if bamboo else 73)
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    for _ in range(310 if tree else 145 if bamboo else 260):
        x, y = rng.uniform(-1., 1., 2)
        if x*x + y*y > 1.0:
            continue
        x, y = 128 + 105 * x, 128 + 105 * y
        angle = rng.uniform(-np.pi, np.pi)
        t = np.array([np.cos(angle), np.sin(angle)])
        n = np.array([-t[1], t[0]])
        half = rng.uniform(7, 20) if bamboo else rng.uniform(5, 14)
        width = half * (rng.uniform(.1, .22) if bamboo else rng.uniform(.30, .58))
        p = np.array([x, y])
        shape = [p - half*t, p - .40*half*t + .82*width*n, p + .24*half*t + width*n,
                 p + half*t, p + .34*half*t - .78*width*n, p - .44*half*t - width*n]
        value = rng.uniform(.68, 1.34)
        leaf = [107, 150, 48] if tree else [78, 113, 35] if bamboo else [94, 130, 40]
        color = np.uint8(np.clip(np.array(leaf) * value, 0, 255))
        draw.polygon([tuple(q) for q in shape], fill=tuple(color.tolist()) + (255,))
        if not bamboo and half > 9:
            draw.line([tuple(p - .7*half*t), tuple(p + .75*half*t)], fill=(105, 134, 58, 235), width=1)
    return image


def bark_texture():
    rng = np.random.default_rng(11)
    patch = textures.periodic_noise(256, 18, rng)
    grooves = textures.periodic_noise(256, 7, rng).mean(axis=0)
    value = 82 + 64*(patch-.5) + 73*(grooves-.5)
    return Image.fromarray(np.uint8(np.clip(value[..., None]+[6, 3, -3], 0, 255)))


def blade_clumps(points, height, ground, rng, material, name, *, wide=False, stems=11):
    if len(points) == 0:
        return []
    n = len(points)
    angle = rng.uniform(0, 2 * np.pi, (n, stems))
    radial = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    sideways = radial[..., [1, 0]] * [-1, 1]
    h = np.asarray(height)[:, None] * rng.uniform(.40, 1., (n, stems))
    z = ground(*points.T)[:, None]
    bases = points[:, None] + rng.uniform(.015, .12, (n, stems, 1)) * radial
    mid = bases + h[..., None] * (.30 if wide else .25) * radial
    tip = bases + h[..., None] * (.86 if wide else .57) * radial
    w = rng.uniform(.017, .033, (n, stems, 1)) * (1.65 if wide else 1)
    def xyz(xy, alt):
        return np.concatenate([xy, np.broadcast_to(alt, h.shape)[..., None]], axis=-1)
    v = np.stack([xyz(bases-sideways*w*.35, z-.025), xyz(bases+sideways*w*.35, z-.025),
                  xyz(mid-sideways*w, z+h*.70), xyz(mid+sideways*w, z+h*.70),
                  xyz(tip, z+h)], axis=2).reshape(-1, 5, 3)
    faces = np.stack([np.arange(len(v)) * 5 + i for i in range(5)], axis=1)
    uv = np.tile([[0, 0], [1, 0], [0, .7], [1, .7], [.5, 1]], (len(v), 1))
    return [(name, v.reshape(-1, 3), np.vstack([faces[:, p] for p in ([0, 1, 3], [0, 3, 2], [2, 3, 4])]),
             uv, material, True)]


def leaf_cluster(center, spread, rng, pairs):
    cards = []
    for _ in range(pairs):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        across = np.cross(direction, [0, 0, 1.])
        across /= np.linalg.norm(across)
        up = np.cross(direction, across)
        at = np.asarray(center) + rng.uniform(-.65, .65, 3) * spread
        w, h = rng.uniform(.53, 1.06, 2) * [max(spread[:2]), max(spread)]
        cards.append((np.array([at-w*across-h*up, at+w*across-h*up, at+w*across+h*up, at-w*across+h*up]),
                      np.array([[0, 1, 2, 3]]), np.array([[0, 0], [1, 0], [1, 1], [0, 1]])))
    return cards


def island_planting(split, rng, supports):
    ground = lambda x, y: split.ground.z(x, y) + ISLAND_H
    wood = Parts()
    positions = [*split.features["sakura"], *split.features["trees_additional"]]
    for i, (p, height, width, lean) in enumerate(zip(
            positions, [7.15, 7.45, 4.7], [2.38, 1.82, 1.57],
            [[.18,-.32], [-.37,.27], [.24,.31]], strict=True)):
        z = ground(*p)[0]
        lean = np.asarray(lean)
        trunk = [np.r_[p+d*lean, z+t*height] for d,t in ((0,-.018), (.30,.32), (.86,.58), (1.0,.85))]
        size = [.20,.145,.077] if i == 0 else [.155,.123,.055]
        for k in range(3):
            wood.cyl("t02b_bark", trunk[k], trunk[k+1], size[k], seg=11)
        leaves = []
        rotation = rng.uniform(0, 2*np.pi)
        for j in range(8):
            angle = rotation + j * 2.39996
            radial = np.array([np.cos(angle), np.sin(angle)])
            level = rng.uniform(.55,.88)
            radius = width * rng.uniform(.47,.83) * (1.12 - .44*(level-.55))
            tip = np.r_[p+lean+radial*radius, z+height*level]
            fork = trunk[1 if j < 4 else 2] * .70 + tip * .30
            joint = trunk[1 if j < 4 else 2]
            wood.cyl("t02b_bark", joint, fork, size[1]*.64, seg=8)
            wood.cyl("t02b_bark", fork, tip, size[1]*.32, seg=7)
            for k in range(3):
                off = radial * width * (.19*(k-1))
                spread = [width*.39, width*.35, width*.34]
                center = tip + np.r_[off + rng.uniform(-.29,.29,2), rng.uniform(-.30,.47)]
                leaves.extend(leaf_cluster(center, spread, rng, 6))
        for j in range(5):
            offset = rng.uniform(-.52,.52,2)*width
            center = np.r_[p+lean+offset, z+height*rng.uniform(.80,.91)]
            leaves.extend(leaf_cluster(center, [width*.42, width*.40, width*.38], rng, 7))
        yield f"t02b_island_tree_crown_{i}", *_merge(leaves), "t02b_tree_leaf", True
    yield from wood.items("t02b_island_trees", "")

    shrubs = []
    positions = split.features["shrubs"]
    sizes = [.38, .31, .61, .51, .86, .37, .62, .80, .48, .70, .91, .39, .56, .42, .78, .45, .68, .30]
    structure = np.concatenate([split.features[k] for k in ("torii", "lanterns", "monument")])
    for p, height in zip(positions, sizes, strict=True):
        if np.min(np.linalg.norm(supports - p, axis=1)) < .38:
            continue
        width = min(height * 1.14, split.island.boundary.distance(Point(p)) * .78 + .18)
        z = ground(*p)[0]
        for _ in range(int(rng.integers(6, 12))):
            offset = rng.uniform(-.59, .59, 2) * width
            center = np.r_[p+offset, z+height*rng.uniform(.36, .83)]
            shrubs.extend(leaf_cluster(center, [width*.52, width*.49, height*.31], rng, 5))
    yield "t02b_azaleas", *_merge(shrubs), "t02b_azalea_leaf", True
    area = split.island.buffer(-.29)
    x0, y0, x1, y1 = area.bounds
    pts = rng.uniform([x0,y0], [x1,y1], (1150,2))
    pts = pts[shapely.contains_xy(area, *pts.T)]
    pts = pts[(np.linalg.norm(pts[:, None] - structure, axis=2).min(1) > .78)
              & (np.linalg.norm(pts[:, None] - supports, axis=2).min(1) > .33)]
    short = pts[::2]
    yield from blade_clumps(short, rng.uniform(.09, .30, len(short)), ground, rng, "t02b_grass", "t02b_island_grass")
    pts = pts[1::12]
    yield from blade_clumps(pts, rng.uniform(.30, .78, len(pts)), ground, rng, "t02b_light_grass",
                           "t02b_island_long_leaves", wide=True, stems=18)


def surroundings(split, terrain, rng, sign_centers):
    # 林の手前だけを塞ぎ、奥の既存の高木を残す。葉は高さの異なる層に置く。
    features = split.features
    rail = LineString(features["guardrail_ne"])
    woods = Polygon(features["woods_east"]).buffer(0)
    strip = woods.intersection(rail.buffer(7.8)).difference(split.area().buffer(.38))
    yield from pieces("t02b_wood_floor", strip, terrain.z, .035, "t02b_wood_floor", cell=.70, uv_scale=3.)
    roots = []
    for s in np.arange(.55, rail.length-.1, .95):
        p = np.array(rail.interpolate(s).coords[0])
        roots.extend([p + [x, rng.uniform(-.36,.36)] for x in (1.05, 2.22, 3.45, 5.1)])
    xy = np.asarray(roots)
    keep = np.linalg.norm(xy[:, None] - sign_centers, axis=2).min(1) > .98
    xy = xy[shapely.contains_xy(strip, *xy.T) & keep]
    base = terrain.z(*xy.T)
    bamboo_cards, undergrowth = [], []
    stems = []
    for i, (p, z) in enumerate(zip(xy, base, strict=True)):
        height = rng.uniform(2.9, 5.15) if i % 4 else rng.uniform(4.7, 7.35)
        for _ in range(3):
            end = p + rng.uniform(-.48, .48, 2)
            stems.append((np.r_[p + .36*(end-p), z-.045], np.r_[end, z+height], rng.uniform(.012,.024)))
            for level in [.44, .66, .83, 1.]:
                bamboo_cards.extend(leaf_cluster([*end, z+level*height], [.51, .55, .53], rng, 4))
        undergrowth.extend(leaf_cluster([*p, z+.48], [.74, .68, .56], rng, 6))
    culms = Parts()
    for a, b, radius in stems:
        culms.cyl("t02b_culm", a, b, radius, seg=5)
    yield from culms.items("t02b_bamboo", "")
    for offset in range(0, len(bamboo_cards), 5000):
        yield f"t02b_bamboo_leaves_{offset//5000}", *_merge(bamboo_cards[offset:offset+5000]), "t02b_bamboo_leaf", True
    yield "t02b_wood_undergrowth", *_merge(undergrowth), "t02b_azalea_leaf", True

    stations, _, top, _, _ = split.wall()
    normals = split.ground.frame(stations)[1]
    valid = (stations > stations[0] + 2.5) & (stations < stations[-1] - 2.5)
    top, normals = top[valid], normals[valid]
    for i, lateral in enumerate((.36, .76, 1.25, 1.94, 2.71, 3.58)):
        xy = top + normals * (lateral + rng.uniform(-.19, .19, len(top)))[:, None]
        height = rng.uniform(.43, .92, len(xy))
        yield from blade_clumps(xy, height, terrain.z, rng, ("t02b_light_grass" if i % 2 == 0 else "t02b_grass"),
                               f"t02b_west_grass_{i}", stems=14)

    field = Polygon(features["fields_east"]).buffer(0).difference(split.area().union(terrain.face).buffer(.15))
    occupied = Polygon(features["house_se_dark"]).union(Polygon(features["house_se_orange"])).buffer(.5)
    field = field.difference(occupied)
    yield from pieces("t02b_east_field", field, terrain.z, .035, "t02b_field_soil", cell=1., uv_scale=3.)
    bare = Polygon(features["crop_beds_east_near_road"]).buffer(.5)
    x0, y0, x1, y1 = field.bounds
    xy = rng.uniform([x0,y0], [x1,y1], (5800, 2))
    xy = xy[shapely.contains_xy(field.difference(bare).buffer(-.17), *xy.T)]
    margin = shapely.distance(shapely.points(xy), field.boundary)
    from_road = shapely.distance(shapely.points(xy), split.carriageway)
    pattern = np.cos(xy[:, 0]*1.04) + np.sin(xy[:, 1]*.72)
    xy = xy[((margin < 1.7) & (from_road < 12.)) | (pattern > .63)]
    for i, chunk in enumerate(np.array_split(xy, 6)):
        yield from blade_clumps(chunk, rng.uniform(.20, .83, len(chunk)), terrain.z, rng,
                               "t02b_grass" if i % 2 else "t02b_light_grass", f"t02b_field_grass_{i}", stems=10)
