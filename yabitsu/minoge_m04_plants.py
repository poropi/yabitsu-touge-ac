"""M02の木立を、葉の輪郭と道からの距離に合わせて軽くする。"""
import csv
import json

import numpy as np
from PIL import Image, ImageDraw
import shapely
from shapely.geometry import Point

from .house_kit import Parts
from .kominoge_t02b_greenery import blade_clumps, leaf_cluster


def crown_image():
    rng = np.random.default_rng(60481)
    image = Image.new("RGBA", (256, 256))
    painter = ImageDraw.Draw(image)
    for _ in range(1250):
        a = rng.uniform(0, 2 * np.pi)
        r = np.sqrt(rng.random())
        edge = .92 + .055 * np.sin(9 * a) + .04 * np.cos(13 * a)
        px, py = 128 + 114 * r * edge * np.array([np.cos(a), np.sin(a)])
        w, h = rng.uniform(3.5, 8.5, 2)
        level = rng.uniform(.72, 1.26) * (1.11 - py / 540)
        color = tuple(np.clip(np.array([102, 139, 67]) * level, 0, 255).astype(int))
        painter.ellipse((px - w, py - h, px + w, py + h), fill=(*color, 255))
    return image


def objects(source, layout, ground, height, parts, *, north=None, access=None):
    with (source / "m02_contact.csv").open(newline="", encoding="utf-8") as file:
        guide = list(csv.DictReader(file))
    blocked = shapely.union_all([p.shape.buffer(.27) for p in parts.values()
                                 if p.row.get("collision")]).union(ground.pavement.buffer(.25))
    if access is not None:
        blocked = blocked.union(access.buffer(.22))
    planted = [p.origin[:2] for p in parts.values() if p.row.get("kind") == "tree"]
    existing = shapely.union_all([Point(*xy).buffer(2.1) for xy in planted])
    tree_groups = {}
    stats = {"original_trees": 0, "new_trees": 0, "grass_roots": 0, "tree_roots": []}
    rng = np.random.default_rng(40344)
    grass = []
    allowed = layout.scope if north is None else layout.scope.union(north)
    if north is not None:
        for s in np.arange(224., 282., 2.55):
            for side in (-1., 1.):
                for d in (7.6, 13.4, 21.7):
                    xy = layout.at(s + rng.uniform(-.8, .8), side * (d + rng.uniform(-1.8, 1.8)))[0]
                    if s > 267 and rng.random() < (s - 267.) / 21.:
                        continue
                    guide.append({"kind": "tree", "position": json.dumps(xy.tolist())})
                for d in (5.5, 6.5, 8.7):
                    xy = layout.at(s + rng.uniform(-.8, .8), side * d)[0]
                    guide.append({"kind": "grass", "position": json.dumps(xy.tolist())})
    for i, row in enumerate(guide):
        if row["kind"] != "tree" and row["kind"] != "grass":
            continue
        xy = np.array(json.loads(row["position"]))
        p = Point(*xy)
        if row["kind"] == "tree":
            stats["original_trees"] += 1
        if blocked.covers(p) or not allowed.contains(p):
            continue
        gap = ground.pavement.distance(p)
        z = height(xy[None])[0]
        if not np.isfinite(z):
            continue
        station, lateral = layout.coordinates(xy)
        tag = (int(station[0] // 24), int(np.sign(lateral[0])))
        if row["kind"] == "grass":
            if gap < 13. and i % (5 if gap > 4.5 else 3) == 0:
                grass.append(xy)
            continue
        if existing.covers(p) or gap > 49. or (gap > 27. and i % 3 == 0):
            continue
        h = rng.uniform(5.0, 8.8) if gap < 18 else rng.uniform(6.5, 10.8)
        radial = np.clip(h * .35, 1.25, 3.5)
        if not allowed.covers(p.buffer(radial * 1.55)):
            continue
        # The downstream parapet faces an open river and a house. The
        # terminal mouth has a clear view across the asphalt to the shop.
        # Keep the upstream wooded bank depicted in both bridge photographs.
        clear_sight = hasattr(ground, "m06_parcels") and (
            (100.0 < station[0] < 122.0 and 3.5 < lateral[0] < 22.0)
            or (54.0 < station[0] < 82.0 and 3.5 < lateral[0] < 14.0)
            or ground.channel.distance(p) < 3.6
        )
        wood, leaves = (Parts(), Parts()) if clear_sight else tree_groups.setdefault(tag, (Parts(), Parts()))
        width = min(.17, h * .022)
        wood.cyl("m04_bark", [*xy, z - .012], [*xy, z + h * .73], width, seg=5)
        a0 = rng.uniform(0., 2 * np.pi)
        for j in range(5 if gap < 21. else 3):
            angle = a0 + j * 2.399963
            arm = radial * (0.21 if j == 0 else .53)
            center = np.r_[xy + arm * np.array([np.sin(angle), np.cos(angle)]), z + h * (.86 - .075 * j)]
            radius = radial * (.79 if j in (0, 1) else .69)
            for theta in (angle, angle + 1.11, angle + 2.21):
                u = radius * np.array([np.cos(theta), np.sin(theta), 0])
                v = np.array([-u[1] * .23, u[0] * .23, radius * 1.02])
                leaves.quad("m04_crown", [center-u-v, center+u-v, center+u+v, center-u+v],
                            [[0, 0], [1, 0], [1, 1], [0, 1]])
        if clear_sight:
            continue
        stats["new_trees"] += 1
        stats["tree_roots"].append([*xy, z - .012])
    meshes = []
    for (station, side), (wood, leaves) in sorted(tree_groups.items()):
        tag = f"m04_copse_{station}_{side}"
        meshes.extend([*wood.items(tag, ""), *leaves.items(tag, "")])
    if grass:
        xy = np.array(grass)
        stats["grass_roots"] = len(xy)
        blades = rng.uniform(.23, .63, len(xy))
        meshes.extend(blade_clumps(xy, blades, lambda x, y: height(np.c_[x, y]) - .013,
                                   rng, "m04_grass", "m04_grass", wide=True, stems=3))

    # Sight screens retain the understorey that hides garages and blank lower walls.
    screen = Parts()
    for tag, start, end, off, tall in (
        ("slope", -47.5, -16.5, -5.1, 1.25), ("crest", -41., -18., -6.45, 2.0),
        ("east", -4., 24., -5.6, 1.75),
        ("bench", 39., 55., -5.3, 1.3), ("west", 11.5, 28.6, 5.1, 1.25),
        ("east_upper", 138.5, 147., -5.1, 1.65), ("woods", 161., 181., -5.75, 1.55),
        ("bridge", 122., 133.5, -5.5, 1.05),
        *((("north_east", 226., 275., -5.8, 1.25),
           ("north_west", 226., 269., 6.1, 1.0),
           ("gate", 151., 159., -6.75, 2.25)) if north is not None else ()),
    ):
        for p in layout.at(layout.samples(start, end, step=.83), off):
            pt = Point(*p)
            if blocked.covers(pt) or not allowed.covers(pt.buffer(1.25)):
                continue
            z = height(p[None])[0]
            if not np.isfinite(z):
                continue
            for q, _, uv in leaf_cluster([*p, z + .53 * tall], [.66, .56, tall * .51], rng, 6):
                screen.quad("m04_crown", q, uv)
    meshes.extend(screen.items("m04_screen", ""))
    return meshes, stats
