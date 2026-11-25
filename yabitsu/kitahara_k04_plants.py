"""写真で葉が切れていたところを、疎密のある下草と低木で覆う。"""
from collections import defaultdict

import numpy as np
import shapely

from .kitahara_k02_plants import _foliage_materials, _ground_cover, _crown, UV
from .kitahara_k04_layout import GROUP
from . import geo


def plant(layout, ground, profiles, manifest, excluded):
    rng = np.random.default_rng(layout.design["planting_seed"])
    _foliage_materials(manifest)
    batches, rooted = defaultdict(list), []
    protected = layout.protected
    for ident, p in profiles.items():
        xy, base, h = p["xy"], p["base"], p["height"]
        # Add a few dense patches and leave the pattern and drainage in view.
        ds = .46 if ident in ("wall_east_between", "wall_east_bridge_end") else .85
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        grid = np.arange(ds, distances[-1]-ds, ds)
        grid += rng.uniform(-.34, .34, len(grid))*ds
        density = .66 + .24*np.sin(grid*.38)
        use = grid[rng.random(len(grid)) < density]
        if not len(use):
            continue
        line = np.column_stack([np.interp(use, distances, x) for x in xy.T])
        following = np.column_stack([np.interp(use+.04, distances, x) for x in xy.T])
        tangents = following - line
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), .001)
        normal = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        normal *= 1 if p["side"] == "L" else -1
        setback = np.interp(use, distances, h) * p["batter"] + rng.uniform(.29, 1.07, len(use))
        xyz = line + normal * setback[:, None]
        for j, point in enumerate(xyz):
            s, _ = layout.coordinates(point)
            rooted.append((float(s[0]), point, rng.uniform(.35,1.25), rng.uniform(.42,.83), j % 4 == 0, False))
    for lo, hi, offsets, rate in ((29519.,29571.,(9,12,15,19,24,31,38,44), 2.25),
                                  (29677.,29714.,(14,20,28,38,45), 3.2),
                                  (29741.,29816.,(6,9,12,16), 2.1)):
        for off in offsets:
            for s in np.arange(lo, hi, rate):
                if rng.random() < .16:
                    continue
                s += rng.uniform(-.94,.94)
                point = layout.at(s, -off + rng.uniform(-1,1))[0]
                tree = off >= 18 and rng.random() < (.32 if lo < 29530 else .22)
                height = rng.uniform(2.6,7.2) if tree else rng.uniform(.43,1.38)
                radius = rng.uniform(.8,1.55) if not tree else height*.29
                rooted.append((s, point, height, radius, False, tree))

    # Trees frame the lake on both promontories. The channel between them
    # stays low so it can still be seen from the driving seat.
    for a,b,offset in ((29519.,29531.,25.),(29558.,29572.,23.),(29559.,29570.,34.)):
        for s in np.arange(a,b,2.7):
            at = s+rng.uniform(-.8,.8)
            xy = layout.at(at,-offset+rng.uniform(-2.4,2.4))[0]
            height = rng.uniform(4.2,7.8)
            rooted.append((at,xy,height,height*.32,False,True))
    # The wall crests in the photos are backed by overlapping leaves, with
    # the taller trunks farther back. Make two staggered depths at those cuts.
    for a,b,side,depth in ((29612.,29661.,-1,7.4),(29721.,29738.,-1,7.7),
                           (29838.,29869.,1,5.8)):
        for i,s in enumerate(np.arange(a,b,1.15)):
            at = s+rng.uniform(-.72,.72)
            offset = (depth + rng.uniform(-.21,.7) + (i % 3)*.83)*side
            xy = layout.at(at,offset)[0]
            rooted.append((at,xy,rng.uniform(1.10,2.65),rng.uniform(.62,1.32),False,False))

    # Wooded area to the east of the junction and vegetation around the
    # northern timber access. Leave both of the photographed openings.
    route = np.asarray(layout.alignment["junction"]["road64_curve_latlon"])
    branch = shapely.LineString(np.column_stack(geo.to_local(*route.T)))
    for (x,y,dx,dy) in ((1137,10066,7.,9.), (1145,10082,9.,16.),
                          (1151,10102,12.,15.), (1160,10121,15.,16.),
                          (1135,10056,2.8,4.4)):
        for _ in range(42):
            xy = np.array([x,y])+rng.uniform(-1,1,2)*[dx,dy]
            if branch.distance(shapely.Point(xy)) < 5.1:
                continue
            s,d = layout.coordinates(xy)
            if s[0] < 29908 and d[0] > -6.1:
                continue
            tree = rng.random() < .26
            radius = rng.uniform(1.7,3.2) if tree else rng.uniform(.5,1.5)
            height = radius*rng.uniform(2.2,2.7) if tree else radius*rng.uniform(.8,1.7)
            rooted.append((float(s[0]),xy,height,radius,False,tree))

    contacts = []
    for s, xy, height, radius, grass, tree in rooted:
        loc = shapely.Point(xy)
        if (excluded.distance(loc) < radius and not (29878. < s < 29904. and excluded.distance(loc) > .65)) or protected.distance(loc) < radius:
            continue
        h = ground.sample(*xy)[0]
        if h < 285.5:
            continue
        if tree:
            parts, feet = _crown(xy, h, height, radius, rng, ground.sample, distant=True)
        else:
            parts, feet = _ground_cover(xy, height, radius, rng, ground.sample, grass)
        visible = [np.asarray(cards).reshape(-1, 3) for cards in parts.values() if cards]
        if not visible:
            continue
        points = np.concatenate(visible)
        t, lateral = layout.coordinates(points[:, :2])
        close = np.abs(lateral) < np.where(lateral < 0, 3.55 + layout.walk_width(t), 3.78)
        close &= (t < 29902) & (points[:, 2] - layout.z(points[:, :2]) < 4.7)
        if close.any() or not layout.on_or_after_start(points[:, :2]).all():
            continue
        if np.any(shapely.intersects_xy(protected, *points[:, :2].T)):
            continue
        contacts.extend(feet)
        for mat, cards in parts.items():
            batches[int((s-29503)//32), mat].extend(cards)
    for (i, mat), cards in sorted(batches.items()):
        if not cards:
            continue
        vertices = np.asarray(cards).reshape(-1,3)
        manifest.add_mesh(GROUP, f"k04_low_growth_{i:+03d}_{mat}".replace("+", "p").replace("-", "m"),
                          vertices, np.arange(len(vertices)).reshape(-1,4), np.tile(UV,(len(cards),1)),
                          mat, cast_shadows=False, lod_out=155.)
    return np.asarray(contacts).reshape(-1,3)
