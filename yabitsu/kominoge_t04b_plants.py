"""Locally fit vegetation and trace the photographed cultivated parcels."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import shapely

from . import start_lot, textures
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04b_ground import CROPS, span

# Coordinates on the registered aerial photo, expressed as fractions of its width
# and height. The photo is a survey reference, not a texture source.
WEST_DARK = [(.077,.220),(.106,.233),(.130,.280),(.190,.306),(.199,.333),
             (.183,.367),(.140,.414),(.098,.449),(.063,.425),(.039,.389),(.045,.318)]
WEST_ROWS = [(.201,.374),(.266,.342),(.333,.333),(.409,.337),(.428,.388),
             (.413,.459),(.398,.535),(.379,.60),(.348,.644),(.297,.658),
             (.242,.608),(.188,.549),(.143,.463),(.168,.415)]
WEST_SQUARE = [(.277,.652),(.354,.653),(.348,.682),(.339,.707),(.298,.697)]
SCREEN_HEIGHTS = {
    "road_hedge_corner": 1.95, "road_hedge_south": 2.56, "road_hedge_drive": 2.28,
    "road_hedge_gate": 2.50, "road_hedge_center": 2.84, "road_hedge_bright": 2.32,
    "road_hedge_tall": 3.78, "road_hedge_small": 1.12, "road_hedge_copper": 2.46,
    "road_east_low_n": 1.65, "road_east_low_s": 1.62, "road_garden_pine_e": 4.1,
}


def field_image(side, n=1024):
    rng = np.random.default_rng(441 if side == "west" else 442)
    y, x = np.mgrid[:n, :n] / (n - 1)
    clumps = textures.periodic_noise(n, 37, rng)
    mottling = textures.periodic_noise(n, 9, rng)
    seasonal = textures.periodic_noise(n, 136, rng)
    def mask(points):
        raster = Image.new("L", (n, n))
        ImageDraw.Draw(raster).polygon([(u*n, v*n) for u, v in points], fill=255)
        return np.asarray(raster.filter(ImageFilter.GaussianBlur(4)), float) / 255.
    if side == "west":
        old_bed, striped, square = map(mask, (WEST_DARK, WEST_ROWS, WEST_SQUARE))
        waves = np.cos(2*np.pi*(y+.08*x)/.029 + clumps*1.08)
        rows = np.clip(1.15*waves + (clumps-.53)*3, 0, 1)
        amount = np.clip(.77+(clumps-.48)*.75+(seasonal-.5)*.64, .34, 1.)
        amount = amount*(1-striped)+striped*np.clip(.22+.60*rows+(seasonal-.53)*.68, .06, .90)
        amount *= 1-.86*np.maximum(old_bed, square)
        soil = np.array([123, 106, 79]) - (old_bed*.50+square*.43)[..., None]*[91, 85, 76]
        grass = np.array([78, 94, 53]) + (seasonal-.5)[..., None]*[37, 35, 31]
    else:
        color_rows = np.cos(2*np.pi*(x+.10*y)/.019 + mottling*.62)
        amount = np.clip((clumps-.27)*3.10+(seasonal-.5)*.93+.18*color_rows, .02, .98)
        soil = np.array([120, 105, 78])
        grass = np.array([84, 107, 49])
    grain = (mottling-.5)*22+(clumps-.5)*20+rng.normal(0, 3.2, x.shape)
    rgb = soil*(1-amount[..., None])+grass*amount[..., None]+grain[..., None]
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))


def hedge_screen(ground, road):
    """Plant the irregular second layer of the garden hedge above the east stonework."""
    rng = np.random.default_rng(4146)
    centers = [
        (1046.56,-2302.35, 1.22, 1.60, 2.77),
        (1046.90,-2304.13, 1.28, 1.65, 2.83),
        (1047.23,-2305.73, 1.26, 1.70, 2.78),
        (1048.40,-2307.13, 1.39, 1.75, 3.02),
        (1049.35,-2309.11, 1.45, 1.89, 3.20),
        (1049.96,-2311.02, 1.48, 1.57, 3.18),
        (1050.29,-2312.62, 1.59, 1.72, 3.55),
        (1051.22,-2314.33, 1.61, 1.55, 3.64),
        (1049.92,-2314.47, 1.35, 1.17, 3.94),
        (1047.70,-2313.95, 1.66, 1.35, 4.36),
    ]
    dense, leaves = [], []
    for x, y, rx, ry, h in centers:
        z = ground([[x, y]])[0]
        step = 13
        phases = np.arange(step)*2*np.pi/step+rng.uniform(0,.40)
        profile = [(0.,.53),(.16,.83),(.44,.98),(.67,.96),(.84,.78),(.96,.54),(1.,.08)]
        phase = rng.uniform(0, 2*np.pi)
        rings = []
        for height, ratio in profile:
            angles = phases + height*.24
            r = ratio*rng.uniform(.88, 1.10, step)
            rings.append(np.c_[x + rx*(np.cos(angles)*r+.11*height*np.cos(phase)),
                               y + ry*(np.sin(angles)*r+.11*height*np.sin(phase)),
                               z-.02 + h*height + np.sin(phases+phase)*.065*height])
        rings[0][:, 2] = ground(rings[0][:, :2]) - .018
        v = np.concatenate(rings)
        i = np.arange(step)
        face = np.concatenate([np.c_[k*step+i, k*step+(i+1)%step,
                                     (k+1)*step+(i+1)%step, (k+1)*step+i]
                               for k in range(len(profile)-1)])
        uv = np.c_[v[:, 0]+v[:, 1], v[:, 2]] / 1.15
        dense.append((v, face, uv))
        for k, center in enumerate(v[step:]):
            if k % 2 == 0:
                leaves.extend(leaf_cluster(center, [.34,.40,.31], rng, 3))
    if any(shapely.contains_xy(road, *v[:, :2].T).any() for v, _, _ in [*dense, *leaves]):
        raise ValueError("東の新しい枝葉が車道にはみ出しています")
    return start_lot._merge(dense), start_lot._merge(leaves), centers


def crop_datum(vertices, row):
    profile = row["soil"]
    angle = np.radians(-row["heading"])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    x, y = ((vertices[:, :2] - [row["east_m"], row["north_m"]]) @ rot).T
    xs, ys, zs = [np.asarray(profile[k]) for k in ("x", "y", "z_rel")]
    rows = [np.interp(x, xs, z) for z in zs]
    j = np.clip(np.searchsorted(ys, y)-1, 0, len(ys)-2)
    frac = np.clip((y-ys[j])/(ys[j+1]-ys[j]), 0., 1.)
    level = np.asarray(rows)
    i = np.arange(len(x))
    return row["ground_m"] + level[j, i]*(1-frac) + level[j+1, i]*frac + .014


def adjust(parts, rows, placements, ground, before_ground):
    changed, audit = {}, {}
    for key, (rot, trans) in placements.items():
        row = rows[key]
        kind = row.get("kind")
        if kind not in {"grass", "hedge_strip", "hedge", "tree"} and key not in CROPS:
            continue
        if kind == "tree" and key not in SCREEN_HEIGHTS and "bamboo" not in key:
            continue
        subset = parts[key]
        low = min(float(v[:, 2].min()) for _, v, _ in subset)
        high = max(float(v[:, 2].max()) for _, v, _ in subset)
        growth = SCREEN_HEIGHTS.get(key)
        if key == "road_east_leaves":
            # These are rooted in the cap of the stone wall and hang out over its face.
            continue
        old_gaps, new_gaps = [], []
        adjusted = []
        for part, source, faces in subset:
            v = source.copy()
            world = v[:, :3] @ rot.T + trans
            start = world.copy()
            if key in CROPS:
                datum = crop_datum(v, row)
                world_base = np.c_[v[:, :2], datum] @ rot.T + trans
                level = ground(world[:, :2])
                world[:, 2] += level - world_base[:, 2] - .016
                old_gaps.extend(world_base[:, 2]-before_ground(world_base[:, :2]))
                new_gaps.extend(np.full(len(v), -.016))
            elif kind == "grass":
                # The T03 strips use one independently placed triangle per blade.
                expanded = world[faces].copy()
                root_idx = np.argsort(expanded[:, :, 2], axis=1)[:, :2]
                ij = np.arange(len(faces))[:, None]
                roots = expanded[ij, root_idx]
                expected = ground(roots[:, :, :2].reshape(-1, 2)).reshape(-1, 2)
                old_gaps.extend((roots[:, :, 2] - before_ground(roots[:, :, :2].reshape(-1,2)).reshape(-1,2)).ravel())
                delta = expected-.014-roots[:, :, 2]
                expanded[:, :, 2] += delta.mean(1)[:, None]
                expanded[ij, root_idx, 2] = expected-.014
                new_gaps.extend((expanded[ij, root_idx, 2]-expected).ravel())
                v = source[faces].reshape(-1, source.shape[1]).copy()
                world = expanded.reshape(-1, 3)
                faces = np.arange(len(v)).reshape(-1, 3)
            else:
                # Bottom rings follow the ground, with taller and denser foliage above.
                xy = world[:, :2]
                center = np.asarray([row["east_m"], row["north_m"], row["ground_m"]])
                reference = (np.c_[source[:, :2], np.full(len(source), low)] @ rot.T + trans)[:, 2]
                relative = world[:, 2] - reference
                at_center = (center @ rot.T + trans)[None, :2]
                level = ground(xy)
                if kind == "tree" and growth is None:
                    # Attach bamboo stems without changing branches and leaves in the forest.
                    blend = np.clip(1-relative/.72, 0, 1)
                    world[:, 2] += (level-.019-reference)*blend
                else:
                    scale = growth/max(.1, high-low) if growth else 1.
                    blend = np.clip(1-relative/.54, 0, 1)
                    elevated = level*blend + ground(at_center)[0]*(1-blend)
                    world[:, 2] = (level if kind == "hedge_strip" else elevated)-.021 + relative*scale
                probe = source[:, 2] <= low+.013
                old_gaps.extend(start[probe, 2] - before_ground(start[probe, :2]))
                new_gaps.extend(world[probe, 2] - ground(xy[probe]))
            if not np.isfinite(world).all():
                raise ValueError(f"{key}: 地面が見つからない植生があります")
            v[:, :3] = (world-trans) @ rot
            adjusted.append((part, v, faces))
        changed[key] = adjusted
        audit[key] = {"before_m": span(np.asarray(old_gaps)), "after_m": span(np.asarray(new_gaps)),
                      "samples": len(new_gaps), "method": "植え込みを育てて接地" if key in SCREEN_HEIGHTS else "地面に沿わせる"}
    return changed, audit


def ground_blades(flat, node, ground, old_ground):
    v, faces = node.mesh(flat.data)
    if len(v) % 5 or np.any(faces // 5 != faces[:, :1] // 5):
        raise ValueError(f"{node.name}: 草の面の構造が変わりました")
    active = np.unique(faces // 5)
    world = np.array(v).reshape(-1, 5, 11)
    roots = world[active, :2]
    xy = roots[:, :, [0, 2]].reshape(-1, 2)*[1, -1]
    base = ground(xy).reshape(-1, 2)
    before = roots[:, :, 1]-old_ground(xy).reshape(-1, 2)
    offset = base-.018-roots[:, :, 1]
    world[active, :, 1] += offset.mean(1)[:, None]
    world[active, :2, 1] = base-.018
    after = world[active, :2, 1]-base
    return world.reshape(-1, 11), {"before_m": span(before.ravel()), "after_m": span(after.ravel()),
                                  "samples": int(before.size), "method": "株元を1枚ずつ接地"}
