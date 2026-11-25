"""蓑毛の倉庫前。M08の地面に丸く刈られた株を置き、写真で終わる位置に柵の端柱を戻す。"""
import json

import numpy as np
from scipy.spatial import cKDTree

from . import kn5, kn5_patch
from .house_kit import Parts
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, source_placements

BASE = WORK / "build_m08.final"
HEDGE = "m03_g_west_shed"
FENCE = "m03_g_west_white_b"
TIP_STATION = -16.63


def trim_fence_and_remove_hedge(track, layout, objects, delta):
    """既存柵の端柱と横桟の先を移し、外へはみ出る縦格子と旧植栽の面を外す。"""
    path = track / MODEL
    temp = path.with_suffix(".warehouse.tmp")
    clouds = {key: objects[key].xyz for key in (HEDGE, FENCE)}
    trees = {key: cKDTree(cloud) for key, cloud in clouds.items()}
    counts = {HEDGE: 0, FENCE: 0, "removed_picket_triangles": 0}
    with kn5_patch.open_flat(path) as flat:
        edits = {}
        for name, node in flat.nodes.items():
            if "m04_approved_" not in name:
                continue
            v, f = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(v)
            vertices = v.copy()
            keep = np.ones(len(f), bool)
            edited = False
            for key, cloud in clouds.items():
                use = ((xyz >= cloud.min(0)-.001) & (xyz <= cloud.max(0)+.001)).all(1)
                use[use] = trees[key].query(xyz[use])[0] < .00017
                if not np.any(use):
                    continue
                owned = use[f].all(axis=1)
                if np.any(owned != use[f].any(axis=1)):
                    raise ValueError(f"別の物と三角形を共有しています {key}/{name}")
                counts[key] += int(owned.sum())
                if key == HEDGE:
                    keep &= ~owned
                    edited = True
                    continue
                # The last picket is 6 cm from the terminal post. Only
                # the post itself and the two rail ends lie north of -16.07.
                s = np.full(len(v), -np.inf)
                s[use], _ = layout.coordinates(xyz[use, :2])
                terminal = use & (s > -16.075)
                vertices[terminal, :3] = (xyz[terminal] + delta) @ kn5.C.T
                beyond = owned & ((s[f].min(1) > TIP_STATION-.035) &
                                  (s[f].max(1) < -16.075))
                counts["removed_picket_triangles"] += int(beyond.sum())
                keep &= ~beyond
                edited |= terminal.any() or beyond.any()
            if edited:
                edits[name] = kn5_patch.indices_payload(flat, node, f[keep], vertices)
        if counts["removed_picket_triangles"] != 24 or not counts[HEDGE]:
            raise ValueError(f"北端の格子4本または植栽を特定できません {counts}")
        flat.patch(temp, edits)
        kn5_patch.verify_patch(flat, temp, edits)
    temp.replace(path)
    return counts


def apply(track, layout, manifest, group):
    surfaces, _ = read_surfaces(track, layout)
    triangles = list(surfaces.values())
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if name.startswith(("1GRASS_m07_", "1ROAD_m07_", "1GRASS_m08_", "1ROAD_m08_")):
                v, f = node.mesh(flat.data)
                triangles.append(kn5_patch.world_vertices(v)[f])
    floor = Height(np.concatenate(triangles))
    objects = source_placements(json.loads((BASE / "m08_placement.json").read_text()))
    with np.load(BASE / "m08_support_points.npz") as file:
        posts = file[FENCE].copy()
    station, _ = layout.coordinates(posts[:, :2])
    end = station > -16.1
    previous = (station < -17.5) & (station > -18.7)
    a, b = posts[end].mean(0), posts[previous].mean(0)
    # Move along the existing horizontal rail, without changing its bearing.
    two_s, _ = layout.coordinates(np.asarray([a[:2], b[:2]]))
    t = (TIP_STATION-two_s[0])/(two_s[1]-two_s[0])
    shift = (b-a) * t
    toes = posts[end, :2]+shift[:2]
    shift[2] = np.median(floor(toes) - posts[end, 2]) - .006
    posts[end] += shift
    counts = trim_fence_and_remove_hedge(track, layout, objects, shift)
    contacts = [dict(id="m09_warehouse_white_fence", xyz=posts.tolist())]

    # The side panorama shows separate trunks beneath the continuous trimmed
    # crown, ending at the southern corner of the white cladding.
    stations = [-32.95, -31.80, -30.55, -29.28, -28.03, -27.13]
    setbacks = [5.32, 5.36, 5.39, 5.33, 5.24, 5.17]
    heights = [1.38, 1.46, 1.50, 1.52, 1.45, 1.37]
    radii = [.68, .81, .85, .84, .72, .58]
    pts = layout.at(stations, setbacks)
    z = floor(pts)
    if not np.isfinite(z).all():
        raise ValueError("植栽の下にM08の地表がありません")
    rng = np.random.default_rng(4266)
    parts = Parts()
    for i, (xy, base, h, rad) in enumerate(zip(pts, z, heights, radii, strict=True)):
        root = np.r_[xy, base-.012]
        tip = np.r_[xy, base+h*.66]
        parts.cyl("m04_bark", root, tip, .035, seg=6)
        # Rounded, clipped shoulders and fine silhouette, with the lower
        # branches visible above the ground behind the pickets.
        angles = np.arange(12)*np.pi/6 + rng.uniform(-.18, .18)
        unit = np.c_[np.cos(angles), np.sin(angles)] * rng.uniform(.95, 1.04, (12,1))
        rings = []
        for frac, radius in ((.38,.18),(.47,.73),(.63,1.),(.83,.92),(.95,.66),(.99,.26)):
            rings.append(np.c_[xy + rad*radius*unit,
                               base + h*(frac+rng.uniform(-.025,.025,12))])
        for low, high in zip(rings, rings[1:]):
            for k in range(12):
                j = (k+1) % 12
                uv = [[k*.17,low[k,2]],[(k+1)*.17,low[j,2]],
                      [(k+1)*.17,high[j,2]],[k*.17,high[k,2]]]
                parts.quad("m07_plaza_hedge",[low[k],low[j],high[j],high[k]],uv)
        for k in range(12):
            j = (k+1) % 12
            points = np.array([rings[-1][k],rings[-1][j],np.r_[xy,base+h]])
            parts.tri("m07_plaza_hedge",points,points[:, :2])
        for sector in range(9):
            a = 2*np.pi*sector/9
            pos = np.r_[xy+.79*rad*np.array([np.cos(a),np.sin(a)]),base+.74*h]
            for v, _, uv in leaf_cluster(pos, [.16,.16,.15], rng, 3):
                parts.quad("m07_bank_leaf",v,uv)
        contacts.append(dict(id=f"m09_warehouse_shrub_{i+1:02}",xyz=[root.tolist()]))
    for _, v, f, uv, mat, _ in parts.items("m09_warehouse", ""):
        manifest.add_mesh(group, f"m09_warehouse_{mat}", v, f, uv, mat)
    return dict(contacts=contacts, removed_placements=[HEDGE, FENCE],
                hedge_height_range_m=[min(heights), max(heights)], hedge_count=len(pts),
                trimmed_fence=dict(old_post_center_s_m=float(two_s[0]), new_post_center_s_m=TIP_STATION,
                                   translated_enu_m=shift.tolist(), measured_end_range_s_m=[-16.72,-16.54],
                                   supports=len(posts), **counts))
