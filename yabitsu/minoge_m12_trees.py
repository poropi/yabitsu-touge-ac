"""蓑毛の石垣南側だけ、写真に見える透過広葉樹と連続した生け垣に整える。"""
from collections import defaultdict
import json

import numpy as np

from . import kn5, kn5_patch
from .minoge_m02_ground import WORK
from .minoge_m02_stage import MODEL
from .minoge_m10_forest import UV
from .minoge_m10_west import update_file


def _spray(cards, material, center, yaw, width, height, tilt):
    side = .5 * width * np.array([np.cos(yaw), np.sin(yaw), 0.])
    up = .5 * height * np.array([-np.sin(yaw)*tilt, np.cos(yaw)*tilt, 1.])
    cards[material].append([center-side-up, center+side-up, center+side+up, center-side+up])


def apply(track, layout, manifest, group):
    base = WORK / 'build_m11.final'
    central = json.loads((base / 'm11_build.json').read_text())['central']
    roots = {row['id']: np.mean(row['xyz'], axis=0) for row in central['contacts']}
    rng = np.random.default_rng(43864401)
    cards = defaultdict(list)
    shrubs = []
    for name, root in roots.items():
        if not name.startswith('m11_central_shrub_'):
            continue
        s, d = (float(a[0]) for a in layout.coordinates(root[:2]))
        if not (81.3 < s < 91.3 and -8.15 < d < -4.8):
            continue
        shrubs.append(root)
        along = layout.at(s+.10, d)[0] - layout.at(s, d)[0]
        tangent = np.arctan2(along[1], along[0])
        # The opening south of the hedge and the low block in front stay visible.
        # The shoots from neighbouring stems overlap in the plane of the frontage.
        crest = np.interp(s, [81.7, 83.8, 86.2, 89.8], [2.62, 3.18, 2.88, 3.49])
        crest += max(0., -d-5.6)*.32 + rng.uniform(-.24, .25)
        for j in range(8):
            layer = j % 3
            h = rng.uniform(1.08, 1.68) * (1.12 if layer == 0 else 1.)
            elevation = (.85, .56*crest, crest-.48)[layer] + rng.uniform(-.22, .22)
            offset_s = rng.uniform(-.42, .42)
            offset_d = rng.uniform(-.22, .22)
            xy = layout.at(s+offset_s, d+offset_d)[0]
            yaw = tangent + rng.uniform(-.79, .79) + (1.03 if j == 7 else 0.)
            _spray(cards, 'm10_ref_forest_sprig', np.r_[xy, root[2]+elevation], yaw,
                   rng.uniform(1.25, 2.12), h, rng.uniform(-.38, .46))
    if len(shrubs) != 38:
        raise ValueError(f'M11 生け垣の接地点が異なります {len(shrubs)}')

    # Same seven branch positions as M11, measured from the side photograph.
    # Reduce the upper contour seen beyond the stone wall on the downhill approach.
    lobes = [(89., -6.7, 324.32, 1.55), (90.55, -5.95, 323.88, 1.65),
             (91.45, -5.92, 322.83, 1.39), (90.85, -5.94, 321.49, 1.46),
             (89.62, -5.98, 322.63, 1.29), (88., -6.25, 322.98, 1.18),
             (89.6, -7.25, 324.77, 1.20)]
    sprig = 'm10_ref_forest_sprig'
    twig = 'm07_plaza_tree_twig'
    for s, d, z, radius in lobes:
        center = np.r_[layout.at(s, d)[0], z]
        phase = rng.uniform(0., 2*np.pi)
        # One inner cluster and six staggered clusters of fine leaves at the branch ends.
        for j in range(7):
            a = phase + j*2.399963
            r = 0. if j == 0 else radius*([.54, .57, .61][j % 3])
            at = center + [r*np.cos(a), r*np.sin(a), radius*(j-3)*.12]
            for k in range(3):
                yaw = a + k*np.pi/3 + rng.uniform(-.18, .18)
                _spray(cards, twig if k == 2 and j % 2 else sprig,
                       at+rng.uniform(-.10, .10, 3), yaw, rng.uniform(1.45, 2.13),
                       rng.uniform(1.37, 1.90), rng.uniform(-.50, .52))

    # M11 packs this corner and the distant riverbank into the same KN5 nodes.
    # Select triangles by the planting that owns their vertices, retaining the rest byte-for-byte.
    def edit(flat):
        edits, removed = {}, {}
        for name, width, groups in (
            ('m11_central_broadleaf_crowns', 3, 308),
            ('m11_central_broadleaf_twigs', 4, 56),
            ('m11_central_hedges', 32, None),
        ):
            for suffix in ('', '_back'):
                key = name + suffix
                if key not in flat.nodes:
                    continue
                node = flat.nodes[key]
                v, f = node.mesh(flat.data)
                if groups is None:
                    # Eight leaf quads belong to each of the existing multi-stem shrubs.
                    xyz = kn5_patch.world_vertices(v).reshape(-1, 32, 3)
                    xy = (xyz[:, 0::4, :2] + xyz[:, 1::4, :2]).mean(axis=1)*.5
                    root_distance = np.linalg.norm(xy[:, None]-np.array(shrubs)[None, :, :2], axis=2)
                    hit = root_distance.min(axis=1) < .24
                    if hit.sum() != len(shrubs):
                        raise ValueError('生け垣の枝と接地点が一致しません')
                    keep = ~hit[f[:, 0]//width]
                else:
                    keep = (f[:, 0]//width) >= groups
                edits[key] = kn5_patch.indices_payload(flat, node, f[keep])
                removed[key] = int((~keep).sum())
        body = flat.nodes['m11_central_hedge_body']
        edits[body.name] = b''
        removed[body.name] = body.index_count//3
        # Keep the two trunks in their photographed positions. Lower only the taller
        # stock tree, whose top previously hid the sky well above the downhill crown.
        key = 'm11_central_broadleaf_0'
        root = roots[key]
        for name in (key, key+'_back'):
            node = flat.nodes[name]
            v, f = node.mesh(flat.data)
            moved = v.copy()
            world = kn5_patch.world_vertices(v)
            moved[:, :3] = (root + (world-root)*(6.25/8.1)) @ kn5.C.T
            edits[name] = kn5_patch.indices_payload(flat, node, f, moved)
        return edits, removed

    removed = update_file(track / MODEL, edit)
    for material, leaves in cards.items():
        xyz = np.array(leaves).reshape(-1, 3)
        faces = np.arange(len(xyz)).reshape(-1, 4)
        manifest.add_mesh(group, 'm12_north_corner_'+material, xyz, faces,
                          np.tile(UV, (len(leaves), 1)), material, cast_shadows=False)

    return {'contacts': [], 'hedge_shrubs': len(shrubs), 'crown_lobes': len(lobes),
            'hedge_quads': len(shrubs)*8, 'crown_quads': 7*7*3,
            'tall_tree_height_before_after_m': [8.1, 6.25], 'removed_triangles': removed,
            'added_triangles_double_sided': sum(len(leaves)*4 for leaves in cards.values())}
