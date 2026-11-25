"""Move the M02 mirror and trim only the wall faces struck by the reviewed gates."""
import struct

import numpy as np
import shapely
from shapely.geometry import Point

from . import kn5, kn5_patch
from .kominoge_t04_intersections import intersects
from .kominoge_t04_placement import footprints
from .kominoge_surround import _indices_edit


def mirror_edits(flat, layout, ground, height, phone):
    key = "mirror_bridge_west"
    center = layout.features[key][0]
    nodes = [n for n in flat.nodes.values()
             if "m02_post_" + key in n.name or n.name.startswith(("hk_m02_signs_m02_sign_mirror", "hk_m02_signs_m02_sign_metal"))]
    subsets = []
    for node in nodes:
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        selected = np.linalg.norm(xyz[:, :2] - center, axis=1) < .80
        faces = selected[f].all(1)
        if not faces.any():
            continue
        if np.any(selected[f].any(1) & ~faces):
            raise ValueError(f"{node.name}: ミラーの面を切り離せません")
        used = np.unique(f[faces])
        subsets.append((node, v, f, used, xyz[f[faces]]))
    triangles = np.concatenate([row[-1] for row in subsets])
    obstruction = phone.triangles
    if not intersects(triangles, obstruction):
        return {}, {"mirror": key, "moved_m": [0., 0., 0.], "intersects_phone": False}
    station, lateral = layout.coordinates(center)
    _, west = layout.road.frame(station + layout.s0)
    along = np.array([west[0, 1], -west[0, 0]])
    reference = ground.z(center[None])[0]
    for distance in np.arange(.05, 2.51, .05):
        for direction in (along, -along, west[0] * np.sign(lateral[0])):
            xy = center + distance * direction
            dz = height(xy[None])[0] - reference
            delta = np.r_[xy - center, dz]
            if not np.isfinite(delta).all():
                continue
            moved = triangles + delta
            if (not layout.scope.covers(Point(*xy).buffer(.81))
                    or not np.isfinite(moved).all()
                    or intersects(moved, obstruction)
                    or footprints(moved).intersects(ground.asphalt.buffer(.02))):
                continue
            edits = {}
            for node, v, f, used, _ in subsets:
                shifted = v.copy()
                shifted[used, :3] += delta @ kn5.C.T
                payload = kn5_patch.indices_payload(flat, node, f, shifted)
                at = shifted[:, :3]
                c = (at.min(0) + at.max(0)) / 2
                rad = np.linalg.norm(at - c, axis=1).max()
                edits[node.name] = payload[:-17] + struct.pack("<4f", *c, rad * 1.0001 + .0001) + payload[-1:]
            return edits, {"mirror": key, "moved_m": delta.tolist(), "intersects_phone": False,
                           "parts": sorted(edits), "reason": "公衆電話ボックスの屋根との干渉を解消"}
    return {}, {"mirror": key, "moved_m": [0., 0., 0.], "intersects_phone": True}


def west_wall(flat, placements):
    candidates = [placements[key].triangles for key in
                  ("m03_g_west_gravel", "m03_g_west_pier_lower", "m03_g_west_pier_upper")]
    edits, audit = {}, {}
    for node in flat.nodes.values():
        if node.name not in {"1WALL_m02_west_south", "1WALL_m02_west_south_back",
                             "hk_m02_coping_west_south_m02_capping"}:
            continue
        v, f = node.mesh(flat.data)
        tri = kn5_patch.world_vertices(v)[f]
        removed = np.array([any(intersects(t[None], solid) for solid in candidates) for t in tri])
        if removed.any():
            edits[node.name], stats = _indices_edit(flat, node, f, ~removed)
            audit[node.name] = {"removed": int(removed.sum()), **stats}
    return edits, audit
