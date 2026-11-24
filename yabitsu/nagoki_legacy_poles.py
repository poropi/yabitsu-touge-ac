"""Match and patch the saved S3 dress utility poles and their attached wires."""

import numpy as np
import shapely

from . import dress_parts, kn5, kn5_patch

DRESS = "yabitsu_s3_dress.kn5"
NEAR_M = 2.0
COORD_TOL_M = .002
POLE_PREFIX = "dress_poles_"


def _matches(mesh, flat, node, *, reverse=False):
    xyz, quads, _ = mesh
    vertices, faces = node.mesh(flat.data)
    expected = kn5._triangles(quads)
    if reverse:
        expected = expected[:, ::-1]
    if (len(vertices) != len(xyz) or not np.array_equal(faces, expected)
            or not np.allclose(kn5_patch.world_vertices(vertices), xyz, rtol=0, atol=COORD_TOL_M)):
        raise ValueError(f"旧電柱・架線の頂点または面を照合できません: {node.name}")
    return faces


def changes(flat, pole_centers, scope):
    """Remove a close pole and attached complete spans only within the integration scope."""
    edits = {}
    report = {"kn5": DRESS, "near_m": NEAR_M, "removed_poles": [], "removed_spans": []}
    if not pole_centers or scope.is_empty:
        return edits, report

    ids = list(pole_centers)
    new = np.asarray([pole_centers[id_] for id_ in ids], dtype=float)
    pole_size = len(dress_parts.pole_mesh([(0., 0., 0.)])[0])
    wire_size = len(dress_parts.wire_mesh([(0., 0., 0.), (20., 0., 0.)], n_wires=1)[0])
    for name, node in flat.nodes.items():
        if not name.startswith(POLE_PREFIX):
            continue
        vertices, _ = node.mesh(flat.data)
        if len(vertices) % pole_size:
            raise ValueError(f"旧電柱の頂点数を照合できません: {name}")
        parts = kn5_patch.world_vertices(vertices).reshape(-1, pole_size, 3)
        # The first ring is octagonal with a duplicated UV seam. Its AABB gives
        # the centre, and the mesh starts 0.5 m below the original ground.
        base = parts[:, :9]
        poles = (base.min(1) + base.max(1)) * .5
        poles[:, 2] += .5
        distance = np.linalg.norm(poles[:, None, :2] - new[None], axis=2)
        nearest = distance.argmin(1)
        near = distance[np.arange(len(poles)), nearest] <= NEAR_M
        remove = near & shapely.covers(scope, shapely.convex_hull(shapely.multipoints(parts[..., :2])))
        if not remove.any():
            continue
        faces = _matches(dress_parts.pole_mesh(poles), flat, node)
        edits[name] = kn5_patch.indices_payload(flat, node, faces[~remove[faces[:, 0] // pole_size]])
        for index in np.flatnonzero(remove):
            j = nearest[index]
            report["removed_poles"].append({
                "node": name, "xy": poles[index, :2].tolist(), "new_pole": ids[j],
                "distance_m": float(distance[index, j]),
            })

        wire_name = "dress_wires_" + name.removeprefix(POLE_PREFIX)
        wire = flat.nodes.get(wire_name)
        if wire is None:
            continue
        lengths = np.linalg.norm(np.diff(poles[:, :2], axis=0), axis=1)
        starts = np.flatnonzero((lengths >= 1) & (lengths <= 80))
        divisor = len(starts) * wire_size
        if not divisor or wire.vertex_count % divisor:
            raise ValueError(f"旧架線の区間数を照合できません: {wire_name}")
        per_span = wire.vertex_count // divisor
        span_size = per_span * wire_size
        mesh = dress_parts.wire_mesh(poles, n_wires=per_span)
        faces = _matches(mesh, flat, wire)
        span_xy = mesh[0][:, :2].reshape(-1, span_size, 2)
        # Test the actual float32 KN5 projection so nothing just outside its
        # boundary is inadvertently deleted by reconstructing the geometry.
        v, _ = wire.mesh(flat.data)
        span_xy = kn5_patch.world_vertices(v)[:, :2].reshape(span_xy.shape)
        spans = shapely.convex_hull(shapely.multipoints(span_xy))
        drop = (remove[starts] | remove[starts + 1]) & shapely.covers(scope, spans)
        if not drop.any():
            continue
        keep = ~drop[faces[:, 0] // span_size]
        edits[wire_name] = kn5_patch.indices_payload(flat, wire, faces[keep])
        back_name = wire_name + "_back"
        if back_name in flat.nodes:
            back = flat.nodes[back_name]
            reverse = _matches(mesh, flat, back, reverse=True)
            edits[back_name] = kn5_patch.indices_payload(flat, back, reverse[keep])
        for i in starts[drop]:
            report["removed_spans"].append({
                "node": wire_name, "ends_xy": poles[i:i+2, :2].tolist(), "wires": per_span,
            })
    return edits, report
