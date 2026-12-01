"""Close exposed soil edges at the Kominoge exit without moving road or collision faces."""
import numpy as np
import shapely

from . import kn5
from .kominoge_exit import mesh, payload


def wall_end(flat):
    wall, _ = mesh(flat, "1WALL_kominoge_west")
    name = "G03_surf_kominoge_t02_10_ground_16_35_00"
    soil, faces = mesh(flat, name)
    # The road-side foot and the coping are the final pair in the wall strip.
    stone = wall[-2:, :3].astype(float)
    xz = stone[:, [0, 2]]
    points = soil[faces]
    matches = [(points[:, :, [0, 2]] == p).all(axis=2) for p in xz]
    edges = np.flatnonzero(matches[0].any(axis=1) & matches[1].any(axis=1))
    if len(edges) != 1:
        raise ValueError("石積み北端に接する土の仕上げ面を特定できません")
    edge = int(edges[0])
    tile = points[edge].astype(float)
    top = np.stack([tile[mask[edge]][0] for mask in matches])
    rise = top[:, 1] - stone[:, 1]
    if not rise[0] > 0 > rise[1]:
        raise ValueError("石積み北端と土の上下関係が基準と異なります")
    # At the coping the stone protrudes by a fraction of a millimetre. Split the
    # two crossing edge profiles there so that neither triangle folds over.
    fraction = rise[0] / (rise[0] - rise[1])
    cross = stone[0] + fraction * (stone[1] - stone[0])
    vertices = np.array([stone[0], top[0, :3], cross, stone[1], top[1, :3]])
    triangles = np.array([[0, 1, 2], [2, 3, 4]], dtype=int)
    # Unfold the soil face along its rim for UVs, continuing the adjacent patch.
    horizontal = xz[1] - xz[0]
    inward = np.array([horizontal[1], -horizontal[0]]) / np.linalg.norm(horizontal)
    uv_positions = vertices[:, [0, 2]].copy()
    uv_positions[[0,3]] += rise[:, None] * inward
    uv_basis = np.linalg.solve((tile[1:, [0, 2]] - tile[0, [0, 2]]),
                               tile[1:, 6:8] - tile[0, 6:8])
    uv = (uv_positions - tile[0, [0, 2]]) @ uv_basis + tile[0, 6:8]
    records = []
    for face in np.vstack([triangles, triangles[:, ::-1]]):
        xyz = vertices[face]
        normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
        normal = np.broadcast_to(normal / np.linalg.norm(normal), (3, 3)).copy()
        tangent = kn5._tangents(xyz, uv[face], normal, np.array([[0, 1, 2]]))
        records.append(np.c_[xyz, normal, uv[face], tangent])
    added = np.concatenate(records)
    new_faces = np.vstack([faces, len(soil) + np.arange(len(added)).reshape(-1, 3)])
    return {name: payload(flat, name, np.vstack([soil, added]), new_faces)}


SOIL = "G03_surf_kominoge_t02_09_ground_16_36_00"
CONCRETE = "G04_kominoge_t02_concrete_16_36_00"
GROUND_LAYERS = (
    "1ROAD_kominoge_00", "1ROAD_kominoge_green_00", "t02b_wood_floor_00",
    "G03_surf_kominoge_t02_07_ground_16_36_00", SOIL, CONCRETE,
    "G04_kominoge_t02_G03_01_ground_16_36_00",
)


def parcel_surfaces(flat, window):
    west, north, east, south = window.bounds
    shapes, surfaces = {}, {}
    for name in GROUND_LAYERS:
        v, f = mesh(flat, name)
        tris = v[f].astype(float)
        keep = ((tris[:, :, 0].min(1) <= east) & (tris[:, :, 0].max(1) >= west) &
                (tris[:, :, 2].min(1) <= south) & (tris[:, :, 2].max(1) >= north))
        tris = tris[keep]
        projected = shapely.polygons(tris[:, :, [0, 2]])
        live = shapely.area(projected) > 1.e-9
        surfaces[name] = tris[live]
        shapes[name] = shapely.union_all(projected[live]).intersection(window)
    return shapes, surfaces


def edge_attributes(tris, xz, fields):
    projected = tris[:, :, [0, 2]]
    tree = shapely.STRtree(shapely.polygons(projected))
    ids = tree.nearest(shapely.points(xz))
    xy = projected[ids]
    weights = np.linalg.solve((xy[:, 1:] - xy[:, :1]).transpose(0, 2, 1),
                              (xz - xy[:, 0])[:, :, None])[:, :, 0]
    weights = np.c_[1 - weights.sum(1), weights]
    return np.einsum("ij,ijk->ik", weights, tris[ids][:, :, fields])


def parcel_margin(flat, native):
    # Inspect the full parcel frontage. Only fill bounded gaps touching its concrete
    # boundary which were covered on the original course.
    window = shapely.box(1047.5, 2241., 1052., 2257.)
    previous, _ = parcel_surfaces(native, window)
    current, surfaces = parcel_surfaces(flat, window)
    original = shapely.union_all(list(previous.values()))
    open_area = window.difference(shapely.union_all(list(current.values())))
    gaps = [p for p in shapely.get_parts(open_area)
            if p.geom_type == "Polygon" and not p.touches(window.boundary)
            and p.boundary.intersection(current[CONCRETE].boundary).length > .001
            and p.intersection(original).area > .99 * p.area]
    if len(gaps) != 2:
        raise ValueError("宅地の土間に接する2か所の地表の隙間を特定できません")

    triangles = np.concatenate([shapely.get_coordinates(shapely.constrained_delaunay_triangles(p))
                                .reshape(-1, 4, 2)[:, :3] for p in gaps])
    xz, inverse = np.unique(triangles.reshape(-1, 2), axis=0, return_inverse=True)
    ix = inverse.reshape(-1, 3)
    # Read the exact elevation from the face that touches each new rim vertex.
    height = edge_attributes(np.concatenate(list(surfaces.values())), xz, [1])[:, 0]
    uv = edge_attributes(surfaces[SOIL], xz, [6, 7])
    # Intersections of existing float32 edges do not always have float32
    # coordinates. Round only these new corners outwards so a snapped
    # corner cannot leave an open wedge between two otherwise touching faces.
    stored = xz.astype('<f4').astype(float)
    for idx in np.flatnonzero((stored != xz).any(1)):
        incident = ix[(ix == idx).any(1)]
        original_fan = shapely.union_all(shapely.polygons(xz[incident]))
        step = np.spacing(stored[idx].astype('<f4')).astype(float)
        candidates = []
        for shift_x in (-1, 0, 1):
            for shift_z in (-1, 0, 1):
                corner = stored[idx] + step * [shift_x, shift_z]
                fan = stored[incident].copy()
                fan[incident == idx] = corner
                area = shapely.union_all(shapely.polygons(fan))
                candidates.append((original_fan.difference(area).area,
                                   area.difference(original_fan).area, tuple(corner)))
        stored[idx] = min(candidates)[2]
    pos = np.c_[stored[:, 0], height, stored[:, 1]].astype('<f4')
    normals = np.cross(pos[ix[:, 1]]-pos[ix[:, 0]], pos[ix[:, 2]]-pos[ix[:, 0]])
    ix = ix[normals[:, 1] != 0].copy()
    down = normals[normals[:, 1] != 0, 1] < 0
    ix[down] = ix[down, ::-1]
    normals = kn5.vertex_normals({}, pos.astype(float), ix)
    records = np.c_[pos, normals, uv, kn5._tangents(pos, uv, normals, ix)]
    v, faces = mesh(flat, SOIL)
    return {SOIL: payload(flat, SOIL, np.vstack([v, records]), np.vstack([faces, ix + len(v)]))}


def restore_exit_ground(flat, native):
    return wall_end(flat) | parcel_margin(flat, native)
