"""Check actual triangle contact for placed scenery and roadside fixtures."""
import numpy as np
import shapely

from .kominoge_t04_placement import footprints


def edges_hit(edges, triangles):
    first = edges
    second = np.roll(edges, -1, axis=1)
    direction = second - first
    a = triangles[:, :1]
    ab = triangles[:, 1:2] - a
    ac = triangles[:, 2:3] - a
    perpendicular = np.cross(direction, ac)
    det = (ab * perpendicular).sum(2)
    possible = np.abs(det) > 1e-10
    inverse = np.divide(1., det, out=np.zeros_like(det), where=possible)
    offset = first - a
    u = (offset * perpendicular).sum(2) * inverse
    tangent = np.cross(offset, ab)
    v = (direction * tangent).sum(2) * inverse
    t = (ac * tangent).sum(2) * inverse
    eps = 1e-6
    return possible & (u >= -eps) & (v >= -eps) & (u+v <= 1+eps) & (t >= -eps) & (t <= 1+eps)


def intersects(a, b):
    """Test edges against faces after filtering pairs by their bounding boxes."""
    if not len(a) or not len(b):
        return False
    a0, a1 = a.min(1), a.max(1)
    b0, b1 = b.min(1), b.max(1)
    shape = shapely.box(b0[:, 0]-.000001, b0[:, 1]-.000001, b1[:, 0]+.000001, b1[:, 1]+.000001)
    tree = shapely.STRtree(shape)
    i, j = tree.query(shapely.box(a0[:, 0], a0[:, 1], a1[:, 0], a1[:, 1]))
    z = (a0[i, 2] <= b1[j, 2]+1e-6) & (b0[j, 2] <= a1[i, 2]+1e-6)
    aa, bb = a[i[z]], b[j[z]]
    return bool(edges_hit(aa, bb).any() or edges_hit(bb, aa).any())


def nearby_objects(triangles, obstructions):
    footprint = footprints(triangles)
    z0, z1 = triangles[:, :, 2].min(), triangles[:, :, 2].max()
    return sorted((shape.distance(footprint), name, other) for name, (shape, other) in obstructions.items()
                  if other[:, :, 2].max() >= z0 and other[:, :, 2].min() <= z1)
