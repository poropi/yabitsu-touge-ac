"""Planar overlays for the Nagoki replacement surfaces."""
import numpy as np
import shapely
from shapely.geometry import Polygon

from .valley_fit import Surfaces

# Ignore only GEOS slivers smaller than a square millimetre divided by 100.
AREA_EPS = 1e-8
PLANAR_TOL_M = .002


def plane(tri, xy):
    origin = tri[0, :3]
    normal = np.cross(tri[1, :3] - origin, tri[2, :3] - origin)
    return origin[2] - (xy - origin[:2]) @ normal[:2] / normal[2]


def above(poly, first, second, gap=0.):
    """Intersect a polygon with the half-plane where first exceeds second by gap."""
    coords = shapely.get_coordinates(poly)
    heights = plane(first, coords) - plane(second, coords) - gap
    if heights.min() >= 0:
        return poly
    if heights.max() <= 0:
        return Polygon()
    x0, y0, x1, y1 = poly.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    delta = plane(first, corners) - plane(second, corners) - gap
    ring = []
    for a, b, za, zb in zip(corners, np.roll(corners, -1, axis=0), delta, np.roll(delta, -1)):
        if za >= 0:
            ring.append(a)
        if (za > 0 > zb) or (zb > 0 > za):
            ring.append(a + (b - a) * (za / (za - zb)))
    return poly.intersection(Polygon(ring)) if len(ring) >= 3 else Polygon()


class SurfaceStack:
    """Top paved support, with exposed ground as a fallback."""

    def __init__(self, paved, exposed=None):
        self.paved = paved
        self.exposed = exposed

    def height(self, xy):
        height = self.paved.height(xy)
        missing = ~np.isfinite(height)
        if missing.any() and self.exposed is not None:
            height[missing] = self.exposed.height(xy[missing])
        return height

    def cells(self, triangle):
        """Yield disjoint XY regions with one linear supporting triangle each."""
        return self.coverage(Polygon(triangle[:, :2]))

    def coverage(self, region):
        if region.area <= AREA_EPS:
            return
        for surface in (self.paved, self.exposed):
            if surface is None or region.area <= AREA_EPS:
                break
            ids = surface.tree.query(region, predicate="intersects")
            if not len(ids):
                continue
            polygons = shapely.intersection(surface.tree.geometries[ids], region)
            keep = shapely.area(polygons) > AREA_EPS
            ids, polygons = ids[keep], polygons[keep]
            if not len(ids):
                continue
            tree = shapely.STRtree(polygons)
            for i, (polygon, index) in enumerate(zip(polygons, ids)):
                reference = surface.tri[index]
                cell = polygon
                for j in tree.query(polygon, predicate="intersects"):
                    if j == i:
                        continue
                    shared = cell.intersection(polygons[j])
                    if shared.area <= AREA_EPS:
                        continue
                    # Break ties deterministically where layers are coplanar.
                    blocked = above(shared, surface.tri[ids[j]], reference, (1 if j > i else -1) * 1e-8)
                    cell = cell.difference(blocked)
                    if cell.area <= AREA_EPS:
                        break
                if cell.area > AREA_EPS:
                    yield cell, reference
            if self.exposed is not None:
                region = region.difference(shapely.union_all(polygons))


def surface(triangles):
    return Surfaces(np.concatenate(triangles) if triangles else np.empty((0, 3, 3)))


def place_floor(triangles, support, lift):
    """Dissolve source tessellation when a floor has continuous planar UVs."""
    if len(triangles) >= 20:
        corners = triangles.reshape(-1, 5)
        origin = corners[0, :2]
        coords = np.c_[corners[:, :2] - origin, np.ones(len(corners))]
        mapping = np.linalg.lstsq(coords, corners[:, 3:], rcond=None)[0]
        # At 1024 px a 0.0005 UV difference is about half a pixel.
        if abs(coords @ mapping - corners[:, 3:]).max() <= .0005:
            region = shapely.union_all(shapely.polygons(triangles[..., :2])).simplify(1e-7)
            cells = list(support.coverage(region))
            if cells and region.area - sum(cell.area for cell, _ in cells) <= 1e-6:
                result = []
                for cell, ref in cells:
                    xy = shapely.get_coordinates(shapely.constrained_delaunay_triangles(cell))
                    xyz = xy.reshape(-1, 4, 2)[:, :3]
                    if not len(xyz):
                        continue
                    a, b = (xyz[:, 1:] - xyz[:, :1]).transpose(1, 0, 2)
                    winding = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                    xyz[winding < 0] = xyz[winding < 0, ::-1]
                    xyz = xyz[np.abs(winding) > 2 * AREA_EPS]
                    uv = (xyz - origin) @ mapping[:2] + mapping[2]
                    result.append(np.dstack((xyz, plane(ref, xyz) + lift, uv)))
                if result:
                    placed = np.concatenate(result)
                    if len(placed) <= len(triangles) or len(cells) > len(triangles) / 8:
                        return placed
    return place(triangles, support, lift)


def place(triangles, support, lift, *, seam_margin=0.):
    """Preserve source triangles over planar support and cut at grade changes."""
    result = []
    for tri in triangles:
        basis = tri[1:, :2] - tri[0, :2]
        det = basis[0, 0] * basis[1, 1] - basis[0, 1] * basis[1, 0]
        if abs(det) <= 2 * AREA_EPS:
            continue
        cells = list(support.cells(tri))
        if not cells:
            raise ValueError(f"舗装・塗装の下に面がありません: {tri[:, :2].tolist()}")
        if abs(det) / 2 - sum(cell.area for cell, _ in cells) <= AREA_EPS:
            fitted = tri.copy()
            # Interpolate the actual support at the corners. Checking the
            # extrema on every cell also catches steps hidden inside the face.
            fitted[:, :2] = tri[:, :2].astype("<f4") if seam_margin else tri[:, :2]
            if seam_margin:
                rounded = list(support.cells(fitted))
            else:
                rounded = cells
            if rounded:
                ref = max(rounded, key=lambda part: part[0].area)[1]
                fitted[:, 2] = plane(ref, fitted[:, :2])
                for corner in range(3):
                    sample = shapely.Point(fitted[corner, :2])
                    heights = [plane(ref, fitted[corner, :2]) for cell, ref in rounded
                               if cell.distance(sample) < 1e-8]
                    if heights:
                        fitted[corner, 2] = max(heights)
                area = Polygon(fitted[:, :2]).area
                if area > AREA_EPS and area - sum(cell.area for cell, _ in rounded) <= AREA_EPS:
                    planar = True
                    for cell, ref in rounded:
                        xy = shapely.get_coordinates(cell)
                        if np.max(np.abs(plane(fitted, xy) - plane(ref, xy))) > PLANAR_TOL_M:
                            planar = False
                            break
                    if planar:
                        fitted[:, 2] += lift
                        fitted[:, :2] = tri[:, :2]
                        result.append(fitted[None])
                        continue
        inverse = np.linalg.inv(basis)
        for cell, ref in cells:
            if seam_margin:
                # A KN5 vertex around Y=-5400 can move up to 0.25 mm in float32.
                # Leave that margin at the clipping seams of thin markings.
                cell = cell.buffer(-seam_margin, join_style="mitre")
            for polygon in shapely.get_parts(cell):
                if polygon.geom_type != "Polygon":
                    continue
                xy = shapely.get_coordinates(shapely.constrained_delaunay_triangles(polygon)).reshape(-1, 4, 2)[:, :3]
                if not len(xy):
                    continue
                if seam_margin:
                    xy = xy.astype("<f4").astype(float)
                attrs = tri[0] + ((xy - tri[0, :2]) @ inverse) @ (tri[1:] - tri[0])
                attrs[..., :2] = xy
                attrs[..., 2] = plane(ref, xy) + lift
                a, b = (xy[:, 1:] - xy[:, :1]).transpose(1, 0, 2)
                winding = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                attrs[winding * det < 0] = attrs[winding * det < 0, ::-1]
                result.append(attrs[np.abs(winding) > 2 * AREA_EPS])
    return np.concatenate(result) if result else triangles[:0]


def paint_clearance(triangles, support):
    """A linear height difference reaches its extrema on the intersection vertices."""
    low, high, unsupported, checked = np.inf, -np.inf, 0., 0
    for tri in triangles:
        area = Polygon(tri[:, :2]).area
        if area <= AREA_EPS:
            continue
        covered = 0.
        for cell, ref in support.cells(tri):
            xy = shapely.get_coordinates(cell)
            delta = plane(tri, xy) - plane(ref, xy)
            low, high = min(low, delta.min()), max(high, delta.max())
            covered += cell.area
            checked += len(xy)
        unsupported += max(0., area - covered)
    return {"vertices": checked, "min_m": float(low), "max_m": float(high), "unsupported_m2": unsupported}
