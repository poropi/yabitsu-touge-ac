"""Fit one continuous pavement to the gutter, rigid facilities and parking bays."""
import numpy as np
import shapely
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from shapely.geometry import MultiPoint, Point

from . import geo
from .kominoge_split import pieces
from .kominoge_t04_placement import Height
from .minoge_m04_placement import Placement
from .minoge_m05_ground import bus_position


class PavementFit:
    """Smooth Gaussian basis plus a plane; constraints act on the exported triangles."""

    def __init__(self, area, origin):
        self.origin = origin
        lo, hi = np.asarray(area.bounds).reshape(2, 2) - origin
        gx, gy = np.meshgrid(*(np.arange(a - 2, b + 3, 3.0) for a, b in zip(lo, hi)))
        grid = np.c_[gx.ravel(), gy.ravel()]
        self.centers = grid[shapely.contains_xy(area.buffer(2.5), *(grid + origin).T)]

    def basis(self, xy):
        local = np.atleast_2d(xy) - self.origin
        return np.c_[np.ones(len(local)), local, np.exp(-cdist(local, self.centers, 'sqeuclidean') / 24.5)]

    def __call__(self, xy):
        return self.datum + self.basis(xy) @ self.coefficients


def prepare_yard(ground, by_id, layout_data, calibration, pits):
    layout = ground.layout
    baseline = ground.z
    origin = layout_data['origin']
    src = np.r_[geo.to_local(origin['lat'], origin['lon']), origin['reference_profile_elevation_m']]
    facilities, feet = [], {}
    for row in layout_data['objects']:
        key = row['id']
        if not key.startswith('terminal_'):
            continue
        root = np.asarray(row['root_enu_m'])
        part = Placement(key, row, by_id[key], root + src, root, np.eye(3), src.copy())
        if not ground.yard.covers(Point(part.anchor[:2])):
            continue
        if row.get('collision'):
            facilities.append(MultiPoint(part.xyz[:, :2]).convex_hull)
        feet[key] = part.sites()

    bus = by_id['kanachu_bus']
    wheels = np.array([np.concatenate([v[:, :3] for p, v, _ in bus if p['object'] == name]).mean(0)
                       for name in sorted({p['object'] for p, _, _ in bus if p['object'].startswith('Bus_wheel_')})])
    pos, real, _ = bus_position(layout, ground, np.concatenate([v[:, :2] for _, v, _ in bus]), wheels,
                                layout_data, calibration, facilities, pits)
    layout.features['bus_candidate'] = np.array([pos])
    # The rear feet of the two blue bins are just beyond the M02 outline.
    # terminal_middle.png shows the same asphalt continuing under both bins.
    # Carry its margin to the back edge, preserving the adjacent protected lots.
    bins = MultiPoint(feet['terminal_bins'][:, :2]).convex_hull.buffer(.12)
    ground.yard = ground.yard.union(bins.difference(ground.pavement))
    surface = PavementFit(ground.yard, src[:2])
    surface.datum = src[2]
    # Work on the same single-precision XY coordinates used in the KN5, including clipped margins.
    raw = pieces('1ROAD_m06_yard', ground.yard.simplify(.0008), lambda x, y: np.zeros_like(x), 0., 'm05_yard',
                 cell=.85, uv_scale=3.2)
    triangles = np.concatenate([v[f, :2] for _, v, f, *_ in raw]).astype('f').astype(float)
    xy, inverse = np.unique(triangles.reshape(-1, 2), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    vertex_basis = surface.basis(xy)
    plane = triangles[:, 1:] - triangles[:, :1]
    gradients = np.linalg.solve(plane, vertex_basis[faces[:, 1:]] - vertex_basis[faces[:, :1]])
    tree = shapely.STRtree(shapely.polygons(triangles))

    def interpolate(coords):
        coords = np.atleast_2d(coords)
        result = surface.basis(coords)
        i, j = tree.query(shapely.points(coords), predicate='intersects')
        w = np.linalg.solve(plane[j].transpose(0, 2, 1), (coords[i] - triangles[j, 0])[:, :, None])[:, :, 0]
        result[i] = vertex_basis[faces[j, 0]] + np.einsum('ij,ijk->ik', w, vertex_basis[faces[j, 1:]] - vertex_basis[faces[j, :1]])
        return result

    equations, targets, limits, upper = [], [], [], []

    def fit(matrix, target, weight):
        equations.extend(np.atleast_2d(matrix) * weight)
        targets.extend(np.broadcast_to(target, len(np.atleast_2d(matrix))) * weight)

    def constrain(matrix, target, tolerance):
        matrix = np.atleast_2d(matrix)
        target = np.broadcast_to(target, len(matrix))
        limits.extend([*matrix, *-matrix])
        upper.extend([*(target + tolerance), *(-target + tolerance)])

    stations = np.arange(65.8, 104.51, .22)
    rim = layout.width(stations, 1) + .60
    gutter = ground.verge(layout.at(stations, rim - .021))
    gutter_xy = layout.at(stations, rim + .018)
    valid = np.isfinite(gutter) & shapely.contains_xy(ground.yard, *gutter_xy.T)
    mat = interpolate(gutter_xy[valid])
    fit(mat, gutter[valid] - src[2], 5.)
    constrain(mat[::3], gutter[valid][::3] - src[2], .014)

    samples = surface.centers + src[:2]
    samples = samples[shapely.contains_xy(ground.yard, *samples.T)]
    dem = ground.dem(samples)
    valid = np.isfinite(dem)
    fit(surface.basis(samples[valid]), dem[valid] - src[2], .4)
    for key, sites in feet.items():
        # Equal residual at all feet permits a single vertical translation. Enforce
        # the range even at the blue bins where the parcel shares the paving edge.
        indices = np.unique(np.round(sites, 5), axis=0)
        mat = interpolate(indices[:, :2])
        fit(mat.mean(0), indices[:, 2].mean() - src[2], 1.)
        if len(mat) > 1:
            constrain(mat - mat.mean(0), indices[:, 2] - indices[:, 2].mean(), .051)
    for pit in pits:
        mat = interpolate(shapely.get_coordinates(pit.exterior)[:-1])
        for index in range(3):
            constrain(mat[index + 1:] - mat[index], 0., .339)
    heading = np.radians(layout.spec['bus_heading_deg'])
    forward = np.array([np.sin(heading), np.cos(heading)])
    across = np.array([forward[1], -forward[0]])
    wheel_xy = pos + wheels[:, :1] * across + wheels[:, 1:2] * forward
    mat = interpolate(wheel_xy)
    constrain(mat[1:] - mat[0], (wheel_xy[1:] - wheel_xy[0]) @ forward * .030, .00015)

    size = vertex_basis.shape[1]
    fit(np.eye(size)[3:], 0., .32)
    a, b = np.array(equations), np.array(targets)
    h, rhs = a.T @ a, a.T @ b
    candidate = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(30):
        matrix, bounds = np.asarray(limits), np.asarray(upper)
        result = minimize(lambda x: (.5 * x @ h @ x - rhs @ x, h @ x - rhs), candidate, jac=True,
                          constraints=[dict(type='ineq', fun=lambda x: bounds - matrix @ x, jac=lambda x: -matrix)],
                          method='SLSQP', options={'maxiter': 180, 'ftol': 2e-9})
        candidate = result.x
        if (matrix @ candidate - bounds).max() > .0001:
            raise ValueError(f'広場の高さ制約を満たせません: {result.message} / {(matrix @ candidate - bounds).max():.5f}')
        slope = gradients @ candidate
        norm = np.linalg.norm(slope, axis=1)
        if norm.max() < .096:
            break
        # Add supporting planes to the circular gradient constraint at the
        # steepest triangles, keeping the dense quadratic problem small.
        ids = np.flatnonzero(norm >= .0955)
        ids = ids[np.argsort(norm[ids])[-35:]]
        limits.extend(np.einsum('ij,ijk->ik', slope[ids] / norm[ids, None], gradients[ids]))
        upper.extend(np.full(len(ids), .095))
    else:
        raise ValueError('全舗装三角形の勾配上限に収束しません')
    surface.coefficients = candidate
    # Quantization can affect narrow gutter-edge faces. Choose a common
    # sub-ULP offset before conversion so all shared heights round consistently.
    elevations = surface(xy)
    best = (float('inf'), 0.)
    for offset in np.linspace(0., np.spacing(np.float32(src[2])), 65):
        rounded = (elevations + offset).astype('f').astype(float)[faces]
        grade = np.linalg.solve(plane, (rounded[:, 1:] - rounded[:, :1])[:, :, None])[:, :, 0]
        best = min(best, (float(np.linalg.norm(grade, axis=1).max()), offset))
    if best[0] > .10:
        raise ValueError(f'KN5座標の舗装三角形が10%を超えました: {best[0]:.5f}')
    surface.datum += best[1]
    rows = []
    for name, v, f, uv, material, visible in raw:
        v = v.astype('f').astype(float)
        v[:, 2] = surface(v[:, :2]).astype('f')
        rows.append((name, v, f, uv, material, visible))
    floor = Height(np.concatenate([v[f] for _, v, f, *_ in rows]))
    ground.yard_z, ground.yard_mesh, ground.before_m05 = surface, floor, baseline

    def height(coords):
        coords = np.atleast_2d(coords)
        z = floor(coords)
        return np.where(np.isfinite(z), z, baseline(coords))

    ground.z = height
    report = {'model_reference_xy_m': real.tolist(), 'bus_xy_m': pos.tolist(),
              'bus_lat_lon': [float(v) for v in geo.from_local(*pos)], 'bus_shift_m': float(np.linalg.norm(pos - real)),
              'reference_feet': [{'id': key, 'xy_m': sites[:, :2].mean(0).tolist(), 'm01_m': float(sites[:, 2].mean()),
                                  'dem_m': float(ground.dem(sites[:, :2].mean(0)[None])[0]),
                                  'new_m': float(surface(sites[:, :2].mean(0))[0])} for key, sites in feet.items()]}
    return rows, report
