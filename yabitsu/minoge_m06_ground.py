"""One irregular terrain mesh joining photo-surveyed plots and retaining walls."""

import numpy as np
import shapely
from scipy.spatial import cKDTree
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import factorized
from shapely.geometry import MultiPoint, Polygon

from . import config, geo
from .minoge_m06_gardens import garden_finishes, retained_north_verge
from .minoge_m06_walls import WALL_SUPPORTED, breaklines, photo_walls
from .kominoge_split import pieces
from .kominoge_t04_placement import Height
from .minoge_m04_placement import STATUE


def polygon_parts(shape):
    return [
        p
        for p in shapely.get_parts(shape)
        if p.geom_type == "Polygon" and p.area > 0.00001
    ]


def outline(shape, step):
    return shapely.get_coordinates(shape.boundary.segmentize(step))


def plane_on_mesh(points, ground, access):
    z = ground.z(points)
    z = np.where(np.isfinite(z), z, ground.dem(points))
    for area, height in access.values():
        inside = shapely.covers(area, shapely.points(points))
        if inside.any():
            value = height(points[inside])
            z[inside] = np.where(np.isfinite(value), value, z[inside])
    return z


def constrained_tin(points, levels, labels, land):
    rings = [
        np.asarray(r.coords) for r in shapely.get_parts(land.segmentize(1.15).boundary)
    ]
    nearest = cKDTree(points)
    edges = []
    for ring in rings:
        dist, idx = nearest.query(ring)
        if dist.max() > 0.001:
            raise ValueError("区画境界の標高頂点がありません")
        edges.extend(zip(idx[:-1], idx[1:]))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "parcel_mesh.npz"
        np.savez(path, points=points, edges=np.asarray(edges))
        subprocess.run(
            [
                str(config.BLENDER_EXE),
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(
                    config.PROJECT_ROOT / "blender_scripts/minoge_parcel_triangulate.py"
                ),
                "--",
                str(path),
            ],
            check=True,
        )
        with np.load(path) as result:
            xy = result["points"]
            indices = result["source"]
            faces = result["faces"]
    known = indices >= 0
    xy[known] = points[indices[known]]
    indices[~known] = nearest.query(xy[~known])[1]
    good = shapely.contains_xy(land, *xy[faces].mean(1).T)
    return xy, levels[indices], labels[indices], faces[good]


def relax_steep_banks(design, offset, area, solved, penalty):
    """Ease remaining steep banks locally without moving fixed floors or gutters.

    The first fit distributes changes smoothly. Minimize the integrated excess
    grade on its residual banks, limiting extra building movement to 12 cm.
    Each violated slope supplies a supporting plane of its gradient norm.
    """
    goal = 0.487
    n, m = len(solved), len(area)
    baseline = np.linalg.norm((design @ solved).reshape(-1, 2) + offset, axis=1)
    if not np.any(baseline > 0.50):
        return solved
    # Unknowns are height corrections, excess grades, and absolute deviation
    # from the first fit. Keep already steep faces close to their first grade.
    identity = diags(np.ones(n))
    empty = csr_matrix((n, m))
    constraints = [
        hstack((identity, empty, -identity)),
        hstack((-identity, empty, -identity)),
    ]
    limits = [solved, -solved]
    travel = np.where(penalty > 1, 0.12, 0.85)
    bounds = [
        *zip(solved - travel, solved + travel),
        *(
            (0, v)
            for v in np.maximum(
                0.0003, baseline - goal + 0.0002 + np.where(baseline < 1, 0.09, 0.004)
            )
        ),
        *((0, None) for _ in solved),
    ]
    cost = np.r_[np.zeros(n), area, np.where(penalty > 1, 1.6, 0.055)]
    result = solved
    slack = np.zeros(m)
    for _ in range(25):
        gradient = (design @ result).reshape(-1, 2) + offset
        norms = np.linalg.norm(gradient, axis=1)
        ix = np.flatnonzero(norms > goal + slack + 0.00015)
        if not len(ix):
            return result
        normal = gradient[ix] / norms[ix, None]
        derivative = design[2 * ix].multiply(normal[:, 0, None]) + design[
            2 * ix + 1
        ].multiply(normal[:, 1, None])
        residual = coo_matrix(
            (-np.ones(len(ix)), (np.arange(len(ix)), ix)), shape=(len(ix), m)
        )
        constraints.append(hstack((derivative, residual, csr_matrix((len(ix), n)))))
        limits.append(goal - np.sum(offset[ix] * normal, axis=1))
        solution = linprog(
            cost,
            A_ub=vstack(constraints, format="csr"),
            b_ub=np.concatenate(limits),
            bounds=bounds,
        )
        if not solution.success:
            return solved
        result = solution.x[:n]
        slack = solution.x[n : n + m]
    return solved


def solve_plot_levels(pts, faces, levels, labels, preferences, penalty, land):
    """Solve plot translations and the free ground vertices together.

    The two components per triangle are the gradient of its interpolating
    plane. Projecting onto a disk bounds the grade in every direction.
    Existing rock banks and incompatible fixed boundaries can be steeper;
    a finite penalty keeps that residual local instead of shifting the road.
    """
    tri = pts[faces]
    a, b = (tri[:, i] - tri[:, 0] for i in (1, 2))
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    good = (abs(det) > 0.00012) & shapely.contains_xy(land, *tri.mean(1).T)
    good &= np.any(labels[faces] >= 0, axis=1)
    f = faces[good]
    a = a[good]
    b = b[good]
    det = det[good]
    grad = (
        np.stack(
            [
                np.c_[a[:, 1] - b[:, 1], b[:, 1], -a[:, 1]],
                np.c_[b[:, 0] - a[:, 0], -b[:, 0], a[:, 0]],
            ],
            axis=1,
        )
        / det[:, None, None]
    )
    ids = np.broadcast_to(labels[f][:, None, :], grad.shape)
    rows = np.broadcast_to(np.arange(2 * len(f)).reshape(-1, 2, 1), grad.shape)
    movable = ids >= 0
    design = coo_matrix(
        (grad[movable], (rows[movable], ids[movable])), shape=(2 * len(f), len(penalty))
    ).tocsr()
    offset = np.einsum("nij,nj->ni", grad, levels[f])
    area = np.minimum(abs(det) * 0.5, 12.0)
    rho = 2.0
    weight = rho * np.repeat(area, 2)
    adjoint = design.T.multiply(weight).tocsr()
    solve = factorized((adjoint @ design + diags(penalty)).tocsc())
    dual = np.zeros_like(offset)
    target = offset.copy()
    for iteration in range(450):
        shift = solve(
            penalty * preferences + adjoint @ (target - offset - dual).ravel()
        )
        slope = (design @ shift).reshape(-1, 2) + offset
        y = slope + dual
        norm = np.linalg.norm(y, axis=1)
        # The quadratic term also smooths joins well below the grade limit.
        scale = np.minimum(
            rho / (rho + 0.32),
            (0.440 + rho / 500.0 * norm)
            / (np.maximum(norm, 1e-12) * (1 + rho / 500.0)),
        )
        target = y * scale[:, None]
        dual += slope - target
        if iteration > 30 and np.max(abs(slope - target)) < 0.00018:
            break
    shift = relax_steep_banks(design, offset, area, shift, penalty)
    corrected = levels.copy()
    mask = labels >= 0
    corrected[mask] += shift[labels[mask]]
    return corrected, shift


def parcel_grade(parts, layout, ground, access, around, by_id, names, notes):
    wall_keys = WALL_SUPPORTED.intersection(parts)
    walls, wall_region, _, wall_table = photo_walls(
        around, by_id, layout, ground, names, parts
    )
    gardens = garden_finishes(layout, ground)
    yard = ground.yard
    entries = shapely.union_all([p for p, _ in access.values()])
    reshape = {
        key: access[key][0]
        for key in ("east_fork", "east_apron", "south_gravel", "east_incline")
    }
    # Keep the actual KN5 gutter coordinates; the M02 survey footprint used a
    # millimetre grid, wider than a float32 vertex at this location.
    pavement = shapely.union_all(
        np.r_[ground.driving.tree.geometries, ground.gutters.tree.geometries]
    )
    fixed = pavement.union(yard)
    channel = ground.channel.buffer(9.1).difference(
        shapely.union_all(
            [
                p.shape.buffer(3.0)
                for p in parts.values()
                if not p.key.startswith("bridge_")
                and p.key != "kanachu_bus"
                and p.row.get("kind") != "tree"
            ]
        )
    )
    terrace = parts["east_terrace"]
    terrace_top = next(
        terrace.vertices(v)
        for p, v, _ in terrace.parts
        if p["material"].endswith(" earth")
    )
    terrace_plan = MultiPoint(terrace_top[:, :2]).convex_hull
    stair = parts["dainichi_steps"]
    stair_plan = stair.shape.convex_hull.buffer(0.006)
    at = stair.sites()
    rim = shapely.covers(ground.pavement, shapely.points(at[:, :2]))
    shift = np.median(ground.verge(at[rim, :2]) - at[rim, 2]) + 0.004
    for key in ("dainichi_steps", "dainichi_gate", "dainichi_markers"):
        parts[key].delta[2] += shift
        notes[key].append("参道の最下段を側溝に合わせて境内の段と門を同じ高さだけ調整")
    buildings = {
        key: p
        for key, p in parts.items()
        if p.row.get("source_group") == "houses" and p.bases()
    }
    bases = {
        key: shapely.union_all([q for q, _ in part.bases()])
        for key, part in buildings.items()
    }
    shared = {"m03_H25": "m03_H23", "m03_H20": "m03_H23"}
    for key, other in shared.items():
        a = buildings[key]
        b = buildings[other]
        a.delta[2] += min(z for _, z in b.bases()) - min(z for _, z in a.bases())
    beds = []
    markers = parts["dainichi_markers"]
    marker_bases = markers.bases()
    marker_shapes = shapely.union_all([poly for poly, _ in marker_bases])
    # One stone monument straddles the outer stair edging. The garden bank
    # continues beneath it; the exposed treads and edging stay clear.
    rock = Height(stair.triangles)(markers.sites()[:, :2])
    markers.delta[2] += np.nanmax(rock - markers.sites()[:, 2]) - 0.045
    stair_plan = stair_plan.difference(marker_shapes)
    wall_region = wall_region.difference(bases["m03_H21"].buffer(0.018))

    plots = []
    constraints = []
    records = []
    holding = []
    for key, part in sorted(parts.items()):
        if (
            key == "kanachu_bus"
            or key.startswith("bridge_")
            or key in STATUE | {"east_terrace", "dainichi_steps"}
            or part.row.get("kind") == "tree"
        ):
            continue
        feet = part.sites()
        xy = feet[:, :2]
        plan = MultiPoint(xy).convex_hull
        house = part.row.get("source_group") == "houses"
        if house and not plan.is_empty and "reference_footprint_en_m" in part.row:
            source = np.array(part.row["reference_footprint_en_m"])
            parcel = Polygon(source + part.delta[:2]).buffer(0).union(plan).convex_hull
        else:
            parcel = plan
        pad = parcel.buffer(1.05 if house else 0.28, join_style="mitre")
        # Keep a courtyard beyond each eave; the mesh ties surrounding gardens to the plot.
        plots.append(pad.buffer(18 if house else 7, quad_segs=5))
        records.append(
            {
                "id": key,
                "type": part.row.get("category", "施設"),
                "polygon_enu_m": np.asarray(pad.exterior.coords).round(4).tolist(),
                "source_photos": part.row.get("source_photos")
                or part.row.get("photos", []),
            }
        )
        if key in buildings:
            # Intersections with the intact outside triangles attain both
            # extrema of the affine floor over the entire bottom, not just corners.
            exterior = []
            for shape, level in part.bases():
                outside = shape.difference(layout.scope)
                if outside.is_empty:
                    continue
                for sampler in (ground.original, ground.finished, ground.verge):
                    ix = sampler.tree.query(outside, predicate="intersects")
                    coords = shapely.get_coordinates(
                        shapely.intersection(outside, sampler.tree.geometries[ix])
                    )
                    if len(coords):
                        exterior.append(np.c_[coords, np.full(len(coords), level)])
            if exterior:
                feet = np.r_[feet, np.vstack(exterior)]
                xy = feet[:, :2]
        fixed_mask = shapely.covers(fixed, shapely.points(xy)) | ~shapely.covers(
            layout.scope, shapely.points(xy)
        )
        paved = key.startswith("terminal_") and yard.distance(plan) < 0.20
        if paved:
            levels = ground.yard_z(xy)
            in_yard = shapely.covers(yard, shapely.points(xy))
            levels[in_yard] = ground.yard_mesh(xy[in_yard])
            levels = np.where(np.isfinite(levels), levels, ground.z(xy))
            if not in_yard.any() and yard.distance(plan) > 1:
                levels = plane_on_mesh(xy, ground, access)
            delta = levels - feet[:, 2]
        elif fixed_mask.any() and key not in wall_keys and key != "m03_H21":
            delta = plane_on_mesh(xy[fixed_mask], ground, access) - feet[fixed_mask, 2]
        else:
            delta = []
        delta = np.asarray(delta)
        delta = delta[np.isfinite(delta)]
        if len(delta):
            # Midpoint of the feasible interval closest to the approved survey elevation.
            low = delta.max() - 0.10
            high = delta.min() + 0.05
            shift = (
                np.clip(0, low + 0.003, high - 0.003)
                if low + 0.003 <= high - 0.003
                else (low + high) / 2
            )
            part.delta[2] += shift
            notes[key].append("変更できない舗装・範囲外地盤と底面の全点から高さを決定")
        feet = part.sites()
        if key in buildings:
            occupied = shapely.union_all(
                [q for name, q in bases.items() if name != key]
            )
            for base, level in part.bases():
                # Clip the garden margin at adjacent building footprints. Each
                # true bottom remains planar throughout its polygon.
                margin = min(0.50, base.distance(occupied) * 0.20)
                nearby = [
                    q.shape
                    for q in parts.values()
                    if q is not part
                    and q.row.get("source_group") != "houses"
                    and np.linalg.norm(q.anchor[:2] - part.anchor[:2]) < 22
                ]
                if nearby:
                    margin = min(
                        margin, base.distance(shapely.union_all(nearby)) * 0.24
                    )
                area = (
                    base.buffer(max(margin, 0.012), join_style="mitre")
                    .difference(occupied.buffer(0.006))
                    .union(base)
                )
                beds.append((key, area, level + 0.008, part.delta[2]))
            extra = np.empty((0, 3))
        elif key == "dainichi_markers":
            for area, level in part.bases():
                beds.append((key, area, level + 0.006, part.delta[2]))
            extra = np.empty((0, 3))
        elif paved:
            boundary = outline(pad, 0.65)
            extra = np.c_[boundary, ground.yard_z(boundary)]
        elif key in wall_keys:
            # The surveyed crest supports these posts. Raising a second ring
            # around them pulls the ground in front of the masonry up to
            # fence height. Only the actual feet constrain this plot.
            extra = np.empty((0, 3))
        else:
            # Multiple rings from a single post need one level. Keep the actual
            # toes as vertices, preserving the elevations along the fence or hedge.
            boundary = outline(pad, 0.85)
            _, near = cKDTree(feet[:, :2]).query(boundary)
            extra = np.c_[boundary, feet[near, 2]]
        constraints.append(
            (
                key,
                np.r_[extra, feet] + [0, 0, 0.008],
                pad,
                house,
                not len(delta)
                and key not in wall_keys
                and key not in {"dainichi_markers", "m03_H21"},
            )
        )
        holding.append(key)
    plots.extend(
        [
            stair_plan.buffer(7),
            terrace_plan.buffer(7),
            yard.buffer(4),
            entries.buffer(3),
            wall_region.buffer(3),
        ]
    )
    channel = (
        channel.difference(yard.buffer(2))
        .difference(entries.buffer(1))
        .difference(stair_plan.buffer(3))
    )
    # Preserve a belt of intact M02 along the outside of the approved area.
    # A cropped house platform must grade back to this belt within the lot.
    interior = layout.scope.buffer(-0.65)
    occupied = shapely.union_all([
        *[part.shape for part in parts.values() if part.row.get("kind") != "tree"],
        *[region for _, region in gardens.values()], entries, wall_region,
    ])
    original_verge = retained_north_verge(layout, occupied)
    interface = interior.boundary.union(original_verge.boundary)
    cut = (
        shapely.union_all(plots)
        .intersection(interior)
        .difference(pavement.union(channel).union(original_verge))
    )
    # Paved parcels, photographed wall faces and the stone pedestal occupy their own holes.
    full_land = cut.difference(
        fixed.union(wall_region).union(terrace_plan).union(stair_plan)
    ).buffer(0)
    flat_interior = interior.buffer(-2.5)
    lots = []
    taken = shapely.GeometryCollection()
    for key, shape, z, dz in beds:
        area = (
            shape.intersection(flat_interior).intersection(full_land).difference(taken)
        )
        if area.area > 1e-5:
            lots.append((key, area, z, dz))
            taken = taken.union(area)
    land = full_land.difference(taken).buffer(0)
    land = shapely.union_all(polygon_parts(land))
    area_bound = outline(land, 1.15)
    # At the interface split edges wherever the triangulation of the source
    # changes its linear interpolation. This keeps both faces watertight.
    seam = land.boundary.intersection(interface.buffer(0.00002))
    seam_points = []
    for sampler in (ground.original, ground.finished):
        ix = sampler.tree.query(seam, predicate="intersects")
        crossings = shapely.intersection(
            shapely.boundary(sampler.tree.geometries[ix]), seam
        )
        seam_points.append(shapely.get_coordinates(crossings))
    if any(len(x) for x in seam_points):
        area_bound = np.vstack([area_bound, *seam_points])
    areas = shapely.points(area_bound)
    z = plane_on_mesh(area_bound, ground, access)
    # Sample each fixed surface on its interior side. Queries exactly on a KN5
    # floating-point boundary can otherwise hit the lower ground beneath it.
    for region, level in [(yard, ground.yard_z), *access.values()]:
        hit = shapely.distance(region, areas) < 0.014
        if hit.any():
            q = area_bound[hit]
            inside = region.buffer(-0.025)
            nearest = shapely.get_coordinates(
                shapely.get_point(shapely.shortest_line(shapely.points(q), inside), 1)
            )
            val = level(nearest)
            z[hit] = np.where(np.isfinite(val), val, z[hit])
    bank = shapely.distance(stair_plan, areas) < 0.016
    if bank.any():
        # A continuous bank follows the stair flight. Its toe and both flanks
        # sit below the stonework, including at the lowest tread.
        lower = stair.xyz[:, 2].min()
        start = stair.anchor[:2]
        axis = np.array(
            [
                -np.sin(stair.row["root_rotation_xyz_rad"][2]),
                np.cos(stair.row["root_rotation_xyz_rad"][2]),
            ]
        )
        along = (area_bound[bank] - start) @ axis
        z[bank] = lower + np.clip(along / 0.421 * 0.16 - 0.07, 0, 1.80)
    # Interpolate the actual face at its boundary. The closest vertex in XY
    # may lie on the opposite (high) edge of a thin masonry wall.
    masonry = Height(np.concatenate([v[f] for _, v, f, *_ in walls]))
    at_wall = shapely.distance(wall_region, areas) < 0.00020
    if at_wall.any():
        xy = area_bound[at_wall]
        indices = masonry.tree.nearest(shapely.points(xy))
        q = shapely.get_coordinates(
            shapely.get_point(
                shapely.shortest_line(
                    shapely.points(xy), masonry.tree.geometries[indices]
                ),
                1,
            )
        )
        dx, dy = (q - masonry.a[indices, :2]).T
        ab, ac = masonry.ab[indices], masonry.ac[indices]
        u = (dx * ac[:, 1] - dy * ac[:, 0]) / masonry.den[indices]
        v = (ab[:, 0] * dy - ab[:, 1] * dx) / masonry.den[indices]
        z[at_wall] = masonry.a[indices, 2] + u * ab[:, 2] + v * ac[:, 2] - 0.006
    st = shapely.distance(terrace_plan, areas) < 0.015
    if st.any():
        s, d = layout.coordinates(area_bound[st])
        z[st] = np.minimum(
            ground.road_z(layout.edges(s, -1)) + 0.04, terrace_top[:, 2].max() - 0.04
        )
        rear = d < -9.2
        z[np.flatnonzero(st)[rear]] = terrace_top[:, 2].max() - 0.03
    adjustable = list(
        dict.fromkeys(shared.get(k, k) for k, _, _, _, can in constraints if can)
    )
    own = {
        key: adjustable.index(shared.get(key, key)) if can else -1
        for key, _, _, _, can in constraints
    }
    boundary_labels = np.full(len(z), -1, int)
    for key, area, level, _ in lots:
        at = shapely.distance(area, areas) < 0.0003
        z[at] = level
        boundary_labels[at] = own[key]
    # At a wall toe the gutter and the crest can be only centimetres apart.
    # Give the true shared gutter edge its own height, independently of the wall.
    road = shapely.distance(pavement, areas) < 0.00020
    if road.any():
        nearest = shapely.get_point(
            shapely.shortest_line(areas[road], pavement.buffer(-0.020)), 1
        )
        xy = shapely.get_coordinates(nearest)
        value = ground.verge(xy)
        z[road] = np.where(np.isfinite(value), value, ground.road_z(xy) - 0.02)
        boundary_labels[road] = -1
    at_seam = shapely.distance(interface, areas) < 0.00030
    seam_xy = area_bound[at_seam]
    if len(seam_xy):
        retained = np.fmax(ground.original(seam_xy), ground.finished(seam_xy))
        retained = np.fmax(retained, ground.verge(seam_xy))
        z[at_seam] = np.where(np.isfinite(retained), retained, z[at_seam])
        boundary_labels[at_seam] = -1
    samples = [np.c_[area_bound, z]]
    owners = [boundary_labels]
    for key, region in reshape.items():
        xy = outline(region, 0.48)
        in_land = shapely.covers(land.buffer(-0.12), shapely.points(xy))
        xy = xy[in_land]
        zz = plane_on_mesh(xy, ground, access)
        # The paving perimeter can ease vertically alongside the adjoining lots.
        samples.append(np.c_[xy, zz])
        owners.append(np.full(len(xy), -2, int))
    # Dense only on plot boundaries. Interior grass can span several metres per triangle.
    minx, miny, maxx, maxy = land.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, 2.10), np.arange(miny, maxy, 2.10))
    xy = np.c_[gx.ravel(), gy.ravel()]
    xy = xy[shapely.contains_xy(land.buffer(-0.60), *xy.T)]
    free = np.ones(len(xy), bool)
    for key, points, pad, is_house, can_adjust in constraints:
        inside = shapely.covers(land.buffer(0.00001), shapely.points(points[:, :2]))
        inside &= (
            shapely.distance(interior.boundary, shapely.points(points[:, :2])) > 1.5
        )
        samples.append(points[inside])
        owners.append(np.full(inside.sum(), own[key], int))
        free &= ~shapely.covers(pad.buffer(0.24), shapely.points(xy))
    xy = xy[free]
    prior = ground.dem(xy)
    prior = np.where(np.isfinite(prior), prior, ground.z(xy))
    field_labels = np.full(len(xy), -2, int)
    # A parked van in p110_right stands on gravel between the front coping
    # and the foot of the rear stone wall. Those two surveyed lines fix the
    # central plane; leave a margin for its access and the existing fences.
    origin = np.r_[
        geo.to_local(around["origin"]["lat"], around["origin"]["lon"]),
        around["origin"]["elevation_m"],
    ]
    fixtures = []
    for row in around["objects"]:
        if row["id"] not in {"m03_g_parking_low", "m03_g_parking_rear"}:
            continue
        toe, crest = breaklines(
            row, by_id[row["id"]][0][1], origin, parts, layout, ground
        )
        fixtures.append(crest if row["id"].endswith("low") else toe)
    survey = np.concatenate(fixtures)
    mean = survey.mean(axis=0)
    tilt = np.linalg.lstsq(
        survey[:, :2] - mean[:2], survey[:, 2] - mean[2], rcond=None
    )[0]
    core = gardens["north_parking_gravel"][1].buffer(-0.9)
    pinned = shapely.contains_xy(core, *xy.T)
    prior[pinned] = mean[2] + (xy[pinned] - mean[:2]) @ tilt
    field_labels[pinned] = -1
    perimeter = outline(core, 0.75)
    inside_land = shapely.contains_xy(land.buffer(-0.25), *perimeter.T)
    for key, _, pad, _, _ in constraints:
        inside_land &= ~shapely.covers(pad.buffer(0.24), shapely.points(perimeter))
    perimeter = perimeter[inside_land]
    samples.append(np.c_[perimeter, mean[2] + (perimeter - mean[:2]) @ tilt])
    owners.append(np.full(len(perimeter), -1, int))
    anchors = np.concatenate(samples)
    valid = np.isfinite(anchors).all(axis=1)
    owner = np.concatenate(owners)[valid]
    anchors = anchors[valid]
    # KN5 uses float32 positions. Merge points which would coincide after export.
    _, idx = np.unique(anchors[:, :2].astype("f4"), axis=0, return_index=True)
    anchors = anchors[idx]
    owner = owner[idx]
    if not np.isfinite(prior).all():
        prior = np.where(
            np.isfinite(prior), prior, anchors[cKDTree(anchors[:, :2]).query(xy)[1], 2]
        )
    pts = np.r_[anchors[:, :2], xy].astype("f4").astype(float)
    levels = np.r_[anchors[:, 2], prior]
    labels = np.r_[owner, field_labels]
    free = labels == -2
    labels[free] = np.arange(free.sum()) + len(adjustable)
    pts, levels, labels, faces = constrained_tin(pts, levels, labels, land)
    tri = pts[faces]
    weights = np.r_[np.full(len(adjustable), 4.0), np.full(free.sum(), 0.012)]
    levels, delta = solve_plot_levels(
        pts, faces, levels, labels, np.zeros(len(weights)), weights, land
    )
    for key, index in own.items():
        if index < 0:
            continue
        parts[key].delta[2] += delta[index]
        notes[key].append("敷地の周囲の勾配と承認済み底面から区画の高さを決定")
    # Intersect edge triangles exactly, retaining their plane. No triangles bridge a gutter or driveway.
    meshes = []
    garden_areas = [area for _, area in gardens.values()]
    regions = [
        (
            "1GRASS_m06_parcels",
            "m04_ground",
            land.difference(shapely.union_all([*reshape.values(), *garden_areas])),
        )
    ]
    for key, material in [
        ("east_fork", "m05_yard"),
        ("east_incline", "m05_yard"),
        ("south_gravel", "m05_gravel"),
        ("east_apron", "m05_apron"),
    ]:
        regions.append(("1ROAD_m06_" + key, material, land.intersection(reshape[key])))
    for key, (material, area) in gardens.items():
        surface = land.intersection(area)
        regions.append(("1ROAD_m06_" + key, material, surface))
        records.append(
            {
                "id": key,
                "geometry_enu_m": shapely.geometry.mapping(surface),
                "source_photos": [
                    "integrate/work/m05_photos/m05_03_f.png",
                    "around/sv/m080_left.png",
                ]
                if "parking" not in key
                else ["around/sv/p110_right.png", "sv/p110_f.png"],
            }
        )
    for name, material, region in regions:
        geoms = shapely.polygons(tri)
        wholly = shapely.covers(region, geoms)
        cuts = np.flatnonzero(~wholly & shapely.intersects(region, geoms))
        v = [np.c_[pts, levels]]
        triangles = [faces[wholly]]
        n = len(pts)
        for idx, geom in zip(
            cuts, shapely.intersection(region, geoms[cuts]), strict=True
        ):
            for poly in polygon_parts(geom):
                if poly.area < 1e-7:
                    continue
                sample = shapely.constrained_delaunay_triangles(poly)
                xyz = []
                for face in shapely.get_parts(sample):
                    corners = np.asarray(face.exterior.coords)[:3]
                    xyz.extend(
                        corners[[0, 2, 1]] if not face.exterior.is_ccw else corners
                    )
                if not xyz:
                    continue
                q = np.array(xyz)
                t = tri[idx]
                h = levels[faces[idx]]
                slope = np.linalg.solve(t[1:] - t[0], h[1:] - h[0])
                v.append(np.c_[q, h[0] + (q - t[0]) @ slope])
                triangles.append(np.arange(n, n + len(q)).reshape(-1, 3))
                n += len(q)
        xyz = np.vstack(v)
        f = np.vstack(triangles)
        for i, start in enumerate(range(0, len(f), 15000)):
            used, inv = np.unique(f[start : start + 15000], return_inverse=True)
            vtx = xyz[used]
            meshes.append(
                (
                    f"{name}_{i:02d}",
                    vtx,
                    inv.reshape(-1, 3),
                    vtx[:, :2] / (7 if material == "m04_ground" else 3.2),
                    material,
                    True,
                )
            )
    for number, (key, area, level, before) in enumerate(lots):
        surface_z = level + parts[key].delta[2] - before
        meshes += pieces(
            f"1GRASS_m06_plot_{number:03}",
            area,
            lambda x, y: np.full(len(x), surface_z),
            0,
            "m04_ground",
            cell=3.0,
        )
    house = parts["m03_H21"]
    for number, (shape, level) in enumerate(house.bases()):
        joint = (
            shape.buffer(0.015)
            .intersection(pavement.boundary.buffer(0.003))
            .intersection(layout.scope)
        )
        if joint.area < 1e-7:
            continue

        def gutter_join(x, y):
            xy = np.c_[x, y]
            p = shapely.get_coordinates(
                shapely.get_point(
                    shapely.shortest_line(shapely.points(xy), pavement.buffer(-0.015)),
                    1,
                )
            )
            return np.fmin(level + 0.006, ground.verge(p) - 0.004)

        meshes += pieces(
            f"1GRASS_m06_plot_gutter_{number}",
            joint,
            gutter_join,
            0,
            "m04_ground",
            cell=0.35,
        )
    # Real stone fills these two openings. Keep the soil beneath the step
    # foundations and through the buried stone apron so ray tests also find
    # a continuous floor under the complete footprint.
    base = stair.xyz[:, 2].min() + 0.007
    under = stair_plan.intersection(cut).difference(fixed)
    meshes += pieces(
        "1GRASS_m06_step_bed",
        under,
        lambda x, y: np.full(len(x), base),
        0,
        "m04_ground",
        cell=0.8,
    )

    def pedestal_bed(x, y):
        s, d = layout.coordinates(np.c_[x, y])
        street = ground.road_z(layout.edges(s, -1))
        return np.minimum(
            terrace_top[:, 2].max() - 0.035,
            street + 0.06 + np.maximum(-d - 6.3, 0) * 0.22,
        )

    meshes += pieces(
        "1GRASS_m06_statue_bank",
        terrace_plan.buffer(0.015).intersection(cut).difference(fixed),
        pedestal_bed,
        0,
        "m04_ground",
        cell=0.82,
    )
    for key in reshape:
        surface = Height(
            np.concatenate(
                [v[f] for n, v, f, *_ in meshes if n.startswith("1ROAD_m06_" + key)]
            )
        )
        access[key] = (reshape[key], surface)
    # Export the built terraces, not only the survey outlines used to fit them.
    by_plot = {row["id"]: row for row in records}
    for key, area, level, start_z in lots:
        by_plot[key].setdefault("built_flat_surfaces", []).append(
            {
                "geometry_enu_m": shapely.geometry.mapping(area),
                "elevation_m": level + parts[key].delta[2] - start_z,
            }
        )
    for key, region, photos in [
        ("terminal_yard", yard, ["facilities/sv/terminal_middle.png"]),
        ("dainichi_steps", stair_plan, ["facilities/sv/nio_stairs_25.png"]),
        ("east_terrace", terrace_plan, ["sv/p025_f.png"]),
        ("stream_corridor", channel.intersection(layout.scope), ["sv/p025_f.png"]),
        *[
            (
                key,
                value[0].intersection(layout.scope),
                ["sv/m110_f.png", "sv/m050_b.png"],
            )
            for key, value in access.items()
        ],
    ]:
        records.append(
            {
                "id": key,
                "geometry_enu_m": shapely.geometry.mapping(region),
                "source_photos": photos,
            }
        )
    ground.m06_gardens = shapely.union_all(garden_areas)
    ground.m06_parcels = records
    ground.m06_walls = wall_table
    return cut, meshes, holding, walls
