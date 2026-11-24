"""Read-back checks for Nagoki's drivable mesh and the new surfaces above it."""
import io

import numpy as np
import shapely

from . import kn5_patch, nagoki_legacy as legacy, nagoki_start as start
from .nagoki_surface import SurfaceStack, paint_clearance, surface


def carriageway_hits(triangles, carriageway):
    # XY projections of vertical faces are lines (or points), and still block traffic.
    projections = shapely.convex_hull(shapely.multipoints(triangles[..., :2]))
    return int(shapely.intersects(projections, carriageway).sum())


def check_feet(reference, points, *, require=True):
    clearance = points[:, 2] - reference.height(points[:, :2])
    result = {"points": len(points), "min_m": float(clearance.min()), "max_m": float(clearance.max())}
    if require and (not np.isfinite(clearance).all() or np.max(np.abs(clearance)) > .04):
        raise ValueError(f"足元が新旧の支持面から 4 cm 以上離れています: {result}")
    return result


def examine_meshes(meshes, reference, markers, *, require=True):
    """Verify final vertices and triangles, independent of the placement residuals."""
    floors = [meshes[name][0][meshes[name][1]] for name in markers["floors"]]
    underlay = SurfaceStack(surface([reference.paved.tri, *floors]), reference.exposed)
    foot = {name: check_feet(underlay, meshes[name][0][ids], require=False)
            for name, ids in markers["feet"].items()}
    paint = {name: paint_clearance(verts[faces], underlay)
             for name, (verts, faces) in meshes.items() if name.startswith("LINES_")}
    if not foot or not paint:
        raise ValueError("足元または塗装の検査対象がありません")
    bad_feet = {n: row for n, row in foot.items() if
                not np.isfinite([row["min_m"], row["max_m"]]).all()
                or max(abs(row["min_m"]), abs(row["max_m"])) > .04}
    bad_paint = {n: row for n, row in paint.items() if
                 row["min_m"] < .005 - .00002 or row["max_m"] > .015 + .00002
                 or row["unsupported_m2"] > 1e-5 or not row["vertices"]}
    result = {"feet": foot, "paint": paint, "bad_feet": bad_feet, "bad_paint": bad_paint}
    if require and (bad_feet or bad_paint):
        raise ValueError(f"足元または塗装の高さが範囲外です: {bad_feet}, {bad_paint}")
    return result


def patch_in_memory(flat, edits, *, additions=None):
    stream = io.BytesIO()
    flat.write_patch(stream, edits, additions=additions)
    return kn5_patch.Flat(stream.getvalue())


def drivable(flat):
    return [legacy.tris(flat, node) for node in flat.nodes.values() if
            node.index_count and node.name.startswith(("1ROAD_", "1GRASS_")) and legacy.nearby(node)]


def walk(flat):
    return shapely.union_all([start.footprint(legacy.tris(flat, node)) for name, node in flat.nodes.items()
                              if name.startswith("1ROAD_town_sidewalk")])


def samples(region, pitch=.5):
    if region.is_empty:
        return np.empty((0, 2))
    x0, y0, x1, y1 = region.bounds
    grid = np.mgrid[x0:x1:pitch, y0:y1:pitch].reshape(2, -1).T
    return grid[shapely.covers(region, shapely.points(grid))]


def steps(before_parts, after_parts, new, removed, grid_xy, *, curb_zone=None):
    """Review I01's 0.5 m grid and four 15 cm edge offsets, plus the start/pit disks."""
    before = surface(before_parts)
    after = surface([*after_parts, *new])
    new_plan = start.footprint(np.concatenate(new)) if new else shapely.Polygon()
    changed = removed.union(new_plan)
    g = samples(changed)
    zb, za = before.height(g), after.height(g)
    covered = np.isfinite(zb) & np.isfinite(za)
    d = za[covered] - zb[covered]
    pts = shapely.get_coordinates(shapely.segmentize(new_plan.boundary, .5))
    # Compute the original metric at the same XY, and explicitly identify old
    # breaks and smooth steep grades so they cannot hide a new 5 cm step.
    offsets = np.array([[0, 0], [.15, 0], [-.15, 0], [0, .15], [0, -.15]])
    probes = (pts + offsets[:, None, :]).reshape(-1, 2)
    old = before.height(probes).reshape(len(offsets), -1)
    now = after.height(probes).reshape(len(offsets), -1)
    with np.errstate(invalid="ignore"):
        signed_old = old[1:] - old[:1]
        signed_now = now[1:] - now[:1]
        jump = np.max(np.where(np.isfinite(signed_now), abs(signed_now), -np.inf), axis=0)
        bad = abs(signed_now) > .05
        inherited = bad & (abs(signed_now - signed_old) <= .009)
    curb = (shapely.dwithin(shapely.points(pts), curb_zone, .151)
            if curb_zone is not None else np.zeros(len(pts), bool))
    excepted = (inherited & curb).any(axis=0)
    # A 15 cm probe also measures slope. Measure the actual seam on both sides
    # of its normal, at 1 mm from the boundary, for the five-centimetre gate.
    lines = shapely.segmentize(new_plan.boundary, .15)
    segments = []
    for line in shapely.get_parts(lines):
        coords = shapely.get_coordinates(line)
        segments.extend(np.stack([coords[:-1], coords[1:]], axis=1))
    if segments:
        xy = np.asarray(segments)
        direction = xy[:, 1] - xy[:, 0]
        lengths = np.linalg.norm(direction, axis=1)
        use = lengths > .0004
        normal = direction[use][:, [1, 0]] * [-1, 1] / lengths[use, None]
        mid = xy[use].mean(axis=1)
        normal *= .001
        def across(index):
            return index.height(mid + normal) - index.height(mid - normal)
        with np.errstate(invalid="ignore"):
            old_seam = across(before)
            seam = across(after)
            old_step = (abs(old_seam) > .045) & (abs(seam - old_seam) <= .009)
        old_curbs = (shapely.dwithin(shapely.points(mid), curb_zone, .004)
                     if curb_zone is not None else np.zeros(len(mid), bool))
        seam_curb = (abs(seam) > .05) & old_step & old_curbs
        seam_preexisting = (abs(seam) > .05) & old_step & ~old_curbs
        new_step = (abs(seam) > .05) & ~seam_curb & ~seam_preexisting
    else:
        mid = np.empty((0, 2))
        seam = np.empty(0)
        new_step = seam_curb = seam_preexisting = np.empty(0, dtype=bool)
    holes = changed.intersection(start.footprint(before.tri)).difference(start.footprint(after.tri))
    # Numeric fragments at coincident float32 edges have no interior disk of 1 mm.
    hole_area = holes.buffer(-.001).buffer(.001).area
    disks = shapely.union_all(shapely.buffer(shapely.points(grid_xy), 5, quad_segs=32))
    p = np.concatenate([samples(disks, .25), grid_xy, shapely.get_coordinates(shapely.segmentize(disks.boundary, .25))])
    z_before, z_after = before.height(p), after.height(p)
    grid_valid = np.isfinite(z_before) & np.isfinite(z_after)
    grid_delta = abs(z_after[grid_valid] - z_before[grid_valid])
    return {
        "samples": len(g), "n_drop_ge_3cm": int((d <= -.03).sum()),
        "n_drop_gt_5cm": int((d < -.05).sum()), "n_rise_gt_5cm": int((d > .05).sum()),
        "worst_drop_m": float(min(0, d.min(initial=0))),
        "worst_rise_m": float(max(0, d.max(initial=0))),
        "edge_samples": int(np.isfinite(jump).sum()),
        "edge_n_step_gt_5cm": int((jump > .05).sum()),
        "max_edge_step_m": float(jump[np.isfinite(jump)].max(initial=0)),
        "new_edge_step_gt_5cm": int(new_step.sum()),
        "new_edge_worst_xy": mid[new_step][:30].tolist(),
        "max_new_edge_seam_m": float(abs(seam[np.isfinite(seam) & ~seam_curb & ~seam_preexisting]).max(initial=0)),
        "existing_seam_samples": int(seam_preexisting.sum()),
        "existing_seam_xy": mid[seam_preexisting][:30].tolist(),
        "curb_seam_samples": int(seam_curb.sum()),
        "curb_seam_xy": mid[seam_curb].tolist(),
        "inherited_curb_edge_samples": int(excepted.sum()),
        "inherited_other_edge_samples": int((inherited.any(axis=0) & ~curb).sum()),
        "inherited_curb_edges_xy": pts[excepted].tolist(),
        "holes_m2": hole_area, "holes_samples": int((np.isfinite(zb) & ~np.isfinite(za)).sum()),
        "grid_samples_5m": len(p), "grid_outside_1cm": int((grid_delta > .010).sum() + (~grid_valid).sum()),
        "grid_max_abs_delta_m": float(grid_delta.max(initial=0)),
    }


def grid_positions(base, rebuilt=None):
    xy = set()
    bounds = shapely.box(*legacy.XY_BOUNDS)
    from . import kn5
    for path in sorted(base.glob("*_objects.kn5")):
        if rebuilt:
            path = rebuilt.get(path.name, path)
        for node in kn5.read_kn5(path)["root"]["children"]:
            if node["cls"] == kn5.NODE_BASE and node["name"].startswith(("AC_START", "AC_PIT")):
                x, _, z = node["matrix"][3, :3]
                if bounds.covers(shapely.Point(x, -z)):
                    xy.add((float(x), float(-z)))
    if not xy:
        raise ValueError("名古木のスタート・ピット座標が見つかりません")
    return np.array(sorted(xy))


def package_steps(base, town_before, town_after, meshes, *, rebuilt=None):
    main = base / "yabitsu_main.kn5"
    with kn5_patch.open_flat(rebuilt.get(main.name, main) if rebuilt else main) as flat:
        common = drivable(flat)
    new = [v[f] for n, (v, f) in meshes.items() if n.startswith("1ROAD_")]
    old_walk = walk(town_before)
    curbs = town_before.nodes.get("town_curb_00")
    curb_zone = (shapely.union_all(shapely.convex_hull(shapely.multipoints(
        legacy.tris(town_before, curbs)[..., :2]))) if curbs else shapely.Polygon())
    return steps(drivable(town_before) + common, drivable(town_after) + common, new,
                 old_walk.difference(walk(town_after)), grid_positions(base, rebuilt), curb_zone=curb_zone)


def require_steps(result):
    if any(result[k] for k in ("n_drop_ge_3cm", "new_edge_step_gt_5cm", "existing_seam_samples",
                               "holes_m2", "holes_samples", "grid_outside_1cm")):
        raise ValueError("名古木の走行面の高さ・段・穴・スタート周辺が合格条件を外れました")
