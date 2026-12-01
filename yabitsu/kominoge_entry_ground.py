"""Stitch the independently tessellated ground rims moved at the south entrance."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely as sh

from . import kn5, kn5_patch
from .kominoge_exit import mesh, payload
from .kominoge_stage import DRESS, MAIN, MODEL


WINDOW = sh.box(1025., 2328., 1045., 2369.)


def _surfaces(track):
    surfaces = {}
    for filename in (MODEL, MAIN, DRESS):
        with kn5_patch.open_flat(track / filename) as flat:
            for name, node in flat.nodes.items():
                if not node.index_count or not name.startswith(("1ROAD_", "1GRASS_", "G03_surf_", "G04_", "dress_green")):
                    continue
                cx, _, cz, radius = node.sphere
                if cx + radius < 1025 or cx - radius > 1045 or cz + radius < 2328 or cz - radius > 2369:
                    continue
                v, f = mesh(flat, name)
                tri = v[f]
                x, z = tri[:, :, 0], tri[:, :, 2]
                tri = tri[(x.min(1) < 1045) & (x.max(1) > 1025) & (z.min(1) < 2369) & (z.max(1) > 2328)]
                polys = sh.polygons(tri[:, :, [0, 2]])
                keep = sh.area(polys) > 1e-10
                if keep.any():
                    region = sh.union_all(polys[keep]).intersection(WINDOW)
                    if region.area:
                        surfaces[name] = (filename, tri[keep].astype(float), region)
    return surfaces


def _seams(before, after, finishing, filled_road):
    def active(name):
        return not name.startswith("1GRASS") if finishing else name.startswith(("1GRASS", "1ROAD"))

    # The W05 green band also hid a hairline between the two asphalt end rows.
    old = sh.union_all([region for n, (_, _, region) in before.items() if active(n) or n.startswith("dress_green")])
    present = {n: v for n, v in after.items() if active(n) and not n.startswith("dress_green")}
    closed = sh.union_all([region for _, _, region in present.values()] + filled_road)
    # Include both current rims of each new closed slit. Endpoints which were already
    # open in W05 are not a reason to span unrelated gaps elsewhere in the parcel.
    gaps = [g for g in sh.get_parts(WINDOW.difference(closed)) if g.area > 0
            and not g.touches(WINDOW.boundary) and g.intersection(old).area > 1e-11]
    if not gaps:
        return {}, []
    faces, names = [], []
    for n, (filename, tri, _) in present.items():
        faces.extend(tri)
        names.extend([n] * len(tri))
    faces, names = np.asarray(faces), np.asarray(names)
    shapes = sh.polygons(faces[:, :, [0, 2]])
    local = np.flatnonzero([present[n][0] == MODEL for n in names])
    donors = sh.STRtree(shapes[local])
    samplers = {}
    patches = defaultdict(list)
    road_regions = []
    for gap in gaps:
        # Roundoff in an intersection of KN5 edges is not representable in float32.
        # A 0.5 mm buried margin leaves the stored triangles over the existing rims.
        pad = gap.buffer(.0005, join_style="mitre").segmentize(.35)
        tris = sh.get_coordinates(sh.constrained_delaunay_triangles(pad)).reshape(-1, 4, 2)[:, :3]
        flat_xz = tris.reshape(-1, 2).astype("<f4").astype(float)
        tri_xz = flat_xz.reshape(-1, 3, 2)
        donor_ids = local[donors.nearest(sh.points(tri_xz.mean(1)))]
        donor = faces[donor_ids]
        xy = donor[:, :, [0, 2]]
        # Continue the receiving material's UV and vertex frame through each triangle.
        uv_map = np.linalg.solve(xy[:, 1:] - xy[:, :1], donor[:, 1:, 6:8] - donor[:, :1, 6:8])
        uv = (tri_xz - xy[:, :1]) @ uv_map + donor[:, :1, 6:8]
        rec = np.broadcast_to(donor[:, :1], donor.shape).copy()
        rec[:, :, 0], rec[:, :, 2] = tri_xz.transpose(2, 0, 1)
        rec[:, :, 6:8] = uv
        for name in np.unique(names[donor_ids]):
            part = rec[names[donor_ids] == name]
            if name not in samplers:
                ids = np.flatnonzero(names == name)
                xyz = faces[ids, :, :3]
                normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
                top = normal[:, 1] > .2 * np.linalg.norm(normal, axis=1)
                ids = ids[top]
                samplers[name] = (ids, sh.STRtree(shapes[ids]))
            ids, sampler = samplers[name]
            xz = part[:, :, [0, 2]].reshape(-1, 2)
            # A road, open drain and terrain wall can share the same x,z at very
            # different heights. Continue only the receiving mesh's top surface.
            points = sh.points(xz)
            idx = ids[sampler.nearest(points)]
            near = faces[idx]
            xy = near[:, :, [0, 2]]
            slope = np.linalg.solve(xy[:, 1:] - xy[:, :1],
                                    (near[:, 1:, 1] - near[:, :1, 1])[:, :, None])[:, :, 0]
            level = near[:, 0, 1] + ((xz - xy[:, 0]) * slope).sum(1)
            level -= .0005 * sh.contains(closed, points)
            part[:, :, 1] = level.reshape(-1, 3)
            cross = np.cross(part[:, 1, :3] - part[:, 0, :3], part[:, 2, :3] - part[:, 0, :3])
            reverse = cross[:, 1] < 0
            part[reverse] = part[reverse, ::-1]
            part = part[cross[:, 1] != 0]
            if not len(part):
                continue
            patches[name].append(part.reshape(-1, 11))
            if name.startswith("1ROAD"):
                road_regions.append(sh.union_all(sh.polygons(part[:, :, [0, 2]])))
    return patches, road_regions


def _parcel_subsoil(flat, finish):
    # The western lawn and concrete apron overhang the road cut. The
    # separately tessellated ground and paving skins need a continuous soil
    # body underneath: a ray grazing the step can pass underneath either lip.
    tris = np.concatenate([v[:, :, :3] for n, v in finish.items()
                           if n.startswith(("G03_surf_", "G04_", "1ROAD_"))])
    patches = sh.polygons(tris[:, :, [0, 2]])
    tree = sh.STRtree(patches)
    west, north = 1027.75, 2342.5
    cols, rows = 22, 40
    # Continue underneath the full frontage. End each cell below the lowest
    # surface actually crossing it, including where the road cut is steep.
    x = west + np.arange(cols + 1) * .25
    z = north + np.arange(rows + 1) * .25
    x0, z0 = np.meshgrid(x[:-1], z[:-1])
    cells = sh.box(x0.ravel(), z0.ravel(), x0.ravel() + .25, z0.ravel() + .25)
    cell_id, face_id = tree.query(cells, predicate="intersects")
    overlap = sh.intersection(cells[cell_id], patches[face_id])
    xz, owner = sh.get_coordinates(overlap, return_index=True)
    face = tris[face_id[owner]]
    norm = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
    height = face[:, 0, 1] - np.sum((xz - face[:, 0, [0, 2]]) * norm[:, [0, 2]], axis=1) / norm[:, 1]
    floors = np.full(len(cells), np.inf)
    np.minimum.at(floors, cell_id[owner], height)
    j, i = np.where(np.isfinite(floors.reshape(rows, cols)))
    tile = np.c_[j*(cols+1)+i, (j+1)*(cols+1)+i, (j+1)*(cols+1)+i+1, j*(cols+1)+i+1]
    grid_x, grid_z = np.meshgrid(x, z)
    y = np.full(grid_x.size, np.inf)
    np.minimum.at(y, tile.ravel(), np.repeat(floors[j*cols+i], 4))
    active, remap = np.unique(tile, return_inverse=True)
    tiles = remap.reshape(-1, 4)
    top = np.c_[grid_x.ravel()[active], y[active] - .025, grid_z.ravel()[active]]
    bottom = top - [0., .12, 0.]
    a = tiles[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    edges = tiles[:, [[0, 1], [1, 2], [2, 3], [3, 0]]].reshape(-1, 2)
    _, at, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    left, right = edges[at[count == 1]].T
    cap = np.c_[left, left+len(top), right+len(top), left, right+len(top), right].reshape(-1, 3)
    pos = np.vstack([top, bottom])
    faces = np.vstack([a, a[:, ::-1] + len(top), cap])
    uv = pos[:, [0, 2]] / 4. + [0., 1.]
    normal = kn5.vertex_normals({}, pos, faces)
    name = "kominoge_entry_parcel_subsoil"
    buf = kn5._Out()
    kn5._write_mesh(buf, name, pos, normal, uv, kn5._tangents(pos, uv, normal, faces),
                    faces, flat.materials.index("G02c_houselot_soil"), True, cast_shadows=False)
    return {name: buf.b.getvalue()}


def _edge_faces(flat, out, surfaces, repairs):
    # Only the entrances to the two gutters and the ground ribbons displaced by
    # the road are open from below. Limit the closures to those contact surfaces.
    pavement = surfaces["1ROAD_kominoge_00"][2]
    scope = pavement.buffer(4.).intersection(sh.box(1027., 2329., 1043., 2354.))
    rings = []
    finish = {}
    with kn5_patch.open_flat(out / MAIN) as main:
        for name, (file, tris, _) in surfaces.items():
            if name.startswith(("1GRASS", "dress_")):
                continue
            source = flat if file == MODEL else main
            material = source.materials[source.nodes[name].material]
            if material not in flat.materials:
                # The new native asphalt has no exposed flank: its gutter owns the rim.
                continue
            if name in repairs:
                tris = np.concatenate([tris, *(r.reshape(-1, 3, 11) for r in repairs[name])])
            xz = tris[:, :, [0, 2]]
            polys = sh.polygons(xz)
            normal = np.cross(tris[:, 1, :3] - tris[:, 0, :3], tris[:, 2, :3] - tris[:, 0, :3])
            top = (normal[:, 1] > .2 * np.linalg.norm(normal, axis=1)) & sh.intersects(polys, scope)
            if not top.any():
                continue
            finish[name] = tris[top]
            # Check the actual 3D mesh boundary: overlapped projections can still
            # leave an opening between two edge heights in a driver's view.
            edge = tris[top][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 11)
            _, vid = np.unique(edge[:, :, :3].reshape(-1, 3), axis=0, return_inverse=True)
            ids = np.sort(vid.reshape(-1, 2), axis=1)
            _, ix, count = np.unique(ids, axis=0, return_index=True, return_counts=True)
            edge = edge[ix[count == 1]]
            for endpoints in edge:
                line = sh.LineString(endpoints[:, [0, 2]])
                if line.length < .0001 or not scope.covers(line):
                    continue
                # Split the rim at intervals smaller than the original ground triangles.
                ft = np.linspace(0., 1., max(2, 1 + int(np.ceil(line.length / .65))))
                rim = endpoints[0] + ft[:, None] * (endpoints[1] - endpoints[0])
                rings.append((name, material, rim))

    surfaces_xyz = np.concatenate(list(finish.values()))[:, :, :3]
    owners = np.concatenate([np.repeat(name, len(t)) for name, t in finish.items()])
    projected = surfaces_xyz[:, :, [0, 2]]
    polygons = sh.polygons(projected)
    tree = sh.STRtree(polygons)
    grouped = defaultdict(list)
    for name, material, rim in rings:
        xz = rim[:, [0, 2]]
        points = sh.points(xz)
        pt, ix = tree.query(points, predicate="dwithin", distance=.08)
        other = owners[ix] != name
        if not other.any():
            continue
        pt, ix = pt[other], ix[other]
        foot = sh.get_coordinates(sh.shortest_line(points[pt], polygons[ix]))[1::2]
        near = surfaces_xyz[ix]
        delta = projected[ix, 1:] - projected[ix, :1]
        slope = np.linalg.solve(delta, (near[:, 1:, 1] - near[:, :1, 1])[:, :, None])[:, :, 0]
        height = near[:, 0, 1] + ((foot - projected[ix, 0]) * slope).sum(1)
        bottom = rim[:, 1].copy()
        np.minimum.at(bottom, pt, height)
        depth = rim[:, 1] - bottom
        # Sink the lower rim into the neighboring solid; it must remain covered
        # after UV/position quantization and at grazing view angles.
        lower = rim.copy()
        lower[:, 1] -= np.maximum(depth, .006) + .012
        lower[:, 7] += (rim[:, 1] - lower[:, 1]) / 4.
        quad = np.stack((rim[:-1], rim[1:], lower[1:], lower[:-1]), axis=1)
        tri = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 11)
        grouped[material].append(tri)

    result = _parcel_subsoil(flat, finish)
    for material, chunks in grouped.items():
        front = np.concatenate(chunks)
        both = np.concatenate([front, front[:, ::-1]])
        pos = both[:, :, :3]
        direction = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        both[:, :, 3:6] = direction[:, None, :]
        # Preserve the top edge's UV phase and the local orientation of the grain.
        rec = both.reshape(-1, 11)
        unique, faces = np.unique(rec.astype("<f4"), axis=0, return_inverse=True)
        if len(unique) >= 65536:
            raise ValueError(f"路側の立ち面が頂点上限を超えました: {material}")
        buf = kn5._Out()
        name = "kominoge_entry_rim_" + material
        kn5._write_mesh(buf, name, unique[:, :3], unique[:, 3:6], unique[:, 6:8],
                        unique[:, 8:], faces.reshape(-1, 3), flat.materials.index(material),
                        True, cast_shadows=False)
        result[name] = buf.b.getvalue()
    return result


def update_entry_ground(out, track):
    """Add local contact and finishing faces only in the newly exposed T-junctions."""
    out, track = Path(out), Path(track)
    before, after = _surfaces(track), _surfaces(out)
    physics, road = _seams(before, after, False, [])
    finish, _ = _seams(before, after, True, road)
    for name, fields in finish.items():
        physics[name].extend(fields)
    path = out / MODEL
    tmp = path.with_suffix(".w06-ground.tmp")
    with kn5_patch.open_flat(path) as flat:
        edits = {}
        for name, fields in physics.items():
            v, f = mesh(flat, name)
            rows = np.concatenate(fields)
            new = np.vstack([v, rows])
            if len(new) > 65535:
                raise ValueError(f"地表補修の頂点数がKN5の上限を超えました: {name}")
            ix = len(v) + np.arange(len(rows)).reshape(-1, 3)
            edits[name] = payload(flat, name, new, np.vstack([f, ix]))
        flat.patch(tmp, edits, additions=_edge_faces(flat, out, after, physics))
    tmp.replace(path)
