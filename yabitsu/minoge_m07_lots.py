"""蓑毛 M07。M06 の敷地を周囲の元の三角面へつなぎ、道路の形状を維持する。"""
import json
import os
from pathlib import Path
import struct

import numpy as np
import shapely
from shapely.geometry import MultiPoint
from shapely import affinity

from . import kn5_patch
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .minoge_m06_audit import Layout, MAIN, MODEL, read_surfaces, source_placements


BOUNDARY = (
    "m03_H00", "m03_g855_m1482", "m03_g862_m1496",
    "m03_g862_m1511", "m03_g873_m1513", "m03_g901_m1479",
)
HOUSE = "m03_H21"
PLASTER = "m03_g_west_plaster"
PIPE = "m03_g_parking_pipe"
WALL = "1WALL_m06_m03_g_west_gatefoot"
# h21_drive, 1500 x 1000: projected wall top at x=400/480/575
# moves from y=453/474/502 to y=487/503/525, matching the photographed coping.
PLASTER_DROP = .40


def lot_moves():
    layout = Layout()

    def landward(station, distance, dz=0.):
        unit = (layout.at(station, 1) - layout.at(station))[0]
        return np.r_[distance * unit, dz].tolist()

    # m050_left/h21_drive: the masonry crest, gate wall and white
    # gable share a garden terrace. p110_right: all five feet stand
    # above the stone face, including the uphill end of the pipe rail.
    return {HOUSE: landward(50., 1.05, -1.57),
            PLASTER: landward(49.8, .40, -PLASTER_DROP), PIPE: landward(194., -.72),
            # south_red_twin shows open pavement along the red-roofed house.
            "m03_g862_m1496": [-1.40, .15, 0.]}


def wall_crest(vertices, layout):
    """Pair the existing toe and crest by survey station, including the two short end sections."""
    xyz = kn5_patch.world_vertices(vertices)
    station, lateral = layout.coordinates(xyz[:, :2])
    z = xyz[:, 2]
    lowest = np.array([z[np.abs(station-s) < .13].min() for s in station])
    highest = np.array([z[np.abs(station-s) < .13].max() for s in station])
    # Even at the uphill end the two rows are 0.417 m apart.
    if np.min(highest-lowest) < PLASTER_DROP:
        raise ValueError("塀の下の既存石積みの上下端を分離できません")
    upper = z > (lowest+highest)*.5
    order = np.argsort(station[upper])
    return upper, station[upper][order], lateral[upper][order]


def polygon_parts(geometries):
    items = shapely.get_parts(geometries)
    return items[(shapely.get_type_id(items) == 3) & (shapely.area(items) > 1e-9)]


def polygons_of(triangles):
    return shapely.union_all(shapely.polygons(triangles[:, :, :2]), grid_size=.00001)


class Terraces:
    def __init__(self, stage, extra_bases):
        layout = self.layout = Layout()
        report = json.loads((stage / "verification_m06.json").read_text())
        objects = source_placements(report)
        with np.load(stage / "m06_support_points.npz") as archive:
            supports = {key: archive[key] for key in archive}

        shifts = lot_moves()
        self.lots = []
        extra_bases = extra_bases or {}
        for key in (*BOUNDARY, HOUSE, PLASTER, PIPE, *extra_bases):
            shift = np.asarray(shifts.get(key, [0, 0, 0]))
            feet = supports[key] + shift
            if key in extra_bases:
                bases = extra_bases[key]
                feet = np.concatenate([np.c_[q.exterior.coords, np.full(len(q.exterior.coords), z)]
                                       for q, z in bases])
            else:
                bases = [(affinity.translate(q, *shift[:2]), z+shift[2]) for q,z in objects[key].bases()]
            core = MultiPoint(feet[:, :2]).convex_hull
            if key in (PLASTER, PIPE):
                # Connect the ground continuously between neighbouring posts.
                station, _ = layout.coordinates(feet[:, :2])
                order = np.argsort(station)
                line = station[order], feet[order, 2] + .007
                margin, radius = (.022 if key == PLASTER else .095), 1.0
            else:
                line = None
                margin = .035 if key == HOUSE else (.13 if key in extra_bases else .22)
                radius = 1.8 if key == HOUSE else 3.6
            hull = core.buffer(margin, join_style="mitre")
            self.lots.append((key, hull, radius, float(np.median(feet[:, 2]))+.007, line))
        outer = shapely.union_all([h.buffer(r, quad_segs=4) for _,h,r,_,_ in self.lots])
        local = outer.buffer(1)

        surfaces, _ = read_surfaces(stage / "yabitsu", layout)
        protected = []
        for kind in ("road", "gutter", "yard", "photo_wall"):
            triangles = surfaces[kind]
            nearby = triangles[in_bbox(triangles[:,:,:2], local.bounds)]
            protected.append(polygons_of(nearby))
        with kn5_patch.open_flat(stage / "yabitsu" / MAIN) as flat:
            for node in flat.nodes.values():
                if node.name.startswith("1ROAD_side_stub_") and node.sphere and circle_hits(node.sphere, local.bounds):
                    v,f = node.mesh(flat.data)
                    protected.append(polygons_of(kn5_patch.world_vertices(v)[f]))
        moving_plots = {row[0] for row in self.lots}
        for key, p in objects.items():
            if key in moving_plots:
                continue
            pts = supports[key]
            # Keep every measured support of adjacent structures. Hedges
            # occupy a row of individual stems with soil in between them.
            if not local.intersects(MultiPoint(pts[:,:2]).convex_hull):
                continue
            if p.row.get("source_group") == "houses":
                protected.extend(q.buffer(.022) for q, _ in p.bases())
            else:
                protected.append(MultiPoint(pts[:,:2]).buffer(.045, quad_segs=3))
        with kn5_patch.open_flat(stage / "yabitsu" / MODEL) as flat:
            v, _ = flat.nodes[WALL].mesh(flat.data)
            _, self.wall_station, self.wall_lateral = wall_crest(v, layout)
        self.fixed = shapely.union_all(protected).intersection(local)
        self.region = outer.difference(self.fixed)
        self.grid = self.grid_cells()

    def grid_cells(self):
        # Subdivide only the affected footprints. Real triangle boundaries,
        # pavement edges and the level core of each lot become explicit edges.
        cells = []
        spacing = .52
        for poly in polygon_parts(self.region):
            x0,y0,x1,y1 = np.asarray(poly.bounds) / spacing
            xx, yy = np.meshgrid(np.arange(np.floor(x0),np.ceil(x1)),
                                 np.arange(np.floor(y0),np.ceil(y1)))
            x,y = xx.ravel()*spacing, yy.ravel()*spacing
            g = shapely.box(x,y,x+spacing,y+spacing)
            g = g[shapely.intersects(g,poly)]
            cells.extend(polygon_parts(shapely.intersection(g,poly)))
        cells = np.asarray(cells,dtype=object)
        for _, hull, _, _, _ in self.lots:
            mixed = shapely.intersects(hull.boundary, cells)
            if mixed.any():
                cells = np.r_[cells[~mixed], polygon_parts(shapely.intersection(cells[mixed],hull)),
                              polygon_parts(shapely.difference(cells[mixed],hull))]
        return shapely.STRtree(cells)

    def elevations(self, xy, old):
        # The unchanged terrain has full weight at the outer boundary and
        # at existing fixed supports. The flat garden wins on its entire footprint.
        p = shapely.points(xy)
        distance_fixed = shapely.distance(p,self.fixed)
        base = 1 + 1 / np.maximum(distance_fixed,.00001)**2
        station, lateral = self.layout.coordinates(xy)
        setback = lateral - np.interp(station, self.wall_station, self.wall_lateral)
        beyond_end = np.maximum(self.wall_station[0]-station, station-self.wall_station[-1])
        # Lower the backing earth alongside the coping. The toe and road
        # stay at their surveyed elevations. Taper into the existing garden.
        back = np.clip(1-np.maximum(setback,0)/.9,0,1) * (setback >= -.002)
        back *= np.clip(1-np.maximum(beyond_end,0)/.6,0,1)
        old = old - back * PLASTER_DROP
        weights = base.copy()
        total = base * old
        for _, hull, radius, level, line in self.lots:
            distance = shapely.distance(p,hull)
            w = (np.maximum(1 - distance / radius,0) / np.maximum(distance,.000001))**2
            if line is not None:
                station, _ = self.layout.coordinates(xy)
                target = np.interp(station, *line)
            else:
                target = level
            weights += w
            total += w * target
        return total / weights

    def interior(self, vertices, faces):
        xyz = kn5_patch.world_vertices(vertices)
        tri = xyz[faces, :2]
        candidate = np.flatnonzero(in_bbox(tri,self.region.bounds))
        i,j = self.grid.query(shapely.polygons(tri[candidate]), predicate="intersects")
        if not len(i):
            return np.empty((0,11),dtype='<f4')
        index = candidate[i]
        geom = shapely.intersection(shapely.polygons(tri[index]),self.grid.geometries[j])
        pieces, owners = shapely.get_parts(geom,return_index=True)
        valid = (shapely.get_type_id(pieces)==3) & (shapely.area(pieces)>1e-9)
        t, levels = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces[valid]),return_index=True)
        if not len(t):
            return np.empty((0,11),dtype='<f4')
        index = index[owners[valid][levels]]
        converted = shapely.get_coordinates(t).reshape(-1,4,2)[:,:3]
        src = tri[index]
        basis = src[:,1:] - src[:,:1]
        signed_area = np.linalg.det(basis)
        sign_new = np.linalg.det(converted[:,1:]-converted[:,:1])
        good = (np.abs(signed_area)>1e-9) & (np.abs(sign_new)>1e-9)
        index,converted,src,basis,signed_area,sign_new = (v[good] for v in (index,converted,src,basis,signed_area,sign_new))
        flip = sign_new * signed_area < 0
        converted[flip] = converted[flip,::-1]
        uv = np.linalg.solve(basis.transpose(0,2,1), (converted-src[:,:1]).transpose(0,2,1)).transpose(0,2,1)
        bary = np.concatenate([1-uv.sum(axis=2,keepdims=True),uv],axis=2)
        values = bary @ vertices[faces[index]].astype(float)
        values[:,:,0] = converted[:,:,0]
        values[:,:,2] = -converted[:,:,1]
        unique, inverse = np.unique(np.c_[converted.reshape(-1,2),values[:,:,1].ravel()].round(7),
                                    axis=0,return_inverse=True)
        new = self.elevations(unique[:,:2],unique[:,2])
        values[:,:,1] = new[inverse].reshape(-1,3)
        normal = np.cross(values[:,1,:3]-values[:,0,:3],values[:,2,:3]-values[:,0,:3])
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-14)
        normal *= np.where(normal[:,1:2]<0,-1.,1.)
        values[:,:,3:6] = normal[:,None,:]
        return values.reshape(-1,11).astype('<f4')


def patch_lots(track_path, m06_stage, extra_bases=None):
    """Apply to the trial clone. Return details used by the outside-scope audit."""
    terrain = Terraces(Path(m06_stage),extra_bases)
    stats = {}
    for filename in (MAIN, MODEL):
        path = Path(track_path) / filename
        temp = path.with_name(path.name + ".m07-lots")
        edits, additions, rows = {}, {}, {}
        with kn5_patch.open_flat(path) as flat:
            for key,node in flat.nodes.items():
                if key == WALL:
                    v, f = node.mesh(flat.data)
                    upper, _, _ = wall_crest(v, terrain.layout)
                    updated = v.copy()
                    updated[upper, 1] -= PLASTER_DROP
                    # The approved warm masonry repeats every 3.67 m (M06 wall UV).
                    updated[upper, 7] += PLASTER_DROP / 3.67
                    edits[key] = kn5_patch.indices_payload(flat,node,f,updated)
                    rows[key] = {"crest_vertices_lowered":int(upper.sum()),"crest_drop_m":PLASTER_DROP,
                                 "toe_vertices_kept":int((~upper).sum())}
                    continue
                if not key.startswith(("1GRASS_","1ROAD_m06_north_parking_gravel_")):
                    continue
                if not node.sphere or not circle_hits(node.sphere,terrain.region.bounds):
                    continue
                v,f = node.mesh(flat.data)
                keep, fragments, metrics = clip_triangles(v,f,terrain.region,split_boundary=True)
                if len(keep) == len(f):
                    continue
                changed = terrain.interior(v,f)
                edits[key] = kn5_patch.indices_payload(flat,node,keep)
                rows[key] = dict(metrics, inset_triangles=len(changed)//3)
                for j,chunk in enumerate(np.array_split(np.r_[fragments,changed].reshape(-1,3,11),
                                                        max(1,(len(fragments)+len(changed)+59999)//60000))):
                    if not len(chunk):
                        continue
                    chunk = chunk.reshape(-1,11)
                    name = f"{key}_m07_lot_{j}"
                    raw = kn5_patch.indices_payload(flat,node,np.arange(len(chunk),dtype='<u2').reshape(-1,3),chunk)
                    encoded = name.encode()
                    additions[name] = (raw[:4] + struct.pack('<i',len(encoded)) + encoded
                                       + raw[8+len(key.encode()):])
            if edits:
                flat.patch(temp,edits,additions=additions)
        if edits:
            os.replace(temp,path)
        stats[filename] = rows
    return {"moves_enu_m":lot_moves(), "terrain_changes":stats, "edit_area_m2":terrain.region.area,
            "area_enu":shapely.geometry.mapping(terrain.region)}
