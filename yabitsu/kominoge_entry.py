"""Join the south entrance of the surveyed Kominoge overlay to the native road."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from . import kn5, kn5_patch
from .kominoge_exit import ORANGE, ROAD, SHOULDERS, WHITE, mesh, payload, trace
from .kominoge_split import taper
from .kominoge_stage import DRESS, MAIN, MODEL, clone_tree, patch
from .kominoge_t04_placement import Height


class SouthEntry:
    def __init__(self, local, main):
        self.native, self.native_faces = mesh(main, "1ROAD_s1_15")
        native_faces = self.native_faces
        # The five vertices in the native end row run from east to west.
        cap = self.native[-5:, :3][::-1].astype(float)
        self.origin = cap[2]
        self.skew = (cap[0, 2] - cap[-1, 2]) / (cap[-1, 0] - cap[0, 0])
        self.end = self.origin[2]
        self.start = 2330.
        v, f = self.source_road = mesh(local, ROAD)

        self.zs = np.linspace(self.start - .5, self.end - .0005, 1201)
        self.old = self.sections(v, f, self.zs)
        # Use the actual tangent on either side, and preserve the oblique cap.
        tips = self.sections(self.native, native_faces, self.end + np.array([.01, .51]))
        north = self.sections(v, f, self.start + np.array([-.25, 0., .25]))
        self.curve = CubicHermiteSpline([self.start, self.end], [north[1], cap[[0, -1], 0]],
                                         [(north[2] - north[0]) / .5, (tips[1] - tips[0]) / .5])
        self.cap = cap

    def station(self, v):
        return v[:, 2] + self.skew * (v[:, 0] - self.origin[0])

    def sections(self, v, f, s):
        used = v.astype(float)
        used[:, 2] = self.station(used)
        f = f[(used[f, 2].max(1) >= min(s)) & (used[f, 2].min(1) <= max(s))]
        return trace(used, f, s)

    def edges(self, s):
        return np.array([np.interp(s, self.zs, col) for col in self.old.T]).T

    def offset(self, v, name):
        x = v[:, 0]
        s = self.station(v)
        edges = self.edges(s)
        delta = self.curve(np.clip(s, self.start, self.end)) - edges
        t = np.clip((x - edges[:, 0]) / (edges[:, 1] - edges[:, 0]), 0., 1.)
        dx = delta[:, 0] * (1. - t) + delta[:, 1] * t
        if name != ROAD:
            side = (t >= .5).astype(int)
            dx = delta[np.arange(len(v)), side]
            distance = abs(x - edges[np.arange(len(v)), side])
            # Pin the surrounding properties outside the first few metres of verge.
            dx *= taper((4.2 - distance) / 3.4)
        # The cap already agrees with the native vertices. Sampling just inside
        # it avoids roundoff where a horizontal plane grazes its last triangle.
        return dx * taper((self.end - s) / .035) * (s >= self.start)

    def local(self, flat):
        edits = {}
        for name in (ROAD, *SHOULDERS, *[n for n in flat.nodes if n.startswith(
                ("1GRASS_kominoge_verge_", "1GRASS_t04b_grade_", "G03_surf_kominoge_", "G04_kominoge_"))]):
            vertices, faces = mesh(flat, name)
            used = np.unique(faces)
            s = self.station(vertices[used].astype(float))
            used = used[(s >= self.start) & (s <= self.end + .003)]
            if not len(used):
                continue
            v = vertices[used].astype(float)
            s = self.station(v)
            dx = self.offset(v, name)
            v[:, 0] += dx
            v[:, 2] -= dx * self.skew
            if name in (ROAD, *SHOULDERS):
                # Follow the same crossfall on the displaced surface, even where
                # the widening extends beyond the old outermost triangle.
                slope = np.interp(v[:, 0], self.cap[:, 0], np.gradient(self.cap[:, 1], self.cap[:, 0]))
                v[:, 1] += dx * slope
                v[:, 6] = v[:, 0] / 4.
                v[:, 7] = 1. + v[:, 2] / 4.
                if name in SHOULDERS:
                    side = 0 if name == SHOULDERS[0] else -1
                    # The native gutter lip is level with the asphalt at the join.
                    lip = self.cap[side]
                    neighbor = self.cap[1 if side == 0 else -2]
                    dy_dx = (lip[1] - neighbor[1]) / (lip[0] - neighbor[0])
                    at_cap = lip[1] + (v[:, 0] - lip[0]) * dy_dx
                    if side == -1:
                        at_cap += .009
                    v[:, 1] += taper((s - self.end + 3.) / 3.) * (at_cap - .074*(s-self.end) - v[:, 1])
            result = vertices.copy()
            result[used] = v
            if name == ROAD:
                result, faces = self.join_cap(result, faces)
                self.road = result, faces
            if not np.array_equal(result, vertices):
                edits[name] = payload(flat, name, result, faces)
        edits.update(self.paint(flat))
        return edits, {}

    def join_cap(self, vertices, faces):
        # The native cap has five points, including the crown. Its raised centre
        # must be a vertex on both surfaces. An unsplit triangle cuts through it.
        # Select the last complete east-west row using the source grid UV. XY may
        # already have shifted slightly since this row was tessellated.
        cut = self.cap[0, 2] - 1.58
        src, original = self.source_road
        source_z = src[original, 2]
        rows = np.unique(source_z[(source_z > cut-.8) & (source_z < cut+.1)])
        row = max(z for z in rows if not ((source_z.min(1) < z) & (source_z.max(1) > z)).any())
        keep = faces[source_z.min(1) < row]
        start_ids = np.unique(keep[src[keep, 2] == row])
        _, unique = np.unique(vertices[start_ids,:3],axis=0,return_index=True)
        front = start_ids[unique]
        front = front[np.argsort(vertices[front,0])]
        new = vertices.copy()
        cap = self.native[-5:][::-1].copy()
        cap[:,6:8] = cap[:,[0,2]] / 4. + [0.,1.]
        cap[:,8:] = vertices[front[[0]],8:]
        ids = np.arange(len(new),len(new)+len(cap))
        # Triangulate monotone rows from west to east. Shared cap coordinates
        # and heights are copied as float32 records straight from the native KN5.
        across = [np.linspace(0.,1.,len(cap)), (new[front,0]-new[front[0],0])/(new[front[-1],0]-new[front[0],0])]
        extra = []
        i = j = 0
        while i+1 < len(front) or j+1 < len(ids):
            if j+1 < len(ids) and (i+1 == len(front) or across[0][j+1] <= across[1][i+1]):
                extra.append((front[i],ids[j],ids[j+1]))
                j += 1
            else:
                extra.append((front[i],ids[j],front[i+1]))
                i += 1
        return np.vstack([new,cap]), np.vstack([keep,extra]).astype('<u2')

    def cap_rims(self, side):
        inset = {0: .30, 2: 0., 4: -.30}[side]
        x = self.cap[side, 0] + (inset + np.array([-.075, .075])) / np.sqrt(1.+self.skew**2)
        return np.c_[x, self.end - self.skew * (x - self.origin[0])]

    def paint(self, flat):
        # Cut on a common row of the original paint grid, away from the island.
        start = 2328.75
        local, faces = self.road
        native = self.native
        triangles = np.concatenate([local[faces][:, :, :3], native[self.native_faces][:, :, :3]])
        triangles = triangles[(triangles[:, :, 2].max(1) >= start-.5) &
                              (triangles[:, :, 2].min(1) <= self.end+2.)]
        vertices = triangles.reshape(-1, 3).astype(float)
        indices = np.arange(len(vertices)).reshape(-1, 3)
        ground = Height(kn5_patch.world_vertices(vertices)[indices])
        z = np.arange(start-.25, self.end+1.6, .025)
        edges = trace(vertices, indices, z)
        output = {}
        for name, sides in ((WHITE, (0, 4)), (ORANGE, (2,))):
            v, f = mesh(flat, name)
            stations = v[f, 2]
            if np.any((stations.min(1) < start) & (stations.max(1) > start)):
                raise ValueError("既存塗装の面が開始断面を横切っています")
            keep = f[stations.min(1) < start]
            retained, inv = np.unique(keep, return_inverse=True)
            data, faces_out = [v[retained]], [inv.reshape(-1, 3)]
            original_row = np.unique(v[keep][v[keep, 2] == start, :3], axis=0)
            for side in sides:
                cap = self.cap_rims(side)
                center = edges.mean(1) if side == 2 else edges[:, side//4]
                scale = np.sqrt(1. + np.gradient(center,z)**2)
                inset = {0: .30, 2: 0., 4: -.30}[side]
                rims = center[:, None] + scale[:, None] * (inset + np.array([-.075,.075]))
                # Each rim ends at its own point on the oblique native cap.
                zz = np.linspace([start, start], cap[:, 1], 201)
                xx = np.column_stack([np.interp(zz[:, j], z, rims[:, j]) for j in (0,1)])
                row = original_row[abs(original_row[:, 0] - xx[0].mean()) < .6]
                rim0 = row[np.argsort(row[:, 0])[[0,-1]]]
                xx += (rim0[:,0] - xx[0]) * taper(1.-(zz-start)/2.)
                xx += (cap[:,0] - xx[-1]) * taper(1.-(cap[:,1]-zz)/.75)
                x, station = xx.ravel(), zz.ravel()
                y = ground(np.c_[x,-station]) + (.009 if side == 2 else .010)
                if not np.all(np.isfinite(y[:-2])):
                    raise ValueError(f"塗り直す線の下に舗装面がありません: {np.c_[x,station][~np.isfinite(y)]}")
                y[:2] = rim0[:,1]
                # Both models reference the same native cap height at their joint.
                y[-2:] = np.interp(cap[:,0], self.cap[:,0], self.cap[:,1]) + (.009 if side == 2 else .010)
                pos = np.c_[x,y,station].astype('<f4')
                j = (2*np.arange(len(xx)-1))[:,None]
                ix = np.concatenate([j+[0,2,3],j+[0,3,1]])
                uv = pos[:,[0,2]]/4. + [0.,1.]
                normals = kn5.vertex_normals({},pos.astype(float),ix)
                faces_out.append(ix + sum(map(len,data)))
                data.append(np.c_[pos,normals,uv,kn5._tangents(pos,uv,normals,ix)])
            output[name] = payload(flat,name,np.concatenate(data),np.concatenate(faces_out))
        return output

    def green_contact(self, path):
        # On the local overlay the green strip is physical. On the native side
        # the material sits 9 mm above the gutter as a visual-only marking. Keep
        # both joins continuous by separating draw and contact in the last 3 m.
        name = SHOULDERS[1]
        tmp = path.with_suffix(".contact.tmp")
        with kn5_patch.open_flat(path) as flat:
            v, f = mesh(flat, name)
            station = self.station(v.astype(float))
            lift = .009 * taper((station - self.end + 3.) / 3.)
            changed = (lift[f] > 0.).any(1)
            used, inverse = np.unique(f[changed], return_inverse=True)
            indices = inverse.reshape(-1, 3)
            material = flat.nodes[name].material
            additions = {}
            for part, visible in (("kominoge_entry_green_finish", True),
                                  ("1ROAD_kominoge_entry_green_contact", False)):
                records = v[used].copy()
                if not visible:
                    records[:, 1] = records[:, 1].astype(float) - lift[used]
                buf = kn5._Out()
                kn5._write_mesh(buf, part, records[:, :3], records[:, 3:6], records[:, 6:8],
                                records[:, 8:], indices, material, visible)
                additions[part] = buf.b.getvalue()
            edits = {name: payload(flat, name, v, f[~changed])}
            flat.patch(tmp, edits, additions=additions)
            kn5_patch.verify_patch(flat, tmp, edits, additions=additions)
        tmp.replace(path)

    def gutters(self, flat):
        edits = {}
        self.gutter_meshes = []
        for side, letter in ((0, "L"), (-1, "R")):
            name = f"1ROAD_s1_gutter{letter}_15"
            vertices, faces = mesh(flat, name)
            rows = vertices.reshape(-1, 4, 11).astype(float)
            outer, middle, inner, bottom = (2, 1, 0, 3) if side == 0 else (1, 2, 3, 0)
            adjacent = self.native.reshape(-1, 5, 11)
            # Flatten the head of the open drain, then return to its V profile
            # once the green stripe lies wholly on the asphalt again.
            inner_lane = adjacent[:, 3 if side == 0 else 1, :3]
            rim = rows[:, inner, :3].copy()
            weight = taper((self.end + 14. - self.station(rim)) / 6.)
            slope = (rim[:, 1]-inner_lane[:, 1]) / (rim[:, 0]-inner_lane[:, 0])
            for index in (outer, middle, bottom):
                y = rim[:, 1] + slope * (rows[:, index, 0] - rim[:, 0])
                if index == bottom:
                    y -= 1.
                rows[:, index, 1] += weight * (y - rows[:, index, 1])
            out = rows.reshape(-1, 11).astype('<f4')
            edits[name] = payload(flat, name, out, faces)
            self.gutter_meshes.append(kn5_patch.world_vertices(out)[faces])
        return edits, {}

    def dress(self, flat):
        edits = {}
        pavement = kn5_patch.world_vertices(self.native)[self.native_faces]
        ground = Height(np.concatenate([pavement, *self.gutter_meshes]))
        for name in ("dress_edgeL_035_1", "dress_edgeR_035_1", "dress_edgeL_036_0",
                     "dress_edgeR_036_0", "dress_greenL_037_0", "dress_greenR_037_0", "dress_centre_021"):
            v, f = mesh(flat, name)
            rows = v.reshape(-1, 2, 11).astype(float)
            s = self.station(rows[:, 0])
            is_white = "edge" in name
            west = "L_" in name
            green = "green" in name
            if name.endswith(("036_0", "centre_021", "037_0")):
                # Both marking systems end on the same native cross-section.
                if "centre" in name:
                    rows = np.concatenate([rows, rows[-1:].copy()])
                    rows[-1, :, 7] -= .0625
                p = rows[-1, :, :3]
                p[:, 2] = self.end - self.skew * (p[:, 0] - self.origin[0])
                if "centre" in name:
                    p[:, 0] = self.origin[0] + np.array([.075, -.075]) / np.sqrt(1.+self.skew**2)
                    p[:, 2] = self.end - self.skew * (p[:, 0] - self.origin[0])
            s = self.station(rows[:, 0])
            weight = taper((self.end + 12. - s) / 12.)
            if is_white or green:
                # At the join paint is 0.30 m in from the pavement. The eastern
                # green stripe begins outside the asphalt; the western one tapers in.
                if is_white:
                    target = self.cap[0 if west else -1, 0] + ((.30 if west else -.30)
                             + np.array([.075, -.075])) / np.sqrt(1.+self.skew**2)
                elif west:
                    target = np.repeat(self.cap[0, 0], 2)
                else:
                    target = self.cap[-1, 0] + np.array([.60, 0.]) / np.sqrt(1.+self.skew**2)
                # Use the southern edge offset of the source paint in each row's
                # own coordinate frame, so its tangent stays parallel to the road.
                ref = ("dress_edge" + ("L" if west else "R") + "_036_0") if is_white else name
                rv, _ = mesh(flat, ref)
                origin = rv[-2:, 0].astype(float)
                dx = weight[:, None] * (target - origin)
                rows[:, :, 0] += dx
                rows[:, :, 2] -= dx * self.skew
            active = weight > 0
            p = rows[active].reshape(-1, 11).copy()
            h = ground(np.c_[p[:, 0], -p[:, 2]])
            # Paint cap corners may round just across the native end row. The cap
            # has two affine crossfalls that can be continued across its gutter.
            bad = ~np.isfinite(h)
            if bad.any():
                x = p[bad, 0]
                c = self.cap
                slopes = np.diff(c[:, 1]) / np.diff(c[:, 0])
                i = np.clip(np.searchsorted(c[:, 0], x) - 1, 0, 3)
                if np.any(abs(self.station(p[bad]) - self.end) > .03):
                    # The easternmost green edge rests exactly on the outer lip.
                    # Sample 2 mm towards its interior for a boundary-rounding miss.
                    sample = np.c_[x - .002, -p[bad, 2]]
                    inside = ground(sample)
                else:
                    inside = np.full(len(x), np.nan)
                cap_y = c[i, 1] + (x-c[i, 0])*slopes[i] - .074*(self.station(p[bad])-self.end)
                if np.any(~np.isfinite(inside) & (abs(self.station(p[bad])-self.end) > .03)):
                    raise ValueError(f"路側帯を支える地面がありません: {name}")
                h[bad] = np.where(np.isfinite(inside), inside, cap_y)
            lift = .013
            if is_white or 'centre' in name:
                lift -= (.003 if is_white else .004) * taper((self.end + .5 - self.station(p)) / .5)
            if green:
                lift = .009 + .004 * taper((self.station(p)-self.end)/1.)
            original_y = p[:, 1].copy()
            blend = taper((self.end + 12. - self.station(p)) / 1.)
            p[:, 1] = original_y + blend * (h + lift - original_y)
            rows[active] = p.reshape(-1, 2, 11)
            if name.endswith("036_0") or 'centre' in name:
                # The original 4 m native section is dashed. Restore the missing
                # spans using the same two strips as its continuous southern neighbor.
                j = 2*np.arange(len(rows)-1)[:, None]
                f = np.concatenate([j+[0, 2, 3], j+[0, 3, 1]]).astype('<u2')
            if name.endswith(("036_0", "centre_021")):
                side = 2 if "centre" in name else (0 if west else 4)
                cap = self.cap_rims(side)[::-1]
                rows[-1, :, 0] = cap[:, 0]
                rows[-1, :, 2] = cap[:, 1]
                rows[-1, :, 1] = np.interp(cap[:,0], self.cap[:,0], self.cap[:,1]) + (.009 if side == 2 else .010)
            if name == "dress_greenL_037_0":
                f = f[~((f == 2*len(rows)-2).any(1) & (f == 2*len(rows)-1).any(1))]
            edits[name] = payload(flat, name, rows.reshape(-1, 11), f)
        return edits, {}


def assemble_south_entry(track, output):
    from .kominoge_entry_asphalt import update_asphalt
    from .kominoge_entry_ground import update_entry_ground
    from .kominoge_entry_paint import update_paint_textures
    track, output = Path(track).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(track):
        raise ValueError(f"新規の試し版出力先を指定してください: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="w06_pending_", dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        out = stage / "yabitsu"
        clone_tree(track, out)
        with kn5_patch.open_flat(track / MODEL) as local, kn5_patch.open_flat(track / MAIN) as main:
            geometry = SouthEntry(local, main)
            for file, edits in ((MODEL, geometry.local), (MAIN, geometry.gutters), (DRESS, geometry.dress)):
                patch(track / file, out / file, edits)
        update_asphalt(out)
        update_paint_textures(out)
        update_entry_ground(out, track)
        geometry.green_contact(out / MODEL)
        stage.rename(output)
    return output
