"""壁の裾、製材所の造成面、湖岸を、既存の地形と連続する面に直す。"""
from io import BytesIO

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon
from PIL import Image
from scipy.spatial import cKDTree

from . import geo, kn5_patch
from .kitahara_k02_infra import _along_wall, _cap_height, _path_lattice
from .kitahara_k02_scene import GROUND_PREFIX, MODEL, START, Surfaces
from .kitahara_k04_layout import GROUP, SOURCE
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t04_placement import Height
from .minoge_m04_remove import scoped_clips
from .kominoge_split import taper
from .town import grid_drape
from .s1_roadside import read_json
from . import config


def nodes(path, predicate):
    with kn5_patch.open_flat(path) as flat:
        for name, node in flat.nodes.items():
            if node.sphere and predicate(name):
                v, f = node.mesh(flat.data)
                yield name, kn5_patch.world_vertices(v), f, np.asarray(v[:, 6:8])


def walk_height():
    prefixes = ("1ROAD_k02_right_walk_0", "1ROAD_k02_left_drain", "1ROAD_k02_bridge_left_edge",
                "k02_route64_walk_", "k02_route64_drain_")
    return Height(np.concatenate([v[f] for _, v, f, _ in nodes(SOURCE / MODEL, lambda n: n.startswith(prefixes)
                                                                and not n.endswith("_back"))]))


def taper_xy(area, xy, blend):
    return taper(shapely.distance(shapely.points(xy), area.boundary) / blend)


def base_points(parts, margin=.055):
    v = np.concatenate([x[:, :3] for _, x, _ in parts])
    return np.unique(v[v[:, 2] <= v[:, 2].min() + margin], axis=0)


class Ground:
    def __init__(self, layout, manifest):
        self.layout = layout
        self.manifest = manifest
        self.original = Surfaces(SOURCE, layout)
        self.walk = walk_height()
        self.areas = []
        self.triangles = []
        self.grading = {}
        self.water_area = layout.ribbon(29503, 29742, -95, -5, step=1.3)
        self.water_bounds = self.water_area.bounds

    def before(self, xy):
        return self.original.ground_z(*np.asarray(xy).T)

    def base(self, xy):
        xy = np.atleast_2d(xy)
        h = self.before(xy)
        if self.triangles:
            revised = self.height(xy)
            h = np.where(np.isfinite(revised), revised, h)
        return h

    def sample(self, x, y):
        xy = np.column_stack((np.ravel(x), np.ravel(y)))
        ground = self.base(xy)
        pavement = self.walk(xy)
        return np.fmax(ground, pavement).reshape(np.shape(np.atleast_1d(x)))

    def add(self, key, area, level, *, cell=1.0, material="k04_ground", cut=True):
        area = area.buffer(0)
        if area.is_empty:
            return
        for index, (v, f, uv) in enumerate(grid_drape(area, lambda x, y: level(np.c_[x, y]), cell=cell)):
            if not np.isfinite(v).all():
                raise ValueError(f"{key}: 地表の高さが不明")
            self.triangles.append(v[f])
            self.manifest.add_mesh(GROUP, f"1GRASS_k04_{key}_{index:02}", v, f, uv, material,
                                   cast_shadows=False)
        self.height = Height(np.concatenate(self.triangles))
        if cut:
            self.areas.append(area)
        self.grading[key] = round(float(area.area), 3)

    def wall_rows(self):
        for key, row in self.layout.alignment["walls"].items():
            yield key, {**row, **self.layout.design["wall_profile_changes"].get(key, {})}
        ref = self.layout.rows["wall_west_end"]
        params = np.asarray([(*geo.to_local(r["lat"], r["lon"]), r["wall_height_m"])
                             for r in ref["wall_footline"]])
        s, d = self.layout.coordinates(params[:, :2])
        index = np.argsort(s)
        pairs = np.c_[s[index], np.minimum(params[index, 2], 2.65)].tolist()
        pairs.insert(0, [29842.46, 1.78])
        pairs.insert(1, [29849., 1.80])
        pairs.extend([[29898.5, 2.45], [29901.6, 2.56]])
        yield "left_before_junction", {"side": 1, "edge_extra_m": .57, "floor_delta_m": -.02,
                                       "batter": .27, "profile_s_height_m": pairs}

    def walls(self):
        profiles = {}
        layout = self.layout
        for key, row in self.wall_rows():
            axis, heights = np.asarray(row["profile_s_height_m"]).T
            a, b = axis[[0, -1]]
            side, batter = row["side"], row["batter"]
            corrected = key in layout.design["wall_profile_changes"] or key == "left_before_junction"
            s = np.unique(np.r_[axis, layout.samples(a, b, .86)])
            h = np.interp(s, axis, heights)
            road = self.original.edge_z(s, side)
            x = layout.width(s, side) + row["edge_extra_m"]
            if key == "left_before_junction":
                x += 2.95*taper((s-29889.)/12.6)
            xy = layout.at(s, side * x)
            toe = road + row["floor_delta_m"]
            if not corrected:
                toe = self.sample(*xy.T)
                h = np.clip(road + row["floor_delta_m"] + h - toe, .115, 3.25)
            crest = toe + h
            if corrected:
                width = layout.width(s, side)
                walk = layout.walk_width(s) if side < 0 else np.full_like(s,.23)
                inner = np.minimum(width + walk - .23, x - .32)
                outer = x + batter*h + (6.4 if side < 0 else 4.5)
                toe_fn = lambda t: np.interp(t, s, x)
                crest_fn = lambda t: np.interp(t, s, x + batter*h + .10)

                def ribbon(lo, hi):
                    left = lambda t: side*lo(t)
                    right = lambda t: side*hi(t)
                    return layout.ribbon(a,b,*(right,left) if side < 0 else (left,right), step=.34)

                inner_fn = lambda t: np.interp(t,s,inner)
                outer_fn = lambda t: np.interp(t,s,outer)
                area = ribbon(inner_fn, outer_fn)
                near = ribbon(inner_fn, lambda t: toe_fn(t) + .24)
                far = ribbon(crest_fn, outer_fn)
                pave = road + (layout.walk_step(s)-walk*.013-.023 if side < 0 else -.033)

                def near_level(points):
                    t, d = layout.coordinates(points)
                    ramp = np.clip((np.abs(d) - inner_fn(t))/np.maximum(toe_fn(t)-inner_fn(t),.1),0,1)
                    floor = np.interp(t,s,pave)
                    return floor*(1-ramp) + np.interp(t,s,toe)*ramp

                def far_level(points):
                    t, d = layout.coordinates(points)
                    distance = np.maximum(np.abs(d) - crest_fn(t), 0.)
                    original = self.before(points)
                    fade = taper(distance / (6.0 if side < 0 else 4.1))
                    top = np.interp(t, s, crest) - .017
                    rise = np.clip(original - top, -.1, distance*.58)
                    return (top + rise) * (1-fade) + original * fade

                self.add(key + "_toe", near, near_level, cell=.43, material="k04_walk", cut=False)
                self.add(key + "_crest", far, far_level, cell=.78, cut=False)
                self.areas.append(area)
            # Preserve the K01 construction and only supply the surveyed section.
            ident, style = layout.design["wall_styles"].get(key, ("wall_west_end", "brown"))
            profiles[ident] = {"xy": xy, "base": toe - .025, "height": h + .025, "style": style,
                               "side": "L" if side > 0 else "R", "batter": batter, "station": s,
                               "toe": toe, "crest": crest}
        town = read_json(config.DATA_MANUAL / "s5_kitahara.json")
        original, axis = _path_lattice(town)
        p, _, normal = _along_wall(axis, original)
        spec = layout.alignment["junction"]["front_wall"]
        toe = original + normal * np.interp(p, *np.asarray(spec["shift_profile_s_m"]).T)[:, None]
        with kn5_patch.open_flat(SOURCE / MODEL) as flat:
            node = flat.nodes["k02_intersection_wall_front"]
            raw, faces = node.mesh(flat.data)
            mesh = kn5_patch.world_vertices(raw)[faces]
        cap = _cap_height(toe + normal * (spec["top_batter_m"] + .03), mesh)
        floor = self.sample(*toe.T)
        candidates = np.concatenate([v[f] for _, v, f, _ in nodes(SOURCE / MODEL,
                                      lambda n: n.startswith("k02_route64_walk_") and not n.endswith("_back"))])
        walk_area = shapely.union_all(shapely.polygons(candidates[:, :, :2])).buffer(.044)
        walkway = Height(candidates)
        # Take the pavement's original Z along the outer boundary and
        # interpolate over the narrow join to the wall's face.
        walk_corners = candidates.reshape(-1,3)
        nearest = cKDTree(walk_corners[:,:2])
        def smooth_walk(points):
            dist, ix = nearest.query(points, k=6)
            weight = 1 / np.maximum(dist, .04)**2
            return np.sum(walk_corners[ix,2]*weight,axis=1) / np.sum(weight,axis=1) + .007
        self.add("junction_walk", walk_area, smooth_walk, cell=.46, material="k04_walk")
        floor = np.fmax(self.base(toe), walkway(toe))
        profiles["wall_junction_front"] = {"xy": toe, "base": floor - .025,
                                            "height": np.clip(cap-floor, 1.65, 2.52) + .025,
                                            "style": "brown", "side": "L", "batter": .22,
                                            "toe": floor, "crest": cap}
        return profiles

    def sawmill(self, grouped):
        layout = self.layout
        pads, contacts = [], {}
        for row in layout.assets["around"]["objects"]:
            if not row["placed"]:
                continue
            name = row["id"]
            if name == "yard_post" or name.startswith("yard_tree") or name in ("yard_border", "yard_board"):
                continue
            foot = base_points(grouped[name])
            plan = MultiPoint(foot[:, :2]).convex_hull.buffer(.23)
            desired = np.median(foot[:, 2]) + .018
            pads.append((plan, desired, name))
            contacts[name] = [float(self.before(foot[:, :2]).min()), float(self.before(foot[:, :2]).max()),
                              float(desired)]
        apron = layout.yard.intersection(layout.ribbon(29826, 29892.5, -52, -5.05))
        entrances = layout.assets["around"]["ground_handoff"]["polygon_lat_lon"]
        apron = apron.union(Polygon(np.column_stack(geo.to_local(*np.asarray(entrances).T))))
        hard = shapely.union_all([p for p, _, _ in pads]).buffer(2.8)
        cut = apron.buffer(.3).union(hard)
        cut = cut.difference(layout.ribbon(29814, 29897, -4.94, 3.9))
        cut = cut.difference(layout.protected)

        def grade(xy):
            old = self.before(xy)
            st, d = layout.coordinates(xy)
            weight = shapely.intersects_xy(apron, *xy.T) * taper_xy(apron, xy, 2.8)
            yard_z = self.original.edge_z(st, -1) + .06 + np.maximum(-d - 5., 0.) * .018
            old = old + weight * (yard_z - old)
            distance = np.stack([shapely.distance(shapely.points(xy), pad) for pad, _, _ in pads])
            closest = distance.argmin(axis=0)
            least = distance.min(axis=0)
            supports = np.asarray([z for _, z, _ in pads])[closest]
            return old + taper((2.65-least)/2.65) * (supports - old)

        rear = next(p for p, _, ident in pads if ident == "kh_back_store").buffer(.75)
        self.add("mill_grade", cut.difference(rear), grade, cell=.83, material="k04_gravel")
        self.add("mill_store_grade", cut.intersection(rear), grade, cell=.29, material="k04_gravel")
        return contacts, shapely.union_all([p.buffer(1.0) for p, _, _ in pads]).union(apron.buffer(.6))

    def shore(self):
        layout = self.layout
        for i, (a, b, inside, outside) in enumerate(((29517., 29572., 10., 64.),
                                                       (29672., 29713., 13., 58.))):
            area = layout.ribbon(a, b, -outside, -inside, step=1.)
            def soften(xy):
                s, d = layout.coordinates(xy)
                z = self.before(xy)
                taps = np.array([[-2.5, -2.5], [-2.5, 2.5], [2.5, -2.5], [2.5, 2.5]])
                samples = self.before((xy[:, None, :] + taps).reshape(-1, 2)).reshape(-1, 4)
                weight = taper_xy(area, xy, 4.0)
                return z + weight * np.clip(samples.mean(1) - z, -1.30, 1.24)
            self.add(f"shore_{i}", area, soften, cell=2.2)

    def terrain_edits(self, flat):
        area = shapely.union_all(self.areas)
        candidates = [node for node in flat.nodes.values() if node.sphere and node.name.startswith(GROUND_PREFIX)
                      and circle_hits(node.sphere, area.bounds)]
        return scoped_clips(flat, candidates, area)

    def recolor_water(self, flat, path):
        from .kominoge_stage import clip_triangles
        edits = {}
        water = self.water_area
        for name, node in flat.nodes.items():
            if not name.startswith(("lake_", "k02_miyagase_water_")) or name.endswith("_back"):
                continue
            vr, f = node.mesh(flat.data)
            if path == MODEL:
                # All K02 infills are already limited to the two inlets.
                piece = vr[f].reshape(-1, 11)
                edits[name] = b""
            elif not circle_hits(node.sphere, water.bounds):
                continue
            else:
                # Only inside fragments are exported. Collect complete interior
                # triangles and intersect boundary triangles on the same plane.
                xyz = kn5_patch.world_vertices(vr)
                hit = in_bbox(xyz[f, :2], water.bounds)
                if not hit.any():
                    continue
                candidate = []
                for face in f[hit]:
                    tri = Polygon(xyz[face, :2])
                    section = tri.intersection(water)
                    if section.is_empty or section.area < 1e-6:
                        continue
                    for poly in shapely.get_parts(section):
                        if poly.geom_type != "Polygon":
                            continue
                        for t in shapely.constrained_delaunay_triangles(poly).geoms:
                            p = np.asarray(t.exterior.coords)[:3]
                            if not shapely.is_ccw(t.exterior):
                                p = p[::-1]
                            src = xyz[face, :2]
                            det = np.linalg.det((src[1:] - src[0]).T)
                            if abs(det) < 1e-10:
                                continue
                            u, v = np.linalg.solve((src[1:] - src[0]).T, (p-src[0]).T)
                            candidate.extend(np.c_[1-u-v, u, v] @ vr[face])
                if not candidate:
                    continue
                piece = np.asarray(candidate)
                v, faces, _ = clip_triangles(vr, f, water)
                edits[name] = kn5_patch.indices_payload(flat, node, faces, v)
            points = kn5_patch.world_vertices(piece)
            x0, y0, x1, y1 = self.water_bounds
            uv = (points[:, :2] - [x0, y0]) / [x1-x0, y1-y0]
            self.manifest.add_mesh(GROUP, "k04_water_" + name, points, np.arange(len(points)).reshape(-1,3),
                                   uv, "k04_water", cast_shadows=False)
        return edits


    def water_material(self):
        with kn5_patch.open_flat(SOURCE / "yabitsu_s5.kn5") as flat:
            node = flat.nodes["lake_00"]
            dds = flat.diffuse_textures[node.material]
            lo, hi = flat.texture_ranges[dds]
            with Image.open(BytesIO(flat.data[lo:hi])) as im:
                original = np.array(im.convert("RGB").resize((1,1)))[0,0].astype(float)
        x0, y0, x1, y1 = self.water_bounds
        x,y = np.meshgrid(np.linspace(x0,x1,512),np.linspace(y1,y0,512))
        xy = np.c_[x.ravel(),y.ravel()]
        distance = shapely.distance(shapely.points(xy), self.water_area.boundary)
        # Fade along the join in the existing water. At the edge by the
        # hillside, keep the local colour so the inlet reads as one surface.
        # Near the bridge the shore itself occludes the inside edge.
        weight = taper(distance/33.0).reshape(x.shape)
        color = np.asarray(self.layout.design["water_srgb"], float)
        ripple = .6*np.sin(x*1.51+y*1.7) + .48*np.sin(x*.59-y*2.2)
        rgb = original + weight[:,:,None]*(color-original) + ripple[:,:,None]
        Image.fromarray(np.clip(np.rint(rgb),0,255).astype("u1")).save(self.manifest.root / "k04_lake.png")
        self.manifest.add_material("k04_water", texture="k04_lake.png")


def export_profiles(layout, profiles):
    origin = layout.project_origin("goal")
    result = {}
    for ident, profile in profiles.items():
        row = layout.offset_point(ident)
        p0 = np.r_[row, layout.rows[ident]["anchor_elevation_m"]]
        result[ident] = {"origin": (p0 - origin).tolist(),
                         "line": np.c_[profile["xy"] - row, profile["base"] - p0[2], profile["height"]].tolist(),
                         **{key: profile[key] for key in ("style", "side", "batter")}}
    return result
