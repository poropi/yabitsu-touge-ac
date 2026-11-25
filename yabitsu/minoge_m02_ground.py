"""蓑毛の既存走行面を基準に、折り返し場と路肩・橋の沢を組み直す。"""
from pathlib import Path
import re

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import config, geo, gsi, kn5_patch, site, track
from .crosssection import Section
from .kominoge_split import RoadGround, pieces, taper
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t04_placement import Height, footprints
from .s1_roadside import read_json

REFERENCE = config.COMPARE_DIR / "minoge_bus"
WORK = REFERENCE / "integrate/work"
FORMAL = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
SURVEY = config.DATA_MANUAL / "minoge_m02_layout.json"
MAIN = "yabitsu_main.kn5"
ROAD = re.compile(r"^1ROAD_s1_\d+$")
GUTTER = re.compile(r"^1ROAD_s1_gutter[LR]_\d+$")


class Layout:
    def __init__(self, survey=SURVEY):
        self.spec = read_json(survey)
        self.s0 = track.load_bounds()["s2"][0]
        sec = Section.load_json(config.DATA_PROCESSED / "track_section.json")
        self.sec = sec
        self.road = RoadGround(sec, (sec.s >= self.s0 - 190) & (sec.s <= self.s0 + 345))
        self.arc = np.r_[0.,np.linalg.norm(np.diff(self.road.xy,axis=0),axis=1).cumsum()]
        self.features = {k: site.ll_to_xy(v) for k, v in self.spec["features"].items()}
        lo, hi = self.spec["scope_s2_m"]
        self.scope = self.ribbon(lo, hi, -85, 85)
        self.road_edges = {side: self.edges(self.samples(lo-10, hi+10), side) for side in (-1, 1)}
        self.road_area = self.ribbon(lo-8, hi+8, lambda s: -self.width(s, -1), lambda s: self.width(s, 1))
        self.gutter_area = self.ribbon(lo-8, hi+8,
                                      lambda s: -self.width(s, -1)-.60, lambda s: self.width(s, 1)+.60)
        pads = read_json(config.DATA_PROCESSED / "track_pads.json")
        self.old_pad = next(p for p in pads if p["name"] == "minoge_turnaround")
        self.houses = {p["name"]: Polygon(p["polygon"]) for p in pads if p["name"].startswith("minoge_house_")}
        self.shrine = next(Polygon(p["polygon"]) for p in pads if p["name"] == "minoge_shrine")
        self.terrace = Polygon(self.features["statue_terrace"])
        self.protected = shapely.union_all([*self.houses.values(), self.shrine])
        self.pits = np.array(self.old_pad["pit_points"])[:, :3]
        self.yard = (Polygon(self.features["turnaround"]).union(self.ribbon(66.1, 103.8, 3.35, 5.3))
                     .difference(self.road_area.buffer(.006)).difference(self.protected.difference(self.shrine)))
        self.plants = {name: Polygon(self.features[name]) for name in self.spec["vegetation"]}
        self.walls = {name: Wall(self, name, data) for name, data in self.spec["walls"].items()}

    @staticmethod
    def samples(a, b, step=.48):
        return np.linspace(a, b, max(2, 1 + int(np.ceil((b-a)/step))))

    def coordinates(self, points):
        points = np.atleast_2d(points)
        distance = shapely.line_locate_point(self.road.center,shapely.points(points))
        s = np.interp(distance,self.arc,self.road.stations)
        xy,n = self.road.frame(s)
        return s-self.s0,np.einsum("ij,ij->i",points-xy,n)

    def at(self, s, lateral=0.):
        p, n = self.road.frame(np.atleast_1d(s) + self.s0)
        return p + n * np.broadcast_to(lateral, (len(p),))[:, None]

    def width(self, s, side):
        return np.interp(np.atleast_1d(s) + self.s0, self.sec.s,
                         self.sec.hw_left if side > 0 else self.sec.hw_right)

    def edges(self, s, side):
        return self.at(s, side*self.width(s, side))

    def z(self, points):
        return self.road.z(*np.atleast_2d(points).T)

    def ribbon(self, a, b, right, left, step=.48):
        s = self.samples(a, b, step=step)
        right = self.at(s, right(s) if callable(right) else right)
        left = self.at(s, left(s) if callable(left) else left)
        return Polygon(np.r_[right, left[::-1]]).buffer(0)

    def feature_range(self, name):
        s, o = self.coordinates(self.features[name])
        return float(s.min()), float(s.max())


class Wall:
    def __init__(self, layout, name, data):
        self.a, self.b = layout.feature_range(name)
        _, o = layout.coordinates(layout.features[name])
        self.side = int(np.sign(o.mean()))
        self.offset = abs(o).mean()
        self.profile = np.array(data["height_fraction_m"]).T
        self.material = "m02_" + data["material"]
        self.line = LineString(layout.at(layout.samples(self.a, self.b), self.side*self.offset))

    def height(self, s):
        return np.interp((s-self.a)/(self.b-self.a), *self.profile)

    def batter(self, s):
        return .14 + .24*self.height(s)


class Ground:
    def __init__(self, layout, original):
        self.layout = layout
        bounds = getattr(layout, "read_scope", layout.scope).bounds
        center = np.asarray(layout.scope.centroid.coords[0])
        self.ground_nodes, land, carriageway, gutters, stubs = [], [], [], [], []
        with kn5_patch.open_flat(Path(original) / MAIN) as flat:
            for node in flat.nodes.values():
                n = node.name
                if not node.sphere or not circle_hits(node.sphere, bounds):
                    continue
                if n.startswith(("1GRASS_s1_terrain_", "1GRASS_track_mid_")):
                    out = land
                elif ROAD.fullmatch(n):
                    out = carriageway
                elif GUTTER.fullmatch(n):
                    out = gutters
                elif n.startswith("1ROAD_side_stub_"):
                    out = stubs
                else:
                    continue
                vertices, faces = node.mesh(flat.data)
                tri = kn5_patch.world_vertices(vertices)[faces]
                inside = in_bbox(tri[:, :, :2], bounds)
                if inside.any():
                    out.append(tri[inside])
                    if out is land:
                        self.ground_nodes.append(n)
        self.original = Height(np.concatenate(land))
        self.road_triangles = np.concatenate(carriageway)
        self.driving = Height(self.road_triangles)
        self.asphalt = footprints(self.road_triangles)
        self.gutters = Height(np.concatenate(gutters))
        self.stub = Height(np.concatenate(stubs))
        self.verge = Height(np.concatenate([*carriageway, *gutters, *stubs]))
        self.pavement = footprints(np.concatenate([*carriageway, *gutters]))
        self.old_yard = Polygon(layout.old_pad["polygon"])

        self.river = LineString(layout.features["water_G202"])
        at = self.river.project(Point(*layout.at(112.23)[0]))
        water_chain = np.linspace(at-31, at+30, 70)
        self.channel = LineString([self.river.interpolate(s) for s in water_chain])
        self.channel_m = np.array([0., 13., 24., 31., 39., 50., self.channel.length])
        # Grid near open water has void cells. These levels follow the neighboring
        # measured banks and the C004/D069 audited cross-sections.
        self.bed_m = np.array([317.05,316.30,315.01,314.05,313.55,312.35,311.60])
        self.dem_layers = self._dem_samplers()
        creek = self.channel.buffer(9.1, cap_style="round").intersection(layout.scope)
        wall_scope = shapely.union_all([w.line.buffer(8., cap_style="flat") for w in layout.walls.values()])
        slopes = layout.ribbon(-63, 232, -9.5, 8.9)
        self.zone = shapely.union_all([slopes, wall_scope, layout.yard.buffer(2.5),
                                      self.old_yard.buffer(1.3), layout.terrace.buffer(3.7), creek])
        self.zone = self.zone.intersection(layout.scope).difference(layout.protected)
        self.terrain_cut = self.zone.difference(self.pavement).union(
            creek.intersection(layout.ribbon(103.9,117.4,-13,13))).buffer(0)
        self.yard = layout.yard.difference(self.pavement).buffer(0)
        self.terrain_cut = self.terrain_cut.union(self.yard.difference(self.pavement))
        self.terrain_region = self.terrain_cut.difference(self.yard).difference(layout.terrace)
        self.terrace_z = self._terrace_elevations(original)
        self.center = center
        self.built_area = self.terrain_cut.union(self.yard).union(layout.terrace)

    @staticmethod
    def _dem_samplers():
        cache = gsi.TileCache(root=WORK / "gsi_tiles")
        return (gsi.DemSampler(cache, "dem1a_png", 17),
                gsi.DemSampler(gsi.TileCache(offline=True), "dem5a_png", 15))

    def _terrace_elevations(self, original):
        with kn5_patch.open_flat(Path(original) / MAIN) as flat:
            vertices, _ = flat.nodes["1WALL_s2_monuments"].mesh(flat.data)
            xyz = kn5_patch.world_vertices(vertices)
        # The model extends 30 cm below its original ground.
        levels = np.unique(np.round(xyz[:, 2], 4))
        return [float(levels[0]+.30), float(levels[1]+.30)]

    def dem(self, points):
        ll = geo.from_local(*points.T)
        best = self.dem_layers[0].sample(*ll)
        fallback = ~np.isfinite(best)
        if fallback.any():
            best[fallback] = self.dem_layers[1].sample(ll[0][fallback],ll[1][fallback])
        return best

    def road_z(self, points):
        exact = self.driving(points)
        return np.where(np.isfinite(exact), exact, self.layout.z(points))

    def yard_z(self, points):
        r = self.layout
        s, o = r.coordinates(points)
        base = site.plane_z(r.old_pad["plane"], *points.T)
        edge_o = r.width(s, 1)
        near = r.at(s, np.clip(o, edge_o, edge_o+.591))
        verge = self.verge(near)
        verge = np.where(np.isfinite(verge), verge, self.road_z(r.edges(s,1))-.025)
        blend = taper((o-edge_o-.61)/2.1)
        result = verge * (1-blend) + base * blend
        against_shrine = shapely.distance(shapely.points(points),r.shrine)
        keep_shrine = taper(1-against_shrine/.95)
        old = self.original(points)
        return result + keep_shrine*(np.where(np.isfinite(old),old,result)-result)

    def terrain_z(self, points):
        r = self.layout
        s, o = r.coordinates(points)
        side = np.where(o >= 0.,1,-1)
        hw = np.where(o >= 0., r.width(s,1), r.width(s,-1))
        road_z = self.road_z(r.at(s, side*(hw-.014)))
        old = self.original(points)
        dem = self.dem(points)
        off = abs(o)-hw
        old = np.where(np.isfinite(old), old, road_z-.07)
        dem = np.where(np.isfinite(dem), dem, old)
        result = old + np.clip(dem-old,-2.2,2.5) * taper((off-.4)/1.4)
        # Lower gutter apron to the pavement edge, then rise behind each wall.
        apron = (road_z-.065) * (1-taper((off-.61)/2.8)) + result * taper((off-.61)/2.8)
        for wall in r.walls.values():
            body = off >= wall.offset-hw+wall.batter(s)-.035
            across = taper((wall.offset+wall.batter(s)+4.4-abs(o))/4.4)
            along = taper((s-wall.a)/2.)*taper((wall.b-s)/2.)
            influence = across * along * (side == wall.side) * body
            crest = road_z-.065 + wall.height(s)
            apron += (crest-apron) * influence
        sp = shapely.points(points)
        dist = shapely.distance(sp, self.channel)
        river_s = shapely.line_locate_point(self.channel, sp)
        bed = np.interp(river_s,self.channel_m,self.bed_m)
        grade = bed + np.interp(dist, [0.,1.45,2.60,4.3,7.7,9.1], [0.,0.,.48,2.25,4.9,5.5])
        lateral = taper((9.1-dist)/3.4)
        along = taper(np.minimum(river_s,self.channel.length-river_s)/5.)
        blend = lateral*along
        apron = apron*(1-blend) + np.minimum(grade, np.where(dist<2.6,grade,dem+.35))*blend
        yard_dist = shapely.distance(sp,self.yard)
        yard_blend = taper(1-yard_dist/1.4) * (dist>8.5)
        apron += yard_blend*(self.yard_z(points)-.035-apron)
        boundary = shapely.distance(sp,self.terrain_cut.boundary)
        # Every cut boundary is fixed to the old mesh unless it is a deliberate
        # join against the unchanged gutter or the bed underneath the bridge.
        return old + (apron-old)*taper(boundary/.85)

    def ground_meshes(self):
        terrain_height = lambda x,y: self.terrain_z(np.c_[x,y])
        inner = self.terrain_region.buffer(-.43)
        fringe = self.terrain_region.difference(inner)
        yield from pieces("1GRASS_m02_verge",inner,terrain_height,0.,"m02_ground",cell=.55,uv_scale=7.)
        yield from pieces("1GRASS_m02_verge_join",fringe,terrain_height,0.,"m02_ground",cell=.16,uv_scale=7.)
        yield from pieces("1ROAD_m02_yard",self.yard,lambda x,y:self.yard_z(np.c_[x,y]),0.,
                          "m02_yard",cell=.65,uv_scale=3.2)
        yield from pieces("1GRASS_m02_statue_base",self.layout.terrace,
                          lambda x,y: self.terrace_height(np.c_[x,y]),0.,"m02_terrace",cell=.45,uv_scale=2.7)
        wet = self.channel.interpolate(4.).coords[0]
        end = self.channel.interpolate(self.channel.length-4.).coords[0]
        flow = LineString([wet, *list(self.channel.coords)[5:-5], end])
        yield from pieces("m02_water",flow.buffer(1.22,cap_style="flat"),self.water_z,0.,
                          "m02_water",cell=.70,uv_scale=2.0)

    def terrace_height(self, points):
        s, _ = self.layout.coordinates(points)
        return np.interp(s,[92.8,94.9], self.terrace_z)

    def water_z(self, x, y):
        s = shapely.line_locate_point(self.channel, shapely.points(np.c_[x,y]))
        return np.interp(s,self.channel_m,self.bed_m)+.17

    def install(self, meshes):
        ground = [v[f] for name,v,f,_,_,_ in meshes if name.startswith("1GRASS_") or name.startswith("1ROAD_m02_yard")]
        self.finished = Height(np.concatenate(ground))

    def z(self, points):
        points = np.atleast_2d(points)
        inside = shapely.covers(self.built_area, shapely.points(points))
        built = self.finished(points)
        old = self.original(points)
        default = np.where(inside & np.isfinite(built), built, old)
        return np.fmax(default, self.verge(points))
