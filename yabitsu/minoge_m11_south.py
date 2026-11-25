"""蓑毛南側。刈り込んだ庭木、東の石垣、南の農家と路肩を写真に合わせる。"""
import json
from dataclasses import replace

import numpy as np
import shapely

from . import kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, source_placements, terrain_kind
from .minoge_m07_stage import transform_parts
from .minoge_m10_west import retaining, update_file
from .town import grid_drape

BASE = WORK / "build_m10.final"
FARM = "m03_g862_m1496"


def remove_old(track, layout):
    yard = layout.at(-1.69, 5.53)[0]

    def change(flat):
        masks = {}
        counts = {}
        for name, expected in (("m10_west_m04_bark", 104), ("m10_west_m07_plaza_hedge", 324),
                               ("m10_west_m07_bank_leaf", 144), ("m10_west_m07_bank_leaf_back", 144)):
            node = flat.nodes[name]
            v, f = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(v)[f].mean(1)
            s, d = layout.coordinates(xyz[:, :2])
            shed_tree = (s > 13.35) & (s < 20.9)
            # The hedge and low clipped shrubs share the same material batches.
            # Use both the surveyed trunk position and the elevated crown bounds.
            high_tree = ((s > -5.2) & (s < 2.75) & (d < 9.) &
                         ((xyz[:, 2] > 312.15) | (np.linalg.norm(xyz[:, :2] - yard, axis=1) < .65)))
            if shed_tree.sum() != expected or high_tree.sum() != expected:
                raise ValueError(f"庭木2本をM10の材質バッチから分離できません: {name}")
            masks[name] = kn5_patch.indices_payload(flat, node, f[~(shed_tree | high_tree)])
            counts[name] = int(2*expected)
        # Three flat-backed lobes project in front of the continuous M06 masonry.
        name = "hk_m10_east_border_m10_east_weathered_rock"
        masks[name] = b""
        counts[name] = flat.nodes[name].index_count // 3
        # The parking curb shares a node with the red-roof garden retaining wall.
        for name in ("m10_west_m04_material_149", "m10_west_m04_material_149_back"):
            node = flat.nodes[name]
            v, f = node.mesh(flat.data)
            s, _ = layout.coordinates(kn5_patch.world_vertices(v)[f].mean(1)[:, :2])
            mask = (s > -70.1) & (s < -60.)
            if not mask.any():
                raise ValueError("南の砂利際の旧縁石を特定できません")
            masks[name] = kn5_patch.indices_payload(flat, node, f[~mask])
            counts[name] = int(mask.sum())
        return masks, counts

    return update_file(track / MODEL, change)


def trimmed_tree(parts, root, *, height, radius, lean, rng):
    """折れ曲がる幹と大小の枝に、既存の透過した葉を立体的に分散する。"""
    root = np.asarray(root)
    lean = np.asarray(lean)
    mid = root + np.r_[lean * .47, height * .37]
    fork = root + np.r_[lean, height * .64]
    parts.cyl("m04_bark", root, mid, .038*height, seg=8)
    parts.cyl("m04_bark", mid, fork, .027*height, seg=7)
    start = rng.uniform(0., 2*np.pi)
    for i in range(11):
        angle = start + i * 2.39996
        radial = np.array([np.cos(angle), np.sin(angle)])
        z = height * (.60 + .31*(i/10) + rng.uniform(-.024, .024))
        reach = radius * (.78 - .43*(i/10)) * rng.uniform(.79, 1.15)
        end = root + np.r_[lean + reach*radial, z]
        joint = mid + (fork-mid) * min(1., .3 + i*.085)
        elbow = .45*joint + .55*end - [0., 0., .075*height]
        parts.cyl("m04_bark", joint, elbow, .015*height, seg=6)
        parts.cyl("m04_bark", elbow, end, .011*height, seg=5)
        for turn in (-1, 0, 1):
            wing = radial[[1, 0]] * [-1, 1] * turn * radius*.20
            center = end + np.r_[wing + radial*radius*.12, (.05 + .024*(turn==0))*height]
            spread = radius * np.array([.32, .33, .24]) * rng.uniform(.85, 1.17)
            for quad, _, uv in leaf_cluster(center, spread, rng, 6):
                parts.quad("m04_material_172", quad, uv)


def ground_height(track, layout):
    surfaces, _ = read_surfaces(track, layout)
    triangles = list(surfaces.values())
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if name.startswith(tuple(f"{kind}_m{v:02}_" for kind in ("1GRASS", "1ROAD") for v in (7, 8, 9, 10))):
                verts, faces = node.mesh(flat.data)
                triangles.append(kn5_patch.world_vertices(verts)[faces])
    return Height(np.concatenate(triangles))


def replace_ground(track, area):
    # House terraces overlap the older side stub in a small corner.
    # Keep the running lane, gutter, and all terrain outside the cut.
    for filename in (MAIN, MODEL):
        def change(flat):
            edits, counts = {}, {}
            for name, node in flat.nodes.items():
                if not node.sphere or not circle_hits(node.sphere, area.bounds):
                    continue
                if not (terrain_kind(name) in ("parcels", "terrain") or
                        name.startswith(("1GRASS_m", "1ROAD_m10_"))):
                    continue
                v, f = node.mesh(flat.data)
                nv, nf, detail = clip_triangles(v, f, area)
                if detail["removed_triangles"] or detail["clipped_triangles"]:
                    edits[name] = kn5_patch.indices_payload(flat, node, nf, nv)
                    counts[name] = detail
            return edits, counts
        update_file(track / filename, change)


def drape(manifest, group, name, poly, height, material, cell):
    triangles = []
    for i, (v, f, uv) in enumerate(grid_drape(poly, height, cell=cell, uv_scale=2.8)):
        if not np.isfinite(v).all():
            raise ValueError(f"{name} の地表に欠けがあります")
        manifest.add_mesh(group, f"1GRASS_m11_south_{name}_{i}", v, f, uv, material)
        triangles.append(v[f])
    return triangles


def orient_farm(track, manifest, group, objects, old_floor):
    obj = objects[FARM]
    # Positions of the ridge ends triangulated in south_red_front and m05_01_b.
    # Its length differs from the approved roof. Keep the rigid mesh, align
    # its axis and leave clearance between its eaves and the two adjacent roofs.
    measured = np.array([[864.355, -1500.173, 307.158], [862.903, -1493.569, 307.177]])
    reference = np.array([861.548, -1496.093, 308.453])
    angle = np.radians(-89.44)
    co, si = np.cos(angle), np.sin(angle)
    rotation = np.array([[co,-si,0.], [si,co,0.], [0.,0.,1.]])
    destination = measured.mean(0) + [.8, 2.15, 0.]
    translation = destination - reference @ rotation.T
    transform = {FARM: (rotation, translation)}
    moved = replace(obj, rotation=rotation @ obj.rotation, delta=obj.delta@rotation.T+translation)
    neighbours = [objects[k] for k in ("m03_g862_m1511", "m03_g855_m1482")]
    distances = [moved.shape.distance(o.shape) for o in neighbours]
    if min(distances) < .025:
        raise ValueError("農家の屋根が隣棟に干渉します")
    foundation = shapely.union_all([p for p, _ in moved.bases()]).convex_hull
    safety = shapely.union_all([shapely.union_all([p for p, _ in other.bases()]).convex_hull.buffer(.20)
                               for other in neighbours])
    # The parking's rear wall touches the northern edge of the farm earthworks.
    old_contacts = json.loads((BASE/"m10_build.json").read_text())["west"]["contacts"]
    wall = next(q for q in old_contacts if q["id"]=="m10_west_parking_back_wall")
    safety = safety.union(shapely.LineString(np.array(wall["xyz"])[:,:2]).buffer(.19))
    flat_area = foundation.buffer(.28).difference(safety)
    area = foundation.buffer(2.15).difference(safety)
    level = moved.xyz[:, 2].min() + .009
    def surface(x, y):
        xy = np.c_[x, y]
        pts = shapely.points(xy)
        previous = old_floor(xy)
        outward = shapely.distance(pts, flat_area)
        inward = shapely.distance(pts, area.boundary)
        w = np.clip(inward / np.maximum(.00001, outward+inward), 0., 1.)
        return previous + w*(level-previous)
    replace_ground(track, area)
    ground = []
    ground += drape(manifest, group, "farm_floor", flat_area,
                    lambda x,y: np.full(len(x), level), "m10_west_earth", 1.1)
    ground += drape(manifest, group, "farm_yard", area.difference(flat_area), surface,
                    "m10_west_earth", .54)
    transform_parts(track, objects, transform)
    transform_parts(track, objects, transform, night=True)
    return {"matrix": rotation.tolist(), "translation": translation.tolist()}, ground, distances


def raise_court(track, layout, manifest, group, objects, old_floor):
    """正対・南・北から見た軒角が揃う高さへ、白い小棟と土間を上げる。"""
    key = "m03_H33"
    obj = objects[key]
    shift = np.array([0.,0.,.725])
    tr = {key: (np.eye(3),shift)}
    transform_parts(track,objects,tr)
    transform_parts(track,objects,tr,night=True)
    foot = shapely.union_all([p for p,_ in obj.bases()]).convex_hull
    # Preserve the existing M10 cross-wall and handrail at the southern edge.
    support = json.loads((BASE/"m10_build.json").read_text())["west"]["contacts"]
    fixed = []
    for row in support:
        xy = np.asarray(row["xyz"])[:,:2]
        geom = shapely.MultiPoint(xy).convex_hull
        if geom.distance(foot)<4.6:
            fixed.append(geom.buffer(.38 if "retaining" in row["id"] else .34))
    for k in ("m03_H35","m03_H32"):
        fixed.append(shapely.union_all([p for p,_ in objects[k].bases()]).convex_hull.buffer(.26))
    guard = shapely.union_all(fixed)
    bench = foot.buffer(.24).difference(guard)
    # A return wall separates the low H35 yard from this apron. Give the
    # lower parcel its original height all the way up to the wall.
    distances = np.array([3.9,19.0])
    side_limit = layout.at(-16.65-.15*(distances-4.22)+.23, distances)
    upper_yard = shapely.Polygon(np.r_[side_limit,layout.at([-5.,-5.], distances[::-1])])
    bench = bench.intersection(upper_yard)
    area = foot.buffer(3.20).difference(guard).intersection(upper_yard)
    if foot.difference(bench).area > .0001:
        raise ValueError("小棟の底面と既存の塀・庭木が重なります")
    level = obj.xyz[:,2].min()+shift[2]+.01
    def design(x,y):
        xy=np.c_[x,y]
        pts=shapely.points(xy)
        old=old_floor(xy)
        inward=shapely.distance(pts,area.boundary)
        outward=shapely.distance(pts,bench)
        return old+(level-old)*np.clip(inward/np.maximum(.00001,inward+outward),0,1)
    replace_ground(track,area)
    floor = drape(manifest,group,"shed_court",bench,lambda x,y:np.full(len(x),level),"m05_apron",.72)
    floor += drape(manifest,group,"shed_apron",area.difference(bench),design,"m05_apron",.40)
    return floor,shift.tolist()


def parking_edge(track, layout, manifest, group, old_floor, gutter_tris):
    # The southern end sits just uphill of the lantern. The top is almost
    # level; the exposed height drops from 1.4 m to zero up the road.
    masonry = Parts()
    s = np.linspace(-71.85, -59.75, 45)
    bounds = layout.ribbon(-73.,-58.,3.3,7.5).bounds
    gutter_tris = gutter_tris[in_bbox(gutter_tris[:,:,:2], bounds)]
    gutter_polygon = shapely.union_all(shapely.polygons(gutter_tris[:,:,:2]))
    gutter_surface = Height(gutter_tris)
    rim_d = []
    for st in s:
        line = shapely.LineString(layout.at([st,st],[3.6,4.55]))
        ends = shapely.get_coordinates(gutter_polygon.intersection(line))
        rim_d.append(layout.coordinates(ends)[1].max())
    rim_d = np.asarray(rim_d)
    rim = layout.at(s,rim_d)
    rim_z = gutter_surface(layout.at(s,rim_d-.002))+.0007
    toe_xy = layout.at(s, rim_d+.042)
    crest_d = np.interp(s, [-71.85, -68., -64., -59.75], [4.78, 4.66, 4.47, 4.25])
    crest_xy = layout.at(s, crest_d)
    z = np.interp(s, [-71.85, -68., -64., -59.75], [303.75, 303.77, 303.80, 303.84])
    # The height at the northern return follows the pre-existing apron.
    w = np.clip((s+60.65)/.9,0.,1.)
    blend = w > 0
    z[blend] = (1-w[blend])*z[blend]+w[blend]*old_floor(crest_xy[blend])
    toe = np.c_[toe_xy, rim_z-.012]
    crest = np.c_[crest_xy, np.maximum(z, rim_z+.016)]
    retaining(masonry, "m04_material_149", toe, crest)
    back = layout.at(s, 7.05)
    area = shapely.Polygon(np.r_[crest_xy, back[::-1]])
    # Remove the M10 raised gravel sheet all the way to the physical gutter.
    # The gutter triangles themselves are preserved by replace_ground.
    full = shapely.Polygon(np.r_[layout.at(s, rim_d-.035), back[::-1]])
    replace_ground(track, full)
    # A narrow gravel toe meets the outside of the gutter and continues
    # just below the wall. The outside edge of the gutter comes from its mesh.
    extended_s = np.r_[s[0]-.022,s,s[-1]+.022]
    extended_d = np.r_[rim_d[0],rim_d,rim_d[-1]]
    toe_ground = shapely.Polygon(np.r_[layout.at(extended_s,extended_d-.035),
                                        layout.at(extended_s,extended_d+.065)[::-1]])
    toe_ground = toe_ground.difference(gutter_polygon)
    def verge(x,y):
        st,_ = layout.coordinates(np.c_[x,y])
        return np.interp(st,s,rim_z)
    tri = drape(manifest,group,"parking_toe",toe_ground,verge,"m10_west_light_gravel",.38)
    def design(x,y):
        xy = np.c_[x,y]
        st, lat = layout.coordinates(xy)
        old = old_floor(xy)
        seam = ~np.isfinite(old)
        if seam.any():
            # The old float32 M10 parcel ends precisely at station −70.20.
            old[seam] = np.nanmedian([old_floor(xy[seam]+u) for u in
                                     ([.001,0],[-.001,0],[0,.001],[0,-.001])], axis=0)
        weight = np.clip((7.05-lat)/(7.05-np.interp(st,s,crest_d)), 0., 1.)
        top = np.interp(st,s,crest[:,2])
        # At the northern end the apron already slopes across the lot.
        # Match the full cross-section, including its higher middle.
        transition = np.clip((-59.75-st)/1.10,0.,1.)
        return old + transition*weight*(top-old)
    # The long north seam crosses the short edges of the M10 triangles.
    # Their independent float32 endpoint roundings leave micron-scale gaps
    # on the cut. Extend only the final edge by 0.5 mm on the same surface.
    rim_end = layout.at(s[-1]+.0005,crest_d[-1])[0]
    back_end = layout.at(s[-1]+.0005,7.05)[0]
    plateau = shapely.Polygon(np.r_[crest_xy[:-1],rim_end[None],back_end[None],back[-2::-1]])
    tri += drape(manifest, group, "parking_crest", plateau, design, "m10_west_light_gravel", .48)
    # The side face at the southern opening returns back into the garden.
    across = np.linspace(0,1,10)
    xy = (1-across[:,None])*crest_xy[0] + across[:,None]*back[0]
    outside = xy + layout.at(s[0]-.042,5.)[0]-layout.at(s[0],5.)[0]
    outside = outside.astype("<f4").astype(float)
    bottom = np.c_[outside, old_floor(outside)-.014]
    surface = np.c_[xy, design(*xy.T)]
    face = np.array([toe[0],bottom[0],surface[0]])
    masonry.tri("m04_material_149",face,[[0,0],[.2,0],[.2,1]])
    masonry.tri("m04_material_149",face[::-1],[[.2,1],[.2,0],[0,0]])
    retaining(masonry, "m04_material_149", bottom, surface)
    # This sloping stone face is the exposed ground between the gravel toe
    # and upper yard. Preserve its physics and include it in height sampling.
    for _,v,f,uv,material,_ in masonry.items("parking_batter",""):
        manifest.add_mesh(group,"1WALL_m11_south_parking_masonry",v,f,uv,material)
        tri.extend([v[f[:,[0,1,2]]],v[f[:,[0,2,3]]]])
    return tri, [{"id":"m11_south_parking_retainer","xyz":toe.tolist()},
                 {"id":"m11_south_parking_return","xyz":bottom.tolist()}]


def add_lantern(parts, layout, objects, manifest, group, floor, contacts):
    prototype = objects["terminal_lantern"]
    center = layout.at(-72.37, 4.73)[0]
    bottom = prototype.xyz[:, 2].min()
    src = (prototype.xyz.max(0)+prototype.xyz.min(0))*.5
    base = prototype.xyz[prototype.xyz[:,2] < bottom+.004]
    feet_xy = base[:, :2]-src[:2]+center
    # The site slopes toward the driveway. Bed each edge of the lower plinth
    # on its actual ground height, retaining the form of the upper lantern.
    level = float(np.median(floor(feet_xy))) - .012
    for i, (meta, v, f) in enumerate(prototype.parts):
        xyz = prototype.vertices(v)
        xy = xyz[:, :2]-src[:2]+center
        dz = xyz[:,2]-bottom
        z = level + dz
        foot = dz < .004
        z[foot] = floor(xy[foot])-.015
        mat = "m07_bank_rock" if meta["material"].endswith("stone") else "m02_concrete"
        manifest.add_mesh(group, f"m11_south_farm_lantern_{i}", np.c_[xy,z], f, v[:,3:5], mat)
    contacts.append({"id":"m11_south_farm_lantern","xyz":np.c_[feet_xy, floor(feet_xy)-.015].tolist()})


def apply(track, layout, manifest, group):
    objects = source_placements(json.loads((BASE/"m10_placement.json").read_text()))
    original = ground_height(track, layout)
    removed = remove_old(track, layout)
    transform, farm, distances = orient_farm(track, manifest, group, objects, original)
    garden = Parts()
    court, shift = raise_court(track, layout, manifest, group, objects, original)
    gutter = read_surfaces(track,layout)[0]["gutter"]
    edge, contacts = parking_edge(track, layout, manifest, group, original, gutter)
    patches = Height(np.concatenate(farm+edge+court))
    def floor(xy):
        z = patches(np.atleast_2d(xy))
        return np.where(np.isfinite(z), z, original(np.atleast_2d(xy)))

    rng = np.random.default_rng(431103)
    xy = layout.at(17.3,5.30)[0]
    root = np.r_[xy, floor(xy)[0]-.018]
    # yard26 shows a low leaning trunk toward the southern side of the roof.
    along = layout.at(17.8,5.30)[0] - layout.at(17.3,5.30)[0]
    trimmed_tree(garden, root, height=3.85, radius=1.85, lean=-1.9*along, rng=rng)
    contacts.append({"id":"m11_south_clipped_shed_tree","xyz":[root.tolist()]})
    # In geom35_2 the shrubs hide the north side of the white shed. In the
    # opposite shot the small trees end alongside its corner, clear of the door.
    for i,(s,d,h,r) in enumerate([(-11.2,9.0,2.55,.73),(-10.9,10.25,3.20,.87),(-10.35,11.3,2.86,.74)]):
        xy = layout.at(s,d)[0]
        root = np.r_[xy,floor(xy)[0]-.018]
        trimmed_tree(garden,root,height=h,radius=r,lean=[.10,.04],rng=rng)
        contacts.append({"id":f"m11_south_shed_shrub_{i}","xyz":[root.tolist()]})
    add_lantern(garden, layout, objects, manifest, group, floor, contacts)
    # south_red_front, south_red_twin and both downhill shots show a garden
    # hedge at the entrance and two broadleaf trees in front of the red roof.
    for i,(s,d,h,r) in enumerate([(-68.03,7.19,3.72,1.34),(-75.9,7.45,3.80,1.24),(-83.6,7.6,3.3,1.16)]):
        xy = layout.at(s,d)[0]
        root = np.r_[xy,floor(xy)[0]-.018]
        trimmed_tree(garden, root, height=h, radius=r, lean=[.08,-.14], rng=rng)
        contacts.append({"id":f"m11_south_farm_tree_{i}","xyz":[root.tolist()]})
    for i, s in enumerate(np.arange(-82.15,-76.8,.86)):
        xy = layout.at(s,6.75)[0]
        z = floor(xy)[0]
        root = np.r_[xy,z-.018]
        garden.cyl("m04_bark",root,np.r_[xy,z+.65],.035,seg=5)
        for center in [np.r_[xy,z+.59],np.r_[xy,z+.91]]:
            for v,_,uv in leaf_cluster(center, [.64,.47,.29],rng,9):
                garden.quad("m07_bank_leaf",v,uv)
        contacts.append({"id":f"m11_south_farm_hedge_{i}","xyz":[root.tolist()]})
    for name,v,f,uv,mat,_ in garden.items("m11_south",""):
        manifest.add_mesh(group,name,v,f,uv,mat)
    return {"placement_transforms":{FARM:transform}, "placement_shifts":{"m03_H33":shift}, "contacts":contacts, "removed_triangles":removed,
            "removed_contact_ids":["m10_west_shed_garden_tree","m10_west_yard_garden_tree",
                                   "m10_west_parking_curb",*[f"m10_east_outcrop_{i}" for i in range(3)]],
            "farm_neighbour_eave_clearance_m":distances,
            "roof_survey_s2_m":[-79.367,-72.609],"roof_survey_lateral_m":[17.472,17.776],
            "roof_ray_errors_m":[.161,.278],"lantern_survey_s2_lateral_m":[-72.376,4.726]}
