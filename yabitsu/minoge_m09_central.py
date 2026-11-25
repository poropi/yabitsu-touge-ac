"""蓑毛の門前の植栽・掲示と広場南口。M08 の運転席と撮り足した路上3方向を基準に配置する。"""
import json
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import kn5, kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m06_audit import MODEL, read_surfaces, source_placements
from .minoge_m07_stage import transform_parts
from .minoge_m08_central import cut_ground, field_footprints, outline, surface_part

BASE = WORK / "build_m08.final"
HOUSE = "m03_H21"
TREE = "m03_g_gable_yard"
SLEEVE = "m03_g_west_return"
HEDGE = "m03_g_west_gate"


def remove_plant(track, obj):
    """合体済みの葉・幹の材質ノードから、この植栽だけの面を外す。"""
    cloud = obj.xyz
    source = cKDTree(cloud)
    path = track / MODEL
    temp = path.with_suffix(".gate-hedge.tmp")
    counts = {}
    with kn5_patch.open_flat(path) as flat:
        edits = {}
        for name, node in flat.nodes.items():
            if "m04_approved_" not in name:
                continue
            vertices, faces = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(vertices)
            use = ((xyz >= cloud.min(0)-.001) & (xyz <= cloud.max(0)+.001)).all(1)
            use[use] = source.query(xyz[use])[0] < .00017
            if not use.any():
                continue
            included = use[faces]
            if np.any(included.any(1) != included.all(1)):
                raise ValueError(f"対象外の部品と頂点を共有 {name}")
            counts[name] = int(included.all(1).sum())
            edits[name] = kn5_patch.indices_payload(flat, node, faces[~included.all(1)])
        if not sum(counts.values()):
            raise ValueError("旧・門の生け垣を最終KN5で特定できません")
        flat.patch(temp, edits)
        kn5_patch.verify_patch(flat, temp, edits)
    temp.replace(path)
    return counts


def sleeve_transform():
    # Photograph intersections for the corner at the gate, station 58.59,
    # offset 4.53. The north-facing return runs almost E–W. Fit its direction
    # and keep the gate opening within the thickness of its real pillar.
    theta = np.radians(-27.)
    co, si = np.cos(theta), np.sin(theta)
    rot = np.array([[co,-si,0.],[si,co,0.],[0.,0.,1.]])
    pivot = np.array([840.24,-1367.86,316.31])
    destination = np.array([840.49,-1368.05,316.10])
    return rot, destination - pivot @ rot.T


def lot_and_entrance(track, layout, manifest, group, objects, supports, transforms, surfaces, floor):
    house_core = shapely.union_all([p for p, z in objects[HOUSE].bases()]).convex_hull.buffer(.045)
    wall_pts = supports[SLEEVE] @ transforms[SLEEVE][0].T + transforms[SLEEVE][1]
    wall_core = shapely.MultiPoint(wall_pts[:,:2]).convex_hull.buffer(.08)
    # The two July views show paving from the gate's northern end, around the
    # pole and into the bay. An irregular pocket of soil remains at the pole.
    pavement = outline(layout, [(60.0,4.15),(66.4,4.15),(66.5,9.8),(64.0,9.0),
                                (61.25,8.45),(60.65,6.8),(61.15,5.75),(60.65,5.10)])
    # The original retaining wall slopes back from its surveyed toe. At its
    # crest the garden wall is inset by 0.2–0.6 m. Join their masonry surfaces.
    with kn5_patch.open_flat(track/MODEL) as flat:
        n = flat.nodes["1WALL_m06_m03_g_west_gatefoot"]
        v, f = n.mesh(flat.data)
        quad = kn5_patch.world_vertices(v)[f.reshape(-1,6)]
        crest = np.unique(quad[:,[2,5]].reshape(-1,3),axis=0)
        toe = np.unique(quad[:,[0,1]].reshape(-1,3),axis=0)
        stone_material = flat.materials[n.material]
    crest_s, _ = layout.coordinates(crest[:,:2])
    toe_s, _ = layout.coordinates(toe[:,:2])
    ci, ti = np.argsort(crest_s), np.argsort(toe_s)
    crest, crest_s = crest[ci], crest_s[ci]
    toe, toe_s = toe[ti], toe_s[ti]
    plaster = supports["m03_g_west_plaster"]
    wall_s, _ = layout.coordinates(plaster[:,:2])
    order = np.argsort(wall_s)
    # Stay inside the thickness of the garden wall so there is no open seam.
    ends = np.r_[crest_s[0],crest_s[(crest_s>43.26)&(crest_s<55.77)],crest_s[-1]]
    inner = layout.at(ends, np.interp(ends,[43.20,47.37,52.54,55.83],[4.41,4.79,4.75,4.63]))
    cap = shapely.Polygon(np.r_[crest[:,:2],inner[::-1]]).buffer(0)
    toe_band = shapely.Polygon(np.r_[toe[:,:2],crest[::-1,:2]]).buffer(0)
    def sill_offset(s):
        return np.interp(s,[55.94,57.60],[4.50,4.65])
    def door_area(a,b):
        axis = np.linspace(55.84,57.69,12)
        return shapely.Polygon(np.r_[layout.at(axis,sill_offset(axis)+a),
                                     layout.at(axis[::-1],sill_offset(axis[::-1])+b)]).buffer(0)
    sleeve = shapely.MultiPoint(wall_pts[:,:2]).convex_hull.buffer(.025)
    jambs = sleeve.union(objects["m03_g_west_plaster"].shape.buffer(.035))
    treads = [(door_area(a,b).difference(jambs),w) for a,b,w in
              [(-.39,-.23,.32),(-.23,-.065,.65),(-.065,.38,1.)]]
    stairs = shapely.union_all([t for t,_ in treads])
    doorstep = outline(layout, [(55.86,4.105),(60.63,4.105),(60.9,5.0),
                                (59.3,5.13),(58.1,4.86),(56.,4.47)]).difference(stairs).difference(jambs)
    stone_strip = cap.union(toe_band).union(stairs).union(doorstep)
    stone_back = cap.buffer(.25)
    region = shapely.union_all([house_core.buffer(1.55), wall_core.buffer(.82),
                                pavement.buffer(.95), stone_strip.buffer(.23)])
    protected = [field_footprints(surfaces[k], region) for k in ("road","gutter","yard")]
    protected.append(field_footprints(surfaces["photo_wall"],region).difference(stone_strip.buffer(.04)))
    for key, obj in objects.items():
        if key != HOUSE and obj.row.get("source_group") == "houses" and region.intersects(obj.shape):
            protected.extend(p.buffer(.035) for p, _ in obj.bases())
    grass = []
    for file in (MAIN, MODEL):
        with kn5_patch.open_flat(track/file) as flat:
            for n in flat.nodes.values():
                if not n.sphere or not circle_hits(n.sphere, region.bounds):
                    continue
                if n.name.startswith("1GRASS_"):
                    v,f = n.mesh(flat.data)
                    tri = kn5_patch.world_vertices(v)[f]
                    grass.append(field_footprints(tri,region))
                elif n.name.startswith(("1ROAD_side_stub_", "1ROAD_m06_")):
                    v,f = n.mesh(flat.data)
                    protected.append(field_footprints(kn5_patch.world_vertices(v)[f],region))
    # M08 contains sub-millimetre seams inside the house parcel. The full
    # raised floor needs a single continuous ground plane across those seams.
    protected_area = shapely.union_all(protected, grid_size=.00003)
    if house_core.intersection(protected_area).area > .0005:
        raise ValueError("住宅の敷地が固定された道路または隣家に重なります")
    region = region.intersection(shapely.union_all(grass,grid_size=.00003)).union(
        house_core.buffer(.18).union(stone_strip)).difference(protected_area).buffer(0)
    region = shapely.union_all([p for p in shapely.get_parts(region) if p.area>.018])
    pavement = pavement.intersection(region)
    fixed_parts = []
    for key, pts in supports.items():
        if key in (HEDGE,TREE):
            continue
        if key in transforms:
            rot, delta = transforms[key]
            pts = pts @ rot.T + delta
        inside = shapely.intersects_xy(region.buffer(.00003),*pts[:,:2].T)
        if inside.any():
            fixed_parts.append(np.c_[pts[inside,:2],pts[inside,2]+.007])
    fixed = np.concatenate(fixed_parts)
    edge, cut = cut_ground(track,region)
    # M08 joins the bay to the gutter at a maximum design grade of 12.7%.
    # Extend that profile into the parking space, then blend the garden into it.
    close = pavement.buffer(3.5)
    neighbor = surfaces["yard"][in_bbox(surfaces["yard"][:,:,:2],close.bounds)]
    p = neighbor.reshape(-1,3)
    anchors = np.unique(p[shapely.intersects_xy(close,*p[:,:2].T)],axis=0)
    def asphalt(xy):
        if not len(xy):
            return np.empty(0)
        dist = cdist(xy, anchors[:,:2])
        return .5*((anchors[:,2]-.126*dist).max(1)+(anchors[:,2]+.126*dist).min(1))
    target_house = supports[HOUSE][:,2].min()+transforms[HOUSE][1][2]+.007
    tree = cKDTree(fixed[:,:2])

    def design(xy):
        if not len(xy):
            return np.empty(0)
        pt = shapely.points(xy)
        old = floor(xy)
        # The old grass has trimmed edges only a fraction of a millimetre
        # from the KN5 surfaces. Resolve their level from the original edge.
        missing = ~np.isfinite(old)
        if missing.any():
            old[missing] = edge[cKDTree(edge[:,:2]).query(xy[missing])[1],2]
        dh = shapely.distance(pt,house_core)
        dp = shapely.distance(pt,pavement)
        rim = shapely.distance(pt,region.boundary)
        wh = np.minimum(np.clip(1-dh/1.55,0,1),rim/np.maximum(rim+dh,1.e-9))
        z = old + wh*(target_house-old)
        near = np.clip(1-dp/.88,0,1)
        z += near*(asphalt(xy)-z)
        df, idx = tree.query(xy)
        z += np.maximum(1-df/.45,0)**2 * (fixed[idx,2]-z) * np.clip(dp/.14,0,1)
        # Soil behind the existing retaining stones stops below the toe of
        # the garden wall. The old garden had individual triangular humps
        # in the narrow shelf between the two walls, now visible without leaves.
        s, d = layout.coordinates(xy)
        shoulder = shapely.intersects_xy(stone_back,*xy.T)
        wall_z = np.interp(s,wall_s[order],plaster[order,2]) + .007
        limit = wall_z + np.maximum(d-4.72,0)*.35
        z[shoulder] = np.minimum(z[shoulder],limit[shoulder])
        return z
    border = edge.copy()
    at_paving = shapely.distance(shapely.points(border[:,:2]),pavement)<.001
    border[at_paving,2] = asphalt(border[at_paving,:2])
    tris = []
    at_floor = shapely.distance(shapely.points(border[:,:2]),house_core)<.001
    border[at_floor,2] = target_house
    def house_level(xy):
        return np.full(len(xy),target_house)
    def cap_level(xy):
        s, _ = layout.coordinates(xy)
        return np.interp(s,crest_s,crest[:,2])+.001
    def toe_level(xy):
        s, _ = layout.coordinates(xy)
        return np.interp(s,toe_s,toe[:,2])-.009
    def tread_level(xy, fraction):
        s, _ = layout.coordinates(xy)
        lower = np.interp(s,[55.84,57.58,60.90],[315.963,316.120,316.490])
        upper = np.interp(s,[56.04,57.54],[316.4098,316.5877])+.007
        return lower+(upper-lower)*fraction
    # All the photographed hard surfaces are the top of the site itself.
    # Remove pre-existing grass at their seams, including the tiny triangular
    # sides under the coping that used to protrude through the stone.
    hard = stone_strip.intersection(region)
    at_toe = shapely.intersects_xy(toe_band.buffer(.001),*border[:,:2].T)
    border[at_toe,2] = toe_level(border[at_toe,:2])
    def stone_surface(geom,name,level,material):
        for i,poly in enumerate(shapely.get_parts(geom.intersection(region))):
            if poly.geom_type!="Polygon" or poly.area<.00005:
                continue
            edge_xy = shapely.get_coordinates(poly.boundary)
            own_edge = np.c_[edge_xy,level(edge_xy)]
            t = surface_part(poly,level,np.empty((0,3)),own_edge,material,
                             "1GRASS_m06_m09_gate_"+name+str(i),manifest,group)
            if len(t):
                tris.append(t)
    stone_surface(toe_band,"toe",toe_level,stone_material)
    stone_surface(cap,"coping",cap_level,stone_material)
    stone_surface(doorstep,"walk",lambda xy:tread_level(xy,0.),"m02_concrete")
    stone_surface(stairs,"step_base",lambda xy:tread_level(xy,0.)-.018,"m02_concrete")
    for i,(area,fraction) in enumerate(treads):
        stone_surface(area,"step"+str(i),lambda xy,w=fraction:tread_level(xy,w),"m02_concrete")
    # Real risers below the gate, visible on the transverse July photograph.
    steps = Parts()
    axle = np.linspace(55.84,57.69,9)
    for offset,low,high in [(-.39,0.,.32),(-.23,.32,.65),(-.065,.65,1.)]:
        line = layout.at(axle,sill_offset(axle)+offset)
        a = np.c_[line,tread_level(line,low)]
        b = np.c_[line,tread_level(line,high)]
        for j in range(len(line)-1):
            q=np.array([a[j],b[j],b[j+1],a[j+1]])
            road_dir=layout.at(axle[j],0)[0]-line[j]
            if np.cross(q[1]-q[0],q[2]-q[0])[:2]@road_dir < 0:
                q=q[::-1]
            steps.quad("m02_concrete",q,[[0,0],[0,.22],[.3,.22],[.3,0]])
    for end in (55.84,57.69):
        for (front,back),high in zip([(-.39,-.23),(-.23,-.065),(-.065,.38)],[.32,.65,1.]):
            line = layout.at([end,end],sill_offset(end)+np.array([front,back]))
            if end>57. and high==1.:
                # The top tread is not rectangular here. Its edge goes around
                # the return wall and its approach to the pivot. Follow that
                # cut on the end panel too, so no lip hangs beside the jamb.
                top_area = treads[-1][0].intersection(region)
                limit = shapely.LineString(line).union(sleeve.boundary).buffer(.000004)
                sides = [polyline for polyline in shapely.get_parts(top_area.boundary.intersection(limit))
                         if polyline.geom_type=="LineString" and polyline.length>.001]
            else:
                sides = [shapely.LineString(line)]
            for side in sides:
                xy = np.array(side.coords)
                low = np.c_[xy,tread_level(xy,0.)-.018]
                top = np.c_[xy,tread_level(xy,high)]
                for j in range(len(xy)-1):
                    if np.linalg.norm(xy[j+1]-xy[j]) < .0005:
                        continue
                    q = np.array([low[j],low[j+1],top[j+1],top[j]])
                    normal = np.cross(q[1]-q[0],q[2]-q[0])[:2]
                    if end>57. and high==1.:
                        midpoint = xy[j:j+2].mean(0)
                        test = midpoint + normal/max(np.linalg.norm(normal),1e-12)*.0005
                        if shapely.intersects_xy(top_area,*test):
                            q = q[::-1]
                    elif end>56.:
                        q = q[::-1]
                    steps.quad("m02_concrete",q,[[0,0],[.3,0],[.3,.4],[0,.4]])
    for _,v,f,uv,mat,_ in steps.items("gate",""):
        manifest.add_mesh(group,"m09_gate_step_risers",v,f,uv,mat)
    for geom, name, func, pts, mat in (
        (pavement, "1ROAD_m06_yard_m09_gate_apron", asphalt, fixed[:0], "m05_apron"),
        (house_core, "1GRASS_m06_m09_gate_house_plot",house_level,fixed[:0],"m02_ground"),
        (region.difference(pavement.union(house_core).union(hard)), "1GRASS_m06_m09_gate_garden",design,fixed,"m02_ground"),
    ):
        where = border.copy()
        if name.endswith("garden"):
            near = shapely.distance(shapely.points(where[:,:2]),cap) < .01
            where[near,2] = cap_level(where[near,:2])
        tris.append(surface_part(geom,func,pts,where,mat,name,manifest,group))
    # Planar clipping cannot split vertical grass faces. M08's old TIN seams
    # include such slivers at the face of the retaining wall.
    old_path = track/MODEL
    temp = old_path.with_suffix(".gate-seams.tmp")
    removed_slivers = 0
    strip = cap.union(toe_band).union(doorstep).union(stairs).buffer(.03)
    with kn5_patch.open_flat(old_path) as old:
        edits = {}
        for key, n in old.nodes.items():
            if not key.startswith("1GRASS_m06_m08_central_garden_"):
                continue
            v, f = n.mesh(old.data)
            t = kn5_patch.world_vertices(v)[f]
            near = np.flatnonzero(in_bbox(t[:,:,:2],strip.bounds))
            if not len(near):
                continue
            q = t[near]
            inside = shapely.intersects_xy(strip,q[:,:,0],q[:,:,1]).all(1)
            # These have no ground area and stand above the new hard surface.
            normal = np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
            bad = inside & (np.abs(normal[:,2]) < .002*np.maximum(.001,np.linalg.norm(normal,axis=1))) & (np.ptp(q[:,:,2],axis=1)>.07)
            if bad.any():
                keep = np.ones(len(f),bool)
                keep[near[bad]] = False
                edits[key] = kn5_patch.indices_payload(old,n,f[keep])
                removed_slivers += int(bad.sum())
        if edits:
            old.patch(temp,edits)
            kn5_patch.verify_patch(old,temp,edits)
    if edits:
        temp.replace(old_path)
    created = Height(np.concatenate(tris))
    def result_floor(xy):
        z = created(xy)
        return np.where(np.isfinite(z), z, floor(xy))
    return result_floor, {"grass_cut":cut,"vertical_grass_faces_removed":removed_slivers,"pavement_area_m2":pavement.area,"soil_area_m2":region.area-pavement.area}


def shrubs(layout, floor, manifest, group):
    # Low trailing growth covers the residential side of the long stone wall.
    # The taller stems occur only at the gate. No planting on the van's space.
    plants = [(51.8,5.32,.86,.72),(53.0,5.27,1.04,.76),(54.2,5.22,1.16,.78),
              (55.3,5.20,1.52,.80),(56.1,5.38,2.37,.78),(56.9,5.65,1.96,.82),
              (57.8,6.05,2.44,.88),(58.5,6.45,2.53,.96),(59.0,5.70,1.98,.86),
              (59.7,5.86,1.73,.73),(59.8,6.65,1.83,.70)]
    rng = np.random.default_rng(9156)
    parts = Parts()
    contacts = []
    for i,(station,lateral,height,width) in enumerate(plants):
        xy = layout.at(station,lateral)[0]
        foot = np.r_[xy, floor([xy])[0]-.008]
        branches = 10 if height>1.3 else 6
        for j in range(branches):
            angle = j*2*np.pi/branches + rng.uniform(-.3,.3)
            direction = np.r_[np.cos(angle),np.sin(angle)]
            tip = foot + np.r_[direction*width*rng.uniform(.42,.81),height*rng.uniform(.70,.99)]
            parts.cyl("m04_bark", foot, tip, .019, seg=5)
            for fraction in (.56,.75,.88,1.):
                loc = foot+(tip-foot)*fraction
                for v, _, uv in leaf_cluster(loc, np.array([width*.47,width*.44,.32]),rng,10):
                    parts.quad("m07_bank_leaf",v,uv)
        # Scattered, thin shoots rise above the bulk of the crown. The two
        # top points triangulate to s=55.89/d=5.27 and s=58.33/d=6.83.
        if i in (4,7):
            pos = (55.89,5.27,320.49) if i==4 else (58.33,6.83,320.86)
            top = np.r_[layout.at(*pos[:2])[0],pos[2]]
            start = foot+[0.,0.,height*.66]
            parts.cyl("m04_bark", start, top,.009,seg=5)
            for t in np.linspace(.06,.98,13):
                for v,_,uv in leaf_cluster(start+t*(top-start),np.array([.10,.09,.14]),rng,3):
                    parts.quad("m07_bank_leaf",v,uv)
        contacts.append({"id":f"m09_gate_shrub_{i:02}","xyz":[foot.tolist()]})
    for _,v,f,uv,mat,_ in parts.items("gate",""):
        manifest.add_mesh(group,"m09_gate_plant_"+mat,v,f,uv,mat)
    return contacts


def poster(manifest, group, transform):
    # Two small adjoining sheets face the plaza. Use their observed blocks
    # of colour. Details below reading size are deliberately left unlettered.
    name = "m09_gate_print"
    im = Image.new("RGB",(128,80),(207,206,193))
    draw = ImageDraw.Draw(im)
    draw.rectangle((3,4,61,75),fill=(218,212,209))
    draw.rectangle((3,4,61,12),fill=(103,84,88))
    draw.polygon([(4,46),(26,30),(35,36),(51,27),(60,38),(60,55),(4,55)],
                 fill=(105,118,142))
    draw.rectangle((3,58,61,67),fill=(159,105,107))
    draw.rectangle((3,69,61,74),fill=(77,96,115))
    draw.rectangle((65,4,124,75),fill=(216,206,178))
    draw.polygon([(66,63),(66,53),(97,42),(124,63),(124,75),(65,75)],fill=(180,152,84))
    draw.polygon([(77,18),(99,12),(114,21),(104,40),(83,38)],fill=(172,160,144))
    draw.rectangle((67,69,123,73),fill=(129,117,88))
    filename = name+".dds"
    (manifest.root/filename).write_bytes(kn5.dds_bytes(im))
    manifest.add_material(name,texture=filename)
    rot,delta = transform
    # North (outside) face of the return, verified against the actual mesh.
    start = np.array([840.20,-1367.80,316.31])
    end = np.array([838.59,-1368.83,316.34])
    tangent = end-start
    tangent /= np.linalg.norm(tangent[:2])
    outward = np.r_[tangent[1],-tangent[0],0.]
    a = start + tangent*.13 + outward*.008 + [0,0,.45]
    b = a + tangent*.94
    vertices = np.array([a,b,b+[0,0,.59],a+[0,0,.59]]) @ rot.T+delta
    # Outside face: the blue half is next to the gate corner.
    manifest.add_mesh(group,"m09_h21_gate_poster",vertices,[[0,1,2],[0,2,3]],
                      [[0,0],[1,0],[1,1],[0,1]],name)
    return vertices.tolist()


def apply(track, layout, manifest, group):
    track = Path(track)
    objects = source_placements(json.loads((BASE/"m08_placement.json").read_text()))
    with np.load(BASE/"m08_support_points.npz") as data:
        supports = dict(data)
    surfaces,_ = read_surfaces(track,layout)
    floor = Height(np.concatenate([v for k,v in surfaces.items() if k!="photo_wall"]))
    transforms = {HOUSE:(np.eye(3),np.array([0.,0.,.79])), SLEEVE:sleeve_transform()}
    removed = {k:remove_plant(track,objects[k]) for k in (HEDGE,TREE)}
    day = transform_parts(track,objects,transforms)
    night = transform_parts(track,objects,{HOUSE:transforms[HOUSE]},night=True)
    new_floor, terrain = lot_and_entrance(track,layout,manifest,group,objects,supports,transforms,surfaces,floor)
    contacts = shrubs(layout,new_floor,manifest,group)
    corners = poster(manifest,group,transforms[SLEEVE])
    return {"removed_placements":[HEDGE,TREE],"removed_faces":removed,
            "placement_moves_enu_m":{k:transforms[k][1].tolist() for k in (HOUSE,)},
            "placement_transforms":{SLEEVE:{"matrix":transforms[SLEEVE][0].tolist(),
                                            "translation":transforms[SLEEVE][1].tolist()}},
            "moved_faces":day,"night_faces":night,"terrain":terrain,"contacts":contacts,
            "poster_corners_enu_m":corners}
