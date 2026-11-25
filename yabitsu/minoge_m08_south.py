"""蓑毛南の砂利坂・茂み、倉庫の生け垣と庭先。M07の保存済み面から施工する。"""

import json

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from . import forest_light, kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .kominoge_surround import _local_tree
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, source_placements
from .minoge_m07_stage import transform_parts
from .town import grid_drape

BASE = WORK / "build_m07.final"
HEDGE = "m03_g_west_shed"
EARLY_RAIL = "1WALL_hk_m02_rail_3_m02_rail"


def _plan(layout, outline):
    station, setback = np.asarray(outline).T
    return Polygon(layout.at(station, setback)).buffer(0)


def _patch(track, filename, cut, remove_rail):
    path = track / filename
    temp = path.with_suffix(".south.tmp")
    stats = {}
    with kn5_patch.open_flat(path) as flat:
        edits = {}
        for name, node in flat.nodes.items():
            if remove_rail and name == EARLY_RAIL:
                v, f = node.mesh(flat.data)
                edits[name] = kn5_patch.indices_payload(flat, node, f[:0])
                stats[name] = {"removed_triangles": len(f)}
                continue
            if not name.startswith(("1GRASS_", "1ROAD_m06_west_garage_apron")):
                continue
            if not node.sphere or not circle_hits(node.sphere, cut.bounds):
                continue
            v, f = node.mesh(flat.data)
            new, faces, metrics = clip_triangles(v, f, cut)
            if metrics["clipped_triangles"] or metrics["removed_triangles"]:
                edits[name] = kn5_patch.indices_payload(flat, node, faces, new)
                stats[name] = metrics
        if edits:
            flat.patch(temp, edits)
            kn5_patch.verify_patch(flat, temp, edits)
    if edits:
        temp.replace(path)
    return stats


def apply(track, layout, manifest, group):
    surfaces, _ = read_surfaces(track, layout)
    floor = Height(np.concatenate([v for k, v in surfaces.items() if k != "photo_wall"]))
    road = Height(surfaces["road"])
    contacts = []
    rng = np.random.default_rng(4236)
    def design_area(name, area, elevation, material, cell=.24):
        blocks = []
        for i, (v, f, uv) in enumerate(grid_drape(area, elevation, cell=cell, uv_scale=3.)):
            if not np.isfinite(v).all():
                raise ValueError(f"地盤が未確定 {name}")
            manifest.add_mesh(group, f"1GRASS_m08_south_{name}_{i}", v, f, uv, material)
            blocks.append(v[f])
        return np.concatenate(blocks)

    # h35 / m110_left see the same clipped crown end from opposite ends.
    # Pixel observations on the 600 × 400 views: (375,181), (200,216).
    # The two rays pass within 0.24 m and intersect at approx. 309.85 m.
    objs = source_placements(json.loads((BASE / "m07_placement.json").read_text()))
    shift = np.r_[(layout.at(-30., .40) - layout.at(-30.))[0], -.38]
    transform_parts(track, objs, {HEDGE: (np.eye(3), shift)})
    with np.load(BASE / "m07_support_points.npz") as archive:
        hedge_roots = archive[HEDGE] + shift
    stems = hedge_roots.reshape(-1, 5, 3).mean(axis=1)
    stem_line = LineString(stems[:, :2])
    bed = stem_line.buffer(.48, quad_segs=5)
    # The intact white pickets and H35 are outside this narrow bed.
    bed_s, _ = layout.coordinates(stems[:, :2])
    order = np.argsort(bed_s)
    def hedge_soil(x, y):
        xy = np.c_[x, y]
        s, _ = layout.coordinates(xy)
        substrate = np.interp(s, bed_s[order], stems[order, 2]) + .004
        weight = np.clip((.48 - shapely.distance(shapely.points(xy), stem_line)) / .22, 0, 1)
        return floor(xy) * (1 - weight) + substrate * weight

    # South of the M06 boundary the stone edging follows the road, with
    # a break for the gravel ramp. At the entrance its height tapers away.
    # garden_drive_near gives the lower end of the ramp at station -64.55.
    verge = np.arange(-88.5, -64.79, .30)
    uprights = np.r_[verge, -64.72]
    rock_height = np.interp(uprights,
        [-88.5, -86., -83., -78., -73.5, -70.5, -68.3, -66.0, -64.72],
        [.035, .28, .75, 1.30, 1.51, 1.30, .90, .50, .035])
    toe_d = -4.25 - .07 * np.sin((uprights + 70) / 7)
    crest_d = toe_d - .14 - .29 * rock_height
    toe_xy = layout.at(uprights, toe_d)
    crest_xy = layout.at(uprights, crest_d)
    road_toe = road(layout.at(uprights)) - .06
    road_crest = road_toe + rock_height
    # At the south tip the M07 bank is 0.83 m below the former street-based
    # toe. The north tip meets the unfixed gravel ramp, up to 0.41 m below
    # that toe. Bring both ends and the soil on their backs into the actual
    # terrain before the road-side strip ends or the gravel starts.
    transition = np.clip(np.minimum((uprights + 88.5) / 1.45,
                                    (-65.18 - uprights) / .65), 0., 1.)
    native_toe = floor(toe_xy)
    native_crest = floor(crest_xy)
    toe_z = transition * road_toe + (1. - transition) * (native_toe - .012)
    crest_z = transition * road_crest + (1. - transition) * native_crest
    rock_height = crest_z - toe_z
    toe = np.c_[toe_xy, toe_z]
    crest = np.c_[crest_xy, crest_z]
    wall = Polygon(np.r_[toe_xy, crest_xy[::-1]])
    wall_geo = Parts()
    distances = np.r_[0., np.linalg.norm(np.diff(toe_xy, axis=0), axis=1).cumsum()]
    for i in range(len(toe) - 1):
        face = np.array([toe[i], crest[i], crest[i+1], toe[i+1]])
        uv = [[distances[i]/3.67, 0], [distances[i]/3.67, rock_height[i]/3.67],
              [distances[i+1]/3.67, rock_height[i+1]/3.67], [distances[i+1]/3.67, 0]]
        if np.cross(face[1]-face[0], face[2]-face[0])[2] < 0:
            face = face[::-1]
            uv = uv[::-1]
        wall_geo.quad("m04_material_149", face, uv)
    for n,v,f,uv,mat,vis in wall_geo.items("m08_south_wall", "m04_material_149"):
        manifest.add_mesh(group,n,v,f,uv,mat)
    contacts.append({"id":"m08_south_stone_edge", "xyz":toe.tolist(),
                     "buried_reason":"写真で土を支える石積み。法尻に根入れし、裏側は土で受けた。"})
    inner_d = crest_d - 3.45
    inner_xy = layout.at(uprights, inner_d)
    bank = Polygon(np.r_[crest_xy, inner_xy[::-1]])
    lip_xy = layout.at(uprights, np.full(len(uprights), -3.97))
    lip = Polygon(np.r_[lip_xy, toe_xy[::-1]])
    def street_slope(x,y):
        xy = np.c_[x,y]
        s,d = layout.coordinates(xy)
        t = np.clip((-3.97-d)/(-3.97-np.interp(s,uprights,toe_d)),0,1)
        return (1-t)*floor(xy)+t*np.interp(s,uprights,toe_z)
    def garden_slope(x,y):
        xy=np.c_[x,y]
        s,d=layout.coordinates(xy)
        t=np.clip((np.interp(s,uprights,crest_d)-d)/3.45,0,1)
        z=np.interp(s,uprights,road_crest)
        weight=np.interp(s,uprights,transition)
        return floor(xy)+(1-t)*weight*(z-floor(xy))

    # The high retaining wall turns away from the road along the other side
    # of the driveway. Use its actual M07 toe up to the existing mesh end.
    with kn5_patch.open_flat(track / MODEL) as flat:
        node = flat.nodes["1WALL_m06_m03_g_east_drive_return"]
        v,f = node.mesh(flat.data)
        pts = kn5_patch.world_vertices(v)[np.unique(f)]
        s,d = layout.coordinates(pts[:,:2])
        keep = pts[:,2] < 305.
        line = np.unique(np.round(pts[keep,:2], 4),axis=0)
        line = line[np.argsort(layout.coordinates(line)[0])[::-1]]
    north_end = layout.at([-70.4], -14.4)[0]
    south_end = layout.at([-74.0], -13.6)[0]
    entrance = layout.at([-64.72], -3.99)[0]
    drive = Polygon(np.vstack([layout.at([-61.],-3.99),line,north_end,south_end,
                                layout.at([-68.2],-7.1),entrance])).buffer(0)
    bank = bank.difference(drive)
    lip = lip.difference(drive)
    earth = shapely.union_all([wall,bank,lip])
    # Surveyed garage forecourt seen past the end of the real white fence.
    # Keep both the little garage and the roots of the existing large tree.
    garden = _plan(layout, [(-15.8,3.52),(-10.2,3.53),(-9.4,4.92),
                            (-7.2,5.40),(-5.5,7.90),(-7.0,10.48),
                            (-12.5,9.8),(-15.8,8.3)])
    # Road and gutters are authoritative. Parcel beds may extend across
    # their plan bounds where the visual verge is narrower than estimated.
    local = shapely.union_all([earth,drive,bed,garden])
    protected = []
    for key in ("road","gutter"):
        t=surfaces[key]
        selected=in_bbox(t[:,:,:2],local.bounds)
        protected.extend(shapely.polygons(t[selected,:,:2]))
    pavement=shapely.union_all(protected)
    drive=drive.difference(pavement).difference(wall)
    garden=garden.difference(pavement)
    lip=lip.difference(pavement)
    def driveway_z(x,y):
        xy=np.c_[x,y]
        s,d=layout.coordinates(xy)
        # Match the grade along the photographed masonry toe. Blend back
        # into the original soil at the upper end, outside the driveway.
        dz=np.maximum(-d-4.,0)
        plane=302.98 + .082*(s+64.7) + .265*dz
        if not len(xy):
            return plane
        previous=floor(xy)
        w=np.clip(shapely.distance(shapely.points(xy),drive.boundary)/.52,0,1)
        return np.where(np.isfinite(previous),previous+w*(plane-previous),plane)
    cut=shapely.union_all([drive,wall,bank,lip,garden,bed])
    clipped={filename:_patch(track,filename,cut,filename==MODEL) for filename in (MAIN,MODEL)}
    drive_tri=design_area("drive",drive,driveway_z,"m05_gravel")
    bed_tri=design_area("hedge_bed",bed,hedge_soil,"m07_bank_soil",.13)
    bank_tri=design_area("bank",bank,garden_slope,"m04_ground")
    lip_tri=design_area("verge",lip,street_slope,"m04_ground")
    garden_tri=design_area("yard",garden,lambda x,y:floor(np.c_[x,y]),"m05_gravel")
    new_floor=Height(np.concatenate([drive_tri,bed_tri,bank_tri,lip_tri,garden_tri]))
    def ground(xy):
        z=new_floor(xy)
        return np.where(np.isfinite(z),z,floor(xy))
    # Broadleaf forms photographed in garden_drive_far and m05_00_b obscure
    # the house. The aerial shows a roof behind them; keep its original mesh.
    models,_=forest_light.load_assets(forest_light.CATALOG)
    anchors=[(-73.5,-10.1,5.9),(-75.9,-8.1,7.65),(-79.2,-6.9,7.1),
             (-82.6,-8.8,7.7),(-85.5,-6.75,6.25),(-88.8,-8.4,6.7),(-75.65,-15.95,4.5)]
    # The last crown is on the far side of the gravel, as seen in
    # south_east_home, garden_drive_far, and the resolved m05_00_b camera.
    canopy, foliage = Parts(), []
    for i,(s,d,h) in enumerate(anchors):
        xy=layout.at([s],d)[0]
        z=float(ground(xy[None])[0])-.018
        model=models[("near_broadleaf_a","near_broadleaf_b")[i%2]]
        name,v,f,uv,mat,vis=_local_tree(f"m08_south_tree_{i}",model,*xy,z,h,rng.uniform(0,2*np.pi))
        manifest.add_mesh(group,name,v,f,uv,"m02_tree")
        contacts.append({"id":name,"xyz":[[*xy,z]]})
        # The side photographs show leaves from knee height upwards.
        # Join lateral branches to each trunk; the atlas tree alone only
        # has foliage in its uppermost crown and leaves a view of the lot.
        for branch in range(6):
            az = 2.4 * branch + rng.uniform(-.22, .22)
            radius = rng.uniform(1.45, 2.15)
            level = (.30 + branch * .092) * h
            tip_xy = xy + (.60 + .45 * np.sin(az)) * np.array([np.cos(az), np.sin(az)])
            center = np.r_[tip_xy, z + level]
            canopy.cyl("m04_bark", np.r_[xy, z + level * .59], center, .055, seg=5)
            angle = np.arange(10) * (2*np.pi/10) + az
            offsets = np.c_[np.cos(angle), np.sin(angle)] * rng.uniform(.86, 1.10, (10,1))
            rings = []
            for vertical, width in ((-.99,.06),(-.73,.64),(-.20,1.),(.35,.94),(.78,.63),(.99,.08)):
                zz = np.full(10, vertical) + rng.uniform(-.045,.045,10)
                rings.append(center + np.c_[radius * offsets * width, zz * 1.48])
            for layer in range(len(rings)-1):
                for k in range(10):
                    j = (k + 1) % 10
                    quad = [rings[layer][k], rings[layer][j], rings[layer+1][j], rings[layer+1][k]]
                    canopy.quad("m07_woodland_canopy", quad,
                                [[k/5,layer/3],[(k+1)/5,layer/3],[(k+1)/5,(layer+1)/3],[k/5,(layer+1)/3]])
            foliage.extend(leaf_cluster(center,[radius*1.15,radius*1.10,1.60],rng,8))
    for n,v,f,uv,mat,vis in canopy.items("m08_south_woodland",""):
        manifest.add_mesh(group,n,v,f,uv,mat)
    spray=np.concatenate([v for v,_,_ in foliage])
    manifest.add_mesh(group,"m08_south_woodland_twigs",spray,np.arange(len(spray)).reshape(-1,4),
                      np.concatenate([u for _,_,u in foliage]),"m07_bank_leaf",cast_shadows=False)
    cards=[]; tex=[]; twigs=Parts()
    for i,s in enumerate(np.arange(-89.7,-65.4,.34)):
        d=np.interp(s,uprights,crest_d)-rng.uniform(.16,1.15)
        xy=layout.at([s],d)[0]
        if drive.buffer(.24).covers(shapely.Point(xy)):
            continue
        z=ground(xy[None])[0]
        if not np.isfinite(z):
            continue
        h=rng.uniform(.38,1.35) * min(1.,.28+(-65.4-s)/2)
        root=np.r_[xy,z-.015]; center=np.r_[xy,z+h*.61]
        twigs.cyl("m04_bark",root,center,max(.012,.028*h),seg=4)
        for v,_,uv in leaf_cluster(center,[.59,.46,h*.56],rng,9):
            cards.extend(v);tex.extend(uv)
        contacts.append({"id":f"m08_south_bush_{i:02d}","xyz":[root.tolist()]})
    for n,v,f,uv,mat,vis in twigs.items("m08_south_bushes",""):
        manifest.add_mesh(group,n,v,f,uv,mat)
    manifest.add_mesh(group,"m08_south_bush_leaves",cards,np.arange(len(cards)).reshape(-1,4),
                      tex,"m07_bank_leaf",cast_shadows=False)
    root_gaps = hedge_roots[:,2] - new_floor(hedge_roots[:,:2])
    return {"contacts":contacts,"placement_shifts":{HEDGE:shift.tolist()},
            "hedge_support_range_m":[float(root_gaps.min()),float(root_gaps.max())],
            "trimmed_hedge_measured_north_top_enu_m":[867.972,-1446.579,309.851],
            "cut_nodes":clipped,"gravel_ramp_m2":drive.area,"garden_gravel_m2":garden.area,
            "wall_length_m":float(distances[-1]),"wall_height_range_m":[float(rock_height.min()),float(rock_height.max())],
            "roadside_broadleaf_trees":len(anchors),"shrubs":len(contacts)-len(anchors)-1,
            "photo_references":{"1":["around/sv/garden_drive_near.png","around/sv/garden_drive_far.png","around/sv/south_east_home.png","integrate/work/m05_photos/m05_00_b.png"],
             "2":["around/sv/h35.png","around/sv/m110_left.png","around/sv/south_yard.png"],
             "3":["integrate/work/m05_photos/m05_03_f.png","integrate/work/m05_photos/m05_04_b.png","integrate/work/m05_photos/m05_05_b.png"]}}
