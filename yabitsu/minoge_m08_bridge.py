"""蓑毛橋のつる草と枝道、東に雨戸を向けたH08。位置は現地写真と空中写真から。"""
import json
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import forest_light, kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .kominoge_surround import _local_tree
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, source_placements
from .minoge_m07_banks import _paint_surface
from .minoge_m07_stage import transform_parts
from .town import grid_drape

BASE = WORK / "build_m07.final"


def house_lot(track, manifest, group, layout, terrain, obj):
    # Eaves at (414,434), (711,410) in h08_near. The shutter is visible at
    # (626,474) there and (897,455) in west_h08, both on 1500x1000 pictures.
    rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    displacement = np.array([.01, -1.22, .844])
    shift = obj.anchor - obj.anchor @ rotation.T + displacement
    trans = {obj.key: (rotation, shift)}
    day = transform_parts(track, {obj.key: obj}, trans)
    night = transform_parts(track, {obj.key: obj}, trans, night=True)
    moved = replace(obj, rotation=rotation@obj.rotation, delta=obj.delta@rotation.T+shift)
    core = shapely.union_all([poly for poly, _ in moved.bases()]).convex_hull.buffer(.11, join_style="mitre")
    region = core.buffer(2.3)
    fixed = []
    with kn5_patch.open_flat(track/MAIN) as main:
        for n in main.nodes.values():
            if n.name.startswith(("1ROAD_side_stub_", "scenery_road_")) and n.sphere and circle_hits(n.sphere, region.bounds):
                v, f = n.mesh(main.data)
                tri = kn5_patch.world_vertices(v)[f]
                tri = tri[in_bbox(tri[:,:,:2],region.bounds)]
                fixed.extend(shapely.polygons(tri[:,:,:2]))
    if fixed:
        region = region.difference(shapely.union_all(fixed).buffer(.015))
    if core.difference(region).area > .001:
        raise ValueError("H08の足元が既存の脇道と重なります")
    floor = Height(terrain)
    target = moved.xyz[:,2].min()+.007
    def level(x, y):
        xy = np.c_[x, y]
        pts = shapely.points(xy)
        inside = shapely.distance(core, pts)
        outside = shapely.distance(region.boundary, pts)
        weight = outside / np.maximum(inside+outside, 1.e-9)
        return floor(xy)*(1-weight)+target*weight

    for file in (MAIN, MODEL):
        path = track/file
        edits = {}
        tmp = path.with_suffix(".h08.tmp")
        with kn5_patch.open_flat(path) as flat:
            for n in flat.nodes.values():
                if not n.name.startswith("1GRASS_") or not n.sphere or not circle_hits(n.sphere, region.bounds):
                    continue
                v, f = n.mesh(flat.data)
                verts, faces, stats = clip_triangles(v, f, region)
                if stats["removed_triangles"] or stats["clipped_triangles"]:
                    edits[n.name] = kn5_patch.indices_payload(flat,n,faces,verts)
            if edits:
                flat.patch(tmp, edits)
                kn5_patch.verify_patch(flat,tmp,edits)
        if edits:
            tmp.replace(path)
    tris = []
    for tag, area in (("base", core), ("garden", region.difference(core))):
        for i,(v,f,uv) in enumerate(grid_drape(area,level,cell=.42,uv_scale=3.)):
            manifest.add_mesh(group,f"1GRASS_m08_h08_{tag}_{i}",v,f,uv,"m04_ground")
            tris.append(v[f])
    return {"matrix":rotation.tolist(),"translation":shift.tolist(),"anchor_displacement":displacement.tolist(),
            "day_faces":day,"night_faces":night,"lot_area_m2":region.area}, Height(np.concatenate(tris))


def apply(track, layout, manifest, group):
    objs=source_placements(json.loads((BASE/"m07_placement.json").read_text()))
    surfaces,_=read_surfaces(track,layout)
    terrain=np.concatenate([v for k,v in surfaces.items() if k!="photo_wall"])
    original=Height(terrain)
    move, garden=house_lot(track,manifest,group,layout,terrain,objs["m03_H08"])
    def floor(xy):
        z=garden(xy)
        return np.where(np.isfinite(z),z,original(xy))
    # The east-of-lane gravel yard has a concrete lip along the gutter. Keep
    # the side road between the yard and H08 open, as seen from h08_near.
    def patch(points):
        station,offset=np.array(points).T
        return Polygon(layout.at(station,offset)).difference(layout.gutter_area)
    gravel=patch([(131.7,6.1),(135.3,6.05),(139.2,13.2),(139.1,18.4),(132,19.1)])
    apron=patch([(131.8,3.65),(135.4,3.65),(135.3,6.05),(131.7,6.1)])
    gravel=gravel.union(patch([(148.0,4.08),(155.9,4.08),(155.7,7.6),(153.6,9.4),(149.6,9.3)]))
    grass=np.concatenate([surfaces["terrain"],surfaces["parcels"]])
    yard_area=_paint_surface(manifest,group,grass,gravel,"m08_h08_gravel","m05_gravel")
    apron_area=_paint_surface(manifest,group,grass,apron,"m08_h08_entrance","m05_apron")

    models,_=forest_light.load_assets(forest_light.CATALOG)
    rng=np.random.default_rng(4416)
    contacts=[]
    def tree(i,s,d,h,name):
        xy=layout.at(s,d)[0]
        root=np.r_[xy,floor(xy[None])[0]-.018]
        model=models[("near_broadleaf_a","near_broadleaf_b")[i%2]]
        n,v,f,uv,_,_=_local_tree(name,model,*root,h,rng.uniform(0,2*np.pi))
        manifest.add_mesh(group,n,v,f,uv,"m02_tree")
        contacts.append(dict(id=n,xyz=[root.tolist()]))

    woods=[(118.8,-7.8,8.5),(120.9,-9.1,10.2),(122.3,-6.9,8.1),(124.7,-8.4,10.4),
           (127.5,-7.8,9.2),(130.0,-9.0,8.6),(132.4,-8.8,7.4),(134.1,-10.1,6.4)]
    for i,(s,d,h) in enumerate(woods):
        tree(i,s,d,h,f"m08_bridge_tree_{i}")
    for i,(s,d,h) in enumerate([(139.0,17.0,9.2),(140.7,12.6,6.6),(140.9,8.2,4.7),(136.8,21.8,4.1)]):
        tree(i,s,d,h,f"m08_h08_garden_tree_{i}")

    # Trailing vines form bulging, discontinuous curtains down the wooded
    # riverbank. Each clump grows from a stem behind the existing parapet.
    stems=Parts()
    foliage=[]
    texture=[]
    for i,s in enumerate(np.arange(117.4,136.0,.60)):
        d=np.interp(s,[117.4,120,124,131,136],[-6.15,-5.45,-5.25,-5.5,-6.25])
        xy=layout.at(s,d+rng.uniform(-.13,.13))[0]
        root=np.r_[xy,floor(xy[None])[0]-.018]
        road=layout.z(layout.at(s))[0]
        height=max(1.,road-root[2])+np.interp(s,[117.4,119.6,124.8,130,135.8],
                                               [3.5,6.0,5.0,3.8,.9])+rng.uniform(-.3,.3)
        top=layout.at(s+rng.uniform(-.45,.45),d-.65)[0]
        tip=np.r_[top,root[2]+height]
        stems.cyl("m04_bark",root,tip,.025,seg=5)
        for t in np.arange(.10,1.01,.14):
            center=(1-t)*root+t*tip
            center[:2]+=rng.uniform(-.25,.25,2)
            for v,_,uv in leaf_cluster(center,[.73,.66,min(.88,.20*height)],rng,5):
                foliage.extend(v)
                texture.extend(uv)
        contacts.append(dict(id=f"m08_bridge_vine_{i:02}",xyz=[root.tolist()]))
    vine_count=len(contacts)-len(woods)-4
    # Shrubs around the H08 approach and behind the row of garden trees.
    # h08_near shows the open south driveway and a hedge north of its facade.
    garden_rows=[(139.0,17.0,3.8),(140.7,12.6,3.3),(140.9,8.2,2.8),
                 (136.8,21.8,2.5),(148.9,13.2,2.1),(150.1,13.6,2.9),
                 (151.3,13.9,3.2),(152.5,14.2,3.3),(153.7,14.6,3.6),
                 (155.0,14.8,3.4),(156.4,14.7,3.1),(157.4,13.7,2.6)]
    for i,(s,d,h) in enumerate(garden_rows):
        xy=layout.at(s,d)[0]
        root=np.r_[xy,floor(xy[None])[0]-.013]
        tip=root+[.11,-.07,h*.82]
        stems.cyl("m04_bark",root,tip,.034,seg=6)
        for t in (.20,.46,.67,.87):
            center=root+[0,0,t*h]
            spread=(1.05,.96,min(1.0,h*.38))
            for v,_,uv in leaf_cluster(center,spread,rng,10):
                foliage.extend(v)
                texture.extend(uv)
        contacts.append(dict(id=f"m08_h08_shrub_{i:02}",xyz=[root.tolist()]))
    for n,v,f,uv,mat,_ in stems.items("m08_vine_stems",""):
        manifest.add_mesh(group,n,v,f,uv,mat)
    manifest.add_mesh(group,"m08_vine_leaves",foliage,np.arange(len(foliage)).reshape(-1,4),
                      texture,"m07_bank_leaf",cast_shadows=False)
    return dict(house=move,gravel_area_m2=yard_area,entrance_area_m2=apron_area,contacts=contacts,
                trees_east=len(woods),garden_trees=4,vines=vine_count,garden_shrubs=len(garden_rows))
