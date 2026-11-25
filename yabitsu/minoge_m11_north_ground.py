"""蓑毛北部。既存の地面と承認部品の接地点を使う。"""
import json

import numpy as np
import shapely

from . import kn5, kn5_patch
from .kominoge_stage import circle_hits, in_bbox, clip_triangles
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, source_placements, terrain_kind
from .minoge_m07_banks import Stream, _paint_surface
from .minoge_m07_stage import transform_parts
from .minoge_m10_west import update_file

BASE = WORK / 'build_m10.final'


def outline(layout, points):
    s, d = np.asarray(points).T
    return shapely.Polygon(layout.at(s, d)).buffer(0)


def ground_layers(track, layout):
    surfaces, _ = read_surfaces(track, layout)
    land = [t for k, t in surfaces.items() if k != 'photo_wall']
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if name.startswith(tuple(f'{a}_m{i:02}_' for a in ('1GRASS','1ROAD') for i in range(7,11))):
                v, f = node.mesh(flat.data)
                land.append(kn5_patch.world_vertices(v)[f])
    all_land = np.concatenate(land)
    return all_land, Height(np.concatenate([all_land, surfaces['photo_wall']]))


def reshape(track, layout, area, offset, names, files=(MAIN, MODEL)):
    stats = {}
    for file in files:
        def edit(flat):
            edits = {}
            for key, node in flat.nodes.items():
                if not node.sphere or not circle_hits(node.sphere, area.bounds) or not names(key):
                    continue
                v, f = node.mesh(flat.data)
                world = kn5_patch.world_vertices(v)
                lo_x,lo_y,hi_x,hi_y = area.bounds
                local = ((world[:,0]>=lo_x)&(world[:,0]<=hi_x)&(world[:,1]>=lo_y)&(world[:,1]<=hi_y))
                if not local.any() or not len(f): continue
                delta = np.zeros(len(v))
                delta[local] = offset(key, world[local])
                if not np.any(abs(delta[f])>.00001): continue
                new = v.copy()
                new[:,1] += delta
                touched = np.unique(f[(abs(delta[f])>.00001).any(axis=1)])
                new[touched,3:6]=kn5._normals(new[:,:3],f)[touched]
                edits[key]=kn5_patch.indices_payload(flat,node,f,new)
            return edits, list(edits)
        stats[file] = update_file(track / file, edit)
    return stats


def lower_parking(track, layout):
    # side_17_R and 17_b show a fringe of exposed loose rock, rising at the south end.
    # The pipe rail feet and their ground must descend by precisely the same displacement.
    shape=layout.ribbon(185.3,213.,-10.,-3.65)
    before=ground_layers(track,layout)[1]
    objects=source_placements(json.loads((BASE/'m10_placement.json').read_text()))
    pipe='m03_g_parking_pipe'
    feet=np.load(BASE/'m10_support_points.npz')[pipe]
    s0,d0=layout.coordinates(feet[:,:2])
    old_z=feet[:,2]
    shift=np.array([0.,0.,-.57])
    transform_parts(track,{pipe:objects[pipe]},{pipe:(np.eye(3),shift)})
    def delta(name,xyz):
        s,d=layout.coordinates(xyz[:,:2])
        # The width of the worn stone fringe grows from 0.3 m to 0.7 m.
        front=np.interp(s,[188.75,194.06,199.43],[-4.96,-4.78,-4.12])
        if name=='1WALL_m06_m03_g_parking_low':
            return np.full(len(s),shift[2])
        w=np.clip((s-185.3)/2.25,0,1)*np.clip((202.4-s)/2.4,0,1)
        # Carry the crest of the wall and the undistorted post bases together.
        w*=np.minimum(np.clip((-d-3.9)/np.maximum(.08,-front-3.9-.12),0,1),
                      np.clip((9.55+d)/2.70,0,1))
        drop=np.maximum(0.,xyz[:,2]-before(layout.at(s,-3.77))-.025)
        southern=np.maximum(w*shift[2],-drop)
        # Beyond the end of the pipe is the drive-in, flush with the gutter.
        # The earth backs up to the original rear stonework, left undisturbed.
        into=np.clip((s-198.0)/2.1,0,1)*np.clip((212.6-s)/1.4,0,1)
        behind=np.clip((9.0+d)/2.85,0,1)
        outer=np.clip((-d-3.73)/.28,0,1)
        return np.minimum(southern,-drop*into*behind*outer)
    def names(n):
        return (terrain_kind(n) in ('terrain','parcels') and not n.startswith('1ROAD_side_stub')
                or n.startswith(('m02_parking_gravel_','1ROAD_m06_north_parking','1WALL_m06_m03_g_parking_low')))
    stats=reshape(track,layout,shape.buffer(.6),delta,names)
    after=ground_layers(track,layout)[1]
    # The parking notice stands on the forecourt; the board and frame stay
    # rigidly attached while their common post follows the lower gravel.
    def notice(flat):
        key='1WALL_hk_m02_post_parking_notice_m02_metal'
        vv,ff=flat.nodes[key].mesh(flat.data);xyz=kn5_patch.world_vertices(vv)
        orig=xyz[:,:2].mean(0);dz=float(after(orig)[0]-xyz[:,2].min()-.018)
        edited={}
        for n in (key,'hk_m02_signs_m02_sign_parking','hk_m02_signs_m02_sign_metal'):
            node=flat.nodes[n];v,f=node.mesh(flat.data);w=kn5_patch.world_vertices(v)
            use=(np.linalg.norm(w[:,:2]-orig,axis=1)<.55)&(w[:,2]<xyz[:,2].max()+.55)
            if use.any():
                assert (use[f].all(1)==use[f].any(1)).all()
                val=v.copy();val[use,1]+=dz
                edited[n]=kn5_patch.indices_payload(flat,node,f,val)
        return edited,[*orig,float(xyz[:,2].min()+dz)]
    contact=update_file(track/MODEL,notice)
    bushes=[c for c in json.loads((WORK/'build_m08.final/m08_build.json').read_text())['north']['contacts']
            if c['id'].startswith('m08_north_shrub_')]
    origins=np.array([c['xyz'][0] for c in bushes])
    stations,lateral=layout.coordinates(origins[:,:2])
    affected=(stations>203.)&(stations<214.)&(lateral<0)
    dz=np.where(affected,after(origins[:,:2])-.012-origins[:,2],0.)
    dz[abs(dz)<.0005]=0
    def move_bushes(flat):
        edits={}
        for name,stride in [('hk_m08_north_undergrowth_m04_bark',20),('m08_north_undergrowth_leaf',28),
                            ('m08_north_undergrowth_leaf_back',28)]:
            node=flat.nodes[name];v,f=node.mesh(flat.data);values=v.copy()
            values[:,1]+=np.repeat(dz,stride)
            edits[name]=kn5_patch.indices_payload(flat,node,f,values)
        return edits,None
    update_file(track/MODEL,move_bushes)
    moved=[{'id':c['id'],'xyz':[(origins[i]+[0,0,dz[i]]).tolist()]} for i,c in enumerate(bushes) if dz[i]]
    return {pipe:shift.tolist()},stats,contact,moved


def improve_house_lot(track, layout, manifest, group):
    # GSI overhead survey: the green roof of H09 lies 1.6 m south of M10's ridge.
    # Rebuild the affected lot with the house's original surveyed foundation levels.
    from dataclasses import replace
    from .town import grid_drape
    obj=source_placements(json.loads((BASE/'m10_placement.json').read_text()))['m03_H09']
    shift=np.array([-.12,-1.63,0.])
    moved=replace(obj,delta=obj.delta+shift)
    bases=moved.bases()
    core=shapely.union_all([p for p,_ in bases]).convex_hull.buffer(.045,join_style='mitre')
    if core.intersects(layout.gutter_area):raise ValueError('H09が側溝と交差します')
    area=core.buffer(1.18).difference(layout.gutter_area.buffer(.009))
    # Keep the measured footing of every neighbouring garden item.
    with np.load(BASE/'m10_support_points.npz') as old:
        for key, feet in old.items():
            if key=='m03_H09':continue
            hull=shapely.MultiPoint(feet[:,:2]).convex_hull.buffer(.07)
            if hull.intersects(area) and not hull.intersects(core):area=area.difference(hull)
    land,floor=ground_layers(track,layout)
    lo=float(moved.xyz[:,2].min())+.007
    def level(x,y):
        xy=np.c_[x,y];pts=shapely.points(xy);din=shapely.distance(core,pts);dout=shapely.distance(area.boundary,pts)
        w=dout/np.maximum(din+dout,1e-9)
        return floor(xy)*(1-w)+lo*w
    for file in (MODEL,MAIN):
        def edit(flat):
            changes={}
            for n in flat.nodes.values():
                if not n.name.startswith('1GRASS_') or not n.sphere or not circle_hits(n.sphere,area.bounds):continue
                v,f=n.mesh(flat.data);v,f,stats=clip_triangles(v,f,area)
                if stats['clipped_triangles'] or stats['removed_triangles']:
                    changes[n.name]=kn5_patch.indices_payload(flat,n,f,v)
            return changes,list(changes)
        update_file(track/file,edit)
    for label,shape in [('core',core),('rim',area.difference(core))]:
        for i,(v,f,uv) in enumerate(grid_drape(shape,level,cell=2.0 if label=='core' else .72,uv_scale=2.6)):
            manifest.add_mesh(group,f'1GRASS_m11_north_H09_{label}_{i}',v,f,uv,'m05_gravel')
    transform={obj.key:(np.eye(3),shift)}
    for night in (False,True):transform_parts(track,{obj.key:obj},transform,night=night)
    return {obj.key:shift.tolist()}


def upstream_trees(track,layout):
    stream=Stream(layout)
    # The river and the strip in front of H15/H16 appear open in bridge_e and side_12_R.
    reach=stream.strip(-79,-19,-3.0,6.3)
    from . import forest_light
    models,_=forest_light.load_assets(forest_light.CATALOG)
    floor=ground_layers(track,layout)[1]
    def edit(flat):
        edits={};removed=[];changed=[];contacts=[]
        for n in flat.nodes.values():
            if not n.name.startswith('treelight_far_') or not n.sphere or not circle_hits(n.sphere,reach.buffer(24).bounds):continue
            v,f=n.mesh(flat.data)
            if not len(f) or len(v)%8:continue
            cards=kn5_patch.world_vertices(v).reshape(-1,8,3)
            roots=cards[:,:,:2].mean(axis=1)
            valid=np.zeros(len(roots),bool);valid[np.unique(f[:,0]//8)]=True
            take=shapely.contains_xy(reach,*roots.T)&valid
            removed.extend(roots[take].tolist())
            # Two July photographs show broad low crowns against the distant roofs;
            # the retained bank trees use the broadleaf part of the same course atlas.
            # Leave the taller spruce silhouettes on the mountain behind the houses.
            s,d=layout.coordinates(roots)
            bank=(s>95)&(s<120)&(d< -24)&(d> -86)&~take&valid
            verts=v.copy().reshape(-1,8,11)
            for i in np.flatnonzero(bank):
                uv=verts[i,:,6:8]
                if any(np.allclose(uv,m.uvs,atol=.001) for k,m in models.items() if k.startswith('far_broadleaf')):continue
                xy=roots[i]
                pts=shapely.Point(xy)
                if stream.line.distance(pts)>21.:continue
                z=floor(xy)[0]
                if not np.isfinite(z):continue
                branch='far_broadleaf_'+('a' if i%2 else 'b')
                dh=cards[i,:,2]-cards[i,:,2].min()
                h=min(dh.max(),7.4 if d[i]>-55 else 10.5)
                verts[i,:,1]=z-.022+dh*h/max(dh.max(),1.e-6)
                verts[i,:,6:8]=models[branch].uvs
                changed.append(xy.tolist());contacts.append({'id':f'm11_north_river_tree_{len(changed):02}','xyz':[[*xy,z-.022]]})
            if np.any(verts.reshape(v.shape)!=v) or take.any():
                edits[n.name]=kn5_patch.indices_payload(flat,n,f[~take[f[:,0]//8]],verts.reshape(v.shape))
        return edits,dict(removed=removed,bank_broadleaf=changed,contacts=contacts)
    return update_file(track/"yabitsu_trees_light.kn5",edit)


def surface_patches(manifest,group,layout,land):
    patches={
        # At the resolved panorama the porch is on the left-hand edge of the
        # concrete drive. Its edge turns south behind the planted gutter corner.
        'house_entry': ([(131.45,3.85),(135.40,3.85),(135.65,7.8),(130.86,9.04),
                         (129.02,10.65),(128.99,8.56),(129.56,7.0),(130.77,5.24)],'m05_apron'),
        'house_gravel': ([(129.02,10.65),(130.86,9.04),(135.65,7.8),(139.75,8.10),
                          (139.30,13.5),(138.95,17.9),(131.7,18.4),(131.25,14.0)],'m05_gravel')}
    result={}
    for key,(boundary,mat) in patches.items():
        area=outline(layout,boundary).difference(layout.gutter_area.buffer(.004))
        result[key]=_paint_surface(manifest,group,land,area,f'1ROAD_m11_north_{key}',mat)
    return result


def photographed_verges(track,layout,manifest,group):
    """石・砂利が見える既存斜面は同じ頂点のまま表面を替える。"""
    from collections import defaultdict
    zones={
        'stream':layout.ribbon(123.15,133.1,-5.25,-4.08),
        'lane':outline(layout,[(168.8,-4.03),(185.6,-4.01),(186.2,-5.78),(181.1,-7.15),
                               (182.5,-17.6),(178.0,-18.7),(172.4,-8.0),(168.8,-5.9)]),
        # side_18_R shows gravel below the rear retaining wall. At +208 its
        # toe sits about 11 m east of the centreline.
        'parking':layout.ribbon(185.2,213.92,-8.0,-3.74).union(
            outline(layout,[(206.2,-7.6),(209.5,-7.6),(209.1,-11.1),(207.1,-11.1)]))}
    area=shapely.union_all(list(zones.values()))
    shell=area.bounds
    per_region=defaultdict(list)
    def edit(flat):
        updates={}
        for name,n in flat.nodes.items():
            if (not name.startswith(('1GRASS_m02_verge','1GRASS_m06_parcels')) or
                    not n.sphere or not circle_hits(n.sphere,shell)):
                continue
            v,f=n.mesh(flat.data);world=kn5_patch.world_vertices(v);tri=world[f]
            ids=np.flatnonzero(in_bbox(tri[:,:,:2],shell))
            if not len(ids):continue
            t=tri[ids];norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            steep=(np.linalg.norm(norm[:,:2],axis=1)>.497*abs(norm[:,2])) & (abs(norm[:,2])>1.e-10)
            ids=ids[steep]
            if not len(ids):continue
            polygons=shapely.polygons(tri[ids,:,:2])
            active=np.ones(len(ids),bool);change=np.zeros(len(f),bool)
            for zone,shape in zones.items():
                # Verge triangles have sub-metre edges. The material must meet
                # the dry bank even where only the toe touches the photographed strip.
                use=active&shapely.intersects(shape,polygons)
                if not np.any(use):continue
                per_region[zone].extend(tri[ids[use]])
                change[ids[use]]=True;active[use]=False
            if change.any():updates[name]=kn5_patch.indices_payload(flat,n,f[~change])
        return updates,{k:len(v) for k,v in per_region.items()}
    stats=update_file(track/MODEL,edit)
    for zone,t in per_region.items():
        xyz=np.asarray(t).reshape(-1,3);f=np.arange(len(xyz)).reshape(-1,3)
        # Original collision triangles, including their shared edge coordinates.
        uv=np.c_[xyz[:,:2]@[.68,.73],xyz[:,2]+.24*(xyz[:,:2]@[-.73,.68])]
        material={'stream':'m07_bank_soil','lane':'m07_bank_soil','parking':'m05_gravel'}[zone]
        manifest.add_mesh(group,'1GRASS_m11_north_verge_'+zone,xyz,f,uv/1.6,material)
    return stats
