"""写真 h21_drive の庭の袖と、石積みを突き抜けた旧敷地の局所修正。"""
import numpy as np
import shapely

from .town import grid_drape

from . import kn5_patch
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .kominoge_t04_placement import Height
from .minoge_m06_audit import MODEL, read_surfaces
from .minoge_m07_lots import WALL


def courtyard_moves():
    # The two approved foundations overlap by 0.147 m². The gate feet and
    # the rooflines in yard25, m050_left and h23 constrain one common level.
    return {"m03_H25": [0., 0., -2.36], "m03_H23": [0., 0., -2.36]}


def behind_masonry(flat, layout):
    wall = flat.nodes[WALL]
    v, _ = wall.mesh(flat.data)
    xyz = kn5_patch.world_vertices(v)
    station, lateral = layout.coordinates(xyz[:, :2])
    near = (station >= 46) & (station <= 52)
    s, d, z = station[near], lateral[near], xyz[near, 2]
    bottom = np.array([z[np.abs(s-current)<.15].min() for current in s])
    high = z-bottom > .25
    lines = []
    for take in (~high,high):
        ordered = np.argsort(s[take])
        lines.append((s[take][ordered],d[take][ordered],z[take][ordered]))

    edits = {}
    vertices_lowered = {}
    area = layout.ribbon(47.95,50.40,4.03,4.80)
    for name,node in flat.nodes.items():
        if not name.startswith("1GRASS_m06_") or not circle_hits(node.sphere,area.bounds):
            continue
        vertices,faces = node.mesh(flat.data)
        points = kn5_patch.world_vertices(vertices)
        lo = np.asarray(area.bounds)[:2]-.05
        hi = np.asarray(area.bounds)[2:]+.05
        nearby = np.flatnonzero(((points[:,:2]>=lo)&(points[:,:2]<=hi)).all(axis=1))
        if not len(nearby):
            continue
        s, d = layout.coordinates(points[nearby,:2])
        (s0,d0,z0),(s1,d1,z1) = lines
        toe, crest = np.interp(s,s0,d0), np.interp(s,s1,d1)
        loz, hiz = np.interp(s,s0,z0), np.interp(s,s1,z1)
        t = np.clip((d-toe)/np.maximum(crest-toe,.01),0,1)
        # Where the soil and wall share a plan footprint, keep the backing
        # 2 cm inside the stone. Beyond the coping, tie back into the lot.
        cap = loz+(hiz-loz)*t-.02+np.maximum(d-crest,0)*.70
        influence = np.clip(np.minimum((s-47.95)/.35,(50.40-s)/.35),0,1)
        influence *= np.clip((4.80-d)/.16,0,1) * (d >= 4.03)
        delta = np.maximum(points[nearby,2]-cap,0)*influence
        used = np.unique(faces)
        take = (delta>.0005) & np.isin(nearby,used)
        if not take.any():
            continue
        data = vertices.copy()
        data[nearby[take],1] -= delta[take]
        edits[name] = kn5_patch.indices_payload(flat,node,faces,data)
        vertices_lowered[name] = {"count":int(take.sum()),"maximum_lowering_m":float(delta[take].max())}
    return edits,vertices_lowered


def entrance_court(manifest, group, flat, edits, track, layout, ground):
    # m050_left and yard25 show the accordion gate on the downhill side
    # of the garage. Beyond it the tan house and the white garage share
    # a near-level court. The planted strip ends at the gate.
    def path(stations):
        return np.vstack([layout.at(s,d)[0] for s,d in stations])

    sleeve = [(42.93-.20*(d-4.114),d) for d in (4.114,4.4,4.75,5.15,5.55,5.95,6.30)]
    rear = [(44.85,8.95),(40.05,13.70),(39.5,14.0),(33.,8.0),(29.05,8.28)]
    street = [(s,3.45) for s in np.arange(30.,43.,.4)]
    region = shapely.Polygon(path([*street,*sleeve,*rear])).buffer(0)
    old = Height(np.concatenate(list(ground.values())))
    protected = []
    for kind in ("road","gutter"):
        t = ground[kind]
        sel = in_bbox(t[:,:,:2],region.bounds)
        protected.extend(shapely.polygons(t[sel,:,:2]))
    region = region.difference(shapely.union_all(protected))
    with np.load(track.parent/"m07_support_points.npz") as sites:
        houses = shapely.union_all([shapely.MultiPoint(sites[k][:,:2]).convex_hull for k in courtyard_moves()])
        level = float(sites["m03_H25"][:,2].min())+.007
    if not 313.9<level<314.15:
        raise ValueError("H25・H23の確定した土間高を先に配置してください")
    # Along the street the gate and gutter are fixed. At the two short
    # sides the new bench meets the original soil; the concrete sleeve
    # forms the one surveyed vertical edge on its uphill side.
    outer_s = np.arange(28.,46.01,.1)
    near_gutter = Height(ground['gutter'])
    z = near_gutter(layout.at(outer_s,layout.width(outer_s,1)+.53))
    valid = np.isfinite(z)
    joins = shapely.MultiLineString([path([rear[-1],street[0]]),
                                     path([sleeve[-1],rear[0]])])
    def design(x,y):
        xy = np.c_[x,y]
        s,d=layout.coordinates(xy)
        pt=shapely.points(xy)
        verge=np.interp(s,outer_s[valid],z[valid])+.02
        away=np.maximum(d-(layout.width(s,1)+.60),0)
        boundary_weight=np.clip(1-away/2.1,0,1)
        boundary_weight*=np.clip(shapely.distance(pt,houses)/.55,0,1)
        surface=level+boundary_weight*(verge-level)
        blend=np.clip(shapely.distance(pt,joins)/1.15,0,1)
        blend=np.maximum(blend,np.clip(1-shapely.distance(pt,houses)/.28,0,1))
        previous=old(xy)
        return np.where(np.isfinite(previous),previous+(surface-previous)*blend,surface)

    touched = {}
    for key,node in flat.nodes.items():
        if not key.startswith(("1GRASS_m06_","1GRASS_m02_verge_")) or not circle_hits(node.sphere,region.bounds):
            continue
        v,f=node.mesh(flat.data)
        if key in edits:
            offset=node.vertices_at-node.start
            v=np.frombuffer(edits[key],"<f4",offset=offset,count=node.vertex_count*11).reshape(-1,11)
        updated,faces,stats=clip_triangles(v,f,region)
        if stats['clipped_triangles'] or stats['removed_triangles']:
            edits[key]=kn5_patch.indices_payload(flat,node,faces,updated)
            touched[key]=stats['clipped_triangles']+stats['removed_triangles']
    gravel = region.intersection(layout.ribbon(28,35.56,3,16))
    walk = region.difference(gravel)
    for name,area,mat in (("1ROAD_m07_h25_court",walk,"m05_apron"),
                          ("1GRASS_m07_h25_gravel",gravel,"m05_gravel")):
        for i,(v,f,uv) in enumerate(grid_drape(area,design,cell=.32,uv_scale=3.2)):
            manifest.add_mesh(group,f"{name}_{i}",v,f,uv,mat)
    return design,{"source_photos":["around/sv/m050_left.png","around/sv/yard25.png","around/sv/h23.png"],
                   "house_base_m":level-.007,"court_m":level,"paved_m2":walk.area,
                   "gravel_m2":gravel.area,"terrain_faces_cut":touched}


def add_edges(manifest, group, track, layout):
    ground,_ = read_surfaces(track,layout)
    with kn5_patch.open_flat(track/MODEL) as flat:
        courtyard, court_stats = None, None
        edits, settled = behind_masonry(flat,layout)
        if "m02_concrete" not in flat.materials:
            raise ValueError("庭の袖に使う既存コンクリート仕上げが見つかりません")
        courtyard, court_stats = entrance_court(manifest,group,flat,edits,track,layout,ground)
    height = Height(np.concatenate(list(ground.values())))
    # The low, grey side return in h21_drive / m050_left lies on the
    # downhill end of the diamond masonry. Its hidden length is estimated
    # from the visible slab, not continued around the rest of the garden.
    d = np.array([4.114,4.40,4.75,5.15,5.55,5.95,6.30])
    front_s = 42.93-.20*(d-d[0])
    outside = np.vstack([layout.at(s,offset)[0] for s,offset in zip(front_s,d,strict=True)])
    back = np.vstack([layout.at(43.24-.045*(offset-d[0]),offset)[0] for offset in d])
    top_z = 315.835+.062*(d-d[0])
    back_z = height(back)+.012
    top = np.c_[outside,top_z]
    rear = np.c_[back,back_z]
    footing = np.minimum(height(outside),courtyard(*outside.T))
    foot = np.c_[outside, np.minimum(top_z-.012,footing-.04)]
    toe_at_wall = np.r_[back[0],314.50]
    xyz = np.r_[top,foot,rear,toe_at_wall[None]]
    n=len(d)
    faces=[]
    for i in range(n-1):
        faces.extend([[i,n+i,n+i+1],[i,n+i+1,i+1],
                      [i,i+1,2*n+i+1],[i,2*n+i+1,2*n+i]])
    faces.extend([[0,2*n,3*n],[0,3*n,n]])
    faces=np.asarray(faces)
    # Orient each side into the open street/garden. The narrow upper face
    # needs a top-facing winding regardless of the road's compass direction.
    forward=(layout.at(43.34,4.5)-layout.at(43.24,4.5))[0]
    roadward=(layout.at(43.24,4.40)-layout.at(43.24,4.50))[0]
    wanted=np.repeat(np.array([np.r_[-forward,0],np.r_[-forward,0],[0,0,1],[0,0,1]])[None],
                     n-1,axis=0).reshape(-1,3)
    wanted=np.r_[wanted,[np.r_[roadward,0],np.r_[roadward,0]]]
    normals=np.cross(xyz[faces[:,1]]-xyz[faces[:,0]],xyz[faces[:,2]]-xyz[faces[:,0]])
    flip=(normals*wanted).sum(axis=1)<0
    faces[flip]=faces[flip,::-1]
    # UV axes follow each face; retain the scale of the neighbouring concrete.
    tri=xyz[faces]
    uv=np.empty((len(faces),3,2))
    for i,points in enumerate(tri):
        axis=points[1]-points[0]
        axis/=np.linalg.norm(axis)
        normal=np.cross(points[1]-points[0],points[2]-points[0])
        normal/=np.linalg.norm(normal)
        second=np.cross(normal,axis)
        uv[i]=np.c_[points@axis,points@second]/3.
    name="1WALL_m07_h21_garden_return"
    manifest.add_mesh(group,name,tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),
                      uv.reshape(-1,2),"m02_concrete")
    return edits, {"source_photos":["around/sv/h21_drive.png","around/sv/m050_left.png"],
                   "concrete_return":{"node":name,"width_m":float(d[-1]-d[0]),
                                      "station_m":front_s.tolist(),"faces":len(faces)},
                   "old_parcel_behind_stone":settled,"entrance_court":court_stats}


def clear_court_grass(track, layout):
    """土間・砂利・下降した2棟に重なる旧草株を、保存済みの両面メッシュから除く。"""
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    track = Path(track)
    with np.load(track.parent/"m07_support_points.npz") as sites:
        occupied = [shapely.MultiPoint(sites[k][:,:2]).convex_hull for k in courtyard_moves()]

    path = track/MODEL
    removed = None
    faces_removed = {}
    with kn5_patch.open_flat(path) as flat:
        courtyards = [n for n in flat.nodes.values()
                      if n.name.startswith(("1ROAD_m07_h25_court_","1GRASS_m07_h25_gravel_"))]
        if len(courtyards) < 2:
            raise ValueError("草株の除去には組み込み済みの土間と砂利が必要です")
        for node in courtyards:
            v, f = node.mesh(flat.data)
            xy = kn5_patch.world_vertices(v)[f,:2]
            occupied.append(shapely.union_all(shapely.polygons(xy),grid_size=.00001))
        region = shapely.union_all(occupied)
        edits = {}
        for name in ("m04_grass","m04_grass_back"):
            node = flat.nodes[name]
            v, f = node.mesh(flat.data)
            # blade_clumps(..., stems=3): one plant contains three five-vertex
            # blades. The back mesh reverses winding but retains their indices.
            plants = kn5_patch.world_vertices(v).reshape(-1,3,5,3)
            ids = f.astype(np.int32)//15
            if np.any(ids!=ids[:,:1]):
                raise ValueError(f"{name}: 別の草株をつなぐ面が含まれます")
            live = np.unique(ids[:,0])
            hulls = shapely.convex_hull(shapely.multipoints(plants[live,:,:,:2].reshape(-1,15,2)))
            gone = live[shapely.intersects(hulls,region)]
            if removed is None:
                removed = gone
                xyz = plants[gone].reshape(-1,3)
                roots = plants[gone,:,:2,:].mean(axis=(1,2))
            elif not np.array_equal(removed,gone):
                raise ValueError("草株の表面と裏面の除去範囲が異なります")
            take = np.isin(ids[:,0],gone)
            faces_removed[name] = int(take.sum())
            if take.any():
                edits[name] = kn5_patch.indices_payload(flat,node,f[~take])
        if edits:
            with NamedTemporaryFile(dir=track, prefix=".m07-court-grass-",delete=False) as out:
                temp = Path(out.name)
            try:
                flat.patch(temp,edits)
                kn5_patch.verify_patch(flat,temp,edits)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    s,d = layout.coordinates(roots[:,:2]) if len(roots) else ([],[])
    return {"removed_clumps":len(removed),"clump_indices":removed.tolist(),
            "faces_removed":faces_removed,
            "removed_bounds_xyz_m":[xyz.min(0).tolist(),xyz.max(0).tolist()] if len(xyz) else [],
            "roots_xyz_m":roots.tolist(),
            "root_station_and_lateral_bounds_m":[[float(min(s)),float(min(d))],
                                                 [float(max(s)),float(max(d))]] if len(s) else []}
