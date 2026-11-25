"""蓑毛 M08 の石垣端、折り返し場南口、向かいの枝道と植え込み。"""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m06_audit import MODEL, read_surfaces, source_placements
from .minoge_m06_ground import constrained_tin
from .minoge_m07_stage import transform_parts

BASE = WORK / 'build_m07.final'


def outline(layout, sd):
    # A straight ENU chord cuts inside the bend by over one metre at the
    # plaza entrance. Interpolate in station/lateral space before projection.
    knots=np.array(sd,dtype=float)
    edges=[]
    for a,b in zip(knots,np.roll(knots,-1,axis=0)):
        count=max(1,int(np.ceil(np.linalg.norm(b-a)/.30)))
        edges.extend(np.linspace(a,b,count,endpoint=False))
    s,d=np.asarray(edges).T
    return shapely.Polygon(layout.at(s,d)).buffer(0)


def field_footprints(tri, region):
    near = tri[in_bbox(tri[:, :, :2], region.bounds)]
    return shapely.union_all(shapely.polygons(near[:, :, :2]), grid_size=.00003)


def cut_ground(track, region):
    """切り口と旧地形の辺の交点を返す。外側に残る面の座標と合わせる。"""
    edges, counts = [], {}
    for file in (MAIN, MODEL):
        path = track / file
        tmp = path.with_suffix('.central.tmp')
        edits = {}
        with kn5_patch.open_flat(path) as flat:
            for name, node in flat.nodes.items():
                if not name.startswith('1GRASS_') or not node.sphere or not circle_hits(node.sphere, region.bounds):
                    continue
                v, f = node.mesh(flat.data)
                v2, f2, stats = clip_triangles(v, f, region)
                if not (stats['removed_triangles'] or stats['clipped_triangles']):
                    continue
                xyz = kn5_patch.world_vertices(v2[len(v):])
                boundary = shapely.distance(shapely.points(xyz[:, :2]), region.boundary) < .00025
                edges.extend(xyz[boundary])
                edits[name] = kn5_patch.indices_payload(flat, node, f2, v2)
                counts[name] = stats
            if edits:
                flat.patch(tmp, edits)
                kn5_patch.verify_patch(flat, tmp, edits)
        if edits:
            tmp.replace(path)
    return np.asarray(edges), counts


def surface_part(poly, z_func, fixed, boundary_levels, mat, name, manifest, group):
    """道路・敷地の縁と支持点を拘束して、舗装と土の境界を共有する。"""
    # Ignore sub-millimetre remnants of the old floating-point mesh boundary.
    chunks = [p for p in shapely.get_parts(poly) if p.geom_type == 'Polygon' and p.area > .0001]
    tris = []
    for i, area in enumerate(chunks):
        area = area.segmentize(.23)
        edge = shapely.get_coordinates(area.boundary)
        lo, hi = np.array(area.bounds).reshape(2, 2)
        gx, gy = np.meshgrid(*[np.arange(a, b, .36) for a, b in zip(lo, hi)])
        xy = np.c_[gx.ravel(), gy.ravel()]
        xy = xy[shapely.contains_xy(area, *xy.T)]
        on_boundary = shapely.distance(shapely.points(boundary_levels[:, :2]), area.boundary) < .0003
        inter = boundary_levels[on_boundary]
        fixed_here = fixed[shapely.intersects_xy(area.buffer(.00004), *fixed[:, :2].T)]
        pts = np.r_[np.c_[edge, z_func(edge)], np.c_[xy, z_func(xy)], inter, fixed_here]
        # The last row at each position carries the original edge or surveyed support.
        _, idx = np.unique(pts[::-1, :2].round(5), axis=0, return_index=True)
        pts = pts[::-1][idx]
        v, z, _, f = constrained_tin(pts[:, :2], pts[:, 2], np.zeros(len(pts)), area)
        v = np.c_[v, z]
        # CDT produces CCW faces. Ignore the tiny bridge generated at touching corners.
        tri = v[f]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        f = f[normal[:, 2] > 1.e-8]
        if len(f):
            manifest.add_mesh(group, name + f'_{i}', v, f, v[:, :2] / 3.2, mat)
            tris.extend(v[f])
    return np.asarray(tris)


def add_central_ground(track, layout, manifest, group, ground, floor, objects, supports, moves):
    west = outline(layout, [(46.8,3.85), (70.,3.85), (70.,13.4), (62.,13.5),
                            (59.,9.3), (51.,8.), (46.8,6.8)])
    east = outline(layout, [(48., -3.7), (70., -3.7), (68., -9.8), (61., -14.),
                            (57.2, -18.5), (51.6,-20.), (48.5,-17.8), (51.4,-11.), (49.,-7.)])
    mask = west.union(east)
    keep = []
    for k in ('road', 'gutter', 'yard', 'photo_wall'):
        keep.append(field_footprints(ground[k], mask))
    # The existing branch and its apron are surveyed. Join their real boundaries.
    for file in (MAIN, MODEL):
        with kn5_patch.open_flat(track/file) as flat:
            for n in flat.nodes.values():
                if n.name.startswith(('1ROAD_side_stub_', '1ROAD_m06_east_')) and n.sphere and circle_hits(n.sphere,mask.bounds):
                    v, f = n.mesh(flat.data)
                    keep.append(field_footprints(kn5_patch.world_vertices(v)[f],mask))
    for obj in objects.values():
        if obj.row.get('source_group') == 'houses' and mask.intersects(obj.shape):
            keep.extend(b.buffer(.025) for b, z in obj.bases())
    mask = mask.difference(shapely.union_all(keep)).buffer(0)
    # Keep small slivers created by a triangle/road boundary in the original mesh.
    mask = shapely.union_all([p for p in shapely.get_parts(mask) if p.geom_type=='Polygon' and p.area>.05])
    # The public driveway starts beyond H21's gate. At the shop it joins the old yard.
    west_apron = outline(layout, [(54.9,3.75),(67.5,3.75),(67.6,8.65),(65.9,8.15),
                                  (64.,8.12),(62.2,7.7),(61.65,6.2),(61.4,4.95),(59.5,4.69),(59.1,4.35),(57.6,4.22),(55.1,4.21)])
    # Concrete strip at the fork, plus the short asphalt access south of its planted nose.
    east_apron = outline(layout, [(50.8,-3.75),(66.9,-3.75),(66.5,-7.2),(64.4,-11.4),
                                  (58.4,-12.3),(56.1,-6.65),(55.15,-7.5),(53.1,-13.2),
                                  (54.0,-18.5),(51.5,-19.1),(49.8,-16.8),(51.1,-10.8)])
    west_apron = west_apron.intersection(mask)
    east_apron = east_apron.intersection(mask)
    border, cut_counts = cut_ground(track, mask)
    if not len(border):
        raise ValueError('広場南口の地形が見つかりません')
    road = Height(ground['road'])
    gutter = Height(ground['gutter'])
    # Extend the measured grade of the old bay through the new opening.
    # The upper and lower grade envelopes each match the surveyed points.
    y = ground['yard']
    anchors = np.unique(y[in_bbox(y[:,:,:2],west_apron.buffer(2.6).bounds)].reshape(-1,3),axis=0)
    station = np.arange(54.,68.01,.1)
    gutter_xy = layout.at(station,layout.width(station,1)+.585)
    gutter_z = gutter(gutter_xy)
    anchors = np.r_[anchors,np.c_[gutter_xy[np.isfinite(gutter_z)],gutter_z[np.isfinite(gutter_z)]]]
    def apron_z(xy):
        distance = cdist(xy,anchors[:,:2])
        return .5*((anchors[:,2]-.127*distance).max(1)+(anchors[:,2]+.127*distance).min(1))

    fixed, movable = [], []
    for key, pts in supports.items():
        shifted = pts + moves.get(key, 0)
        select = shapely.intersects_xy(mask.buffer(.0003), *shifted[:, :2].T)
        if select.any():
            loc = shifted[select]
            fixed.append(np.c_[loc[:,:2], loc[:,2]+.007])
            if key in moves:
                movable.append(np.c_[loc[:,:2],loc[:,2]+.007])
    fixed = np.concatenate(fixed)
    mt = np.concatenate(movable)
    move_tree = cKDTree(mt[:,:2])

    def design(xy):
        if not len(xy):
            return np.empty(0)
        s,d = layout.coordinates(xy)
        original = floor(xy)
        edge = layout.at(s, np.where(d>0,layout.width(s,1)+.5,-layout.width(s,-1)-.5))
        curb = gutter(edge)
        curb = np.where(np.isfinite(curb),curb,road(layout.at(s))-.12)
        # Shop side has a crossfall towards its forecourt. The smaller fork follows
        # its two existing branches; the green strip shown at the mouth is pavement.
        west_z = apron_z(xy)
        east_z = curb + np.clip(-d-4.12,0,15)*.062
        inside_west = d>0
        in_w = shapely.distance(shapely.points(xy),west_apron)
        in_e = shapely.distance(shapely.points(xy),east_apron)
        weight = np.where(inside_west,np.clip(1-in_w/2.15,0,1),np.clip(1-in_e/1.3,0,1))
        original = np.where(np.isfinite(original), original, np.where(inside_west,west_z,east_z))
        result = original + weight*(np.where(inside_west,west_z,east_z)-original)
        distance, idx = move_tree.query(xy)
        weight = np.maximum(1-distance/.75,0)**2
        result += weight*(mt[idx,2]-result)
        # The running gutter, old yard, H21 and H20 all meet exactly at the cut.
        inset = shapely.distance(shapely.points(xy),mask.boundary)
        blend = np.clip(inset/.34,0,1)
        result = original + blend*(result-original)
        # The adjacent soil is regraded into the apron. Its previous hump is
        # not a height constraint at the edge of the paving.
        ease = np.clip(1-in_w/.6,0,1)
        return result + ease*(west_z-result)

    parts = []
    for area, mat, tag in ((west_apron,'m05_apron','west_entry'),
                           (east_apron,'m05_apron','fork_entry'),
                           (mask.difference(west_apron.union(east_apron)),'m02_ground','garden')):
        name = ('1GRASS_' if tag=='garden' else '1ROAD_') + 'm06_m08_central_' + tag
        use_border = border.copy()
        close_to_paving = shapely.distance(shapely.points(use_border[:,:2]),west_apron)<.001
        use_border[close_to_paving,2] = apron_z(use_border[close_to_paving,:2])
        use_fixed = fixed if tag!='west_entry' else fixed[:0]
        if tag=='west_entry':
            name='1ROAD_m06_yard_m08_entry'
        t = surface_part(area,design,use_fixed,use_border,mat,name,manifest,group)
        if tag=='west_entry':
            from .minoge_m06_audit import surface_stats
            combined = surface_stats(np.r_[ground['yard'],t.astype('f4').astype(float)])

        if len(t):
            parts.append(t)
    # Remove grass rooted in newly paved driveways. A clump has three
    # five-vertex blades. Remove complete clumps on both rendered sides.
    del_grass={}
    path=track/MODEL
    paved=west_apron.union(east_apron)
    tmp=path.with_suffix('.central_herbs.tmp')
    with kn5_patch.open_flat(path) as flat:
        edits={}
        for name in ('m04_grass','m04_grass_back'):
            node=flat.nodes[name]
            v,f=node.mesh(flat.data)
            blades=kn5_patch.world_vertices(v).reshape(-1,3,5,3)
            roots=blades[:,:,:2,:2].mean(axis=(1,2))
            remove=shapely.intersects_xy(paved.buffer(.06),*roots.T)
            selected=remove[f[:,0]//15]
            if selected.any():
                edits[name]=kn5_patch.indices_payload(flat,node,f[~selected])
            del_grass[name]=int(np.unique(f[selected,0]//15).size)
        if edits:
            flat.patch(tmp,edits)
            kn5_patch.verify_patch(flat,tmp,edits)
    if edits:
        tmp.replace(path)
    new = Height(np.concatenate(parts))
    def after(xy):
        z=new(xy)
        return np.where(np.isfinite(z),z,floor(xy))

    check={}
    for k,v in moves.items():
        feet=supports[k]+v
        diff=feet[:,2]-after(feet[:,:2])
        check[k] = {'supports':len(feet),'min_m':float(diff.min()),'max_m':float(diff.max())}
    return after, {'west_apron_area_m2':west_apron.area,'fork_apron_area_m2':east_apron.area,
                   'terrain_m2':mask.area,'cleared_grass':del_grass,'combined_yard':combined,'cut_faces':cut_counts,'moved_support_check':check}


def wall_end(manifest, group, layout, floor):
    # Both ends come from the M07 sleeve and the heel of H21's masonry.
    s=np.array([42.92,43.085,43.25]); xy=layout.at(s,4.091)
    base=floor(xy)-.008
    top=np.c_[xy,[315.835,315.835,315.835]]
    foot=np.c_[xy,base]
    back=layout.at(s,4.124)
    p=Parts()
    for i in range(len(s)-1):
        q=[foot[i],foot[i+1],top[i+1],top[i]]
        # Winding toward the carriageway.
        toward=layout.at(s[i],3.9)[0]-xy[i]
        if np.cross(q[1]-q[0],q[2]-q[0])[:2]@toward<0: q=q[::-1]
        p.quad('m02_concrete',q,[[0,0],[.13,0],[.13,.52],[0,.52]])
        q=np.array([top[i],top[i+1],np.r_[back[i+1],315.835],np.r_[back[i],315.835]])
        if np.cross(q[1]-q[0],q[2]-q[0])[2]<0:q=q[::-1]
        p.quad('m02_concrete',q,[[0,0],[.13,0],[.13,.03],[0,.03]])
    emit(p,manifest,group,'wall_end')
    return {'id':'m08_central_h21_wall_end','xyz':foot.tolist()}


def emit(parts, manifest, group, label):
    for _,v,f,uv,mat,_ in parts.items(label,''):
        manifest.add_mesh(group,'m08_central_'+label+'_'+mat,v,f,uv,mat)


def plant_tufts(manifest,group,layout,floor,sd,rng,contacts):
    parts=Parts()
    for i,(s,d,h,r) in enumerate(sd):
        xy=layout.at(s,d)[0];z=floor([xy])[0]
        root=np.r_[xy,z-.012]
        parts.cyl('m04_bark',root,np.r_[xy,z+.56*h],.027,seg=5)
        for j in range(4):
            off=rng.uniform(-.23,.23,2)*r
            center=np.r_[xy+off,z+h*(.43+.06*j)]
            for v,_,uv in leaf_cluster(center,[r*.75,r*.62,h*.43],rng,6):
                parts.quad('m07_bank_leaf',v,uv)
        contacts.append({'id':f'm08_central_fork_shrub_{i:02}','xyz':[root.tolist()]})
    emit(parts,manifest,group,'fork_shrubs')


def roadside_hedge(manifest,group,layout,floor,contacts):
    # east_reverse shows two distinct clipped hedges separated by a garden path.
    # The southern part turns in behind the notice boards (east_boards, m05_10_b).
    points=layout.at([78.65,80.00,81.65,81.95,81.8],[-4.85,-4.54,-4.31,-4.74,-6.65])
    line=shapely.LineString(points)
    d=np.linspace(0,line.length,1+int(np.ceil(line.length/.26)))
    front=shapely.get_coordinates(shapely.line_interpolate_point(line,d))
    tan=np.gradient(front,axis=0);tan/=np.linalg.norm(tan,axis=1)[:,None]
    inward=np.c_[tan[:,1],-tan[:,0]]
    p=Parts()
    rng=np.random.default_rng(881)
    ground=floor(front)
    back=front+.17*inward
    feet=np.c_[front,ground-.012]
    rear=np.c_[back,floor(back)-.012]
    cap=np.c_[front,ground+.47]
    ridge=np.c_[back,ground+.47]
    def strip(a,b,mat,want):
        for j in range(len(a)-1):
            xyz=np.array([a[j],a[j+1],b[j+1],b[j]])
            if np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])@want[j]<0:xyz=xyz[::-1]
            tex=(np.c_[xyz[:,:2]@tan[j],xyz[:,2]]/.74 if abs(want[j,2])<.5 else xyz[:,:2]/.74)
            p.quad(mat,xyz,tex)
    outward=np.c_[-inward,np.zeros(len(d))]
    up=np.tile([0,0,1.],(len(d),1))
    strip(feet,cap,'m02_concrete',outward)
    strip(rear,ridge,'m02_concrete',-outward)
    strip(cap,ridge,'m02_concrete',up)
    # The dark block face projects below the foliage. Garden shrubs sit in the soil behind it.
    root=front+.50*inward
    base=floor(root)
    foliage_z=ground + 2.27 + .10*np.sin(d*1.24)+rng.uniform(-.045,.045,len(d))
    bands=[]
    for offset,fraction in ((.16,.17),(-.08,.32),(-.10,.82),(.03,.94),(.38,1.0),(.78,.94),(1.02,.74),(.97,.24),(.66,.12)):
        xy=front+offset*inward
        bands.append(np.c_[xy,ground+fraction*(foliage_z-ground)])
    for i in range(len(bands)-1):
        normals=outward if i<3 else (up if i<5 else -outward)
        strip(bands[i],bands[i+1],'m07_plaza_hedge',normals)
    for j in (0,len(d)-1):
        ring=np.array([b[j] for b in bands])
        center=ring.mean(0)
        for a,b in zip(ring,np.roll(ring,-1,axis=0)):
            tri=np.array([center,a,b])
            if np.cross(a-center,b-center)[:2]@tan[j]*(1 if j else -1)<0:tri=tri[::-1]
            p.tri('m07_plaza_hedge',tri,np.c_[tri[:,:2]@inward[j],tri[:,2]]/.72)
    # Irregular leaf sprays wrap the near corner as well as the long face.
    # Stagger their height and projection so the card edges do not form rows.
    for j,span in enumerate(np.diff(d)):
        for _ in range(31):
            t=rng.random()
            h=rng.uniform(.24,1.01)
            xy=(1-t)*front[j]+t*front[j+1]
            normal=(1-t)*inward[j]+t*inward[j+1]
            xy+=normal*(rng.uniform(-.16,-.08)+max(0.,h-.84)*1.3)
            foot=(1-t)*ground[j]+t*ground[j+1]
            high=(1-t)*foliage_z[j]+t*foliage_z[j+1]
            v=np.r_[xy,foot+h*(high-foot)]
            a=np.r_[tan[j]*rng.uniform(.075,.16),rng.uniform(-.065,.065)]
            b=np.r_[normal*rng.uniform(-.06,.04)+tan[j]*rng.uniform(-.04,.04),rng.uniform(.08,.14)]
            p.quad('m07_plaza_shoot',[v-a-b,v+a-b,v+a+b,v-a+b],[[0,0],[1,0],[1,1],[0,1]])
    for i in range(1,len(root),3):
        p.cyl('m04_bark',np.r_[root[i],base[i]-.01],np.r_[root[i],ground[i]+1.3],.037,6)
    emit(p,manifest,group,'notice_hedge')
    contacts.extend([{'id':'m08_central_notice_blocks','xyz':np.r_[feet,rear].tolist()},
                     {'id':'m08_central_notice_privet','xyz':np.c_[root[1::3],base[1::3]-.01].tolist()}])
    return float(line.length)


def apply(track, layout, manifest, group):
    track=Path(track)
    objects=source_placements(json.loads((BASE/'m07_placement.json').read_text()))
    with np.load(BASE/'m07_support_points.npz') as src:
        supports=dict(src)
    along=(layout.at(58.05)-layout.at(57.95))[0]
    along/=np.linalg.norm(along)
    left=(layout.at(58.,1.)-layout.at(58.))[0]
    moves={'m03_g_west_gate':np.r_[-2.5*along-.40*left,-1.18],
           'm03_g_gable_yard':np.r_[1.25*along+.20*left,-.48],
           'm03_g_west_return':np.array([0.,0.,-.56])}
    moved=transform_parts(track, objects, {k:(np.eye(3),v) for k,v in moves.items()})
    ground,_=read_surfaces(track,layout)
    floor=Height(np.concatenate(list(ground.values())))
    contacts=[wall_end(manifest,group,layout,floor)]
    after, terrain=add_central_ground(track,layout,manifest,group,ground,floor,objects,supports,moves)
    rng=np.random.default_rng(8806)
    sites=[]
    # Use the planted fork from both directions. Do not put shrubs on the lane or in driveways.
    for s,d,h,r in [(54.6,-10.8,1.36,.73),(54.3,-12.0,1.57,.85),(54.4,-13.3,1.88,.89),
                    (54.2,-14.5,1.92,1.0),(53.9,-15.6,2.04,.96),(53.9,-16.7,1.93,1.04),
                    (54.25,-18.0,2.30,1.17),(53.4,-19.1,2.27,1.17),
                    (56.1,-6.85,.52,.46),(55.9,-7.7,.84,.58),(55.6,-8.6,1.03,.59),
                    (55.3,-9.4,.97,.65),(55.1,-10.1,1.25,.7),
                    (50.35,-6.9,1.08,.78),(50.6,-8.3,1.65,1.10),(49.8,-9.5,1.81,1.2),
                    (49.6,-11.3,1.84,1.09),(49.1,-13.1,1.91,1.2),(48.7,-14.6,2.12,1.04)]:
        sites.append((s,d,h,r))
    plant_tufts(manifest,group,layout,after,sites,rng,contacts)
    length=roadside_hedge(manifest,group,layout,after,contacts)
    return {'placement_moves_enu_m':{k:v.tolist() for k,v in moves.items()},'moved_triangles':moved,
            'terrain':terrain,'contacts':contacts,'notice_hedge_run_m':length,
            'photos':{4:['around/sv/h21_drive.png','around/sv/m050_left.png'],
                      5:['around/sv/bus_up.png','around/sv/m025_left.png','facilities/sv/shop_road.png'],
                      6:['around/sv/m025_right.png','around/sv/h18_entrance.png','around/sv/geom21_0.png'],
                      7:['facilities/sv/east_reverse.png','facilities/sv/east_boards.png','around/sv/p000_right.png']}}


def settle_fork_gutter(track, layout):
    """枝道入口の新設面を、切り口に残る旧地形の底でなく側溝の上端に合わせる。"""
    import struct

    from . import kn5

    track = Path(track)
    # At each survey station, the vertical outer side of the gutter contains
    # two vertices with the same XY. The upper one is the pavement connection.
    with kn5_patch.open_flat(track/MAIN) as source:
        parts = []
        from .minoge_m02_ground import GUTTER
        area = layout.ribbon(45.,72.,-4.3,-3.9)
        for n in source.nodes.values():
            if GUTTER.fullmatch(n.name) and n.sphere and circle_hits(n.sphere,area.bounds):
                v,f = n.mesh(source.data)
                xyz = kn5_patch.world_vertices(v)[np.unique(f)]
                parts.extend(xyz[shapely.intersects_xy(area,*xyz[:,:2].T)])
    points=np.asarray(parts)
    station,offset=layout.coordinates(points[:,:2])
    outer=np.abs(-offset-layout.width(station,-1)-.60)<.004
    stations=np.rint(station[outer]).astype(int)
    points=points[outer]
    knots=np.array([group[group[:,2].argmax()] for s in np.unique(stations)
                    for group in [points[stations==s]]])
    if len(knots)<23:
        raise ValueError('枝道前の既存側溝の上端が不足しています')
    arc=np.r_[0.,np.linalg.norm(np.diff(knots[:,:2],axis=0),axis=1).cumsum()]
    lip=shapely.LineString(knots[:,:2])
    path=track/MODEL
    tmp=path.with_suffix('.central-gutter.tmp')
    edits,rows={},{}
    with kn5_patch.open_flat(path) as flat:
        for name,n in flat.nodes.items():
            if not name.startswith(('1ROAD_m06_m08_central_fork_entry_', '1GRASS_m06_m08_central_garden_')):
                continue
            v,f=n.mesh(flat.data)
            xyz=kn5_patch.world_vertices(v)
            loc=shapely.points(xyz[:,:2])
            # The old clips were projected back into 32-bit KN5 coordinates.
            # Vertices on the shared line differ by less than 1 mm in XY.
            along=shapely.line_locate_point(lip,loc)
            on_lip=shapely.distance(loc,lip)<.0013
            if not on_lip.any():
                continue
            target=np.interp(along,arc,knots[:,2]).astype('<f4')
            selected=on_lip & (v[:,1]!=target)
            if not selected.any():
                continue
            vertices=v.copy()
            vertices[selected,1]=target[selected]
            pos=vertices[:,:3].astype(float)
            normals=kn5._normals(pos,f)
            tangents=kn5._tangents(pos,vertices[:,6:8],normals,f)
            # Retain untouched encoded normals and tangents elsewhere.
            neighbors=np.unique(f[selected[f].any(1)])
            vertices[neighbors,3:6]=normals[neighbors]
            vertices[neighbors,8:11]=tangents[neighbors]
            old_delta=xyz[selected,2]-target[selected].astype(float)
            rows[name]={'vertices':int(selected.sum()),'old_range_above_upper_lip_m':
                        [float(old_delta.min()),float(old_delta.max())],'new_max_error_m':0.0}
            raw=kn5_patch.indices_payload(flat,n,f,vertices)
            center=(pos.min(0)+pos.max(0))*.5
            radius=np.linalg.norm(pos-center,axis=1).max()*1.0001+.0001
            edits[name]=raw[:-17]+struct.pack('<4f',*center,radius)+raw[-1:]
        if edits:
            flat.patch(tmp,edits)
            kn5_patch.verify_patch(flat,tmp,edits)
    if edits:
        tmp.replace(path)
    return rows
