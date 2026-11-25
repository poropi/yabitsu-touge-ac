"""蓑毛の門前、折り返し場の向かいと蓑毛橋南岸。M10の景観に適用する。"""
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from . import dress_parts, forest_light, kn5, kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, in_bbox
from .kominoge_surround import _local_tree
from .kominoge_t02b_roadside import board, CIRCLE
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, source_placements, terrain_kind
from .minoge_m07_banks import Stream, _paint_surface
from .minoge_m08_central import outline
from .minoge_m10_forest import _thicket, UV
from .minoge_m10_west import update_file

BASE = WORK / 'build_m10.final'


def terrain(track, layout):
    bounds = layout.ribbon(29, 135, -58, 24).bounds
    surfaces, _ = read_surfaces(track, layout)
    pieces = [v[in_bbox(v[:, :, :2], bounds)] for v in surfaces.values()]
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if name.startswith(tuple(f'{kind}_m{ver}_' for kind in ('1ROAD', '1GRASS') for ver in ('07','08','09','10'))):
                v, f = node.mesh(flat.data)
                tri = kn5_patch.world_vertices(v)[f]
                pieces.append(tri[in_bbox(tri[:, :, :2], bounds)])
    return np.concatenate(pieces)


def edit_plots(flat, layout, manifest, group):
    """塀に突き出た旧草と、砂利・石棚の正面に生えた汎用の木を外す。"""
    edits, removed = {}, {}
    for name in ('m04_grass', 'm04_grass_back'):
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v).reshape(-1, 3, 5, 3)
        s, d = layout.coordinates(xyz[:, :, :2, :2].mean((1, 2)))
        bad = ((s>42.4)&(s<55.9)&(d>3.85)&(d<6.75) |
               (s>63.)&(s<76.)&(d<-4.05)&(d>-8.8) |
               (s>98.5)&(s<104.)&(d<-4.1)&(d>-18.5))
        remove = bad[f[:, 0]//15]
        if remove.any():
            edits[name] = kn5_patch.indices_payload(flat, node, f[~remove])
            removed[name] = int(remove.sum())

    # M04 exports ten or fewer 5-sided trunks per batch, with 15 crown quads per tree.
    prefix = 'hk_m04_copse_2_-1_m04_'
    n = flat.nodes[prefix+'bark']
    v, _ = n.mesh(flat.data)
    bark = kn5_patch.world_vertices(v)
    # Each M04 tree has five trunk quads (20 vertices).
    roots = bark.reshape(-1,20,3)[:,::4,:2].mean(1)
    stations, sides = layout.coordinates(roots)
    bad = ((stations>52.)&(stations<55.9)&(sides>-13.5) |
           (stations>59.)&(stations<68.7)&(sides>-12.9) |
           (stations>69.)&(stations<75.3)&(sides>-9.35))
    for suffix in ('bark','crown','crown_back'):
        name = prefix+suffix
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        size, rest = divmod(len(v), len(roots))
        if rest:
            raise ValueError(f'立木の幹と枝葉を対応付けられません: {name}')
        remove = bad[f[:,0]//size]
        if remove.any():
            edits[name] = kn5_patch.indices_payload(flat,node,f[~remove])
            removed[name] = int(remove.sum())
    # The front face of the M09 garden TIN overlaps the masonry at its very toe.
    # Its horizontal projection and collision height must stay identical.
    for name in ('1GRASS_m06_m09_gate_garden_0','1GRASS_m06_m09_gate_garden_1'):
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        world = kn5_patch.world_vertices(v)
        tr = world[f]
        s, d = layout.coordinates(tr[:,:,:2].mean(1))
        normals = np.cross(tr[:,1]-tr[:,0], tr[:,2]-tr[:,0])
        sel = (s>42.8)&(s<55.95)&(d>4.02)&(d<4.38)&(np.linalg.norm(normals[:,:2],axis=1) > abs(normals[:,2])*.65)
        if sel.any():
            edits[name] = kn5_patch.indices_payload(flat,node,f[~sel])
            xyz=tr[sel].reshape(-1,3)
            along,_=layout.coordinates(xyz[:,:2])
            manifest.add_mesh(group,'1GRASS_m11_central_wall_toe_'+name[-1],xyz,
                              np.arange(len(xyz)).reshape(-1,3),np.c_[along,xyz[:,2]]/2.9,
                              'm04_material_149')
            removed[name+'_refaced'] = int(sel.sum())
    # At the fork mouth the generic leafy strip hangs in front of the photographed fork.
    for name in ('hk_m04_screen_m04_crown','hk_m04_screen_m04_crown_back'):
        node=flat.nodes[name]
        v,f=node.mesh(flat.data)
        cards=kn5_patch.world_vertices(v).reshape(-1,4,3).mean(1)
        s,d=layout.coordinates(cards[:,:2])
        mask=(s>51.6)&(s<55.9)&(d>-6.4)&(d<-4.15)
        remove=mask[f[:,0]//4]
        if remove.any():
            edits[name]=kn5_patch.indices_payload(flat,node,f[~remove])
            removed[name]=int(remove.sum())
    return edits,removed


def pole_and_mirrors(flat, layout, floor, manifest, group, contacts):
    """二地点で確認した鏡を移し、少年像横の舗装中に立つ余分な電柱の径間をつなぐ。"""
    edits, stats = {}, {}
    mirrors = {'mirror_slope':(67.1696,-9.102), 'mirror_statue':(78.9566,-4.824)}
    center = layout.features['elec_e6'][0]
    for name,node in flat.nodes.items():
        if not name.startswith(('1WALL_hk_m02_post_', 'hk_m02_signs_', 'm02_wires_e_','m02_wires_cross_2')):
            continue
        v,f=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        if 'post_elec_e6_' in name or name.startswith('m02_wires_cross_2'):
            edits[name]=b''
            stats[name]=int(len(f))
        elif name.startswith('m02_wires_e_'):
            if '_power' in name:
                wires=3
            else:
                wires=4
            # Existing wire_mesh() uses 19 stations, 2 vertices per station.
            keep=~np.isin(f[:,0]//(wires*38),[5,6])
            if np.any(~keep):
                edits[name]=kn5_patch.indices_payload(flat,node,f[keep])
                stats[name]=int((~keep).sum())
        elif name.startswith(('hk_m02_signs_m02_insulator','hk_m02_signs_m02_rust','hk_m02_signs_m02_pole')):
            sel=np.linalg.norm(xyz[:,:2]-center,axis=1)<.95
            if sel[f].any():
                if (sel[f].any(1)!=sel[f].all(1)).any():
                    raise ValueError(name)
                edits[name]=kn5_patch.indices_payload(flat,node,f[~sel[f].all(1)])
                stats[name]=int(sel[f].all(1).sum())
        else:
            out=v.copy()
            for k,(s,d) in mirrors.items():
                old=layout.features[k][0]
                dest=layout.at(s,d)[0]
                is_pole='post_'+k+'_' in name
                if not is_pole and not name.startswith(('hk_m02_signs_m02_sign_metal','hk_m02_signs_m02_sign_mirror')):
                    continue
                sel=np.linalg.norm(xyz[:,:2]-old,axis=1)<.77
                if not sel.any():continue
                keep=sel[f].all(1)
                if np.any(sel[f].any(1)!=keep):
                    raise ValueError(f'ミラーが他の部品に接続しています {name}, {k}')
                pn=next(n for n in flat.nodes.values() if 'post_'+k+'_' in n.name)
                pv,pf=pn.mesh(flat.data)
                points=kn5_patch.world_vertices(pv)[np.unique(pf)]
                bottom=points[points[:,2]<points[:,2].min()+.002]
                new_xy=bottom[:,:2]+dest-old
                shift=np.r_[dest-old,np.min(floor(new_xy))-.016-points[:,2].min()]
                moved=xyz[sel]+shift
                # Mirror centres project to +2.83..2.96 m above these two sites
                # in views 08_f / 09_R and 09_f / 10_b (camera height estimated).
                extension=.71 if k=='mirror_slope' else .76
                moved[:,2]+=extension*((xyz[sel,2]>points[:,2].min()+1.) if is_pole else 1.)
                out[sel,:3]=moved@kn5.C.T
                if is_pole:
                    contacts.append({'id':'m11_central_'+k,'xyz':(bottom+shift).tolist()})
            if not np.array_equal(v,out):
                payload=kn5_patch.indices_payload(flat,node,f,out)
                mid=(out[:,:3].min(0)+out[:,:3].max(0))/2
                radius=np.linalg.norm(out[:,:3]-mid,axis=1).max()+.01
                edits[name]=payload[:-17]+struct.pack('<4f',*mid,radius)+payload[-1:]
                stats[name]=int((out[:,0]!=v[:,0]).sum())
    # Reconstruct just these spans. The pole heights come from the surviving KN5.
    def base(k):
        name='1WALL_hk_m02_post_elec_'+k+'_m02_pole'
        v,f=flat.nodes[name].mesh(flat.data)
        z=kn5_patch.world_vertices(v)[np.unique(f),2].max()-9.5
        return [*layout.features['elec_'+k][0],z]
    for label,keys,top,sag,wires,steps in (
            ('power',('e5','e7'),9.46,.61,3,18),('phone',('e5','e7'),7.76,.86,4,18),
            ('cross',('e5','w4'),8.9,.44,2,12)):
        v,f,uv=dress_parts.wire_mesh([base(k) for k in keys],n_wires=wires,top=top,sag=sag,
                                      width=.017 if label=='cross' else .018,steps=steps)
        manifest.add_mesh(group,'m11_central_wire_'+label,v,f,uv,'m02_wire')
    return edits,stats


def add_planting(manifest, group, layout, floor, contacts):
    rng=np.random.default_rng(43564386)
    cards,stems=defaultdict(list),[]
    def shrub(s,d,h,r):
        at=layout.at(s,d)[0]
        z=floor(at)[0]
        feet=_thicket(cards,stems,at,z,h,r,rng,floor)
        # All four forks start on the same patch of dirt. Only the two outer
        # forks contribute to the silhouette beneath the apron of leaves.
        stems[-12:]=stems[-12:-9]+stems[-6:-3]
        contacts.append({'id':f'm11_central_shrub_{len(contacts):03d}','xyz':feet[:3]+feet[6:9]})
    # Foliage against H21 is behind the driver at S2+55. No new planting in the plaza opening.
    for s in np.arange(48.4,54.5,.84):
        shrub(s,5.35+rng.uniform(0,.4),rng.uniform(1.52,1.94),rng.uniform(.49,.65))
    # Uneven crown in front of the H17 facade; the gravel gap north of the noticeboards stays open.
    for s in np.arange(81.75,89.1,.52):
        d=np.interp(s,[81.75,84.,88.95],[-6.22,-6.0,-6.86])
        shrub(s,d,3.25+.45*np.sin(s*1.6)+rng.uniform(-.22,.37),rng.uniform(.70,.96))
    for s in np.arange(83.1,91.8,1.12):
        shrub(s,-7.85,4.16+rng.uniform(-.34,.45),rng.uniform(.85,1.14))
    # Front and crest of the untrimmed hedge form a continuous body behind the block wall.
    hedge = Parts()
    stations = np.linspace(81.92,89.6,32)
    depths = np.interp(stations,[81.92,85.,89.6],[-5.1,-5.07,-5.67])
    heights = np.interp(stations,[81.92,84.,87.,89.6],[2.25,2.95,3.15,3.53])
    heights += .13*np.sin(stations*1.96)+rng.uniform(-.06,.06,len(stations))
    rings = []
    for station, depth, height in zip(stations,depths,heights):
        along = layout.at(station+.1,depth)[0]-layout.at(station,depth)[0]
        ring_xy = layout.at(np.full(8,station),depth + np.array([-.14,.04,.16,.095,-.19,-.90,-1.34,-1.18]))
        z = floor(layout.at(station,depth-.38))[0]
        ring = np.c_[ring_xy, z + height*np.array([.24,.32,.60,.84,.98,1.,.77,.31])]
        if np.dot(np.cross(ring[1]-ring[0],ring[2]-ring[1])[:2],along)<0:
            ring=ring[::-1]
        rings.append(ring)
    rings = np.asarray(rings)
    sections=np.unique(np.r_[np.arange(0,len(stations),2),len(stations)-1])
    for j,end in zip(sections,sections[1:]):
        for k in range(8):
            v = np.array([rings[j,k],rings[j,(k+1)%8],rings[end,(k+1)%8],rings[end,k]])
            uv=[[stations[j]/.85,v[0,2]/.85],[stations[j]/.85,v[1,2]/.85],
                [stations[end]/.85,v[2,2]/.85],[stations[end]/.85,v[3,2]/.85]]
            hedge.quad('m07_plaza_hedge',v,uv)
    for _,v,f,uv,mat,_ in hedge.items('hedge',''):
        manifest.add_mesh(group,'m11_central_hedge_body',v,f,uv,mat)
    for s in np.arange(82.1,89.7,.54):
        depth=np.interp(s,stations,depths)
        shrub(s,depth-.12,np.interp(s,stations,heights)+rng.uniform(.06,.30),rng.uniform(.42,.62))
    # The large broadleaf at the north corner overhangs the hedge towards the statue.
    # The opposite stream bank has broad crowns in river_16 and in the side-facing photo.
    models,_=forest_light.load_assets(forest_light.CATALOG)
    stream=Stream(layout)
    trees=[(layout.at(89.38,-6.32)[0],8.1),(layout.at(87.2,-7.95)[0],5.5)]
    for chain,offset,height in [(-13,-6.9,7.4),(-17.7,-7.8,9.8),(-23.1,-6.4,8.1),
                                 (-26.5,-6.5,11.9),(-31.5,-7.1,10.5),(-37.1,-7.4,12.3),(-42,-8.2,9.8)]:
        trees.append((stream.xy(chain,offset)[0],height))
    for i,(xy,height) in enumerate(trees):
        root=np.r_[xy,floor(xy)[0]-.014]
        name=f'm11_central_broadleaf_{i}'
        _,v,f,uv,_,_=_local_tree(name,models[('near_broadleaf_b','near_broadleaf_a')[i%2]],*root,
                                  height,rng.uniform(0,2*np.pi))
        manifest.add_mesh(group,name,v,f,uv,'m02_tree')
        contacts.append({'id':name,'xyz':[root.tolist()]})
    # The open nursery-tree atlas shows through upper-floor windows. Build the
    # dense lower limbs seen above the north end of the wall and at the stream.
    lobes=[]
    for s,d,z,radius in [
        (89.0,-6.7,324.55,[1.55,1.22,1.38]),(90.55,-5.95,324.12,[1.65,1.24,1.32]),
        (91.45,-5.92,322.84,[1.39,1.2,1.27]),(90.85,-5.94,321.36,[1.46,1.17,1.34]),
        (89.62,-5.98,322.55,[1.29,1.05,1.24]),(88.,-6.25,323.0,[1.18,.92,1.22]),
        (89.6,-7.25,325.26,[1.2,1.14,1.19])]:
        lobes.append((np.r_[layout.at(s,d)[0],z],np.array(radius)))
    for xy,height in trees[2:]:
        z=floor(xy)[0]
        for j in range(4):
            angle=j*2.4+rng.uniform(-.42,.42)
            off=np.array([np.cos(angle),np.sin(angle)])*height*(.10 if j else .04)
            at=np.r_[xy+off,z+height*(.84-.094*j)]
            lobes.append((at,np.array([.23,.22,.24])*height*rng.uniform(.84,1.05)))
    vertices,faces,tex,twigs=[],[],[],[]
    for i,(center,radius) in enumerate(lobes):
        # Fewer crown vertices inscribe a slightly smaller hull. Retain the north-corner outline.
        if i<7:radius=1.086*radius
        n=24 if i<7 else 14
        z=1.-2*(np.arange(n)+.5)/n
        a=np.arange(n)*2.399963+rng.uniform(0,6.28)
        profile=np.c_[np.cos(a)*np.sqrt(1.-z*z),np.sin(a)*np.sqrt(1.-z*z),z]
        shell=profile*rng.uniform(.88,1.06,(n,1))*radius
        hull=ConvexHull(shell)
        for face in hull.simplices:
            triangle=shell[face]
            normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
            if normal@triangle.mean(0)<0:triangle=triangle[::-1]
            axis=np.argsort(np.abs(normal))[:2]
            start=len(vertices)
            vertices.extend(center+triangle)
            faces.append([start,start+1,start+2]);tex.extend(triangle[:,axis]/1.04)
        for off in profile[::3]:
            at=center+off*radius*.89
            twigs.extend(leaf_cluster(at,radius*.43,rng,1))
    manifest.add_mesh(group,'m11_central_broadleaf_crowns',vertices,faces,tex,'m07_woodland_canopy')
    v=np.concatenate([q[0] for q in twigs]);uv=np.concatenate([q[2] for q in twigs])
    manifest.add_mesh(group,'m11_central_broadleaf_twigs',v,np.arange(len(v)).reshape(-1,4),uv,
                      'm07_plaza_tree_twig',cast_shadows=False)
    # The fork island has a taper of low broadleaf growth coming down to the road.
    for d in np.arange(-6.55,-17.0,-1.15):
        s=np.interp(d,[-17.,-6.55],[53.8,56.1])
        shrub(s,d,.46+abs(d+6.55)*.13,.47+abs(d+6.55)*.041)
    # River-side verge along the north edge of the side road. The meadow drops into the stream.
    for i,d in enumerate(np.arange(-8.1,-38.,-1.13)):
        s=np.interp(d,[-38.,-8.1],[105.7,103.95])
        shrub(s,d,rng.uniform(.55,1.27),rng.uniform(.53,.80))
        if i%2==0:
            shrub(s+1.35,d-.35,rng.uniform(1.08,1.78),rng.uniform(.93,1.34))
    # Grow local canopy in the background of the stones, leaving their relief readable.
    for s in np.arange(67.9,77.6,1.27):
        shrub(s,-10.35,rng.uniform(1.86,2.96),rng.uniform(.85,1.22))
    for material,quads in cards.items():
        xyz=np.array(quads).reshape(-1,3)
        manifest.add_mesh(group,'m11_central_hedges',xyz,np.arange(len(xyz)).reshape(-1,4),
                          np.tile(UV,(len(quads),1)),material,cast_shadows=False)
    xyz=np.array(stems).reshape(-1,3)
    manifest.add_mesh(group,'m11_central_stems',xyz,np.arange(len(xyz)).reshape(-1,3),xyz[:,:2],'m04_bark')


def gate_and_mirror(manifest, group, layout, floor, objects, contacts):
    parts=Parts()
    wire='m11_central_gate_wire'
    mesh=Image.new('RGBA',(256,256)); draw=ImageDraw.Draw(mesh)
    for x in range(0,256,32):
        draw.rectangle((x,0,x+2,255),fill=(96,107,101,255))
    for y in range(0,256,64):
        draw.rectangle((0,y,255,y+2),fill=(103,110,104,255))
    (manifest.root/(wire+'.dds')).write_bytes(kn5.dds_bytes(mesh,alpha_ref=.19))
    manifest.add_material(wire,texture=wire+'.dds',alpha=True,two_sided=True,alpha_ref=.19)
    manifest.add_material('m11_central_gate_steel',color=(.19,.215,.20))
    # side_07_L shows wire mesh mounted above and immediately behind the upper block wall.
    # The new uprights extend into the dirt on the yard side of the approved block.
    obj=objects['m03_g_west_drive_upper']
    xyz=obj.xyz
    s,d=layout.coordinates(xyz[:,:2])
    positions=np.linspace(s.min()+.11,s.max()-.09,4)
    ends=[]
    for at in positions:
        ds=np.interp(at,[s.min(),s.max()],[3.82,4.04])
        xy=layout.at(at,ds+.16)[0]
        z=floor(xy)[0]
        top=xyz[(abs(s-at)<.70),2]
        wall_top=top.max() if len(top) else xyz[:,2].max()
        height=wall_top+.88
        parts.cyl('m11_central_gate_steel',np.r_[xy,z-.014],np.r_[xy,height],.016,6)
        contacts.append({'id':f'm11_central_fence_{len(ends)}','xyz':[[*xy,z-.014]]})
        ends.append((np.r_[xy,wall_top-.03],np.r_[xy,height-.035]))
    for (a,b),(c,e) in zip(ends,ends[1:]):
        parts.cyl('m11_central_gate_steel',b,e,.012,6)
        width=np.linalg.norm((c-a)[:2])/.48
        parts.quad(wire,[a,c,e,b],[[0,0],[width,0],[width,(e-c)[2]/.48],[0,(b-a)[2]/.48]])
    xy=layout.at(60.5284,-10.4526)[0]
    z=floor(xy)[0]
    parts.cyl('m02_mirror_post',np.r_[xy,z-.012],np.r_[xy,z+3.88],.048,8)
    # The post is behind the entrance wall. The mirror turns toward the southwest.
    board(parts,xy,z+4.00,244.,.87,.87,CIRCLE[::2],'mirror',depth=.075,bulge=.045,rim='m02_mirror_post')
    contacts.append({'id':'m11_central_house_mirror','xyz':[[*xy,z-.012]]})
    for _,v,f,uv,mat,_ in parts.items('central_fix',''):
        mat=mat.replace('t02b_sign_','m02_sign_')
        manifest.add_mesh(group,'m11_central_frontage_'+mat,v,f,uv,mat)


def bank_curb(manifest,group,layout,floor,contacts):
    # The uphill view along the side road shows a low, weathered concrete parapet.
    depth=np.linspace(-5.5,-38.,61)
    station=np.interp(depth,[-38.,-18.,-8.25,-4.13],[104.5,103.28,103.15,103.6])
    a,b=(layout.at(station+offset,depth) for offset in (.06,.30))
    za,zb=floor(a),floor(b)
    height=np.interp(depth,[-38.,-26.,-15.,-5.5],[.41,.48,.42,.31])
    top=np.maximum(za,zb)+height
    aa,bb=np.c_[a,za-.014],np.c_[b,zb-.014]
    high_a,high_b=np.c_[a,top],np.c_[b,top]
    strip=Parts()
    for j in range(len(depth)-1):
        ring=[aa,bb,high_b,high_a]
        for k in (1,2,3):
            v=np.array([ring[k][j],ring[k][j+1],ring[(k+1)%4][j+1],ring[(k+1)%4][j]])
            outward=np.r_[b[j]-a[j],0.]*(1 if k==1 else -1) if k!=2 else np.array([0.,0.,1.])
            if np.cross(v[1]-v[0],v[2]-v[0])@outward<0:v=v[::-1]
            tex=v[:,:2]/1.8 if k==2 else np.c_[v[:,:2]@((a[j+1]-a[j])/np.linalg.norm(a[j+1]-a[j])),v[:,2]]/1.8
            strip.quad('m02_concrete',v,tex)
    for j in (0,-1):
        cap=np.array([aa[j],bb[j],high_b[j],high_a[j]])
        if np.cross(cap[1]-cap[0],cap[2]-cap[0])[:2]@(a[j]-a[1 if j==0 else -2])<0:cap=cap[::-1]
        strip.quad('m02_concrete',cap,[[0,0],[.17,0],[.17,.3],[0,.3]])
    for _,v,f,uv,m,_ in strip.items('parapet',''):
        manifest.add_mesh(group,'1WALL_m11_central_river_lane',v,f,uv,m)
    contacts.append({'id':'m11_central_river_lane_curb','xyz':np.r_[aa,bb].tolist()})


def top_faces(triangles,region):
    """Ignore hidden pavement layers only where higher triangles cover the entire footprint."""
    local=triangles[in_bbox(triangles[:,:,:2],region.bounds)]
    normal=np.cross(local[:,1]-local[:,0],local[:,2]-local[:,0])
    local=local[abs(normal[:,2])>1e-8]
    poly=shapely.polygons(local[:,:,:2])
    keep=shapely.intersects(poly,region)
    local,poly=local[keep],poly[keep]
    local2=local[...,:2]
    delta=local[:,1:]-local[:,:1]
    gradient=np.linalg.solve(delta[:,:,:2],delta[:,:,2:]).squeeze(2)
    index=shapely.STRtree(poly)
    keep=np.ones(len(poly),bool)
    # For a pair of planes, testing all three vertices bounds the height
    # difference on the whole triangle. Keep the earlier triangle for coincident faces.
    for i,triangle in enumerate(poly):
        hits=index.query(triangle,predicate='intersects')
        candidates=hits[hits!=i]
        at=local[i,None,:,2]
        heights=np.einsum('ijk,ik->ij',local2[i]-local2[candidates,:1],gradient[candidates])+local[candidates,:1,2]
        diff=heights-at
        upper=(diff.min(1)>.00015) | ((np.abs(diff).max(1)<.00015)&(candidates<i))
        above=poly[candidates[upper]]
        if not len(above):continue
        if shapely.covers(above,triangle).any() or shapely.covers(shapely.union_all(above),triangle):
            keep[i]=False
    return local[keep]


def remove_repainted(track,region):
    """Remove whole, nonvertical source faces only where the new finish now covers them."""
    def edit(flat):
        edits={};count=0
        for name,node in flat.nodes.items():
            if not node.sphere or not circle_hits(node.sphere,region.bounds):continue
            if (terrain_kind(name) not in ('terrain','parcels') and
                not name.startswith(tuple(f'{kind}_m{ver}_' for kind in ('1ROAD','1GRASS') for ver in ('07','08','09','10')))):
                continue
            v,f=node.mesh(flat.data);xyz=kn5_patch.world_vertices(v)[f]
            candidates=np.flatnonzero(in_bbox(xyz[:,:,:2],region.bounds))
            if not len(candidates):continue
            tr=xyz[candidates]
            flat_area=np.abs(np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0])[:,2])
            mask=shapely.covers(region,shapely.polygons(tr[:,:,:2]))&(flat_area>1e-8)
            if not mask.any():continue
            keep=np.ones(len(f),bool);keep[candidates[mask]]=False
            edits[name]=kn5_patch.indices_payload(flat,node,f[keep]);count+=int(mask.sum())
        return edits,count
    return {filename:update_file(track/filename,edit) for filename in (MAIN,MODEL)}


def finishes(track,manifest, group, layout, triangles):
    footprints = {
        'gate_drive': ('m10_east_worn_asphalt',[(33.,4.15),(42.3,4.15),(42.1,7.8),(40.7,8.4),(35.3,7.2),(33.,6.3)]),
        'fork_south': ('m10_east_worn_asphalt',[(50.8,-4.15),(56.2,-4.15),(55.45,-6.5),(53.9,-10.6),(52.45,-16.4),(53.4,-19.0),(50.7,-19.0),(49.5,-13.),(50.6,-8.)]),
        'fork_north': ('m05_gravel',[(58.75,-5.7),(61.85,-4.95),(59.8,-11.4),(55.4,-32.2),(52.75,-32.0),(56.95,-10.7)]),
        'fork_concrete': ('m02_concrete',[(56.5,-4.13),(65.85,-4.13),(65.0,-8.0),(63.05,-8.9),(61.2,-5.7),(57.1,-5.9)]),
        'stone_forecourt': ('m05_yard',[(66.25,-4.13),(75.9,-4.13),(75.8,-7.45),(72.,-7.52),(68.25,-7.66),(66.7,-8.23)]),
        'hedge_lane': ('m05_gravel',[(76.95,-5.3),(78.45,-5.4),(80.72,-9.8),(79.9,-14.2),(78.8,-14.45),(78.75,-10.5)]),
        'river_lane': ('m05_yard',[(97.4,-4.13),(103.6,-4.13),(103.15,-8.25),(103.28,-18.),(104.5,-38.),(100.,-38.4),(99.2,-19.0),(97.95,-10.1)])}
    areas={}
    occupied=layout.gutter_area.buffer(.007)
    all_patches=[]
    for key,(mat,sd) in footprints.items():
        patch=outline(layout,sd).difference(occupied)
        occupied=occupied.union(patch)
        visible=top_faces(triangles,patch)
        areas[key]=_paint_surface(manifest,group,visible,patch,'1ROAD_m11_central_'+key,mat)
        all_patches.append(patch)
    return areas,remove_repainted(track,shapely.union_all(all_patches))


def apply(track, layout, manifest, group):
    track=Path(track)
    objects=source_placements(json.loads((BASE/'m10_placement.json').read_text()))
    triangles=terrain(track,layout)
    floor=Height(triangles)
    contacts=[]
    clearing=update_file(track/MODEL,lambda flat:edit_plots(flat,layout,manifest,group))
    hardware=update_file(track/MODEL,lambda flat:pole_and_mirrors(flat,layout,floor,manifest,group,contacts))
    gate_and_mirror(manifest,group,layout,floor,objects,contacts)
    add_planting(manifest,group,layout,floor,contacts)
    bank_curb(manifest,group,layout,floor,contacts)
    areas,replaced_faces=finishes(track,manifest,group,layout,triangles)
    return dict(contacts=contacts,adjusted_triangles=clearing,hardware=hardware,
                source_faces_replaced=replaced_faces,finishes_plan_m2=areas,mirror_s2_lateral_m=[[60.5284,-10.4526],[67.1696,-9.102],[78.9566,-4.824]])
