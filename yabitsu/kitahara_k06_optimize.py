"""北原K06。水抜き管の焼き込みと、道路から隠れる草木の整理。"""
from collections import Counter
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import shapely

from scripts.kitahara_k06_visibility import measure
from . import kn5, kn5_patch
from .kitahara_k02_scene import Layout, MODEL, WORK
from .kitahara_k04_layout import NEW_MODEL
from .kitahara_k05_finish import picture, write_model
from .kominoge_stage import circle_hits
from .s1_roadside import read_json


def components(xyz, faces):
    _, local = np.unique(xyz,axis=0,return_inverse=True)
    corners=local.ravel()[faces]
    edges=np.concatenate((corners[:, :2],corners[:, 1:]))
    graph=coo_matrix((np.ones(len(edges),dtype=bool),edges.T),shape=(local.max()+1,)*2)
    _,groups=connected_components(graph,directed=False)
    groups=groups[corners[:,0]]
    order=np.argsort(groups,kind="stable")
    return np.split(order,np.flatnonzero(np.diff(groups[order]))+1)


def allowed(layout, xyz):
    return layout.on_or_after_start(xyz[:,:2]) & shapely.intersects_xy(layout.read_scope,*xyz[:,:2].T)


def compact(flat, node, v, f):
    if not len(f):
        return b""
    used,remap=np.unique(f.ravel(),return_inverse=True)
    return kn5_patch.indices_payload(flat,node,remap.reshape(-1,3),v[used])


def painted_drains(flat, layout):
    # 各管は外枠12面＋ふち16面＋内側22面。外枠4隅は既存の開口と共通。
    texname="k06_drain.dds"
    material="k06_drain"
    colors={i:picture(flat,f"k04_asset_{i}.dds").getpixel((0,0)) for i in (136,137,138)}
    img=Image.new("RGBA",(256,256),colors[136])
    draw=ImageDraw.Draw(img)
    angles=np.arange(8)*np.pi/4.
    for radius,color in ((.042,colors[138]),(.036,colors[137])):
        points=np.c_[np.cos(angles),np.sin(angles)]*radius*256/.114+127.5
        draw.polygon([tuple(p) for p in points], fill=color)
    mat_index=flat.materials.index("k04_asset_136")
    start,end=flat.material_ranges[mat_index]
    raw=flat.data[start:end]
    def encoded(s):
        return struct.pack("<i",len(s))+s.encode()
    mat=raw.replace(encoded("k04_asset_136"),encoded(material)).replace(encoded("k04_asset_136.dds"),encoded(texname))
    assert mat!=raw
    known=read_json(WORK/"build_k04.final/k04_build_audit.json")["objects"]
    edits,additions={},{}
    stats=Counter()
    for ident,names in known.items():
        if not ident.startswith("wall_"):
            continue
        nodes=[flat.nodes[n] for n in names if n in flat.nodes]
        mats={flat.materials[node.material]:node for node in nodes}
        if "k04_asset_138" not in mats:
            continue
        outer=mats["k04_asset_136"]
        v,f=outer.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        in_scope=allowed(layout,xyz)
        quads=[]
        centers=[]
        preserved=np.ones(len(f),bool)
        for ix in components(xyz,f):
            if len(ix)!=12:
                continue
            vertex_ix=np.unique(f[ix])
            if not in_scope[vertex_ix].all():
                continue
            p,original=np.unique(xyz[vertex_ix],axis=0,return_index=True)
            if len(p)!=12 or np.max(np.ptp(p,axis=0))>.17:
                continue
            center=p.mean(0)
            dist=np.linalg.norm(p-center,axis=1)
            far=dist>.070
            if far.sum()!=4 or not np.allclose(dist[far],.057*2**.5,atol=.002):
                continue
            corners=vertex_ix[original[far]]
            plane=xyz[corners]-center
            normal=kn5_patch.world_vertices(v[vertex_ix,3:6]).mean(0)
            ref=plane[0]/np.linalg.norm(plane[0])
            other=np.cross(normal,ref)
            ordered=np.argsort(np.arctan2(plane@other,plane@ref))
            quad=v[corners[ordered]].copy()
            quad[:,6:8]=((0,0),(1,0),(1,1),(0,1))
            quads.append(quad)
            centers.append(center)
            preserved[ix]=False
        if not quads:
            continue
        edits[outer.name]=compact(flat,outer,v,f[preserved])
        centers=cKDTree(centers)
        for original,count in (("k04_asset_137",22),("k04_asset_138",16)):
            node=mats[original]
            v,f=node.mesh(flat.data)
            xyz=kn5_patch.world_vertices(v)
            # No part of a boundary-crossing pipe is touched.
            removed=centers.query(xyz[f].mean(1))[0]<.08
            assert count*len(quads)==int(removed.sum())
            edits[node.name]=compact(flat,node,v,f[~removed])
        label="k06_"+ident+"_drains"
        vv=np.concatenate(quads)
        ff=kn5._triangles(np.arange(len(vv)).reshape(-1,4))
        out=kn5._Out()
        kn5._write_mesh(out,label,vv[:,:3],vv[:,3:6],vv[:,6:8],vv[:,8:11],ff,len(flat.materials),True,cast_shadows=False)
        additions[label]=out.b.getvalue()
        stats["水抜き管の数"]+=len(quads)
        stats["水抜き管の削減面数"]+=48*len(quads)
    return edits,additions,{texname:kn5.dds_bytes(img.resize((128,128),Image.Resampling.LANCZOS))},[mat],stats


def guard_views():
    jobs=read_json(WORK/"k05_trial/k04_cameras.json")["jobs"]
    # 写真と運転席に加えて3.75m刻みで車線を追う。左右の視野も広げる。
    output=list(jobs)
    for suffix in ("f","b"):
        cameras=[j for j in jobs if j["kind"]=="driver" and j["name"].endswith(suffix)]
        for a,b in zip(cameras,cameras[1:]):
            for t in (.25,.5,.75):
                pos=np.array(a["position"])*(1-t)+np.array(b["position"])*t
                aim=np.array(a["aim"])*(1-t)+np.array(b["aim"])*t
                output.append(dict(a,position=pos,aim=aim,camera_fov=111.))
    return output


def plant_edits(flat, file, layout, visibility, cameras):
    edits={}
    stats=Counter()
    positions=np.asarray([j["position"] for j in cameras])
    road=cKDTree(positions[:,:2])
    for n,node in flat.nodes.items():
        if not n.startswith(("k02_plants_", "k04_low_growth_", "k05_undergrowth_")) or n.endswith("_back"):
            continue
        v,f=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        permit=allowed(layout,xyz)
        # K02・K04・K05の葉と幹は4頂点ごとの四角形で構成される。
        card=f[:,0]//4
        if (f//4!=card[:,None]).any() or len(v)%4:
            raise ValueError(n)
        use=permit.reshape(-1,4).all(1)
        face_seen=np.zeros(len(f),bool)
        face_seen[visibility.get((file,n),[])]=True
        back=flat.nodes.get(n+"_back")
        center=xyz.reshape(-1,4,3).mean(1)
        distance=road.query(center[:,:2])[0]
        # 道路間を移動しても見えない向きだけ、対応する葉の表裏を別々に省く。
        if back:
            vb,fb=back.mesh(flat.data)
            assert np.array_equal(v[:,:3],vb[:,:3]) and np.array_equal(f[:,::-1],fb)
            back_seen=np.zeros(len(f),bool)
            back_seen[visibility.get((file,back.name),[])]=True
            normal=np.cross(xyz[2::4]-xyz[::4],xyz[3::4]-xyz[::4])
            normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
            extreme=(positions@normal.T)-(center*normal).sum(1)
            # 5m幅の車道と車高2.5mを含む平面余裕。
            nearby=(np.square(positions[:,0,None]-center[:,0])+np.square(positions[:,1,None]-center[:,1]))<26.**2
            # 26m以内では車線・路肩の全位置で背になることを要求する。さらに
            # 全333視点のうち遠方から1回でも見える向きにはこの省略を適用しない。
            never_front=np.where(nearby,extreme,-np.inf).max(0)<-4.5
            never_back=np.where(nearby,extreme,np.inf).min(0)>4.5
            seen=np.bincount(card,weights=face_seen|back_seen,minlength=len(center))>0
            # 茂み奥のカード単位。道路に近い葉は影と視差を優先して残す。
            hidden=(~seen)&(distance>14.)
            for item,faces,vertices,wrongside,witness in ((node,f,v,never_front,face_seen),(back,fb,vb,never_back,back_seen)):
                seen_side=np.bincount(card,weights=witness,minlength=len(center))>0
                remove=use & (hidden|(wrongside&~seen_side))
                if remove[card].any():
                    edits[item.name]=compact(flat,item,vertices,faces[~remove[card]])
                    stats["林の奥で全視点から隠れた葉"]+=int((use & hidden)[card].sum())
                    stats["道路側から見えない葉の片面"]+=int((use & ~hidden & wrongside & ~seen_side)[card].sum())
        elif "bark" in n:
            # 五角形の幹や枝を一周ごとに保持・削除する。輪郭の一部だけを削らない。
            branch=card//5
            count=int(branch.max()+1)
            visible=np.bincount(branch,weights=face_seen,minlength=count)>0
            safe=np.bincount(branch,weights=~use[card]|(distance[card]<14.),minlength=count)==0
            drop=(~visible&safe)[branch]
            stats["林の奥で全視点から隠れた幹・枝"]+=int(drop.sum())
            # 細枝だけ五角断面を三角断面にする。元の主幹と足元は全て維持。
            extra=[]
            vertices=v.copy()
            for group in np.unique(branch[~drop]):
                ix=np.flatnonzero(branch==group)
                if len(ix)!=10 or drop[ix].any() or not use[card[ix]].all():
                    continue
                base=20*group
                start=xyz[base:base+20:4]
                tip=xyz[base+3:base+20:4]
                if len(tip)!=5:
                    continue
                z0=np.mean(start,axis=0)
                z1=np.mean(tip,axis=0)
                span=z1-z0
                dist,near=road.query(z0[:2])
                r=np.linalg.norm(start[:,:2]-z0[:2],axis=1).mean()
                if dist<8. or r/dist>.008 or np.linalg.norm(span[:2])<abs(span[2])*1.3:
                    continue
                toward=positions[near,:2]-z0[:2]
                across=np.array([-toward[1],toward[0]])/np.linalg.norm(toward)
                projection=start[:,:2]@across
                lo,hi=np.argmin(projection),np.argmax(projection)
                third=next(x for x in np.argsort((start[:,:2]-z0[:2])@toward)[::-1] if x not in (lo,hi))
                chosen=sorted((lo,hi,third))
                for i,j in zip(chosen,np.roll(chosen,-1),strict=True):
                    a,b=base+i*4,base+j*4
                    extra.extend(((a,b,b+3),(a,b+3,a+3)))
                drop[ix]=True
                stats["細い枝の断面を五角から三角にした削減面数"]+=4
            if drop.any():
                output=np.vstack([f[~drop],np.asarray(extra).reshape(-1,3)]).astype(f.dtype)
                edits[n]=compact(flat,node,vertices,output)
    return edits,stats


def optimize_track(track, temporary):
    track,temporary=Path(track),Path(temporary)
    layout=Layout()
    cameras=guard_views()
    _,visibility=measure(track,cameras,all_cameras=True)
    report={"確認視点数":len(cameras),"changed_nodes":{}}
    for file in ("yabitsu_s5.kn5", MODEL,NEW_MODEL):
        out=temporary/("k06_optimized_"+file)
        with kn5_patch.open_flat(track/file) as flat:
            edits,stats=plant_edits(flat,file,layout,visibility,cameras)
            ground,terrain=simplified_ground(flat,layout,file)
            edits.update(ground)
            stats.update(terrain)
            additions,textures,materials={},{},[]
            if file==NEW_MODEL:
                internals,detail_stats=buried_details(flat,layout,visibility,file)
                grade,grade_stats=dissolve_grade(flat,layout)
                edits.update(internals)
                edits.update(grade)
                stats.update(detail_stats)
                stats.update(grade_stats)
                patches,additions,textures,materials,drains=painted_drains(flat,layout)
                edits.update(patches)
                stats.update(drains)
            write_model(out,flat,edits,additions=additions,textures=textures,materials=materials)
        out.replace(track/file)
        report[file]=dict(stats)
        report["changed_nodes"][file]=sorted(edits.keys()|additions.keys())
    return report


def simplified_ground(flat, layout, file):
    """分割した地面の外周と穴の全頂点を固定し、内部を高さに応じて再三角形化。"""
    from scipy.spatial import Delaunay, QhullError
    edits={}
    totals=Counter()
    for n,node in flat.nodes.items():
        if not n.startswith(("1GRASS_s1_terrain_", "1GRASS_track_mid_", "1GRASS_k04_", "1GRASS_k02_")):
            continue
        if n in ("1GRASS_k04_mill_grade_00","1GRASS_k04_mill_store_grade_00"):
            continue
        if not node.sphere or not circle_hits(node.sphere,layout.read_scope.bounds):
            continue
        v,faces=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        # 共有頂点を照合して切断面のUV・輪郭を保つ。
        coords,representative,vertex_id=np.unique(xyz,axis=0,return_index=True,return_inverse=True)
        vertex_id=vertex_id.ravel()
        fids=vertex_id[faces]
        candidate=allowed(layout,coords)[fids].all(1)
        tri=coords[fids]
        rotate=(tri[:,1,0]-tri[:,0,0])*(tri[:,2,1]-tri[:,0,1])-(tri[:,2,0]-tri[:,0,0])*(tri[:,1,1]-tri[:,0,1])
        candidate &= rotate>.0001
        # 隣接する材質や位置が異なる面、急な崖の縁を1本のパッチにしない。
        is_continuous=np.max(abs(v[:,6:8]-v[representative[vertex_id],6:8]),axis=1)<.0001
        candidate &= is_continuous[faces].all(1)
        if candidate.sum()<20:
            continue
        central=tri.mean(1)
        blocks=np.floor(central[:,:2]/16.).astype(int)
        cells,inverse=np.unique(blocks[candidate],axis=0,return_inverse=True)
        sorted_ix=np.flatnonzero(candidate)[np.argsort(inverse.ravel(),kind="stable")]
        chunks=np.split(sorted_ix,np.cumsum(np.bincount(inverse.ravel()))[:-1])
        retained=np.ones(len(faces),bool)
        additions=[]
        for ix in chunks:
            if len(ix)<12:
                continue
            cell=blocks[ix[0]]
            if tuple(cell) in {(72,631),(73,631)}:
                # 県道沿いの建物の脚と基礎。接地の許容差の縁にある2区画。
                continue
            old=fids[ix]
            used,old=np.unique(old.ravel(),return_inverse=True)
            old=old.reshape(-1,3)
            p=coords[used]
            edges=np.sort(np.concatenate((old[:,[0,1]],old[:,[1,2]],old[:,[2,0]])),axis=1)
            edges,counts=np.unique(edges,axis=0,return_counts=True)
            if (counts>2).any():
                continue
            boundary=edges[counts==1]
            keep=np.unique(boundary)
            if len(keep)+2>=len(used) or not len(keep):
                continue
            # 輪郭から内外を判定する。元の辺と違う境界線ができる場合は採用しない。
            sample_xy=np.r_[p[:,:2],p[edges,:2].mean(1),p[old,:2].mean(1)]
            sample_z=np.r_[p[:,2],p[edges,2].mean(1),p[old,2].mean(1)]
            center=p[:,:2].mean(0)
            lateral=abs(layout.coordinates(center)[1][0])
            tolerance=(.009 if file==NEW_MODEL else
                       .012 if lateral<12. else .035 if lateral<30. else .075)
            try:
                region=shapely.coverage_union_all(shapely.polygons(p[old,:2]))
            except shapely.errors.GEOSException:
                continue
            selected=np.zeros(len(used),bool)
            selected[keep]=True
            for iteration in range(32):
                ids=np.flatnonzero(selected)
                try:
                    q=Delaunay(p[ids,:2])
                except QhullError:
                    break
                simplex=q.find_simplex(sample_xy,tol=1e-8)
                if (simplex<0).any():
                    break
                transforms=q.transform[simplex]
                b=np.einsum("nij,nj->ni",transforms[:,:2],sample_xy-transforms[:,2])
                weights=np.column_stack((b,1.-b.sum(1)))
                est=(p[ids[q.simplices[simplex]],2]*weights).sum(1)
                bad=abs(est-sample_z)>tolerance
                if not bad.any():
                    # 元の外周の各辺を含まないタイルは維持する。凸外周では
                    # この辺の照合により、欠け・穴埋めやタイル境でのT字を防げる。
                    tris=ids[q.simplices]
                    mid=p[tris,:2].mean(1)
                    tris=tris[shapely.intersects_xy(region,*mid.T)]
                    all_edges=np.sort(np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]])),axis=1)
                    unique,counts2=np.unique(all_edges,axis=0,return_counts=True)
                    if len(tris)<len(old) and np.array_equal(unique[counts2==1],boundary):
                        additions.append(representative[used[tris]])
                        retained[ix]=False
                        totals["地面の削減面数"]+=len(old)-len(tris)
                        totals["簡略化地形の区画数"]+=1
                    break
                bad_p=bad[:len(p)]
                bad_e=bad[len(p):len(p)+len(edges)]
                bad_f=bad[len(p)+len(edges):]
                err=abs(est[:len(p)]-sample_z[:len(p)])
                possible=np.unique(np.r_[np.flatnonzero(bad_p),edges[bad_e].ravel(),old[bad_f].ravel()])
                possible=possible[~selected[possible]]
                if not len(possible):
                    break
                add=max(1,min(len(possible),max(4,len(possible)//4)))
                chosen=possible[np.argsort(err[possible],kind="stable")[-add:]]
                selected[chosen]=True
        if additions:
            output=np.vstack([faces[retained],*additions])
            edits[n]=compact(flat,node,v,output)
    return edits,totals


def grid_trial(source, target):
    """熊野橋と縦格子を実寸・透過画像の板に置き換えた独立の比較用コース。"""
    from .kominoge_stage import clone_tree
    from .kitahara_k05_finish import mesh_payload
    clone_tree(source,target)
    filename=target/NEW_MODEL
    edits,additions,textures,materials={},{},{},[]
    report={}
    with kn5_patch.open_flat(filename) as flat:
        for n in ("1WALL_k04_bear_r_bridge_00_0","1WALL_k04_rail_before_yard_fence_01_0"):
            node=flat.nodes[n]
            v,f=node.mesh(flat.data)
            xyz=kn5_patch.world_vertices(v)
            bars=[]
            for ix in components(xyz,f):
                points=xyz[np.unique(f[ix])]
                extent=np.ptp(points,axis=0)
                if len(ix)==12 and extent[:2].max()<.09 and extent[2]>.3:
                    bars.append((ix,points.mean(0)))
            centers=np.asarray([p for _,p in bars])
            main=np.linalg.svd(centers[:,:2]-centers[:,:2].mean(0),full_matrices=False)[2][0]
            along=centers[:,:2]@main
            groups=np.floor((along-along.min())/2.0).astype(int)
            panels=np.unique(groups)
            tw,th=512,256
            rows=1 << (int(np.ceil(len(panels)/8.))-1).bit_length()
            atlas=Image.new("RGBA",(tw*8,th*rows),(0,0,0,0))
            draw=ImageDraw.Draw(atlas)
            source_rgb=picture(flat,flat.diffuse_textures[node.material]).convert("RGB")
            remove=np.zeros(len(f),bool)
            positions,coords=[],[]
            for j,group in enumerate(panels):
                which=np.flatnonzero(groups==group)
                ix=np.concatenate([bars[i][0] for i in which])
                remove[ix]=True
                p=xyz[np.unique(f[ix])]
                mean=p[:,:2].mean(0)
                direction=np.linalg.svd(centers[which,:2]-mean,full_matrices=False)[2][0] if len(which)>1 else main
                if direction@main<0:
                    direction=-direction
                local=(p[:,:2]-mean)@direction
                a,b=local.min()-.007,local.max()+.007
                lo,hi=p[:,2].min()-.007,p[:,2].max()+.007
                corners=np.array([[a,lo],[b,lo],[b,hi],[a,hi]])
                positions.extend(np.c_[mean+corners[:,:1]*direction,corners[:,1]])
                x0=tw*(j%8)
                y0=th*(j//8)
                uvs=np.array([[x0,y0+th],[x0+tw,y0+th],[x0+tw,y0],[x0,y0]])/atlas.size
                uvs[:,1]=1.-uvs[:,1]
                coords.extend(uvs)
                tris=xyz[f[ix]]
                px=(((tris[:,:,:2]-mean)@direction)-a)/(b-a)*tw+x0
                py=(hi-tris[:,:,2])/(hi-lo)*th+y0
                original_uv=v[f[ix],6:8].mean(1)%1.
                for xx,yy,uv in zip(px,py,original_uv,strict=True):
                    color=source_rgb.getpixel(tuple((uv*np.asarray(source_rgb.size)).astype(int)))
                    draw.polygon(list(zip(xx.tolist(),yy.tolist())),fill=(*color,255))
            texname=f"k06_grid_{len(materials)}.dds"
            matname=texname[:-4]
            textures[texname]=kn5.dds_bytes(atlas,alpha_ref=.3,grid=8)
            # 既存金網と同じアルファテスト設定、両面に同じ透過画を使う。
            ref=flat.nodes["k04_mount_mesh_south_01_0"].material
            ma,mb=flat.material_ranges[ref]
            raw=flat.data[ma:mb]
            def encoded(s):
                return struct.pack("<i",len(s))+s.encode()
            old_name=flat.materials[ref]
            old_tex=flat.diffuse_textures[ref]
            materials.append(raw.replace(encoded(old_name),encoded(matname)).replace(encoded(old_tex),encoded(texname)))
            vv=np.asarray(positions)
            uv=np.asarray(coords)
            faces=kn5._triangles(np.arange(len(vv)).reshape(-1,4))
            label=matname+"_panel"
            for name,triangles in ((label,faces),(label+"_back",faces[:,::-1])):
                additions[name]=mesh_payload(name,vv,triangles,uv,len(flat.materials)+len(materials)-1)
            edits[n]=compact(flat,node,v,f[~remove])
            report[n]={"縦棒":len(bars),"透過板":len(panels),"元の棒の面":int(remove.sum()),"板の面":len(faces)*2}
        output=target.parent/"k06_grid_model.kn5"
        write_model(output,flat,edits,additions=additions,textures=textures,materials=materials)
    output.replace(filename)
    return report


def buried_details(flat, layout, visibility, file):
    """背後にある部品の、全視点から隠れた陰側・下面のみを省く。"""
    changes={}
    totals=Counter()
    for n,node in flat.nodes.items():
        if not any(s in n for s in ("k04_kh_", "k04_mill_", "k04_sign_", "k04_electric_")) or not node.sphere:
            continue
        if any(s in n for s in ("_grade","_wire","_board","_signal","_logs","_lumber","_timber","_stack","_firewood")):
            continue
        if (file,n) not in visibility or node.name.endswith("_back") or node.name+"_back" in flat.nodes:
            continue
        v,f=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        tri=xyz[f]
        mask=allowed(layout,xyz)[f].all(1)
        if not mask.any():
            continue
        seen=np.zeros(len(f),bool)
        seen[visibility[file,n]]=True
        direction=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        direction/=np.maximum(1e-12,np.linalg.norm(direction,axis=1,keepdims=True))
        point=tri.mean(1)
        sun=np.array([.42,-.29,.87])
        # 同一面の片方の三角形が見えれば、共面の隣の三角形も維持する。
        local=(point-point.mean(0))
        planes=np.c_[np.rint(direction*150),np.rint((direction*local).sum(1)*120)]
        _,owner=np.unique(planes,axis=0,return_inverse=True)
        owner=owner.ravel()
        any_seen=np.bincount(owner,weights=seen)>0
        floor=tri[:,:,2].min()
        mechanical="k04_sign_" in n or "k04_electric_" in n
        # 公道で車体が触れる高さの柱と建物の接地部を固定。
        above=tri[:,:,2].min(1)>floor+(2.4 if mechanical else .25)
        facing=(direction@sun<.20)&(direction[:,2]<.3)
        remove=(~any_seen[owner])&facing&mask&above
        if remove.any() and not remove.all():
            changes[n]=compact(flat,node,v,f[~remove])
            totals["屋内・裏側・上部金物の陰面"]+=int(remove.sum())
    return changes,totals


def dissolve_grade(flat, layout):
    """製材所の細かい三角網の内部で辺を縮める。境界・足元の外形は固定。"""
    edits={}
    stats=Counter()
    for n in ("1GRASS_k04_mill_grade_00","1GRASS_k04_mill_store_grade_00"):
        node=flat.nodes[n]
        v,old=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        pos,representative,owners=np.unique(xyz,axis=0,return_index=True,return_inverse=True)
        f=owners.ravel()[old]
        initial=f.copy()
        # 継ぎ目や明示法線を含む、残す三角形の元の頂点記録を保存する。
        original_triangles={tuple(t):fv for t,fv in zip(f,old,strict=True)}
        permitted=allowed(layout,pos)
        protects=~permitted
        protects[f[~permitted[f].all(1)].ravel()]=True
        # 同一座標のUVが異なる継ぎ目を固定。
        seam=np.any(abs(v[:,6:8]-v[representative[owners.ravel()],6:8])>.0001,axis=1)
        protects[owners.ravel()[seam]]=True
        for iteration in range(6):
            tri=pos[f]
            delta1,delta2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
            normal=np.cross(delta1,delta2)
            eligible=normal[:,2]>1e-6
            slope=normal/np.maximum(normal[:,2:3],1e-8)
            edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
            unique,count=np.unique(edges,axis=0,return_counts=True)
            locked=protects.copy()
            locked[unique[count!=2].ravel()]=True
            locked[f[~eligible].ravel()]=True
            incident=[[] for _ in pos]
            for idx,(a,b,c) in enumerate(f):
                incident[a].append(idx)
                incident[b].append(idx)
                incident[c].append(idx)
            removed=0
            error_budget=.010/(iteration+1)**1.5
            for center in np.flatnonzero(~locked):
                if locked[center] or not incident[center]:
                    continue
                adjacent=np.asarray(incident[center])
                if len(adjacent)<3:
                    continue
                ring=f[adjacent]
                # 回転後の最初を中心に統一。残りは外周上の有向辺。
                at=np.argmax(ring==center,axis=1)
                row=np.arange(len(ring))
                left=ring[row,(at+1)%3]
                right=ring[row,(at+2)%3]
                if len(set(left))!=len(ring) or set(left)!=set(right):
                    continue
                # 全ての旧三角形の延長面からずれが小さい隣接点を選ぶ。
                changes=pos[left]-pos[center]
                errors=np.max(np.abs(changes@slope[adjacent].T),axis=1)
                for i in np.argsort(errors,kind="stable"):
                    if errors[i]>error_budget:
                        break
                    dest=left[i]
                    active=(left!=dest)&(right!=dest)
                    a=pos[left[active],:2]-pos[dest,:2]
                    b=pos[right[active],:2]-pos[dest,:2]
                    if (a[:,0]*b[:,1]-a[:,1]*b[:,0]<=.000001).any():
                        continue
                    f[adjacent]=np.c_[np.full(len(left),dest),left,right]
                    locked[left]=True
                    locked[center]=True
                    removed+=1
                    break
            f=f[(f[:,0]!=f[:,1])&(f[:,0]!=f[:,2])&(f[:,1]!=f[:,2])]
            if not removed:
                break
        if len(f)<len(initial):
            actual=np.array([original_triangles.get(tuple(t),representative[t]) for t in f],dtype=old.dtype)
            edits[n]=compact(flat,node,v,actual)
            stats["製材所の造成面の削減面数"]+=len(initial)-len(f)
    return edits,stats
