"""春陽橋と大日堂駐車場。最終M07の物理道路を保ち、写真で追える範囲を直す。"""
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import shapely

from . import kn5, kn5_patch, textures
from .dress_mountain import guardrail_texture
from .house_kit import Parts
from .kominoge_stage import clip_triangles, circle_hits
from .kominoge_surround import _guardrail
from .kominoge_t02b_roadside import board, CIRCLE, RECTANGLE, SIGN_METAL, center_text
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces, terrain_kind
from .kominoge_t02b_greenery import leaf_cluster
from .town import grid_drape

DRESS = "yabitsu_mountain_dress.kn5"
SOURCES = ["integrate/work/m05_photos/m05_" + s + ".png" for s in
           ("17_f","18_f","18_b","19_f","19_b","20_f","20_b")]
SOURCES += ["around/sv/p150_right.png","around/sv/fit01_3.png",
            *["integrate/work/build_m08.final/north_" + s + ".png" for s in
              ("252_back","254_wall","270_back","277_wall")]]


def paint(manifest, name, image, **flags):
    file = name + ".dds"
    (manifest.root / file).write_bytes(kn5.dds_bytes(image.convert("RGBA")))
    manifest.add_material(name, texture=file, **flags)


def materials(manifest):
    # Tile extent is 12 pitches. Successive rows of depressions are staggered.
    rng = np.random.default_rng(8035)
    n, p = 768, 64
    y,x = np.mgrid[:n,:n]
    grain = rng.normal(0,5.3,(n,n))
    base = 131 + 20*(textures.periodic_noise(n,37,rng)-.5) + 19*(textures.periodic_noise(n,2,rng)-.5) + grain
    cx = (x + (y//p % 2)*p/2) % p-p/2
    cy = y%p-p/2
    rad = np.hypot(cx,cy)
    # The oblique light reveals the edge as a shallow recess. The worn
    # side of the ring has a softer, paler lip (19_f and 20_f).
    groove = np.exp(-((rad-12.0)/1.7)**2)
    edge = np.exp(-((rad-14.0)/1.5)**2)
    normal = (cx*.30+cy*.70)/np.maximum(rad,1.)
    for name,value in [("m08_north_plain",base),
                       ("m08_north_circles",base-groove*(31+18*normal)+edge*(8+4*normal))]:
        image = np.clip(value[:,:,None]*[1.01,1.,.972],0,255).astype('u1')
        paint(manifest,name,Image.fromarray(image))
    paint(manifest,"m08_north_beam",guardrail_texture(aged=True),two_sided=True)
    p = Image.new("RGB",(256,384),"#eee9df")
    d = ImageDraw.Draw(p)
    d.rectangle((9,8,246,284),fill="#283f52")
    d.rounded_rectangle((23,26,142,160),radius=11,fill="#e3e7df")
    center_text(d,(82,92),"P",108,"#28445b","arial_bold")
    car = [(95,234),(103,213),(121,207),(137,182),(177,179),(200,204),(218,211),(225,233)]
    d.line(car+[car[0]],fill="#e9e9df",width=7,joint="curve")
    for x in (125,197): d.ellipse((x-10,224,x+10,244),fill="#283f52",outline="#e9e9df",width=5)
    center_text(d,(128,333),"大日堂 3",43,"#a34a41")
    paint(manifest,"m08_north_sign_P",p)
    for name in ("40","overtake","parking","end","arrow"):
        p = Image.new("RGB",(240,240),"#e7e2d7")
        d = ImageDraw.Draw(p)
        if name == "arrow":
            d.rectangle((5,72,234,166),fill="#e9e3d9")
            d.line((29,118,198,118),fill="#a33f3a",width=15)
            d.polygon([(174,91),(218,118),(174,146)],fill="#a33f3a")
        elif name == "end":
            d.line((85,220,145,22),fill="#345875",width=31)
        else:
            d.ellipse((6,6,234,234),fill="#365d85" if name=="parking" else "#e7e1d5",
                      outline="#a74342",width=20)
            if name == "40": center_text(d,(120,122),"40",106,"#3f5971","arial_bold")
            elif name=="parking": d.line((40,41,199,201),fill="#a74342",width=18)
            else:
                d.line([(90,179),(90,105),(66,105)],fill="#345574",width=12)
                d.polygon([(89,68),(65,108),(114,108)],fill="#345574")
                d.line([(145,179),(145,130),(160,108),(160,88)],fill="#a7403b",width=12)
                d.polygon([(160,65),(139,101),(181,101)],fill="#a7403b")
        paint(manifest,"m08_north_sign_"+name,p)
    manifest.add_material("m08_north_metal",color=(.64,.66,.61))
    manifest.add_material("m08_north_mesh_post",color=(.28,.38,.34))
    manifest.add_material("m08_north_bridge_cap",color=(.60,.60,.54))
    manifest.add_material("m08_north_bridge_curb",color=(.39,.39,.31))


def patch_file(path, flat, edits, additions=None):
    output = path.with_suffix(".north_tmp")
    flat.patch(output,edits,additions=additions)
    kn5_patch.verify_patch(flat,output,edits,additions=additions)
    output.replace(path)


def parking_area(layout):
    # Roadside opening 240–251; canopy limits read from the GSI orthophoto
    # and from p150_right / north_252_back. The wooded rear is undisturbed.
    bounds = [(231,-7.6),(232.6,-10.8),(243.1,-16.2),(248.4,-15.8),
              (252.1,-13.4),(253.3,-9.4),(252.5,-6.4),(250.8,-3.86),
              (240.0,-3.86),(235.7,-5.25),(231.4,-5.9)]
    return shapely.Polygon([layout.at(s,d)[0] for s,d in bounds])


def clear_plants(flat, lot):
    """Keep or drop an entire trunk, its branch cards and their back sides."""
    edits, roots = {}, []
    clear = lot.buffer(.12)
    for name, node in flat.nodes.items():
        if not name.startswith('hk_m04_copse_') or not name.endswith('_m04_bark'):
            continue
        v,_ = node.mesh(flat.data)
        trunks = kn5_patch.world_vertices(v).reshape(-1,20,3)
        center = trunks.mean(1)[:,:2]
        used = shapely.covers(clear,shapely.points(center))
        if not used.any(): continue
        roots.extend(center[used].tolist())
        for suffix in ('bark','crown','crown_back'):
            key = name.removesuffix('bark') + suffix
            n = flat.nodes[key]
            v,f = n.mesh(flat.data)
            if suffix=='bark':
                drop = np.repeat(used,20)
            else:
                crown = kn5_patch.world_vertices(v).reshape(-1,4,3).mean(1)[::3,2]
                base = trunks[:,:,2].min(1)+.012
                top = base+(trunks[:,:,2].max(1)-base)*.86/.73
                starts = [0]
                for height in top[1:]:
                    branch = starts[-1]
                    starts.append(next(i for i in (branch+3,branch+5)
                                       if i<len(crown) and abs(crown[i]-height)<.001))
                drop = np.repeat(used,np.diff([*(np.array(starts)*12),len(v)]))
            edits[key] = kn5_patch.indices_payload(flat,n,f[~drop[f[:,0]]])
    for name in ('m04_grass','m04_grass_back','hk_m04_screen_m04_crown','hk_m04_screen_m04_crown_back'):
        n = flat.nodes[name]
        v,f = n.mesh(flat.data)
        stride = 15 if name.startswith('m04_grass') else 24
        center = kn5_patch.world_vertices(v).reshape(-1,stride,3).mean(1)[:,:2]
        selected = shapely.covers(clear,shapely.points(center))
        if selected.any():
            edits[name] = kn5_patch.indices_payload(flat,n,f[~np.repeat(selected,stride)[f[:,0]]])
    return edits, roots


def pave_road(flat,layout,manifest,group,edits):
    name = 'LINES_track_pave_027'
    node = flat.nodes[name]
    v,f = node.mesh(flat.data)
    xyz = kn5_patch.world_vertices(v)
    uv = np.c_[v[:,6],1.-v[:,7]]
    # The overlay records longitudinal metres in its original V coordinates.
    stations = 2*uv[:,1]-layout.s0
    center = stations[f].mean(1)
    end, start = 284, 220
    edits[name] = kn5_patch.indices_payload(flat,node,f[center>=end])
    for label,mask in (('plain',center<start),('circles',(center>=start)&(center<end))):
        here = f[mask]
        ids,remap = np.unique(here,return_inverse=True)
        manifest.add_mesh(group,'LINES_m08_north_'+label,xyz[ids],remap.reshape(-1,3),
                          uv[ids]*2./3.84,'m08_north_'+label,cast_shadows=False)
    return {"s2_start_m":float(stations[f[center>=start]].min()),"s2_last_m":float(stations[f[center<end]].max()),
            "pitch_m":.32,"outside_diameter_m":.136,"m07_pitch_m":.125,"m07_outside_diameter_m":.09,
            "old_pavement_faces_recolored":int((center<end).sum())}


def hide_wall(flat,key,edits):
    node=flat.nodes[key]
    _,f=node.mesh(flat.data)
    edits[key]=kn5_patch.invisible_mesh(flat,node,f,key)
    return f


def retaining(flat,layout,edits,additions):
    name='1WALL_s1_retaining_104'
    node=flat.nodes[name]
    v,f=node.mesh(flat.data)
    # V is inverted on writing KN5. Existing UV repeats every four metres.
    station=4*(1-v[:,7])-layout.s0
    far=f[station[f].mean(1)>=284.]
    hide_wall(flat,name,edits)
    key='m08_north_retaining_beyond_view'
    payload=kn5_patch.indices_payload(flat,node,far)
    additions[key]=payload[:4]+struct.pack('<i',len(key))+key.encode()+payload[8+len(name):]
    return {"hidden_with_original_collision":name,"faces_replaced":len(f)-len(far)}


def cut_lot(flat,lot,edits):
    count=0
    for n in flat.nodes.values():
        if terrain_kind(n.name) not in ('terrain','parcels') or not circle_hits(n.sphere,lot.bounds):
            continue
        v,f=n.mesh(flat.data)
        v,f,stats=clip_triangles(v,f,lot)
        affected=stats["clipped_triangles"]+stats["removed_triangles"]
        if affected:
            edits[n.name]=kn5_patch.indices_payload(flat,n,f,v)
            count+=affected
    return count


def clipped_leaves(track,layout):
    path=track/DRESS
    with kn5_patch.open_flat(path) as flat:
        name='mt_leaves_lane_002'; node=flat.nodes[name]
        v,f=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v)
        # The mountain dressing is an alpha-tested road ribbon.
        centers=xyz[f].mean(1)
        use=shapely.intersects_xy(layout.ribbon(232.,263.,-3.55,3.55),*centers[:,:2].T)
        keep=~use
        tri=xyz[f[~keep]]
        area=.5*abs(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]).sum()
        if not keep.all(): patch_file(path,flat,{name:kn5_patch.indices_payload(flat,node,f[keep])})
    return {'s2_extent_m':[232.,263.],'card_faces':int((~keep).sum()),'card_plan_area_m2':float(area),
            'reason':'上り20の手前で輪の見え方を覆う濃い落ち葉の帯。写真20上り・追加252下り・254上りで路上に同じ帯がないことを照合。透明画素を含むカード面積。'}


def add_parking(manifest,group,layout,lot,floor,road):
    # The photo shows a gentle rise from the open gutter to the shaded rear.
    # Tie the perimeter back into the exact previous ground. The far rear
    # remains softly sloping and does not need a retaining wall.
    def level(x,y):
        xy=np.c_[x,y]
        s,d=layout.coordinates(xy)
        old=floor(xy)
        curb=road(layout.at(s,-3.15))
        grade=curb+.04+.035*np.maximum(-d-3.85,0)
        w=np.clip(shapely.distance(lot.boundary,shapely.points(xy))/.96,0,1)
        if not np.isfinite(old).all(): raise ValueError("駐車場の既存地表に欠損")
        return old+(grade-old)*w
    tris=[]
    for i,(v,f,uv) in enumerate(grid_drape(lot,level,cell=.35,uv_scale=2.8)):
        manifest.add_mesh(group,f'1GRASS_m08_north_parking_{i}',v,f,uv,'m05_gravel')
        tris.append(v[f])
    lot_floor=Height(np.concatenate(tris))
    def final_floor(xy):
        levels=floor(xy)
        over=lot_floor(xy)
        return np.where(np.isfinite(over),over,levels)
    return final_floor


def add_sign(parts,layout,floor,s,d,heading,kind,contacts):
    xy=layout.at(s,d)[0]; z=float(floor(xy)[0])
    name='m08_north_'+kind
    # The right-hand old road-limit assembly is facing downhill. Its pale
    # backs can be seen in the opposing 18_f photograph.
    top=1.72 if kind=='P' else 3.53
    contacts.append({"id":name,"xyz":[[*xy,z-.015]]})
    parts.cyl("m08_north_metal",[*xy,z-.015],[*xy,z+top],.040 if kind=='P' else .045,seg=10)
    if kind=='P':
        plates=[("P",1.37,.46,.68,RECTANGLE)]
    else:
        plates=[("parking",1.77,.55,.55,CIRCLE),("overtake",2.39,.55,.55,CIRCLE),
                ("40",2.95,.55,.55,CIRCLE),("end",3.43,.35,.35,CIRCLE)]
        if kind=='down':
            plates += [('arrow',a,.48,.13,RECTANGLE) for a in (1.39,2.10,2.71)]
    normal=np.array([np.sin(np.radians(heading)),np.cos(np.radians(heading))])
    for title,center,w,h,shape in plates:
        board(parts,xy+normal*.06,z+center,heading,w,h,shape,title,depth=.027,rim=SIGN_METAL)


def parking_sapling(parts,layout,floor,contacts):
    # Same trunk in the 238 m transverse photo (x=605/750) and the camera
    # at 247 m looking back (x=472/750). Height follows the near photo.
    root_xy=layout.at(235.26,-5.47)[0]
    root=np.r_[root_xy,floor(root_xy)[0]-.012]
    fork=root+[.06,.04,1.15]
    parts.cyl('m04_bark',root,fork,.067,seg=8)
    rng=np.random.default_rng(8103)
    for offset in ([.64,.32,1.84],[-.69,-.13,1.96],[.23,-.76,1.53],
                   [-.22,.78,1.62],[.03,.08,2.19]):
        branch=fork+offset
        parts.cyl('m04_bark',fork,branch,.032,seg=6)
        for v,_,uv in leaf_cluster(branch,[.87,.91,.65],rng,6):
            parts.quad('m04_crown',v,uv)
    contacts.append({'id':'m08_north_parking_sapling','xyz':[root.tolist()]})


def add_bridge(parts,layout,floor,side,contacts):
    # Real concrete rails have daylight between the curb and the round top
    # rail. Both shoulders of the photographed bridge are retained.
    coords=layout.at(np.linspace(217.9,226.65,6),side*3.68)
    z=floor(coords)
    for i,xy in enumerate(coords):
        start=np.r_[xy,z[i]-.012]
        contacts.append({"id":f"m08_north_bridge_{side}_post_{i}","xyz":[start.tolist()]})
        tangent=coords[min(i+1,len(coords)-1)]-coords[max(0,i-1)]
        tangent=tangent/np.linalg.norm(tangent)
        normal=np.array([-tangent[1],tangent[0]])
        def local(a,b,c):
            return np.r_[xy+a*tangent+b*normal,c]
        parts.box('m08_north_bridge_cap',local,-.11,.11,-.09,.09,start[2],z[i]+.79)
        if i==len(coords)-1: continue
        nxt=coords[i+1]
        parts.cyl('m08_north_bridge_cap',np.r_[xy,z[i]+.76],np.r_[nxt,z[i+1]+.76],.079,seg=10)
        # Raised stone curb under the concrete rail, photographed from 19_f.
        for dz0,dz1 in [(-.015,.28)]:
            def curb(a,b,c):
                t=a/np.linalg.norm(nxt-xy)
                return np.r_[xy+t*(nxt-xy)+b*normal,z[i]+(z[i+1]-z[i])*t+c]
            parts.box('m08_north_bridge_curb',curb,0,np.linalg.norm(nxt-xy),-.105,.105,dz0,dz1)


def rail(manifest,group,layout,floor,a,b,name,contacts):
    line=layout.at(layout.samples(a,b),-3.69)
    def z_fn(x,y):
        return floor(np.c_[x,y])
    for label,v,f,uv,_mat,show in _guardrail(line,z_fn):
        if not show: continue
        if label.endswith('posts'):
            # The original helper embeds 30 cm. Retain 2 cm of embedment
            # at every generated foot; identify the base ring of each post.
            for i,post in enumerate(v.reshape(-1,23,3)):
                bottom=post[:11]; center=(bottom[:-1].mean(0))
                z=floor(center[None,:2])[0]
                bottom[:,2]=z-.02
                contacts.append({"id":f"{name}_post_{i}","xyz":[[*center[:2],z-.02]]})
        manifest.add_mesh(group,name+'_'+label,v,f,uv,"m08_north_beam" if label.endswith('beam') else "m08_north_metal")


def wire_fence(parts,layout,floor,contacts):
    # Chain-link along the uphill left verge. Use the actual Minoge
    # wire material already present in the trial KN5.
    ss=layout.samples(226.65,274.,2.)
    xy=layout.at(ss,3.72)
    z=floor(xy)
    for i,(p,base) in enumerate(zip(xy,z,strict=True)):
        parts.cyl('m08_north_mesh_post',np.r_[p,base-.012],np.r_[p,base+.91],.025,seg=7)
        contacts.append({"id":f"m08_north_mesh_post_{i}","xyz":[[*p,base-.012]]})
        if i==len(ss)-1:continue
        q=xy[i+1]; up=z[i+1]
        parts.cyl('m08_north_mesh_post',np.r_[p,base+.87],np.r_[q,up+.87],.019,seg=7)
        parts.quad('m02_wiremesh',[np.r_[p,base+.1],np.r_[q,up+.1],np.r_[q,up+.86],np.r_[p,base+.86]],
                   [[0,0],[2,0],[2,.76],[0,.76]])


def wall_backing(manifest,group,layout,floor,contacts):
    s=layout.samples(254.1,284.,.46)
    foot=layout.at(s,-3.76); z=floor(foot)
    heights=np.interp(s,[254.1,255.6,259.5,266.,277.,281.,284.],[.14,.72,1.55,1.80,2.10,2.65,3.30])
    crest=layout.at(s,-3.76-.28*heights)
    top=np.c_[crest,z+heights]
    heel=layout.at(s,-7.5); deep=floor(heel)
    verts=np.r_[np.c_[foot,z-.018],top]
    # Near face is oriented towards the carriageway.
    n=len(s)
    idx=np.arange(n-1)
    faces=np.c_[idx,idx+1,idx+n+1,idx+n]
    normal=np.cross(verts[faces[0,1]]-verts[faces[0,0]],verts[faces[0,2]]-verts[faces[0,0]])
    if np.dot(normal[:2],(layout.at(s[0],0)-foot[0])[0])<0:faces=faces[:,::-1]
    chain=np.r_[0,np.linalg.norm(np.diff(foot,axis=0),axis=1).cumsum()]
    uv=np.c_[np.tile(chain,2),np.r_[np.zeros(n),heights]]/2.45
    manifest.add_mesh(group,'m08_north_stone_face',verts,faces,uv,'m02_kenchi')
    contacts.append({'id':'m08_north_stone_face','xyz':verts[:n].tolist()})
    xyz=np.r_[top,np.c_[heel,deep+.008]]
    crest_f=np.c_[idx,idx+1,idx+n+1,idx+n]
    if np.cross(xyz[crest_f[0,1]]-xyz[crest_f[0,0]],xyz[crest_f[0,2]]-xyz[crest_f[0,0]])[2]<0:
        crest_f=crest_f[:,::-1]
    manifest.add_mesh(group,'1GRASS_m08_north_crest',xyz,crest_f,xyz[:,:2]/2.6,'m07_bank_soil')
    tri=xyz[np.vstack((crest_f[:,[0,1,2]],crest_f[:,[0,2,3]]))]
    cap=Height(tri)
    def surface(points):
        z=floor(points); new=cap(points)
        return np.where(np.isfinite(new),np.maximum(z,new),z)
    return surface


def apply(track,layout,manifest,group):
    track=Path(track)
    materials(manifest)
    surfaces,_=read_surfaces(track,layout)
    ground=Height(np.concatenate([t for k,t in surfaces.items() if k!='photo_wall']))
    road=Height(surfaces['road'])
    lot=parking_area(layout)
    stats={"source_photos":SOURCES,"parking_area_m2":lot.area,"contacts":[]}
    with kn5_patch.open_flat(track/MAIN) as flat:
        edits,additions={},{}
        for name in ('1WALL_track_parapet_102','1WALL_track_parapet_103'):
            hide_wall(flat,name,edits)
        stats['retaining']=retaining(flat,layout,edits,additions)
        stats['pavement']=pave_road(flat,layout,manifest,group,edits)
        stats['clipped_main_land_faces']=cut_lot(flat,lot,edits)
        patch_file(track/MAIN,flat,edits,additions)
    with kn5_patch.open_flat(track/MODEL) as flat:
        edits,roots=clear_plants(flat,lot)
        stats['parking_trees_removed']=roots
        stats['clipped_overlay_land_faces']=cut_lot(flat,lot,edits)
        if edits:patch_file(track/MODEL,flat,edits)
    stats['removed_litter']=clipped_leaves(track,layout)
    floor=add_parking(manifest,group,layout,lot,ground,road)
    contacts=stats["contacts"]
    parts=Parts()
    parking_sapling(parts,layout,floor,contacts)
    for side in (-1,1):add_bridge(parts,layout,floor,side,contacts)
    rail(manifest,group,layout,floor,226.9,240.2,'m08_north_guardrail_main',contacts)
    rail(manifest,group,layout,floor,250.3,254.0,'m08_north_guardrail_upper',contacts)
    wire_fence(parts,layout,floor,contacts)
    add_sign(parts,layout,floor,240.28,-4.10,105.,'P',contacts)
    add_sign(parts,layout,floor,217.04,-4.36,273.,'down',contacts)
    add_sign(parts,layout,floor,214.85,3.72,96.,'up',contacts)
    for name,v,f,uv,mat,visible in parts.items('m08_north',None):
        mat=("m08_north_metal" if mat==SIGN_METAL else mat.replace("t02b_sign_","m08_north_sign_"))
        manifest.add_mesh(group,name,v,f,uv,mat,visible)
    final=wall_backing(manifest,group,layout,floor,contacts)
    rng=np.random.default_rng(8132)
    ss=np.repeat(np.arange(207.,218.,.46),4)+rng.uniform(-.20,.20,96)
    d=np.tile([-4.30,-4.95,-5.64,-6.51],24)+rng.uniform(-.15,.15,96)
    plants=layout.at(ss,d)
    ss2=np.repeat(np.arange(254.7,283.,.63),2)
    d2=np.tile([-5.28,-6.17],len(ss2)//2)+rng.uniform(-.24,.24,len(ss2))
    shrubs=np.r_[plants,layout.at(ss2,d2)]
    z=final(shrubs)
    wall_z=Height(surfaces['photo_wall'])(shrubs)
    valid=np.isfinite(z) & (~np.isfinite(wall_z) | (z>wall_z+.015))
    shrubs,z=shrubs[valid],z[valid]
    trunk=Parts()
    leaves=[]; uvs=[]
    for i,(p,base) in enumerate(zip(shrubs,z,strict=True)):
        # The stem is attached to the actual terrain; leaf cards alone have
        # no support which can be measured in the final scene.
        height=rng.uniform(.76,1.52)
        spread=rng.uniform(.48,.87)
        tip=np.r_[p+rng.uniform(-.17,.17,2),base+.68*height]
        trunk.cyl('m04_bark',np.r_[p,base-.012],tip,.023,seg=5)
        for v,_,uv in leaf_cluster(tip,[spread,spread*.85,.49*height],rng,7):
            leaves.extend(v); uvs.extend(uv)
        contacts.append({"id":f"m08_north_shrub_{i}","xyz":[[*p,base-.012]]})
    for name,v,f,uv,mat,visible in trunk.items('m08_north_undergrowth',None):
        manifest.add_mesh(group,name,v,f,uv,mat,visible)
    manifest.add_mesh(group,'m08_north_undergrowth_leaf',leaves,np.arange(len(leaves)).reshape(-1,4),uvs,
                      'm07_bank_leaf',cast_shadows=False)
    stats.update(parking_sapling_s2_offset_m=[235.26,-5.47],shrubs=len(shrubs),bridge_open_span_m=8.75,wire_fence_m=47.35,
                 surveyed_s2_sign_positions=[[240.28,-4.10],[217.04,-4.36],[214.85,3.72]],
                 wall_height_range_m=[.14,3.30],guardrail_ranges_s2_m=[[226.9,240.2],[250.3,254.]])
    return stats
