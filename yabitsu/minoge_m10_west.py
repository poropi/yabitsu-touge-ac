"""蓑毛の西側宅地。道路・側溝の外側に庭の出入口と地盤をつなぐ。"""
import json
import struct

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString, MultiPoint, Polygon

from . import kn5, kn5_patch
from .house_kit import Parts
from .kominoge_stage import circle_hits, clip_triangles, in_bbox
from .kominoge_t02b_greenery import ground_texture, leaf_cluster, stone_texture
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK
from .minoge_m02_stage import DRESS, MODEL
from .minoge_m06_audit import read_surfaces, source_placements, terrain_kind
from .minoge_m07_stage import transform_parts
from .minoge_m08_north import paint
from .minoge_m09_central import remove_plant
from .town import grid_drape

BASE = WORK / "build_m09.final"
REMOVED = ("m03_g_west_garden1", "m03_g_west_garden2")


def outline(layout, pairs):
    s, d = np.asarray(pairs, float).T
    return Polygon(layout.at(s, d)).buffer(0)


def north_edge(d):
    return 23.55 - .057 * (np.asarray(d) - 4.1)


def update_file(path, function):
    temporary = path.with_suffix(".m10west.tmp")
    with kn5_patch.open_flat(path) as flat:
        edits, details = function(flat)
        if edits:
            flat.patch(temporary, edits)
            kn5_patch.verify_patch(flat, temporary, edits)
    if edits:
        temporary.replace(path)
    return details


def strip_old(track, layout, cut):
    """旧工事設備・重複柵を外し、宅地の範囲だけ元の地面を切り取る。"""
    stats = {}
    works = {"sign_koji_114", "cone_114", "barricade_114", "barricade_114_back",
             "barricade_114_legs", "1WALL_side_block_014"}
    rails = {"dress_fence_010", "dress_fence_010_back", "dress_fence_031", "dress_fence_031_back"}
    old_walls = {"1WALL_m06_m03_g_west_low", "1WALL_m06_m03_g_west_hedge"}
    # The longitudinal retaining face survives on the high side of the narrow lane.
    wall_cut = outline(layout, [(-72,2), (north_edge(2),2), (north_edge(18),18), (-72,18)])

    for filename in (MAIN, MODEL, DRESS):
        def edit(flat):
            edits, counts = {}, {}
            remove = {MAIN: works, MODEL: old_walls, DRESS: rails}[filename]
            if not remove.issubset(flat.nodes):
                raise ValueError(f"西の撤去対象がM09と異なります {remove - flat.nodes.keys()}")
            for name, node in flat.nodes.items():
                if name in remove:
                    edits[name] = b""
                    counts[name] = {"removed_triangles": node.index_count // 3}
                    continue
                if not node.sphere or not circle_hits(node.sphere, cut.bounds):
                    continue
                if name in {"m04_grass","m04_grass_back","hk_m04_screen_m04_crown","hk_m04_screen_m04_crown_back"}:
                    v, f = node.mesh(flat.data)
                    xyz = kn5_patch.world_vertices(v)
                    # Crossed cards share their centre. Only remove cards in the new yards.
                    mask = shapely.covers(cut, shapely.points(xyz[f].mean(1)[:, :2]))
                    if mask.any():
                        edits[name] = kn5_patch.indices_payload(flat, node, f[~mask])
                        counts[name] = {"removed_triangles": int(mask.sum())}
                    continue
                if name == "1WALL_m06_m03_g_west_red":
                    region = wall_cut
                elif ((terrain_kind(name) in {"terrain", "parcels"} or name.startswith(("1GRASS_m07_","1GRASS_m08_","1GRASS_m09_","1ROAD_m07_","1ROAD_m08_","1ROAD_m09_")))):
                    region = cut
                else:
                    continue
                v, f = node.mesh(flat.data)
                nv, nf, metrics = clip_triangles(v, f, region)
                if metrics["clipped_triangles"] or metrics["removed_triangles"]:
                    edits[name] = kn5_patch.indices_payload(flat, node, nf, nv)
                    counts[name] = metrics
            return edits, counts
        stats[filename] = update_file(track / filename, edit)
    return stats


def move_garden_pole(track, layout, ground):
    """同じ電柱の幹・碍子・腕金と、接続する三つの架線径間を動かす。"""
    original = layout.features["elec_w1"][0]
    destination = layout.at(-3.20, 4.77)[0]
    path = track / MODEL
    pole = "1WALL_hk_m02_post_elec_w1_m02_pole"
    with kn5_patch.open_flat(path) as flat:
        vertices, faces = flat.nodes[pole].mesh(flat.data)
        xyz = kn5_patch.world_vertices(vertices)[np.unique(faces)]
    bottom = xyz[xyz[:,2] < xyz[:,2].min()+.005]
    foot_xy = destination + bottom[:,:2] - original
    base_z = float(ground(foot_xy).min())-.003
    shift = np.r_[destination-original, base_z-bottom[:,2].min()]
    neighbours = [layout.features[k][0] for k in ("elec_w0", "elec_w2")]
    def change(flat):
        edits, counts = {}, {}
        for name,node in flat.nodes.items():
            if not (name==pole or name.startswith(("hk_m02_signs_m02_rust","hk_m02_signs_m02_insulator",
                                                     "m02_wires_w_","m02_wires_cross_0"))):
                continue
            v,f=node.mesh(flat.data)
            world=kn5_patch.world_vertices(v)
            if name == pole:
                weight=np.ones(len(v))
            elif name.startswith("hk_m02_signs_"):
                weight=(np.linalg.norm(world[:,:2]-original,axis=1)<.94).astype(float)
            else:
                ends=[layout.features["elec_e1"][0]] if "cross_0" in name else neighbours
                weight=np.zeros(len(v))
                for end in ends:
                    span=end-original
                    delta=world[:,:2]-original
                    t=(delta@span)/(span@span)
                    distance=np.linalg.norm(delta-np.clip(t,0,1)[:,None]*span,axis=1)
                    w=np.where((distance<.85)&(t>-.006)&(t<=1.004),1-np.clip(t,0,1),0)
                    weight=np.maximum(weight,w)
            use=weight>0
            if not use.any(): continue
            edited=v.copy()
            edited[use,:3]=(world[use]+weight[use,None]*shift)@kn5.C.T
            payload=kn5_patch.indices_payload(flat,node,f,edited)
            center=edited[:,:3].mean(0)
            radius=np.linalg.norm(edited[:,:3]-center,axis=1).max()+.001
            edits[name]=payload[:-17]+struct.pack("<4f",*center,radius)+payload[-1:]
            counts[name]=int(use.sum())
        return edits,counts
    counts=update_file(path,change)
    return {"id":"m10_west_garden_pole","xyz":(bottom+shift).tolist(),
            "buried_reason":"電柱の根入れ。"}, {"source_s2_m":float(layout.coordinates(original)[0][0]),
            "destination_s2_m":-3.20,"destination_setback_m":4.77,"shift_enu_m":shift.tolist(),
            "triangulation":"m05_03_f と side_04_L の幹中心・幅600換算 x=165.5, 428。",
            "edited_vertices":counts}


def make_materials(manifest):
    gravel = np.asarray(ground_texture("gravel"), float)
    paint(manifest, "m10_west_light_gravel", Image.fromarray(np.clip(gravel * 1.12 + 42, 0, 255).astype("uint8")))
    field = np.asarray(ground_texture("field"), float)
    paint(manifest, "m10_west_earth", Image.fromarray(np.clip(field * [1.07,1.10,1.08] + 15, 0, 255).astype("uint8")))
    # 灰色の石を斜めに張った門の通路。石目を実写の画像として貼り込まない。
    stone = np.asarray(stone_texture(), float)
    grey = stone.mean(axis=2)
    paint(manifest, "m10_west_pavers", Image.fromarray(np.clip(grey[...,None]*[.89,.92,.93],0,255).astype("uint8")))


def shrub(parts, xy, base, height, radius, rng):
    root = np.r_[xy, base-.02]
    parts.cyl("m04_bark", root, np.r_[xy,base+height*.6], max(.018,.048*height), seg=5)
    angle = np.arange(9)*2*np.pi/9 + rng.uniform(0,.7)
    radial = np.c_[np.cos(angle),np.sin(angle)] * radius
    rings = [np.c_[xy + radial*width, base + height*(fraction+rng.uniform(-.025,.025,len(angle)))]
             for fraction,width in ((.25,.30),(.36,.81),(.62,1.),(.87,.84),(1.,.22))]
    for lower, upper in zip(rings, rings[1:]):
        for i in range(9):
            j=(i+1)%9
            parts.quad("m07_plaza_hedge", [lower[i],lower[j],upper[j],upper[i]],
                       [(i/4,0),((i+1)/4,0),((i+1)/4,.7),(i/4,.7)])
    for i in range(9):
        j=(i+1)%9
        parts.tri("m07_plaza_hedge",[rings[-1][i],rings[-1][j],np.r_[xy,base+height*1.025]],
                  [(0,0),(1,0),(.5,1)])
        tip = np.r_[xy+radial[i]*.91, base+height*.74]
        for v, _, uv in leaf_cluster(tip, [.22*radius,.19*radius,.15*height], rng, 2):
            parts.quad("m07_bank_leaf", v, uv)
    return root.tolist()


def retaining(parts, material, toe, crest):
    """各区間の両端で地表に合わせ、道から見える側の法線を作る。"""
    toe, crest = np.asarray(toe), np.asarray(crest)
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(toe[:,:2],axis=0),axis=1))]
    for i in range(len(toe)-1):
        face = [toe[i],toe[i+1],crest[i+1],crest[i]]
        uv = [[length[i]/3,0],[length[i+1]/3,0],[length[i+1]/3,(crest[i+1,2]-toe[i+1,2])/3],
              [length[i]/3,(crest[i,2]-toe[i,2])/3]]
        parts.quad(material, face, uv)
        parts.quad(material, face[::-1], uv[::-1])


def apply(track, layout, manifest, group):
    surfaces, _ = read_surfaces(track, layout)
    old_pieces = list(surfaces.values())
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name,node in flat.nodes.items():
            if name.startswith(tuple(f"{kind}_m{rev:02}_" for kind in ("1GRASS","1ROAD") for rev in (7,8,9))):
                v,f = node.mesh(flat.data)
                old_pieces.append(kn5_patch.world_vertices(v)[f])
    old = Height(np.concatenate(old_pieces))
    supports = dict(np.load(BASE / "m09_support_points.npz"))
    objects = source_placements(json.loads((BASE / "m09_placement.json").read_text()))
    changes = {"m03_H26": [0.,0.,-2.15], "m03_H28":[0.,0.,-3.04],
               "m03_H32":[0.,0.,.90], "m03_H33":[0.,0.,.96]}
    # 正面と真横から求めた駐車場北辺。承認済みの石塀をこの位置へ平行に移す。
    delta = (layout.at(-52.1,4.3)-layout.at(-57.1,3.7))[0]
    changes["m03_g_west_gravel"] = [*delta,.60]
    # 下側の笹・低い果樹は駐車スペースの外、石積みの南寄り。
    delta = (layout.at(-65.8,7.8)-layout.at(-60.4,7.2))[0]
    changes["m03_g_fruit_patch"] = [*delta,-.03]
    # 赤屋根前の庭木は下げた庭面に植え戻す。
    changes["m03_g_round_center"]=[0.,0.,-1.12]
    changes["m03_g_round_upper"]=[0.,0.,-1.06]
    roots = {k:np.asarray(v)+changes.get(k, [0.,0.,0.]) for k,v in supports.items()}
    southern = layout.ribbon(-70.2, -5., 3.34, 20.)
    northern = outline(layout,[(-5.15,3.34),(north_edge(3.34),3.34),(north_edge(36),36),
                               (4.,36),(-5.15,24)])
    region = southern.union(northern)
    # Behind the photographed carport and warehouse keep the native parcel
    # and the side of the next house. The courtyard ends at its rear wall.
    region = region.difference(layout.ribbon(-40.,-17.,15.5,21.))
    region = region.difference(layout.ribbon(-51.,-39.8,15.5,21.))
    region = region.difference(layout.ribbon(-17.,-5.,18.5,21.))
    paved = np.concatenate([surfaces["road"],surfaces["gutter"]])
    mask = in_bbox(paved[:,:,:2],region.bounds)
    hard = shapely.union_all(shapely.polygons(paved[mask,:,:2]))
    region = region.difference(hard)
    # 既存の倉庫植栽はM09で各根が細い個別の土の盛りに接している。
    # 粗い庭の格子に置き換えるとその盛りが消えるので、根元の現物を保存する。
    prior=json.loads((BASE/'m09_build.json').read_text())
    warehouse_roots=np.vstack([item["xyz"] for item in prior["warehouse"]["contacts"] if "shrub" in item["id"]])
    region=region.difference(MultiPoint(warehouse_roots[:,:2]).convex_hull.buffer(.75))
    # 4281mの現地写真では、白い柵が終わったところで短い土留めが
    # 道と直角に折れ、低い倉庫側と上段の舗装入口を分ける。
    side_d=np.linspace(4.22,14.35,38)
    side_s=-16.65-.15*(side_d-4.22)
    lower_xy=layout.at(side_s-.08,side_d)
    upper_xy=layout.at(side_s+.08,side_d)
    side_strip=Polygon(np.r_[lower_xy, upper_xy[::-1]])
    region=region.difference(side_strip)
    gutter = Height(np.concatenate([surfaces["gutter"],surfaces["road"]]))
    u = np.arange(-72.,27.,.13)
    rim = gutter(layout.at(u,layout.width(u,1)+.52))
    valid = np.isfinite(rim)
    def edge(s): return np.interp(s,u[valid],rim[valid])

    house_areas = []
    site_areas = []
    for key, feet in roots.items():
        if key in REMOVED: continue
        geom = MultiPoint(feet[:,:2]).convex_hull
        if not region.buffer(.9).intersects(geom): continue
        obj=objects[key]
        is_house = obj.row.get("category")=="建物・付属棟" or obj.row.get("source_group")=="houses"
        if is_house:
            house_areas.append((geom, float(np.median(feet[:,2]))+.008))
        else:
            site_areas.append((key,geom,feet))
    for item in prior["warehouse"]["contacts"]:
        feet=np.array(item["xyz"])
        site_areas.append((item['id'],MultiPoint(feet[:,:2]).convex_hull,feet))
    # Preserve M09's exact ground away from the roadside patch and under
    # the high, fixed warehouse. The exposed courts are separately graded.
    rear = LineString(layout.at([-70.2,-52.,-40.,-18.,-5.15,4.,north_edge(36)],
                               [20.,20.,15.5,15.5,24.,36.,36.]))
    def design(x,y):
        xy = np.c_[x,y]
        points=shapely.points(xy)
        s,d=layout.coordinates(xy)
        saved=old(xy)
        # On the exact cut through two existing KN5 patches their float32
        # edges may leave a sub-millimetre void. Sample both one-mm sides.
        hole=~np.isfinite(saved)
        if hole.any():
            q=xy[hole]
            candidates=np.array([old(q+off) for off in ([.001,0],[-.001,0],[0,.001],[0,-.001])])
            saved[hole]=np.nanmedian(candidates,axis=0)
        street=edge(s)
        # 国土地理院DEM1Aの横断測点では、庭は道路の先まで同じ傾斜ではなく、
        # 赤屋根の小屋と母屋の範囲で約310.3～310.5mの段を共有する。
        bench = np.interp(s,[-70.2,-61,-54,-50,-44,-41,-35,-29,-18,-16,-12,-9,-6,-2,2,8,16,24],
                          [303.73,303.83,304.30,304.80,304.95,305.70,306.20,307.75,308.09,309.05,
                           309.16,309.57,309.94,310.04,310.32,310.66,310.91,311.03])
        transition=np.clip((d-4.12)/3.5,0,1)
        z=street + transition*(bench-street)
        park=np.clip((-s-53.)/2.,0,1)*np.clip((s+70.2)/1.0,0,1)
        curb_end=np.clip((-s-61.0)/3.2,0,1)
        z=z+park*(bench-z)*np.maximum(curb_end,np.clip((d-4.1)/1.5,0,1))
        grade=np.clip(np.minimum((s+70.2)/1.2,shapely.distance(points,rear)/np.interp(s,[-18.,-5.,4.],[2.3,4.,8.])),0,1)
        z=saved + grade*(z-saved)
        for geom,level in house_areas:
            distance=shapely.distance(points,geom)
            # Hold the entire building's underside, including footprints
            # divided by an alcove, on the plane of its original foundation.
            w=np.clip((2.0-distance)/1.45,0,1)
            z=z+w*(level-z)
        # 各入口から車庫の前縁へ、道路の横断勾配に続く一枚の面を取る。
        # 倉庫側の下段だけは旧標高を保ち、勾配を土留めの高さに渡す。
        wall_s=-16.65-.15*(d-4.22)
        delta_s=s-wall_s
        extent=np.clip((d-4.22)/.60,0,1)*np.clip((14.35-d)/.70,0,1)
        w=np.clip(1-np.maximum(-.08-delta_s,0)/.7,0,1)*extent*(delta_s<0)
        z+=w*(saved-z)
        w=np.clip(1-np.maximum(delta_s-.08,0)/.55,0,1)*extent*(delta_s>0)
        pavement=np.interp(d,[4.22,8.8,14.35],[edge(np.array([-16.65]))[0],309.074,309.074])
        z+=w*(pavement-z)
        for key,geom,feet in site_areas:
            distance=shapely.distance(points,geom)
            w=np.clip((.94-distance)/.49,0,1)
            if key in changes:
                if key=="m03_g_west_gravel":
                    # Sloped wall footing. Match its two end levels.
                    along, _=layout.coordinates(feet[:,:2])
                    order=np.argsort(along)
                    local=np.interp(s,along[order],feet[order,2])+.008
                else:
                    local=np.full(len(z),np.median(feet[:,2])+.006)
            else:
                local=saved
            z=z+w*(local-z)
        return z

    mask=strip_old(track, layout, region.union(side_strip))
    for key in REMOVED: remove_plant(track,objects[key])
    transforms={k:(np.eye(3),np.asarray(v)) for k,v in changes.items()}
    transform_parts(track,objects,transforms)
    transform_parts(track,objects,{k:v for k,v in transforms.items() if k in ("m03_H26","m03_H28","m03_H32","m03_H33")},night=True)

    make_materials(manifest)
    material_regions = [
        ("parking","m10_west_light_gravel",outline(layout,[(-69.8,3.36),(-52,3.36),(-53.5,14.6),(-66.5,15.2),(-69.5,10)])),
        ("field_walk","m05_gravel",outline(layout,[(-52.05,3.36),(-47.8,3.36),(-45.6,15.3),(-50.5,14.0)])),
        ("field","m10_west_earth",layout.ribbon(-52,-39.8,3.34,15.5)),
        ("stone_entry","m10_west_pavers",outline(layout,[(-40.15,3.33),(-34.76,3.33),(-34.0,15.3),(-40.7,15.0)])),
        ("white_shed_apron","m05_apron",outline(layout,[(-16.68,3.35),(-11.31,3.35),(-10.5,11.9),(-18.0,12.1)])),
        ("white_garage_apron","m05_apron",outline(layout,[(-6.9,3.35),(-2.35,3.35),(-1.68,16.1),(-6.86,16.2)])),
        ("lane","m05_gravel",outline(layout,[(20.55,3.35),(north_edge(3.35),3.35),(north_edge(29),29),(19.6,29),(20.8,15.4)])),
        ("row_garden","m10_west_earth",layout.ribbon(-17,26,3.31,36.1)),
        ("parking_return","m10_west_earth",layout.ribbon(-70.25,-50,3.34,20.1)),
        ("shed_garden","m10_west_earth",layout.ribbon(-35.3,-16.95,3.31,15.55)),
    ]
    remaining=region
    counts={}
    extra=[]
    for label,mat,area in [*material_regions,("verge","m04_ground",region)]:
        clipped=remaining.intersection(area)
        remaining=remaining.difference(area)
        if clipped.area<.001: continue
        for i,(v,f,uv) in enumerate(grid_drape(clipped, design, cell=.48, uv_scale=2.7)):
            if not np.isfinite(v).all(): raise ValueError(f"西側の地盤に空白 {label} {v[~np.isfinite(v[:,2])][:5]}")
            manifest.add_mesh(group,f"1GRASS_m10_west_{label}_{i}",v,f,uv,mat)
            extra.append(v[f])
        counts[label]={"area_m2":float(clipped.area),"material":mat}
    new=Height(np.concatenate(extra))
    def ground(xy):
        z=new(xy)
        return np.where(np.isfinite(z),z,old(xy))

    pole_contact, pole_audit = move_garden_pole(track, layout, ground)
    contacts=[pole_contact]
    garden=Parts()
    rng=np.random.default_rng(42361)
    # 面の中心は元の地面も取り除く。縁の高さは左右それぞれの現物から採る。
    # strip_old の切り取り領域に土留めを含めて、元の土が壁を貫かないようにする。
    lower=np.c_[lower_xy,design(*lower_xy.T)-.012]
    upper=np.c_[upper_xy,np.maximum(design(*upper_xy.T),lower[:,2]+.012)]
    retaining(garden,"m02_concrete",lower,upper)
    coping=np.c_[lower_xy,upper[:,2]]
    for j in range(len(upper)-1):
        face=np.array([coping[j],upper[j],upper[j+1],coping[j+1]])
        if np.cross(face[1]-face[0],face[2]-face[0])[2]<0: face=face[::-1]
        garden.quad("m02_concrete",face,face[:,:2])

    for a,b in zip(upper,upper[1:]):
        garden.cyl("m02_rail",a+[0,0,.51],b+[0,0,.51],.014,seg=5)
    for i in [0,8,16,24,32,37]:
        p=upper[i]
        garden.cyl("m02_rail",p+[0,0,-.015],p+[0,0,.52],.017,seg=5)
    contacts.append({"id":"m10_west_shed_side_retaining","xyz":lower.tolist(),
                     "buried_reason":"低い庭と上段の土間を支える土留めの根入れ。"})
    # Low flower bed beside the parking and individual, clipped bushes between
    # the two white sheds. Keep the road-facing breaks for both paved aprons.
    shrubs=[(-54.2,7.8,.83,.65),(-54.5,10.0,.72,.60),(-53.8,5.55,.62,.46),
            (-10.2,7.7,.69,.59),(-9.3,8.6,.74,.57),(-8.4,9.6,.66,.51),
            (-7.4,10.3,.60,.56),(-7.0,10.9,.64,.52),(-.5,6.1,.58,.69),
            (1.3,7.7,.90,1.0),(2.95,8.2,.80,.85),(4.1,8.7,.70,.67)]
    shrubs.extend((s,4.9+.09*np.sin(s),1.14+.22*np.sin(.48*s),.90+.09*np.sin(s))
                  for s in np.arange(4.4,12.6,1.06))
    shrubs.extend((s,5.0+.19*np.cos(s),1.08+.11*np.sin(s),.82) for s in np.arange(24.3,30.5,1.25))
    for i,(s,d,h,r) in enumerate(shrubs):
        xy=layout.at(s,d)[0]
        root=shrub(garden,xy,float(ground(xy[None])[0]),h,r,rng)
        contacts.append({"id":f"m10_west_trimmed_{i:02}","xyz":[root]})

    # The blue/black plant net is behind the retained white street railing.
    for i,(s0,s1,d) in enumerate(((-47.7,-40.8,6.55),(-50.05,-45.4,12.65))):
        stations=np.linspace(s0,s1,int(np.ceil((s1-s0)/1.65))+1)
        xy=layout.at(stations,d);z=ground(xy)
        for j,(p,base) in enumerate(zip(xy,z)):
            garden.cyl("m08_north_mesh_post",np.r_[p,base-.015],np.r_[p,base+.73],.017,seg=5)
            contacts.append({"id":f"m10_west_plot_net_{i}_{j}","xyz":[[*p,float(base-.015)]]})
        for j in range(len(xy)-1):
            a,b=xy[j:j+2];lo,hi=z[j:j+2]
            uv=[[j,0],[j+1,0],[j+1,.64],[j,.64]]
            garden.quad("m02_wiremesh",[np.r_[a,lo+.04],np.r_[b,hi+.04],np.r_[b,hi+.7],np.r_[a,lo+.7]],uv)
    # The upper garden is retained by stone on the *side* of the lane.
    # The street itself stays open all the way to that corner.
    d=np.arange(4.13,28.4,.3);s=north_edge(d)
    low_xy=layout.at(s-.09,d);high_xy=layout.at(s+.08,d)
    low=np.c_[low_xy,ground(low_xy)-.025]
    upper=np.c_[high_xy,np.maximum(old(high_xy)+.014,low[:,2]+.04)]
    retaining(garden,"m04_material_149",low,upper)
    contacts.append({"id":"m10_west_lane_retaining","xyz":low.tolist()})
    # Clean up the narrow gutter-to-gravel lip at the southern side of the parking.
    u=np.arange(-69.8,-60.9,.25)
    inner=layout.at(u,4.19);outer=layout.at(u,4.065)
    lower=np.c_[outer,gutter(layout.at(u,layout.width(u,1)+.53))-.015]
    top=np.c_[inner,np.maximum(ground(inner),lower[:,2]+.015)]
    retaining(garden,"m04_material_149",lower,top)
    contacts.append({"id":"m10_west_parking_curb","xyz":lower.tolist(),
                     "buried_reason":"砂利を支える石積みの根入れ。"})
    # GRAVEL behind the car has a low retainer at the back; a lower, separate
    # row of local rocks encircles the base of the large tree at the garage.
    u=np.linspace(-65.3,-54.05,17);front=layout.at(u,13.25);back=layout.at(u,13.61)
    bottom=np.c_[front,ground(front)-.018];top=np.c_[back,ground(back)+.47]
    retaining(garden,"m07_bank_masonry",bottom,top)
    contacts.append({"id":"m10_west_parking_back_wall","xyz":bottom.tolist()})
    # 4311・4326 mには小屋より手前へ傾いた幹と、低い水平の樹冠が重なる。
    # 4296 mの大木も、根際から扇状に分岐した低い枝が写真で読める。
    for tag,s,d,spread,trunk_height in (("shed",17.3,5.30,1.55,2.2),("yard",-1.69,5.53,1.50,3.55)):
        xy=layout.at(s,d)[0]
        base=float(ground(xy[None])[0])
        origin=np.r_[xy,base-.02]
        trunk=np.r_[xy+[.27,.11],base+trunk_height]
        garden.cyl("m04_bark",origin,trunk,.12 if tag=="shed" else .17,seg=8)
        for i,ang in enumerate((.35,2.02,3.72,5.22)):
            offset=spread*np.array([np.cos(ang),np.sin(ang)])
            tip=trunk+np.r_[offset,.28+i*.10]
            garden.cyl("m04_bark",origin+.62*(trunk-origin),tip,.064,seg=6)
            # A short crown segment stems from each branch tip.
            shrub(garden,tip[:2],tip[2]-.14,.80 if tag=="shed" else 1.10,1.17 if tag=="shed" else 1.32,rng)
        contacts.append({"id":f"m10_west_{tag}_garden_tree","xyz":[origin.tolist()]})
    for j,(s,d) in enumerate([(-3.4,4.6),(-2.85,4.75),(-2.46,4.9),(-2.25,5.26),(-2.13,5.69),(-2.,6.02),(-1.85,6.45)]):
        xy=layout.at(s,d)[0];base=ground(xy[None])[0]
        angle=np.arange(6)*np.pi/3+rng.uniform(-.28,.28)
        radius=rng.uniform(.23,.40);height=rng.uniform(.20,.41)
        ring=xy+np.c_[np.cos(angle),np.sin(angle)]*radius
        foot=np.c_[ring,ground(ring)-.018]
        crest=np.c_[xy+(ring-xy)*.55,base+height*rng.uniform(.76,1.,6)]
        for k in range(6):
            n=(k+1)%6
            garden.quad("m07_bank_rock",[foot[k],foot[n],crest[n],crest[k]],[[0,0],[1,0],[1,1],[0,1]])
            garden.tri("m07_bank_rock",[crest[k],crest[n],np.r_[xy,base+height*1.03]],[[0,0],[1,0],[.5,1]])
        contacts.append({"id":f"m10_west_tree_stone_{j}","xyz":foot.tolist()})
    for _,v,f,uv,mat,_ in garden.items("m10_west",""):
        manifest.add_mesh(group,f"m10_west_{mat}",v,f,uv,mat)
    return {"contacts":contacts,"placement_shifts":{k:np.asarray(v).tolist() for k,v in changes.items()},
            "removed_placements":list(REMOVED),"terrain":counts,"old_nodes":mask,"garden_pole":pole_audit,
            "photo_references":[f"recheck_m09/side_sv/side_{i:02}_L.png" for i in range(7)],
            "ground_sampling":"build_m10.final/west/dem_profile.json"}
