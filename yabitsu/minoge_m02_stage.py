"""Build and verify the local Minoge M02 trial from the formal course."""
import argparse
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points

from . import config, geo, kn5, kn5_patch, s1_roadside
from .forest_light import read_tile
from .kominoge_stage import checksums, circle_hits, clips, clone_tree, patch, roots_inside, write_json
from .kominoge_t04_placement import Height, footprints
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, MAIN, ROAD, WORK, Ground, Layout
from .minoge_m02_scene import markings, materials, retaining, street_objects, vegetation

GROUP = "yabitsu_minoge_m02"
MODEL = GROUP + ".kn5"
DRESS = "yabitsu_s3_dress.kn5"
MOUNTAIN = "yabitsu_mountain_dress.kn5"
VISUAL = "yabitsu_visual_updates.kn5"
TREES = "yabitsu_trees_light.kn5"
BLOCKS = {"109": "009", "120": "020", "144": "044", "147": "047"}
TILE_PATTERN = re.compile(rb"^tree: ([^;]+)\.zip;")
MARKING_CUT = ("LINES_s1_edge", "LINES_track_centre")
EXACT_MAIN = {"LINES_track_pave_025", "LINES_track_pave_026", "1ROAD_s2_minoge_turnaround",
              "1WALL_s1_retaining_094", "1WALL_s1_retaining_095",
              "1WALL_s1_retaining_096", "1WALL_s1_retaining_097", "1WALL_s1_retaining_098",
              "1WALL_s1_retaining_101"}


def faces_in(flat, node, scope, *, strict=True):
    vertices, faces = node.mesh(flat.data)
    xyz = kn5_patch.world_vertices(vertices)
    mask = shapely.covers(scope,shapely.points(xyz[:,:2]))[faces].all(1)
    if strict and not mask.all():
        raise ValueError(f"旧部品が変更範囲を越えています: {node.name} ({sum(~mask)}面)")
    return vertices, faces, mask


def exact(flat, names, scope):
    edits = {}
    for name in names:
        node = flat.nodes.get(name)
        if node is None:
            raise ValueError(f"置き換える部品が見つかりません: {name}")
        faces_in(flat,node,scope)
        edits[name] = b""
    return edits


def prune_faces(flat, nodes, area, scope):
    edits, audit = {}, {}
    for node in nodes:
        if not node.sphere or not circle_hits(node.sphere,area.bounds):
            continue
        vertices, faces, allowed = faces_in(flat,node,scope,strict=False)
        xy = kn5_patch.world_vertices(vertices)[faces,:2]
        inside = shapely.covers(area,shapely.points(xy.mean(1)))
        remove = inside & allowed
        if not remove.any():
            continue
        kept = faces[~remove]
        edits[node.name] = kn5_patch.indices_payload(flat,node,kept) if len(kept) else b""
        audit[node.name] = {"removed":int(remove.sum()),"retained_raw_faces":len(kept),
                            "outside_raw_faces":int((~allowed).sum())}
    return edits, audit


def register(raw):
    files = s1_roadside.model_files(raw)
    ids = [int(x) for x in s1_roadside.SECTION_LINE.findall(raw)]
    if not ids or len(set(ids)) != len(files) or len(ids) != len(files) or MODEL in files:
        raise ValueError("元のモデル一覧を解釈できません")
    sep = b"\r\n" if b"\r\n" in raw else b"\n"
    add = [b"",f"[MODEL_{max(ids)+1}]".encode(),f"FILE={MODEL}".encode(),
           b"POSITION=0,0,0",b"ROTATION=0,0,0",b""]
    return raw + (b"" if raw.endswith(sep) else sep) + sep.join(add)


def patch_models(formal, trial, layout, ground):
    road_paint = layout.ribbon(1.,190.0,-4.6,4.6)
    edge_paint = layout.ribbon(-64.65,191.0,-4.6,4.6)
    plants = shapely.union_all(list(layout.plants.values()))
    tree_remove = plants.union(ground.yard.buffer(.35)).union(ground.channel.buffer(2.1))
    scope = layout.scope.buffer(.001)
    vegetation_scope = scope.buffer(-3.5)
    patch_report = {}

    def main(flat):
        names = EXACT_MAIN | {node for node in flat.nodes if node.removesuffix("_back") in EXACT_MAIN}
        for ident in BLOCKS:
            names |= {f"barricade_{ident}",f"barricade_{ident}_back",f"barricade_{ident}_legs",
                      f"sign_koji_{ident}",f"cone_{ident}"}
        edits = exact(flat, names,scope)
        edge_wall,wall_stats = prune_faces(flat,[flat.nodes["1WALL_s1_retaining_092"]],scope,scope)
        edits.update(edge_wall)
        terrain, stats = clips(flat,[flat.nodes[n] for n in ground.ground_nodes],ground.terrain_cut)
        edits.update(terrain)
        center = [n for n in flat.nodes.values() if n.name.startswith(MARKING_CUT[1])]
        edges = [n for n in flat.nodes.values() if n.name.startswith(MARKING_CUT[0])]
        center_edits, center_stats = clips(flat,center,road_paint)
        edge_edits, edge_stats = clips(flat,edges,edge_paint)
        edits.update(center_edits | edge_edits)
        legacy = [node for node in flat.nodes.values() if node.name.startswith("TREES_s1_")]
        old_tree, tree_stats = prune_faces(flat,legacy,tree_remove,scope)
        edits.update(old_tree)
        return edits,{"exact_removals":sorted(names),"terrain":stats,"paint":center_stats | edge_stats,
                      "red_post_retained_osm_node":9327891444,"wall_at_scope_limit":wall_stats,"legacy_trees":tree_stats,"retained_side_road_colliders":list(BLOCKS.values())}

    def dress(flat):
        center=[n for n in flat.nodes.values() if n.name.startswith("dress_centre_")]
        edges=[n for n in flat.nodes.values() if n.name.startswith(("dress_edge","dress_green"))]
        c,cs=clips(flat,center,road_paint)
        e,es=clips(flat,edges,edge_paint)
        return c|e,{"paint":cs|es}

    def mountain(flat):
        marks=[n for n in flat.nodes.values() if n.name.startswith(("mt_marks_diamond","mt_marks_n40_orange"))]
        remove, report = prune_faces(flat,marks,layout.ribbon(6.,152.,-3.1,3.1),scope)
        poles=[n for n in flat.nodes.values() if n.name.startswith(("mt_poles_","mt_wires_"))]
        pole_edits,pole_stats=prune_faces(flat,poles,layout.ribbon(.1,234.,-13.,12.),scope)
        litter=[n for n in flat.nodes.values() if n.name.startswith("mt_leaves_")]
        clean,clean_stats=prune_faces(flat,litter,layout.ribbon(.02,234.9,-3.56,3.56),scope)
        return remove|pole_edits|clean,{"markings":report,"utility":pole_stats,"road_litter":clean_stats}

    def light_trees(flat):
        edits, report = roots_inside(flat,tree_remove.intersection(vegetation_scope))
        for name,payload in list(edits.items()):
            node=flat.nodes[name]
            _,f,in_scope=faces_in(flat,node,scope,strict=False)
            # Keep all original indices even when a boundary tree has a
            # branch outside the site and its trunk is inside it.
            original_count_at = node.indices_at-node.start
            if not in_scope.all():
                suffix=node.end-node.indices_at-node.index_count*2
                changed=np.frombuffer(payload[original_count_at:-suffix],"<u2").reshape(-1,3) if payload else np.empty((0,3),dtype="<u2")
                key=lambda face: (face[:,0].astype(np.uint64)<<32) | (face[:,1].astype(np.uint64)<<16) | face[:,2]
                retained=(~in_scope)|np.isin(key(f),key(changed))
                edits[name]=kn5_patch.indices_payload(flat,node,f[retained])
                report["vegetation"][name]={"removed_triangles":int((~retained).sum()),"retained_triangles":int(retained.sum())}
        return edits,report

    visual_names={"visual_LINES_track_pave_025","visual_LINES_track_pave_026"}
    for file,fn in ((MAIN,main),(DRESS,dress),(MOUNTAIN,mountain),
                    (VISUAL,lambda f:(exact(f,visual_names,scope),{"exact_removals":sorted(visual_names)})),
                    (TREES,light_trees)):
        patch_report[file]=patch(formal/file,trial/file,fn)
    return patch_report,tree_remove


def filter_csp(formal, trial, polygon):
    changed = {}
    for src in sorted((formal/"extension/trees").glob("forest_*.txt")):
        lines,idx,names,vals = read_tile(src,TILE_PATTERN)
        if not len(idx):
            continue
        select=shapely.covers(polygon,shapely.points(vals[:,[0,2]]*[1,-1]))
        if not select.any():
            continue
        remove=set(idx[select].tolist())
        raw=b"".join(line for i,line in enumerate(lines) if i not in remove)
        dst=trial/src.relative_to(formal)
        dst.write_bytes(raw)
        if dst.read_bytes()!=raw:
            raise ValueError(f"木の一覧を読み戻せません: {src.name}")
        changed[str(dst.relative_to(trial))]=int(select.sum())
    return changed


def assemble_overlay(work, formal, layout, ground):
    surface=list(ground.ground_meshes())
    ground.install(surface)
    contacts=[]
    groups = {
        "terrain_yard_water":surface,
        "road_markings":list(markings(layout,ground)),
        "retaining_and_bridge":list(retaining(layout,ground,contacts)),
        "supports_and_lot_fittings":list(street_objects(layout,ground,contacts)),
        "vegetation":list(vegetation(layout,ground,contacts)),
    }
    meshes=[mesh for group in groups.values() for mesh in group]
    stats={}
    for group,parts in groups.items():
        stats[group]={"nodes":len(parts),"source_triangles":sum(len(kn5._triangles(f)) for _,_,f,_,_,_ in parts)}
    with TemporaryDirectory(dir=work) as temp:
        m=Manifest(Path(temp))
        materials(m,formal)
        for name,v,f,uv,material,visible in meshes:
            if not np.isfinite(v).all() or not np.isfinite(uv).all():
                raise ValueError(f"{name}: 頂点または質感の座標が未定義です")
            if not shapely.covers(layout.scope.buffer(.001),shapely.points(v[:,:2])).all():
                raise ValueError(f"{name}: 頂点が変更範囲から出ています")
            m.add_mesh(GROUP,name,v,f,uv,material,visible,
                       cast_shadows=not name.startswith(("LINES_","m02_water","m02_wires_")))
        out=work/"yabitsu"/MODEL
        kn5.write_from_manifest(m.save(),GROUP,out)
    return contacts, stats


def dummy_report(formal, trial, layouts):
    report = {}
    for ini in layouts:
        layout=ini.stem.removeprefix("models_")
        file=f"{layout}_objects.kn5"
        with kn5_patch.open_flat(trial/file) as flat:
            nodes={name:flat.raw(n).hex() for name,n in flat.nodes.items() if name.startswith(
                ("AC_START","AC_PIT","AC_TIME","AC_OPEN"))}
        if not nodes or (formal/file).read_bytes()!=(trial/file).read_bytes():
            raise ValueError(f"スタート・ピット・計測のダミーが変化しました: {layout}")
        paths=[f"{layout}/ai/fast_lane.ai",f"{layout}/data/cameras.ini"]
        for name in paths:
            if (trial/name).read_bytes()!=(formal/name).read_bytes():
                raise ValueError(f"走行ラインまたはカメラが変化しました: {name}")
        report[layout]={"start":sum(n.startswith("AC_START") for n in nodes),
                        "pits":sum(n.startswith("AC_PIT") for n in nodes),
                        "timing":sum(n.startswith(("AC_TIME","AC_OPEN")) for n in nodes),
                        "fast_lane_and_cameras_same_bytes":True}
    return report


def parking(layout, ground):
    points=layout.pits
    pit_z=ground.finished(points[:,:2])
    offsets=abs(pit_z-points[:,2])
    if not np.isfinite(pit_z).all() or offsets.max()>.05:
        raise ValueError(f"新しい折り返し場とピットの高さ差: {offsets}")
    pit_bearing=38.4
    bearing=float(layout.spec["bus_heading_deg"])

    def rectangle(xy,length,width,heading):
        rad=np.radians(heading)
        forward=np.array([np.sin(rad),np.cos(rad)])
        right=np.array([forward[1],-forward[0]])
        return Polygon([xy+a*length/2*forward+b*width/2*right for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]])

    pit_shapes=[rectangle(xy,5.1,2.38,pit_bearing) for xy in points[:,:2]]
    pit_union=shapely.union_all(pit_shapes)
    bus=layout.features["bus_candidate"][0]
    shape=rectangle(bus,10.6,3.0,bearing)
    if not ground.yard.buffer(.02).covers(shape) or pit_union.distance(shape) < .45:
        raise ValueError(f"バスの余地が不足: ピット間隔{pit_union.distance(shape):.2f}, 域外{shape.difference(ground.yard).area:.2f} m2")
    cones=[Point(*layout.features[n][0]).buffer(.27) for n in layout.spec["cones"]]
    if any(pit_union.intersects(c) for c in cones):
        raise ValueError("三角コーンがピットの幅に入っています")
    return {"pit_height_errors_m":offsets.tolist(),"pit_positions_m":points.tolist(),
            "bus_latlon":list(map(float,geo.from_local(*bus))),"bus_course_xy_m":bus.tolist(),
            "bus_heading_deg":bearing,"bus_pad_z_m":float(ground.finished(bus[None])[0]),
            "bus_footprint_m":[10.6,3.0],"pit_clearance_m":pit_union.distance(shape),
            "carriageway_clearance_m":ground.asphalt.distance(shape)}


def surface_checks(track, layout, ground, contacts):
    with kn5_patch.open_flat(track/MODEL) as flat:
        by_name={}
        faces=0
        for n in flat.nodes.values():
            v,f=n.mesh(flat.data)
            by_name[n.name]=kn5_patch.world_vertices(v)[f]
            faces+=len(f)
    persisted=Height(np.concatenate([v for n,v in by_name.items() if n.startswith(("1GRASS_","1ROAD_m02_yard"))]))
    worst=0.
    for row in contacts:
        xy=np.array(row["position"])[None,:]
        changed=persisted(xy)
        if not np.isfinite(changed[0]):
            changed=ground.original(xy)
        actual=np.fmax(changed,ground.verge(xy))[0]
        row["readback_ground_m"]=float(actual)
        row["foot_error_m"]=float(row["base"]-actual)
        worst=max(worst,abs(row["foot_error_m"])) if "ground_max" not in row else max(worst,row["ground_clearance_m"])
    if not np.isfinite([r["foot_error_m"] for r in contacts]).all() or worst>.050:
        raise ValueError(f"足元の誤差が 0.05 m を超えました: {worst:.3f}")

    cross=np.arange(104,117.01,.5)
    center=layout.at(cross)
    before,after,road=ground.original(center),persisted(center),ground.road_z(center)
    profiles=[]
    for station in [-62,-50,-42,-28,-10,3,16,25,38,47,55,65,80,92,104,111,118,135,151,169,189,212,228]:
        offs=np.array([-15,-10,-7,-5.4,-4.32,4.32,5.4,7,10,15])
        q=layout.at(np.full(len(offs),station),offs)
        a,b,c=ground.original(q),persisted(q),ground.dem(q)
        b=np.where(np.isfinite(b),b,a)
        profiles.extend({"s2_m":station,"offset_m":float(o),"latitude":float(ll[0]),"longitude":float(ll[1]),
                         "gsi_m":float(d) if np.isfinite(d) else None,
                         "old_m":float(x) if np.isfinite(x) else None,"trial_m":float(y) if np.isfinite(y) else None}
                        for o,ll,d,x,y in zip(offs,np.c_[geo.from_local(*q.T)],c,a,b,strict=True))
    y_tri=Height(np.concatenate([v for n,v in by_name.items() if n.startswith("1ROAD_m02_yard")]))
    stations=np.linspace(66.4,102.6,183)
    field=ground.gutters(layout.at(stations,4.086))
    new=y_tri(layout.at(stations,4.113))
    keep=np.isfinite(field)&np.isfinite(new)
    seam=np.abs(field[keep]-new[keep])
    if not len(seam) or seam.max()>.05:
        raise ValueError(f"折り返し場入口の継ぎ目が不連続です: {seam.max() if len(seam) else '面がない'}")

    boundary=ground.terrain_cut.boundary
    seams=np.concatenate([shapely.get_coordinates(shapely.line_interpolate_point(
        line,np.linspace(0,line.length,max(2,int(line.length/.40))))) for line in shapely.get_parts(boundary)
        if line.length>1.])
    sample=shapely.points(seams)
    stable=(shapely.distance(sample,ground.built_area.boundary)<.02
            ) & (shapely.distance(sample,ground.pavement)>.15) & (shapely.distance(sample,ground.yard)>.22)
    old=ground.original(seams[stable])
    new=persisted(seams[stable])
    has_both=np.isfinite(old)&np.isfinite(new)
    terrain_seams=abs(old[has_both]-new[has_both])
    if not len(terrain_seams) or terrain_seams.max()>.05:
        raise ValueError(f"地形外縁の段差が 0.05 m を超えました: {terrain_seams.max() if len(terrain_seams) else '面がない'}")
    lane_polys={}
    average={}
    for digit in "40":
        tris=np.concatenate([v for n,v in by_name.items() if n.startswith(f"LINES_m02_digit_{digit}_")])
        lane_polys[digit]=footprints(tris)
        average[digit]=np.array(lane_polys[digit].centroid.coords[0])
    n=layout.road.frame(layout.coordinates(layout.features["num_40"])[0]+layout.s0)[1][0]
    if (average["0"]-average["4"])@n < .60:
        raise ValueError("下りの運転席から 40 の順序になっていません")
    return {"faces_including_backfaces":faces,"max_contact_gap_m":worst,"contact_samples":len(contacts),
            "minimum_pole_road_clearance_m":min(r["road_clearance_m"] for r in contacts if r["kind"] not in {"cone","rail","wall","grass","tree"}),
            "yard_join_samples":int(keep.sum()),"yard_join_max_step_m":float(seam.max()),
            "terrain_join_samples":len(terrain_seams),"terrain_join_max_step_m":float(terrain_seams.max()),
            "bridge_cross_sections":[{"s2_m":float(s),"old_ground_m":float(o),"new_ground_m":float(z),
                                      "road_m":float(h)} for s,o,z,h in zip(cross,before,after,road,strict=True)
                                     if np.isfinite([o,z,h]).all()],
            "digit_order_downhill":"40","digit_centers_local_m":{k:v.tolist() for k,v in average.items()}},profiles


def assemble(stage, formal, baseline):
    trial=stage/"yabitsu"
    clone_tree(formal,trial)
    layout=Layout()
    ground=Ground(layout,formal)
    contacts, counts=assemble_overlay(stage,formal,layout,ground)
    placement=parking(layout,ground)
    numeric,profiles=surface_checks(trial,layout,ground,contacts)
    patches,tree_cut=patch_models(formal,trial,layout,ground)
    csp=filter_csp(formal,trial,tree_cut)
    layouts=sorted(trial.glob("models_*.ini"))
    if len(layouts)!=12:
        raise ValueError(f"12レイアウトを期待しましたが {len(layouts)} 件です")
    for ini in layouts:
        ini.write_bytes(register(ini.read_bytes()))
    driving=dummy_report(formal,trial,layouts)
    before=baseline
    after=checksums(trial)
    allowed={MAIN,DRESS,TREES,MOUNTAIN,VISUAL,MODEL,*csp,*[p.name for p in layouts]}
    changed=sorted(k for k,v in after.items() if before.get(k)!=v)
    if set(changed)-allowed or set(before)-set(after) or checksums(formal)!=before:
        raise ValueError("正式版または試験版の対象外ファイルが変化しました")
    transfer=[{"path":n,"before_sha256":before.get(n),"after_sha256":after[n],"bytes":(trial/n).stat().st_size}
              for n in changed]
    write_json(stage/"transfer_m02.json",{"relative_to":"yabitsu/","files":transfer})
    write_json(stage/"verification_m02.json",{"formal_files_unchanged":len(baseline),
                       "unchanged_trial_files":len(after)-len(changed),"all_trial_sha256":after,
                       "patched_models":patches,"removed_csp_trees_and_shrubs":csp,"driving":driving,
                       "parking":placement,"surface":numeric,"mesh_counts":counts,
                       "yard_area_m2":ground.yard.area,"terrain_cut_m2":ground.terrain_cut.area})
    for path,rows in (("m02_contact.csv", contacts),("m02_ground_profiles.csv",profiles)):
        with (stage/path).open("w",encoding="utf-8",newline="") as f:
            keys=list(dict.fromkeys(key for row in rows for key in row))
            writer=csv.DictWriter(f,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    return after


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal",type=Path,default=FORMAL)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--verify-rebuild",action="store_true")
    args=parser.parse_args()
    stage=args.output or Path(mkdtemp(prefix="build_m02.",dir=WORK))
    if stage.resolve().is_relative_to(args.formal.resolve()):
        raise ValueError("正式版の内側は出力先にできません")
    stage.mkdir(parents=True,exist_ok=True)
    if any(stage.iterdir()):
        raise ValueError("空の試験用出力ディレクトリを指定してください")
    baseline=checksums(args.formal)
    print(stage,flush=True)
    a=assemble(stage,args.formal,baseline)
    if args.verify_rebuild:
        with TemporaryDirectory(prefix="m02_rebuild.",dir=WORK) as temp:
            other=Path(temp)
            b=assemble(other,args.formal,baseline)
            audit=["transfer_m02.json","verification_m02.json","m02_contact.csv","m02_ground_profiles.csv"]
            mismatches=[p for p in audit if (stage/p).read_bytes()!=(other/p).read_bytes()]
            if a!=b or mismatches:
                raise ValueError(f"再生成で差が出ました: {mismatches}")
        write_json(stage/"rebuild_m02.json",{"track_files_matching":len(a),"reports_matching":audit,
                                             "formal_files_matching":len(baseline)})
    print(f"試験版 {len(a)} ファイルを照合しました",flush=True)


if __name__=="__main__":
    main()
