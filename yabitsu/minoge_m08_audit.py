"""保存したM08の地面で、承認物・追加物・広場・発進枠・道路を測り直す。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import kn5_patch
from .kominoge_stage import write_json
from .kominoge_t04_placement import Height
from .minoge_m02_ground import MAIN, WORK, Layout, ROAD, GUTTER
from .minoge_m02_stage import MODEL
from .minoge_m04_placement import pit_shapes
from .minoge_m06_audit import read_surfaces, contact_audit, surface_stats
from .minoge_m08_stage import BASE


def audit(stage):
    track=stage/"yabitsu"
    layout=Layout()
    surfaces,_=read_surfaces(track,layout)
    extra={}
    seats=[]
    with kn5_patch.open_flat(track/MODEL) as flat:
        for n in flat.nodes.values():
            if "_seat_" in n.name:
                seats.append(n.name)
            if n.name.startswith(("1GRASS_m07_","1GRASS_m08_","1ROAD_m07_","1ROAD_m08_")):
                v,f=n.mesh(flat.data)
                extra[n.name]=kn5_patch.world_vertices(v)[f]
    terrain=np.concatenate([*surfaces.values(),*extra.values()])
    floor=Height(terrain)
    bridge=Height(np.concatenate([surfaces["road"],surfaces["gutter"]]))
    rows,_,stairs=contact_audit(stage,floor,bridge,layout,terrain,surfaces["gutter"],
        report_path=stage/"m08_placement.json",support_file=stage/"m08_support_points.npz")
    result=json.loads((stage/"m08_build.json").read_text())
    known={"east_terrace":"少年像の石垣の裏込め","dainichi_steps":"石段の底面"}
    for row in rows:
        row.update(type="承認部品",exception=known.get(row["id"],""))
    approved=len(rows)
    for section,changes in result.items():
        for add in changes["contacts"]:
            xyz=np.asarray(add["xyz"],dtype="<f4").astype(float)
            ground=floor(xyz[:,:2])
            d=xyz[:,2]-ground
            finite=d[np.isfinite(d)]
            rows.append(dict(id=add["id"],name=add["id"],type="追加物",contact_reference="地表",
                support_points=len(xyz),maximum_float_m=max(0.,float(finite.max())) if len(finite) else None,
                maximum_embedding_m=max(0.,float(-finite.min())) if len(finite) else None,
                missing_floor=len(xyz)-len(finite),exception=add.get("buried_reason","")))
    for row in rows:
        fail=(row["missing_floor"] or row["maximum_float_m"] is None or row["maximum_float_m"]>.05
              or row.get("house_uncovered_floor_area_m2",0)>.001 or row.get("source_to_kn5_max_vertex_error_m",0)>.001)
        buried=row["maximum_embedding_m"] is not None and row["maximum_embedding_m"]>.10
        row["判定"]="未達" if fail or (buried and not row["exception"]) else "実物でも埋設" if buried else "基準内"
    if len(rows)!=len({r["id"] for r in rows}):
        raise ValueError("接地検査の物体IDが重複しています")
    with (WORK/"m08_contact.csv").open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    road={}
    collision={}
    for file in (MAIN,MODEL):
        with kn5_patch.open_flat(BASE/"yabitsu"/file) as old,kn5_patch.open_flat(track/file) as new:
            names=[n for n in old.nodes if ROAD.fullmatch(n) or GUTTER.fullmatch(n) or n.startswith("AC_")]
            unchanged=[n for n in names if n in new.nodes and new.raw(new.nodes[n])==old.raw(old.nodes[n])]
            road[file]=dict(nodes=len(names),changed=sorted(set(names)-set(unchanged)))
            if file==MAIN:
                for n in ("1WALL_track_parapet_102","1WALL_track_parapet_103","1WALL_s1_retaining_104"):
                    av,af=old.nodes[n].mesh(old.data)
                    bv,bf=new.nodes[n].mesh(new.data)
                    collision[n]=dict(vertices_equal=np.array_equal(av,bv),indices_equal=np.array_equal(af,bf),
                                      hidden_in_m08=not bool(new.data[new.nodes[n].end-1]))
    court=surfaces["yard"]
    yard=Height(court)
    pits=[float(np.ptp(yard(np.array(p.exterior.coords)[:-1]))) for p in pit_shapes(layout)]
    diff=json.loads((stage/"protected_after.json").read_text())
    stats=dict(protected_files=diff,base_road_gutter_spawn_nodes=road,original_north_wall_collision=collision,foundation_nodes=seats,
               yard=surface_stats(court),pit_corner_spans_m=pits,stair_treads=stairs,
               approved_count=approved,added_count=len(rows)-approved,pass_count=sum(r["判定"]=="基準内" for r in rows),
               failures=[r for r in rows if r["判定"]=="未達"],intentional_buried=[r for r in rows if r["判定"]=="実物でも埋設"],
               floor_nodes_added=list(extra))
    write_json(WORK/"m08_surface_audit.json",stats)
    print("承認・追加・未達",approved,len(rows)-approved,len(stats["failures"]),flush=True)
    for r in stats["failures"]:
        print(r["id"],r["maximum_float_m"],r["maximum_embedding_m"],r["missing_floor"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",type=Path)
    audit(parser.parse_args().stage.resolve())
