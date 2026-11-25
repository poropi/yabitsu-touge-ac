"""M07の保存KN5から接地、舗装、護岸、道路の保護対象を読み直す。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import shapely

from . import kn5_patch
from .kominoge_stage import write_json
from .kominoge_t04_placement import Height
from .minoge_m02_ground import GUTTER, MAIN, ROAD, WORK, Layout
from .minoge_m02_stage import MODEL
from .minoge_m04_placement import pit_shapes
from .minoge_m06_audit import contact_audit, read_surfaces, surface_stats
from .minoge_m06_wall_audit import wall_probes
from .minoge_m07_stage import BASE


def audit(stage):
    track, layout = stage/"yabitsu", Layout()
    surfaces, _ = read_surfaces(track,layout)
    nodes = {}
    with kn5_patch.open_flat(track/MODEL) as flat:
        for n in flat.nodes.values():
            if n.name.startswith("1ROAD_m07_") or n.name.startswith("1GRASS_m07_"):
                v,f = n.mesh(flat.data)
                nodes[n.name] = kn5_patch.world_vertices(v)[f]
        seats = [n for n in flat.nodes if "_seat_" in n]
    terrain = np.concatenate([*surfaces.values(),*nodes.values()])
    floor = Height(terrain)
    bridge = Height(np.concatenate([surfaces["road"],surfaces["gutter"]]))
    rows,_,stairs = contact_audit(stage,floor,bridge,layout,terrain,surfaces["gutter"],
                                report_path=stage/"m07_placement.json",support_file=stage/"m07_support_points.npz")
    for r in rows:
        fail = (r["missing_floor"] or r["house_uncovered_floor_area_m2"]>.001 or
                r["maximum_float_m"]>.05 or r["maximum_embedding_m"]>.10)
        intentional = r["id"] in {"east_terrace","dainichi_steps"} and not r["missing_floor"] and r["maximum_float_m"]<=.05
        r["判定"] = ("設計上の埋設" if intentional else "未達") if fail else "基準内"
    with (WORK/"m07_contact.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    protected = {}
    for file in (MAIN,MODEL):
        with kn5_patch.open_flat(BASE/"yabitsu"/file) as a,kn5_patch.open_flat(track/file) as b:
            names = [n for n in a.nodes if n.startswith(("1ROAD_", "LINES_", "AC_","1WALL_track_parapet_"))
                     and not n.startswith("1ROAD_m06_north_parking_gravel_")]
            protected[file] = {"count":len(names),"changed":[n for n in names if n not in b.nodes or a.raw(a.nodes[n])!=b.raw(b.nodes[n])]}
    yard = Height(surfaces["yard"])
    corners = [float(np.ptp(yard(np.array(p.exterior.coords)[:-1]))) for p in pit_shapes(layout)]
    # Sample the wet channel (inner 1 m each side of its surveyed centreline).
    channel = shapely.LineString(layout.features["water_G202"])
    mid = channel.project(shapely.Point(layout.at(112.23)[0]))
    along = np.linspace(mid-31,mid+30,245)
    line = shapely.get_coordinates(shapely.line_interpolate_point(channel,along))
    tangent = np.gradient(line,axis=0)
    normal = tangent[:,[1,0]]*[-1,1]/np.linalg.norm(tangent,axis=1)[:,None]
    xy = np.concatenate([line+normal*d for d in np.arange(-1.,1.01,.25)])
    before = read_surfaces(BASE/"yabitsu",layout)[0]
    def bed(m):
        return Height(np.concatenate([m[k] for k in ("parcels","terrain")]))(xy)
    old_z,new_z = bed(before),bed(surfaces)
    valid = np.isfinite(old_z)&np.isfinite(new_z)
    rays, front = wall_probes(track)
    south,_ = wall_probes(track,south=True)
    north,_ = wall_probes(track,north=True)
    base = json.loads((BASE/"m06_surface_audit.json").read_text())
    protected_north = [r["hits_within_30m"][0]["node"] if r["hits_within_30m"] else None for r in north]
    original_north = [r["hits_within_30m"][0]["node"] if r["hits_within_30m"] else None for r in base["northern_wall_hole_rays"]]
    source = json.loads((stage/"m07_placement.json").read_text())["placement"]
    proc = json.loads((stage/"m07_build.json").read_text())
    stats = {
        "build":proc,"placement_count":len(rows),"contact_pass":sum(r["判定"]=="基準内" for r in rows),
        "contact_exceptions":[r for r in rows if r["判定"]!="基準内"],
        "rigid_mesh_max_vertex_error_m":max(r["source_to_kn5_max_vertex_error_m"] for r in rows),
        "nonbus_minimum_up_z":min(r["up_axis_z"] for r in rows if r["id"]!="kanachu_bus"),
        "bus_tilt_deg":float(np.rad2deg(np.arccos(source["kanachu_bus"]["rotation_matrix"][2][2]))),
        "yard":surface_stats(surfaces["yard"]),"pit_corner_spans_m":corners,"foundation_nodes":seats,
        "base_road_nodes":protected,"stair_treads":stairs,
        "channel_bed":{"sample_count":int(valid.sum()),"missing_changed":int(np.count_nonzero(np.isfinite(old_z)!=np.isfinite(new_z))),
                       "max_delta_vs_m06_m":float(abs(old_z[valid]-new_z[valid]).max())},
        "wall_visibility":front,"south_wall_first_hits":[r["first_surface_is_surveyed_wall"] for r in south],
        "north_nearest_matches_m06":protected_north==original_north,"north_nearest":protected_north,
    }
    write_json(WORK/"m07_surface_audit.json",stats)
    print("接地検査",stats["contact_pass"],"/",len(rows),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    audit(p.parse_args().stage.resolve())
