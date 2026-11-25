"""M10の完成KN5から接地と舗装を測り、保護対象と作り込み範囲の面数を比較する。"""
import csv

import numpy as np
import shapely

from yabitsu import geo, kn5_patch

from scripts import minoge_m09_audit as previous
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import Ground, Layout, WORK
from yabitsu.minoge_m02_stage import MODEL
from yabitsu.minoge_m04_placement import pit_shapes
from yabitsu.minoge_m04_stage import scope_triangle_count
from yabitsu.minoge_m06_audit import surface_stats
from yabitsu.minoge_m10_stage import BASE, STAGE
from yabitsu.s1_roadside import model_files


def scene_count(track, layout):
    models = sorted({name for ini in track.glob("models_*.ini") for name in model_files(ini.read_bytes())})
    return scope_triangle_count(track, models, layout.scope)


def new_surface_overlap(track, surfaces):
    road = shapely.union_all(shapely.polygons(np.concatenate([surfaces["road"], surfaces["gutter"]])[:, :, :2]))
    # A shared edge can differ by one float32 rounding unit in the saved KN5.
    interior = road.buffer(-.001)
    by_node = {}
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if not name.startswith(("1ROAD_m10_", "1GRASS_m10_")):
                continue
            v, f = node.mesh(flat.data)
            xy = kn5_patch.world_vertices(v)[f, :2]
            shapes = shapely.polygons(xy)
            inside = shapes[shapely.intersects(shapes, interior)]
            if len(inside):
                area = float(shapely.area(shapely.intersection(inside, interior)).sum())
                if area > 1.e-6:
                    by_node[name] = area
    return by_node


def western_profiles(layout, terrain, stage):
    dem1a, _ = Ground._dem_samplers()
    _, old_terrain, *_ = previous.surfaces_and_protection(BASE / "yabitsu", layout, base=BASE)
    old_floor = Height(old_terrain)
    floor = Height(terrain)
    lateral = [0., 3.65, 4.3, 5.5, 8., 11., 15., 20.]
    samples = []
    for station in range(-70, 32, 5):
        xy = layout.at([station]*len(lateral), lateral)
        dem = dem1a.sample(*geo.from_local(*xy.T))
        samples.append({"station_s2": station, "setback_m": lateral, "dem_m": dem.tolist(),
                        "m09_m": old_floor(xy).tolist(), "m10_m": floor(xy).tolist()})
    (stage / "inspection").mkdir(exist_ok=True)
    write_json(stage / "inspection/west_profiles.json", {
        "coordinate": "S2始点からの道路距離、道路中心線から上り方向の左への距離。値は絶対標高m。",
        "samples": samples})


def audit(stage):
    layout = Layout()
    surfaces, terrain, court, extras, protected, seats = previous.surfaces_and_protection(
        stage / "yabitsu", layout, base=BASE, extra_prefixes=("1GRASS_m10_", "1ROAD_m10_"))
    western_profiles(layout, terrain, stage)
    overlap = new_surface_overlap(stage/"yabitsu", surfaces)
    records = previous.additional_contacts(BASE)
    changes = previous.read_json(stage / "m10_build.json")
    for part in changes.values():
        for key in part.get("removed_contact_ids", []):
            del records[key]
        for item in part.get("contacts", []):
            records[item["id"]] = item
    rows, approved, stairs = previous.measure_contacts(stage, layout, terrain, surfaces, version="m10", additional=records)
    poster_row, poster, sleeve = previous.measure_wall_poster(stage, version="m10")
    rows.append(poster_row)
    joints = previous.measure_step_risers(stage, terrain, sleeve)
    yard = Height(court)
    pits = [float(np.ptp(yard(np.array(p.exterior.coords)[:-1]))) for p in pit_shapes(layout)]
    stats = surface_stats(court)
    files, transfer = previous.verify_files(stage, previous="m09")
    failed = [r for r in rows if r["判定"] == "未達"]
    buried = [r for r in rows if r["判定"] == "実物でも埋設"]
    checks = {"contact": not failed, "new_ground_outside_carriageway_and_gutter": not overlap, "poster_attachment": poster["passed"], "gate_steps": joints["passed"],
              "no_gap_foundations": not seats, "yard": stats["maximum_difference_0p5m"] <= .08,
              "pit": all(0 <= span <= .35 for span in pits),
              "road_gutter_line_nodes": all(not p["changed"] for p in protected.values()),
              "ai_and_spawn_files": all(files["ai_spawn_match_m09"].values())}
    counts = {tag: scene_count(path/"yabitsu", layout) for tag, path in (("m09",BASE),("m10",stage))}
    counts["difference"] = counts["m10"] - counts["m09"]
    result = dict(protected_files=files, base_road_gutter_lane_spawn_nodes=protected,
                  foundation_nodes=seats, new_ground_overlap_m2=overlap, yard=stats, pit_corner_spans_m=pits, stair_treads=stairs,
                  approved_count=approved, total_contacts=len(rows), pass_count=len(rows)-len(failed)-len(buried),
                  failures=failed, intentional_buried=buried, floor_nodes_added=extras,
                  wall_mounted_poster=poster, gate_step_surface_joints=joints, scope_triangles=counts, checks=checks)
    with (WORK / "m10_contact.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(WORK / "m10_surface_audit.json", result)
    write_json(WORK / "transfer_m10.json", transfer)
    print(checks, counts, "未達", [(r["id"],r["maximum_float_m"],r["maximum_embedding_m"]) for r in failed], flush=True)
    return all(checks.values())


if __name__ == "__main__":
    raise SystemExit(0 if audit(STAGE) else 1)
