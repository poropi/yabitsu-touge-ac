"""最終 KN5 から M11 の接地・路面・面数を調べ、正式版との差分を記録する。"""
import argparse
import csv
from collections import defaultdict

import numpy as np
import shapely

from scripts import minoge_m09_audit as audit9
from scripts.minoge_m10_audit import scene_count
from yabitsu import kn5_patch
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import Layout, WORK
from yabitsu.minoge_m02_stage import MODEL
from yabitsu.minoge_m04_placement import pit_shapes
from yabitsu.minoge_m06_audit import surface_stats
from yabitsu.minoge_m11_stage import BASE, STAGE

SURFACES = ("1GRASS_m10_", "1ROAD_m10_", "1GRASS_m11_", "1ROAD_m11_", "1WALL_m11_south_parking_")


def added_contacts(stage):
    contacts = audit9.additional_contacts(WORK / "build_m09.final")
    for path in (BASE / "m10_build.json", stage / "m11_build.json"):
        for section in audit9.read_json(path).values():
            for key in section.get("removed_contact_ids", []):
                del contacts[key]
            contacts.update({row["id"]: row for row in section.get("contacts", [])})
    return contacts


def overlapping_surfaces(track, surfaces):
    pavement = shapely.union_all(shapely.polygons(np.concatenate([surfaces["road"], surfaces["gutter"]])[:, :, :2]))
    inner = pavement.buffer(-.001)
    overlaps = {}
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if not name.startswith(("1ROAD_m11_", "1GRASS_m11_")):
                continue
            vertices, faces = node.mesh(flat.data)
            polygons = shapely.polygons(kn5_patch.world_vertices(vertices)[faces, :2])
            near = polygons[shapely.intersects(polygons, inner)]
            if len(near):
                area = float(shapely.area(shapely.intersection(near, inner)).sum())
                if area > 1.e-6:
                    overlaps[name] = area
    return overlaps


def audit(stage):
    layout = Layout()
    track = stage / "yabitsu"
    surfaces, terrain, court, extras, protected, seats = audit9.surfaces_and_protection(
        track, layout, base=BASE, extra_prefixes=SURFACES)
    overlap = overlapping_surfaces(track, surfaces)
    rows, approved, stairs = audit9.measure_contacts(stage, layout, terrain, surfaces, version="m11",
                                                   additional=added_contacts(stage))
    poster_row, poster, sleeve = audit9.measure_wall_poster(stage, version="m11")
    rows.append(poster_row)
    joints = audit9.measure_step_risers(stage, terrain, sleeve)
    yard = Height(court)
    pits = [float(np.ptp(yard(np.array(p.exterior.coords)[:-1]))) for p in pit_shapes(layout)]
    stats = surface_stats(court)
    files, transfer = audit9.verify_files(stage, previous="m10")
    failures = [r for r in rows if r["判定"] == "未達"]
    buried = [r for r in rows if r["判定"] == "実物でも埋設"]
    checks = {"contact": not failures, "new_ground_outside_carriageway_and_gutter": not overlap,
              "poster_attachment": poster["passed"], "gate_steps": joints["passed"],
              "no_gap_foundations": not seats, "yard": stats["maximum_difference_0p5m"] <= .08,
              "pit": all(0 <= span <= .35 for span in pits),
              "road_gutter_line_nodes": all(not p["changed"] for p in protected.values()),
              "ai_and_spawn_files": all(files["ai_spawn_match_m10"].values())}
    counts = {tag: scene_count(path/"yabitsu", layout) for tag, path in (("m10",BASE),("m11",stage))}
    counts["difference"] = counts["m11"] - counts["m10"]
    result = dict(protected_files=files, base_road_gutter_lane_spawn_nodes=protected,
                  foundation_nodes=seats, new_ground_overlap_m2=overlap, yard=stats, pit_corner_spans_m=pits,
                  stair_treads=stairs, approved_count=approved, total_contacts=len(rows),
                  pass_count=len(rows)-len(failures)-len(buried), failures=failures, intentional_buried=buried,
                  floor_nodes_added=extras, wall_mounted_poster=poster, gate_step_surface_joints=joints,
                  scope_triangles=counts, checks=checks)
    with (WORK / "m11_contact.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(WORK / "m11_surface_audit.json", result)
    write_json(WORK / "transfer_m11.json", transfer)
    print(checks, counts, "未達", [(r["id"], r["maximum_float_m"], r["maximum_embedding_m"]) for r in failures], flush=True)
    return all(checks.values())


def check_banks(stage):
    from scripts.minoge_m11_preview import inputs
    from yabitsu.minoge_m07_visibility import visibility

    # 三角形の重心だけだと、同じ場所で急斜面の標高が変わった場合を取り落とす。
    def signatures(tris):
        return np.ascontiguousarray(tris, dtype="<f4").reshape((-1, 9)).view("V36").ravel()

    reference = {}
    material_types = {}
    ground_materials = {"ground", "m02_ground", "m04_ground", "m07_bank_soil", "m10_west_earth"}
    for filename in audit9.read_json(stage / "protected_after.json")["changed_vs_m10"]:
        with kn5_patch.open_flat(BASE / "yabitsu" / filename) as old, kn5_patch.open_flat(stage / "yabitsu" / filename) as new:
            for name, node in new.nodes.items():
                mat = new.materials[node.material]
                if not name.startswith("1GRASS_") or mat not in ground_materials:
                    continue
                prior = old.nodes.get(name)
                if prior and old.raw(prior) == new.raw(node):
                    continue
                material_types[name] = mat
                sig = np.empty(0, dtype="V36")
                if prior and old.materials[prior.material] == mat:
                    v, f = prior.mesh(old.data)
                    sig = signatures(kn5_patch.world_vertices(v)[f])
                reference[filename, name] = sig

    spec = inputs()
    folder = stage / "inspection"
    folder.mkdir(exist_ok=True)
    output = folder / "steep_ground_rays.json"
    visibility(stage, output, eye_positions=[j["position"] for j in spec["driver_jobs"] + spec["side_jobs"]],
               ground_filter=lambda name, mat: name in material_types,
               triangle_filter=lambda file, name, tri: ~np.isin(signatures(tri), reference[file, name]))
    rays = audit9.read_json(output)
    areas = defaultdict(float)
    for node, *_, area in rays["visible"]:
        areas[node] += area
    bare_grass = sum(area for name, area in areas.items() if material_types[name] in {"ground","m02_ground","m04_ground"})
    summary = {"method": "M10 に対し頂点または材質が変わった草・土の面のうち勾配 1:2 超を辺長 1 m 以下に細分。63のカメラ位置から透過材を考慮して調査。面積は水平投影の推定値。",
               "eye_count": len(rays["eye_xyz_m"]), "changed_nodes": material_types,
               "samples": rays["grass_samples"], "sampled_area_m2": rays["sampled_plan_area_m2"],
               "visible_by_node_m2": dict(areas), "visible_grass_area_m2": bare_grass}
    write_json(folder / "steep_ground_summary.json", summary)
    print(summary, flush=True)
    return bare_grass < .000001


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ground", "banks"), default="ground", nargs="?")
    args = parser.parse_args()
    ok = check_banks(STAGE) if args.action == "banks" else audit(STAGE)
    raise SystemExit(0 if ok else 1)
