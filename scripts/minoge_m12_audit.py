"""M12の試験版を読み戻し、M11と同じ面・支持点・保護条件を検査する。"""
import csv

import numpy as np

from scripts import minoge_m09_audit as audit9
from scripts.minoge_m10_audit import scene_count
from scripts.minoge_m11_audit import SURFACES, added_contacts
from yabitsu import kn5_patch
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import Layout, WORK
from yabitsu.minoge_m02_stage import MODEL
from yabitsu.minoge_m04_placement import pit_shapes
from yabitsu.minoge_m06_audit import surface_stats
from yabitsu.minoge_m12_stage import BASE, STAGE


def audit():
    layout = Layout()
    track = STAGE / "yabitsu"
    surfaces, terrain, court, _, protected, seats = audit9.surfaces_and_protection(
        track, layout, base=BASE, extra_prefixes=SURFACES)
    changes = audit9.read_json(STAGE / "m12_build.json")
    records = added_contacts(BASE)
    for part in changes.values():
        for name in part.get("removed_contact_ids", []):
            del records[name]
        for row in part.get("contacts", []):
            records[row["id"]] = row
    rows, approved, _ = audit9.measure_contacts(STAGE, layout, terrain, surfaces, version="m12", additional=records)
    poster, _, _ = audit9.measure_wall_poster(STAGE, version="m12")
    rows.append(poster)
    floor = Height(court)
    spans = [float(np.ptp(floor(np.array(p.exterior.coords)[:-1]))) for p in pit_shapes(layout)]
    yard = surface_stats(court)
    files, transfer = audit9.verify_files(STAGE, previous="m11")
    failed = [r for r in rows if r["判定"] == "未達"]
    buried = [r for r in rows if r["判定"] == "実物でも埋設"]
    stats = {tag: scene_count(stage / "yabitsu", layout) for tag, stage in (("m11",BASE), ("m12",STAGE))}
    stats["difference"] = stats["m12"] - stats["m11"]
    with kn5_patch.open_flat(BASE / "yabitsu" / MODEL) as old, kn5_patch.open_flat(track / MODEL) as new:
        nodes = sorted(n for n in old.nodes.keys() | new.nodes.keys()
                       if n not in old.nodes or n not in new.nodes or old.raw(old.nodes[n]) != new.raw(new.nodes[n]))
    checks = dict(contact=not failed, no_gap_foundations=not seats, yard=yard["maximum_difference_0p5m"] <= .08,
                  pit=max(spans) <= .35, road_gutter_line_nodes=all(not v["changed"] for v in protected.values()),
                  ai_spawn_files=all(files["ai_spawn_match_m11"].values()))
    result = dict(checks=checks, scope_triangles=stats, changed_model_nodes=nodes, protected_files=files,
                  base_road_gutter_lane_spawn_nodes=protected, yard=yard, pit_corner_spans_m=spans,
                  foundation_nodes=seats, approved_count=approved, total_contacts=len(rows),
                  total_support_points=sum(r["support_points"] for r in rows), failures=failed, intentional_buried=buried)
    write_json(WORK / "m12_surface_audit.json", result)
    write_json(WORK / "transfer_m12.json", transfer)
    with (WORK / "m12_contact.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(checks, stats, [(r["id"], r["maximum_float_m"], r["maximum_embedding_m"]) for r in failed], flush=True)
    return all(checks.values())


if __name__ == "__main__":
    raise SystemExit(0 if audit() else 1)
