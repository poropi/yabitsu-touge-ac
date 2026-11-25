"""保存したM09をM08と照合し、接地・広場・道路と配布ファイルを検査する。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from yabitsu import kn5_patch
from yabitsu.kominoge_stage import checksums, write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import GUTTER, MAIN, ROAD, WORK, Layout
from yabitsu.minoge_m02_stage import MODEL
from yabitsu.minoge_m04_placement import pit_shapes
from yabitsu.minoge_m06_audit import contact_audit, read_surfaces, source_placements, surface_stats
from yabitsu.nagoki_poles import closest_points

BASE = WORK / "build_m08.final"
BURIED = {"east_terrace": "少年像の石垣の裏込め", "dainichi_steps": "石段の底面"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def surfaces_and_protection(track, layout, *, base=BASE, extra_prefixes=()):
    surfaces, _ = read_surfaces(track, layout)
    extra, yard_extra, protection, seats = {}, [], {}, []
    for filename in (MAIN, MODEL):
        with kn5_patch.open_flat(base / "yabitsu" / filename) as old, kn5_patch.open_flat(track / filename) as new:
            nodes = {n for n in old.nodes.keys() | new.nodes.keys()
                     if ROAD.fullmatch(n) or GUTTER.fullmatch(n) or n.startswith(("LINES_", "AC_"))}
            changed = sorted(n for n in nodes if n not in old.nodes or n not in new.nodes
                             or old.raw(old.nodes[n]) != new.raw(new.nodes[n]))
            protection[filename] = {"nodes": len(nodes), "changed": changed}
            for name, node in new.nodes.items():
                if "_seat_" in name:
                    seats.append(name)
                if name.startswith(("1GRASS_m07_", "1GRASS_m08_", "1GRASS_m09_",
                                    "1ROAD_m07_", "1ROAD_m08_", "1ROAD_m09_", *extra_prefixes)):
                    vertices, faces = node.mesh(new.data)
                    extra[name] = kn5_patch.world_vertices(vertices)[faces]
                    if name.startswith(("1ROAD_m09_yard", "1ROAD_m09_plaza")):
                        yard_extra.append(extra[name])
    court = np.concatenate([surfaces["yard"], *yard_extra])
    terrain = np.concatenate([*surfaces.values(), *extra.values()])
    return surfaces, terrain, court, list(extra), protection, seats


def additional_contacts(stage):
    records = {item["id"]: item for part in read_json(BASE / "m08_build.json").values()
               for item in part["contacts"]}
    for part in read_json(stage / "m09_build.json").values():
        for key in part.get("removed_contact_ids", []):
            del records[key]
        for item in part.get("contacts", []):
            records[item["id"]] = item
    return records


def measure_contacts(stage, layout, terrain, surfaces, *, version="m09", additional=None):
    floor = Height(terrain)
    bridge = Height(np.concatenate([surfaces["road"], surfaces["gutter"]]))
    rows, _, stairs = contact_audit(stage, floor, bridge, layout, terrain, surfaces["gutter"],
                                   report_path=stage / f"{version}_placement.json",
                                   support_file=stage / f"{version}_support_points.npz")
    for row in rows:
        row.update(type="承認部品", exception=BURIED.get(row["id"], ""))
    approved = len(rows)
    records = additional_contacts(stage) if additional is None else additional
    for key, item in records.items():
        xyz = np.asarray(item["xyz"], dtype="<f4").astype(float)
        deltas = xyz[:, 2] - floor(xyz[:, :2])
        finite = deltas[np.isfinite(deltas)]
        rows.append({"id": key, "name": key, "type": "追加物", "contact_reference": "地表",
                     "support_points": len(xyz), "missing_floor": len(xyz) - len(finite),
                     "maximum_float_m": max(0., float(finite.max())) if len(finite) else None,
                     "maximum_embedding_m": max(0., float(-finite.min())) if len(finite) else None,
                     "exception": item.get("buried_reason", "")})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("物体IDが重複しています")
    for row in rows:
        failed = (row["missing_floor"] or row["maximum_float_m"] is None or row["maximum_float_m"] > .05
                  or row.get("source_to_kn5_max_vertex_error_m", 0.) > .001
                  or row.get("house_uncovered_floor_area_m2", 0.) > .001
                  or row.get("house_float_over_tolerance_m2", 0.) > .001
                  or row.get("house_embed_over_tolerance_m2", 0.) > .001)
        buried = row["maximum_embedding_m"] is not None and row["maximum_embedding_m"] > .10
        row["判定"] = "未達" if failed or (buried and not row["exception"]) else "実物でも埋設" if buried else "基準内"
    return rows, approved, stairs


def measure_wall_poster(stage, *, version="m09"):
    poster = "m09_h21_gate_poster"
    sleeve = "m03_g_west_return"
    obj = source_placements(read_json(stage / f"{version}_placement.json"))[sleeve]
    cloud = obj.xyz
    tree = cKDTree(cloud)
    wall = []
    with kn5_patch.open_flat(stage / "yabitsu" / MODEL) as flat:
        vertices, faces = flat.nodes[poster].mesh(flat.data)
        poster_triangles = kn5_patch.world_vertices(vertices)[faces]
        for name, node in flat.nodes.items():
            if "m04_approved_" not in name:
                continue
            v, f = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(v)
            use = ((cloud.min(0) - .001 <= xyz) & (xyz <= cloud.max(0) + .001)).all(1)
            use[use] = tree.query(xyz[use])[0] < .0002
            wall.extend(xyz[f[use[f].all(1)]])

    wall = np.asarray(wall)
    a, b, c = wall.transpose(1, 0, 2)
    wall = wall[np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-9]
    cameras = read_json(BASE / "comparison_cameras.json")["driver_jobs"]
    driver = next(j for j in cameras if j["name"].endswith("09_b_driver"))
    a, b, c = poster_triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    rays_to_driver = np.asarray(driver["position"]) - poster_triangles.mean(axis=1)
    rays_to_driver /= np.linalg.norm(rays_to_driver, axis=1)[:, None]
    facing = float(np.min((normals * rays_to_driver).sum(1)))

    # Include edges and corners. A corner overhanging the sleeve top still
    # has a tiny normal offset from its infinite plane but a large 3-D gap.
    samples = np.unique(np.concatenate([a + (b-a)*(i/8) + (c-a)*(j/8)
                                        for i in range(9) for j in range(9-i)]), axis=0)
    gaps, offsets = [], []
    for xyz in samples:
        delta = xyz - closest_points(xyz, wall)
        dist = np.linalg.norm(delta, axis=1)
        best = np.argmin(dist)
        gaps.append(float(dist[best]))
        offsets.append(float(delta[best] @ normals[0]))
    float_m = max(gaps)
    bury_m = max(0., -min(offsets))
    ok = float_m <= .05 and bury_m <= .10 and facing > 0.
    row = {"id": poster, "name": "H21の塀の掲示", "type": "追加の壁付掲示",
           "contact_reference": "門袖の実際の三角面までの3次元距離・法線方向の食い込み",
           "support_points": len(samples), "missing_floor": 0, "maximum_float_m": float_m,
           "maximum_embedding_m": bury_m, "exception": "", "判定": "基準内" if ok else "未達"}
    details = dict(poster_node=poster, attached_to=sleeve, wall_triangles=len(wall),
                   sample_points=len(samples), nearest_surface_distance_m=[min(gaps), max(gaps)],
                   signed_offset_m=[min(offsets), max(offsets)], minimum_normal_dot_towards_driver=facing,
                   camera=driver["name"], passed=bool(ok))
    return row, details, wall


def measure_step_risers(stage, terrain, sleeve):
    name = "m09_gate_step_risers"
    with kn5_patch.open_flat(stage / "yabitsu" / MODEL) as flat:
        v, f = flat.nodes[name].mesh(flat.data)
        faces = kn5_patch.world_vertices(v)[f]
    # The face bottom and top meet the horizontal ground surfaces. The
    # diagonals inside the two triangles of each riser are not contact edges.
    endpoints = np.unique(faces.reshape(-1, 3), axis=0)
    edges = []
    for triangle in faces:
        # Each vertical triangle has two vertices directly over one another.
        # Its least steep nonvertical edge is the actual top or bottom seam.
        pairs = [(a, b) for a, b in zip(triangle, np.roll(triangle, -1, axis=0))
                 if not np.array_equal(a[:2], b[:2])]
        start, end = min(pairs, key=lambda pair: abs(pair[1][2] - pair[0][2])
                         / np.linalg.norm(pair[1][:2] - pair[0][:2]))
        edges.extend(np.linspace(start, end, 9))
    samples = np.unique(edges, axis=0)
    area = ((terrain.min(1) <= endpoints.max(0) + .5) &
            (terrain.max(1) >= endpoints.min(0) - .5)).all(1)
    near = terrain[area]
    normals = np.cross(near[:, 1] - near[:, 0], near[:, 2] - near[:, 0])
    near = near[np.linalg.norm(normals, axis=1) > 1.e-9]
    # The top step abuts the gate jamb. The horizontal treads are cut
    # around its footprint, so inside the jamb the mounting surface is the
    # actual solid sleeve. Ray parity distinguishes penetration from a gap.
    outward = np.array([.317, .577, .753])
    outward /= np.linalg.norm(outward)
    a, b, c = sleeve.transpose(1, 0, 2)
    ab, ac = b-a, c-a
    h = np.cross(outward, ac)
    det = (ab*h).sum(1)
    valid = abs(det) > 1.e-10
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
    separation, soil_only, penetration = [], [], []
    for q in samples:
        ground = float(np.linalg.norm(closest_points(q, near) - q, axis=1).min())
        wall = float(np.linalg.norm(closest_points(q, sleeve) - q, axis=1).min())
        rel = q-a
        u = (rel*h).sum(1)*inv
        v = np.cross(rel, ab)
        w = (v @ outward)*inv
        hit = (v*ac).sum(1)*inv
        behind = np.unique(hit[valid & (u >= 0.) & (w >= 0.) & (u+w <= 1.) & (hit > 0.)].round(7))
        inside = len(behind) % 2 == 1
        soil_only.append(ground)
        separation.append(0. if inside else min(ground, wall))
        penetration.append(wall if inside else 0.)
    return dict(node=name, seam_samples=len(samples), nearest_ground_only_m=max(soil_only),
                physically_connected_to=["地面・踏み面", "m03_g_west_return"],
                maximum_exposed_seam_m=max(separation), maximum_embedding_in_sleeve_m=max(penetration),
                largest_exposed_seam_xyz=samples[np.argmax(separation)].tolist(),
                passed=max(separation) <= .05 and max(penetration) <= .10)


def verify_files(stage, *, previous="m08"):
    initial = read_json(stage / "protected_before.json")
    track = stage / "yabitsu"
    actual = checksums(track)
    base, formal = initial[previous], initial["formal"]
    if actual.keys() != base.keys() or formal.keys() - actual.keys():
        raise ValueError(f"{previous.upper()}または正式コースのファイル一覧と食い違っています")
    changed = sorted(name for name in actual if actual[name] != base[name])
    layouts = sorted(p for p in base if p.endswith("/ai/fast_lane.ai"))
    spawn = sorted(p for p in base if p.endswith("_objects.kn5"))
    if not layouts or not spawn:
        raise ValueError("走行ライン・発進位置ファイルが見当たりません")
    protected = {name: actual[name] == base[name] for name in layouts + spawn}
    transfers = [{"path": p, "before_sha256": formal.get(p), "after_sha256": digest,
                  "bytes": (track / p).stat().st_size}
                 for p, digest in actual.items() if digest != formal.get(p)]
    reference = read_json(stage / "protected_after.json")
    if changed != sorted(reference[f"changed_vs_{previous}"]):
        raise ValueError("組み立て直後と読み戻した試験コースの差分一覧が一致しません")
    data = {"relative_to": "yabitsu/", "files": transfers}
    return {f"changed_vs_{previous}": changed, "file_count": len(actual), "ai_layouts": len(layouts),
            "spawn_files": len(spawn), f"ai_spawn_match_{previous}": protected, "transfer_count": len(transfers)}, data


def audit(stage):
    stage = stage.resolve()
    if stage.parent != WORK.resolve() or not stage.name.startswith("build_m09."):
        raise ValueError("M09試験版のディレクトリを指定してください")
    out = stage / "audit"
    out.mkdir(exist_ok=True)
    layout = Layout()
    surfaces, terrain, court, extras, protected, seats = surfaces_and_protection(stage / "yabitsu", layout)
    rows, approved, stairs = measure_contacts(stage, layout, terrain, surfaces)
    poster_row, poster, sleeve = measure_wall_poster(stage)
    rows.append(poster_row)
    step_joints = measure_step_risers(stage, terrain, sleeve)
    yard = Height(court)
    pits = [float(np.ptp(yard(np.array(p.exterior.coords)[:-1]))) for p in pit_shapes(layout)]
    stats = surface_stats(court)
    files, transfer = verify_files(stage)
    failures = [r for r in rows if r["判定"] == "未達"]
    intentional = [r for r in rows if r["判定"] == "実物でも埋設"]
    gates = {"contact": not failures, "poster_attachment": poster["passed"],
             "gate_step_surface_joints": step_joints["passed"], "no_gap_foundations": not seats,
             "yard_0p5m_at_most_0p08m": stats["maximum_difference_0p5m"] <= .08,
             "pit_at_most_0p35m": all(0 <= span <= .35 for span in pits),
             "unchanged_carriageway_gutter_marking_spawn_nodes": all(not p["changed"] for p in protected.values()),
             "unchanged_ai_and_spawn_files": all(files["ai_spawn_match_m08"].values())}
    result = dict(protected_files=files, base_road_gutter_lane_spawn_nodes=protected,
                  foundation_nodes=seats, yard=stats, pit_corner_spans_m=pits, stair_treads=stairs,
                  approved_count=approved, added_count=len(rows)-approved, pass_count=len(rows)-len(failures)-len(intentional),
                  failures=failures, intentional_buried=intentional, floor_nodes_added=extras, wall_mounted_poster=poster, gate_step_surface_joints=step_joints, checks=gates)
    with (WORK / "m09_contact.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(WORK / "m09_surface_audit.json", result)
    write_json(WORK / "transfer_m09.json", transfer)
    write_json(out / "checks.json", gates)
    print("接地件数", len(rows), "うち埋設", len(intentional), "未達", [r["id"] for r in failures])
    print("広場0.5 m間", stats["maximum_difference_0p5m"], "発進四隅", pits, "転送件数", len(transfer["files"]))
    print(gates, flush=True)
    if not all(gates.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    audit(parser.parse_args().stage)
