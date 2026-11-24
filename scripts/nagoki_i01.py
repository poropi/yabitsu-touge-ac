"""Prepare and check a scoped I01 overlay against the saved Mac package."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
from shutil import copy2

import numpy as np
import shapely

from yabitsu import (
    config, kn5_patch, landmarks, nagoki_checks, nagoki_i06, nagoki_i06_checks,
    nagoki_legacy as legacy, nagoki_legacy_poles, nagoki_poles,
    nagoki_signals, nagoki_start as start, nagoki_trees,
)
from yabitsu.nagoki_checks import carriageway_hits, check_feet

BASE = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
WORK = config.COMPARE_DIR / "nagoki/start/integrate/work"
TOWN = f"{config.TOWN_GROUP}.kn5"
ENV = "yabitsu_environment.kn5"
TREES = "yabitsu_trees_light.kn5"
NIGHT = "extension/parts/night.ini"
EXT = "extension/ext_config.ini"
STREET = re.compile(rb"(?m)^POSITION_\d+=([^\r\n]+)\r?\n")
LAYOUTS = ["full_kitahara_down", "full_kitahara_up"] + [
    f"s{i}_{direction}" for i in range(1, 6) for direction in ("down", "up")
]


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()



def immutable_inputs():
    paths = [config.DATA_PROCESSED / "track_section.json",
             config.DATA_PROCESSED / "track_town_ground.npz"]
    paths.extend(sorted(config.DATA_PROCESSED.glob("track_terrain_*.npz")))
    paths.extend(config.DATA_MANUAL / f for f in ("s3_buildings.json", "s3_lots.json", "track_buildings.json"))
    spec = start.read(config.DATA_MANUAL / "s3_nagoki.json")
    road = json.dumps({k: spec[k] for k in ("roads", "corner_radius_m")}, sort_keys=True).encode()
    before = {p.relative_to(config.PROJECT_ROOT).as_posix(): digest(p) for p in paths}
    before["s3_nagoki.json roads + corner_radius_m"] = hashlib.sha256(road).hexdigest()
    return before


def validate_sources(spec):
    for key in spec["assets"]:
        source = start.asset_source(key)
        index = start.read(landmarks.DIR / source.name / "index.json")
        for rel, expected in index["sources"].items():
            if digest(source / rel) != expected:
                raise ValueError(f"制作元とNPZの版が違います: {source.name}/{rel}")


def validate_texture_names(base, manifest):
    names = {}
    for name, row in manifest["materials"].items():
        src = row["texture"]
        dds = (Path(src).stem if src else name).casefold() + ".dds"
        if dds in names and (not src or names[dds] != src):
            raise ValueError("I01内で別画像のDDS名が重複します")
        names[dds] = src
    names = set(names)
    if names & {p.name.casefold() for p in (base / "extension").glob("*.dds")}:
        raise ValueError("extensionの既存画像名と重複します")
    for path in base.glob("*.kn5"):
        with kn5_patch.open_flat(path) as flat:
            if names.intersection(t.casefold() for t in flat.textures):
                raise ValueError(f"既存KN5の画像名と重複します: {path.name}")
    return len(names)


def model_line(raw):
    if f"{start.GROUP}.kn5".encode() in raw:
        raise ValueError("I01 model already present")
    ids = re.findall(rb"(?m)^\[MODEL_(\d+)\]", raw)
    if not ids or f"FILE={TOWN}".encode() not in raw:
        raise ValueError("expected saved track models")
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    section = [b"", f"[MODEL_{max(map(int, ids)) + 1}]".encode(), f"FILE={start.GROUP}.kn5".encode(),
               b"POSITION=0,0,0", b"ROTATION=0,0,0", b""]
    return raw + (b"" if raw.endswith(nl) else nl) + nl.join(section)


def night_text(text, spec):
    expected = {s.encode() for s in spec["old_street_positions"]}
    for marker in re.finditer(rb"(?m)^DESCRIPTION=ENV_STREET\r?$", text):
        end = text.find(b"\n[", marker.end())
        end = len(text) if end < 0 else end
        section = text[marker.end():end]
        if STREET.search(section):
            break
    else:
        raise ValueError("既存の街灯節がありません")
    hits = set()
    index = 0
    def replace(match):
        nonlocal index
        if match[1] in expected:
            hits.add(match[1])
            return b""
        newline = b"\r\n" if match[0].endswith(b"\r\n") else b"\n"
        row = f"POSITION_{index}=".encode() + match[1] + newline
        index += 1
        return row
    result = STREET.sub(replace, section)
    if hits != expected or not index:
        raise ValueError("旧街灯の位置が現行の設定と一致しません")
    return text[:marker.end()] + result + text[end:]


def addition(street_lights, lens_material):
    if len(street_lights) != 5:
        raise ValueError("O09の道路灯5基が揃っていません")
    text = nagoki_signals.INI
    text += '''
[LIGHT_SERIES_...]
DESCRIPTION=Nagoki I01 street lamps
ACTIVE=1
CONDITION=NightLights
DIRECTION=0,-1,0
COLOR=1,0.86,0.65,10
RANGE=13
SPOT=115
SPOT_SHARPNESS=0.35
SHADOWS=0
SPECULAR_MULT=0
FADE_AT=180
FADE_SMOOTH=60
'''
    for i, pos in enumerate(street_lights):
        text += f"POSITION_{i}=" + ",".join(f"{p:.4f}" for p in pos) + "\n"
    text += f'''
[MATERIAL_ADJUSTMENT_...]
ACTIVE=1
MATERIALS={lens_material}
CONDITION=NightLights
KEY_0=ksEmissive
VALUE_0=1,0.86,0.65,2
VALUE_0_OFF=0,0,0
'''
    return text


def text_changes(base, report, forest, mesh_names, spec, *, grade=None):
    out = {f"models_{lay}.ini": model_line((base / f"models_{lay}.ini").read_bytes()) for lay in LAYOUTS}
    out[NIGHT] = night_text((base / NIGHT).read_bytes(), spec)
    old = (base / EXT).read_bytes()
    extra = addition(report["street_lights_ac"], report["street_lens_material"]).encode()
    if "pole" in report:
        materials = ",".join(report["pole"]["two_sided_materials"])
        extra += (f"\n[SHADER_REPLACEMENT_...]\nDESCRIPTION=Nagoki O10 two-sided hardware and wires\n"
                  f"MATERIALS={materials}\nCULL_MODE=OFF\n").encode()
    old = night_text(old, spec)
    if grade:
        out[NIGHT] = nagoki_i06.regrade_lights(out[NIGHT], grade)
        old = nagoki_i06.regrade_lights(old, grade)
    out[EXT] = old + b"\n\n; ---- nagoki_signals ----\n" + extra
    out["extension/parts/nagoki_signals.ini"] = extra
    out["extension/nagoki_signals.lua"] = nagoki_signals.bundle(mesh_names).encode()
    out.update({f"extension/trees/{name}": text for name, text in forest.items()})
    return out


def audit(base, work, *, overlay=None, i06_before=None):
    spec = start.settings()
    stable = immutable_inputs()
    validate_sources(spec)
    grade, rebuilt = None, {}
    if i06_before is not None:
        if not (i06_before / f"{start.GROUP}.kn5").is_file():
            raise ValueError("比較元には既存のI01試験版 yabitsu/ を指定してください")
        grade = nagoki_i06.read_grading(work, create=True)
        rebuilt = nagoki_i06.rebuild(base, work, grade, LAYOUTS)
    ground, town = legacy.support(base, rebuilt=rebuilt, town=grade.model if grade else None)
    output_manifest = work / "manifest_i01"
    report, shapes = start.build(output_manifest, ground, spec, parking=grade.parking if grade else None,
                                 fit_marking=grade.fit_marking if grade else None)
    zone = nagoki_trees.zones(shapes, spec)
    forest, trees = nagoki_trees.list_changes(base, ground, spec, zone,
                                            height_delta=grade.local_delta if grade else None)
    scope = {"tree_scope_bounds_xy": zone[0].bounds, "tree_scope_area_m2": zone[0].area,
             "csp_trees": trees, "kn5": {}}
    edits = {}
    town_source = rebuilt.get(TOWN, base / TOWN)
    with ExitStack() as opened:
        flat = opened.enter_context(kn5_patch.open_flat(town_source))
        original = (opened.enter_context(kn5_patch.open_flat(base / TOWN)), grade.original) if grade else None
        edits[TOWN], scope["town"] = legacy.changes(flat, town, spec, shapes, original=original, keep_lanes=bool(grade))
        _, additions, scope["town"]["hidden_floors"] = legacy.hide_covered_floors(
            flat, shapes["floor_surface"], edits[TOWN])
        roadway = {name for name in flat.nodes if name.startswith("1ROAD_town_carriageway")}
        if len(roadway) != 2 or roadway.intersection(edits[TOWN]):
            raise ValueError("既存車道を差し替えに含められません")
        scope["carriageway"] = sorted(roadway)
    with kn5_patch.open_flat(base / ENV) as flat:
        edits[ENV] = legacy.night_changes(flat, grade.original if grade else town, spec)
        if grade:
            nagoki_i06.local_mesh_edits(flat, grade, edits[ENV])
    with kn5_patch.open_flat(base / TREES) as flat:
        edits[TREES], scope["kn5_trees"] = nagoki_trees.kn5_changes(flat, zone)
        if grade:
            nagoki_i06.local_mesh_edits(flat, grade, edits[TREES])
    if "pole" in report:
        positions = {key: row["xy"] for key, row in report["pole"]["poles"].items() if key not in {"T1", "T2", "OS"}}
        with kn5_patch.open_flat(base / nagoki_legacy_poles.DRESS) as flat:
            pole_edits, scope["old_poles"] = nagoki_legacy_poles.changes(flat, positions, zone[0])
        if pole_edits:
            edits[nagoki_legacy_poles.DRESS] = pole_edits
    manifest = start.read(output_manifest / "manifest.json")
    meshes = manifest["groups"][start.GROUP]["meshes"]
    texts = text_changes(base, report, forest, meshes, spec, grade=grade)
    if overlay is not None:
        overlay.mkdir(parents=True, exist_ok=False)
    for file, changes in edits.items():
        with kn5_patch.open_flat(rebuilt.get(file, base / file)) as flat:
            inventory = flat.inventory()
            added_nodes = additions if file == TOWN else {}
            scope["kn5"][file] = {"nodes_before": len(flat.nodes), "changed": list(changes), "added": list(added_nodes),
                                   "removed": [n for n, raw in changes.items() if not raw]}
            dump(work / f"inventory_{Path(file).stem}.json", inventory)
            if overlay is not None:
                flat.patch(overlay / file, changes, additions=added_nodes)
                kn5_patch.verify_patch(flat, overlay / file, changes, additions=added_nodes)
    if grade:
        if overlay:
            for rel in sorted(rebuilt.keys() - edits.keys()):
                out = overlay / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                copy2(rebuilt[rel], out)
        scope["i06"] = {"comparison_package": str(i06_before.resolve()),
                         "rebuilt": sorted(rebuilt), "town_ground_sha256": digest(work / "track_town_ground.npz")}
    for file, payload in texts.items():
        if overlay is not None:
            out = overlay / file
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload)
    extension = work / "lua_i01"
    extension.mkdir(exist_ok=True)
    (extension / "nagoki_signals.lua").write_bytes(texts["extension/nagoki_signals.lua"])
    listed = set(edits) | set(texts) | set(rebuilt)
    scope["replaced_files"] = sorted(file for file in listed if (base / file).is_file())
    scope["added_files"] = sorted(listed - set(scope["replaced_files"]) | {f"{start.GROUP}.kn5"})
    scope["new_manifest"] = {"meshes": len(meshes), "materials": len(manifest["materials"]),
                             "image_files": len(list((output_manifest / "textures").glob("*.dds"))),
                             "image_bytes": sum(p.stat().st_size for p in (output_manifest / "textures").glob("*.dds")),
                             "kn5_nodes": len(meshes) + sum(
                                 manifest["materials"][manifest["meshes"][n]["material"]]["two_sided"] for n in meshes),
                             "unique_dds_names": validate_texture_names(base, manifest)}
    scope["immutable_inputs"] = stable
    if immutable_inputs() != stable:
        raise ValueError("道と地形の入力が変わりました")
    geometry = {}
    for name in meshes:
        row = manifest["meshes"][name]
        with np.load(output_manifest / row["file"]) as data:
            xyz, faces = data["verts"], data["faces"]
        if not np.isfinite(xyz).all() or faces.min() < 0 or faces.max() >= len(xyz):
            raise ValueError(f"不正な座標・頂点番号: {name}")
        geometry[name] = xyz.astype("<f4").astype(float), faces
    dump(work / "placement_i01.json", report)
    dump(work / "scope_i01.json", scope)
    with kn5_patch.open_flat(town_source) as flat:
        after = nagoki_checks.patch_in_memory(flat, edits[TOWN], additions=additions)
        reference, _ = legacy.support(base, patched_town=after, rebuilt=rebuilt, town=grade.model if grade else None)
        verify_geometry(base, work, reference, flat, after, geometry, report, rebuilt=rebuilt or None)
    print(f"{len(meshes)} meshes, 42 signals, {len(trees['planted'])} trees planted")
    print({file: {"before": data["nodes_before"], "edited": len(data["changed"])}
           for file, data in scope["kn5"].items()})


def package_inventory(base):
    return {p.relative_to(base).as_posix(): digest(p) for p in sorted(base.rglob("*"))
            if p.is_file() and p.name != ".DS_Store"}


def verify(base, overlay, stage, work):
    before = start.read(work / "backup_i01.json")
    scope = start.read(work / "scope_i01.json")
    expected = set(scope["added_files"]) | set(scope["replaced_files"])
    delta = package_inventory(overlay)
    if set(delta) != expected or package_inventory(base) != before:
        raise ValueError("控え、または送り出しファイルの一覧が変わりました")
    if package_inventory(stage) != before | delta:
        raise ValueError("試験版で名古木以外のファイルが変わりました")
    seen = set()
    mesh_materials = {}
    geometry = {}
    with kn5_patch.open_flat(stage / f"{start.GROUP}.kn5") as flat:
        for n in flat.nodes.values():
            vertices, faces = n.mesh(flat.data)
            geometry[n.name] = kn5_patch.world_vertices(vertices), faces
            if n.name.startswith("lamp_"):
                mesh_materials[n.name] = flat.materials[n.material]
        if len(mesh_materials) != 42 or len(set(mesh_materials.values())) != 42:
            raise ValueError("42灯の固有材質がありません")
        seen.update(t.casefold() for t in flat.textures)
        if len(seen) != len(flat.textures):
            raise ValueError("画像名の大文字・小文字の重複")
    for rel in before:
        if rel.lower().endswith(".kn5"):
            with kn5_patch.open_flat(stage / rel) as flat:
                if seen.intersection(t.casefold() for t in flat.textures):
                    raise ValueError(f"既存KN5の画像名と重複: {rel}")
    if immutable_inputs() != scope["immutable_inputs"]:
        raise ValueError("道と地形の入力が変わりました")
    validate_sources(start.settings())
    i06 = scope.get("i06")
    grade, rebuilt, driving, floor_target = None, None, None, None
    if i06:
        grade = nagoki_i06.read_grading(work)
        if digest(work / "track_town_ground.npz") != i06["town_ground_sha256"]:
            raise ValueError("I06の地面が試験版の作成後に変わりました")
        rebuilt = {rel: work / "base_i06" / rel for rel in i06["rebuilt"]}
        driving = nagoki_i06_checks.compare_packages(grade, Path(i06["comparison_package"]), stage, LAYOUTS)
        dump(work / "checks_final_i01.json", {"driving": driving})
        floor_target, _ = legacy.support(base, rebuilt=rebuilt, town=grade.model)
    ground, _ = legacy.support(stage, town=grade.model if grade else None)
    source = rebuilt[TOWN] if rebuilt else base / TOWN
    with kn5_patch.open_flat(source) as town_before, kn5_patch.open_flat(stage / TOWN) as town_after:
        verify_geometry(base, work, ground, town_before, town_after, geometry,
                        start.read(work / "placement_i01.json"), final=True, rebuilt=rebuilt,
                        driving=driving, floor_target=floor_target)
    print(f"{len(before)} base files verified, {len(delta)} overlay files, 42 independent lamp materials")


def verify_geometry(base, work, ground, town_before, town_after, geometry, placement, *,
                    final=False, rebuilt=None, driving=None, floor_target=None):
    road = ground.carriageway.buffer(-.05)
    wall_hits = {}
    for name, (xyz, faces) in geometry.items():
        if name.startswith(("1WALL_", "1ROAD_")):
            hit = carriageway_hits(xyz[faces], road)
            if hit:
                wall_hits[name] = hit
    height = nagoki_checks.examine_meshes(geometry, ground.visible, placement["height_checks"], require=False)
    wires = placement["height_checks"].get("wires")
    if wires:
        floors = [geometry[name][0][geometry[name][1]] for name in placement["height_checks"]["floors"]]
        underlay = start.surfaces.SurfaceStack(start.surfaces.surface([ground.visible.paved.tri, *floors]),
                                               ground.visible.exposed)
        height["wires"] = nagoki_poles.check_wires(geometry, underlay, wires, fallback=ground.terrain)
    steps = nagoki_checks.package_steps(base, town_before, town_after, geometry, rebuilt=rebuilt)
    results = {"steps": steps, "height": height, "carriageway_hits": wall_hits}
    if driving is not None:
        results["driving"] = driving
        height["floors"] = {
            name: nagoki_i06_checks.surface_clearance(v[f], floor_target.visible)
            for name, (v, f) in geometry.items() if name in placement["height_checks"]["floors"]
        }
        height["bad_floors"] = {
            name: row for name, row in height["floors"].items()
            if row["unsupported"] or not row["points"] or row["min_m"] < .004 or row["max_m"] > .012
        }
    dump(work / ("checks_final_i01.json" if final else "checks_i01.json"),
         results)
    if wall_hits or height["bad_feet"] or height["bad_paint"] or height.get("bad_floors"):
        raise ValueError(f"名古木の当たりまたは高さを確認してください: {work}")
    nagoki_checks.require_steps(steps)
    if driving is not None and driving["failures"]:
        raise ValueError(f"I06の走行面、出口または車線が合格条件を外れました: {driving['failures']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("audit", "overlay", "snapshot", "verify"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--base-ledger", type=Path, default=BASE.parent / "ledger.tsv")
    parser.add_argument("--i06-before", type=Path, help="走行比較に使う既存のI01試験版 yabitsu/ フォルダ")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.step == "snapshot":
        dump(args.work / "backup_i01.json", package_inventory(args.base))
        dump(args.work / "base_ledger_i01.json", {"sha256": digest(args.base_ledger)})
    elif args.step == "verify":
        if args.overlay is None or args.stage is None:
            parser.error("verify requires --overlay and --stage")
        (args.work / "verified_i01.json").unlink(missing_ok=True)
        verify(args.base, args.overlay, args.stage, args.work)
        dump(args.work / "verified_i01.json", {
            "base_ledger_sha256": start.read(args.work / "base_ledger_i01.json")["sha256"],
            "trial_ledger_sha256": digest(args.work / "ledger_i01.tsv"),
            "delta": package_inventory(args.overlay),
        })
    else:
        if args.step == "overlay" and args.overlay is None:
            parser.error("overlay requires --overlay")
        audit(args.base, args.work, overlay=args.overlay if args.step == "overlay" else None, i06_before=args.i06_before)


if __name__ == "__main__":
    main()
