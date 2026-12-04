"""Draw P12 with the P11 Blender materials and export AC camera coordinates."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np




SIZE = (1280, 720)
VFOV = 43.0


def route_pair(section, height, name, label, station, target=None, *, approach=0., left_lane=False):
    points = np.c_[section.x, section.y]
    distance = section.s
    jobs = []
    for sense, suffix, direction in ((1, "u", "上り"), (-1, "d", "下り")):
        at = station - sense * approach
        center = np.array([np.interp(at, distance, a) for a in points.T])
        delta = np.array([np.interp(at+3., distance, a) - np.interp(at-3., distance, a) for a in points.T])
        forward = delta / np.linalg.norm(delta)
        right = forward[::-1] * [1., -1.]
        offsets = np.array([1.5, 2.1, 2.7, 3.3, 3.9, 4.5, 5.1, .75, 0.])
        lateral = -right if left_lane else right
        xy_options = center + offsets[:, None] * lateral * sense
        z_options = height(xy_options)
        ok = np.flatnonzero(np.isfinite(z_options))
        if not len(ok):
            raise ValueError(f"{name}: {direction}車線に路面が見つかりません")
        i = ok[0]
        xy = xy_options[i]
        heading = forward * sense
        if target is not None:
            towards = np.asarray(target) - xy
            if np.linalg.norm(towards) > 1. and towards @ heading > -4.:
                deviation = math.atan2(heading[0]*towards[1]-heading[1]*towards[0], heading @ towards)
                turn = np.clip(deviation * .68, -.49, .49)
                heading = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ heading
        rise = np.interp(at+sense*10, distance, section.z) - np.interp(at, distance, section.z)
        aim = np.r_[heading, np.clip(rise / 11., -.13, .13)]
        aim /= np.linalg.norm(aim)
        fov = math.degrees(2 * math.atan(math.tan(math.radians(VFOV)/2) * SIZE[0]/SIZE[1]))
        jobs.append({"name": f"{name}_{suffix}", "label": f"{label}・{direction}", "position": [*xy, z_options[i]+1.2],
                     "aim": aim.tolist(), "fov": fov, "size": list(SIZE), "station_m": at, "eye_height_m": 1.2})
    return jobs


def render_radius(file, name):
    if file == "yabitsu_horizon.kn5":
        return 28000.
    if name.startswith(("TERRAIN_FAR_", "1GRASS_track_mid_", "mtsplit_track_mid_")):
        return 1600.
    if file == "yabitsu_trees_light.kn5":
        return 310.
    return 170.


def visible_changes(source, track, work, center):
    from yabitsu import kn5_patch

    result = set()
    for file in sorted(set().union(*GROUP_FILES.values())):
        audit = json.loads((work / ("p12_" + Path(file).stem.removeprefix("yabitsu_") + "_audit.json")).read_text())
        previous = {n for v in audit["groups"].values() for n in v["nodes"]}
        replacement = set(audit["added_draw_nodes"])
        if file == "yabitsu_trees_light.kn5":
            replacement = previous
        for folder, names in ((source, previous), (track, replacement)):
            with kn5_patch.open_flat(folder / file) as flat:
                for name in names & flat.nodes.keys():
                    x, _, neg_y, radius = flat.nodes[name].sphere
                    if np.linalg.norm(center - [x, -neg_y]) <= radius + render_radius(file, name) * 1.42:
                        result.add(file)
                        break
            if file in result:
                break
    return result


def prepare(source, overlay, target, files, center, origin):
    from scripts.s1_uehara_preview import scene_meshes
    from yabitsu import kn5_patch

    meshes, materials = scene_meshes(source, overlay, files, center, target, 170., radius_for=render_radius)
    for file in files:
        path = overlay / file
        if not path.is_file():
            path = source / file
        with kn5_patch.open_flat(path) as flat:
            for (f, i), material in materials.items():
                if f == file:
                    material["alpha_ref"] = flat.alpha_ref[i]
                    material["blend"] = flat.blend[i]

    arrays, metadata = {}, []
    for i, (name, xyz, faces, mat, uv, normals) in enumerate(meshes):
        if name.startswith("TREES_s1_"):
            continue
        key = f"mesh_{i:04}"
        arrays[f"{key}_xyz"] = (xyz - origin).astype("f4")
        arrays[f"{key}_faces"] = faces.astype("i4")
        arrays[f"{key}_uv"] = uv.astype("f4")
        arrays[f"{key}_normals"] = normals.astype("f4")
        metadata.append([key, name, materials[mat]])
    np.savez(target / "scene.npz", **arrays)
    (target / "scene.json").write_text(json.dumps({"meshes": metadata, "origin": origin.tolist()}), encoding="utf8")


def views(group):
    from scripts.plants_p12_build import WORK

    if group == "kominoge":
        return [("garden", "小蓑毛 参道と仕立て木", 3376., [1047., -2302.]),
                ("maples", "小蓑毛 紅葉の木と生け垣", 3394., [1047., -2301.]),
                ("torii", "小蓑毛 鳥居前", 3404., [1042., -2280.]),
                ("east", "小蓑毛 鳥居東の林", 3430., [1062., -2251.])]
    if group == "kitahara":
        return [("finish", "北原 全線上りのゴール手前", 29645., [1239.8, 9875.7]),
                ("slope", "北原 橋の先の林床", 29719., [1184., 9922.]),
                ("mill", "北原 製材所前", 29844., [1137., 10027.]),
                ("goal", "北原 製材所北側の林縁", 29886., [1117., 10054.]),
                ("junction", "北原 交差点手前", 29904., [1100., 10084.])]
    data = json.loads((WORK / f"p12_{group}_locations.json").read_text())
    return [(x["name"], x["label"], x["station_m"], x["target"]) for x in data]


def run(group, only=None, *, final_track=False, after_only=False):
    from scripts.plants_p12_build import FILES, FINAL, FORMAL, WORK
    from yabitsu import config
    from yabitsu.crosssection import Section
    from yabitsu.kominoge_t04_placement import Height
    from yabitsu.plants_std_p12 import surface_meshes

    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    root = WORK / "p12_views"
    stage = FINAL if final_track else WORK / "p12_patch"
    root.mkdir(exist_ok=True)
    for edition in ("before", "after"):
        (root / edition).mkdir(exist_ok=True)
    locations = views(group)
    retained = None
    if only:
        retained = {job["name"]:job for job in json.loads((root / f"{group}_blender.json").read_text())}
    if group == "a03" and final_track:
        locations = [(name, label, station + 8., target) for name, label, station, target in locations]
    selected = [loc for loc in locations if only is None or loc[0] == only]
    bundles = [selected] if group in ("kominoge", "kitahara") else [[loc] for loc in selected]
    all_jobs = []
    for bundle in bundles:
        station = float(np.mean([loc[2] for loc in bundle]))
        center = np.array([np.interp(station, section.s, a) for a in (section.x, section.y)])
        span = max(abs(np.array([loc[2] for loc in bundle]) - station)) + 35.
        bounds = (*list(center-span), *list(center+span))
        surfaces, _ = surface_meshes(FORMAL, FILES, bounds, road_only=True)
        height = Height(surfaces["lane"])
        jobs = [job for loc in bundle for job in route_pair(section, height, *loc,
                                                           approach=8. if group == "a03" and final_track else 0.)]
        all_jobs.extend(jobs)
        origin = np.r_[center, np.interp(station, section.s, section.z)]
        print(group, [loc[0] for loc in bundle], flush=True)
        with TemporaryDirectory(prefix=f"{group}_", dir=root) as tmp:
            scene = Path(tmp)
            (scene / "cameras.json").write_text(json.dumps(jobs), encoding="utf8")
            edited = (visible_changes(FORMAL, FINAL, WORK, center) if final_track else GROUP_FILES[group])
            if not edited or any(not (stage / p).is_file() for p in edited):
                raise ValueError(f"{group}: 描画する差し替えKN5がありません")
            editions = ("after",) if after_only else ("before", "after")
            for edition in ("common", *editions):
                if edition == "common":
                    paths, overlay = [p for p in FILES if p not in edited], FORMAL
                else:
                    paths = [p for p in FILES if p in edited]
                    overlay = FORMAL if edition == "before" else stage
                part = scene / edition
                part.mkdir()
                prepare(FORMAL, overlay, part, paths, center, origin)
            for edition in editions:
                subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                                "--python", str(Path(__file__).resolve().parents[1] / "yabitsu/plants_std_preview.py"), "--", str(scene),
                                str(scene / "cameras.json"), str(root / edition), edition, "8"], check=True)
    if retained is not None:
        retained.update({job["name"]:job for job in all_jobs})
        all_jobs = [retained[loc[0]+"_"+sense] for loc in locations for sense in ("u", "d")]
    (root / f"{group}_blender.json").write_text(json.dumps(all_jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


GROUP_FILES = {
    "kominoge": {"yabitsu_kominoge_t02.kn5"},
    "kitahara": {"yabitsu_kitahara_k02.kn5", "yabitsu_kitahara_k04.kn5"},
    "a03": {"yabitsu_main.kn5"},
    "g1": {"yabitsu_trees_light.kn5"},
}


def assemble_images():
    from PIL import Image
    from scripts.plants_p12_build import FILES, FORMAL, OUTPUT, WORK
    from yabitsu import config, kn5
    from yabitsu.crosssection import Section
    from yabitsu.kominoge_t04_placement import Height
    from yabitsu.plants_std_p12 import surface_meshes
    from yabitsu.plants_std_preview import compare

    chosen = {"kominoge": ("torii_u", "torii_d", "garden_u", "east_u"),
              "kitahara": ("mill_u", "finish_u", "goal_u", "junction_d"),
              "a03": ("hedge_014_u", "hedge_041_u", "hedge_075_u", "hedge_079_u")}
    root = WORK / "p12_views"
    jobs, game = [], []
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    for group in GROUP_FILES:
        current = json.loads((root / f"{group}_blender.json").read_text())
        for j in current:
            j["group"] = group
        jobs.extend(current)
        shots = [j for j in current if j["name"] in chosen[group]] if group in chosen else current[::4]
        landmarks = {name: (label, target) for name, label, _, target in views(group)}
        for j in shots:
            name, sense = j["name"].rsplit("_", 1)
            station = j["station_m"]
            label, target = landmarks[name]
            center = np.array([np.interp(station, section.s, a) for a in (section.x, section.y)])
            surfaces, _ = surface_meshes(FORMAL, FILES, (*list(center-16.), *list(center+16.)), road_only=True)
            lane = Height(surfaces["lane"])
            shot = route_pair(section, lane, name, label, station, target, left_lane=True)[0 if sense == "u" else 1]
            game.append({"name": shot["name"], "label": shot["label"], "group": group,
                         "pos": (kn5.C @ shot["position"]).tolist(), "dir": (kn5.C @ shot["aim"]).tolist(),
                         "fov": VFOV, "drive": True})
    compare(OUTPUT, jobs, tag="p12")
    (root / "cameras.json").write_text(json.dumps(game, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (root / "blender_cameras.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    comparisons = []
    for i, job in enumerate(jobs, 1):
        name = job["name"]
        with Image.open(root / "before" / f"{name}.png") as a, Image.open(root / "after" / f"{name}.png") as b:
            delta = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
        path = OUTPUT / f"p12_compare_{i:02}.jpg"
        with Image.open(path) as image:
            size = image.size
            if image.format != "JPEG" or size[0] < 2400:
                raise ValueError(f"{path.name}: JPEGの寸法を満たしません")
            image.verify()
        comparisons.append({"file": path.name, "name": name, "group": job["group"], "label": job["label"],
                            "size": list(size), "changed_pixels_rgb_delta_at_least_12": int(np.count_nonzero(delta.max(2) >= 12))})
    (WORK / "p12_pair_check.json").write_text(json.dumps(comparisons, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    if "--" in sys.argv:
        folder, jobs, output, edition, samples = sys.argv[sys.argv.index("--")+1:]
        blender(Path(folder), Path(jobs), Path(output), edition, int(samples))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("group", choices=[*GROUP_FILES, "final"])
        parser.add_argument("--only")
        parser.add_argument("--final-track", action="store_true")
        parser.add_argument("--after-only", action="store_true")
        args = parser.parse_args()
        selection = args.group
        if selection == "final":
            assemble_images()
        else:
            run(selection, args.only, final_track=args.final_track, after_only=args.after_only)
