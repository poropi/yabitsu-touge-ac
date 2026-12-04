"""Compare the saved P12 and P13 KN5s and write the AC camera list."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.plants_p12_preview import VFOV, prepare, route_pair
from scripts.plants_p13_build import FILES, MINOGE, OUTPUT, P12, STAGE, TREES, WORK, read_json
from yabitsu import config, kn5
from yabitsu.crosssection import Section
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.plants_std_p12 import surface_meshes

VIEWS = WORK / "p13_views"
ROOF_TARGET = np.array([769.18626, -1305.20302, 328.26244])
TREE_BUCKETS_M = (0, 5500, 9500, 12000, 14900, 19000, 21500, 24800, 30300)


def tree_views():
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    rows = [r for r in read_json(WORK / "p13_g1_audit.json")["trees"]
            if r["action"] != "removed" and r["offset_to_centerline_m"] < 7.]
    jobs = []
    for i, (start, end) in enumerate(zip(TREE_BUCKETS_M[:-1], TREE_BUCKETS_M[1:], strict=True)):
        region = [r for r in rows if start <= r["station_m"] < end]
        candidates = []
        for r in region:
            station = r["station_m"]
            neighbors = [x for x in region if abs(x["station_m"] - station) < 14.]
            families = {x["variant"].split("_")[1] for x in neighbors}
            score = (len(neighbors), len(families), -abs(station - (end + start)/2))
            candidates.append((score, r))
        target = max(candidates, key=lambda x: x[0])[1]
        station = target["station_m"]
        center = np.array([np.interp(station, section.s, a) for a in (section.x, section.y)])
        surfaces, _ = surface_meshes(P12, FILES, (*list(center - 40.), *list(center + 40.)), road_only=True)
        lane = Height(surfaces["lane"])
        name = f"restore_{i+1:02}"
        label = f"全線 {station / 1000:.2f} km 道ばたの木"
        direction = int(i in (2, 5, 6))
        job = route_pair(section, lane, name, label, station, target["new_root"][:2],
                         approach=11., left_lane=True)[direction]
        job.update(target_node=target["node"], target_tree_index=target["index"],
                   target_station_m=station, target_root=target["new_root"])
        jobs.append(job)
    return jobs


def p07_views():
    bridge = read_json(VIEWS / "p07_bridge_cameras.json")
    roof = read_json(VIEWS / "p07_roof_cameras.json")
    shots = []
    for row, label in zip(bridge, ("橋の手前・上り近景", "橋の手前・上り遠景", "仁王門側から橋へ・下り"), strict=True):
        shots.append(dict(row, name="bridge_" + row["name"], label=label))
    for name, row in roof.items():
        direction = ROOF_TARGET - row["xyz"]
        shots.append({"name": "roof_" + name, "label": "仁王門前・" + ("近景" if name == "near" else "遠景"),
                      "position": row["xyz"], "aim": (direction / np.linalg.norm(direction)).tolist(),
                      "fov": row["fov"], "size": [940, 640], "station": row["s"]})
    return shots


def render(jobs, file, setup, *, after_only=False):
    center = np.asarray(jobs[0]["position"][:2])
    origin = np.asarray(jobs[0]["position"])
    with TemporaryDirectory(prefix=setup + "_", dir=VIEWS) as directory:
        scratch = Path(directory)
        write_json(scratch / "cameras.json", jobs)
        parts = [("common", [f for f in FILES if f != file], P12), ("after", [file], STAGE)]
        if not after_only:
            parts.insert(1, ("before", [file], P12))
        for part, files, track in parts:
            path = scratch / part
            path.mkdir()
            prepare(P12, track, path, files, center, origin)
        for edition in ("after",) if after_only else ("before", "after"):
            output = VIEWS / edition
            output.mkdir(exist_ok=True)
            subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                            "--python", str(config.PROJECT_ROOT / "blender_scripts/render_plants_p13.py"), "--",
                            str(scratch), str(output), edition, setup], check=True)


def compare(jobs, number):
    images = []
    for row in jobs:
        width, height = row["size"]
        pair = Image.new("RGB", (2 * width + 8, height + 42), "#252728")
        pen = ImageDraw.Draw(pair)
        font = ImageFont.truetype(config.font_file("gothic"), 24)
        for key, label, x in (("before", "P12の試し", 0), ("after", "P13の試し", width + 8)):
            with Image.open(VIEWS / key / (row["name"] + ".png")) as panel:
                if panel.size != (width, height):
                    raise ValueError(f"比較画像の寸法が違います: {panel.filename}")
                pair.paste(panel, (x, 42))
            pen.text((x + 14, 6), f"{label}　｜　{row['label']}", font=font, fill="white")
        images.append(pair)
    stacked = Image.new("RGB", (images[0].width, sum(im.height for im in images)), "#252728")
    y = 0
    for im in images:
        stacked.paste(im, (0, y))
        y += im.height
    stacked.save(OUTPUT / f"p13_compare_{number:02}.jpg", quality=95, subsampling=0)


def write_game_cameras(jobs):
    cameras = read_json(WORK / "p12_views/cameras.json") + read_json(VIEWS / "p11_game_cameras.json")
    for i in (0, 2, 5, 7):
        shot = jobs[i]
        cameras.append({"name": shot["name"], "label": shot["label"], "group": "g1_restored",
                        "pos": (kn5.C @ shot["position"]).tolist(), "dir": (kn5.C @ shot["aim"]).tolist(),
                        "fov": VFOV, "drive": True})
    assert len(cameras) == len({c["name"] for c in cameras}) == 22
    write_json(VIEWS / "cameras.json", cameras)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("g1", "minoge"))
    parser.add_argument("--refresh-after", nargs="+", type=int, choices=range(1, 9))
    args = parser.parse_args()
    VIEWS.mkdir(exist_ok=True)
    if args.group == "minoge":
        groups = defaultdict(list)
        for shot in p07_views():
            groups[shot["name"].split("_")[0]].append(shot)
        write_json(VIEWS / "p07_blender_cameras.json", groups)
        for number, (setup, jobs) in enumerate(groups.items(), start=9):
            print(setup, [j["name"] for j in jobs], flush=True)
            render(jobs, MINOGE, setup)
            compare(jobs, number)
    else:
        jobs = tree_views()
        write_json(VIEWS / "g1_blender_cameras.json", jobs)
        write_game_cameras(jobs)
        for i, job in enumerate(jobs, start=1):
            if args.refresh_after and i not in args.refresh_after:
                continue
            print(i, job, flush=True)
            render([job], TREES, "tree", after_only=bool(args.refresh_after))
            compare([job], i)


if __name__ == "__main__":
    main()
