"""M06とM07を同一カメラで描き、現地写真と原寸で並べる。"""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import minoge_m02_preview as preview
from scripts import minoge_m05_preview as camera
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import Layout, REFERENCE, WORK
from yabitsu.minoge_m06_audit import read_surfaces

BASE = WORK / "build_m06.finish"
GROUPS = {
    "01": ["terminal_reverse", "shelter_front", "return_bus"],
    "02": ["h21_drive", "m050_left", "p110_right"],
    "03": ["temple_roof", "m150_left", "south_red_front", "south_red_twin"],
    "03b": ["south_red_beyond", "fit_south_east_0"],
    "04": ["bridge_w", "bridge_e", "m080_left", "yard25"],
    "05": ["nio_summer"],
    "06": ["shop_inside", "shelter_front", "return_bus"],
}
TITLES = {
    "h21_drive": "坂の二階家 H21", "m050_left": "坂の塀と石積み",
    "p110_right": "駐車場の管柵と石積み", "temple_roof": "境界の堂 H00",
    "m150_left": "砂利庭の奥の二階家", "south_red_front": "庭木の奥の赤屋根",
    "south_red_twin": "南端の倉庫の奥の赤屋根", "south_red_beyond": "南の道路脇の倉庫",
    "fit_south_east_0": "坂の上の二階家", "m080_left": "坂の西側の庭と草地",
    "yard25": "H25とH23の前庭　門から続く土間",
}


def reference_jobs():
    baseline = preview.read(BASE / "comparison_m06.json")["camera_jobs"]
    detail = {j["name"].removeprefix("m06_"): j for j in baseline}
    around = {j["id"]: j for j in preview.read(REFERENCE / "around/work/m03_shots.json")}
    facility = preview.read(REFERENCE / "facilities/work/m01_calibration.json")["cameras"]
    heights = preview.read(REFERENCE / "around/work/m03_compare_camera_measure.json")
    surfaces, _ = read_surfaces(BASE / "yabitsu", Layout())
    road = Height(np.concatenate([surfaces["road"],surfaces["gutter"]]))
    land = Height(np.concatenate(list(surfaces.values())))
    origin = np.r_[geo.to_local(35.41571, 139.2285), 318.4854]
    jobs = []
    for key in dict.fromkeys(k for group in GROUPS.values() for k in group):
        if key in facility and key in detail:
            f = facility[key]
            pos = origin + f["position"]
            job = {**detail[key], "position": pos.tolist(), "aim": f["forward"]}
        else:
            shot = around[key]
            xy = np.array(geo.to_local(shot["lat"], shot["lon"]))
            z = road(xy[None])[0]
            if not np.isfinite(z):
                z = land(xy[None])[0]
            eye = heights.get(shot["panoid"], {}).get("road_plane_vertical_m", 2.1)
            pos = [*xy, z + eye]
            job = {"position": pos, "aim": camera.direction(shot["heading"],shot["pitch_up_deg"]),
                   "fov": camera.horizontal_fov(shot["vertical_fov_deg"]), "title": TITLES[key],
                   "photo": str(REFERENCE / "around/sv" / shot["file"]), "photo_url": shot["url"]}
        if not np.isfinite(job["position"]).all():
            raise ValueError(f"{key} の地表が求まりません")
        jobs.append({**job, "name": key})
    return jobs


def render(track_stage, output, jobs, *, top_details=()):
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        scratch = Path(directory)
        preview.prepare(track_stage, scratch, jobs, None, Layout().at([95.])[0],
                        view_size=camera.SIZE, samples=8, top_size=camera.TOP_SIZE)
        if top_details:
            spec = preview.read(scratch / "scene.json")
            write_json(scratch / "scene.json", {**spec, "top_details": top_details})
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(config.PROJECT_ROOT / "blender_scripts/render_kominoge_t02.py"),
                        "--", str(scratch), str(output)], check=True)


def sheet(path, rows):
    headings = ["現地写真", "M06", "M07"]
    font = ImageFont.truetype(config.font_file("gothic"), 25)
    widths = [max(Image.open(row[i + 1]).width for row in rows) for i in range(3)]
    widths = [max(w, camera.SIZE[0]) for w in widths]
    heights = [max(Image.open(p).height for p in row[1:]) for row in rows]
    page = Image.new("RGB", (sum(widths) + 12, 43 + sum(h + 46 for h in heights)), "#222426")
    pen = ImageDraw.Draw(page)
    for i, label in enumerate(headings):
        pen.text((sum(widths[:i]) + i*6 + 12, 6), label, font=font, fill="white")
    top = 43
    for (title, *paths), h in zip(rows, heights):
        pen.text((12, top), title, font=font, fill="white")
        for i,p in enumerate(paths):
            with Image.open(p) as source:
                page.paste(source.convert("RGB"), (sum(widths[:i])+i*6, top+37))
        top += h + 46
    page.save(path, quality=94, subsampling=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("action", choices=["before","after","sheets"])
    args = p.parse_args()
    stage = args.stage.resolve()
    if args.action == "before":
        jobs = reference_jobs()
        stage.mkdir(parents=True, exist_ok=True)
        write_json(stage/"reference_cameras.json", jobs)
        render(BASE, stage/"before_views", jobs)
        return
    reference = preview.read(stage/"reference_cameras.json")
    archived = preview.read(BASE/"comparison_m06.json")["camera_jobs"]
    road = [j for j in archived if j["name"].endswith("_driver")]
    close = [j for j in archived if j.get("object_id") in
             {"m03_H00","m03_H21","m03_g855_m1482","m03_g862_m1496","m03_g862_m1511","m03_g873_m1513","m03_g901_m1479"}]
    if args.action == "after":
        render(stage, stage/"views", [*reference,*road,*close])
        return
    sources = {j["name"]:j for j in reference}
    def row(j, directory):
        f = j["name"] + ".png"
        return j["title"], j["photo"], directory / f, stage/"views"/f
    for label, names in GROUPS.items():
        sheet(WORK/f"m07_fix_{label}.jpg", [row(sources[name], stage/"before_views") for name in names])
    for i in range(0,len(road),4):
        sheet(WORK/f"m07_review_{i//4+1:02}.jpg", [row(j,BASE/"views") for j in road[i:i+4]])
    for i in range(0,len(close),4):
        group = close[i:i+4]
        w,h = camera.SIZE
        page = Image.new("RGB",(2*w+6,(h+43)*len(group)),"#222426")
        pen = ImageDraw.Draw(page)
        font = ImageFont.truetype(config.font_file("gothic"),25)
        for j,job in enumerate(group):
            y = j*(h+43)
            pen.text((12,y+4),"M06　　"+job["title"],font=font,fill="white")
            pen.text((w+18,y+4),"M07　　"+job["object_id"],font=font,fill="white")
            for k,d in enumerate((BASE,stage)):
                with Image.open(d/"views"/(job["name"]+".png")) as pic:
                    page.paste(pic.convert("RGB"),(k*(w+6),y+43))
        page.save(stage/f"feet_{i//4+1:02}.jpg",quality=94,subsampling=0)
    center = Layout().at([95.])[0]
    aerial = upscaled_aerial(center, camera.TOP_SIZE, 1562).convert("RGB")
    w = aerial.width
    page = Image.new("RGB", (2*w, 2*w+96), "#222426")
    pen = ImageDraw.Draw(page)
    font = ImageFont.truetype(config.font_file("gothic"), 25)
    old = Image.open(BASE/"views/top.png").convert("RGB")
    new = Image.open(stage/"views/top.png").convert("RGB")
    for k, (pic,title) in enumerate(((aerial,"地理院空中写真"),(old,"M06"),(Image.blend(aerial,new,.5),"空中写真にM07を重ね合わせ"),(new,"M07"))):
        x,y = k%2*w,k//2*(w+48)
        pen.text((x+12,y+6),title + "　北が上・400 m四方",font=font,fill="white")
        page.paste(pic,(x,y+48))
    page.save(WORK/"m07_top_compare.jpg",quality=95,subsampling=0)


if __name__ == "__main__":
    main()
