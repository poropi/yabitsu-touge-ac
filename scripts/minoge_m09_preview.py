"""M08と同じ運転席からM09を描画し、現地写真と両版を原寸で並べる。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.minoge_m07_preview import render
from scripts.minoge_m08_preview import sheet
from scripts.split_top import upscaled_aerial
from yabitsu import config
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import Layout
from yabitsu.minoge_m09_stage import BASE, STAGE, WORK

FIXES = (("02_f", "03_b"), ("08_f",), ("09_b",), ("03_f",))
HEADINGS = ("現地写真（撮影車）", "M08 運転席 1.20 m", "M09 運転席 1.20 m")
SITES = (("warehouse", "倉庫前と白柵", "m03_H35"), ("central", "広場入口と道沿いの家", "m03_H21"))


def top_views():
    origin = Layout().at([95.])[0]
    placements = json.loads((BASE / "m08_placement.json").read_text())["placement"]
    views = []
    for key, _, house in SITES:
        center = np.mean(placements[house]["final_bounds_m"], axis=0)[:2]
        views.append(dict(filename=f"top_{key}.png", center_xy_m=center.tolist(),
                          offset_xy_m=(center-origin).tolist(), width_m=42., pixels=700))
    return views


def driver_jobs():
    jobs = json.loads((BASE / "comparison_cameras.json").read_text())["driver_jobs"]
    expected = [f"m06_{i:02}_{direction}_driver" for i in range(21) for direction in ("f", "b")]
    if [j["name"] for j in jobs] != expected:
        raise ValueError("M08の運転席42視点の名前または順序が異なります")
    for i, job in enumerate(jobs):
        if job["eye_height_m"] != 1.2 or job["station_s2_m"] != -65 + 15*(i//2):
            raise ValueError(job["name"])
        if not Path(job["photo"]).is_file() or not (BASE / "views" / (job["name"] + ".png")).is_file():
            raise FileNotFoundError(job["name"])
    return jobs


def compare(stage, jobs):
    rows = {}
    for job in jobs:
        file = job["name"] + ".png"
        key = job["name"].removeprefix("m06_").removesuffix("_driver")
        rows[key] = (job["title"], (job["photo"], BASE / "views" / file, stage / "views" / file))
    for i, keys in enumerate(FIXES, 1):
        sheet(WORK / f"m09_fix_{i:02}.jpg", [rows[k] for k in keys], headings=HEADINGS)
    ordered = list(rows.values())
    for i in range(0, len(ordered), 4):
        sheet(WORK / f"m09_review_{1 + i//4:02}.jpg", ordered[i:i+4], headings=HEADINGS)
    font = ImageFont.truetype(config.font_file("gothic"), 24)
    page = Image.new("RGB", (3*700, 2*750), "#25282b")
    draw = ImageDraw.Draw(page)
    for i, ((_, site, _), view) in enumerate(zip(SITES, top_views(), strict=True)):
        aerial = upscaled_aerial(view["center_xy_m"], view["width_m"], view["pixels"]).convert("RGB")
        with Image.open(stage / "views" / view["filename"]) as src:
            model = src.convert("RGB")
        for col, (label, pic) in enumerate((("地理院空中写真", aerial), ("空中写真とM09", Image.blend(aerial, model, .5)), ("M09", model))):
            x, y = col * 700, i * 750
            draw.text((x+8, y+8), f"{site}　{label}　北が上・42 m四方", font=font, fill="white")
            page.paste(pic, (x, y+49))
    page.save(stage / "inspection" / "top_comparison.jpg", quality=93)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "sheets"))
    parser.add_argument("--stage", type=Path, default=STAGE)
    args = parser.parse_args()
    jobs = driver_jobs()
    if args.action == "render":
        tops = top_views()
        write_json(args.stage / "comparison_cameras.json", {"driver_jobs": jobs, "top_details": tops})
        render(args.stage, args.stage / "views", jobs, top_details=tops)
    else:
        compare(args.stage, jobs)
