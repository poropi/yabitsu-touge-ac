"""M11の固定カメラ84台と、位置確認用の真上・パノラマからM12を検査する。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.minoge_m02_preview import read
from scripts.minoge_m07_preview import render
from scripts.minoge_m08_preview import sheet
from scripts.minoge_m11_preview import lookup
from scripts.split_top import upscaled_aerial
from yabitsu import config
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m12_stage import BASE, STAGE, WORK

INSPECTION = STAGE / "inspection"
TARGETS = {"A": "10R 11b", "B": "15f 16f 16b", "B_2": "17b 18b", "C": "03L 03f 04b"}
TOPS = ("top_south.png", "top_central.png", "top_north.png")


def paths(job):
    name = job["name"] + ".png"
    return Path(job["photo"]), BASE / "views" / name, STAGE / "views" / name


def inspect_view(job):
    _, before, after = paths(job)
    with Image.open(before) as a, Image.open(after) as b:
        if a.size != b.size or a.size != (1500, 1000):
            raise ValueError(job["name"])
        diff = abs(np.asarray(a.convert("RGB"), dtype=np.int16) - np.asarray(b.convert("RGB"), dtype=np.int16)).max(2)
    mask = diff >= 10
    ys, xs = np.nonzero(mask)
    return job["name"], {"changed_pixels": int(np.count_nonzero(diff)), "pixels_rgb_delta_at_least_10": len(xs),
                         "bbox_delta_10": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None}


def review(spec):
    jobs = lookup(spec)
    for tag, keys in TARGETS.items():
        rows = [(jobs[k]["title"], paths(jobs[k])) for k in keys.split()]
        sheet(WORK / f"m12_fix_{tag}.jpg", rows, headings=("ストリートビュー", "M11", "M12"))
    panorama = next(j for j in spec["supplementary_photo_positions"] if j["name"] == "panorama_side_03_L")
    sheet(INSPECTION / "warehouse_panorama.jpg", [("4281 m 左　パノラマ撮影位置（目の高さは推定）",
          (panorama["photo"], BASE / "views/panorama_side_03_L.png", INSPECTION / "panorama_side_03_L.png"))],
          headings=("ストリートビュー", "M11", "M12"))
    font = ImageFont.truetype(config.font_file("gothic"), 18)
    for station in range(21):
        keys = [f"{station:02}{direction}" for direction in "fbLR"]
        page = Image.new("RGB", (3*555, 4*(370+28)), "#232529")
        draw = ImageDraw.Draw(page)
        for i, k in enumerate(keys):
            y = i*398
            draw.text((6,y), jobs[k]["title"] + "　　ストリートビュー　｜　M11　｜　M12", font=font, fill="white")
            for c, p in enumerate(paths(jobs[k])):
                with Image.open(p) as im:
                    page.paste(im.convert("RGB").resize((555,370),Image.Resampling.LANCZOS), (c*555,y+28))
        page.save(INSPECTION / f"station_{station:02}.jpg", quality=94)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pixels = dict(pool.map(inspect_view, jobs.values()))
    write_json(INSPECTION / "pixel_comparison.json", pixels)
    tops = [t for t in spec["top_details"] if t["filename"] in TOPS]
    width = 1050
    page = Image.new("RGB", (width*3,(width+36)*len(tops)), "#232529")
    draw = ImageDraw.Draw(page)
    for i, t in enumerate(tops):
        y = i*(width+36)
        aerial = upscaled_aerial(t["center_xy_m"],t["width_m"],width).convert("RGB")
        with Image.open(INSPECTION / t["filename"]) as pic:
            model = pic.convert("RGB")
        for c, (label, img) in enumerate((("地理院空中写真",aerial),("重ね合わせ",Image.blend(aerial,model,.5)),("M12",model))):
            draw.text((c*width+6,y+4), f"{label}　北が上・{t['width_m']:g} m四方", fill="white", font=font)
            page.paste(img, (c*width,y+36))
    page.save(INSPECTION / "top_comparison.jpg", quality=94)


def main(action):
    spec = read(BASE / "comparison_cameras.json")
    drivers, sides = spec["driver_jobs"], spec["side_jobs"]
    if len(drivers) != 42 or len(sides) != 42 or len(lookup(spec)) != 84:
        raise ValueError("M11の比較カメラを確認してください")
    INSPECTION.mkdir(exist_ok=True)
    if action == "render":
        pano = [j for j in spec["supplementary_photo_positions"] if j["name"] == "panorama_side_03_L"]
        tops = [t for t in spec["top_details"] if t["filename"] in TOPS]
        write_json(STAGE / "comparison_cameras.json", {**spec, "supplementary_photo_positions":pano, "top_details":tops})
        views = STAGE / "views"
        render(STAGE, views, drivers + sides + pano, top_details=tops)
        for n in ("top.png", *TOPS, "panorama_side_03_L.png"):
            (views / n).rename(INSPECTION / n)
    else:
        new = read(STAGE / "comparison_cameras.json")
        assert all(new[k] == spec[k] for k in ("driver_jobs", "side_jobs"))
        review(spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "sheets"))
    main(parser.parse_args().action)
