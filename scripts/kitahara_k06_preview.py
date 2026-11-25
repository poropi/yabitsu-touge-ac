"""撮影車112、運転席56、入口手前3視点で現地写真・K05・K06を原寸で比較する。"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.kitahara_k04_preview import SIZE, WORK, previous, read_image, render
from scripts.kitahara_k05_preview import TRIAL as K05_IMAGES, audit_camera
from scripts.kitahara_k06_build import TARGET
from yabitsu import config
from yabitsu.kominoge_stage import write_json

TRIAL = WORK / "k06_trial"


def sheets(folder):
    notes_path = WORK/"k06_visual_notes.json"
    notes = previous.read(notes_path).get("赤枠", {}) if notes_path.exists() else {}
    camera = previous.read(folder / "k04_cameras.json")
    old = previous.read(K05_IMAGES / "k04_cameras.json")
    assert old["top"] == camera["top"]
    prior = {job["name"]: job for job in old["jobs"]}
    jobs = camera["jobs"]
    groups = [[j for j in jobs if j["name"].startswith(prefix)] for prefix in ("kg_", "k02_approach_", "k02_driver_")]
    assert list(map(len, groups)) == [112, 3, 56] and len(prior) == len({j["name"] for j in jobs}) == 171
    font = ImageFont.truetype(config.font_file("gothic"), 22)
    results = []
    number = 0
    w, h = SIZE
    for kind, group in zip(("撮影車", "入口手前", "運転席"), groups, strict=True):
        for i in range(0, len(group), 4):
            number += 1
            rows = group[i:i + 4]
            page = Image.new("RGB", (3*w+16, len(rows)*(h+42)), "#1b1e20")
            draw = ImageDraw.Draw(page)
            for row, job in enumerate(rows):
                name = job["name"]
                audit_camera(job, prior[name])
                filename = name + ".png"
                images = [read_image(Path(job["photo"]), SIZE), previous.image_rgb(K05_IMAGES/"k02_views"/filename),
                          previous.image_rgb(folder/"k02_views"/filename)]
                delta = np.abs(np.asarray(images[1], dtype=np.int16) - np.asarray(images[2], dtype=np.int16))
                maximum = delta.max(axis=2)
                results.append({"視点": name, "位置": job["title"], "種類": kind, "比較画像": number,
                                "変更画素": int(np.count_nonzero(maximum)), "色差12以上の画素": int((maximum >= 12).sum()),
                                "平均色差": float(delta.mean())})
                photo_label = {"撮影車": "現地写真", "運転席": "現地写真（撮影車の高さ）",
                               "入口手前": f"現地写真（{job.get('photo_station_s', 0):,.0f} m）"}[kind]
                for col, (label, img) in enumerate(zip((photo_label, "K05", "K06"), images, strict=True)):
                    x, y = col*(w+8), row*(h+42)
                    page.paste(img, (x, y+39))
                    draw.text((x+10, y+5), f"{job['title']}　{label}", font=font, fill="white")
                    if col == 2 and name in notes:
                        note = notes[name]
                        previous.draw_notes(draw, note, (x,y+39), SIZE)
                        draw.text((x+600, y+5), note["note"], font=font, fill="#ffaaa3")
            path = WORK / f"k06_compare_{number:02}.jpg"
            page.save(path, quality=93, subsampling=0)
            with Image.open(path) as check:
                assert check.size == page.size
                check.verify()
    assert number == 43
    with Image.open(WORK/"k02_top_compare.jpg") as page:
        aerial = page.crop((0, 36, w, 36+w))
    old_top, top = [previous.image_rgb(d/"k02_views/top.png", (w,w)) for d in (K05_IMAGES,folder)]
    page = Image.new("RGB", (4*w+24, w+42), "#1b1e20")
    draw = ImageDraw.Draw(page)
    for i, (label, img) in enumerate(zip(("国土地理院の空中写真", "K05", "K06", "空中写真とK06の重ね合わせ"),
                                         (aerial,old_top,top,Image.blend(aerial,top,.5)), strict=True)):
        page.paste(img, (i*(w+8),39))
        draw.text((i*(w+8)+9,6), label, font=font, fill="white")
    page.save(WORK/"k06_top_compare.jpg", quality=93, subsampling=0)
    changed = [r for r in results if r["変更画素"]]
    write_json(WORK/"k06_image_audit.json", {"視点数": len(results), "比較画像数": number,
               "変更数": dict(Counter(r["種類"] for r in changed)),
               "画素が変わった視点": [r["視点"] for r in changed], "視点": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render","sheets"))
    parser.add_argument("--track", type=Path, default=TARGET/"yabitsu")
    parser.add_argument("--output", type=Path, default=TRIAL)
    parser.add_argument("--camera", nargs="+", default=())
    args = parser.parse_args()
    if args.action == "render":
        render(args.track, args.output, picked=args.camera, samples=8)
    else:
        sheets(args.output)
