"""K04と同じ視点でK05を描き、現地写真と両版の比較を作る。"""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.kitahara_k04_preview import SIZE, TRIAL as K04_VIEWS, WORK, previous, read_image, render
from yabitsu import config
from yabitsu.kominoge_stage import write_json
from .kitahara_k05_build import TARGET

TRIAL = WORK / "k05_trial"
OLD_DRUM = WORK / "k04_drum/k02_views"


def old_view(name):
    final_edit = OLD_DRUM / (name + ".png")
    return final_edit if final_edit.is_file() else K04_VIEWS / "k02_views" / (name + ".png")


def audit_camera(a, b):
    for key in ("position", "aim", "camera_fov", "eye_height_m"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-8, rtol=0.)
    assert a["image_size"] == b["image_size"] == list(SIZE)


def sheets(folder):
    camera = previous.read(folder / "k04_cameras.json")
    original = previous.read(K04_VIEWS / "k04_cameras.json")
    assert camera["top"] == original["top"]
    prior = {job["name"]: job for job in original["jobs"]}
    jobs = camera["jobs"]
    counts, changed, results = Counter(), Counter(), []
    views = folder / "k02_views"
    groups = [[j for j in jobs if j["name"].startswith(prefix)] for prefix in ("kg_", "k02_approach_", "k02_driver_")]
    assert list(map(len, groups)) == [112, 3, 56]
    font = ImageFont.truetype(config.font_file("gothic"), 22)
    w, h = SIZE
    number = 0
    for group in groups:
        for i in range(0, len(group), 4):
            number += 1
            rows = group[i:i+4]
            page = Image.new("RGB", (3*w+16, len(rows)*(h+42)), "#1b1e20")
            draw = ImageDraw.Draw(page)
            for index, job in enumerate(rows):
                name = job["name"]
                audit_camera(job, prior[name])
                kind = "入口手前" if name.startswith("k02_approach") else "運転席" if job["kind"] == "driver" else "撮影車"
                images = [read_image(Path(job["photo"]), SIZE),
                          previous.image_rgb(old_view(name)), previous.image_rgb(views / (name+".png"))]
                delta = np.asarray(images[1], dtype=np.int16) - np.asarray(images[2], dtype=np.int16)
                pixel_count = int(np.any(delta, axis=2).sum())
                counts[kind] += 1
                changed[kind] += bool(pixel_count)
                results.append({"視点": name, "位置": job["title"], "種類": kind, "比較画像": number,
                                "変更画素": pixel_count, "平均色差": float(np.abs(delta).mean()),
                                "色差12以上の画素": int((np.abs(delta).max(2) >= 12).sum())})
                for col, (title, image) in enumerate(zip(("現地写真", "K04", "K05"), images, strict=True)):
                    x, y = col*(w+8), index*(h+42)
                    if col == 0 and kind == "運転席":
                        title += "（撮影車の高さ）"
                    if col == 0 and kind == "入口手前":
                        title += f"（{job['photo_station_s']:,.0f} m）"
                    page.paste(image, (x,y+39))
                    draw.text((x+10,y+5), f"{job['title']}　{title}", font=font, fill="white")
            path = WORK / f"k05_compare_{number:02}.jpg"
            page.save(path, quality=93, subsampling=0)
            with Image.open(path) as check:
                assert check.size == page.size
                check.verify()
    assert number == 43
    with Image.open(WORK/"k02_top_compare.jpg") as aerial:
        photo = aerial.crop((0,36,w,36+w))
    top = previous.image_rgb(views/"top.png", (w,w))
    page = Image.new("RGB", (4*w+24,w+42), "#1b1e20")
    draw = ImageDraw.Draw(page)
    for i, (label, panel) in enumerate(zip(
            ("国土地理院の空中写真", "K04", "K05", "空中写真とK05の重ね合わせ"),
            (photo, previous.image_rgb(old_view("top"), (w,w)), top, Image.blend(photo,top,.5)), strict=True)):
        page.paste(panel, (i*(w+8),39))
        draw.text((i*(w+8)+9,6), label, font=font, fill="white")
    page.save(WORK/"k05_top_compare.jpg", quality=93, subsampling=0)
    write_json(WORK/"k05_image_audit.json", {
        "視点数": dict(counts), "画素が変わった視点数": dict(changed), "比較画像数": number,
        "画素が変わった視点": [row["視点"] for row in results if row["変更画素"]], "視点": results,
    })


def merge_rendered_subset(folder, revised, selection):
    full = previous.read(folder/"k04_cameras.json")
    partial = previous.read(revised/"k04_cameras.json")
    assert full["top"] == partial["top"]
    originals = {j["name"]: j for j in full["jobs"]}
    assert set(selection) == {j["name"] for j in partial["jobs"]}
    assert len(full["jobs"]) == 171
    for job in partial["jobs"]:
        audit_camera(job, originals[job["name"]])
    for name in [*selection, "top"]:
        path = revised/"k02_views"/(name+".png")
        previous.image_rgb(path, SIZE if name != "top" else (1500,1500))
        temp = folder/"k02_views"/(name+".png.tmp")
        shutil.copyfile(path, temp)
        temp.replace(temp.with_suffix(""))


def review_pages(folder):
    camera = previous.read(folder / "k04_cameras.json")
    views = folder / "k02_views"
    output = folder / "review"
    output.mkdir(exist_ok=True)
    w, h = 340, 227
    font = ImageFont.truetype(config.font_file("gothic"), 14)
    jobs = camera["jobs"]
    for i in range(0,len(jobs),8):
        rows = jobs[i:i+8]
        dest = output / f"k05_review_{i//8+1:02}.jpg"
        paths = [views/(j["name"]+".png") for j in rows]
        if not all(p.is_file() for p in paths):
            continue
        if dest.exists() and dest.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in paths):
            continue
        page = Image.new("RGB", (w*4+24,(h*2+31)*((len(rows)+3)//4)), "#1b1e20")
        draw = ImageDraw.Draw(page)
        for j, job in enumerate(rows):
            name = job["name"]
            x, y = j%4*(w+6),j//4*(h*2+31)
            draw.text((x+3,y+3), job["title"]+f"　{name.removeprefix('kg_').removeprefix('k02_driver_')}",
                      font=font, fill="white")
            page.paste(read_image(old_view(name),(w,h)),(x,y+23))
            page.paste(read_image(views/(name+".png"),(w,h)),(x,y+23+h))
        page.save(dest,quality=91)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("render", "sheets", "review"))
    p.add_argument("--track", type=Path, default=TARGET/"yabitsu")
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--camera", nargs="+", default=())
    args = p.parse_args()
    if args.action == "render":
        render(args.track, args.output, picked=args.camera, samples=8)
    elif args.action == "sheets":
        sheets(args.output)
    else:
        review_pages(args.output)
