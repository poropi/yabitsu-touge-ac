"""現地写真・Macの完成品・K04を、撮影車と運転席から見比べる。"""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import kitahara_k02_preview as previous
from yabitsu import config
from yabitsu.kitahara_k04_layout import TARGET
from yabitsu.kominoge_stage import write_json

SIZE = (1500, 1000)
WORK = previous.WORK
CURRENT = WORK / "k04_current"
TRIAL = WORK / "k04_trial"
PILOT = ("kg_k01_f", "kg_k02_R", "kg_k04_R", "kg_k06_f", "kg_k08_R", "kg_k11_f", "kg_k13_R",
         "kg_k15_R", "kg_k17_R", "kg_k21_f", "kg_k23_L", "kg_k24_R", "kg_k25_f",
         "kg_k25_R", "kg_k26_f", "kg_k27_f", "kg_k27_L", "kg_k27_R", "k02_driver_23_b")


def render(track, output, *, picked=(), pilot=False, samples=8):
    line = previous.centerline()
    jobs = list(previous.photo_jobs(line)) + list(previous.driver_jobs(line))
    if pilot:
        picked = PILOT
    jobs = [j for j in jobs if not picked or j["name"] in picked]
    for j in jobs:
        if not j["name"].startswith("k02_approach_"):
            continue
        s = j["station_s"]
        j["title"] = f"全線 {s:,.0f} m　交差点向き"
        j["photo_station_s"] = j["projected_station_s"]
        j["photo_source_size"] = j["image_size"]
        j["image_size"] = list(SIZE)
        j["xy"] = previous.at(line, s).tolist()
        j["projected_station_s"] = s
    if picked and len(jobs) != len(set(picked)):
        raise ValueError("視点名を読み込めません")
    if pilot:
        for j in jobs:
            j["image_size"] = [750, 500]
    output.mkdir(parents=True, exist_ok=True)
    views = output / "k02_views"
    views.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="scene_") as tmp:
        tmp = Path(tmp)
        top = previous.prepare(track.resolve(), tmp, line, jobs, samples=samples)
        write_json(output / "k04_cameras.json", {"jobs": jobs, "top": top})
        runner = Path(previous.__file__).with_name("kitahara_k02_render.py")
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(runner), "--", str(tmp.resolve()), str(views.resolve())], check=True)


def read_image(path, size):
    with Image.open(path) as img:
        image = img.convert("RGB")
    return image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def compare(output, jobs, notes, current, trial, *, size=SIZE):
    w, h = size
    gutter, header, footer = 8, 36, 34
    canvas = Image.new("RGB", (3*w+2*gutter, len(jobs)*(h+header+footer)), "#1b1e20")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(config.font_file("gothic"), 22 if w >= 1000 else 19)
    for i, row in enumerate(jobs):
        name = row["name"]
        y = i*(h+header+footer)
        approach = name.startswith("k02_approach_")
        driver = row["kind"] == "driver"
        photos = [Path(row["photo"]), *(folder / "k02_views" / (name+".png") for folder in (current, trial))]
        titles = ["現地写真", "今の完成品", "作り込んだ試験版"]
        if driver:
            titles[0] += "（撮影車の高さ）"
        if approach:
            titles[0] += f"（{row['photo_station_s']:,.0f} m）"
        for j, (path, title) in enumerate(zip(photos, titles, strict=True)):
            x = j*(w+gutter)
            canvas.paste(read_image(path, size), (x,y+header))
            text = row["title"].replace("　撮影車","").replace("　運転席","")
            if j > 0:
                text += "　運転席" if driver else "　撮影車"
            draw.text((x+10,y+3), f"{text}　{title}", font=font, fill="white")
        detail = notes.get(name, {})
        previous.draw_notes(draw, detail, ((w+gutter)*2,y+header), size)
        draw.text((12,y+h+header+2), detail.get("note",""), font=font, fill="#ffa5a1")
    canvas.save(output, quality=94 if w >= 1000 else 88, subsampling=0)


def top_compare(output, spec, notes, current, trial):
    w = spec["pixels"]
    # The first panel of K02's top comparison already uses the same
    # orthorectified photo, origin, north and scale.
    with Image.open(WORK / "k02_top_compare.jpg") as page:
        aerial = page.crop((0,36,w,36+w))
    original, model = [read_image(d/"k02_views/top.png", (w,w)) for d in (current, trial)]
    page = Image.new("RGB", (4*w+24,w+74), "#1b1e20")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(config.font_file("gothic"), 23)
    for i,(label,img) in enumerate(zip(("国土地理院の空中写真","今の完成品","作り込んだ試験版","空中写真との重ね合わせ"),
                                       (aerial, original, model, Image.blend(aerial, model, .5)),strict=True)):
        x = i*(w+8)
        page.paste(img,(x,36))
        draw.text((x+12,1),f"{label}　北が上・{spec['width_m']:g} m 四方", font=font, fill="white")
    detail = notes.get("top",{})
    previous.draw_notes(draw, detail, (3*(w+8),36), (w,w))
    draw.text((12,w+39),detail.get("note",""),font=font,fill="#ffa5a1")
    page.save(output, quality=94, subsampling=0)


def sheets(current, trial, notes, *, pilot=False):
    camera = previous.read(trial/"k04_cameras.json")
    jobs = camera["jobs"]
    if pilot:
        out = trial / "review"
        out.mkdir(exist_ok=True)
    else:
        if len(jobs) != 171:
            raise ValueError(f"171視点が必要です: {len(jobs)}")
        out = WORK
    if pilot:
        groups = [jobs]
    else:
        groups = [[j for j in jobs if j["name"].startswith(prefix)] for prefix in
                  ("kg_", "k02_approach_", "k02_driver_")]
    pages = [group[i:i+4] for group in groups for i in range(0,len(group),4)]
    for i, page in enumerate(pages, 1):
        compare(out / f"k04_compare_{i:02}.jpg", page, notes, current, trial,
                size=(500,333) if pilot else SIZE)
    top_compare(out/"k04_top_compare.jpg", camera["top"], notes, current, trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "sheets"))
    parser.add_argument("--track", type=Path, default=TARGET/"yabitsu")
    parser.add_argument("--output", type=Path, default=TRIAL)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--camera", nargs="+", default=())
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if args.action == "render":
        render(args.track, args.output, picked=args.camera, pilot=args.pilot, samples=args.samples)
    else:
        sheets(CURRENT, args.output, previous.read(args.notes) if args.notes else {}, pilot=args.pilot)


if __name__ == "__main__":
    main()
