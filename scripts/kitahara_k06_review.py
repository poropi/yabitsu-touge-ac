"""K06の目視用に、全景と原寸で差が大きい区画を各視点から抜き出す。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.kitahara_k06_preview import K05_IMAGES, SIZE, TRIAL, WORK, previous, read_image
from yabitsu import config


def detail_rect(old, new, size):
    delta = np.abs(np.asarray(old, dtype=np.int16) - np.asarray(new, dtype=np.int16)).max(2)
    # Prefer contiguous visible changes over isolated sub-pixel edge changes.
    prefix = np.pad(np.minimum(delta, 100).astype(np.int64), ((1,0),(1,0))).cumsum(0).cumsum(1)
    w, h = size
    scores = prefix[h:,w:] - prefix[:-h,w:] - prefix[h:,:-w] + prefix[:-h,:-w]
    y,x = np.unravel_index(np.argmax(scores), scores.shape)
    return int(x), int(y), int(x+w), int(y+h)


def review(folder, *, compare=K05_IMAGES, only=None):
    jobs = previous.read(folder/"k04_cameras.json")["jobs"]
    groups = [[j for j in jobs if j["name"].startswith(prefix)] for prefix in ("kg_", "k02_approach_", "k02_driver_")]
    pages = [group[i:i+4] for group in groups for i in range(0,len(group),4)]
    dest = WORK/"k06_review" if compare == K05_IMAGES else WORK/"k06_review_optimization"
    dest.mkdir(exist_ok=True)
    font = ImageFont.truetype(config.font_file("gothic"), 16)
    for i, jobs in enumerate(pages,1):
        if only and i not in only:
            continue
        output = dest/f"全景_{i:02}.jpg"
        detail = dest/f"原寸_{i:02}.jpg"
        paths = [folder/"k02_views"/(j["name"]+".png") for j in jobs]
        before = [compare/"k02_views"/p.name for p in paths]
        if not all(p.exists() for p in paths+before):
            continue
        if output.exists() and detail.exists() and min(output.stat().st_mtime_ns, detail.stat().st_mtime_ns) > max(p.stat().st_mtime_ns for p in paths+before):
            continue
        w,h = 480,320
        full = Image.new("RGB",(3*w,(h+24)*len(jobs)))
        zoom = Image.new("RGB",(3*w,(h+24)*len(jobs)))
        for row, (job, prior_path, path) in enumerate(zip(jobs,before,paths,strict=True)):
            photo = read_image(Path(job["photo"]), SIZE)
            old, new = previous.image_rgb(prior_path), previous.image_rgb(path)
            rect = detail_rect(old,new,(w,h))
            for col,(title,img) in enumerate(zip(("現地", "K05" if compare==K05_IMAGES else "軽量化前", "K06"),(photo,old,new),strict=True)):
                x,y = col*w,row*(h+24)
                for page,frame in ((full,img.resize((w,h), Image.Resampling.LANCZOS)), (zoom,img.crop(rect))):
                    page.paste(frame,(x,y+24))
                    ImageDraw.Draw(page).text((x+3,y+2),job["title"]+"　"+title,font=font,fill="white")
        full.save(output,quality=91)
        zoom.save(detail,quality=94)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=TRIAL)
    p.add_argument("--compare",type=Path,default=K05_IMAGES)
    p.add_argument("--pages",type=int,nargs="+")
    args = p.parse_args()
    review(args.folder,compare=args.compare,only=args.pages)
