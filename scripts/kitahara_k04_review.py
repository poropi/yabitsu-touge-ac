"""原寸比較を作る前に、全視点の確認用の並びと画像の内訳を出す。"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.kitahara_k04_preview import CURRENT, SIZE, TRIAL, WORK, previous, read_image
from yabitsu import config
from yabitsu.kominoge_stage import write_json


def groups(jobs):
    for prefix, members, step in (
        ("photo", [j for j in jobs if j["name"].startswith("kg_")], 16),
        ("driver", [j for j in jobs if j["kind"] == "driver"], 16),
        ("approach", [j for j in jobs if j["name"].startswith("k02_approach_")], 4),
    ):
        for offset in range(0, len(members), step):
            yield f"{prefix}_{offset//step+1:02}", members[offset:offset+step]


def review(folder):
    spec_path = folder / "k04_cameras.json"
    if not spec_path.is_file():
        return
    jobs = previous.read(spec_path)["jobs"]
    output = folder / "review"
    output.mkdir(exist_ok=True)
    width, height = 340, 227
    header, margin = 18, 8
    font = ImageFont.truetype(config.font_file("gothic"), 14)
    for name, views in groups(jobs):
        model = [folder / "k02_views" / (j["name"]+".png") for j in views]
        if not all(p.is_file() for p in model):
            continue
        path = output / f"{name}.jpg"
        if path.exists() and path.stat().st_mtime_ns > max(p.stat().st_mtime_ns for p in model):
            continue
        # Above each pair is the position and direction. The photo is above
        # the model. Full-size pages also include the current track.
        cols = 4
        rows = (len(views)+cols-1)//cols
        page = Image.new("RGB", (cols*(width+margin), rows*(height*2+header+margin)), "#111316")
        draw = ImageDraw.Draw(page)
        for i, (j, model_path) in enumerate(zip(views, model, strict=True)):
            x, y = (i%cols)*(width+margin), (i//cols)*(height*2+header+margin)
            prefix = j["name"].removeprefix("kg_").removeprefix("k02_driver_")
            draw.text((x+4,y+1),prefix+"　"+j["title"],font=font,fill="white")
            page.paste(read_image(Path(j["photo"]),(width,height)),(x,y+header))
            page.paste(read_image(model_path,(width,height)),(x,y+header+height))
        page.save(path,quality=90)
        print(path.name, len(views), flush=True)


def verify_images(folder, output):
    jobs = previous.read(folder / "k04_cameras.json")["jobs"]
    formal = {p["name"]: p for p in previous.read(CURRENT / "k02_cameras.json")["jobs"]}
    exact_approach = previous.read(WORK / "k04_current_approach/k04_cameras.json")["jobs"]
    formal.update({p["name"]: p for p in exact_approach})
    total, changed = Counter(), Counter()
    for job in jobs:
        key = job["name"]
        old = formal[key]
        for prop in ("position","camera_fov","aim","eye_height_m"):
            np.testing.assert_allclose(job[prop],old[prop],rtol=0.,atol=1e-8)
        paths = [p / "k02_views" / (key+".png") for p in (CURRENT,folder)]
        panels = []
        for path in paths:
            with Image.open(path) as img:
                assert img.size == SIZE, (path,img.size)
                panels.append(np.asarray(img.convert("RGB")))
        kind = "approach" if key.startswith("k02_approach_") else job["kind"]
        total[kind] += 1
        changed[kind] += int(np.any(panels[0] != panels[1]))
    assert total == {"photo":112,"driver":56,"approach":3}
    files = sorted(WORK.glob("k04_compare_[0-9][0-9].jpg"))
    assert len(files) == 43
    for i, file in enumerate(files):
        with Image.open(file) as page:
            assert page.size == (4516,1070*(3 if i == 28 else 4)), (file,page.size)
            page.verify()
    with Image.open(WORK/"k04_top_compare.jpg") as page:
        assert page.size == (6024,1574)
        page.verify()
    write_json(output, {"views":dict(total),"views_with_any_pixel_difference":dict(changed),
                        "comparison_sheets":len(files),"tile_size":SIZE})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("review","verify"))
    parser.add_argument("--output",type=Path,default=TRIAL)
    options=parser.parse_args()
    if options.action == "review":
        review(options.output)
    else:
        verify_images(options.output,WORK/"k04_image_audit.json")
