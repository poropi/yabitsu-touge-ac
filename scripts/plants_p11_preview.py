"""完成品とP11を、P10の20カメラで同じ条件から描き比べる。"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import shutil

import numpy as np
from PIL import Image

from scripts.plants_p11_build import FINAL, FORMAL, MODEL, OUTPUT
from yabitsu.kominoge_stage import write_json
from yabitsu.plants_std_preview import compare, render


def main(common_scene=None):
    old_views = OUTPUT / "work/p10_views"
    views = OUTPUT / "work/p11_views"
    p10 = json.loads((OUTPUT / "transfer_p10.json").read_text())
    p11 = json.loads((OUTPUT / "transfer_p11.json").read_text())
    if {n: row["before"] for n, row in p10.items()} != {n: row["before"] for n, row in p11.items()}:
        raise ValueError("P10比較の左画像と完成品のファイル指紋が異なります")
    jobs = json.loads((old_views / "cameras.json").read_text())
    if len(jobs) != 20 or len({job["name"] for job in jobs}) != 20:
        raise ValueError("P10と同じ20視点を特定できません")
    (views / "before").mkdir(parents=True, exist_ok=True)
    for job in jobs:
        source = old_views / "before" / f"{job['name']}.png"
        shutil.copyfile(source, views / "before" / source.name)
    niomon = jobs[1]
    width, height = niomon["size"]
    sx, sy = niomon["shift"]
    wide, tall, extra_top = 1920, height + 460, 460
    extended = {**niomon, "name": "niomon_shuro", "size": [wide, tall],
                "fov": math.degrees(2 * math.atan(wide / width * math.tan(math.radians(niomon["fov"]) / 2))),
                "shift": [.5 - width * (.5 - sx) / wide,
                          (height / 2 + sy * width + extra_top - tall / 2) / wide]}
    render(FORMAL, FINAL / "yabitsu", OUTPUT, jobs=[*jobs, extended], editions=("after",), tag="p11", common_scene=common_scene)
    (views / "cameras.json").write_bytes((old_views / "cameras.json").read_bytes())
    write_json(views / "niomon_shuro_camera.json", extended)
    with Image.open(views / "after/niomon_shuro.png") as shuro:
        shuro.save(OUTPUT / "p11_niomon_shuro.jpg", quality=95, subsampling=0)
    compare(OUTPUT, jobs, tag="p11")
    rows = []
    for i, job in enumerate(jobs, 1):
        with Image.open(views / "before" / f"{job['name']}.png") as a, Image.open(views / "after" / f"{job['name']}.png") as b:
            delta = abs(np.array(a, dtype=np.int16) - np.array(b, dtype=np.int16))
        file = OUTPUT / f"p11_compare_{i:02}.jpg"
        with Image.open(file) as pic:
            size = pic.size
        rows.append({"file": file.name, "camera": job["name"], "label": job["label"], "size": size,
                     "changed_pixels": int(np.count_nonzero(delta.max(2) >= 12))})
    write_json(OUTPUT / "work/p11_pair_check.json",
               {"trial_kn5_sha256": p11[MODEL]["after"], "baseline_kn5_sha256": p11[MODEL]["before"],
                "p10_camera_file_sha256": sha256((old_views / "cameras.json").read_bytes()).hexdigest(),
                "comparisons": rows})


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
