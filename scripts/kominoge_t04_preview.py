"""Read back the T04 KN5 and compare ten unchanged views and the T03 reference views."""
import argparse
from io import BytesIO
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.kominoge_t02_preview import load_cameras, prepare, shape_checks, SHOTS
from yabitsu import ailine, config, kn5_patch, s1_roadside
from yabitsu.kominoge_split import SURVEY
from yabitsu.kominoge_stage import MAIN, MODEL, REFERENCE, WORK, write_json
from yabitsu.kominoge_t04_placement import AROUND, origin, read
from yabitsu.kominoge_t04_stage import T02B

DETAILS = [
    ("shrine_front", "西の祠"),
    ("house_east_s", "東の紫の平屋"),
    ("wall_east", "東の自然石の石垣"),
    ("farm_ne", "北の温室とすだれ小屋"),
    ("s52_up", "南の白い板張りの家"),
    ("s52_w", "南西の赤い屋根の家"),
    ("farm_beds", "東の畝と支柱"),
]


def details():
    path = REFERENCE / "around/work/t03_shots.json"
    sources = {row["id"]: row for row in read(path)}
    datum = np.r_[origin(), read(AROUND)["origin"]["ground_altitude_reference_m"]]
    jobs = []
    for key, title in DETAILS:
        row = sources[key]
        frame = row["t01_frame"]
        ratio = row["width"] / row["height"]
        vertical = math.radians(row["vertical_fov_deg"])
        jobs.append({"name": key, "title": title, "position": (datum+frame["position_enu_m"]).tolist(),
                     "aim": frame["forward"], "camera_up": frame["up"],
                     "fov": math.degrees(2 * math.atan(ratio * math.tan(vertical/2))),
                     "photo": str(REFERENCE / "around/sv" / row["file"]), "panoid": row["panoid"]})
    return jobs


def load_jobs(track):
    original = read(T02B / "comparison_t02b.json")
    old = load_cameras(T02B / "yabitsu")
    current = load_cameras(track)
    if old != original["cameras"] or old != current:
        raise ValueError("T02bの比較カメラと差があります")
    geometry = shape_checks(track)
    if geometry != original["geometry"]:
        raise ValueError("車道または島の輪郭が変わりました")
    return [*current, *details()], geometry


def normals(scratch, path):
    spec = read(scratch / "scene.json")
    with kn5_patch.open_flat(path) as flat:
        by_name = {name: i for i, name in enumerate(flat.materials) if name.startswith("t04_")}
        for _, _, meta in spec["meshes"]:
            index = by_name.get(meta["name"])
            if index is None:
                continue
            meta["alpha_ref"] = flat.alpha_ref[index]
            meta["blend"] = bool(flat.blend[index])
            name = flat.normal_textures[index]
            if name:
                lo, hi = flat.texture_ranges[name]
                filename = Path(name).with_suffix(".png").name
                if not (scratch / filename).is_file():
                    with Image.open(BytesIO(flat.data[lo:hi])) as image:
                        image.save(scratch / filename)
                meta["normal_texture"] = filename
    write_json(scratch / "scene.json", spec)


def driver_views(track):
    lane = ailine.read_fast_lane(track / "s1_down/ai/fast_lane.ai")
    points = kn5_patch.world_vertices(lane["pos"])
    jobs = []
    for name, north, advance in (("t04b_driver_approach", -2238.4, 9.), ("t04b_driver_near", -2250., 7.)):
        index = np.argmin(np.linalg.norm(points[:, :2] - [1048., north], axis=1))
        look = np.argmin(abs(lane["length"] - lane["length"][index] - advance))
        xy = points[index, :2]
        patches, = s1_roadside.read_ground(track, [MAIN, MODEL], [xy], radius=2.)
        road = [p for p in patches if p.carriageway or p.node.startswith("1ROAD_kominoge_")]
        elevation, _ = s1_roadside.highest_ground(road, xy)
        position = np.r_[xy, elevation+1.20]
        vector = points[look] - position
        if vector[1] >= 0 or not -2270 < points[look, 1] < -2238:
            raise ValueError("確認用の運転席が下りレーンを向いていません")
        jobs.append({"name": name, "position": position.tolist(), "aim": vector.tolist(), "fov": 65.})
    return jobs


def render(stage, jobs, calibration, geometry, prefix="t04", *, extra=()):
    track = stage / "yabitsu"
    output = stage / "views"
    output.mkdir(exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        draw_jobs = [*jobs, *extra]
        if prefix == "t04b":
            first = ["wall_east", "torii_up_near", "farm_ne"]
            draw_jobs.sort(key=lambda job: first.index(job["name"]) if job["name"] in first else len(first))
        square = prepare(track, calibration, draw_jobs, scratch)
        normals(scratch, track / MODEL)
        draw_start = perf_counter()
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(config.PROJECT_ROOT / "blender_scripts/render_kominoge_t02.py"),
                        "--", str(scratch), str(output)], check=True)
    write_json(stage / f"comparison_{prefix}.json", {"geometry": geometry, "cameras": jobs,
                                               "extra_driver_views": list(extra),
                                               "top_size_m": square, "preparation_seconds": draw_start-start,
                                               "render_seconds": perf_counter()-draw_start})


def top_images(stage, calibration, notes, prefix="t04"):
    with Image.open(REFERENCE / "user_aerial.png") as source:
        ref = source.convert("RGB")
    with Image.open(stage / "views/top.png") as source:
        top = source.convert("RGB")
    square = read(stage / f"comparison_{prefix}.json")["top_size_m"]
    matrix = np.asarray(calibration["pixel_to_local"])
    scale = top.width / square
    w, h = ref.size
    sx, sy = matrix[0, 0] * scale, -matrix[1, 1] * scale
    top = top.transform(ref.size, Image.Transform.AFFINE,
                        (sx, 0., (top.width - sx * w) / 2, 0., sy, (top.height - sy * h) / 2),
                        Image.Resampling.BICUBIC)
    Image.blend(ref, top, .48).save(stage / f"views/{prefix}_aerial_overlay.jpg", quality=94)
    caption = notes.get("note", "")
    comparison = Image.new("RGB", (w * 2, h + 88), "#191c1e")
    pen = ImageDraw.Draw(comparison)
    font = ImageFont.truetype(config.font_file("gothic"), 25)
    pen.text((14, 6), "航空写真", fill="white", font=font)
    pen.text((w + 14, 6), "試験版を真上から", fill="white", font=font)
    comparison.paste(ref, (0, 42))
    comparison.paste(top, (w, 42))
    for box in notes.get("boxes", []):
        rect = (w + box[0]*w, 42 + box[1]*h, w + box[2]*w, 42 + box[3]*h)
        pen.rectangle(rect, outline="#ff534c", width=3)
    pen.text((14, h + 51), caption, fill="#ff9d94", font=font)
    comparison.save(WORK / f"{prefix}_top_compare.jpg", quality=94)


def street_images(jobs, views, notes, prefix="t04"):
    width, height = 500, 333
    pair_width, pair_height = width*2 + 15, height + 63
    canvas = Image.new("RGB", (pair_width*2 + 14, pair_height*math.ceil(len(jobs)/2) + 58), "#191c1e")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(config.font_file("gothic"), 18)
    small = ImageFont.truetype(config.font_file("gothic"), 16)
    pen.text((12, 12), "小蓑毛　左は現地の写真、右は試験版。赤枠は写真と差が残る箇所。", fill="white", font=font)
    for i, job in enumerate(jobs):
        name = SHOTS[i] if i < len(SHOTS) else job["title"]
        x = 7 + pair_width * (i % 2)
        y = 47 + pair_height * (i // 2)
        pen.text((x, y), name, fill="white", font=font)
        y += 25
        for side, path in enumerate((Path(job["photo"]), views / f"{job['name']}.png")):
            with Image.open(path) as im:
                canvas.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS),
                             (x + side*(width+3), y))
        detail = notes.get(job["name"], {})
        for l, t, r, b in detail.get("boxes", []):
            right = x + width + 3
            pen.rectangle((right + l*width, y + t*height, right + r*width, y + b*height),
                          outline="#ff534c", width=3)
        pen.text((x, y+height+3), detail.get("note", ""), fill="#ff9d94", font=small)
    canvas.save(WORK / f"{prefix}_sv_compare.jpg", quality=94, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--prefix", choices=("t04", "t04b"), default="t04")
    parser.add_argument("--views", nargs="+", help="Render selected views for a local check")
    args = parser.parse_args()
    stage = args.stage.resolve()
    jobs, geometry = load_jobs(stage / "yabitsu")
    calibration = read(SURVEY)["calibration"]
    if args.prefix == "t04b":
        from yabitsu.kominoge_t04b_stage import T04
        baseline = read(T04 / "comparison_t04.json")
        if jobs != baseline["cameras"] or geometry != baseline["geometry"]:
            raise ValueError("T04の全17視点、道または島と一致しません")
    if args.render:
        selected = jobs if args.views is None else [j for j in jobs if j["name"] in args.views]
        extra = driver_views(stage / "yabitsu") if args.prefix == "t04b" and args.views is None else ()
        render(stage, selected, calibration, geometry, args.prefix, extra=extra)
    if args.notes:
        notes = read(args.notes)
        top_images(stage, calibration, notes["top"], args.prefix)
        street_images(jobs, stage / "views", notes["street"], args.prefix)


if __name__ == "__main__":
    main()
