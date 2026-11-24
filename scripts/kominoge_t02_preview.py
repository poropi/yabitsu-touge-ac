"""Render and compare the actual T02 trial meshes against the eleven requested views."""
import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely
from shapely.geometry import LineString, Polygon

from scripts.s1_uehara_preview import scene_meshes
from yabitsu import config, geo, kn5_patch, s1_roadside
from yabitsu.kominoge_split import SURVEY, load_features
from yabitsu.kominoge_stage import MAIN, MODEL, REFERENCE, WORK, write_json

SHOTS = ("南の遠方から", "南の中ほどから", "南の島の手前から", "島の西から",
         "島の北西から", "北の島の手前から", "北の中ほどから", "北の遠方から",
         "島の東から", "島の南東から")


def load_cameras(track):
    jobs = json.loads((REFERENCE / "work/jobs_before.json").read_text(encoding="utf-8"))
    points = [np.asarray(geo.to_local(j["lat"], j["lon"])) for j in jobs]
    grounds = s1_roadside.read_ground(track, [MAIN, MODEL], points, radius=2.)
    for j, p, patches in zip(jobs, points, grounds, strict=True):
        eligible = [patch for patch in patches if patch.carriageway or
                    patch.node.startswith(("1ROAD_kominoge", "1ROAD_s1_"))]
        try:
            z, name = s1_roadside.highest_ground(eligible, p)
        except ValueError:
            z, name = s1_roadside.highest_ground([part for part in patches if not part.wall], p)
        yaw, pitch = np.radians([j["yaw"], j.get("pitch", 0.)])
        h = j.get("eye_height", 2.5)
        j.update(position=[*p, z + h], ground=name, camera_height_m=h,
                 aim=[math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    return jobs


def prepare(track, image, jobs, scratch):
    a = np.asarray(image["pixel_to_local"])
    w, h = image["image_size_px"]
    xy = a @ [w / 2, h / 2, 1.]
    origin = np.r_[xy, 232.]
    square = float(2 * math.ceil(max(w * a[0, 0], h * abs(a[1, 1])) / 2))
    files = s1_roadside.model_files((track / "models_s1_up.ini").read_bytes())
    def radius_for(file, name):
        if file == "yabitsu_horizon.kn5":
            return 27000.
        if name.startswith(("TERRAIN_FAR_", "1GRASS_track_mid_", "mtsplit_track_mid_")):
            return 6800.
        return 255.

    parts, mats = scene_meshes(track, track, files, xy, scratch, 255., radius_for=radius_for)
    arrays, meta = {}, []
    for i, (name, xyz, faces, mat, uv, normals) in enumerate(parts):
        if not len(faces):
            continue
        key = f"mesh_{i:04}"
        triangle = xyz[faces].astype(float)
        keep = np.linalg.norm(np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]), axis=1) > 1e-9
        if not keep.any():
            continue
        used, remap = np.unique(faces[keep].ravel(), return_inverse=True)
        arrays.update({f"{key}_xyz": (xyz[used] - origin).astype("f4"), f"{key}_faces": remap.reshape(-1, 3),
                       f"{key}_uv": uv[used], f"{key}_normals": normals[used]})
        meta.append([key, name, mats[mat]])
    np.savez(scratch / "scene.npz", **arrays)
    views = {j["name"]: {"position": (np.asarray(j["position"]) - origin).tolist(), "aim": j["aim"],
                         "fov": j.get("fov", 98.), "filename": f"{j['name']}.png"} for j in jobs}
    for job in jobs:
        if "camera_up" in job:
            views[job["name"]]["camera_up"] = job["camera_up"]
    write_json(scratch / "scene.json", {"meshes": meta, "views": views, "top_size_m": square})
    return square


def top_images(aerial, render, calibration, square, prefix="t02"):
    ref = Image.open(aerial).convert("RGB")
    top = Image.open(render).convert("RGB")
    matrix = np.asarray(calibration["pixel_to_local"])
    scale = top.width / square
    w, h = ref.size
    span_x, span_y = matrix[0, 0] * scale, -matrix[1, 1] * scale
    # The rendered square is centered on the user's frame in coordinates.
    top = top.transform(ref.size, Image.Transform.AFFINE,
                        (span_x, 0., (top.width - span_x * w) / 2,
                         0., span_y, (top.height - span_y * h) / 2),
                        Image.Resampling.BICUBIC)
    font = ImageFont.truetype(config.font_file("gothic"), 29)
    comparison = Image.new("RGB", (w * 2, h + 46), "#191c1e")
    pen = ImageDraw.Draw(comparison)
    for i, (title, image) in enumerate((("お預かりした航空写真", ref), ("試験版を真上から", top))):
        pen.text((i * w + 14, 7), title, fill="white", font=font)
        comparison.paste(image, (i * w, 46))
    comparison.save(WORK / f"{prefix}_top_compare.jpg", quality=94)
    overlay = Image.blend(ref, top, .48)
    pen = ImageDraw.Draw(overlay)
    pen.rectangle((14, 14, 354, 61), fill="#191c1e")
    pen.text((23, 18), "航空写真と試験版", fill="white", font=font)
    overlay.save(WORK / f"{prefix}_top_overlay.jpg", quality=94)


def street_images(jobs, views, prefix="t02"):
    width, height, title = 750, 500, 28
    output = Image.new("RGB", (width * 2, (height + title) * len(jobs)), "#191c1e")
    font = ImageFont.truetype(config.font_file("gothic"), 18)
    pen = ImageDraw.Draw(output)
    for i, (j, name) in enumerate(zip(jobs, SHOTS, strict=True)):
        y = i * (height + title)
        for side, (label, path) in enumerate((("現地の写真", Path(j["photo"])),
                                              ("試験版", views / f"{j['name']}.png"))):
            x = width * side
            pen.text((x + 10, y + 4), f"{name}　{label}", fill="white", font=font)
            with Image.open(path) as im:
                output.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (x, y + title))
    output.save(WORK / f"{prefix}_sv_compare.jpg", quality=93)


def line_samples(line, *, every=.2):
    return shapely.line_interpolate_point(line, np.linspace(0., line.length, max(2, math.ceil(line.length / every))))


def errors(expected, actual):
    d = shapely.distance(line_samples(expected), actual)
    return {"median_m": float(np.median(d)), "max_m": float(d.max()), "samples": len(d)}


def shape_checks(track):
    features = load_features()
    surface = []
    with kn5_patch.open_flat(track / MODEL) as flat:
        for mesh in flat.nodes.values():
            if mesh.name.startswith("1ROAD_kominoge") and not mesh.name.startswith(("1ROAD_kominoge_shoulder", "1ROAD_kominoge_green")):
                v, f = mesh.mesh(flat.data)
                surface.append(shapely.polygons(kn5_patch.world_vertices(v)[f, :2]))
        v, _ = flat.nodes["kominoge_curb"].mesh(flat.data)
        built_island = Polygon(kn5_patch.world_vertices(v)[::2, :2])
    built_surface = shapely.union_all(np.concatenate(surface), grid_size=.001)
    built_outside = max(shapely.get_parts(built_surface), key=shapely.area).exterior
    target_island = Polygon(features["island"])
    return {"island_ref_to_model": errors(target_island.exterior, built_island.exterior),
            "island_model_to_ref": errors(built_island.exterior, target_island.exterior),
            "west_road_edge_ref_to_model": errors(LineString(features["road_west_edge"]), built_outside),
            "east_road_edge_ref_to_model": errors(LineString(features["road_east_edge"]), built_outside)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--t02-baseline", type=Path)
    args = parser.parse_args()
    stage = args.stage.resolve()
    track = stage / "yabitsu"
    start = perf_counter()
    jobs = load_cameras(track)
    prefix = "t02"
    if args.t02_baseline:
        original = json.loads((args.t02_baseline / "comparison_t02.json").read_text(encoding="utf-8"))
        if jobs != original["cameras"]:
            raise ValueError("T02と描画視点が違います")
        if shape_checks(track) != original["geometry"]:
            raise ValueError("T02と島か車道の輪郭が違います")
        prefix = "t02b"
    data = json.loads(SURVEY.read_text(encoding="utf-8"))
    views = stage / "views"
    views.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        square = prepare(track, data["calibration"], jobs, scratch)
        prep_time = perf_counter() - start
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(config.PROJECT_ROOT / "blender_scripts/render_kominoge_t02.py"),
                        "--", str(scratch), str(views)], check=True)
        render_time = perf_counter() - start - prep_time
    top_images(REFERENCE / "user_aerial.png", views / "top.png", data["calibration"], square, prefix)
    street_images(jobs, views, prefix)
    write_json(stage / f"comparison_{prefix}.json", {"geometry": shape_checks(track), "cameras": jobs,
                                               "preparation_seconds": prep_time, "render_seconds": render_time})
    print(f"比較画像を保存しました {WORK}")


if __name__ == "__main__":
    main()
