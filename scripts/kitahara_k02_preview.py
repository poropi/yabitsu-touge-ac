"""宮ヶ瀬北原の試験版を撮影車・運転席・真上から描き、原寸で比較する。"""
import argparse
from fnmatch import fnmatchcase
import json
from math import atan, atan2, degrees, radians, tan
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.minoge_m05_preview import direction
from scripts.s1_uehara_preview import scene_meshes
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo, kn5_patch, s1_roadside
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height

REFERENCE = config.COMPARE_DIR / "kitahara_goal"
WORK = REFERENCE / "integrate/work"
FORMAL = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
TRIAL = WORK / "build_k02.final/yabitsu"
SIZE = (1500, 1000)
DIRECTIONS = {"f": "交差点向き", "b": "札掛向き", "L": "左", "R": "右"}
ROAD_NAMES = re.compile(r"^(?:1ROAD_s1_\d|1ROAD_kitahara_carriageway)")
HEIGHT_PHOTO = 2.50
HEIGHT_DRIVER = 1.20
DRIVER_OFFSET = 1.30
TOP_WIDTH_M = 540.
TOP_PIXELS = 1500


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def horizontal_fov(vertical, size=SIZE):
    return degrees(2 * atan(size[0] / size[1] * tan(radians(vertical) / 2)))


def centerline():
    with np.load(config.DATA_PROCESSED / "track_centerline.npz") as data:
        return data["s"], np.stack((data["x"], data["y"]), axis=1)


def at(line, station):
    s, points = line
    return np.array([np.interp(station, s, axis) for axis in points.T])


def nearest_stations(line, xy):
    s, points = line
    keep = (29400 <= s) & (s <= 29913)
    s, points = s[keep], points[keep]
    start, delta = points[:-1], np.diff(points, axis=0)
    distance = np.sum(delta**2, axis=1)
    offsets = np.asarray(xy)[:, None, :] - start
    ratio = np.clip(np.einsum("ijk,jk->ij", offsets, delta) / distance, 0, 1)
    i = np.argmin(np.sum((offsets - ratio[:, :, None] * delta)**2, axis=2), axis=1)
    return s[i] + np.diff(s)[i] * ratio[np.arange(len(xy)), i]


def photo_jobs(line, *, pilot=False):
    sources = read(REFERENCE / "work/jobs_all.json")
    if pilot:
        sources = [j for j in sources if j["name"] in ("kg_k03_R", "kg_k27_f")]
    else:
        supplement = read(WORK / "k02_approach_cameras.json")
        if len(sources) != 112 or [j["station_s"] for j in supplement] != [29413, 29443, 29473]:
            raise ValueError("撮影位置の内訳は112視点と範囲手前の3視点が必要です")
        sources += supplement
    xy = [geo.to_local(j["lat"], j["lon"]) for j in sources]
    for j, point, station in zip(sources, xy, nearest_stations(line, xy), strict=True):
        heading = DIRECTIONS[j["name"][-1]]
        north = np.asarray(geo.to_local(j["lat"] + .001, j["lon"])) - point
        grid_yaw = (j["yaw"] + degrees(atan2(*north))) % 360
        path = Path(j["photo"])
        if not path.is_absolute():
            path = WORK / path
        elif not path.is_file():
            path = REFERENCE / "sv" / path.name
        if not path.is_file():
            raise FileNotFoundError(path)
        title = f"全線 {j['station_s']:,.0f} m　{heading}　撮影車"
        if j["name"].startswith("k02_approach"):
            title = f"指定 {j['station_s']:,.0f} m　撮影 {station:,.0f} m　{heading}"
        yield {**j, "photo": str(path), "xy": list(point), "projected_station_s": float(station),
               "title": title,
               "aim": direction(grid_yaw, -j["pitch"]), "grid_yaw_deg": grid_yaw,
               "camera_fov": j.get("camera_fov_horizontal_deg", horizontal_fov(75)),
               "image_size": j.get("source_image_size", SIZE),
               "eye_height_m": HEIGHT_PHOTO, "kind": "photo"}


def driver_jobs(line):
    sources = {j["name"]: j for j in read(REFERENCE / "work/jobs_all.json")}
    for index, j in enumerate(read(REFERENCE / "work/stations.json")["stations"]):
        station = j["s"]
        forward = at(line, station + 1) - at(line, station - 1)
        forward /= np.linalg.norm(forward)
        left = np.array([-forward[1], forward[0]])
        for side, sign in (("f", 1), ("b", -1)):
            source = sources[f"kg_k{index:02}_{side}"]
            xy = at(line, station) + sign * DRIVER_OFFSET * left
            look = at(line, station + sign * 18) + sign * DRIVER_OFFSET * left - xy
            aim = [*look / np.linalg.norm(look), 0.]
            yield {"name": f"k02_driver_{index:02}_{side}", "title": f"全線 {station:,.0f} m　{DIRECTIONS[side]}　運転席",
                   "kind": "driver", "station_s": station, "projected_station_s": station, "xy": xy.tolist(),
                   "eye_height_m": HEIGHT_DRIVER, "aim": aim, "camera_fov": horizontal_fov(75),
                   "image_size": SIZE, "source_photo_name": source["name"],
                   "photo": str(REFERENCE / "sv" / Path(source["photo"]).name)}


def hidden_patterns(track):
    """試験版の描画フラグに加え、CSPで非表示のメッシュを拾う。"""
    patterns = set()
    source = (track / "extension/ext_config.ini").read_text(encoding="utf-8-sig")
    for section in re.split(r"^\[", source, flags=re.MULTILINE)[1:]:
        header, _, body = section.partition("]")
        if not header.startswith("MESH_ADJUSTMENT"):
            continue
        fields = dict(re.findall(r"^([A-Z_]+)\s*=\s*([^\r\n;]*)", body, flags=re.MULTILINE))
        if fields.get("IS_RENDERABLE", "").strip() == "0" and fields.get("ACTIVE", "1").strip() != "0":
            patterns.update(x.strip() for x in fields.get("MESHES", "").split(",") if x.strip())
    return patterns


def radius_for(file, name):
    if file == "yabitsu_horizon.kn5":
        return 10000.
    if name.startswith(("TERRAIN_FAR_", "visual_TERRAIN_FAR_", "1GRASS_track_mid_", "mtsplit_track_mid_", "lake_")):
        return 4500.
    if "treelight" in name:
        return 620.
    return 425.


def prepare(track, scratch, line, jobs, *, samples):
    center = .5 * (at(line, 29413) + at(line, 29913))
    files = s1_roadside.model_files((track / "models_s5_up.ini").read_bytes())
    parts, materials = scene_meshes(track, track, files, center, scratch, 425., radius_for=radius_for)
    hidden = hidden_patterns(track)
    literal = {p for p in hidden if "?" not in p and "*" not in p}
    wildcard = hidden - literal
    parts = [p for p in parts if p[0] not in literal and not any(fnmatchcase(p[0], pattern) for pattern in wildcard)]
    for file in {part[3][0] for part in parts}:
        with kn5_patch.open_flat(track / file) as flat:
            for _, i in (key for key in materials if key[0] == file):
                materials[file, i].update(alpha_ref=flat.alpha_ref[i], blend=flat.blend[i])

    road = Height(np.concatenate([xyz[faces] for name, xyz, faces, _, _, _ in parts if ROAD_NAMES.match(name)]))
    origin = np.r_[center, 300.]
    arrays, meshes = {}, []
    for i, (name, xyz, faces, mat, uv, normals) in enumerate(parts):
        key = f"mesh_{i:04}"
        arrays.update({key + "_xyz": (xyz - origin).astype("f4"), key + "_faces": faces,
                       key + "_uv": uv.astype("f4"), key + "_normals": normals})
        meshes.append([key, name, materials[mat]])
    np.savez(scratch / "scene.npz", **arrays)

    views = {}
    for job in jobs:
        point = job["xy"]
        surface_z = road(point)[0]
        height_source = "撮影位置または運転席直下の車道"
        if not np.isfinite(surface_z):
            surface_z = road(at(line, job["projected_station_s"]))[0]
            height_source = "撮影位置に最も近い中心線上の車道"
        if not np.isfinite(surface_z):
            raise ValueError(f"{job['name']} の車道の高さが求まりません")
        position = [*point, surface_z + job["eye_height_m"]]
        job.update(position=position, height_source=height_source, road_z_m=float(surface_z))
        views[job["name"]] = {"position": (np.asarray(position) - origin).tolist(), "aim": job["aim"],
                              "fov": job["camera_fov"], "filename": job["name"] + ".png",
                              "image_size": job.get("image_size", SIZE)}
    top = {"center_xy_m": center.tolist(), "width_m": TOP_WIDTH_M, "pixels": TOP_PIXELS}
    write_json(scratch / "scene.json", {"meshes": meshes, "views": views, "top": top,
                                       "view_size": SIZE, "samples": samples})
    return top


def render(track, output, *, pilot=False, samples=8, names=()):
    track, output = track.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    views = output / "k02_views"
    views.mkdir(exist_ok=True)
    line = centerline()
    jobs = list(photo_jobs(line, pilot=pilot and not names))
    if not pilot or names:
        jobs += list(driver_jobs(line))
    if names:
        by_name = {j["name"]: j for j in jobs}
        jobs = [by_name[name] for name in dict.fromkeys(names)]
    with TemporaryDirectory(prefix="k02_scene_", dir=output) as directory:
        scratch = Path(directory)
        top = prepare(track, scratch, line, jobs, samples=samples)
        write_json(output / "k02_cameras.json", {"track": str(track.resolve()), "jobs": jobs, "top": top})
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(Path(__file__).with_name("kitahara_k02_render.py").resolve()),
                        "--", str(scratch), str(views)], check=True)


def image_rgb(path, size=SIZE):
    with Image.open(path) as img:
        if img.size != size:
            raise ValueError(f"{path.name} が原寸 {size} ではありません: {img.size}")
        return img.convert("RGB")


def draw_notes(draw, detail, anchor, size):
    x, y = anchor
    w, h = size
    for a, b, c, d in detail.get("boxes", []):
        draw.rectangle((x+a*w, y+b*h, x+c*w, y+d*h), outline="#f64442", width=5)


def photo_sheet(output, grouped, notes):
    size = tuple(grouped[0]["image_size"])
    w, h = size
    margin, label, foot = 8, 35, 34
    canvas = Image.new("RGB", (2*w + margin, len(grouped)*(h + label + foot)), "#17191b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(config.font_file("gothic"), 22)
    for i, j in enumerate(grouped):
        y = i*(h + label + foot)
        photo = Path(j["photo"])
        render_path = output.parent / "k02_views" / (j["name"] + ".png")
        canvas.paste(image_rgb(photo, size), (0, y + label))
        canvas.paste(image_rgb(render_path, size), (w + margin, y + label))
        credit = "　©Google" if "credit" in j else ""
        photo_title = j["title"].replace("運転席", "撮影車") if j["kind"] == "driver" else j["title"]
        draw.text((12, y+2), photo_title + "　現地写真" + credit, font=font, fill="white")
        draw.text((w+margin+12, y+2), j["title"] + "　試験版", font=font, fill="white")
        detail = notes.get(j["name"], {})
        draw_notes(draw, detail, (w+margin, y+label), size)
        draw.text((12, y+h+label+1), detail.get("note", ""), font=font, fill="#ff9a93")
    canvas.save(output, quality=94, subsampling=0)


def top_sheet(output, spec, detail):
    w = spec["pixels"]
    aerial = upscaled_aerial(spec["center_xy_m"], spec["width_m"], w).convert("RGB")
    model = image_rgb(output / "k02_views/top.png", (w, w))
    page = Image.new("RGB", (3*w+16,w+74), "#17191b")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(config.font_file("gothic"), 23)
    for i,(title, image) in enumerate((("国土地理院の空中写真", aerial), ("試験版を真上から", model),
                                        ("空中写真と試験版を重ねたもの", Image.blend(aerial,model,.5)))):
        x = i*(w+8)
        page.paste(image, (x,36))
        draw.text((x+12,3), f"{title}　北が上・{spec['width_m']:g} m 四方", font=font, fill="white")
    draw_notes(draw, detail, (w+8,36), (w,w))
    draw.text((12,w+39),detail.get("note",""),font=font,fill="#ff9a93")
    page.save(output/"k02_top_compare.jpg",quality=94,subsampling=0)


def sheets(output, notes):
    spec = read(output / "k02_cameras.json")
    photos = [j for j in spec["jobs"] if j["kind"] == "photo" and not j["name"].startswith("k02_approach")]
    for i in range(0, len(photos), 4):
        photo_sheet(output / f"k02_compare_{i//4+1:02}.jpg", photos[i:i+4], notes)
    approach = [j for j in spec["jobs"] if j["name"].startswith("k02_approach")]
    if approach:
        photo_sheet(output / "k02_approach_compare.jpg", approach, notes)
    drivers = [j for j in spec["jobs"] if j["kind"] == "driver"]
    for i in range(0,len(drivers),4):
        photo_sheet(output / f"k02_drivers_{i//4+1:02}.jpg", drivers[i:i+4], notes)
    top_sheet(output, spec["top"], notes.get("top", {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot","render","sheets"))
    parser.add_argument("--track", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--camera", nargs="+", default=(),
                        help="描く視点の名前。省略時は指定されたすべての視点。")
    args = parser.parse_args()
    pilot = args.action == "pilot"
    output = args.output or (WORK/"k02_pilot" if pilot else WORK)
    if args.action in ("render","pilot"):
        render(args.track or (FORMAL if pilot else TRIAL), output,
               pilot=pilot, samples=args.samples, names=args.camera)
    if args.action in ("sheets","pilot"):
        sheets(output, read(args.notes) if args.notes else {})


if __name__ == "__main__":
    main()
