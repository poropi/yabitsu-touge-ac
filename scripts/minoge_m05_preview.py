"""Render and compare the Minoge M05 trial without accessing the game PC."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely

from scripts import minoge_m02_preview as preview
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo, kn5_patch
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import REFERENCE, WORK, Ground, Layout
from yabitsu.minoge_m02_stage import MODEL
from yabitsu.minoge_m04_stage import BASELINE


SIZE = (1500, 1000)
TOP_SIZE = 400.
DEFAULT_CAMERA_HEIGHT = 2.10


def direction(degrees, tilt=0.):
    yaw, pitch = np.radians([degrees, tilt])
    return [math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)]


def horizontal_fov(vertical):
    return math.degrees(2 * math.atan(SIZE[0] / SIZE[1] * math.tan(math.radians(vertical) / 2)))


def ground_cameras(ground):
    layout = ground.layout
    photos = preview.read(REFERENCE / "work/jobs_all.json")
    capture = WORK / "m05_photo_positions.json"
    captured = {row["id"]: row for row in preview.read(capture)} if capture.is_file() else {}
    measured = preview.read(REFERENCE / "around/work/m03_compare_camera_measure.json")
    fresh_measurements = WORK / "m05_photo_heights.json"
    if fresh_measurements.is_file():
        measured.update(preview.read(fresh_measurements))
    candidates = []
    for row in photos:
        xy = np.asarray(geo.to_local(row["lat"], row["lon"]))
        candidates.append((row, xy))
    for index, station in enumerate(np.linspace(*layout.spec["scope_s2_m"], 21)):
        center = layout.at(station)[0]
        left, right = layout.at([station - 1., station + 1.])
        bearing = math.degrees(math.atan2(*(right - left))) % 360.
        for marker, sign, label in (("f", 1, "上り"), ("b", -1, "下り")):
            base_name = f"m05_{index:02}_{marker}"
            angle = (bearing + (0. if sign == 1 else 180.)) % 360.
            local = captured.get(base_name)
            if local:
                photo_xy = np.asarray(geo.to_local(local["lat"], local["lon"]))
                saved = WORK / "m05_photos" / local["file"]
                source = {"photo": str(saved), "sv_url": local["url"], "panoid": local["panoid"],
                          "yaw": local["heading"], "fov": horizontal_fov(local["vertical_fov_deg"])}
            else:
                source, photo_xy = min(
                    candidates,
                    key=lambda point: np.linalg.norm(center - point[1])
                    + .65 * abs((point[0]["yaw"] - angle + 180) % 360 - 180),
                )
            offset = float(np.linalg.norm(center - photo_xy))
            sample = measured.get(source["panoid"], {}).get("road_plane_vertical_m")
            valid = sample is not None and 1.5 < sample < 2.8
            eye = float(sample) if valid else DEFAULT_CAMERA_HEIGHT
            for camera, height, lateral, title in (("driver", 1.20, 1.22 * sign, "運転席"),
                                                     ("photo", eye, 0., "撮影車")):
                xy = layout.at(station, lateral)[0]
                z = ground.road_z(xy[None])[0]
                yield {"name": f"{base_name}_{camera}", "title": f"通算 {layout.s0 + station:.0f} m　{label}　{title}",
                       "aim": direction(angle, -1.6 if camera == "driver" else 0.),
                       "position": [*xy, z + height], "fov": float(source["fov"]),
                       "photo": source["photo"], "photo_url": source["sv_url"],
                       "photo_offset_m": offset, "eye_height_m": height, "camera_height_from_photo": valid,
                       "station_s2_m": float(station)}


def detailed(ground, track):
    camera_rows = preview.read(REFERENCE / "facilities/work/m01_calibration.json")["cameras"]
    origin = np.r_[geo.to_local(35.41571, 139.2285), 318.4854]
    with kn5_patch.open_flat(track / MODEL) as flat:
        triangles = []
        for name, node in flat.nodes.items():
            if name.startswith(("1ROAD_m05_yard", "1ROAD_m06_yard")):
                vertices, faces = node.mesh(flat.data)
                triangles.append(kn5_patch.world_vertices(vertices)[faces])
    yard = Height(np.concatenate(triangles))
    choices = {
        "terminal_inside": "広場の中から　トイレ・石灯籠側",
        "terminal_reverse": "広場の中から　山側の奥",
        "shop_inside": "広場の中から　商店側",
        "shelter_front": "広場の中から　折り返し場の西側",
        "return_bus": "道路側から　バスと広場",
        "bridge_w": "蓑毛橋から　西と沢",
        "bridge_e": "蓑毛橋から　東と沢",
        "statue_return": "少年像と石垣",
        "nio_summer": "仁王門と右奥の家",
    }
    inside = origin[:2] + camera_rows["terminal_inside"]["position"][:2]
    bridge = ground.layout.at([111.0])[0]
    for key, title in choices.items():
        row = camera_rows[key]
        location = origin + row["position"]
        view_aim = row["forward"]
        if key in {"shop_inside", "shelter_front", "terminal_inside", "terminal_reverse"}:
            # Keep all the survey viewpoints inside the paved court.
            xy = location[:2] if np.isfinite(yard(location[None, :2])[0]) else inside
            location = np.r_[xy, yard(xy[None])[0] + 1.65]
        elif key.startswith("bridge_"):
            location = np.r_[bridge, ground.road_z(bridge[None])[0] + 2.10]
        yield {"name": "m05_" + key, "title": title, "position": location.tolist(),
               "aim": view_aim, "fov": horizontal_fov(row["vertical_fov_deg"]),
               "photo": str(REFERENCE / "facilities/sv" / Path(row["file"]).name), "photo_url": row["url"],
               "eye_height_m": 1.65 if key.startswith("terminal") else None}
    shots = preview.read(REFERENCE / "around/work/m03_shots.json")
    wall = next(row for row in shots if row["id"] == "m080_right")
    wall_xy = np.asarray(geo.to_local(wall["lat"], wall["lon"]))
    z = ground.road_z(wall_xy[None])[0]
    yield {"name": "m05_south_wall", "title": "坂の石積みの正面",
           "position": [*wall_xy, z + DEFAULT_CAMERA_HEIGHT],
           "aim": direction(wall["heading"], wall["pitch_up_deg"]),
           "fov": horizontal_fov(wall["vertical_fov_deg"]),
           "photo": str(REFERENCE / "around/sv" / wall["file"]), "photo_url": wall["url"],
           "eye_height_m": DEFAULT_CAMERA_HEIGHT}


def sheets(stage, jobs, notes, prefix="m05"):
    w, h = SIZE
    title = ImageFont.truetype(config.font_file("gothic"), 27)
    small = ImageFont.truetype(config.font_file("gothic"), 22)
    for block, start in enumerate(range(0, len(jobs), 4), 1):
        group = jobs[start:start + 4]
        stride = h + 69
        page = Image.new("RGB", (w * 2 + 8, len(group) * stride + 42), "#202224")
        draw = ImageDraw.Draw(page)
        draw.text((14, 5), "現地の写真", font=title, fill="white")
        draw.text((w + 19, 5), "試験版", font=title, fill="white")
        for j, view in enumerate(group):
            base = 42 + j * stride
            draw.text((14, base + 3), view["title"], font=small, fill="white")
            top = base + 32
            for i, filename in enumerate((Path(view["photo"]), stage / "views" / f"{view['name']}.png")):
                with Image.open(filename) as source:
                    if i and source.size != SIZE:
                        raise ValueError(f"描画サイズが1500×1000ではありません: {filename}")
                    photo = source.convert("RGB")
                    photo.thumbnail(SIZE, Image.Resampling.LANCZOS)
                    page.paste(photo, (i * (w + 8) + (w - photo.width) // 2, top + (h - photo.height) // 2))
            item = notes.get(view["name"], {})
            for a, b, c, d in item.get("boxes", []):
                draw.rectangle((w + 8 + a * w, top + b * h, w + 8 + c * w, top + d * h),
                               outline="#ff5149", width=5)
            separation = view.get("photo_offset_m")
            photo_note = f"写真の撮影点は約 {separation:.1f} m 離れています。" if separation and separation > 2. else ""
            draw.text((14, top + h + 3), "　".join(filter(None, (photo_note, item.get("note")))),
                      font=small, fill="#ffaaa4")
        page.save(stage / f"{prefix}_review_{block:02}.jpg", quality=94, subsampling=0)


def top_compare(stage, center, prefix="m05"):
    aerial = upscaled_aerial(center, TOP_SIZE, 1562).convert("RGB")
    with Image.open(stage / "views/top.png") as render:
        sheet = Image.new("RGB", (3124, 1615), "#202224")
        sheet.paste(aerial, (0, 53))
        sheet.paste(render.convert("RGB"), (1562, 53))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(config.font_file("gothic"), 26)
    draw.text((12, 8), "国土地理院の空中写真　400 m 四方・上が北", font=font, fill="white")
    draw.text((1574, 8), "試験版を真上から　400 m 四方・上が北", font=font, fill="white")
    sheet.save(stage / f"{prefix}_top_compare.jpg", quality=95, subsampling=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--render", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--notes", type=Path)
    args = p.parse_args()
    stage = args.stage.resolve()
    layout = Layout()
    ground = Ground(layout, BASELINE / "yabitsu")
    center = layout.at([95.])[0]
    record = stage / "comparison_m05.json"
    selected = stage / "comparison_m05_selected.json"
    jobs = [*ground_cameras(ground), *detailed(ground, stage / "yabitsu")]
    if not args.render and record.exists():
        archived = {row["name"]: row for row in preview.read(record)["camera_jobs"]}
        if selected.exists():
            archived.update({row["name"]: row for row in preview.read(selected)["camera_jobs"]})
        jobs = [archived[job["name"]] for job in jobs]
    if args.only:
        jobs = [job for job in jobs if job["name"] in args.only]
        if len(jobs) != len(args.only):
            raise ValueError("指定された視点が一覧にありません")
    if args.render:
        preview.render(stage, jobs, None, center, record=selected.name if args.only else record.name,
                       view_size=SIZE, samples=8, top_size=TOP_SIZE)
        if args.only:
            return
    notes = preview.read(args.notes) if args.notes else {}
    sheets(stage, jobs, notes)
    top_compare(stage, center)
    write_json(stage / "m05_camera_audit.json", {"views": len(jobs), "resolution": SIZE,
                "sheet_count": math.ceil(len(jobs) / 4), "station_step_m": 15.})


if __name__ == "__main__":
    main()
