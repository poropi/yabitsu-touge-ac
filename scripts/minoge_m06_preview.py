"""蓑毛 M06。試験版 KN5 の道路・広場・家の足もとを現地写真と並べる。"""
import argparse
import math
from pathlib import Path

import numpy as np

from scripts import minoge_m05_preview as previous
from scripts import minoge_m02_preview as preview
from yabitsu import config, geo
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import Ground, Layout, REFERENCE
from yabitsu.minoge_m04_stage import BASELINE
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m06_audit import read_surfaces
from yabitsu.minoge_m06_temple import PHOTO, old_building


HOUSES = {
    "m03_g855_m1482": "m150_left",
    "m03_H20": "h20_bus",
    "m03_g862_m1496": "south_red_front",
    "m03_g873_m1513": "south_red_beyond",
    "m03_g901_m1479": "fit_south_east_0",
    "m03_H25": "yard25",
    "m03_H21": "h21_drive",
    "m03_H00": "temple_roof",
    "m03_g862_m1511": "south_red_twin",
}


PHOTO_VISIBILITY = {
    "m03_H00": "現地写真では林に隠れ、屋根だけが見える。",
    "m03_H20": "現地写真では停車中のバスが建物の足もとを隠している。",
    "m03_g862_m1511": "現地写真では隣の倉庫が手前に重なり、奥の棟の足もとは見えない。",
    "m03_g901_m1479": "現地写真では畑の草とネットが手前にあり、家の足もとは見えない。",
}


# Local viewing direction (east, north), distance and height above the ground.
# Keep the bus, roadside retaining walls and adjoining houses outside the lens.
CLOSE_VIEWS = {
    "m03_H00": ((-1., 0.), 5., 2.),
    "m03_H20": ((1., 1.), 2.3, 1.6),
    "m03_g855_m1482": ((-1., 0.), 4., 1.6),
    "m03_H25": ((0., 1.), 2.5, 1.5),
    "m03_g862_m1511": ((-1., 0.), 4., 1.6),
}


def house_cameras(stage):
    shots = {r["id"]: r for r in preview.read(REFERENCE / "around/work/m03_shots.json")}
    houses = {r["id"]: r for r in preview.read(
        config.PROJECT_ROOT / "assets/landmarks/minoge_around/layout.json")["objects"]}
    contacts = preview.read(stage / "verification_m06.json")["placement"]
    terrain, _ = read_surfaces(stage / "yabitsu", Layout())
    floor = Height(np.concatenate(list(terrain.values())))
    for identity, photo in HOUSES.items():
        row, shot = houses[identity], shots[photo]
        bounds = np.array(contacts[identity]["final_bounds_m"])
        center = bounds.mean(axis=0)[:2]
        photographer = np.array(geo.to_local(shot["lat"], shot["lon"]))
        if identity == "m03_H21":
            position = np.r_[photographer, floor(photographer[None])[0] + previous.DEFAULT_CAMERA_HEIGHT]
            yield {"name": f"m06_foot_{identity}", "title": row["name"] + "　石積みと側溝を県道から見る",
                   "position": position.tolist(), "aim": previous.direction(shot["heading"], shot["pitch_up_deg"]),
                   "fov": previous.horizontal_fov(shot["vertical_fov_deg"]), "object_id": identity,
                   "photo": str(REFERENCE / "around/sv" / shot["file"]), "photo_url": shot["url"]}
            continue
        vector, distance, eye = CLOSE_VIEWS.get(identity, (photographer - center, 6.5, 1.55))
        facing = np.asarray(vector, dtype=float)
        facing /= np.linalg.norm(facing)
        front = center + facing * np.min((bounds[1, :2] - center) / np.maximum(abs(facing), 1e-10))
        # The comparison photos stay at their surveyed positions. The detail
        # camera approaches the wall to show contact behind traffic or foliage.
        foot = np.r_[front - facing, bounds[0, 2] + .12]
        xy = front + facing * distance
        position = np.r_[xy, max(bounds[0, 2], floor(xy[None])[0]) + eye]
        yield {"name": f"m06_foot_{identity}", "title": row["name"] + "　足もとを近くから確認",
               "position": position.tolist(), "aim": (foot - position).tolist(), "fov": 80.,
               "photo": str(REFERENCE / "around/sv" / shot["file"]), "photo_url": shot["url"],
               "photo_offset_m": float(np.linalg.norm(photographer - position[:2])), "object_id": identity}

    # The temple north of the approved group is mostly hidden from the road.
    # Pair the verified road photograph with both the same camera and a detail.
    shot = shots["p080_right"]
    xy = np.asarray(geo.to_local(shot["lat"], shot["lon"]))
    camera = np.r_[xy, floor(xy[None])[0] + previous.DEFAULT_CAMERA_HEIGHT]
    photo = str(REFERENCE / "around/sv" / shot["file"])
    yield {"name": "m06_fudo_road", "title": "不動堂の方角を県道から見る",
           "position": camera.tolist(), "aim": previous.direction(shot["heading"], shot["pitch_up_deg"]),
           "fov": previous.horizontal_fov(shot["vertical_fov_deg"]), "photo": photo, "photo_url": shot["url"]}
    ring = np.array(old_building().footprint.exterior.coords)
    back = ring[0] - ring[1]
    back /= np.linalg.norm(back)
    right = np.array([back[1], -back[0]])
    center = np.array(old_building().footprint.centroid.coords[0])
    xy = center - 12.5 * back + 7.4 * right
    target = np.r_[center, floor(center[None])[0] + 2.35]
    camera = np.r_[xy, max(floor(xy[None])[0] + 1.60, target[2] - .65)]
    yield {"name": "m06_fudo_close", "title": "蓑毛不動堂　向拝と妻屋根（左は秦野市の外観写真）",
           "position": camera.tolist(), "aim": (target - camera).tolist(), "fov": 62.,
           "photo": str(REFERENCE / "integrate/work/m06_photos/fudo_city.jpg"), "photo_url": PHOTO}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--render", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--notes", type=Path)
    args = p.parse_args()
    stage = args.stage.resolve()
    layout = Layout()
    center = layout.at([95.])[0]
    record = stage / "comparison_m06.json"
    if args.render or not record.is_file():
        ground = Ground(layout, BASELINE / "yabitsu")
        jobs = [*previous.ground_cameras(ground), *previous.detailed(ground, stage / "yabitsu")]
        for job in jobs:
            job["name"] = job["name"].replace("m05_", "m06_", 1)
        jobs.extend(house_cameras(stage))
    else:
        jobs = preview.read(record)["camera_jobs"]
    if args.only:
        jobs = [job for job in jobs if job["name"] in args.only]
        if len(jobs) != len(args.only):
            raise ValueError("指定された視点が一覧にありません")
    if args.render:
        preview.render(stage, jobs, None, center, record="comparison_m06_selected.json" if args.only else record.name,
                       view_size=previous.SIZE, samples=8, top_size=previous.TOP_SIZE)
    if args.only:
        return
    notes_file = args.notes or REFERENCE / "integrate/work/m06_review_notes.json"
    notes = preview.read(notes_file) if notes_file.is_file() else {}
    for identity, caption in PHOTO_VISIBILITY.items():
        note = notes.setdefault(f"m06_foot_{identity}", {})
        note["note"] = "　".join(filter(None, [caption, note.get("note")]))
    previous.sheets(stage, jobs, notes, "m06")
    previous.top_compare(stage, center, "m06")
    write_json(stage / "m06_camera_audit.json", {"views": len(jobs), "resolution": previous.SIZE,
               "sheet_count": math.ceil(len(jobs) / 4), "station_step_m": 15.,
               "house_contacts": list(HOUSES)})


if __name__ == "__main__":
    main()
