"""試験コースをM02の22視点とM01・M03の確認地点から描く。"""
import argparse
import math
from pathlib import Path

import numpy as np

from scripts import minoge_m02_preview as preview
from yabitsu import geo
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import REFERENCE, WORK, Layout
from yabitsu.minoge_m04_placement import read_ground
from yabitsu.minoge_m04_stage import BASELINE


DETAIL = {
    "facilities": {
        "shelter": "公衆トイレと石灯籠",
        "park_title": "丹沢大山国定公園の石の名板",
        "statue_return": "敬礼する少年像と石碑",
        "bridge_w": "蓑毛橋の欄干と親柱",
        "nio_summer": "大日堂の仁王門",
        "shop_inside": "商店のひさし・シャッターと自動販売機",
        "return_bus": "折り返し場のバス",
    },
    "around": {
        "south_h37": "坂の白い縦格子と石積み",
        "bridge_house": "蓑毛橋の西の家",
        "h21_drive": "坂に沿う二階家と手前の生け垣",
    },
}


def detail_cameras():
    origin = np.array(geo.to_local(35.41571, 139.2285))
    for folder, labels in DETAIL.items():
        root = REFERENCE / folder
        facility = folder == "facilities"
        if facility:
            rows = preview.read(root / "work" / "m01_calibration.json")["cameras"]
            z0 = 318.4854
        else:
            rows = {r["id"]: r for r in preview.read(root / "work" / "m03_compare_cameras.json")}
            z0 = 318.38935354939207
        for key, title in labels.items():
            row = rows[key]
            h, p = np.radians([row["heading"], row["pitch_up_deg"]])
            aspect = row["width"] / row["height"]
            fov = math.degrees(2 * math.atan(aspect * math.tan(math.radians(row["vertical_fov_deg"]) / 2)))
            position = (np.r_[origin, z0] + row["position"]).tolist()
            aim = row["forward"] if facility else [math.sin(h)*math.cos(p), math.cos(h)*math.cos(p), math.sin(p)]
            photo = Path(row["file"])
            if not photo.is_file():
                photo = root / "sv" / photo.name
            yield {"name": "m04_" + key, "title": title, "position": position, "aim": aim,
                   "fov": fov, "photo": str(photo), **({"camera_up": row["up"]} if facility else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--source", type=Path, default=BASELINE)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    stage = args.stage.resolve()
    layout = Layout()
    ground = read_ground(layout, args.source / "yabitsu")
    jobs, driver = preview.cameras(ground)
    original = preview.read(args.source / "comparison_m02.json")
    if jobs != original["camera_jobs"] or driver != original["driver"]:
        raise ValueError("M02から視点が変わりました")
    jobs.extend(detail_cameras())
    if args.only:
        selected = set(args.only)
        chosen = [j for j in jobs if j["name"] in selected]
        if not chosen:
            raise ValueError("視点が見つかりません")
    else:
        chosen = jobs
    center = np.array(original["center_xy_m"])
    if args.render:
        preview.render(stage, chosen, driver, center, record="comparison_m04.json")
    if args.only:
        return
    notes = preview.read(args.notes) if args.notes else {}
    preview.street_images(jobs, stage / "views", notes.get("street", {}), output=WORK / "m04_sv_compare.jpg")
    preview.top_images(stage / "views", notes.get("top", {}), output=WORK / "m04_top_compare.jpg")
    write_json(stage / "m04_camera_audit.json",
               {"same_as_m02": len(original["camera_jobs"]), "additional": len(jobs)-len(original["camera_jobs"]),
                "eye_height_m02": 2.50, "additional_pose": "M01/M03比較時の推定座標・方位・仰角・画角"})


if __name__ == "__main__":
    main()
