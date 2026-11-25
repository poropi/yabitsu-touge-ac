"""M09と同じ84視点で描き、各原画を縮小せずに三列で比較する。"""
import argparse
from math import hypot

from PIL import Image, ImageDraw, ImageFont

from scripts.minoge_m02_preview import read
from scripts.minoge_m07_preview import render
from scripts.minoge_m08_preview import sheet
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import Layout, WORK
from yabitsu.minoge_m10_stage import BASE, STAGE

RECHECK = WORK / "recheck_m09"


def cameras():
    forward = read(BASE / "comparison_cameras.json")["driver_jobs"]
    urls = {j["name"]: j["url"] for j in read(RECHECK / "side_sv_jobs.json")}
    side = []
    for i, driver in enumerate(forward[::2]):
        ax, ay, _ = driver["aim"]
        length = hypot(ax, ay)
        ax, ay = ax / length, ay / length
        pos = driver["position"].copy()
        pos[2] += 1.3
        for label, bx, by, title in (("L", -ay, ax, "左"), ("R", ay, -ax, "右")):
            name = f"side_{i:02}_{label}"
            side.append({**driver, "name": name, "aim": [bx, by, -.03], "position": pos,
                         "eye_height_m": 2.5, "photo": str(RECHECK / "side_sv" / (name + ".png")),
                         "photo_url": urls[name], "title": f"通算 {4236 + i*15} m　上り車線から{title}を見る"})
    if len(forward) != 42 or set(urls) != {j["name"] for j in side}:
        raise ValueError("基準の視点数・名前が異なります")
    return forward, side


def photo_position_checks(side):
    # The same panorama is several metres farther along the road at these two
    # driveways. Keep these diagnostic views out of the 84 fixed-camera sheets.
    panoramas = {p["id"]: p for p in read(WORK / "m05_photo_positions.json")}
    layout = Layout()
    jobs = []
    for i in (3, 6):
        spot = panoramas[f"m05_{i:02}_f"]
        xy = geo.to_local(spot["lat"], spot["lon"])
        position = [*xy, float(layout.z(xy)[0]) + 2.1]
        for source in side[2*i:2*i+2]:
            jobs.append({**source, "name": "panorama_" + source["name"], "position": position,
                         "eye_height_m": 2.1, "aim": [*source["aim"][:2], 0.],
                         "title": source["title"] + "　撮影車位置（高さ推定）"})
    return jobs


def top_jobs():
    layout = Layout()
    origin = layout.at([95.])[0]
    result = []
    for name, station, offset, width in (("south", -14., -1., 134.), ("north", 190., 7., 91.)):
        center = layout.at([station], offset)[0]
        result.append({"filename": f"top_{name}.png", "center_xy_m": center.tolist(),
                       "offset_xy_m": (center-origin).tolist(), "width_m": width, "pixels": 1050})
    return result


def sheets(stage, forward, side):
    def row(job, old):
        filename = job["name"] + ".png"
        return job["title"], (job["photo"], old / filename, stage / "views" / filename)

    front = [row(j, BASE / "views") for j in forward]
    sideways = [row(j, RECHECK / "side_views") for j in side]
    headings = ("ストリートビュー", "M09　同じ視点", "M10　同じ視点")
    for label, rows in (("review", front), ("side", sideways)):
        for i in range(0, len(rows), 4):
            sheet(WORK / f"m10_{label}_{i//4+1:02}.jpg", rows[i:i+4], headings=headings)
    number = 0
    for group, stations, direction in (("A 西の宅地", range(7), 0), ("B 東の石垣", range(1, 8), 1),
                                       ("C 北の林", range(15, 20), 0)):
        for index in stations:
            number += 1
            rows = [sideways[2*index+direction], *front[2*index:2*index+2]]
            sheet(WORK / f"m10_fix_{number:02}.jpg", [(group + "　" + t, p) for t, p in rows], headings=headings)
    inspection = stage / "inspection"
    inspection.mkdir(exist_ok=True)
    position_rows = []
    for job in photo_position_checks(side):
        adjusted = job["name"] + ".png"
        original = adjusted.removeprefix("panorama_")
        position_rows.append((job["title"], (job["photo"], stage / "views" / original,
                                             stage / "views" / adjusted)))
    sheet(inspection / "photo_position_comparison.jpg", position_rows,
          headings=("ストリートビュー", "M10　指定の真横視点", "M10　撮影車の推定位置"))
    tops = top_jobs()
    size = tops[0]["pixels"]
    page = Image.new("RGB", (size*3, (size+50)*2), "#25282b")
    labels = ImageDraw.Draw(page)
    font = ImageFont.truetype(config.font_file("gothic"), 26)
    for i, top in enumerate(tops):
        aerial = upscaled_aerial(top["center_xy_m"], top["width_m"], size).convert("RGB")
        with Image.open(stage / "views" / top["filename"]) as src:
            model = src.convert("RGB")
        for c, (label, image) in enumerate((("地理院空中写真", aerial), ("空中写真とM10", Image.blend(aerial, model, .5)), ("M10", model))):
            x, y = c*size, i*(size+50)
            labels.text((x+10,y+7), f"{label}　北が上　{top['width_m']:g} m四方", fill="white", font=font)
            page.paste(image, (x,y+48))
    page.save(stage / "inspection/top_comparison.jpg", quality=94)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "sheets"))
    args = parser.parse_args()
    forward, side = cameras()
    if args.action == "render":
        tops = top_jobs()
        aligned = photo_position_checks(side)
        write_json(STAGE / "comparison_cameras.json", {"driver_jobs": forward, "side_jobs": side, "supplementary_photo_positions": aligned, "top_details": tops})
        render(STAGE, STAGE / "views", [*forward,*side,*aligned], top_details=tops)
    else:
        sheets(STAGE, forward, side)
