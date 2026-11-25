"""蓑毛 M11 を M10 と同じカメラで描き、写真と両版を原寸で並べる。"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.minoge_m02_preview import read
from scripts.minoge_m05_preview import direction, horizontal_fov
from scripts.minoge_m07_preview import render
from scripts.minoge_m08_preview import sheet
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import Layout, WORK
from yabitsu.minoge_m11_stage import BASE, STAGE

# 各項目の主視点と、物の同定・画面端の検査に使う別方向。
ITEMS = (
    ("N1 庭の松", "05L 05f 06b"),
    ("N2 運転席上端の枝", "04f"),
    ("N3 東の土手の灰色の塊", "07R 08b"),
    ("N4 小屋と入口", "03L 03f 03b"),
    ("P1 農家と石積みの庭", "00b 01b 00L"),
    ("P2 塀・伸縮門・金網", "07L"),
    ("P3 広場手前の宅地と見通し", "08L 08f"),
    ("P4 平屋・ミラーと二股の砂利道", "08R 08f"),
    ("P5 石垣の上の家", "08b"),
    ("P6 車庫・自販機と二階家", "09L 09b"),
    ("P7 丸石積みと出入口", "09R"),
    ("P8 生け垣と細道", "10R"),
    ("P9 少年像脇の舗装と土手", "11R"),
    ("P10 下流の護岸・柵と橋の先の家", "12L 12f"),
    ("P11 上流の護岸と人家", "12R"),
    ("P12 住宅前の出入口と駐車場", "13L 13b"),
    ("P13 石段と上り道", "14R"),
    ("P14 石仏と仁王門の見通し", "15R"),
    ("P15 案内図・電柱・停留所", "16L 16f"),
    ("P16 林の入口と岩", "16R 16f"),
    ("P17 駐車場の高さ・柵・掲示柱の根元", "17R 17L 18R 18b"),
    ("P18 橋際の竹やぶ", "19R"),
    ("P19 金網と寺の屋根", "20L"),
    ("P20 運転席左端の緑の面", "07f"),
)


def inputs():
    spec = read(BASE / "comparison_cameras.json")
    jobs = [*spec["driver_jobs"], *spec["side_jobs"]]
    if len(spec["driver_jobs"]) != 42 or len(spec["side_jobs"]) != 42 or len({j["name"] for j in jobs}) != 84:
        raise ValueError("M10 の視点一覧が想定と異なります")
    for job in jobs:
        if not Path(job["photo"]).is_file() or not (BASE / "views" / (job["name"] + ".png")).is_file():
            raise FileNotFoundError(job["name"])
    return spec


def lookup(spec):
    mapping = {}
    for job in spec["driver_jobs"] + spec["side_jobs"]:
        kind, index, heading, *_ = job["name"].split("_")
        mapping[index + heading] = job
    return mapping


def rows_and_targets(spec):
    mapping = lookup(spec)
    for kind, jobs in (("review", spec["driver_jobs"]), ("side", spec["side_jobs"])):
        for i in range(0, len(jobs), 4):
            yield f"m11_{kind}_{i//4+1:02}.jpg", [(j["title"], j) for j in jobs[i:i+4]]
    for i, (title, keys) in enumerate(ITEMS, 1):
        yield f"m11_fix_{i:02}.jpg", [(title + "　" + mapping[key]["title"], mapping[key]) for key in keys.split()]


def originals(stage, job):
    name = job["name"] + ".png"
    return Path(job["photo"]), BASE / "views" / name, stage / "views" / name


def aligned_views(spec, layout):
    panoramas = {p["id"]: p for p in read(WORK / "m05_photo_positions.json")}
    views = []
    for key in ("00b", "07L", "08L", "08R", "09L", "12f", "13L", "14R", "15R", "16L", "17L", "17R", "18R"):
        job = lookup(spec)[key]
        side = key[-1] in "LR"
        panorama = panoramas["m05_" + key[:2] + "_" + ("f" if side else key[-1])]
        xy = geo.to_local(panorama["lat"], panorama["lon"])
        yaw = panorama["heading"] + {"L": -90, "R": 90}.get(key[-1], 0)
        views.append({**job, "name": "panorama_" + job["name"], "eye_height_m": 2.1,
                      "position": [*xy, float(layout.z(xy)[0]) + 2.1], "aim": direction(yaw, 0),
                      "fov": horizontal_fov(panorama["vertical_fov_deg"])})
    return views


def top_sheet(stage, spec):
    width = 1050
    tops = spec["top_details"]
    page = Image.new("RGB", (width*3, (width+42)*len(tops)), "#25282b")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(config.font_file("gothic"), 24)
    for i, item in enumerate(tops):
        aerial = upscaled_aerial(item["center_xy_m"], item["width_m"], width).convert("RGB")
        with Image.open(stage / "views" / item["filename"]) as src:
            model = src.convert("RGB")
        if model.size != aerial.size:
            raise ValueError(item["filename"])
        for c, (title, im) in enumerate((("国土地理院 空中写真", aerial),
                                         ("空中写真に M11 を重ね合わせ", Image.blend(aerial, model, .5)),
                                         ("M11 真上", model))):
            x, y = c*width, i*(width+42)
            draw.text((x+10,y+5), f"{title}　北が上　{item['width_m']:g} m四方", font=font, fill="white")
            page.paste(im, (x,y+42))
    page.save(stage / "inspection/top_comparison.jpg", quality=94)


def main(stage, action):
    spec = inputs()
    # M10 の南北の真上に加え、中央と橋を同じ縮尺で空中写真に重ねる。
    layout = Layout()
    tops = list(spec["top_details"])
    for label, s, width in (("central", 65., 103.), ("bridge", 126., 83.), ("end", 221., 86.)):
        center = layout.at([s])[0]
        tops.append({"filename": f"top_{label}.png", "center_xy_m": center.tolist(),
                     "offset_xy_m": (center-layout.at([95.])[0]).tolist(), "width_m": width, "pixels": 1050})
    spec = {**spec, "top_details": tops,
            "supplementary_photo_positions": spec["supplementary_photo_positions"] + aligned_views(spec, layout)}
    (stage / "inspection").mkdir(parents=True, exist_ok=True)
    if action == "render":
        write_json(stage / "comparison_cameras.json", spec)
        render(stage, stage / "views", spec["driver_jobs"] + spec["side_jobs"] + spec["supplementary_photo_positions"],
               top_details=tops)
    else:
        for filename, rows in rows_and_targets(spec):
            sheet(WORK / filename, [(title, originals(stage, j)) for title, j in rows],
                  headings=("ストリートビュー", "M10", "M11"))
        fixed = {j["name"]: j for j in spec["driver_jobs"] + spec["side_jobs"]}
        aligned = spec["supplementary_photo_positions"]
        for i in range(0, len(aligned), 4):
            rows = []
            for job in aligned[i:i+4]:
                key = job["name"].removeprefix("panorama_")
                rows.append((fixed[key]["title"], (job["photo"], stage / "views" / (key + ".png"),
                                                   stage / "views" / (job["name"] + ".png"))))
            sheet(stage / "inspection" / f"panoramas_{i//4+1:02}.jpg", rows,
                  headings=("ストリートビュー", "M11 指定視点", "M11 実撮影位置（高さは推定）"))
        top_sheet(stage, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "sheets"))
    args = parser.parse_args()
    main(STAGE, args.action)
