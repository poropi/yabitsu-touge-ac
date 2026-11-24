"""Render J03 from the calibrated street cameras and overlay both aerial references."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import s1_roadside_j01 as j01
from scripts import s1_uehara_preview as j02
from yabitsu import config
from yabitsu import s1_roadside as roadside
from yabitsu import s1_signals as signals

ANGLES = ("m16", "p16", "c000", "c180")
MAIN_GREEN = ("green", "red", "red", "green")
MAIN_YELLOW = ("yellow", "red", "red", "red")
FUJIDANA_PHASES = (MAIN_GREEN, MAIN_YELLOW, MAIN_YELLOW, MAIN_YELLOW)


def prepare(stage, base, scratch, site, index):
    overlay = stage / "yabitsu"
    files = roadside.model_files((overlay / "models_s1_up.ini").read_bytes())
    overrides = {f: overlay / f for f in files if (overlay / f).is_file()}
    layout = signals.load_layout(site)
    cal = roadside.read_json(j02.REF / f"work/g0{index}_calibration.json")
    cameras = cal["cameras"]
    shots = [f"sig{index}_{angle}" for angle in ANGLES]
    origin = np.asarray(layout["origin"]["course_local_m"])
    points = [origin + cameras[shot]["position"][:2] for shot in shots]
    ground = roadside.read_ground(base, files, [origin, *points], radius=7, overrides=overrides)
    reference_z, _ = roadside.highest_ground([p for p in ground[0] if p.carriageway], origin)
    world_origin = np.r_[origin, reference_z]
    parts, materials = j02.scene_meshes(base, overlay, files, origin, scratch, radius=85)
    metadata, arrays = [], {}
    for i, (name, world, faces, mat, uv, normals) in enumerate(parts):
        key = f"mesh_{i:03}"
        arrays.update({f"{key}_xyz": world - world_origin, f"{key}_faces": faces,
                       f"{key}_uv": uv, f"{key}_normals": normals})
        metadata.append([key, name, materials[mat]])
    np.savez_compressed(scratch / "scene.npz", **arrays)
    views = {}
    for i, (shot, xy, patches) in enumerate(zip(shots, points, ground[1:], strict=True)):
        ref = cameras[shot]
        z, source = roadside.highest_ground([p for p in patches if p.carriageway], xy)
        height = ref["position"][2]
        if index == 2:
            height -= np.dot(ref["position"][:2], cal["plane"])
        h, p = np.radians([ref["yaw"], ref["pitch"]])
        phase = j02.PHASES[shot] if index == 1 else FUJIDANA_PHASES[i]
        views[shot] = {"position": (np.r_[xy, z + height] - world_origin).tolist(),
                       "camera_xy_m": xy.tolist(), "camera_z_m": z + height,
                       "camera_surface": source, "camera_height_m": height,
                       "yaw_deg": ref["yaw"], "pitch_deg": ref["pitch"], "roll_deg": ref.get("roll", 0),
                       "aim": [np.sin(h)*np.cos(p), np.cos(h)*np.cos(p), np.sin(p)],
                       "focal_px_half": ref["focal_px_half"], "phase": dict(zip(j02.GROUPS, phase))}
    j01.write_json(scratch / "scene.json", {"meshes": metadata, "views": views,
                                           "output_prefix": f"j03_signal{index}"})
    j01.write_json(stage / f"cameras_j03_signal{index}.json", views)


def comparison(output, index, report):
    width, height, title = 900, 600, 32
    top = title if index == 1 else 0
    sheet = Image.new("RGB", (width * 2, top + (height + title) * len(ANGLES)), "#181a1b")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(config.font_file("gothic"), 17)
    if index == 1:
        dims = {f["id"]: f["arm_m"] for p in report["poles"] for f in p["fixtures"]}
        pen.text((12, 7), f"枝道の歩行者灯  P3 3.75 → {dims['P3']:.2f} m　P5 3.42 → {dims['P5']:.2f} m（柱芯から灯器正面の中央）",
                 fill="white", font=font)
    for i, angle in enumerate(ANGLES):
        y = top + (height + title) * i
        for j, (label, file) in enumerate((("実写", j02.REF / f"sv/sig{index}_{angle}.png"),
                                          ("J03 試験用 KN5 の描画", output / f"j03_signal{index}_{angle}.png"))):
            x = width * j
            pen.text((x + 12, y + 7), f"{angle}　{label}", fill="white", font=font)
            with Image.open(file) as im:
                sheet.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (x, y + title))
    sheet.save(output / f"j03_signal{index}_compare.jpg", quality=94)


def top_overlay(output, site, index, report):
    layout = signals.load_layout(site)
    origin = np.asarray(layout["origin"]["course_local_m"])
    center = np.asarray(layout["origin"]["aerial_px"])

    def to_pixels(xy):
        return tuple(center + (np.asarray(xy) - origin) * [16.4, -16.4])

    with Image.open(j02.REF / f"sv_zoom{index}/air_site{index}.png") as photo:
        with Image.open(output / f"j03_signal{index}_top.png") as top:
            result = Image.blend(photo.convert("RGB"), top.convert("RGB"), .45)
    draw = ImageDraw.Draw(result)
    for pole in report["poles"]:
        old, new = to_pixels(pole["old_xy_m"]), to_pixels(pole["xy_m"])
        draw.line([old, new], fill="white", width=2)
        for x, y, color in ((*old, "#f879e0"), (*new, "#59f5ff")):
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline="#202124")
        draw.text((new[0] + 6, new[1] - 6), pole["id"], fill="#59f5ff", stroke_width=1, stroke_fill="#101314")
    draw.rectangle((20, 20, 445, 52), fill="#202124")
    font = ImageFont.truetype(config.font_file("gothic"), 15)
    draw.text((32, 27), f"航空写真と KN5 の重ね合わせ　桃色 G0{index}　水色 J03", fill="white", font=font)
    result.save(output / f"j03_signal{index}_top_overlay.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    parser.add_argument("--output", type=Path, default=j01.WORK)
    parser.add_argument("--site", type=int, choices=(1, 2))
    args = parser.parse_args()
    report = roadside.read_json(args.stage / "verification_j03.json")["junctions"]
    for index, site in enumerate(signals.JUNCTIONS, start=1):
        if args.site and args.site != index:
            continue
        with TemporaryDirectory(dir=args.stage) as temp:
            scratch = Path(temp)
            prepare(args.stage, args.source_track, scratch, site, index)
            subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                            "--python", str(config.PROJECT_ROOT / "blender_scripts/render_s1_uehara.py"), "--",
                            str(scratch.resolve()), str(args.output.resolve())], check=True)
        comparison(args.output, index, report[site.key])
        top_overlay(args.output, site, index, report[site.key])


if __name__ == "__main__":
    main()
