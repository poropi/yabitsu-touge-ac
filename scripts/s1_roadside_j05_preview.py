"""Render the J05 KN5 from the four G03 and two P01 reference cameras."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import s1_buspos_preview as bus_preview
from scripts import s1_roadside_j01 as j01
from scripts import s1_uehara_preview as preview
from yabitsu import config, geo, gsi, photo, s1_crosswalk, s1_roadside as roadside
from yabitsu.crosssection import Section

SIGN_SHOTS = ("m16", "p06", "c000", "p30")
BUS_SHOTS = ("g04_s00923_f", "g04_s00939_b")
TOP_SIZE = 74.


def sign_cameras(base, files, overrides):
    layout = roadside.read_json(s1_crosswalk.SOURCE / "layout.json")
    center = np.asarray(layout["origin"]["course_local_m"])
    lat, lon = layout["origin"]["lat"], layout["origin"]["lon"]
    north = np.asarray(geo.to_local(lat + .0001, lon)) - np.asarray(geo.to_local(lat, lon))
    north /= np.linalg.norm(north)
    frame = np.array([[north[1], -north[0]], north])
    cal = roadside.read_json(preview.REF / "work/g03_calibration.json")
    refs = [cal["cameras"][shot] for shot in SIGN_SHOTS]
    points = np.array([ref["position"][:2] for ref in refs]) @ frame + center
    grounds = roadside.read_ground(base, files, [center, *points], radius=2, overrides=overrides)
    reference_z, _ = roadside.highest_ground([p for p in grounds[0] if p.carriageway], center)
    views = {}
    for shot, xy, ref, ground in zip(SIGN_SHOTS, points, refs, grounds[1:], strict=True):
        z, node = roadside.highest_ground([p for p in ground if p.carriageway], xy)
        height = ref["position"][2] - np.dot(ref["position"][:2], cal["road"][2:4])
        forward = np.r_[np.asarray(ref["forward"][:2]) @ frame, ref["forward"][2]]
        right = np.r_[np.asarray(ref["right"][:2]) @ frame, ref["right"][2]]
        horizontal_right = np.array([forward[1], -forward[0], 0.])
        horizontal_right /= np.linalg.norm(horizontal_right)
        roll = np.degrees(np.arctan2(right @ np.cross(horizontal_right, forward), right @ horizontal_right))
        views[f"sig3_{shot}"] = {
            "camera_xyz_m": [*xy, z + height], "camera_height_m": height, "camera_surface": node,
            "yaw_deg": np.degrees(np.arctan2(*forward[:2])) % 360,
            "pitch_deg": np.degrees(np.arctan2(forward[2], np.linalg.norm(forward[:2]))),
            "roll_deg": roll, "aim": forward.tolist(), "focal_px_half": ref["focal_half_px"],
            "phase": bus_preview.PHASE, "photo": str(preview.REF / f"sv/sig3_{shot}.png"),
        }
    return np.r_[center, reference_z], views


def bus_cameras(base, files, overrides, report):
    survey = roadside.read_json(bus_preview.SURVEY_DIR / "survey.json")
    sign = next(row for row in survey["signs"] if row["game_id"] == "s3_16")
    evidence = {Path(row["photo"]).stem: row for row in sign["observations"]}
    requested = [evidence[shot] for shot in BUS_SHOTS]
    grounds = roadside.read_ground(base, files, [row["camera_xyz_m"][:2] for row in requested],
                                   radius=1., overrides=overrides)
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    views = {}
    for shot, row, ground in zip(BUS_SHOTS, requested, grounds, strict=True):
        view = bus_preview.camera(survey["camera_model"], row, section, ground)
        views[shot] = {**view, "photo": str(bus_preview.SURVEY_DIR / "sv" / row["photo"]),
                       "vertical_fov_deg": 75}
    return np.asarray(report["rect"]["rect"]["position_origin_m"]), views


def render(stage, base, files, prefix, center, views, output, *, top_size=TOP_SIZE):
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        parts, materials = preview.scene_meshes(base, stage / "yabitsu", files, center[:2], scratch, radius=85)
        meta, arrays = [], {}
        for i, (name, xyz, faces, mat, uv, normals) in enumerate(parts):
            tri = xyz[faces].astype(np.float64)
            keep = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-10
            if not keep.any():
                continue
            used, remap = np.unique(faces[keep].ravel(), return_inverse=True)
            key = f"mesh_{i:03}"
            arrays.update({f"{key}_xyz": xyz[used] - center, f"{key}_faces": remap.reshape(-1, 3),
                           f"{key}_uv": uv[used], f"{key}_normals": normals[used]})
            meta.append([key, name, materials[mat]])
        np.savez(scratch / "scene.npz", **arrays)
        for shot, view in views.items():
            view["position"] = (np.asarray(view["camera_xyz_m"]) - center).tolist()
            view["filename"] = shot + ".png"
        j01.write_json(scratch / "scene.json", {"meshes": meta, "views": views, "samples": 8,
                                               "output_prefix": prefix, "ortho_scale": top_size, "square_top": True})
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(config.PROJECT_ROOT / "blender_scripts/render_s1_uehara.py"), "--",
                        str(scratch), str(output)], check=True)


def comparison(path, views, output):
    width, height, title = 900, 600, 32
    sheet = Image.new("RGB", (width * 2, (height + title) * len(views)), "#181a1b")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(config.font_file("gothic"), 17)
    for i, (shot, view) in enumerate(views.items()):
        y = (height + title) * i
        for j, (label, file) in enumerate((("Street View", Path(view["photo"])),
                                          ("J05 試験用 KN5", output / view["filename"]))):
            x = width * j
            pen.text((x + 12, y + 7), f"{shot}　{label}", fill="white", font=font)
            with Image.open(file) as im:
                sheet.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (x, y + title))
    sheet.save(path, quality=94)


def aerial_overlay(output, center, poles):
    cache = gsi.TileCache(offline=True)
    corners = center[:2] + np.array(list(product((-TOP_SIZE / 2, TOP_SIZE / 2), repeat=2)))
    for zoom in (19, 18, 17):
        tx, ty = np.floor(gsi.tile_coords(*geo.from_local(*corners.T), zoom)).astype(int)
        if all(cache.path("seamlessphoto", zoom, x, y, "jpg").is_file()
               for x in range(tx.min(), tx.max() + 1) for y in range(ty.min(), ty.max() + 1)):
            break
    else:
        raise ValueError("約2,100 m の空中写真のキャッシュが見つかりません")
    aerial = photo.render_local_image(cache, geo.from_local, *(center[:2] - TOP_SIZE / 2),
                                     TOP_SIZE, .20, z=zoom)
    with Image.open(output / "sign3_top.png") as im:
        background = Image.fromarray(aerial).resize(im.size, Image.Resampling.LANCZOS)
        sheet = Image.blend(background, im.convert("RGB"), .48)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(config.font_file("gothic"), 18)
    for pole in poles:
        old, new = (tuple((.5 + (np.asarray(pole[k]) - center[:2]) * [1, -1] / TOP_SIZE) * sheet.width)
                    for k in ("old_xy_m", "xy_m"))
        draw.line((old, new), fill="white", width=2)
        for (x, y), color in ((old, "#ff86e0"), (new, "#50edff")):
            draw.ellipse((x-3, y-3, x+3, y+3), fill=color, outline="#111111")
        draw.text((new[0] + 6, new[1] - 8), pole["id"], fill="#50edff", font=font, stroke_width=1)
    draw.rectangle((10, 10, 485, 39), fill="#181a1b")
    draw.text((17, 13), "地理院の空中写真と KN5　桃色 G03 推定　水色 J05", fill="white", font=font)
    sheet.save(output / "j05_sign3_top_overlay.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    parser.add_argument("--site", choices=("sign3", "rect"))
    args = parser.parse_args()
    stage = args.stage.resolve()
    output = stage / "views"
    output.mkdir(exist_ok=True)
    overlay = stage / "yabitsu"
    report = roadside.read_json(stage / "verification_j05.json")
    files = roadside.model_files((overlay / "models_s1_up.ini").read_bytes())
    overrides = {n: overlay / n for n in files if (overlay / n).is_file()}
    for prefix in (args.site,) if args.site else ("sign3", "rect"):
        if prefix == "sign3":
            center, views = sign_cameras(args.source_track, files, overrides)
        else:
            center, views = bus_cameras(args.source_track, files, overrides, report)
        render(stage, args.source_track, files, prefix, center, views, output)
        j01.write_json(stage / f"cameras_j05_{prefix}.json", views)
        comparison(j01.WORK / f"j05_{prefix}_compare.jpg", views, output)
        if prefix == "sign3":
            aerial_overlay(output, center, report["crosswalk"]["poles"])


if __name__ == "__main__":
    main()
