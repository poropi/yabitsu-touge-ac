"""Render the actual J02 KN5 meshes from the four G01 cameras."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import s1_roadside_j01 as j01
from yabitsu import config, kn5_patch
from yabitsu import s1_roadside as roadside
from yabitsu import s1_signal_uehara as uehara

REF = j01.WORK.parents[1] / "obj02_signals"
SHOTS = ("sig1_m16", "sig1_p16", "sig1_c000", "sig1_c180")
PHASES = {
    "sig1_m16": ("green", "red", "red", "green"),
    "sig1_p16": ("red", "red", "red", "red"),
    "sig1_c000": ("yellow", "red", "red", "red"),
    "sig1_c180": ("yellow", "red", "red", "red"),
}
GROUPS = ("main", "side", "cross_main", "cross_side")


def scene_meshes(source, overlay, files, center, scratch, radius, *, radius_for=None):
    parts, textures, materials = [], {}, {}
    for file in files:
        path = overlay / file
        if not path.is_file():
            path = source / file
        with kn5_patch.open_flat(path) as flat:
            for node in flat.nodes.values():
                if not node.sphere or not flat.data[node.end - 1]:
                    continue
                if node.name.startswith(("env_city", "env_signal", "env_window")):
                    continue
                limit = radius if radius_for is None else radius_for(file, node.name)
                x, _, neg_y, bound = node.sphere
                if np.linalg.norm(center - [x, -neg_y]) > bound + limit * 1.42:
                    continue
                vertices, faces = node.mesh(flat.data)
                xyz = kn5_patch.world_vertices(vertices).astype(np.float32)
                xy = xyz[faces, :2]
                clip = ((xy.max(1) >= center - limit) & (xy.min(1) <= center + limit)).all(1)
                if not clip.any():
                    continue
                n = node.material
                key = file, n
                if key not in materials:
                    tex = flat.diffuse_textures[n]
                    if (file, tex) not in textures:
                        lo, hi = flat.texture_ranges[tex]
                        img_path = f"texture_{len(textures):03}.png"
                        with Image.open(BytesIO(flat.data[lo:hi])) as im:
                            im.convert("RGBA").save(scratch / img_path)
                        textures[file, tex] = img_path
                    materials[key] = {"name": flat.materials[n], "texture": textures[file, tex],
                                      "alpha": flat.alpha_tested[n]}
                vals, inv = np.unique(faces[clip].ravel(), return_inverse=True)
                parts.append((node.name, xyz[vals], inv.reshape(-1, 3), key,
                              vertices[vals, 6:8] * [1, -1] + [0, 1],
                              kn5_patch.world_vertices(vertices[vals, 3:6]).astype(np.float32)))
    return parts, materials


def prepare(stage, source, scratch):
    overlay = stage / "yabitsu"
    files = roadside.model_files((overlay / "models_s1_up.ini").read_bytes())
    overrides = {f: overlay / f for f in files if (overlay / f).is_file()}
    layout = roadside.read_json(uehara.SOURCE / "layout.json")
    cameras = roadside.read_json(REF / "work/g01_calibration.json")["cameras"]
    origin = np.asarray(layout["origin"]["course_local_m"])
    points = [origin + cameras[shot]["position"][:2] for shot in SHOTS]
    ground = roadside.read_ground(source, files, points, radius=7, overrides=overrides)
    parts, materials = scene_meshes(source, overlay, files, origin, scratch, radius=85)
    metadata = []
    arrays = {}
    world_origin = np.r_[origin, 149.2]
    for i, (name, world, faces, mat, uv, normals) in enumerate(parts):
        key = f"mesh_{i:03}"
        arrays.update({f"{key}_xyz": world - world_origin, f"{key}_faces": faces,
                       f"{key}_uv": uv, f"{key}_normals": normals})
        metadata.append([key, name, materials[mat]])
    np.savez_compressed(scratch / "scene.npz", **arrays)
    views = {}
    for shot, xy, patches in zip(SHOTS, points, ground, strict=True):
        ref = cameras[shot]
        z, source_name = roadside.highest_ground([p for p in patches if p.carriageway], xy)
        h, p = np.radians([ref["yaw"], ref["pitch"]])
        views[shot] = {"position": (np.r_[xy, z + ref["position"][2]] - world_origin).tolist(),
                       "camera_xy_m": xy.tolist(), "camera_z_m": z + ref["position"][2],
                       "camera_surface": source_name, "camera_height_m": ref["position"][2],
                       "yaw_deg": ref["yaw"], "pitch_deg": ref["pitch"],
                       "aim": [np.sin(h)*np.cos(p), np.cos(h)*np.cos(p), np.sin(p)],
                       "focal_px_half": ref["focal_px_half"], "phase": dict(zip(GROUPS, PHASES[shot]))}
    j01.write_json(scratch / "scene.json", {"meshes": metadata, "views": views})
    return views


def comparison(out):
    size = 900, 600
    sheet = Image.new("RGB", (size[0] * 2, (size[1] + 28) * len(SHOTS)), "#181a1b")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(config.font_file("gothic"), 15)
    for i, shot in enumerate(SHOTS):
        y = (size[1] + 28) * i
        for j, (label, file) in enumerate((("実写", REF / f"sv/{shot}.png"),
                                           ("J02 試験用 KN5 の描画", out / f"j02_signal1_{shot[5:]}.png"))):
            x = size[0] * j
            pen.text((x + 12, y + 6), f"{shot}  |  {label}", fill="white", font=font)
            with Image.open(file) as im:
                sheet.paste(im.convert("RGB").resize(size, Image.Resampling.LANCZOS), (x, y + 28))
    sheet.save(out / "j02_signal1_compare.jpg", quality=94)


def top_overlay(stage, out):
    report = roadside.read_json(stage / "verification_j02.json")
    layout = roadside.read_json(uehara.SOURCE / "layout.json")
    origin = np.asarray(layout["origin"]["course_local_m"])
    scale = 16.4
    center = np.asarray(layout["origin"]["aerial_px"])
    to_pixels = lambda xy: tuple(center + (np.asarray(xy) - origin) * [scale, -scale])
    with Image.open(REF / "sv_zoom1/air_site1.png") as photo, Image.open(out / "j02_signal1_top.png") as top:
        result = Image.blend(photo.convert("RGB"), top.convert("RGB"), .45)
    draw = ImageDraw.Draw(result)
    for pole, original in zip(report["poles"], layout["poles"], strict=True):
        old, new = to_pixels(original["course_local_m"]), to_pixels(pole["xy_m"])
        draw.line([old, new], fill="white", width=2)
        for x, y, color in ((*old, "#f879e0"), (*new, "#59f5ff")):
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline="#202124")
        draw.text((new[0] + 6, new[1] - 6), pole["id"], fill="#59f5ff", stroke_width=1, stroke_fill="#101314")
    draw.rectangle((20, 20, 405, 52), fill="#202124")
    font = ImageFont.truetype(config.font_file("gothic"), 15)
    draw.text((32, 27), "航空写真と KN5 の重ね合わせ　桃色 G01　水色 J02", fill="white", font=font)
    result.save(out / "j02_signal1_top_overlay.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    parser.add_argument("--output", type=Path, default=j01.WORK)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.stage) as temp:
        scratch = Path(temp)
        views = prepare(args.stage, args.source_track, scratch)
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(config.PROJECT_ROOT / "blender_scripts/render_s1_uehara.py"), "--",
                        str(scratch.resolve()), str(args.output.resolve())], check=True)
    comparison(args.output)
    top_overlay(args.stage, args.output)
    j01.write_json(args.stage / "cameras_j02.json", views)


if __name__ == "__main__":
    main()
