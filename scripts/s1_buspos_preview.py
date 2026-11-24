"""Compare J04's saved KN5 with the P01 street cameras and aerial imagery."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import s1_roadside_j01 as j01
from scripts import s1_uehara_preview as preview
from yabitsu import config, geo, gsi, photo
from yabitsu import s1_roadside as roadside
from yabitsu.crosssection import Section

SURVEY_DIR = j01.WORK.parents[1] / "obj03_busstop_pos"
MAIN = ("s3_11", "s3_01", "s3_17", "s3_07", "s3_08", "s3_04")
EVIDENCE = {
    "osm_9421236583": "g01_s00080_f", "osm_9421236582": "g01_s00136_b",
    "s3_01": "g02_s00382_b", "s3_17": "g02_s00366_b",
    "s3_02": "g03_s00778_f", "s3_03": "g03_s00762_f",
    "s3_16": "g04_s00915_f", "s3_15": "g04_s00947_f",
    "s3_05": "g05_s01642_b", "s3_04": "g05_s01546_b",
    "s3_14": "g06_s01928_b", "s3_06": "g06_s01888_b",
    "s3_07": "g07_s02183_f", "s3_08": "g08_s02524_f",
    "s3_09": "g09_s02831_f", "s3_10": "g10_s03105_f",
    "s3_11": "g11_s03508_b", "s3_12": "g12_s03799_f", "s3_13": "g13_s04068_b",
}
TOP_M = 68.
FUJIDANA_TOP_M = 136.
PHASE = dict(zip(preview.GROUPS, ("green", "red", "red", "green")))


def camera(survey, evidence, section, ground):
    xy = np.array(evidence["camera_xyz_m"][:2])
    lat, lon = evidence["pano_lat_lon"]
    true_north = np.array(geo.to_local(lat + .0001, lon)) - np.array(geo.to_local(lat, lon))
    yaw = (evidence["heading_deg"] + np.degrees(np.arctan2(*true_north))) % 360
    pitch = survey["pitch_deg_up"]
    h, p = np.radians([yaw, pitch])
    aim = [np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)]
    xy_route = np.column_stack([section.x[:4400], section.y[:4400]])
    legs = np.diff(xy_route, axis=0)
    norm2 = np.einsum("ij,ij->i", legs, legs)
    starts = xy_route[:-1]
    along = np.clip(np.einsum("ij,ij->i", xy - starts, legs) / norm2, 0., 1.)
    idx = np.argmin(np.sum((xy - starts - along[:, None] * legs)**2, axis=1))
    reference_z = section.z[idx] + along[idx] * (section.z[idx + 1] - section.z[idx])
    height = evidence["camera_xyz_m"][2] - reference_z
    z, surface = roadside.highest_ground([p for p in ground if p.carriageway], xy)
    return {"camera_xyz_m": [*xy, z + height], "yaw_deg": yaw, "pitch_deg": pitch,
            "roll_deg": 0, "camera_height_m": height, "camera_surface": surface, "aim": aim,
            "focal_px_half": survey["focal_px"] / 2, "phase": PHASE, "photo": evidence["photo"],
            "panorama_lat_lon": evidence["pano_lat_lon"], "original_heading_deg": evidence["heading_deg"],
            "photo_box_px": evidence["box_px"]}


def render_group(stage, base, out, rows, views, placements, files, *, top_only=False):
    focus = np.mean([[r["x_m"], r["y_m"]] for r in rows], axis=0)
    world_origin = np.r_[focus, np.mean([views[r["game_id"]]["camera_xyz_m"][2] for r in rows])]
    overlay = stage / "yabitsu"
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        parts, materials = preview.scene_meshes(base, overlay, files, focus, scratch, radius=85)
        metadata, arrays = [], {}
        for i, (name, world, faces, mat, uv, normals) in enumerate(parts):
            # Blender's custom corner normals need nondegenerate triangles.
            # Some shipping KN5 meshes retain zero-area seam faces.
            triangles = world[faces].astype(np.float64)
            area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                            triangles[:, 2] - triangles[:, 0]), axis=1)
            keep = area2 > 1e-10
            if not keep.any():
                continue
            used, remap = np.unique(faces[keep].ravel(), return_inverse=True)
            key = f"mesh_{i:03}"
            arrays.update({f"{key}_xyz": world[used] - world_origin, f"{key}_faces": remap.reshape(-1, 3),
                           f"{key}_uv": uv[used], f"{key}_normals": normals[used]})
            metadata.append([key, name, materials[mat]])
        np.savez(scratch / "scene.npz", **arrays)
        group = rows[0]["group"]
        current = {}
        for row in rows:
            key = row["game_id"]
            view = views[key]
            current[key] = {**view, "position": (np.asarray(view["camera_xyz_m"]) - world_origin).tolist(),
                            "filename": f"{key}.png"}
        width = FUJIDANA_TOP_M if group == 5 else TOP_M
        j01.write_json(scratch / "scene.json", {"meshes": metadata, "views": {} if top_only else current,
                                               "samples": 8, "output_prefix": f"g{group:02}",
                                               "ortho_scale": width, "square_top": True})
        subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(config.PROJECT_ROOT / "blender_scripts/render_s1_uehara.py"), "--",
                        str(scratch.resolve()), str(out.resolve())], check=True)
    top_overlay(out, group, rows, placements, focus, width)


def top_overlay(out, group, rows, placements, focus, width):
    cache = gsi.TileCache(offline=True)
    corners = focus + np.array(list(product((-width / 2, width / 2), repeat=2)))
    lat_lon = geo.from_local(*corners.T)
    for zoom in (19, 18, 17):
        tx, ty = np.floor(gsi.tile_coords(*lat_lon, zoom)).astype(int)
        if all(cache.path("seamlessphoto", zoom, x, y, "jpg").is_file()
               for x in range(tx.min(), tx.max() + 1) for y in range(ty.min(), ty.max() + 1)):
            break
    else:
        raise ValueError(f"g{group:02}: 空中写真のキャッシュが足りません")
    raw = photo.render_local_image(cache, geo.from_local, *(focus - width / 2), width, .25, z=zoom)
    with Image.open(out / f"g{group:02}_top.png") as render:
        aerial = Image.fromarray(raw).resize(render.size, Image.Resampling.LANCZOS)
        result = Image.blend(aerial, render.convert("RGB"), .42)
    n = result.width
    pen = ImageDraw.Draw(result)
    font = ImageFont.truetype(config.font_file("gothic"), 20)

    def point(xy):
        return tuple((.5 + (np.asarray(xy) - focus) * [1, -1] / width) * n)

    for row in rows:
        old = point([row["x_m"], row["y_m"]])
        pos = placements[row["game_id"]]
        if not (0 <= old[0] < n and 38 < old[1] < n-36):
            raise ValueError(f"{row['game_id']}: 調査位置が真上画像の範囲外")
        pen.ellipse((old[0]-5, old[1]-5, old[0]+5, old[1]+5), outline="#ffd24e", width=3)
        if pos.get("xy_m") is not None:
            new = point(pos["xy_m"])
            if not (0 <= new[0] < n and 38 < new[1] < n-36):
                raise ValueError(f"{row['game_id']}: 設置位置が真上画像の範囲外")
            pen.line([old, new], fill="white", width=2)
            pen.ellipse((new[0]-3, new[1]-3, new[0]+3, new[1]+3), fill="#5ff5ff")
    pen.rectangle((0, 0, n, 38), fill="#182025")
    pen.text((10, 7), f"{rows[0]['stop_name']}　測点の真上・北が上　地理院写真 z{zoom} + J04", fill="white", font=font)
    pen.rectangle((0, n-36, n, n), fill="#182025")
    pen.text((10, n-30), f"黄 ○ 調査位置　水色 ● 台座中心　幅{width:g} m", fill="white", font=font)
    result.save(out / f"g{group:02}_top_overlay.jpg", quality=92)


def aerial_sheet(out, groups):
    size, columns = 540, 3
    sheet = Image.new("RGB", (columns * size, ((len(groups) + columns - 1) // columns) * size), "#182025")
    for i, group in enumerate(groups):
        with Image.open(out / f"g{group:02}_top_overlay.jpg") as panel:
            sheet.paste(panel.resize((size, size), Image.Resampling.LANCZOS),
                        ((i % columns) * size, (i // columns) * size))
    sheet.save(j01.WORK / "j04_buspos_top_overlay.jpg", quality=92)


def comparison(path, ids, rows, views, out, placements):
    w, h, title, pad = 900, 600, 32, 12
    sheet = Image.new("RGB", (2*w+3*pad, (h+title+pad)*len(ids)+pad), "#181a1b")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(config.font_file("gothic"), 17)
    for i, key in enumerate(ids):
        row, view = rows[key], views[key]
        y = i * (h+title+pad) + pad
        for j, (label, file) in enumerate(((f"{row['stop_name']} {row['side_ja']}　{view['photo']}",
                                             SURVEY_DIR / "sv" / view["photo"]),
                                            (f"J04　{key}　s {row['s_m']:.2f} m" +
                                             ("　側溝の候補位置" if placements[key]["placement_status"] == "surface_alternative" else ""),
                                             out / f"{key}.png"))):
            x = pad + j*(w+pad)
            pen.text((x, y+3), label, fill="white", font=font)
            with Image.open(file) as im:
                sheet.paste(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), (x, y+title))
    sheet.save(path, quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--source-track", type=Path, default=j01.TRACK)
    parser.add_argument("--group", type=int, nargs="+")
    parser.add_argument("--top-only", action="store_true")
    args = parser.parse_args()
    stage = args.stage.resolve()
    output = stage / "views"
    output.mkdir(exist_ok=True)
    survey = roadside.read_json(SURVEY_DIR / "survey.json")
    by_id = {r["game_id"]: r for r in survey["signs"]}
    placements = {r["id"]: r for r in roadside.read_json(stage / "verification_j04.json")["placements"]}
    files = roadside.model_files((stage / "yabitsu/models_s1_up.ini").read_bytes())
    overrides = {f: stage / "yabitsu" / f for f in files if (stage / "yabitsu" / f).is_file()}
    chosen = [next(o for o in r["observations"] if o["photo"] == EVIDENCE[k] + ".png")
              for k, r in by_id.items()]
    ground = roadside.read_ground(args.source_track, files, [o["camera_xyz_m"][:2] for o in chosen],
                                  radius=1., overrides=overrides)
    section = Section.load_json(config.DATA_PROCESSED / "track_section.json")
    views = {k: camera(survey["camera_model"], o, section, p)
             for k, o, p in zip(by_id, chosen, ground, strict=True)}

    for group in survey["groups"]:
        number = group["group"]
        if args.group and number not in args.group:
            continue
        rows = [r for r in by_id.values() if r["group"] == number]
        print(f"g{number:02} {group['stop']}", flush=True)
        render_group(stage, args.source_track, output, rows, views, placements, files, top_only=args.top_only)
    if all((output / f"{k}.png").is_file() for k in by_id):
        j01.write_json(stage / "cameras_j04.json", views)
        comparison(j01.WORK / "j04_buspos_compare.jpg", MAIN, by_id, views, output, placements)
        comparison(j01.WORK / "j04_buspos_compare_rest.jpg", [k for k in by_id if k not in MAIN],
                   by_id, views, output, placements)
        aerial_sheet(output, [g["group"] for g in survey["groups"]])


if __name__ == "__main__":
    main()
