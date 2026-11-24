"""Render the staged bus stops from the reference Street View cameras."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.s1_roadside_j01 import TRACK, WORK, write_json
from yabitsu import config, geo, kn5, kn5_patch
from yabitsu.s1_roadside import FILENAME, highest_ground, read_ground, read_json

REQUIRED = {
    "s3_06": ("bus11_a", "東中学校前"),
    "s3_07": ("bus13_n", "中丸橋"),
    "s3_08": ("bus14_f", "久保"),
    "s3_13": ("bus19_f", "蓑毛中"),
    "s3_17": ("bus03_f", "名古木"),
    "osm_9421236583": ("bus01_b", "落合入口南"),
}
OTHER = {
    "s3_01": "bus04_a",
    "s3_02": "bus06_b",
    "s3_03": "bus05_b",
    "s3_04": "bus09_b",
    "s3_05": "bus10_b",
    "s3_09": "bus15_a",
    "s3_10": "bus16_f",
    "s3_11": "bus17_a",
    "s3_12": "bus18_f",
    "s3_14": "bus12_a",
    "s3_15": "bus08_a",
    "s3_16": "bus07_a",
    "osm_9421236582": "bus02_f",
}


def prepare(stage, scratch, *, all_stops=False):
    summary = read_json(stage / "verification_j01b.json")
    area = WORK.parents[1]
    survey = read_json(area / "work/sv_shots.json")
    close = read_json(area / "obj01_busstop/work/sv_shots.json")
    # These match the tilt and FOV sent by the archived capture scripts.
    references = {row["name"]: {**row, "tilt": 88, "fov": 75} for row in survey}
    references.update({row["name"]: {**row, "tilt": 92} for row in close})
    for shot, camera in read_json(WORK / "j01b_camera_resolved.json").items():
        references[shot].update(camera)
    shots = REQUIRED | ({key: (shot, key) for key, shot in OTHER.items()} if all_stops else {})
    loaded = kn5.read_kn5(stage / "yabitsu" / FILENAME)
    materials = {}
    for mat in loaded["materials"]:
        name = mat["textures"][0][2]
        path = scratch / (Path(name).stem + ".png")
        with Image.open(BytesIO(loaded["textures"][name])) as img:
            img.convert("RGB").save(path)
        materials[mat["name"]] = path.name
    overrides = {file: stage / "yabitsu" / file for file in summary["ground_models"]
                 if (stage / "yabitsu" / file).is_file()}
    centers = [geo.to_local(references[shot]["lat"], references[shot]["lon"]) for shot, _ in shots.values()]
    patches = read_ground(TRACK, summary["ground_models"], centers, radius=32, preview=True, overrides=overrides)
    for (key, (shot, label)), camera_xy, ground in zip(shots.items(), centers, patches, strict=True):
        ref = references[shot]
        try:
            camera_z, _ = highest_ground([p for p in ground if p.carriageway], camera_xy)
        except ValueError:
            camera_z, _ = highest_ground([p for p in ground if not p.wall], camera_xy)
        camera = np.r_[camera_xy, camera_z + 2.3]
        heading = np.radians(ref["heading"])
        pitch = np.radians(90 - ref["tilt"])
        aim = [np.sin(heading) * np.cos(pitch), np.cos(heading) * np.cos(pitch), np.sin(pitch)]
        arrays = {}
        rows = []
        for i, patch in enumerate(ground):
            surface = f"surface_{i}"
            arrays[surface] = (patch.triangles - camera).astype(np.float32)
            rows.append([surface, patch.material, patch.node])
        signs = []
        for node in loaded["root"]["children"]:
            if not node["name"].startswith(f"s1_{key}_bus_"):
                continue
            name = node["name"]
            vertices = node["vertices"]
            arrays[name + "_verts"] = (kn5_patch.world_vertices(vertices) - camera).astype(np.float32)
            arrays[name + "_normals"] = kn5_patch.world_vertices(vertices[:, 3:6]).astype(np.float32)
            arrays[name + "_faces"] = node["indices"].reshape(-1, 3)
            arrays[name + "_uv"] = vertices[:, 6:8] * [1, -1] + [0, 1]
            signs.append([name, loaded["materials"][node["material"]]["name"]])
        if len(signs) != 4:
            raise ValueError(f"{shot}: 描画する標識の部品数が不一致です")
        np.savez_compressed(scratch / f"{shot}.npz", **arrays)
        write_json(scratch / f"{shot}.json", {
            "shot": shot, "output": f"j01b_{label}.png", "fov": ref["fov"], "aim": aim,
            "height": 1240 if key == "s3_08" else 1000,
            "materials": materials, "ground": rows, "signs": signs,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    parser.add_argument("--output", type=Path, default=WORK)
    parser.add_argument("--all", action="store_true", help="照合用に全19地点を描く")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as directory:
        scratch = Path(directory)
        prepare(args.stage, scratch, all_stops=args.all)
        script = config.PROJECT_ROOT / "blender_scripts/render_s1_roadside.py"
        subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(script), "--", str(scratch), str(args.output)], check=True)


if __name__ == "__main__":
    main()
