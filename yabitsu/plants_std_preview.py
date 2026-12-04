"""Render P10 KN5 comparison pairs with identical cameras and lighting."""
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


GAME_REFERENCES = (
    {
        "name": "game2",
        "label": "蓑毛橋の手前　上り",
        "reference_size": (3420, 1390),
        "size": (1520, 618),
        "guess": (100., -1.4, 1.18, -.6, 0., 1000., 1300., 695.),
        # Stop sign, post, bridge rail caps and bases, and red anti-skid paint.
        "points": (
            (813.129, -1331.212, 322.429, 1999, 276),
            (813.626, -1331.547, 322.429, 2160, 217),
            (813.377, -1331.379, 321.910, 2070, 405),
            (813.328, -1331.453, 319.748, 2094, 906),
            (811.698, -1333.695, 320.531, 1422, 709),
            (811.695, -1333.671, 319.536, 1421, 966),
            (810.368, -1337.262, 319.602, 403, 996),
            (811.002, -1337.630, 319.561, 242, 1137),
            (812.397, -1335.237, 319.566, 1534, 1084),
            (799.443, -1326.945, 321.276, 819, 726),
        ),
    },
    {
        "name": "game3",
        "label": "仁王門の参道前　上り",
        "reference_size": (3960, 1390),
        "size": (1600, 562),
        "guess": (134., 1.55, 1.2, -1.12, 0., 1100., 1780., 695.),
        # Painted diamond, stair corners, road-side rail posts and signboard.
        "points": (
            (770.8826, -1317.5288, 322.1591, 1943, 825),
            (774.8242, -1318.9917, 321.9348, 2206, 881),
            (767.5204, -1314.1196, 322.4108, 1974, 805),
            (769.8163, -1313.9109, 322.4008, 2152, 819),
            (776.7438, -1326.3236, 322.1702, 567, 810),
            (776.7170, -1326.3394, 321.5351, 544, 1066),
            (775.6129, -1325.8505, 322.2068, 851, 783),
            (775.5875, -1325.8668, 321.6019, 835, 970),
            (743.6668, -1314.0385, 329.2650, 1420, 600),
            (745.0978, -1310.4966, 327.7950, 1555, 647),
        ),
    },
)


def game_cameras(track):
    from scipy.optimize import least_squares

    from yabitsu.kominoge_t04_placement import Height
    from yabitsu.minoge_m02_ground import Layout
    from yabitsu.minoge_m06_audit import read_surfaces

    layout = Layout()
    surfaces, _ = read_surfaces(track, layout)
    road = Height(surfaces["road"])

    def camera(parameters):
        station, lateral, eye, yaw, pitch, log_focal, cx, cy = parameters
        xy = layout.at(station, lateral)[0]
        origin = np.r_[xy, layout.z(xy)[0] + eye]
        right = np.array([np.cos(yaw), -np.sin(yaw), 0.])
        forward = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        return origin, right, forward, np.cross(right, forward), np.exp(log_focal), cx, cy

    result = []
    for ref in GAME_REFERENCES:
        width, height = ref["reference_size"]
        xyz, pixels = np.split(np.array(ref["points"]), (3,), axis=1)

        def project(parameters):
            origin, right, forward, up, focal, cx, cy = camera(parameters)
            delta = xyz - origin
            depth = delta @ forward
            return np.c_[cx + focal * (delta @ right) / depth, cy - focal * (delta @ up) / depth]

        guess = np.array(ref["guess"])
        guess[5] = np.log(guess[5])
        is_bridge = ref["name"] == "game2"
        low = [96 if is_bridge else 129, -3.6, .75 if is_bridge else .65,
               -1.6, -.35, np.log(500), 350, 625]
        high = [103 if is_bridge else 141, 3.6, 1.65, -.1, .35, np.log(5000), width * .68, 765]
        fit = least_squares(lambda params: (project(params) - pixels).ravel(), guess,
                            bounds=(low, high), loss="soft_l1", f_scale=5., x_scale="jac")
        position, _, aim, _, focal, cx, cy = camera(fit.x)
        fov = np.degrees(2. * np.arctan(width / (2. * focal)))
        error = np.linalg.norm(project(fit.x) - pixels, axis=1)
        eye = position[2] - road(position[:2])[0]
        if not fit.success or not np.isfinite(eye) or not .60 <= eye <= 1.7:
            raise ValueError(f"参照画像の視点の推定に失敗しました: {ref['name']}")
        result.append({
            "name": ref["name"],
            "label": ref["label"],
            "position": position.tolist(),
            "aim": aim.tolist(),
            "fov": fov,
            "shift": [.5 - cx / width, (cy - .5 * height) / width],
            "size": ref["size"],
            "station_m": fit.x[0],
            "eye_height_m": eye,
            "reference_size": ref["reference_size"],
            "reference_file": f"ref/{ref['name']}_marked.jpg",
            "fit_points": len(xyz),
            "fit_rms_px": np.sqrt(np.mean(error ** 2)),
            "fit_max_px": error.max(),
        })
    return result


def route_cameras(track):
    from yabitsu.kominoge_t04_placement import Height
    from yabitsu.minoge_m02_ground import Layout
    from yabitsu.minoge_m06_audit import read_surfaces

    layout = Layout()
    surfaces, _ = read_surfaces(track, layout)
    road = Height(surfaces["road"])
    # Keep the names of the first survey run when adding the southern station.
    stations = [*np.arange(-65., 286., 50.), -115.]
    jobs = []
    for station in stations:
        for heading, name in ((1, "上り"), (-1, "下り")):
            xy = layout.at(station, 1.55 * heading)[0]
            target = layout.at(station + 5. * heading, 1.55 * heading)[0]
            z, ahead_z = road([xy, target])
            if not np.isfinite([z, ahead_z]).all():
                raise ValueError(f"走行面が見つかりません: {station:g} m {name}")
            jobs.append({
                "name": f"route_{len(jobs):02}",
                "label": f"S2起点から {station:+.0f} m　{name}",
                "position": [*xy, z + 1.2],
                "aim": [*(target - xy), ahead_z - z],
                "fov": 91.,
                "size": [1260, 700],
                "station_m": station,
                "eye_height_m": 1.2,
            })
    return sorted(jobs, key=lambda job: job["station_m"])


def prepare(track, scratch, group):
    from io import BytesIO

    from PIL import Image

    from scripts.s1_uehara_preview import scene_meshes
    from yabitsu import kn5_patch, s1_roadside
    from yabitsu.minoge_m02_ground import Layout

    files = s1_roadside.model_files((track / "models_s2_up.ini").read_bytes())
    if group == "minoge":
        files = [file for file in files if file == "yabitsu_minoge_m02.kn5"]
    else:
        files = [file for file in files if file != "yabitsu_minoge_m02.kn5"]
    center = Layout().at(110.)[0]
    origin = np.r_[center, 320.]

    def radius(file, name):
        if file == "yabitsu_horizon.kn5":
            return 27000.
        if name.startswith(("TERRAIN_FAR_", "1GRASS_track_mid_", "mtsplit_track_mid_")):
            return 4700.
        if file == "yabitsu_trees_light.kn5":
            return 640.
        return 255.

    meshes, materials = scene_meshes(track, track, files, center, scratch, 255., radius_for=radius)
    used = {mat for name, _, _, mat, _, _ in meshes if not name.startswith("TREES_s1_")}
    for file in files:
        active = [key for key in used if key[0] == file]
        if not active:
            continue
        with kn5_patch.open_flat(track / file) as flat:
            for key in active:
                i = key[1]
                meta = materials[key]
                meta["alpha_ref"] = flat.alpha_ref[i]
                meta["blend"] = flat.blend[i]
                normal = flat.normal_textures[i]
                if normal and file == "yabitsu_minoge_m02.kn5":
                    filename = f"normal_{i:03}.png"
                    a, b = flat.texture_ranges[normal]
                    with Image.open(BytesIO(flat.data[a:b])) as pic:
                        pic.save(scratch / filename)
                    meta["normal_texture"] = filename

    arrays = {}
    meta = []
    for i, (name, xyz, faces, material, uv, normals) in enumerate(meshes):
        if name.startswith("TREES_s1_"):
            continue
        key = f"mesh_{i:04}"
        arrays[f"{key}_xyz"] = (xyz - origin).astype("f4")
        arrays[f"{key}_faces"] = faces.astype("i4")
        arrays[f"{key}_uv"] = uv.astype("f4")
        arrays[f"{key}_normals"] = normals.astype("f4")
        meta.append([key, name, materials[material]])
    np.savez(scratch / "scene.npz", **arrays)
    (scratch / "scene.json").write_text(json.dumps({"meshes": meta, "origin": origin.tolist()}), encoding="utf-8")


def load_scene(folder, collection):
    import bpy

    from render_s1_roadside import material

    spec = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    materials = {}
    with np.load(folder / "scene.npz") as data:
        for key, name, meta in spec["meshes"]:
            mat_key = meta["name"], meta["texture"]
            if mat_key not in materials:
                mat = material(meta["name"], (.5, .5, .5), folder / meta["texture"])
                tree = mat.node_tree
                tex = next(node for node in tree.nodes if node.type == "TEX_IMAGE")
                bsdf = next(node for node in tree.nodes if node.type == "BSDF_PRINCIPLED")
                if meta["alpha"]:
                    mat.surface_render_method = "DITHERED"
                    threshold = tree.nodes.new("ShaderNodeMath")
                    threshold.operation = "GREATER_THAN"
                    threshold.inputs[1].default_value = meta["alpha_ref"]
                    tree.links.new(tex.outputs["Alpha"], threshold.inputs[0])
                    tree.links.new(threshold.outputs[0], bsdf.inputs["Alpha"])
                elif meta["blend"]:
                    tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                if "normal_texture" in meta:
                    normal_image = tree.nodes.new("ShaderNodeTexImage")
                    normal_image.image = bpy.data.images.load(str(folder / meta["normal_texture"]), check_existing=True)
                    normal_image.image.colorspace_settings.name = "Non-Color"
                    normal = tree.nodes.new("ShaderNodeNormalMap")
                    tree.links.new(normal_image.outputs["Color"], normal.inputs["Color"])
                    tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
                materials[mat_key] = mat
            positions = data[key + "_xyz"]
            faces = data[key + "_faces"]
            geo = bpy.data.meshes.new(name)
            geo.vertices.add(len(positions))
            geo.vertices.foreach_set("co", positions.ravel())
            geo.loops.add(faces.size)
            geo.loops.foreach_set("vertex_index", faces.ravel())
            geo.polygons.add(len(faces))
            geo.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype="i4"))
            geo.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
            geo.update(calc_edges=True)
            geo.uv_layers.new().uv.foreach_set("vector", data[key + "_uv"][faces.ravel()].ravel())
            geo.normals_split_custom_set_from_vertices(data[key + "_normals"].tolist())
            geo.materials.append(materials[mat_key])
            collection.objects.link(bpy.data.objects.new(name, geo))
    return np.asarray(spec["origin"])


def blender(folder, jobs_file, output, edition, samples):
    import bpy
    from mathutils import Vector

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_scripts"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = samples
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 10
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("昼の空")
    scene.world = world
    tree = world.node_tree
    background = tree.nodes["Background"]
    sky = tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "HOSEK_WILKIE"
    sky.sun_direction = (.42, -.29, .87)
    sky.turbidity = 2.65
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    background.inputs[1].default_value = .78
    for label, power, color, direction in (
        ("太陽", 2.3, (1., .97, .9), (-.42, .29, -.87)),
        ("日陰の補助光", .75, (.70, .82, 1.), (.49, -.39, -.78)),
    ):
        light = bpy.data.lights.new(label, "SUN")
        light.energy = power
        light.color = color
        light.angle = math.radians(7)
        light.use_shadow = label == "太陽"
        obj = bpy.data.objects.new(label, light)
        scene.collection.objects.link(obj)
        obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()

    cam = bpy.data.cameras.new("運転席")
    cam.sensor_fit = "HORIZONTAL"
    cam.clip_end = 31000
    view = bpy.data.objects.new("運転席", cam)
    scene.collection.objects.link(view)
    scene.camera = view
    for key in ("common", edition):
        collection = bpy.data.collections.new(key)
        scene.collection.children.link(collection)
        origin = load_scene(folder / key, collection)
    for job in json.loads(jobs_file.read_text(encoding="utf-8")):
        width, height = job["size"]
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        cam.lens = cam.sensor_width / (2 * math.tan(math.radians(job["fov"]) / 2))
        cam.shift_x, cam.shift_y = job.get("shift", (0., 0.))
        view.location = np.asarray(job["position"]) - origin
        view.rotation_euler = Vector(job["aim"]).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(output / f"{job['name']}.png")
        bpy.ops.render.render(write_still=True)


def render(source, trial, output, *, jobs=None, editions=("before", "after"), samples=8, tag="p10", common_scene=None):
    from yabitsu import config

    if jobs is None:
        jobs = [*game_cameras(source), *route_cameras(source)]
    work = output / "work" / f"{tag}_views"
    work.mkdir(parents=True, exist_ok=True)
    jobs_file = work / "cameras.json"
    jobs_file.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with TemporaryDirectory(prefix=f"{tag}_render_", dir=work) as directory:
        scratch = Path(directory)
        common = scratch / "common"
        if common_scene is None:
            common.mkdir()
            prepare(source, common, "common")
        else:
            common.symlink_to(common_scene.resolve(), target_is_directory=True)
        for edition in editions:
            stage = scratch / edition
            stage.mkdir()
            prepare(source if edition == "before" else trial, stage, "minoge")
            images = work / edition
            images.mkdir(exist_ok=True)
            subprocess.run([
                str(config.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
                "--python", str(Path(__file__).resolve()), "--", str(scratch), str(jobs_file),
                str(images), edition, str(samples),
            ], check=True)
    if editions == ("before", "after"):
        compare(output, jobs, tag=tag)


def compare(output, jobs, *, tag="p10"):
    from PIL import Image, ImageDraw, ImageFont

    from yabitsu import config

    work = output / "work" / f"{tag}_views"
    font = ImageFont.truetype(config.font_file("gothic"), 24)
    for index, job in enumerate(jobs, start=1):
        width, height = job["size"]
        sheet = Image.new("RGB", (2 * width + 8, height + 42), "#252728")
        pen = ImageDraw.Draw(sheet)
        for edition, label, x in (("before", "今の完成品", 0), ("after", "試し", width + 8)):
            with Image.open(work / edition / f"{job['name']}.png") as pic:
                if pic.size != (width, height):
                    raise ValueError(f"意図した描画サイズと違います: {pic.filename}")
                sheet.paste(pic, (x, 42))
            pen.text((x + 14, 6), f"{label}　｜　{job['label']}", font=font, fill="white")
        sheet.save(output / f"{tag}_compare_{index:02}.jpg", quality=95, subsampling=0)


def main():
    import argparse

    from yabitsu import config

    root = config.PROJECT_ROOT / "export"
    output = root / "plants_std/integrate"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "ac_tracks/yabitsu")
    parser.add_argument("--trial", type=Path, default=output / "build_p10.final/yabitsu")
    parser.add_argument("--output", type=Path, default=output)
    args = parser.parse_args()
    render(args.source.resolve(), args.trial.resolve(), args.output.resolve())


if __name__ == "__main__":
    if "--" in sys.argv:
        folder, jobs, output, edition, samples = sys.argv[sys.argv.index("--") + 1:]
        blender(Path(folder), Path(jobs), Path(output), edition, int(samples))
    else:
        main()
