"""道路から1:2超の草面への見通しを、試験KN5の描画面で調べる。"""
import argparse
from io import BytesIO
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import shapely

from . import config, kn5_patch
from .kominoge_stage import circle_hits, in_bbox, write_json
from .minoge_m02_ground import Layout, WORK
from .s1_roadside import model_files


def visibility(stage, output, *, camera_file=None, scene_cache=None, ground_filter=None, eye_positions=None,
               triangle_filter=None):
    track = stage/"yabitsu"
    layout = Layout()
    scope = layout.scope
    extension = stage/"m07_prepared.json"
    if extension.is_file():
        from shapely.geometry import shape
        scope = scope.union(shape(json.loads(extension.read_text())["lots"]["area_enu"]))
    rings = [shapely.get_coordinates(ring) for polygon in shapely.get_parts(scope) for ring in shapely.get_rings(polygon)]
    bounds = scope.buffer(55.).bounds
    vertices, faces, texcoords, material_ids, grass_ids = [], [], [], [], []
    textures, names = {}, []
    offset = 0
    labels = []
    objects = {}
    if camera_file:
        from scipy.spatial import cKDTree
        from .minoge_m06_audit import source_placements
        layout_file = stage/("m07_placement.json" if (stage/"m07_placement.json").exists() else "verification_m06.json")
        house = source_placements(json.loads(layout_file.read_text()))["m03_H14"]
        house_tree = cKDTree(house.xyz)
    cameras = json.loads((WORK/"build_m06.finish/comparison_m06.json").read_text())["camera_jobs"]
    eyes = ({tuple(j["position"]) for j in cameras if "station_s2_m" in j}
            if eye_positions is None else {tuple(eye) for eye in eye_positions})
    if scene_cache is not None:
        scene_cache.mkdir(exist_ok=True, parents=True)
    workspace = nullcontext(scene_cache) if scene_cache is not None else TemporaryDirectory(dir=output.parent)
    with workspace as temp:
        scratch = Path(temp)
        for file in model_files((track/"models_s2_up.ini").read_bytes()):
            with kn5_patch.open_flat(track/file) as flat:
                for n in flat.nodes.values():
                    if not n.sphere or not flat.data[n.end-1] or not circle_hits(n.sphere,bounds):
                        continue
                    if n.name.startswith(("TREES_s1_", "env_city", "env_signal", "env_window")):
                        continue
                    v, f = n.mesh(flat.data)
                    world = kn5_patch.world_vertices(v)
                    f = f[in_bbox(world[f,:2],bounds)]
                    if not len(f):
                        continue
                    used, remap = np.unique(f,return_inverse=True)
                    xyz = world[used].astype("f4")
                    idx = remap.reshape(-1,3)
                    if camera_file:
                        label = n.name
                        codes = np.full(len(idx),objects.setdefault(label,len(objects)),np.int32)
                        if "m04_approved_" in label:
                            near = house_tree.query(xyz)[0] < .00019
                            codes[near[idx].all(1)]=objects.setdefault("H14",len(objects))
                        labels.append(codes)
                    faces.append(idx+offset)
                    offset += len(xyz)
                    vertices.append(xyz)
                    texcoords.append(v[used,6:8])  # KN5 V increases down the saved DDS.
                    mat = n.material
                    key = (file,mat)
                    alpha_id = -1
                    if flat.alpha_tested[mat] or flat.blend[mat]:
                        if key not in textures:
                            lo,hi = flat.texture_ranges[flat.diffuse_textures[mat]]
                            with Image.open(BytesIO(flat.data[lo:hi])) as im:
                                alpha = np.asarray(im.convert("RGBA").getchannel("A"))
                            ref = flat.alpha_ref[mat] if flat.alpha_tested[mat] else .95
                            textures[key] = len(textures)
                            np.save(scratch/f"alpha_{textures[key]}.npy",alpha>=round(255*ref))
                        alpha_id = textures[key]
                    material_ids.append(np.full(len(idx),alpha_id,np.int16))
                    grass = np.full(len(idx),-1,np.int32)
                    old_grass = n.name.startswith("1GRASS_") and flat.materials[mat] in ("ground","m02_ground","m04_ground")
                    # An exposed soil skin between the new plants cannot certify a covered slope.
                    inspect_ground = old_grass or flat.materials[mat] == "m07_bank_soil"
                    if ground_filter is not None:
                        inspect_ground = ground_filter(n.name, flat.materials[mat])
                    if inspect_ground:
                        tri = xyz[idx].astype(float)
                        normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
                        steep = (abs(normal[:,2])>1e-8)&(np.hypot(normal[:,0],normal[:,1])>.5*abs(normal[:,2]))
                        if triangle_filter is not None and steep.any():
                            steep[steep] = triangle_filter(file, n.name, tri[steep])
                        if steep.any():
                            inside = shapely.intersects(scope,shapely.polygons(tri[steep,:,:2]))
                            grass[np.flatnonzero(steep)[inside]]=len(names)
                            names.append(n.name)
                    grass_ids.append(grass)
        np.savez(scratch/"scene.npz",xyz=np.vstack(vertices), faces=np.vstack(faces),
                 uv=np.vstack(texcoords), mat=np.concatenate(material_ids), grass=np.concatenate(grass_ids),
                 cameras=np.array(sorted(eyes)),scope=np.vstack(rings), ring_sizes=np.array([len(r) for r in rings]))
        write_json(scratch/"names.json",names)
        script = "minoge_m07_rays.py"
        if camera_file:
            script = "minoge_m07_view_counts.py"
            np.save(scratch/"labels.npy",np.concatenate(labels))
            write_json(scratch/"object_names.json",list(objects))
            write_json(scratch/"cameras.json",json.loads(camera_file.read_text()))
        subprocess.run([str(config.BLENDER_EXE),"-b","--factory-startup","--python-exit-code","1",
                        "--python",str(config.PROJECT_ROOT/"blender_scripts"/script),
                        "--",str(scratch),str(output)],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cameras",type=Path)
    parser.add_argument("--scene-cache",type=Path,help="CSP樹木の追加検査に使う三角形・透過画像の保存先")
    args = parser.parse_args()
    visibility(args.stage.resolve(),args.output.resolve(),camera_file=args.cameras,scene_cache=args.scene_cache)
