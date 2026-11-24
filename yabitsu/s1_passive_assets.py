"""Load the saved, unlit S1 roadside models without editing their source files."""
import subprocess

import numpy as np

from . import config
from .s1_roadside import read_json


def read_model(source, work, triangles):
    work.mkdir()
    script = config.PROJECT_ROOT / "blender_scripts/export_s1_passive_assets.py"
    subprocess.run([str(config.BLENDER_EXE), "-b", "--factory-startup",
                    str(source / f"{source.name}.blend"), "--python-exit-code", "1",
                    "--python", str(script), "--", str(work.resolve())], check=True)
    parts = read_json(work / "parts.json")
    with np.load(work / "geometry.npz") as data:
        if set(data.files) != set(parts) or sum(len(data[key]) for key in data.files) != triangles:
            raise ValueError(f"{source.name}: 制作元と三角形数が一致しません")
        return [(part, data[key]) for key, part in parts.items()]


def material(manifest, work, name, part, atlas):
    if "texture" in part:
        filename = f"{atlas}.png"
        (manifest.root / filename).write_bytes((work / part["texture"]).read_bytes())
        manifest.add_material(name, texture=filename)
    else:
        manifest.add_material(name, color=part["color"])
