"""K02の路形と、K01・K03の保存された部品の対応。"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import geo
from .kitahara_k02_infra import read_alignment
from .kitahara_k02_scene import MODEL, WORK, Layout
from .s1_roadside import read_json
from . import config

SOURCE = WORK / "build_k02.final/yabitsu"
TARGET = WORK / "build_k04.final"
GROUP = "kitahara_k04"
NEW_MODEL = "yabitsu_kitahara_k04.kn5"
ASSETS = config.PROJECT_ROOT / "assets/landmarks"
DESIGN = config.DATA_MANUAL / "kitahara_k04_layout.json"


def obsolete_overlay(name):
    for key in (*read_alignment()["walls"], *read_alignment()["fences"]):
        if name.startswith((f"1WALL_k02_{key}", f"hk_k02_{key}", f"k02_{key}_")):
            return True
    return name.startswith(("k02_intersection_", "hk_k02_intersection_", "hk_k02_utilities_", "k02_wires_"))


def rigid_transform(xyz, old_origin, new_origin, radians=0.):
    c, s = np.cos(radians), np.sin(radians)
    matrix = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    return (np.asarray(xyz) - old_origin) @ matrix + new_origin


def fit_height(z, floor):
    correction = np.asarray(floor) - np.asarray(z)
    # For any feasible fit, distributing 15 cm of tolerance keeps the
    # contact slightly on the buried side without introducing a foundation.
    dz = float((correction.min() + correction.max()) / 2 - .025)
    return dz, dz - correction


class Place(Layout):
    def __init__(self):
        super().__init__()
        self.design = read_json(DESIGN)
        self.alignment = read_alignment()
        self.assets = {family: read_json(ASSETS / f"kitahara_{family}" / "layout.json")
                       for family in ("goal", "around")}
        self.rows = {r["id"]: r for data in self.assets.values() for r in data["objects"] if r.get("placed", True)}
        self.protected = self.ribbon(29813., 29840., -2.97, 2.97)

    def project_origin(self, family):
        data = self.assets[family]
        if family == "goal":
            return np.array([*geo.to_local(*data["origin_latlon"]), data["origin_elevation_m"]])
        origin = data["origin"]
        return np.array([*geo.to_local(origin["lat"], origin["lon"]), origin["altitude_m"]])

    def offset_point(self, ident):
        row = self.rows[ident]
        return np.array(geo.to_local(row["lat"], row["lon"]))

    def source_parts(self, source):
        arrays = np.load(Path(source) / "parts.npz")
        spec = read_json(Path(source) / "parts.json")
        grouped = defaultdict(list)
        for r in spec["parts"]:
            root = np.asarray(spec["roots"][r["id"]])
            family = r["material"].split(":")[0]
            src = self.project_origin(family)
            dst = np.r_[self.offset_point(r["id"]), src[2] + root[2]]
            vertices = arrays[r["key"]].copy()
            vertices[:, :3] = rigid_transform(vertices[:, :3], root, dst)
            grouped[r["id"]].append((r, vertices, arrays[r["key"] + "_faces"]))
        arrays.close()
        return spec, grouped
