"""蓑毛の道路情報板。西の既設柱と地上の案内設備を保って上部を据え直す。"""
import numpy as np

from . import kn5_patch
from .house_kit import Parts
from .minoge_m02_stage import MODEL
from .minoge_m10_west import update_file


# 15f・17b・18b の筐体の外周。パノラマ位置での推定寸法を採用し、
# 指定運転席の低い視点にも合わせて、両側から見た画面位置を調整した。
PANEL_STATION = 173.65
PANEL_LATERAL = 1.90
PANEL_CENTER_Z = 328.53
WIDTH = 3.82
HEIGHT = 1.47
DEPTH = .26
PHOTO_BOUNDS = {"15_f": [591, 215, 771, 289], "17_b": [754, 359, 897, 416],
                "18_b": [793, 437, 875, 468]}


def remove_upper_parts(flat, layout):
    edits, counts = {}, {}
    for suffix, vertices in (("rust", 24), ("sign_info", 12), ("sign_metal", 28)):
        name = "hk_m02_signs_m02_" + suffix
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        s, d = layout.coordinates(xyz[:, :2])
        inside = ((abs(s-175.44) < .4) & (d > .70) & (d < 4.5)
                  & (xyz[:, 2] > 328.8) & (xyz[:, 2] < 329.75))
        triangles = inside[f]
        if inside.sum() != vertices or np.any(triangles.any(1) != triangles.all(1)):
            raise ValueError(f"M11 の道路情報板の上部を分離できません {name}")
        counts[name] = int(triangles.all(1).sum())
        edits[name] = kn5_patch.indices_payload(flat, node, f[~triangles.all(1)])
    return edits, counts


def apply(track, layout, manifest, group):
    removed = update_file(track / MODEL, lambda flat: remove_upper_parts(flat, layout))
    panel_xy = layout.at(PANEL_STATION, PANEL_LATERAL)[0]
    pole = layout.at(175.44, 4.33)[0]
    yaw = np.radians(112.)
    front = np.array([np.sin(yaw), np.cos(yaw)])
    across = np.array([-front[1], front[0]])
    parts = Parts()
    rear = "m12_board_housing"
    frame = "m12_board_rim"
    screen = "m12_board_screen"
    for name, color in ((rear, (.22, .20, .21)), (frame, (.57, .55, .53)),
                        (screen, (.108, .12, .13))):
        manifest.add_material(name, color=color)

    def corner(x, face_depth, height):
        return np.r_[panel_xy + x*across + face_depth*front, PANEL_CENTER_Z + height]

    def rectangle(x, y, h):
        return [corner(-x, y, -h), corner(x, y, -h), corner(x, y, h), corner(-x, y, h)]

    x, h = WIDTH/2, HEIGHT/2
    uv = [[0, 0], [1, 0], [1, 1], [0, 1]]
    front_face = rectangle(x, 0., h)
    inset = rectangle(x-.17, 0., h-.17)
    back = rectangle(x, -DEPTH, h)
    for i in range(4):
        j = (i+1) % 4
        parts.quad(frame, [front_face[i], front_face[j], inset[j], inset[i]], uv)
        parts.quad(rear, [front_face[j], front_face[i], back[i], back[j]], uv)
    parts.quad(screen, inset, uv)
    parts.quad(rear, back[::-1], uv)

    # 15f では上下二本の腕と、筐体の下に間を空けた横桟が見える。
    # 17b では裏面に桟と縦の取付金具が出る。
    for level in (h-.17, -h-.16):
        rail = corner(0., -DEPTH-.055, level)
        parts.cyl("m02_rust", np.r_[pole, rail[2]], rail, .055, seg=6)
        parts.cyl("m02_rust", corner(-x, -DEPTH-.055, level),
                  corner(x, -DEPTH-.055, level), .048, seg=6)
    for support in (-x+.15, x-.15):
        parts.cyl("m02_rust", corner(support, -DEPTH-.055, -h-.16),
                  corner(support, -DEPTH-.055, h-.17), .04, seg=6)
    for name, v, f, uvs, material, _ in parts.items("m12_board", ""):
        manifest.add_mesh(group, name, v, f, uvs, material)

    return {"contacts": [], "removed_triangles": removed, "photo_panel_bounds_px": PHOTO_BOUNDS,
            "panel_size_m": [WIDTH, HEIGHT, DEPTH], "previous_panel_size_m": [2.75, .70, .19],
            "panel_station_lateral_center_z_m": [PANEL_STATION, PANEL_LATERAL, PANEL_CENTER_Z],
            "unchanged_pole_station_lateral_m": [175.44, 4.33], "face_bearing_deg": 112.}
