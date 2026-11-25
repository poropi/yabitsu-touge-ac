"""北原の減速帯と、K01で指定した昼の信号現示を試験版へ組み込む。"""
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, kn5, kn5_patch
from .kitahara_k02_scene import MODEL
from .kitahara_k04_layout import NEW_MODEL
from .kitahara_k05_finish import mesh_payload, write_model

# 720 × 480 に縮小したストリートビュー上の x と、手前からの帯の端の y。
# 最後の1本の手前端は、3本目の次のすき間を測るために含める。
# 画面で切れた帯は除き、k16_b には塗装が見えない。
PHOTO_EDGES = {
    "k16_f": (385, [440, 412, 369, 357, 332, 326, 312]),
    "k17_f": (350, [463, 434, 375, 360, 332, 324, 309]),
    "k18_f": (340, [411, 396, 351, 341, 319, 314, 301]),
    "k16_b": (310, []),
    "k17_b": (300, [425, 406, 375, 360, 335, 326, 310]),
    "k18_b": (340, [406, 386, 347, 338, 318, 314, 301]),
    "k19_b": (332, [392, 370, 344, 333, 317, 312, 301]),
    "k20_b": (337, [415, 398, 356, 342, 324, 317, 305]),
}
POST_FOOT_Y = [416, 353, 324, 306, 295, 288]
FIRST, PITCH, DEPTH, COUNT = 29742.60, 1.84, .56, 34
SIGNAL_ATLAS = config.PROJECT_ROOT / "assets/landmarks/s1_signal_uehara/artwork/signal_atlas.png"
# K04 の部品表の灯色別材質。K01 の scene['signal_r70']=3, ['signal_r64']=1。
LENSES = {
    124: ("p64", "green", 3), 125: ("p64", "red", 4),
    126: ("p70", "green", 3), 127: ("p70", "red", 4),
    128: ("r64", "green", 0), 129: ("r64", "red", 2), 130: ("r64", "yellow", 1),
    131: ("r70", "green", 0), 132: ("r70", "red", 2), 133: ("r70", "yellow", 1),
}
ASPECT = {"p64": "red", "p70": "green", "r64": "green", "r70": "red"}


def photo_measurements():
    from scipy.optimize import curve_fit

    def perspective(distance, horizon, scale, origin):
        return horizon + scale / (distance + origin)

    (horizon, scale, _), _ = curve_fit(
        perspective, np.arange(len(POST_FOOT_Y)) * 2., POST_FOOT_Y,
        p0=(240., 700., 4.))
    report = {}
    for name, (x, edges) in PHOTO_EDGES.items():
        # k16_f の支柱列による奥行き縮尺を同じ画角の写真にも適用した概算。
        distances = scale / (np.array(edges) - horizon)
        differences = np.diff(distances)
        report[name] = {"x": x, "y": edges,
                        "帯の奥行き概算m": differences[::2].round(2).tolist(),
                        "次の帯までのすき間概算m": differences[1::2].round(2).tolist()}
    return {"読取画面px": [720, 480], "k16_fの右側支柱根元y": POST_FOOT_Y,
            "支柱間隔m": 2., "地平線y": round(horizon, 2), "縮尺": round(scale, 2),
            "写真": report}


def paint(track, temporary, placement):
    # 車線の横断勾配を保ち、対向車線側にはみ出さない。
    lateral = np.array([-3.11, -2.365, -1.62, -.875, -.13])
    t = np.linspace(0., DEPTH, 3)
    ix = np.arange(len(lateral) * len(t)).reshape(len(t), len(lateral))
    corners = np.stack([ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:]], axis=-1)
    faces = kn5._triangles(corners.reshape(-1, 4))
    starts = FIRST + np.arange(COUNT) * PITCH
    with kn5_patch.open_flat(track / MODEL) as flat:
        edits = {n: b"" for n in flat.nodes if n.startswith("LINES_k05_green_")}
        if len(edits) != 30:
            raise ValueError("入力のK05減速帯30本を特定できません")
        additions = {}
        material = flat.materials.index("k02_green")
        for i, start in enumerate(starts):
            name = f"LINES_k05_green_{i:02}_00"
            xy = placement.layout.at(np.repeat(start + t, len(lateral)), np.tile(lateral, len(t)))
            xyz = np.c_[xy, placement.surface.road_z(xy) + .016]
            blob = mesh_payload(name, xyz, faces, xy / 4., material)
            (edits if name in edits else additions)[name] = blob
        write_model(temporary / MODEL, flat, edits, additions=additions)
    (temporary / MODEL).replace(track / MODEL)
    return sorted(edits.keys() | additions.keys()), starts.round(3).tolist()


def signals(track, temporary):
    textures, edits, heads = {}, {}, {}
    with Image.open(SIGNAL_ATLAS) as source, kn5_patch.open_flat(track / NEW_MODEL) as flat:
        atlas = source.convert("RGB")
        for index, (phase, hue, tile) in LENSES.items():
            material = flat.materials.index(f"k04_asset_{index:03}")
            texture = flat.diffuse_textures[material]
            assert flat.diffuse_textures.count(texture) == 1
            lit = ASPECT[phase] == hue
            row = 0 if lit else 1
            # 上原入口と同じ図柄の消灯ガラス、点灯したLED、人形の光学面。
            lens = atlas.crop((128*tile, 128*row, 128*(tile+1), 128*(row+1)))
            if not lit:
                # 日中の点灯と反射光を運転席から区別できるようにする。
                lens = lens.point(lambda channel: round(channel * .52))
            textures[texture] = kn5.dds_bytes(lens.convert("RGBA"))
            lamps = [node for node in flat.nodes.values() if node.sphere and node.material == material]
            assert lamps and all(node.name.startswith("k04_sign_signal_") for node in lamps)
            for node in lamps:
                v, faces = node.mesh(flat.data)
                vertices = v.copy()
                # K04 already carries each lamp's exact upper-left atlas UV rectangle.
                vertices[:, 6] = vertices[:, 6]*8 - tile
                vertices[:, 7] = vertices[:, 7]*4 - 1
                assert vertices[:, 6:8].min() >= 0 and vertices[:, 6:8].max() <= 1
                edits[node.name] = kn5_patch.indices_payload(flat, node, faces, vertices)
                size = 10 if phase.startswith("p") else 18
                assert len(faces) % size == 0
                heads[phase, hue] = heads.get((phase, hue), 0) + len(faces) // size
        write_model(temporary / NEW_MODEL, flat, edits, textures=textures)
    (temporary / NEW_MODEL).replace(track / NEW_MODEL)
    counts = {phase: heads[phase, hue] for phase, hue in ASPECT.items()}
    assert counts == {"p64": 4, "p70": 2, "r64": 4, "r70": 1}
    return sorted(edits), counts


def apply_road(track, temporary, placement):
    """K05コピーに適用し、監査用の変更部品・実寸・読取点を返す。"""
    track, temporary = Path(track), Path(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    paint_nodes, starts = paint(track, temporary, placement)
    lens_nodes, heads = signals(track, temporary)
    return {"changed_nodes": {MODEL: paint_nodes, NEW_MODEL: lens_nodes},
            "paint_stations": starts, "stripe_pitch_m": PITCH, "stripe_length_m": DEPTH,
            "stripe_gap_m": round(PITCH - DEPTH, 2), "paint_readings": photo_measurements(),
            "signal_heads": heads, "day_aspect": ASPECT}
