"""標準の草木（export/plants_std/<name>/）を並べた kn5 を作る。

置き方の JSON: [{"plant": "bl_small", "x": -20.0, "z": -40.0, "rot": 30, "scale": 1.0, "y": null}, ...]
  x, z は AC の座標。y を省くと、地面の kn5（--ground）の三角形から高さを求める。
葉の板は ksTree（アルファテスト）、幹は ksPerPixel。絵は DXT5／DXT1 の縮小版付き。

使い方:
  python3 -m scripts.plants_std_kn5 <置き方.json> <出力.kn5> [--ground yabitsu_main.kn5 ...]
"""
import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from yabitsu import kn5
from yabitsu.kn5 import C, NODE_BASE, VERSION, _Out, _tangents, _write_mesh, dds_bytes, read_kn5

ROOT = Path("export/plants_std")
LEAF_PROPS = {"ksAmbient": 0.30, "ksDiffuse": 0.30, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
              "ksEmissive": 0.0, "ksAlphaRef": 0.30}
WOOD_PROPS = {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.02, "ksSpecularEXP": 5.0,
              "ksEmissive": 0.0, "ksAlphaRef": 0.0}


def ground_height_fn(paths):
    tris = []
    for p in paths:
        d = read_kn5(p)

        def walk(n):
            if "vertices" in n and (n["name"].startswith(("1GRASS", "1ROAD", "1KERB", "1SAND", "mtsplit", "visual_1GRASS", "visual_1ROAD"))):
                v = n["vertices"][:, :3]
                tris.append(v[n["indices"].reshape(-1, 3).astype(int)])
            for c in n["children"]:
                walk(c)
        walk(d["root"])
    T = np.concatenate(tris)
    lo = T[:, :, [0, 2]].min(1); hi = T[:, :, [0, 2]].max(1)

    def h(x, z):
        m = (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= z) & (hi[:, 1] >= z)
        best = None
        for t in T[m]:
            a, b, c = t[:, [0, 2]]
            v0, v1, v2 = b - a, c - a, np.array([x, z]) - a
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
            w = (v0[0] * v2[1] - v2[0] * v0[1]) / den
            if u >= -1e-6 and w >= -1e-6 and u + w <= 1 + 1e-6:
                y = t[0, 1] + u * (t[1, 1] - t[0, 1]) + w * (t[2, 1] - t[0, 1])
                best = y if best is None else max(best, y)
        if best is None:
            raise SystemExit(f"地面が見つからない ({x}, {z})")
        return float(best)
    return h


def to_ac(verts_b, rot_deg, scale, pos_ac):
    a = math.radians(rot_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    vb = (verts_b * scale) @ R.T
    return vb @ C.T + pos_ac, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout"); ap.add_argument("out"); ap.add_argument("--ground", nargs="*", default=[])
    args = ap.parse_args()
    layout = json.loads(Path(args.layout).read_text())
    gh = ground_height_fn(args.ground) if any(it.get("y") is None for it in layout) else None

    textures, materials, meshes = {}, [], []
    mat_index = {}

    def material(name, shader, tex_name, props, alpha):
        if name not in mat_index:
            mat_index[name] = len(materials)
            materials.append((name, shader, tex_name, props, alpha))
        return mat_index[name]

    for k, it in enumerate(layout):
        p = ROOT / it["plant"]
        y = it["y"] if it.get("y") is not None else gh(it["x"], it["z"])
        pos = np.array([it["x"], y - 0.05, it["z"]])
        tex = f"plants_{it['plant']}_leaves.dds"
        if tex not in textures:
            textures[tex] = dds_bytes(Image.open(p / "atlas.png"), alpha_ref=0.3, pixel_format="DXT5")
        mid = material(f"plants_{it['plant']}_leaves", "ksTree", tex, LEAF_PROPS, True)
        d = np.load(p / "cards.npz")
        pa, R = to_ac(d["verts"], it.get("rot", 0), it.get("scale", 1.0), pos)
        nrm = (d["normals_blender"] @ R.T) @ C.T
        uv = np.c_[d["uvs"][:, 0], 1.0 - d["uvs"][:, 1]]
        tris = d["faces"]
        meshes.append((f"plants_{k:03d}_{it['plant']}_cards", pa, nrm, uv, tris, mid))
        cfg = json.loads((ROOT / "cfg" / f"{it['plant']}.json").read_text())
        if cfg.get("core"):
            # 生け垣の芯：葉の板の内側に暗い緑の箱（向こうが透けないように）
            lo, hi = d["verts"].min(0), d["verts"].max(0)
            mid_, half = (lo + hi) / 2, (hi - lo) / 2 * np.array([0.80, 0.72, 0.85])
            half[2] = (hi[2] - lo[2]) * 0.85 / 2
            mid_[2] = lo[2] + half[2] + 0.02
            corners = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)
            cv = corners * half + mid_
            cf = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                           [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
            ctex = "plants_core_green.dds"
            if ctex not in textures:
                textures[ctex] = dds_bytes(Image.new("RGB", (4, 4), (34, 46, 22)), pixel_format="DXT1")
            cm = material("plants_core_green", "ksPerPixel", ctex, WOOD_PROPS, False)
            pc, _ = to_ac(cv, it.get("rot", 0), it.get("scale", 1.0), pos)
            cn = (cv - mid_); cn /= np.linalg.norm(cn, axis=1, keepdims=True)
            cn = (cn @ R.T) @ C.T
            meshes.append((f"plants_{k:03d}_{it['plant']}_core", pc, cn, np.zeros((8, 2)), cf, cm))
        for w in json.loads((p / "wood.json").read_text()):
            wtex = f"plants_{it['plant']}_{Path(w['file']).stem}.dds"
            if wtex not in textures:
                img = Image.open(w["texture"]).convert("RGB")
                img = img.resize((1024, 1024), Image.LANCZOS)
                textures[wtex] = dds_bytes(img, pixel_format="DXT1")
            wm = material(f"plants_{it['plant']}_{Path(w['file']).stem}", "ksPerPixel", wtex, WOOD_PROPS, False)
            dw = np.load(p / w["file"])
            pw, _ = to_ac(dw["verts"], it.get("rot", 0), it.get("scale", 1.0), pos)
            nw = (dw["normals_blender"] @ R.T) @ C.T
            uvw = np.c_[dw["uvs"][:, 0], 1.0 - dw["uvs"][:, 1]]
            meshes.append((f"plants_{k:03d}_{it['plant']}_{Path(w['file']).stem}", pw, nw, uvw, dw["faces"], wm))

    o = _Out()
    o.raw(b"sc6969"); o.pack("i", VERSION)
    o.pack("i", len(textures))
    for tname, data in textures.items():
        o.pack("i", 1); o.string(tname); o.pack("i", len(data)); o.raw(data)
    o.pack("i", len(materials))
    for name, shader, tex_name, props, alpha in materials:
        o.string(name); o.string(shader)
        o.pack("B?i", 0, alpha, 0)
        o.pack("i", len(props))
        for pname, val in props.items():
            o.string(pname); o.pack("10f", val, *([0.0] * 9))
        o.pack("i", 1); o.string("txDiffuse"); o.pack("i", 0); o.string(tex_name)
    o.pack("i", NODE_BASE); o.string("plants_std"); o.pack("i?", len(meshes), True)
    o.pack("16f", *np.eye(4).ravel())
    for name, pos, nrm, uv, tris, mid in meshes:
        tris = np.asarray(tris)
        if len(pos) > 65535:
            raise SystemExit(f"{name}: 頂点が多すぎる {len(pos)}")
        tan = _tangents(pos, uv, nrm, tris)
        _write_mesh(o, name, pos.astype(np.float32), nrm.astype(np.float32), uv, tan, tris, mid, True)
    Path(args.out).write_bytes(o.b.getvalue())
    n_tris = sum(len(m[4]) for m in meshes)
    print(f"{args.out}: 部品 {len(meshes)} 三角形 {n_tris:,} 絵 {len(textures)} 大きさ {Path(args.out).stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
