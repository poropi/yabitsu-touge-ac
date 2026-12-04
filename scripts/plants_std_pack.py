"""plant_cardbake.py が撮った板の絵を 1 枚にまとめ、板の形（四角 2 三角形）を作る。

- 板の縁で葉が真っすぐ切れるのを隠すため、でこぼこの楕円で縁を抜く。
- 透明な所に周りの色をにじませ、縮小したときに縁が黒くならないようにする。
- 板の法線は「板の向き」と「木の中心から外向き」を混ぜる（平たく光らないように）。

使い方: python3 -m scripts.plants_std_pack export/plants_std/<name>
出力: atlas.png, cards.npz（verts, uvs, faces, normals_blender）
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def noisy_ellipse(w, h, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx + 0.5) / w * 2 - 1
    v = (yy + 0.5) / h * 2 - 1
    ang = np.arctan2(v, u)
    r = np.hypot(u, v)
    # 角度方向に 3〜7 山のゆらぎ
    edge = 0.97
    for k in rng.integers(3, 8, size=3):
        edge = edge - 0.06 * (0.5 + 0.5 * np.sin(k * ang + rng.uniform(0, 6.28)))
    return r < edge


def dilate_rgb(rgba, steps=24):
    a = rgba[..., 3] > 0
    rgb = rgba[..., :3].astype(np.float32)
    filled = a.copy()
    for _ in range(steps):
        acc = np.zeros_like(rgb); cnt = np.zeros(a.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh_f = np.roll(filled, (dy, dx), (0, 1)); sh_c = np.roll(rgb, (dy, dx), (0, 1))
            acc += sh_c * sh_f[..., None]; cnt += sh_f
        new = (~filled) & (cnt > 0)
        rgb[new] = acc[new] / cnt[new][:, None]
        filled |= new
        if filled.all():
            break
    out = rgba.copy(); out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


def main(folder):
    folder = Path(folder)
    meta = json.loads((folder / "cards.json").read_text())
    ATL = meta["atlas"]
    cards = meta["cards"]
    tiles = []
    for i, cd in enumerate(cards):
        im = np.asarray(Image.open(folder / "_tiles" / f"{i:04d}.png").convert("RGBA")).copy()
        h, w = im.shape[:2]
        mask = noisy_ellipse(w, h, i)
        im[..., 3] = np.where(mask & (im[..., 3] > 127), 255, 0).astype(np.uint8)
        tiles.append(im)
    # 高さ順の棚詰め（1 画素の余白）
    order = sorted(range(len(tiles)), key=lambda i: -tiles[i].shape[0])
    atlas = np.zeros((ATL, ATL, 4), np.uint8)
    pos = {}
    x = y = shelf = 0
    pad = 3
    for i in order:
        h, w = tiles[i].shape[:2]
        if x + w + pad > ATL:
            x = 0; y += shelf + pad; shelf = 0
        if y + h > ATL:
            raise SystemExit(f"アトラスに入りきらない（{i}）")
        atlas[y:y + h, x:x + w] = tiles[i]
        pos[i] = (x, y, w, h)
        x += w + pad; shelf = max(shelf, h)
    atlas = dilate_rgb(atlas)
    Image.fromarray(atlas).save(folder / "atlas.png")

    cc = np.array(meta["crown_c"])
    verts, uvs, faces, nrms = [], [], [], []
    for i, cd in enumerate(cards):
        c, n, up, right = (np.array(cd[k]) for k in ("c", "n", "up", "right"))
        x0, x1, y0, y1 = cd["x0"], cd["x1"], cd["y0"], cd["y1"]
        px, py, pw, ph = pos[i]
        base = len(verts)
        for (sx, sy) in ((0, 0), (1, 0), (1, 1), (0, 1)):
            p = c + right * (x0 + (x1 - x0) * sx) + up * (y0 + (y1 - y0) * sy)
            verts.append(p)
            # 撮影は上が +up、右が +right。画像の上端が y1。
            u = (px + sx * pw) / ATL
            v = 1.0 - (py + (1 - sy) * ph) / ATL   # Blender の UV（下が 0）
            uvs.append((u, v))
            out = p - cc
            out[2] *= 0.6
            out /= max(np.linalg.norm(out), 1e-6)
            nn = 0.35 * n + 0.65 * out + np.array([0, 0, 0.25])
            nrms.append(nn / np.linalg.norm(nn))
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    np.savez_compressed(folder / "cards.npz", verts=np.array(verts, np.float32), uvs=np.array(uvs, np.float32),
                        faces=np.array(faces, np.int32), normals_blender=np.array(nrms, np.float32))
    print(folder.name, "板", len(cards), "三角形", len(faces), "アトラス", ATL)


if __name__ == "__main__":
    main(sys.argv[1])
