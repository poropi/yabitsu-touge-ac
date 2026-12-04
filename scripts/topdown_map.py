"""コース全体を真上から見た絵を、kn5 の形と色の画像・extension の差し替え・木の配置表から Mac だけで描く。

- 配置（models_<layout>.ini）の kn5 を 1 本ずつ読み、部品の位置合わせ（ノードの行列）をかけて、
  画素の真ん中が三角形の中に入るかで塗る。同じ画素では一番高い所の色を残す（真上から見えるのはそこ）。
- 色は txDiffuse の画像を UV で引く。ext_config の条件なしの SHADER_REPLACEMENT で txDiffuse を
  差し替えていれば、extension の画像を使う（まとめた mg_ の画像や遠くの地面の写真もここで入る）。
- 設定で隠した部品・描かない部品・遠くだけで出る段（lodIn > 0）は描かない。
- CSP の木（extension/trees/forest_*.txt）は、葉の画像の平均の色の丸で描く。
- 向きはゲームの地図（map.png）と同じで、右が +X、下が +Z。

使い方: uv run python -m scripts.topdown_map <コースのフォルダ> <出力.png> [--layout full_kitahara_down] [--res 1.0] [--margin 300]
"""
import argparse
import fnmatch
import io
import re
import struct
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from yabitsu import ailine, kn5_slim

Image.MAX_IMAGE_PIXELS = None
SUN = np.array([0.35, 1.0, 0.35]) / np.linalg.norm([0.35, 1.0, 0.35])   # 南東の上から
MAX_TEX = 512
CHUNK = 8_000_000


def _fast_dds(b, max_side):
    """圧縮していない 32bit の dds は、max_side 以下の小さい段を直接切り出す。"""
    if b[:4] != b"DDS ":
        return None
    h, w = struct.unpack("<II", b[12:20]); mips = max(1, struct.unpack("<I", b[28:32])[0])
    flags, _, bits = struct.unpack("<I4sI", b[80:92])
    if flags & 0x4 or bits != 32:
        return None
    p = 128
    for i in range(mips):
        n = w * h * 4
        if max(w, h) <= max_side or i == mips - 1:
            a = np.frombuffer(b, np.uint8, n, p).reshape(h, w, 4)
            return a[..., [2, 1, 0, 3]]
        p += n; w, h = max(1, w // 2), max(1, h // 2)
    return None


def decode(b, max_side=MAX_TEX):
    try:
        a = _fast_dds(b, max_side)
        if a is not None:
            return a
    except Exception:
        pass
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
    except Exception:
        return None
    im = im.convert("RGBA")
    f = max(1, int(np.ceil(max(im.size) / max_side)))
    if f > 1:
        im = im.reduce(f)
    return np.asarray(im)


class Canvas:
    def __init__(self, x0, z0, w, h, res):
        self.x0, self.z0, self.w, self.h, self.res = x0, z0, w, h, res
        self.height = np.full(h * w, -np.inf, np.float32)
        self.color = np.zeros((h * w, 3), np.uint8)

    def put(self, idx, y, rgb):
        """同じ画素の中では一番高い物だけを、今までより高ければ塗る。"""
        if not len(idx):
            return
        order = np.lexsort((y, idx))
        idx, y, rgb = idx[order], y[order], rgb[order]
        last = np.r_[idx[1:] != idx[:-1], True]
        idx, y, rgb = idx[last], y[last], rgb[last]
        up = y > self.height[idx]
        self.height[idx[up]] = y[up]
        self.color[idx[up]] = rgb[up]

    def image(self):
        return Image.fromarray(self.color.reshape(self.h, self.w, 3))


def _bary_fill(cv, sx, sy, wy, tri_rgb_fn, tris, xmin, ymin, xmax, ymax, k):
    """bbox の一辺が k 画素以下の三角形の、bbox 内の全部の画素を調べて塗る。"""
    oy, ox = np.divmod(np.arange(k * k), k)
    per = max(1, CHUNK // (k * k))
    for s in range(0, len(tris), per):
        t = tris[s:s + per]
        px = xmin[s:s + per, None] + ox[None]
        py = ymin[s:s + per, None] + oy[None]
        ok = (px <= xmax[s:s + per, None]) & (py <= ymax[s:s + per, None])
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        x0, y0, x1, y1, x2, y2 = sx[a][:, None], sy[a][:, None], sx[b][:, None], sy[b][:, None], sx[c][:, None], sy[c][:, None]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
        l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
        l2 = 1 - l0 - l1
        e = -1e-4
        ok &= (l0 >= e) & (l1 >= e) & (l2 >= e)
        ti, pi = np.nonzero(ok)
        if not len(ti):
            continue
        w0, w1, w2 = l0[ti, pi], l1[ti, pi], l2[ti, pi]
        tt = t[ti]
        y = w0 * wy[tt[:, 0]] + w1 * wy[tt[:, 1]] + w2 * wy[tt[:, 2]]
        rgb, keep = tri_rgb_fn(s + ti, tt, w0, w1, w2)
        idx = (py[ti, pi] * cv.w + px[ti, pi])[keep]
        cv.put(idx, y[keep].astype(np.float32), rgb[keep])


def draw_mesh(cv, P, UV, N, tris, tex, alpha_test):
    sx = (P[:, 0] - cv.x0) / cv.res - 0.5
    sy = (P[:, 2] - cv.z0) / cv.res - 0.5
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    xmin = np.ceil(np.minimum(np.minimum(sx[a], sx[b]), sx[c])).astype(np.int64)
    xmax = np.floor(np.maximum(np.maximum(sx[a], sx[b]), sx[c])).astype(np.int64)
    ymin = np.ceil(np.minimum(np.minimum(sy[a], sy[b]), sy[c])).astype(np.int64)
    ymax = np.floor(np.maximum(np.maximum(sy[a], sy[b]), sy[c])).astype(np.int64)
    xmin, ymin = np.maximum(xmin, 0), np.maximum(ymin, 0)
    xmax, ymax = np.minimum(xmax, cv.w - 1), np.minimum(ymax, cv.h - 1)
    area = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sx[c] - sx[a]) * (sy[b] - sy[a])
    use = (xmax >= xmin) & (ymax >= ymin) & (np.abs(area) > 1e-9)
    if not use.any():
        return
    tris, xmin, ymin, xmax, ymax = tris[use], xmin[use], ymin[use], xmax[use], ymax[use]
    fn = N[tris].mean(1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
    shade = 0.55 + 0.45 * np.clip(fn @ SUN, 0, 1)

    def rgb_fn(ti, tt, w0, w1, w2):
        if tex is None:
            rgb = np.full((len(ti), 3), 150.0)
            keep = np.ones(len(ti), bool)
        else:
            h, w = tex.shape[:2]
            u = w0 * UV[tt[:, 0], 0] + w1 * UV[tt[:, 1], 0] + w2 * UV[tt[:, 2], 0]
            v = w0 * UV[tt[:, 0], 1] + w1 * UV[tt[:, 1], 1] + w2 * UV[tt[:, 2], 1]
            col = (np.mod(u, 1.0) * w).astype(np.int64) % w
            row = (np.mod(v, 1.0) * h).astype(np.int64) % h
            px = tex[row, col]
            rgb = px[:, :3].astype(np.float64)
            keep = px[:, 3] >= 128 if alpha_test else np.ones(len(ti), bool)
        rgb = np.clip(rgb * shade[ti, None], 0, 255).astype(np.uint8)
        return rgb, keep

    k = np.maximum(xmax - xmin, ymax - ymin) + 1
    lo = 0
    for hi in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 1 << 30):
        sel = np.nonzero((k > lo) & (k <= hi))[0]
        lo = hi
        if not len(sel):
            continue
        kk = int(k[sel].max())
        if kk <= 1024:
            _bary_fill(cv, sx, sy, P[:, 1], lambda ti, tt, *w: rgb_fn(sel[ti], tt, *w),
                       tris[sel], xmin[sel], ymin[sel], xmax[sel], ymax[sel], kk)
        else:
            for i in sel:   # とても大きい三角形は 1 枚ずつ、縦に切って塗る
                for y0 in range(ymin[i], ymax[i] + 1, 512):
                    y1 = min(ymax[i], y0 + 511)
                    kx = int(xmax[i] - xmin[i] + 1)
                    kk2 = max(kx, y1 - y0 + 1)
                    _bary_fill(cv, sx, sy, P[:, 1], lambda ti, tt, *w, i=i: rgb_fn(np.full(len(ti), i), tt, *w),
                               tris[i:i + 1], xmin[i:i + 1], np.array([y0]), xmax[i:i + 1], np.array([y1]), kk2)


def ext_diffuse(ini):
    """条件なしの SHADER_REPLACEMENT の txDiffuse 差し替え。({材質名の型: 画像}, {部品名の型: 画像})"""
    by_mat, by_mesh = [], []
    for head, kv in kn5_slim._blocks(ini):
        if not head.startswith("[SHADER_REPLACEMENT") or not kn5_slim._unconditional(kv):
            continue
        for k, v in kv.items():
            m = re.fullmatch(r"RESOURCE_(\d+)", k)
            if m and v == "txDiffuse" and f"RESOURCE_FILE_{m.group(1)}" in kv:
                f = kv[f"RESOURCE_FILE_{m.group(1)}"]
                by_mat += [(p, f) for p in kn5_slim._names(kv.get("MATERIALS", ""))]
                by_mesh += [(p, f) for p in kn5_slim._names(kv.get("MESHES", ""))]
    return by_mat, by_mesh


def _match(rules, name):
    hit = None
    for pat, f in rules:   # 後に書いた方が勝つ
        if fnmatch.fnmatch(name.lower(), pat.lower()):
            hit = f
    return hit


def walk(node, M, hidden, out):
    if not node.active:
        return
    if node.cls == kn5_slim.NODE_BASE:
        M = np.frombuffer(node.matrix, "<f4").reshape(4, 4).astype(np.float64) @ M
    elif node.cls == kn5_slim.NODE_MESH:
        lod_in = struct.unpack_from("<f", node.tail, 8)[0]
        if node.renderable and lod_in <= 0 and node.name not in hidden and len(node.indices):
            out.append((node, M))
    for c in node.children:
        walk(c, M, hidden, out)


def draw_kn5(cv, path, track, hidden, rules, ext_cache):
    k = kn5_slim.parse(path.read_bytes())
    texb = {n: b for _, n, b in k.textures}
    cache = {}
    items = []
    walk(k.root, np.eye(4), hidden, items)
    for node, M in items:
        if node.material >= len(k.materials):
            continue
        mat = k.materials[node.material]
        f = _match(rules[1], node.name) or _match(rules[0], mat.name)
        if f:
            if f not in ext_cache:
                p = track / "extension" / f
                ext_cache[f] = decode(p.read_bytes()) if p.is_file() else None
            tex = ext_cache[f]
        else:
            name = next((t for s, _, t in mat.textures if s == "txDiffuse"), None)
            if name not in cache:
                cache[name] = decode(texb[name]) if name in texb else None
            tex = cache[name]
        V = node.vertices.astype(np.float64)
        P = np.c_[V[:, :3], np.ones(len(V))] @ M
        N = V[:, 3:6] @ M[:3, :3]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        tris = node.indices.astype(np.int64).reshape(-1, 3)
        alpha = mat.head[0] != 0 or mat.head[1] != 0
        draw_mesh(cv, P[:, :3], V[:, 6:8], N, tris, tex, alpha)
    return len(items)


def draw_trees(cv, track):
    tdir = track / "extension" / "trees"
    kinds = {}
    for z in tdir.glob("*.zip"):
        zf = zipfile.ZipFile(z)
        ini = zf.read("tree.ini").decode("utf-8", "replace")
        h = float(re.search(r"HEIGHT\s*=\s*([\d.]+)", ini).group(1))
        w = float(re.search(r"WIDTH\s*=\s*([\d.]+)", ini).group(1))
        leaf = [n for n in zf.namelist() if n.lower().endswith("_leaf.dds")]
        rgb = np.array([60.0, 90, 45])
        if leaf:
            px = decode(zf.read(leaf[0]), 128).reshape(-1, 4).astype(np.float64)
            a = px[:, 3] / 255
            if a.sum() > 0:
                rgb = (px[:, :3] * a[:, None]).sum(0) / a.sum()
        kinds[z.name.lower()] = (h, w, rgb)
    rows = []
    for t in sorted(tdir.glob("forest_*.txt")):
        for line in t.read_text("utf-8", "replace").splitlines():
            m = re.match(r"tree:\s*([^;]+);\s*pos=\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+);.*size\s*=\s*([\d.]+)", line)
            if m and m.group(1).strip().lower() in kinds:
                h, w, rgb = kinds[m.group(1).strip().lower()]
                s = float(m.group(5))
                rows.append((float(m.group(2)), float(m.group(3)), float(m.group(4)), h * s, w * s / 2, *rgb))
    if not rows:
        return 0
    T = np.array(rows)
    cx = (T[:, 0] - cv.x0) / cv.res - 0.5
    cy = (T[:, 2] - cv.z0) / cv.res - 0.5
    rad = np.maximum(T[:, 4] / cv.res, 0.6)
    top = T[:, 1] + T[:, 3]
    R = int(np.ceil(rad.max()))
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
    ox, oy = ox.ravel(), oy.ravel()
    for s in range(0, len(T), max(1, CHUNK // len(ox))):
        sl = slice(s, s + max(1, CHUNK // len(ox)))
        px = np.rint(cx[sl])[:, None].astype(np.int64) + ox[None]
        py = np.rint(cy[sl])[:, None].astype(np.int64) + oy[None]
        dx, dy = px - cx[sl, None], py - cy[sl, None]
        d2 = (dx * dx + dy * dy) / (rad[sl, None] ** 2)
        ok = (d2 <= 1) & (px >= 0) & (py >= 0) & (px < cv.w) & (py < cv.h)
        ti, pi = np.nonzero(ok)
        if not len(ti):
            continue
        dd = d2[ti, pi]
        # 丸い木の頭として、南東から光が当たる側を明るく
        nz = np.sqrt(np.clip(1 - dd, 0, 1))
        nx, ny = dx[ti, pi] / rad[sl][ti], dy[ti, pi] / rad[sl][ti]
        lit = np.clip(nx * SUN[0] + nz * SUN[1] + ny * SUN[2], 0, 1)
        shade = 0.45 + 0.6 * lit
        rgb = np.clip(T[sl][ti, 5:8] * shade[:, None], 0, 255).astype(np.uint8)
        y = top[sl][ti] - dd * T[sl][ti, 4] * 0.5
        cv.put(py[ti, pi] * cv.w + px[ti, pi], y.astype(np.float32), rgb)
    return len(T)


def main(track, out, layout="full_kitahara_down", res=1.0, margin=300.0, bbox=None):
    track, out = Path(track), Path(out)
    ini = (track / "extension" / "ext_config.ini").read_text("utf-8", errors="replace")
    hidden = kn5_slim.hidden_meshes(ini)
    rules = ext_diffuse(ini)
    if bbox is None:
        pos = ailine.read_fast_lane(track / layout / "ai" / "fast_lane.ai")["pos"]
        bbox = (pos[:, 0].min() - margin, pos[:, 2].min() - margin, pos[:, 0].max() + margin, pos[:, 2].max() + margin)
    x0, z0, x1, z1 = bbox
    w, h = int(np.ceil((x1 - x0) / res)), int(np.ceil((z1 - z0) / res))
    cv = Canvas(x0, z0, w, h, res)
    print(f"範囲 X {x0:.0f}〜{x1:.0f}  Z {z0:.0f}〜{z1:.0f}  {w}×{h} 画素（1 画素 {res} m）", flush=True)
    files = re.findall(r"^FILE\s*=\s*(\S+)", (track / f"models_{layout}.ini").read_text("utf-8", "replace"), re.M)
    ext_cache = {}
    for f in files:
        t = time.time()
        n = draw_kn5(cv, track / f, track, hidden, rules, ext_cache)
        print(f"{f}\t部品 {n}\t{time.time() - t:.0f} 秒", flush=True)
    t = time.time()
    n = draw_trees(cv, track)
    print(f"CSP の木\t{n} 本\t{time.time() - t:.0f} 秒", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv.image().save(out)
    np.save(out.with_suffix(".height.npy"), cv.height.reshape(h, w))
    (out.with_suffix(".txt")).write_text(f"{x0} {z0} {res} {w} {h}\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track")
    ap.add_argument("out")
    ap.add_argument("--layout", default="full_kitahara_down")
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=300.0)
    ap.add_argument("--bbox", help="x0,z0,x1,z1（省くと走行線の範囲＋余白）")
    a = ap.parse_args()
    main(a.track, a.out, a.layout, a.res, a.margin,
         tuple(float(v) for v in a.bbox.split(",")) if a.bbox else None)
