"""DXT1（BC1）・DXT5（BC3）の圧縮を numpy だけで行う。

4×4 の区画ごとに、色の並ぶ向き（主成分）で両端の色を決め、各画素を 4 色のどれかに割り当て、
割り当てから両端の色を最小二乗で解き直す、を数回くり返す（rgbcx・squish の range fit と同じ考え方）。
Pillow の DDS 書き出しより、文字や縞の区画の崩れがずっと小さい。
"""
import numpy as np

_W4 = np.array([1.0, 0.0, 2 / 3, 1 / 3])   # 4 色モードの各番号の c0 の重み（c0, c1, 2/3c0+1/3c1, 1/3c0+2/3c1）


def blocks(img):
    """(H, W, C) → (区画数, 16, C)。端は端の画素をくり返して 4 の倍数に広げる。"""
    h, w = img.shape[:2]
    ph, pw = -h % 4, -w % 4
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    H, W = img.shape[:2]
    return img.reshape(H // 4, 4, W // 4, 4, -1).transpose(0, 2, 1, 3, 4).reshape(-1, 16, img.shape[2])


def _to565(c):
    c = np.clip(np.rint(c), 0, 255).astype(np.int32)
    return ((c[..., 0] * 31 + 127) // 255 << 11) | ((c[..., 1] * 63 + 127) // 255 << 5) | ((c[..., 2] * 31 + 127) // 255)


def _from565(v):
    r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.float64)


def _palette(c0, c1):
    w = _W4[None, :, None]
    return c0[:, None, :] * w + c1[:, None, :] * (1 - w)


def _assign(px, pal):
    d = ((px[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
    return d.argmin(-1), d.min(-1).sum(-1)


def encode_bc1_blocks(px):
    """px: (N, 16, 3) float。戻り値 (N, 8) uint8。4 色モードだけを使う（透明なし）。"""
    n = len(px)
    mean = px.mean(1)
    cen = px - mean[:, None]
    cov = np.einsum("nki,nkj->nij", cen, cen)
    axis = np.ones((n, 3))
    for _ in range(8):
        axis = np.einsum("nij,nj->ni", cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    proj = np.einsum("nki,ni->nk", cen, axis)
    hi = mean + axis * proj.max(1, keepdims=True)
    lo = mean + axis * proj.min(1, keepdims=True)
    best_e0, best_e1 = _to565(hi), _to565(lo)
    best_idx, best_err = _assign(px, _palette(_from565(best_e0), _from565(best_e1)))
    w = _W4
    for _ in range(3):
        a = w[best_idx]; b = 1 - a
        aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
        det = aa * bb - ab * ab
        ok = np.abs(det) > 1e-9
        ax = np.einsum("nk,nkc->nc", a, px); bx = np.einsum("nk,nkc->nc", b, px)
        c0 = np.where(ok[:, None], (bb[:, None] * ax - ab[:, None] * bx) / np.where(ok, det, 1)[:, None], hi)
        c1 = np.where(ok[:, None], (aa[:, None] * bx - ab[:, None] * ax) / np.where(ok, det, 1)[:, None], lo)
        e0, e1 = _to565(c0), _to565(c1)
        idx, err = _assign(px, _palette(_from565(e0), _from565(e1)))
        better = err < best_err
        best_e0 = np.where(better, e0, best_e0); best_e1 = np.where(better, e1, best_e1)
        best_idx = np.where(better[:, None], idx, best_idx); best_err = np.where(better, err, best_err)
    e0, e1, idx = best_e0.copy(), best_e1.copy(), best_idx.copy()
    # 4 色モードは c0 > c1 が条件。逆なら入れ替えて番号も付け替える。同じなら全部 0 番。
    swap = e0 < e1
    e0[swap], e1[swap] = best_e1[swap], best_e0[swap]
    idx[swap] = np.array([1, 0, 3, 2])[idx[swap]]
    same = e0 == e1
    idx[same] = 0
    bits = (idx.astype(np.uint32) << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.zeros((n, 8), np.uint8)
    out[:, 0], out[:, 1] = e0 & 255, e0 >> 8
    out[:, 2], out[:, 3] = e1 & 255, e1 >> 8
    out[:, 4:8] = bits.view(np.uint8).reshape(n, 4)
    return out


def encode_alpha_blocks(a):
    """a: (N, 16) float。DXT5 の透明の区画（8 段モード、a0 > a1）。戻り値 (N, 8) uint8。"""
    n = len(a)
    a0 = np.clip(np.rint(a.max(1)), 0, 255).astype(np.int32)
    a1 = np.clip(np.rint(a.min(1)), 0, 255).astype(np.int32)
    flat = a0 == a1
    a1 = np.where(flat & (a0 > 0), a0 - 1, a1)
    a0 = np.where(flat & (a0 == 0), 1, a0)
    t = np.arange(8)
    w = np.where(t == 0, 1.0, np.where(t == 1, 0.0, (8 - t) / 7))   # 番号 0:a0, 1:a1, 2..7: (8-i)/7 a0 + (i-1)/7 a1
    w = np.where(t >= 2, (8 - t) / 7, w)
    pal = a0[:, None] * w + a1[:, None] * (1 - w)
    pal = np.floor(pal + 0.0)
    idx = np.abs(a[:, :, None] - pal[:, None, :]).argmin(-1).astype(np.uint64)
    bits = (idx << (3 * np.arange(16, dtype=np.uint64))).sum(1)
    out = np.zeros((n, 8), np.uint8)
    out[:, 0], out[:, 1] = a0, a1
    for i in range(6):
        out[:, 2 + i] = (bits >> np.uint64(8 * i)) & np.uint64(255)
    return out


def compress(rgba, fmt):
    """rgba: (H, W, 4) uint8。区画を上から左から並べた圧縮データを返す。"""
    b = blocks(np.asarray(rgba)).astype(np.float64)
    out = []
    step = 65536
    for s in range(0, len(b), step):
        part = b[s:s + step]
        color = encode_bc1_blocks(part[:, :, :3])
        if fmt == "DXT1":
            out.append(color)
        elif fmt == "DXT5":
            out.append(np.concatenate([encode_alpha_blocks(part[:, :, 3]), color], 1))
        else:
            raise ValueError(fmt)
    return np.concatenate(out).tobytes()
