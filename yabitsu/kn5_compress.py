"""画像を圧縮形式（透明なし DXT1・透明あり DXT5）に置き換える。kn5 の中の画像と、単独の dds の両方に使う。

- 色の画像か凹凸用の画像かは、材質のどの枠（スロット）で使われているかで決める。光り方などの数値を入れた枠
  （txMaps など）の画像は触らない。
- ミップの段は元の中身を 1 段ずつ圧縮する（作り直さない）。縦横が 4 の倍数でない画像は、各段を 4 の倍数の
  大きさに少しだけ拡大してから圧縮する（D3D は圧縮画像の一番大きい段に 4 の倍数を求める）。
- 圧縮の後の違いが大きい画像（文字・細い縞など）は、置き換えずに元のまま残す。
"""
import io
import struct

import numpy as np
from PIL import Image

from . import dxt, kn5_slim

COLOR_SLOTS = {"txDiffuse", "txDetail"}
NORMAL_SLOTS = {"txNormal", "txNormalDetail", "txDetailNM"}
NORMAL_SUFFIXES = ("_nm", "_normal")
MAX_MEAN_ERROR = 6.0     # 一番大きい段の画素の平均の違い（0〜255）の上限
MAX_BLOCK_ERROR = 40.0   # 4×4 の区画ごとの違いの平均の、上から 0.1% の値の上限（文字や縞の崩れを捉える）
KEPT = "そのまま"


def _header(b):
    if b[:4] != b"DDS ":
        return None
    h, w = struct.unpack("<II", b[12:20])
    mips = struct.unpack("<I", b[28:32])[0]
    pf_flags, fourcc, bits = struct.unpack("<I4sI", b[80:92])
    masks = struct.unpack("<4I", b[92:108])
    return w, h, max(mips, 1), pf_flags, fourcc, bits, masks


def rgba_levels(b):
    """圧縮していない 32bit（BGRA）の dds なら、各段の RGBA 画像の一覧。それ以外は None。"""
    hd = _header(b)
    if hd is None:
        return None
    w, h, mips, pf_flags, _, bits, masks = hd
    if pf_flags & 0x4 or bits != 32 or masks != (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000):
        return None
    levels, p = [], 128
    for _ in range(mips):
        n = w * h * 4
        if p + n > len(b):
            return None
        levels.append(Image.frombuffer("RGBA", (w, h), b[p:p + n], "raw", "BGRA", 0, 1).copy())
        p += n
        w, h = max(1, w // 2), max(1, h // 2)
    return levels if p == len(b) else None


def to_multiple_of_4(levels):
    """一番大きい段が 4 の倍数でなければ、4 の倍数の大きさの段の並びに置き換える（中身は元の各段を拡大）。"""
    w, h = levels[0].size
    if not (w % 4 or h % 4):
        return levels
    w4, h4 = w + (-w % 4), h + (-h % 4)
    sizes = [(w4, h4)]
    if len(levels) > 1:
        while sizes[-1] != (1, 1):
            sizes.append((max(1, sizes[-1][0] // 2), max(1, sizes[-1][1] // 2)))
    return [levels[min(i, len(levels) - 1)].resize(s, Image.LANCZOS) for i, s in enumerate(sizes)]


def dds(levels, fmt):
    payload = [dxt.compress(np.asarray(lv.convert("RGBA")), fmt) for lv in levels]
    w, h = levels[0].size
    flags, caps = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, 0x1000
    if len(levels) > 1:
        flags |= 0x20000
        caps |= 0x400000 | 0x8
    pixfmt = struct.pack("<2I4s5I", 32, 4, fmt.encode("ascii"), *([0] * 5))
    header = struct.pack("<7I", 124, flags, h, w, len(payload[0]), 0, len(levels)) + b"\0" * 44 + pixfmt \
        + struct.pack("<5I", caps, 0, 0, 0, 0)
    return b"DDS " + header + b"".join(payload)


def errors(reference, after):
    """reference（RGBA 画像）と圧縮後の dds の一番大きい段の違い。(平均, 区画の上から 0.1%)。
    透明な画素の色は見えないので、前後とも透明な画素の色の違いは数えない。"""
    a = np.asarray(reference.convert("RGBA"), np.int16)
    b = np.asarray(Image.open(io.BytesIO(after)).convert("RGBA"), np.int16)
    if a.shape != b.shape:
        return float("inf"), float("inf")
    e = np.abs(a - b)
    seen = (a[..., 3] > 0) | (b[..., 3] > 0)
    e[..., :3] *= seen[..., None]
    mean = float(e.mean())
    px = e.max(2)
    h, w = px.shape
    if h < 4 or w < 4:
        return mean, float(px.max())
    blk = px[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4).mean((1, 3))
    return mean, float(np.percentile(blk, 99.9))


def compress_dds(b, kind="color"):
    """1 枚の dds を圧縮する。戻り値 (新しいバイト列か None, 形式, 平均の違い, 区画の違い)。
    None は「元のまま」（圧縮していない 32bit でない・違いが大きい）。"""
    levels = rgba_levels(b)
    if levels is None:
        return None, KEPT, 0.0, 0.0
    levels = to_multiple_of_4(levels)
    opaque = all(np.asarray(lv)[..., 3].min() == 255 for lv in levels)
    fmt = "DXT1" if opaque else "DXT5"
    nb = dds(levels, fmt)
    mean, block = errors(levels[0], nb)
    if mean > MAX_MEAN_ERROR or block > MAX_BLOCK_ERROR:
        return None, KEPT, mean, block
    return nb, fmt, mean, block


def textures_by_kind(k: kn5_slim.Kn5):
    """{名前: "color" か "normal"}。全部の使い道が同じ種類の枠の画像だけを載せる。"""
    uses = {}
    for m in k.materials:
        for slot, _, t in m.textures:
            kind = "color" if slot in COLOR_SLOTS else "normal" if slot in NORMAL_SLOTS else "other"
            uses.setdefault(t, set()).add(kind)
    out = {}
    for t, kinds in uses.items():
        if len(kinds) != 1 or "other" in kinds:
            continue
        kind = kinds.pop()
        if kind == "color" and t.rsplit(".", 1)[0].lower().endswith(NORMAL_SUFFIXES):
            continue
        out[t] = kind
    return out


def compress(k: kn5_slim.Kn5, kinds=("color",)) -> list:
    """kn5 の画像を置き換える。戻り値は (名前, 形式, 前のバイト数, 後のバイト数, 平均の違い, 区画の違い) の一覧。"""
    which = {n: kd for n, kd in textures_by_kind(k).items() if kd in kinds}
    rows, out = [], []
    for kind, name, b in k.textures:
        if name not in which:
            out.append((kind, name, b))
            continue
        nb, fmt, mean, block = compress_dds(b, which[name])
        rows.append((name, fmt, len(b), len(nb or b), mean, block))
        out.append((kind, name, nb or b))
    k.textures = out
    return rows


def check_same_except_images(before: kn5_slim.Kn5, after: kn5_slim.Kn5, changed: set):
    """形・部品・材質は 1 バイトも違わず、画像は changed の物だけが、許した違いの範囲で変わったことを確かめる。"""
    bt = {n: b for _, n, b in before.textures}
    at = {n: b for _, n, b in after.textures}
    if list(bt) != list(at):
        raise ValueError("画像の並びが変わった")
    for n in bt:
        if n in changed:
            ref = to_multiple_of_4(rgba_levels(bt[n]))[0]
            mean, block = errors(ref, at[n])
            if mean > MAX_MEAN_ERROR or block > MAX_BLOCK_ERROR:
                raise ValueError(f"画像 {n} の中身が変わりすぎた")
        elif bt[n] != at[n]:
            raise ValueError(f"画像 {n} の中身が変わった")
    bare_b = kn5_slim.Kn5(before.head, [(k, n, b"") for k, n, _ in before.textures], before.materials, before.root)
    bare_a = kn5_slim.Kn5(after.head, [(k, n, b"") for k, n, _ in after.textures], after.materials, after.root)
    kn5_slim.check_same_look(bare_b, bare_a, set(), {})
