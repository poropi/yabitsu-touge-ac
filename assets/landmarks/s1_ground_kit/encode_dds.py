"""AC 用 DDS の生成。リポジトリの .venv/bin/python で PNG を複数指定できる。

_normal.png は DirectX 法線（G は変換しない）。foliage_color.png は alpha test 0.3。
それ以外の非不透明アルファはシェーダーのデータとして扱い、RGB と別々に縮小する。
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from yabitsu.kn5 import _coverage_mips, dds_bytes


def next_size(image):
    return max(1, image.width // 2), max(1, image.height // 2)


def normal_levels(image):
    base = image.convert("RGB")
    yield base
    vectors = np.asarray(base, dtype=np.float32) / 127.5 - 1
    channels = [Image.fromarray(vectors[:, :, i]) for i in range(3)]
    while channels[0].size != (1, 1):
        size = next_size(channels[0])
        channels = [channel.resize(size, Image.Resampling.BOX) for channel in channels]
        mean = np.stack([np.asarray(channel) for channel in channels], axis=-1)
        length = np.linalg.norm(mean, axis=-1, keepdims=True)
        normal = np.divide(mean, length, out=np.zeros_like(mean), where=length > 1e-6)
        normal[length[:, :, 0] <= 1e-6] = (0, 0, 1)
        yield Image.fromarray(np.rint((normal + 1) * 127.5).clip(0, 255).astype(np.uint8))


def independent_channels(image):
    yield image
    while image.size != (1, 1):
        size = next_size(image)
        image = Image.merge("RGBA", [channel.resize(size, Image.Resampling.BOX) for channel in image.split()])
        yield image


def foliage_levels(image):
    image = image.convert("RGBA")
    yield image
    alpha = image.getchannel("A").convert("F")
    coverage = (np.asarray(alpha) >= 77).mean()
    for level in _coverage_mips(image, 0.3, 8):
        if max(level.size) <= 8:
            # 1ブロックに近い縮小版ではBC3のアルファ量子化で全画素が
            # 同時に閾値を越える。元の高被覆部分を残し、閾値の両側に余裕を取る。
            weights = np.asarray(alpha.resize(level.size, Image.Resampling.BOX)).ravel()
            rank = np.argsort(-weights, kind="stable")
            count = round(coverage * len(rank))
            values = np.asarray(level.getchannel("A")).flatten()
            values[rank[:count]] = np.maximum(values[rank[:count]], 140)
            values[rank[count:]] = 0
            level.putalpha(Image.fromarray(values.reshape(level.height, level.width)))
        yield level


def compress_levels(levels):
    blocks = []
    for image in levels:
        data = dds_bytes(image, pixel_format="DXT5", mipmaps=False)
        if not blocks:
            header = bytearray(data[:128])
        blocks.append(data[128:])
    if len(blocks) > 1:
        flags = struct.unpack_from("<I", header, 8)[0]
        caps = struct.unpack_from("<I", header, 108)[0]
        struct.pack_into("<I", header, 8, flags | 0x20000)
        struct.pack_into("<I", header, 108, caps | 0x400008)
    struct.pack_into("<I", header, 28, len(blocks))
    return header + b"".join(blocks)


def encode(path):
    with Image.open(path) as image:
        if path.stem.endswith("_normal"):
            data = compress_levels(normal_levels(image))
        elif path.stem == "bamboo_edge_color":
            data = dds_bytes(image.convert("RGBA"), alpha_ref=.30, pixel_format="DXT5")
        elif path.stem in {"foliage_color", "houselot_foliage_color"}:
            data = compress_levels(foliage_levels(image))
        elif image.convert("RGBA").getchannel("A").getextrema() != (255, 255):
            data = compress_levels(independent_channels(image.convert("RGBA")))
        else:
            data = dds_bytes(image.convert("RGB"), pixel_format="DXT1")
    target = path.with_suffix(".dds")
    target.write_bytes(data)
    print(f"{target.name}  {bytes(data[84:88]).decode()}  {struct.unpack_from('<I', data, 28)[0]} mip  {len(data):,} B")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        encode(path)
