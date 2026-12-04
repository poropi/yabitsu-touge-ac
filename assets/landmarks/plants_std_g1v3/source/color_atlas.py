"""P08の葉の色相をCSPの同種の葉へ合わせ、ゲーム用DDSを書き出す。"""
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ASSET = Path(__file__).resolve().parents[1]
ROOT = ASSET.parents[2]
WORK = ROOT / 'export/plants_std/work/p15'
PREVIOUS = ASSET.parent / 'plants_std_g1v2'
REFERENCES = ROOT / 'export/ac_tracks/yabitsu/extension/trees'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORK))
from yabitsu.kn5 import dds_bytes
from prepare import unpack


def read_image(data):
    with Image.open(io.BytesIO(data)) as image:
        return np.array(image.convert('RGBA'))


def foliage_part(array, species):
    """葉カードのUVが読む領域に絞り、幹専用領域の微小な色かぶりを除く。"""
    mask = np.ones(array.shape[:2], bool)
    if species == 'broadleaf':
        mask[:, 1792:] = False
    else:
        mask[1024:, 1024:] = False
    return mask


def stats(array, region=None):
    r, g, b, alpha = array.astype('i2').transpose(2, 0, 1)
    chroma = g - np.minimum(r, b)
    green = (alpha > 255 * .3) & (g > r) & (g > b) & (chroma >= .1 * g)
    if region is not None:
        green &= region
    hue = 120 + 60.0 * (b[green] - r[green]) / chroma[green]
    return dict(green_pixels=int(len(hue)), hue_median_deg=float(np.median(hue)),
                value_median_255=float(np.median(g[green])),
                luma_median_255=float(np.median(.2126*r[green]+.7152*g[green]+.0722*b[green])))


def shifted(source, region, delta):
    # 樹皮・枝軸を保持し、葉のRGBだけを回す。透明な葉縁にも同じ処理をかける。
    r, g, b = source[:, :, :3].astype('i2').transpose(2, 0, 1)
    keep = region & (g >= r) & (g >= b) & ((g != r) | (g != b))
    low = np.minimum(r[keep], b[keep])
    amplitude = g[keep] - low
    hue = (120.0 + 60.0 * (b[keep] - r[keep]) / amplitude + delta) / 60
    # HSVの彩度と明度を保つ。葉縁で60度（黄）をまたぐ場合も連続にする。
    secondary = amplitude * (1 - np.abs(np.mod(hue, 2) - 1))
    sector = np.floor(hue).astype(int) % 6
    zero = np.zeros_like(amplitude)
    shifted_rgb = source.copy()
    for channel, options in enumerate(((amplitude, secondary, zero, zero, secondary, amplitude),
                                       (secondary, amplitude, amplitude, secondary, zero, zero),
                                       (zero, zero, secondary, amplitude, amplitude, secondary))):
        shifted_rgb[:, :, channel][keep] = np.rint(low + np.choose(sector, options)).astype('u1')
    return Image.fromarray(shifted_rgb)


def measure_top(image, region):
    stream = io.BytesIO()
    image.save(stream, format='DDS', pixel_format='DXT5')
    return stats(read_image(stream.getvalue()), region)['hue_median_deg']


def build(species):
    sources = {}
    for path in sorted(REFERENCES.glob(f'{species}_*.zip')):
        with ZipFile(path) as archive:
            data = archive.read(f'{species}_leaf.dds')
        sources[path.name] = hashlib.sha256(data).hexdigest()
    # 現行の全バリアントは樹種ごとに同じ絵。
    assert sources and len(set(sources.values())) == 1
    reference = stats(read_image(data))
    texture = f'near_{species}'
    source = np.array(Image.open(PREVIOUS / f'{texture}.png').convert('RGBA'))
    region = foliage_part(source, species)
    old = stats(read_image((PREVIOUS/'export'/f'{texture}.dds').read_bytes()), region)
    target = reference['hue_median_deg']
    delta = target - old['hue_median_deg']
    # BC3は5:6:5の端点を持つ。PNGではなく圧縮後の中央値に最も近い回転を採る。
    trials = []
    for _ in range(6):
        candidate = shifted(source, region, delta)
        measured = measure_top(candidate, region)
        error = target - measured
        trials.append((abs(error), delta, measured))
        if abs(error) < .12:
            break
        delta += error
    _, delta, _ = min(trials)
    img = shifted(source, region, delta)
    assert np.array_equal(np.asarray(img)[:, :, 3], source[:, :, 3])
    assert np.array_equal(np.asarray(img)[~region], source[~region])
    img.save(ASSET / f'{texture}.png')
    output = ASSET / 'export' / f'{texture}.dds'
    output.write_bytes(dds_bytes(img, alpha_ref=.3, pixel_format='DXT5'))
    data = output.read_bytes()
    actual = stats(read_image(data), region)
    unpack(data, WORK / f'p15_{species}.npy')
    return dict(reference_archives_sha256=sources, csp=reference, p08=old, p15=actual,
                rotation_deg=delta, hue_error_deg=actual['hue_median_deg']-target,
                dds_sha256=hashlib.sha256(data).hexdigest(), dds_bytes=len(data))


if __name__ == '__main__':
    (ASSET / 'export').mkdir(parents=True, exist_ok=True)
    result = {'filter': 'DDS mip0, alpha/255>0.3, G>R and G>B, (G-min(R,B))/G>=0.10; P08/P15 exclude bark-only tile; hue in HSV degrees, V in 0..255.'}
    for s in ('sugi', 'hinoki', 'broadleaf'):
        result[s] = build(s)
        print(s, result[s], flush=True)
    (WORK / 'color.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
