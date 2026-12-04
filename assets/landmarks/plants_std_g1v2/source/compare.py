"""P08 の比較。プロジェクトの .venv/bin/python で実行する。"""
import argparse
import hashlib
from functools import lru_cache
import io
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SOURCE = Path(__file__).resolve().parent
LANDMARKS = SOURCE.parents[1]
ROOT = LANDMARKS.parents[1]
sys.path.insert(0, str(ROOT))
from yabitsu.kn5 import dds_bytes

VERSIONS = {'old': 'trees_light', 'p05': 'plants_std', 'p08': 'plants_std_g1v2'}
MODELS = [f'near_{species}_{variant}' for species in ('sugi', 'hinoki', 'broadleaf')
          for variant in ('a', 'b')]
DISTANCES = (3, 6, 10, 25)
OUTPUT = ROOT / 'export/plants_std/compare'


def decode_atlas(path, work):
    """同じ DDS の各 DXT5 ペイロードを PIL のデコーダに渡す。"""
    cache = work / hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    cache.mkdir(exist_ok=True)
    dds_path = cache / 'material.dds'
    if not dds_path.exists():
        dds_path.write_bytes(dds_bytes(Image.open(path), alpha_ref=0.3, pixel_format='DXT5'))
    dds = dds_path.read_bytes()
    height, width = struct.unpack_from('<II', dds, 12)
    count, = struct.unpack_from('<I', dds, 28)
    assert dds[:4] == b'DDS ' and dds[84:88] == b'DXT5'
    offset = 128
    paths = []
    for level in range(count):
        size = ((height + 3) // 4) * ((width + 3) // 4) * 16
        header = bytearray(dds[:128])
        struct.pack_into('<III', header, 12, height, width, size)
        struct.pack_into('<I', header, 28, 1)
        item = cache / f'mip{level}.png'
        if not item.exists():
            single = bytes(header) + dds[offset:offset + size]
            with Image.open(io.BytesIO(single)) as decoded:
                decoded.convert('RGBA').save(item)
        paths.append(str(item))
        offset += size
        height = max(1, height // 2)
        width = max(1, width // 2)
    assert offset == len(dds)
    return paths


def render(version, work, views, models):
    base = LANDMARKS / VERSIONS[version] / 'export'
    records = json.loads((base / 'models.json').read_text())['models']
    jobs = []
    for record in records:
        if record['name'] not in MODELS:
            continue
        textures = record.get('textures') or [record['texture']]
        jobs.append(dict(record=record, npz=str(base / record['npz']),
                         mips={tex: decode_atlas(base / tex, work) for tex in textures}))
    assert len(jobs) == 6
    manifest = work / f'{version}.json'
    manifest.write_text(json.dumps(jobs))
    subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1',
                    '--python', str(SOURCE / 'compare_scene.py'), '--', str(manifest), views, *models], check=True)


@lru_cache(maxsize=64)
def alpha_pixels(path):
    with Image.open(path) as im:
        return np.asarray(im.getchannel('A'))


def visible_leaf_distances(job, meta):
    """原寸窓に48×16本のレイを送り、実DDSのαと表示面から手前のヒットを測る。"""
    px, py = np.meshgrid(np.linspace(-455, 455, 48), np.linspace(-140, 140, 16))
    cam_rays = np.stack((px.ravel(), py.ravel(), np.full(px.size, -meta['focal_px'])), axis=1)
    rays = cam_rays @ np.asarray(meta['world'])[:3,:3].T
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    with np.load(job['npz']) as data:
        face_ids = np.flatnonzero(meta['keep'])
        faces = data['faces'][face_ids]
        tri = data['verts'][faces]
        uv = data['uvs'][faces]
    lengths = np.full(len(rays), np.inf)
    nearest = np.full(len(rays), -1, int)
    for fid, points, coords in zip(face_ids, tri, uv):
        e1, e2 = points[1:] - points[0]
        pv = np.cross(rays, e2)
        det = pv @ e1
        if not np.any(det > 1e-9):
            continue
        div = np.where(det > 1e-9, det, 1.)
        delta = np.array(meta['eye']) - points[0]
        b = (pv @ delta) / div
        q = np.cross(delta, e1)
        c = (rays @ q) / div
        dist = (e2 @ q) / div
        ids = np.flatnonzero((det>1e-9) & (b>=0) & (c>=0) & (b+c<=1) & (dist>.05) & (dist<lengths))
        if not ids.size:
            continue
        alpha = alpha_pixels(meta['paths'][meta['indices'][fid]])
        coord = coords[0] + b[ids,None]*(coords[1]-coords[0]) + c[ids,None]*(coords[2]-coords[0])
        h, w = alpha.shape
        xy = (coord * [1, -1] + [0, 1]) * [w, h] - .5
        x, y = np.floor(xy).astype(int).T
        u, v = (xy-np.floor(xy)).T
        a = ((1-v)*((1-u)*alpha[y%h,x%w]+u*alpha[y%h,(x+1)%w])
             + v*((1-u)*alpha[(y+1)%h,x%w]+u*alpha[(y+1)%h,(x+1)%w]))
        ids = ids[a > .3*255]
        lengths[ids] = dist[ids]
        nearest[ids] = fid
    leaves = job['record']['parts'][-1]
    return lengths[(nearest>=leaves['face_start']) & (nearest<leaves['face_end'])]


def compose(work):
    font_dir = Path('/System/Library/Fonts')
    font = lambda px: ImageFont.truetype(str(font_dir / 'ヒラギノ角ゴシック W4.ttc'), px)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = {(v, j['record']['name']): j for v in VERSIONS
            for j in json.loads((work / f'{v}.json').read_text())}
    summaries = []
    for key in MODELS:
        species = {'sugi': 'スギ', 'hinoki': 'ヒノキ', 'broadleaf': '広葉樹'}[key.split('_')[1]]
        name = species + ' ' + key[-1].upper()
        sheet = Image.new('RGB', (2840, 4270), '#f4f4ee')
        draw = ImageDraw.Draw(sheet)
        draw.text((22, 14), name + '　近景樹木の比較', font=font(44), fill='#20382d')
        draw.text((22, 85), '縦画角 43°・5120 × 1440。上は運転席（目高 1.2 m）。下は枝の高さから水平に撮った原寸。25 m は上と同じ視点。', font=font(27), fill='#20382d')
        mini = Image.new('RGB', (948, 4 * 227 + 64), '#f4f4ee')
        md = ImageDraw.Draw(mini)
        md.text((9, 3), name, font=font(25), fill='#20382d')
        for j, (version, label) in enumerate(zip(VERSIONS, ('旧 trees_light', 'P05', 'P08'))):
            x = 22 + j * 938
            draw.text((x, 145), label, font=font(34), fill='#20382d')
            md.text((j * 316 + 8, 37), label, font=font(16), fill='#20382d')
            for i, distance in enumerate(DISTANCES):
                y = 205 + i * 1015
                photo = Image.open(work / f'{version}_{key}_{distance}.png').convert('RGB')
                draw.text((x, y), f'{distance} m', font=font(27), fill='#20382d')
                overview = photo.resize((920, 647), Image.Resampling.LANCZOS)
                sheet.paste(overview, (x, y + 40))
                w, h = photo.size
                if distance < 25:
                    photo = Image.open(work / f'{version}_{key}_{distance}_level.png').convert('RGB')
                    meta = json.loads((work / f'{version}_{key}_{distance}_rays.json').read_text())
                    depths = visible_leaf_distances(jobs[(version, key)], meta)
                    reading = f'可視葉の中央値 {np.median(depths):.1f} m' if len(depths) else '測定点に可視葉なし'
                    print(version, key, distance, reading, f'({len(depths)}/768)', flush=True)
                    detail_label = f'水平・高さ {meta["target"][2]:.1f} m・枝の基準点まで {distance} m・{reading}'
                else:
                    detail_label = '運転席から 25 m・中央を原寸表示'
                detail = photo.crop((w//2-460, h//2-147, w//2+460, h//2+147))
                sheet.paste(detail, (x, y + 697))
                draw.text((x+10,y+700), detail_label, font=font(18), fill='#253626',
                          stroke_width=3, stroke_fill='#f4f4ee')
                ox, oy = x + 460, y + 40 + 323
                if distance == 25:
                    draw.rectangle((ox-207, oy-66, ox+207, oy+66), outline='#e9efde', width=2)
                mini.paste(overview.resize((312, 219), Image.Resampling.LANCZOS), (j*316, 64+i*227))
        sheet.save(OUTPUT / f'p08_g1_compare_{key[5:]}.jpg', quality=95, subsampling=0)
        summaries.append(mini)
    image = Image.new('RGB', (3*968+28, 2*990+110), '#f4f4ee')
    d = ImageDraw.Draw(image)
    d.text((18, 9), 'G1　全 6 種の比較', font=font(40), fill='#20382d')
    d.text((18, 69), '各組の上から 3・6・10・25 m。種類別の画像には枝の高さから撮影した原寸を併記。', font=font(23), fill='#20382d')
    for i, item in enumerate(summaries):
        x, y = 15 + (i//2)*968, 110 + (i%2)*990
        image.paste(item, (x, y))
    image.save(OUTPUT / 'p08_g1_compare.jpg', quality=94, subsampling=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path)
    parser.add_argument('--versions', nargs='*', choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument('--models', nargs='*', choices=MODELS, default=[])
    parser.add_argument('--views', choices=('all','level'), default='all')
    parser.add_argument('--compose', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = (args.work or Path(tmp)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        for version in args.versions:
            render(version, work, args.views, args.models)
        if args.compose or args.versions == list(VERSIONS):
            compose(work)
