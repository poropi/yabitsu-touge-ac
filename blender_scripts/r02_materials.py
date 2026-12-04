"""自作材質の色見本をタイルに焼き、ゲーム用DDSの全レベルを復号する。"""
import hashlib
import io
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yabitsu.kn5 import dds_bytes
from r02_vegetation_tiles import crown_tile, spray_tile

TILE = 64


def colour_tile(name, rgb, style):
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:TILE, 0:TILE]
    grain = rng.normal(0, 1, (TILE, TILE))
    broad = np.asarray(Image.fromarray(rng.normal(0, 1, (6, 6)).astype('f')).resize(
        (TILE, TILE), Image.Resampling.BICUBIC))
    if style == 'stone':
        variation = grain * 5 + broad * 8
    elif style == 'wood':
        variation = 3*np.sin(x*.43+1.8*np.sin(y*.028)) + grain*2 + broad*4
    elif style == 'leaf':
        variation = (y/TILE-.5)*12 + grain*1.4 + broad*4
    else:
        variation = grain*.9 + broad*1.7
    return Image.fromarray(np.uint8(np.clip(np.array(rgb) + variation[:,:,None], 0, 255)))


def wire_tile(rgb):
    # 一辺のタイルに菱形1個。境界で線が連続し、交点の片方の線は少し暗くなる。
    size = 128
    y, x = (np.mgrid[0:size, 0:size]+.5)/size
    def distance(z):
        return abs(z - np.round(z))
    a, b = distance(x+y-.5), distance(x-y-.5)
    alpha = np.clip((.0275 - np.minimum(a, b)) * size + .5, 0, 1)
    light = 8*np.cos(np.minimum(a,b)/.03 * np.pi) - (a>b)*4
    pixels = np.dstack((np.clip(np.array(rgb)+light[:,:,None],0,255),alpha*255))
    return Image.fromarray(pixels.round().astype('uint8'))


def decode_levels(data):
    """個別のBCペイロードを独立したDDSとしてPillowで開く。切り詰めも検出。"""
    h,w=struct.unpack_from('<II',data,12)
    count=struct.unpack_from('<I',data,28)[0]
    codec=data[84:88]
    block={b'DXT1':8,b'DXT5':16}[codec]
    assert count == 1+int(math.log2(max(w,h)))
    pos=128
    for level in range(count):
        length=((w+3)//4)*((h+3)//4)*block
        header=bytearray(data[:128])
        struct.pack_into('<III',header,12,h,w,length)
        struct.pack_into('<I',header,28,1)
        with Image.open(io.BytesIO(header+data[pos:pos+length])) as loaded:
            yield loaded.convert('RGBA')
        pos+=length
        w,h=max(1,w//2),max(1,h//2)
    assert pos==len(data)


def main(folder, slug, palette_file, scratch):
    palette=json.loads(palette_file.read_text())
    tiles=[p for p in palette if p['style']!='mesh' and not p['style'].endswith('_spray')]
    columns=2**math.ceil(math.log2(max(1, math.ceil(math.sqrt(len(tiles))))))
    rows=2**math.ceil(math.log2(max(1, math.ceil(len(tiles)/columns))))
    atlas=Image.new('RGB',(columns*TILE,rows*TILE))
    images={}
    for i,p in enumerate(tiles):
        art = crown_tile(p['name'],p['rgb'],p['style'],TILE) if p['style'].endswith('_crown') else colour_tile(p['name'],p['rgb'],p['style'])
        atlas.paste(art,((i%columns)*TILE,(i//columns)*TILE))
    if tiles:
        images['surface']=atlas
    for i,p in enumerate(palette):
        if p['style']=='mesh':
            images[f'wire_{i}']=wire_tile(p['rgb'])
        if p['style'].endswith('_spray'):
            images[f'spray_{i}']=spray_tile(p['rgb'],p['style'])
    metadata={}
    for key,img in images.items():
        base=f'r02_{slug}_{key}'
        png=folder/(base+'.png')
        dds=folder/(base+'.dds')
        img.save(png)
        wire=key!='surface'
        dds.write_bytes(dds_bytes(img,alpha_ref=.38 if wire else None,grid=1,
                                  pixel_format='DXT5' if wire else 'DXT1'))
        levels=list(decode_levels(dds.read_bytes()))
        for i,lev in enumerate(levels):
            lev.save(scratch/(base+f'_m{i}.png'))
        metadata[key]={'png':png.name,'dds':dds.name,'mips':[list(l.size) for l in levels],
                       'bytes':dds.stat().st_size,'sha256':hashlib.sha256(dds.read_bytes()).hexdigest()}
    (scratch/'textures.json').write_text(json.dumps(dict(columns=columns,rows=rows,images=metadata),indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
