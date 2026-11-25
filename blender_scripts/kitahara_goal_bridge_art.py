"""橋のコンクリート・石・銘板・白い網。写真を使わず、タイルと文字を描く。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / 'assets/landmarks/kitahara_goal'
OUT.mkdir(exist_ok=True, parents=True)
rng = np.random.default_rng(16597)
n = 768
y, x = np.mgrid[0:n, 0:n]


def grain(sx, sy):
    low = Image.fromarray(rng.uniform(0, 255, (sy, sx)).astype('uint8'))
    tile = np.tile(np.asarray(low), (3, 3))
    large = Image.fromarray(tile).resize((n * 3, n * 3), Image.Resampling.BICUBIC)
    return np.asarray(large.crop((n, n, 2 * n, 2 * n)), dtype=float) / 255 - .5


def surface(file, base, variation, moss=0):
    rgb = np.asarray(base)[None,None,:] + variation[:,:,None]
    rgb = rgb + np.asarray(moss)[:,:,None] * (-5, 1, -9) if np.ndim(moss)==2 else rgb
    Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(OUT/file)


coarse=grain(18,4)
drips = np.maximum(0, grain(108, 2) + .14) * np.sqrt((y + 1) / n)
moss = np.clip((grain(58, 12)+.34) * (y/n)**3 * 3, 0, 1)
surface('bridge_concrete.png',(136,132,123),coarse*35+grain(130,18)*17-drips*76+grain(280,50)*10+rng.normal(0,3,(n,n)),moss)
surface('bridge_granite.png',(157,157,149),grain(27,32)*12+grain(320,320)*25+rng.normal(0,11,(n,n)))
surface('bridge_brown.png',(87,73,62),grain(6,95)*10+grain(17,38)*11+rng.normal(0,2,(n,n)))
# 親柱の化粧は小さく段をずらした横長の石。
course=(y//61)%2
joints=((y%61)<3)|(((x+course*79)%156)<3)
surface('bridge_masonry.png',(113,106,91),grain(45,39)*28+rng.normal(0,6,(n,n))-joints*28+moss*3)
wire=Image.new('RGBA',(128,128),(239,237,223,0))
draw=ImageDraw.Draw(wire)
for off in (-128,0,128):
    draw.line((off,0,off+128,128),fill=(244,243,223,255),width=6)
    draw.line((off,128,off+128,0),fill=(226,226,209,255),width=6)
wire.save(OUT/'bridge_wire.png')
font=ImageFont.truetype('/System/Library/Fonts/ヒラギノ明朝 ProN.ttc',94)
names={'mount_name':'山の神橋','mount_kana':'やまのかみばし','bear_name':'熊野橋','bear_kana':'くまのばし','bear_name_stone':'熊野橋','bear_kana_stone':'くまのばし','mount_partial':'やまのか'}
for key,title in names.items():
    w,h=640,180
    base=(55,49,38) if key.startswith('mount') else (91,92,85)
    if key.endswith('_stone'):base=(158,157,147)
    body=np.asarray(base)[None,None,:]+rng.normal(0,2.7,(h,w,1))
    im=Image.fromarray(np.uint8(np.clip(body,0,255)))
    d=ImageDraw.Draw(im)
    d.rectangle((4,4,w-5,h-5),outline=(122,117,96),width=4)
    layer=Image.new('RGBA',(1050,160));ld=ImageDraw.Draw(layer)
    ld.text((20,4),title,font=font,fill=(196,187,149) if key.startswith('mount') else (190,189,174),
            stroke_width=1,stroke_fill=(66,62,53))
    glyph=layer.crop(layer.getbbox())
    glyph=glyph.resize((min(w-82,int(glyph.width/glyph.height*100)),100),Image.Resampling.LANCZOS)
    im.paste(glyph,(36 if key=='mount_partial' else (w-glyph.width)//2,(h-glyph.height)//2),glyph)
    im.save(OUT/f'bridge_{key}.png')
