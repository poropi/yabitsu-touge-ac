"""写真を使わず、打設肌・退色した巻き板・小札の下地を描く。"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

DEST = Path(__file__).resolve().parent
rng = np.random.default_rng(1025)
w, h = 256, 1024
y, x = np.indices((h, w))
def variation(nx, ny):
    a = rng.integers(0, 256, (ny, nx), dtype=np.uint8)
    return np.asarray(Image.fromarray(a).resize((w, h), Image.Resampling.BICUBIC))/128.-1

def paint(name, rgb, noise):
    a = np.clip(rgb + noise[..., None], 0, 255).astype('uint8')
    Image.fromarray(a).save(DEST / (name+'.png'))

grain = rng.normal(0, 6, (h, w))
mineral = grain + 11*variation(21, 42) + 11*variation(14, 8) + 6*variation(37, 2)
patina = 19*np.clip((y/h-.86)/.14, 0, 1)
paint('concrete', np.array([146, 143, 134]), mineral - patina)
for name, light, dark in [('guard', (206,176,64), (43,43,40)),
                           ('guard_faded', (210,204,184), (165,152,120))]:
    # 八周分の高さに六つの斜め帯。周方向で継ぎ目をつなぐ。
    bands = ((x/w*3 + y/h*6) % 1 < .45)
    base = np.where(bands[...,None], dark, light).astype(float)
    weather = np.maximum(0,variation(31,72)-.48)
    base += weather[...,None]*27
    paint(name,base,grain*.48+variation(12,18)*7)
im=Image.new('RGB',(128,192),(190,193,183)); d=ImageDraw.Draw(im)
d.rounded_rectangle((3,3,124,188),radius=9,outline=(115,121,119),width=3)
d.rectangle((10,12,117,39),fill=(86,102,109))
for px,py in ((13,11),(114,180)):
    d.ellipse((px-2,py-2,px+2,py+2),fill=(78,81,77))
# 番号を特定できない銘板。文字は入れない。
im.save(DEST/'plate.png')
# 柱を巻く薄い取付バンドは、遠目で読める明暗の縁を柱肌に描く。
im=Image.open(DEST/'concrete.png').convert('RGB')
d=ImageDraw.Draw(im)
for z in (.54,.67,.715,.741,.887,.936):
    j=round((1-z)*h)
    for k,color in enumerate([(100,103,101),(175,178,174),(161,162,157),(94,96,91)]):
        d.line((0,j+k,w,j+k),fill=color)
im.save(DEST/'concrete.png')
# 金属缶の胴を一周する小さな折り返しと上下の陰。
tw,th=256,256
sy,sx=np.indices((th,tw))
shade=2*np.sin(sx*2*np.pi/tw)+rng.normal(0,1.3,(th,tw))
tank=np.clip(np.array([167,175,177])+shade[...,None],0,255).astype('uint8')
ti=Image.fromarray(tank);d=ImageDraw.Draw(ti)
for j in (8,36,193,238):
    d.rectangle((0,j,255,j+2),fill=(117,124,128));d.line((0,j+3,255,j+3),fill=(192,198,198))
ti.save(DEST/'transformer.png')
# 小型の磁器の二つの笠と軸。直交する二面で同じ輪郭を使う。
large=4
im=Image.new('RGBA',(128,192),(255,255,255,0)); d=ImageDraw.Draw(im)
d.rounded_rectangle((57,12,70,187),radius=3,fill=(98,94,78,255))
d.rounded_rectangle((45,28,83,112),radius=6,fill=(169,163,142,255))
for j,wide in [(37,41),(63,52),(89,47)]:
    d.polygon([(47,j),(79,j),(64+wide,j+12),(64+wide,j+17),(64-wide,j+17),(64-wide,j+12)],fill=(212,207,185,255))
    d.rectangle((64-wide,j+14,64+wide,j+18),fill=(147,144,128,255))
d.rounded_rectangle((47,16,80,35),radius=7,fill=(166,167,154,255))
im.save(DEST/'porcelain.png')
from PIL import ImageFont
# 北口の縦札。写真で確認した字と矢印を描き、下部の細字には字を当てない。
im=Image.new('RGB',(120,540),(224,222,211));d=ImageDraw.Draw(im)
d.rectangle((10,9,110,336),fill=(112,49,53))
jp=next(Path('/System/Library/Fonts').glob('*明朝*.ttc'))
ft=ImageFont.truetype(str(jp),79)
for i,c in enumerate('石庄庵'):d.text((59,87+i*81),c,font=ft,anchor='mt',fill=(244,237,219))
d.polygon([(59,348),(32,378),(49,378),(49,408),(70,408),(70,378),(87,378)],fill=(155,50,48))
d.rectangle((9,470,111,528),fill=(44,61,72))
im.save(DEST/'shop.png')
# 縦ひだが見える缶の陰影。上下の縁ではひだが途切れる。
ribbed=np.asarray(ti).astype(float)
rib=(np.cos(sx*2*np.pi/16)*12+np.cos(sx*4*np.pi/16)*5)
ribbed+=(rib*np.clip(np.minimum(sy-18,235-sy)/10,0,1))[...,None]
Image.fromarray(np.clip(ribbed,0,255).astype('uint8')).save(DEST/'transformer_fins.png')
