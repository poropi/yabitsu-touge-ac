"""上原入口用の自作原画。歩行者の図柄は名古木交差点の自作原画を縮小して使う。"""
from math import cos, exp, floor, hypot, pi
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
NAGOKI = HERE.parents[1] / 'nagoki_start_signal' / 'artwork'
atlas = Image.new('RGB', (1024, 512), (46, 48, 49))
tile = 128

# ガラスの内側の同心状のレンズ溝と中央の明るさ。点灯と消灯で同じ溝を使う。
optics = [
    ((56, 244, 177), (22, 86, 91)),
    ((167, 54, 13), (107, 70, 27)),
    ((253, 55, 38), (153, 25, 40)),
]
for i, (on, off) in enumerate(optics):
    for j, base in enumerate((on, off)):
        lens = Image.new('RGB', (tile, tile))
        pixels = lens.load()
        for y in range(tile):
            for x in range(tile):
                r = hypot(x + .5 - tile / 2, y + .5 - tile / 2) / (tile / 2)
                groove = .038 * cos(r * 30 * pi) + .017 * cos((y + .5) * .88)
                groove += .055*cos(x*.077 + cos(y*.065))*cos(y*.092)
                brightness = .94 - .27 * r * r + groove
                if j == 0:
                    glow = 52 * exp(-r * r * 3.8)
                else:
                    glow = 9 * exp(-((x - 42)**2 + (y - 30)**2) / 600)
                if j == 0 and i == 1:
                    # 電球のフィラメントの小さな明点と、その周りの濃い橙色のガラス。
                    hot = exp(-((x - 69)**2 + (y - 57)**2) / 100)
                    values = [c * brightness + hot * extra for c, extra in zip(base, (92, 87, 60))]
                else:
                    # 日の当たる側のレンズカットが空の色を拾う。
                    sky = exp(-((x - 47)**2 / 410 + (y - 35)**2 / 210)) if j == 1 else 0
                    values = [c * brightness + glow + sky * extra for c, extra in zip(base, (1, 12, 15))]
                pixels[x, y] = tuple(max(0, min(255, round(v))) for v in values)
        atlas.paste(lens, (i * tile, j * tile))

for i, color in enumerate(('green', 'red'), 3):
    pic = Image.open(NAGOKI / f'walk_{color}.png').convert('RGB').resize((tile, tile), Image.Resampling.LANCZOS)
    # 人物の周囲の着色ガラスと、消灯時に日光で薄く見える内部のレンズカット。
    mask = pic.getchannel('G' if color=='green' else 'R').point(lambda x:max(0,(x-25)*1.11))
    diffusion = mask.filter(ImageFilter.GaussianBlur(7))
    for state in (0,1):
        glass = Image.new('RGB', pic.size)
        for y in range(tile):
            for x in range(tile):
                core = mask.getpixel((x,y)) / 255
                blur = diffusion.getpixel((x,y)) / 255
                reflection = exp(-((x-78)**2 / 2200 + (y-28)**2 / 1700))
                if color=='red':
                    base, halo, human = ((71, 16, 26), (128, 40, 37), (54, 99, 72))
                else:
                    base, halo, human = ((17, 58, 49), (31, 107, 63), (95, 83, 70))
                if state==1:
                    base = (47, 73, 79) if color=='green' else (73, 43, 49)
                    halo, human = (19, 23, 23), (35, 40, 36)
                rgb = [base[k] + halo[k]*blur + human[k]*core + (8, 11, 14)[k]*reflection for k in range(3)]
                glass.putpixel((x,y),tuple(min(255,round(v)) for v in rgb))
        atlas.paste(glass, (i*tile,state*tile))

# 一周したときに線がつながる、信号柱の反射帯。
stripe = Image.new('RGB', (256, 256))
for y in range(256):
    for x in range(256):
        phase = 4.5 * (1 - (y + .5) / 256) - (x + .5) / 256
        t = phase - floor(phase)
        stripe.putpixel((x, y), (236, 179, 37) if t < .41 else (39, 40, 47))
atlas.paste(stripe, (0, 256))

# 正面から判読できる五文字だけを原画に入れる。
plate = Image.new('RGB', (100, 512), (228, 227, 213))
draw = ImageDraw.Draw(plate)
draw.rectangle((6, 34, 93, 478), fill=(245, 215, 63))
font = ImageFont.truetype('/System/Library/Fonts/ヒラギノ角ゴシック W7.ttc', 75)
for i, char in enumerate('横断者注意'):
    xy = (50, 79 + 85 * i)
    draw.text(xy, char, font=font, anchor='mm', fill=(36, 36, 39) if i < 3 else (181, 48, 48))
atlas.paste(plate, (704, 0))
atlas.save(HERE / 'signal_atlas.png', optimize=True)
