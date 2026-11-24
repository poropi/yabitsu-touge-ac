"""上原入口の自作歩灯を引き継ぎ、藤棚の点状レンズと歩行者・自転車専用の札を描く。"""
from math import exp, hypot
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
source = Image.open(HERE.parents[1] / "s1_signal_uehara/artwork/signal_atlas.png")
atlas = Image.new("RGB", (1024, 512), "#deded9")
atlas.paste(source.crop((384, 0, 640, 256)), (384, 0))

# z2_p06_176 の黄・z2_m06_323 の青に見える点列を、互い違いの円形配列にする。
for column, emission in enumerate(((60, 249, 172), (255, 168, 56), (253, 71, 58))):
    for row in (0, 1):
        image = Image.new("RGB", (128, 128))
        for y in range(128):
            for x in range(128):
                radius = hypot((x - 63.5) / 64, (y - 63.5) / 64)
                grid_y = round((y - 63.5) / 6)
                grid_x = (x - 63.5) / 6.93 - (grid_y % 2) * .5
                dx = (grid_x - round(grid_x)) * 6.93
                dy = y - 63.5 - grid_y * 6
                dot = exp(-(dx*dx + dy*dy) / 4.5) if radius < .96 else 0
                reflection = exp(-((x - 72)**2 / 1100 + (y - 95)**2 / 360))
                if row == 0:
                    rgb = [round((.22 + .75 * dot + .09 * (1-radius)) * c + 10 * reflection)
                           for c in emission]
                else:
                    rgb = [round(16 + 11 * dot + (19 + i * 1.5) * reflection + c * .025)
                           for i, c in enumerate(emission)]
                image.putpixel((x, y), tuple(min(255, max(0, v)) for v in rgb))
        atlas.paste(image, (128 * column, 128 * row))

# z2_p06_206。3字ずつの左右2列、下2字は中央寄せ。
plate = Image.new("RGB", (150, 485), "#e9ede8")
pen = ImageDraw.Draw(plate)
blue = "#245e91"
pen.rectangle((4, 4, 145, 480), outline=blue, width=6)
font = ImageFont.truetype("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 58)
for column, text in ((45, "自転車"), (105, "歩行者")):
    for row, char in enumerate(text):
        pen.text((column, 57 + 83 * row), char, anchor="mm", fill=blue, font=font)
for row, char in enumerate("専用"):
    pen.text((75, 310 + 92 * row), char, anchor="mm", fill=blue, font=font)
atlas.paste(plate, (704, 2))
# 対岸の札の正面は庇に隠れる。白地と枠、途中で読める2文字だけを記す。
partial = Image.new("RGB", plate.size, "#e9ede8")
marks = ImageDraw.Draw(partial)
marks.rectangle((4, 4, 145, 480), outline=blue, width=6)
for column, char in ((45, "車"), (105, "歩")):
    marks.text((column, 225), char, anchor="mm", fill=blue, font=font)
atlas.paste(partial, (864, 2))
atlas.save(HERE / "signal_atlas.png", optimize=True)
