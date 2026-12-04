"""同じカメラの原寸画像を並べる。引数は scene.py の出力フォルダ。"""
import sys
import unicodedata
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path(sys.argv[1])
TARGET = ROOT / "export/plants_std/compare"
fonts = {unicodedata.normalize("NFC", p.name): p for p in Path("/System/Library/Fonts").glob("*.ttc")}


def font(weight, size):
    return ImageFont.truetype(str(fonts[f"ヒラギノ角ゴシック W{weight}.ttc"]), size)


def sheet(filename, columns):
    w, h = 1240, 800
    margin, gutter = 32, 16
    canvas = Image.new("RGB", (len(columns)*w + 2*margin + (len(columns)-1)*gutter, 2*h+242), (245,246,241))
    draw = ImageDraw.Draw(canvas)
    ink = (33,44,37)
    draw.text((margin,16), "蓑毛バス停の雑木林　M1", font=font(6,36), fill=ink)
    draw.text((canvas.width-margin,33), "視点高 1.2 m", font=font(4,23), fill=ink, anchor="ra")
    for col, (side, title) in enumerate(columns):
        x = margin+col*(w+gutter)
        draw.text((x,75), title, font=font(6,30), fill=ink)
        draw.line((x,120,x+w,120), fill=(166,178,164), width=2)
        for row, (name, label) in enumerate([("near","近景　9 m"), ("far","遠景　25 m")]):
            y = 121+row*(h+50)
            draw.text((margin,y+4), label, font=font(5,23), fill=ink)
            if side == "v1":
                with Image.open(TARGET / "m01_compare_v1.jpg") as v1:
                    left, top = margin+w+gutter, y+42
                    panel = v1.crop((left,top,left+w,top+h))
            else:
                with Image.open(SOURCE / f"{name}_{side}.png") as im:
                    assert im.size == (w,h)
                    panel = im.convert("RGB")
            canvas.paste(panel, (x,y+42))
    canvas.save(TARGET / filename, quality=95, subsampling=0, optimize=True)


sheet("m01_compare.jpg", [("before","前"), ("after","後")])
sheet("m01_compare_3way.jpg", [("before","前"), ("v1","v1"), ("after","今回")])
