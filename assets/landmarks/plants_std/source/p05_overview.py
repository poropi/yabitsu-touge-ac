"""P01〜P05の個別比較から9 mの近景を取り出し、地域別一覧と全27種類の総覧を組む。"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from p02_compare import OUT, font

PAPER = '#f5f6f1'
INK = '#24372c'
# 2地点を掲載するM14と個体別に掲載するG1は、どちらも総覧では1種類と数える。
PAGES = (
    ('m01', 'm02', 'm03', 'm08', 'm10', 'm12', 'm13', 'm16', 'm17', 'm18'),
    ('t02', 't05', 't06', 't07', 'a03', 'm05', 'm06', 'm07'),
    ('m09', 'm11', 'm14', 'm19', 'k01', 'k02', 'k04', 'k05', 'g1'),
)
NAMES = {
    'm01': 'バス停の雑木林', 'm02': '橋の目隠しの低木', 'm03': '庭の刈り込みと下草',
    'm08': '林冠と橋際のやぶ', 'm10': '広場の植木とツツジの生け垣', 'm12': '橋の広葉樹',
    'm13': '南の林縁のつると下草', 'm16': '北の林床', 'm17': '中央の広葉樹と生け垣',
    'm18': '北岸の竹林', 't02': '小蓑毛・東の生け垣', 't05': '鳥居の東の雑木と竹林',
    't06': '参道の仕立て木と生け垣', 't07': '夏のイロハモミジ', 'a03': '県道沿いの生け垣（庭先）',
    'm05': '川ぞいの株立ち草', 'm06': '川ぞいの低木', 'm07': '川のスゲ', 'm09': '道ばたの草と低木',
    'm11': '仁王門わきの低木', 'm14': '門と倉庫の植え込み', 'm19': '北の角の枝と林床',
    'k01': '北原の雑木と下草', 'k02': '北原の低い茂み', 'k04': '製材所の植え込みの縁',
    'k05': '北原の下草と若木', 'g1': '県道沿いの近景樹木',
}
NUMBER = {key: i for i, key in enumerate(sum(PAGES, ()), start=1)}
P04 = {'t05', 't06', 'm05', 'm06', 'm07', 'm09', 'm11', 'm14', 'm19', 'k01', 'k02', 'k04', 'k05'}
G1_VARIANTS = ('スギ A', 'スギ B', 'ヒノキ A', 'ヒノキ B', '広葉樹 A', '広葉樹 B')


def near_view(key, group, side, renders):
    tag = ('before', 'after')[side]
    if renders is not None:
        raw = renders / key / f'{group}_near_{tag}.png'
        if raw.is_file():
            with Image.open(raw) as image:
                if key == 'g1':
                    # 全幅の中央70%を使用し、左右に広がる広葉樹の枝を収める。
                    return image.crop((image.width * 3 // 20, 0, image.width * 17 // 20, image.height))
                return image.convert('RGB')

    with Image.open(OUT / f'{key}_compare.jpg') as image:
        if key == 'm01':
            x, y, w, h = 32 + side * 1256, 163, 1240, 800
        elif key == 'g1':
            x, y, w, h = 20 + side * 1734 + group * 286, 145, 278, 549
        elif key in P04:
            w, h = (640, 413) if key == 'm14' else (960, 620)
            columns = 2 if key == 'm14' else 1
            x = 18 + side * (columns * (w + 8) + 14) + group * (w + 8)
            y = 123
        else:
            # A3の主図は041の支給区間（group=4）。M16/M18は右側が北の林床/竹林。
            x = 24 + side * ((image.width - 68) // 2 + 20)
            if key in ('m16', 'm18'):
                x += group * 972
            y = 140 if key in ('m08', 'm10') else 138
            w, h = 960, 620
        return image.crop((x, y, x + w, y + h))


def panel_title(key, numbered):
    code = key[0].upper() + str(int(key[1:]))
    return (f'{NUMBER[key]:02d}  ' if numbered else '') + code + '　' + NAMES[key]


def put(image, photo, x, y, w, h):
    scaled = ImageOps.contain(photo, (w, h), Image.Resampling.LANCZOS)
    image.paste(scaled, (x + (w - scaled.width) // 2, y + (h - scaled.height) // 2))


def compose(keys, title, dest, renders, numbered=False, columns=2):
    cells = []
    for key in keys:
        if key == 'g1':
            continue
        groups = (0, 1) if key == 'm14' else (1,) if key in ('m16', 'm18') else (4,) if key == 'a03' else (0,)
        cells.extend((key, g) for g in groups)

    w, h = (700, 452) if columns == 1 else (560, 362)
    pair_width = w * 2 + 10
    margin, gutter = 24, 34
    page_width = margin * 2 + columns * pair_width + (columns - 1) * gutter
    row_height = h + 90
    rows = (len(cells) + columns - 1) // columns
    g1_top = 96 + rows * row_height
    g1_photo_height = 336
    g1_row = g1_photo_height + 85
    g1_height = 54 + 2 * g1_row if 'g1' in keys else 0
    page = Image.new('RGB', (page_width, g1_top + g1_height + 12), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((margin, 15), title, font=font(38, 6), fill=INK)
    draw.text((page_width-margin, 27), '近景 9 m　視点高 1.2 m', anchor='ra', font=font(24), fill=INK)
    for j, (key, group) in enumerate(cells):
        x = margin + (j % columns) * (pair_width + gutter)
        y = 86 + (j // columns) * row_height
        text = panel_title(key, numbered)
        if key == 'm14':
            text += ('（門）', '（倉庫前）')[group]
        draw.text((x, y), text, font=font(26, 6), fill=INK)
        for side, label in enumerate(('前', '後')):
            left = x + side * (w + 10)
            draw.text((left, y + 36), label, font=font(19), fill=INK)
            put(page, near_view(key, group, side, renders), left, y + 63, w, h)

    if 'g1' in keys:
        draw.text((margin, g1_top), panel_title('g1', numbered), font=font(27, 6), fill=INK)
        # 1段に3種の前後を配置。全6種を読むためにG1だけ2段を使う。
        column_width = (page_width - 2 * margin - 2 * gutter) // 3
        half = (column_width - 10) // 2
        for j, name in enumerate(G1_VARIANTS):
            x = margin + (j % 3) * (column_width + gutter)
            y = g1_top + 54 + (j // 3) * g1_row
            draw.text((x, y), name, font=font(25, 6), fill=INK)
            for side, label in enumerate(('前', '後')):
                left = x + side * (half + 10)
                draw.text((left, y + 34), label, font=font(19), fill=INK)
                put(page, near_view('g1', j, side, renders), left, y + 60, half, g1_photo_height)
    page.save(dest, quality=95, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--renders', type=Path, help='今回の個別レンダーのルート')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    compose(PAGES[1][:5], '小蓑毛の草木と道ぞいの生け垣', args.output / 'kominoge_a03_all.jpg', args.renders, columns=1)
    compose(PAGES[1][5:] + PAGES[2], '蓑毛・宮ヶ瀬北原・県道70号　12種類の草木', args.output / 'mid_all.jpg', args.renders)
    for i, keys in enumerate(PAGES, start=1):
        compose(keys, f'全27種類の草木　{NUMBER[keys[0]]:02d}〜{NUMBER[keys[-1]]:02d}', args.output / f'all27_{i:02d}.jpg', args.renders, numbered=True)


if __name__ == '__main__':
    main()
