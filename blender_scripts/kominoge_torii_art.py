"""小蓑毛の石肌・刻字の原画を描く。外部の写真や書影は入力しない。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import map_coordinates

OUT = Path(__file__).resolve().parents[1] / 'assets/landmarks/kominoge_torii/artwork'
OUT.mkdir(parents=True, exist_ok=True)


def cloud(rng, shape, cells):
    h, w = shape
    gy, gx = cells
    field = rng.normal(size=(gy, gx)).astype('f')
    y, x = np.mgrid[:h, :w].astype('f')
    return map_coordinates(field, (y * gy/h, x * gx/w), order=3, mode='grid-wrap')


def stone(seed, base, shape=(640, 640), limestone=.0, stain=False):
    rng = np.random.default_rng(seed)
    h, w = shape
    coarse = cloud(rng, shape, (8, 8))
    medium = cloud(rng, shape, (32, 35))
    mineral = rng.standard_normal(shape)
    variation = 6*coarse + 4*medium + 7*mineral + 4*cloud(rng, shape, (135, 135))
    if stain:
        runoff = cloud(rng, shape, (5, 32)) + .46*cloud(rng, shape, (10, 75))
        foot = np.linspace(0, 1, h)[:, None]
        variation -= np.clip(runoff - .15, 0, 1.8) * (10 + 21*foot**2)
    rgb = np.array(base) + variation[..., None]
    # 岩の粒より大きい薄片状の地衣。縁を細かく欠き、密度を面ごとに変える。
    colonies = coarse*.75 + medium*.69 + cloud(rng, shape, (96, 100))*.35 + mineral*.18
    pale = np.clip((colonies - (2.15-1.95*limestone))*4, 0, 1) * min(1.,limestone)
    rgb = rgb * (1-pale[..., None]) + (np.array([199, 195, 174])+variation[..., None]*.5)*pale[..., None]
    moss = np.clip((-colonies-1.15)*1.4, 0, .62)[..., None]
    rgb += moss*np.array([-18, -8, -25])
    return np.clip(rgb, 0, 255).astype('uint8')


def letter_mask(shape, chars, positions, widths, heights):
    h, w = shape
    fonts = Path('/System/Library/AssetsV2/com_apple_MobileAsset_Font8')
    path = next(fonts.glob('*/AssetData/Kyokasho.ttc'), None)
    if path is None:
        path = next(Path('/System/Library/Fonts').glob('*明朝*'))
    font = ImageFont.truetype(str(path), 210)
    mask = Image.new('L', (w, h))
    for ch, (cx, cy), dw, dh in zip(chars, positions, widths, heights):
        glyph = Image.new('L', (300, 300))
        ImageDraw.Draw(glyph).text((150, 150), ch, font=font, anchor='mm', fill=255)
        glyph = glyph.crop(glyph.getbbox()).resize((int(dw*w), int(dh*h)), Image.Resampling.LANCZOS)
        mask.paste(glyph, (int(cx*w-glyph.width/2), int(cy*h-glyph.height/2)))
    return np.asarray(mask).astype(float)/255


def carved(rgb, mask, strength):
    grain = np.random.default_rng(62).uniform(.52, 1.1, mask.shape)
    recess = mask*(strength*grain)
    rim = np.clip(np.roll(mask, 2, axis=0)-mask, 0, 1)*strength*.53
    return np.uint8(np.clip(rgb.astype(float) + (rim-recess)[..., None], 0, 255))


def save(name, pixels):
    Image.fromarray(pixels).save(OUT / (name + '.png'), optimize=True)


def main():
    recipes = {
        'granite': (16,[167,164,152],.17), 'dark': (18,[83,73,64],.49),
        'moss': (19,[113,101,86],1.15), 'frame': (21,[83,76,63],.31),
        'iron': (22,[88,65,51],.04), 'stele': (23,[78,67,58],.29),
        'roofstone': (24,[133,117,101],1.23), 'dripstone': (25,[111,106,90],.16)}
    for name,(seed,base,lichen) in recipes.items():
        save(name,stone(seed,base,limestone=lichen,stain=name=='frame'))
    for i, (name, words) in enumerate([('shaft_w', '國土安穩'), ('shaft_e', '天下泰平')]):
        pixels = stone(70+i, [176, 172, 153], (1536, 608), .18, True)
        # 円柱を背中で開いた原画。幅は円周に対する比、高さは柱本体に対する比。
        rng = np.random.default_rng(330+i)
        yy, xx = np.mgrid[:1536,:608].astype(float)
        yy, xx = yy/1536, xx/608
        speckle = cloud(rng, yy.shape, (60,98))
        meander = .011*cloud(rng, yy.shape,(5,5))
        center = (.259 if i==0 else .30) + .022*np.sin(yy*4.1) + meander
        trail = np.exp(-((xx-center)/(.032+.055*yy))**2)
        side = np.exp(-((xx-center-.092)/.024)**2)
        intensity = (trail*59+side*24)*(.40+.70*yy+.12*speckle)
        pepper = rng.normal(size=yy.shape)
        flecks = np.where(pepper<-1.02, -38, np.where(pepper>1.03, 34, 0))
        pixels = np.uint8(np.clip(pixels.astype(float)+(flecks-intensity*.98)[...,None],0,255))
        mask = letter_mask(pixels.shape[:2], words, [(.50, y) for y in (.302, .383, .464, .545)],
                           [.115]*4, [.053]*4)
        mask = np.asarray(Image.fromarray(np.uint8(mask*255)).filter(ImageFilter.MaxFilter(3)))/255
        save(name, carved(pixels, mask, 116))
    pixels = stone(183, [98, 90, 73], (896, 280), .42, True)
    mask = letter_mask(pixels.shape[:2], '阿夫利神社', [(.5, v) for v in (.132, .315, .503, .69, .872)],
                       [.65, .68, .66, .72, .69], [.157]*5)
    # 額の文字は石の浮彫。上縁は明るく、下縁と文字の周りに影が落ちる。
    from scipy.ndimage import gaussian_filter
    relief = gaussian_filter(mask, 1.6)
    highlight = relief - np.roll(relief, (3, 2), (0, 1))
    shadow = np.maximum(gaussian_filter(np.roll(relief, (5, 3), (0, 1)), 3)-relief, 0)
    save('plaque', np.uint8(np.clip(pixels.astype(float) + (highlight*51 - shadow*48 + relief*7)[..., None], 0, 255)))
    save('plaque_relief', np.uint8(relief*235))
    pixels = stone(188, [147, 138, 119], (320, 640), .60)
    mask = letter_mask(pixels.shape[:2], '講人万', [(v,.51) for v in (.21,.50,.79)], [.23]*3,[.49]*3)
    border = Image.new('L',(640,320))
    ImageDraw.Draw(border).rounded_rectangle((17,14,623,306), radius=60, outline=220, width=6)
    save('donors', carved(pixels, np.maximum(mask,np.asarray(border)/255), 62))
    pixels = stone(216, [154, 149, 134], (576, 320), .24)
    mask = letter_mask(pixels.shape[:2], '御明', [(.50,.38),(.50,.64)], [.47]*2,[.19]*2)
    save('lantern_script', carved(pixels, mask, 64))
    mask = letter_mask(pixels.shape[:2], '明', [(.50,.64)], [.47],[.19])
    save('lantern_e_script', carved(pixels, mask, 64))


if __name__ == '__main__':
    main()
