"""既存の自作の枝葉とG02の稲・畑の作物を1K RGBAに詰め直す。"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
PLANTS = HERE.parent / 'plants_std'
sys.path.insert(0, str(PLANTS / 'source'))
from p02_atlas import stamp


def tile(source, col, row, count=4):
    edge = source.width // count
    return source.crop((col * edge, row * edge, (col + 1) * edge, (row + 1) * edge))


def tone(image, scale, shift=(0, 0, 0)):
    arr = np.array(image.convert('RGBA'))
    arr[:, :, :3] = np.clip(arr[:, :, :3] * np.array(scale) + shift, 0, 255)
    return Image.fromarray(arr)


def rice(seed):
    rng = np.random.default_rng(seed)
    image = Image.new('RGBA', (512, 512))
    draw = ImageDraw.Draw(image)
    t = np.linspace(0, 1, 27)[:, None]
    for i in range(50):
        side = rng.uniform(-1, 1)
        height = rng.uniform(190, 452) * (1 - .2 * abs(side))
        base = np.array([255 + rng.normal(0, 13), 486 + rng.normal(0, 2)])
        axis = base + [side * rng.uniform(5, 45), -height * .28]
        end = base + [side * rng.uniform(135, 247), -height * (1 - .57 * abs(side))]
        ctrl = base + [side * rng.uniform(15, 67), -height * rng.uniform(1.0, 1.28)]
        path = (1-t)**2*axis + 2*t*(1-t)*ctrl + t*t*end
        tangent = np.gradient(path, axis=0)
        normal = tangent[:, [1, 0]] * [-1, 1]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        width = rng.uniform(1.8, 4.6) * (1-t)**.6
        color = np.array([101, 144, 37]) * rng.uniform(.69, 1.30)
        color *= np.array([1+.06*side, 1, 1])
        draw.line([tuple(base), tuple(axis)], fill=tuple((color*.8).astype(int))+(255,), width=4)
        for sign, light in ((-1, .77), (1, 1.08)):
            points = np.r_[path, (path + sign * normal * width)[::-1]]
            draw.polygon(list(map(tuple, points)), fill=tuple((color*light).astype(int))+(255,))
    return image


def brassica(seed):
    rng = np.random.default_rng(seed)
    image = Image.new('RGBA', (512, 512))
    # 手前・奥の葉が重なるように、外葉から巻き始めの内葉へ向かう。
    for ring, count in enumerate((17, 13, 9)):
        for i in range(count):
            angle = (i + rng.uniform(-.25, .25)) * 2 * np.pi / count
            reach = (211 - ring*40) * rng.uniform(.84, 1.06)
            origin = np.array([254.+rng.uniform(-9,9), 462.-ring*11])
            tip = origin + [np.cos(angle)*reach, -reach*(.82+np.sin(angle)*.65)]
            pos = origin + (tip-origin)*.10
            ImageDraw.Draw(image).line([tuple(origin),tuple(tip)],fill=(130,147,71,255),width=5)
            stamp(image, pos, tip, reach*rng.uniform(.36,.50), rng.uniform(.99,1.65), 'vine')
    return tone(image, (1.10,1.06,.97), (14,10,9))


def grass_swath(seed, dry):
    """傾きと草丈の異なる茎を幅1.3 m程度の連続した面にする。"""
    rng=np.random.default_rng(seed)
    im=Image.new('RGBA',(512,300))
    draw=ImageDraw.Draw(im)
    t=np.linspace(0,1,12)[:,None]
    for layer in range(2):
        for i in range(120):
            center=rng.choice((80,155,224,266,300,346,401))
            x=np.clip(center+rng.normal(0,13),8,504)
            taper=.16+.84*np.sin(np.pi*x/512)**1.85
            y=rng.uniform(258,294)
            h=taper*rng.uniform(60,195)*(1+.18*np.sin(x*.022))
            lean=rng.uniform(-.65,.65)*h
            base=np.array([x,y]); ctrl=base+[lean*.18,-h]; end=base+[lean,-h*rng.uniform(.48,.95)]
            path=(1-t)**2*base+2*(1-t)*t*ctrl+t*t*end
            side=np.c_[rng.uniform(1.1,3.1)*(1-t[:,0])**.64,np.zeros(len(t))]
            green=np.array([78,96,43]) if not dry else np.array([128,121,66])
            if rng.random()<(.32 if dry else .14):
                green=np.array([157,144,92]) if dry else np.array([135,133,70])
            col=green*rng.uniform(.70,1.32)
            for sign,brightness in ((-1,.83),(1,1.12)):
                draw.polygon(list(map(tuple,np.r_[path,(path+sign*side)[::-1]])),
                             fill=tuple((col*brightness).astype(int))+(255,))
    return im


def fitted(image, opaque=False):
    if opaque:
        return image.convert('RGBA').resize((256, 256), Image.Resampling.LANCZOS)
    image=image.crop(image.getchannel('A').getbbox()).resize((248,248),Image.Resampling.LANCZOS)
    out=Image.new('RGBA',(256,256))
    out.paste(image,(4,4))
    arr=np.array(out); transparent=arr[:,:,3]<14
    idx=distance_transform_edt(transparent,return_distances=False,return_indices=True)
    arr[transparent,:3]=arr[idx[0][transparent],idx[1][transparent],:3]
    return Image.fromarray(arr)


def main():
    sprigs=Image.open(PLANTS / 'minoge_sprigs.png').convert('RGBA')
    broad=Image.open(PLANTS / 'broadleaf_summer.png').convert('RGBA')
    kuzu=Image.open(HERE.parent / 'plants_std_p07/kuzu_susuki.png').convert('RGBA')
    blades=tile(sprigs,0,2)
    longgrass=tile(sprigs,1,2)
    straw=tone(longgrass,(1.34,1.04,.94),(43,25,13))
    # 枯れ穂・青葉を同じ群落に混ぜる。実写は色・群落配置の参照にのみ使用。
    atlas=Image.new('RGBA',(1024,1024))
    tiles=[rice(102),rice(421),brassica(613),tone(tile(sprigs,1,0),(1.42,1.39,.98),(8,12,0)),
           tone(blades,(1.31,1.24,.99),(13,9,0)),straw,tone(tile(kuzu,0,0,2),(1.22,1.25,1.06)),
           tone(tile(sprigs,3,1),(1.34,1.28,.98)),tone(tile(sprigs,2,0),(1.24,1.28,1.05)),
           tone(tile(sprigs,2,2),(1.32,1.31,1.13)),tone(tile(sprigs,3,3),(1.13,1.10,1.01)),
           tile(broad,3,3),tone(tile(broad,1,0),(1.13,1.16,1.05)),
           tone(tile(sprigs,1,1),(1.28,1.26,1.05)),grass_swath(910,False),
           grass_swath(944,True)]
    for i,im in enumerate(tiles):
        atlas.paste(fitted(im,i in (10,11)),(i%4*256,i//4*256))
    atlas.save(HERE/'textures/foliage_color.png')


if __name__=='__main__':
    main()
