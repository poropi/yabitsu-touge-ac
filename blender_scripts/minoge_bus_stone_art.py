"""M01 の石・塗装鉄板・刻字。全ピクセルを乱数、関数、文字から描く。"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ART = Path(__file__).resolve().parents[1] / 'assets/landmarks/minoge_bus/artwork'
ART.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1223)
n = 512


def noise(scale):
    lattice = rng.normal(size=(scale, scale))
    axes = np.arange(n) * scale / n
    i = axes.astype(int)
    f = axes - i
    f = f * f * (3 - 2*f)
    a = lattice[i[:, None], i[None, :]]*(1-f) + lattice[i[:, None], ((i+1)%scale)[None, :]]*f
    b = lattice[((i+1)%scale)[:, None], i[None,:]]*(1-f) + lattice[((i+1)%scale)[:, None], ((i+1)%scale)[None,:]]*f
    return a*(1-f[:,None]) + b*f[:,None]


def surface(filename, base, spread, kind):
    low, grain = noise(5), noise(62)
    value = low*4 + noise(16)*6 + grain*spread + rng.normal(0, spread*.8,(n,n))
    rgb = np.array(base)[None,None,:] + value[:,:,None]
    if kind in ('wall','rail','plinth','steps'):
        patina = np.clip((low*.3+noise(14)*.35+noise(44)*.2-.15), 0,1)[:,:,None]
        rgb = rgb*(1-patina*.48) + np.array([39,56,29])*patina*.48
        pale = np.maximum(0,noise(48)+noise(104)*.42-1.53)[:,:,None]
        rgb += np.minimum(1,pale)*np.array([89,91,83])
    if kind == 'roof':
        bloom = np.clip(noise(9)*.48+noise(32)*.32-.15,0,1)[:,:,None]
        rgb = rgb*(1-.5*bloom)+np.array([78,69,62])*.5*bloom
    im=Image.fromarray(np.clip(rgb,0,255).astype('uint8'));im.save(ART/filename)
    return im


if __name__ == '__main__':
    surface('stone_rock.png',(54,55,56),9,'wall')
    surface('stone_concrete.png',(70,69,69),11,'rail')
    surface('stone_granite.png',(153,150,143),16,'plinth')
    surface('stone_limestone.png',(197,195,181),8,'limestone')
    surface('stone_step.png',(107,99,84),10,'steps')
    surface('stone_roof.png',(166,73,57),10,'roof')
    # Individual elliptic leaves overlap in sprays on the hedge texture; no photographic pixels.
    canopy=surface('stone_foliage.png',(32,53,28),8,'foliage');draw=ImageDraw.Draw(canopy)
    for i in range(1800):
        x,y=rng.uniform(0,512,2); ln=rng.uniform(5,19); a=rng.uniform(-1,1)
        t=rng.uniform(.52,1.47); col=tuple(int(c*t) for c in (67,95,42))
        draw.polygon([(x-ln,y-a*ln),(x,y-2.0),(x+ln,y+a*ln),(x,y+2.6)],fill=col)
    canopy.save(ART/'stone_foliage.png')
    spray=Image.new('RGBA',(256,192));dr=ImageDraw.Draw(spray)
    # One branching spray of lance-shaped leaves, with transparent gaps between twigs.
    for stem in range(9):
        x0=128+rng.uniform(-14,14);y0=188-rng.uniform(0,23)
        x1=rng.uniform(23,234);y1=rng.uniform(14,88)
        dr.line((x0,y0,x1,y1),fill=(78,81,47,255),width=2)
        for j in range(3,12):
            t=j/12;cx=x0*(1-t)+x1*t;cy=y0*(1-t)+y1*t
            sign=1 if j%2 else -1;dx=sign*rng.uniform(12,29);dy=rng.uniform(-26,-9)
            m=rng.uniform(.64,1.47);color=tuple(int(v*m) for v in (68,101,43))+(255,)
            dr.polygon([(cx,cy),(cx+dx*.38-3,cy+dy*.25-3),(cx+dx,cy+dy),
                        (cx+dx*.68+3,cy+dy*.46+3)],fill=color)
    spray.save(ART/'stone_leaf_spray.png')
    # 2024年に撮影者が正面から記録した少年像の台座銘。
    serif=next(Path('/System/Library/Fonts').glob('*明朝 ProN.ttc'))
    for name,base,columns in [
        ('boy',(50,56,62),[(139,17,39,'東京少年'),(88,18,36,'キャンプ連合'),(114,241,47,'発祥の地')]),
        ('horen',(168,167,158),[(111,15,49,'蓑毛山寶蓮寺')])]:
        w,h=224,456
        floor=np.clip(np.array(base)+rng.normal(0,6,(h,w,1)),0,255).astype('uint8')
        im=Image.fromarray(floor);dr=ImageDraw.Draw(im)
        for x,y,size,words in columns:
            font=ImageFont.truetype(str(serif),size)
            for i,c in enumerate(words):
                pos=(x,y+i*(size if name=='boy' else 68))
                dr.text((pos[0]+1,pos[1]+2),c,font=font,anchor='mt',fill=(131,132,124))
                dr.text(pos,c,font=font,anchor='mt',fill=(91,92,88) if name=='horen' else (105,106,99))
        im.save(ART/f'stone_{name}_title.png')
