"""06 専用。三角形の内側に垂れる葉先を描き、稈の節と併せてBC3にする。"""
from pathlib import Path
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from encode_dds import dds_bytes
from make_foliage import stamp

HERE = Path(__file__).resolve().parent
ALPHA_REF = .30


def sprig(tile):
    rng = random.Random(6050 + tile)
    canvas = Image.new("RGBA", (512, 512))
    draw = ImageDraw.Draw(canvas)
    vine = tile in (8, 9, 10)
    grass = tile in (11, 12)
    palette = [(107,137,61),(129,153,70),(93,127,65),(118,144,66),
               (74,102,58),(61,89,50),(143,157,73),(111,138,57),
               (66,101,61),(86,118,70),(75,105,55),(84,115,57),
               (128,137,67),(81,109,55),(119,141,68)]
    base = np.array(palette[tile])
    # 狭い頂点が枝元、広い辺に長短の異なる葉先。色むらと葉脈は
    # 既存キットと同じCC0の葉を一枚ずつ、葉身に沿って読み取る。
    n_stems = 12 if grass else (3 if vine else (7 if tile==5 else 4))
    drift=rng.uniform(-52,52)
    for k in range(n_stems):
        side=2*(k+rng.random())/n_stems-1
        start=np.array([256+rng.uniform(-3,3),480.])
        end=np.array([256+side*rng.uniform(138,193)+drift,rng.uniform(75,236)+abs(side)*16])
        ctrl=(start+end)*.5+np.array([side*46+rng.uniform(-28,28),rng.uniform(-40,43)])
        def curve(t):
            return (1-t)**2*start+2*(1-t)*t*ctrl+t*t*end
        if grass:
            from p02_atlas import blade
            blade(draw,start,ctrl,end,rng.uniform(3,8),base*rng.uniform(.67,1.30))
            continue
        draw.line([tuple(curve(t)) for t in np.linspace(0,1,12)],fill=(73,86,48,255),width=3)
        for j in range(5):
            t=(j+rng.uniform(0,.44))/5.7+.13
            stem=curve(t)
            sign=1 if (j+k)%2 else -1
            fork=stem+[sign*rng.uniform(5,22)*t,-rng.uniform(10,24)]
            draw.line([tuple(stem),tuple(fork)],fill=(78,89,51,255),width=2)
            for n in range(2 if vine else 3):
                angle=-math.pi/2+side*.31+sign*(n*.40+.12)+rng.uniform(-.57,.57)
                length=rng.uniform(57,110)*(1.12-.16*t)
                tip=fork+length*np.array((math.cos(angle),math.sin(angle)))
                # 裾に沿って枝を内側に曲げ、葉の先まで三角の中に収める。
                margin=14+length*(.20 if vine else .10)
                half=(500-tip[1])*.48-margin
                tip[0]=np.clip(tip[0],256-max(half,1),256+max(half,1))
                stamp(canvas,fork,tip,length*rng.uniform(.46,.74) if vine else length*rng.uniform(.17,.28),
                      rng.uniform(.73,1.31),'vine' if vine else 'bamboo')
    arr=np.array(canvas)
    if not grass:
        # 実写葉脈の明暗を残して、陰の葉と日向の葉の色を個別に付ける。
        value=np.clip((arr[:,:,1].astype(float)/(90 if vine else 94))**.87,.36,1.53)
        arr[:,:,:3]=np.clip(base[None,None,:]*value[:,:,None],0,255).astype(np.uint8)
    y,x=np.indices(arr.shape[:2])
    border=(x<6+(y/512)*247)|(x>506-(y/512)*247)|(y>495)
    arr[border,3]=0
    nearest=distance_transform_edt(arr[:,:,3]==0,return_distances=False,return_indices=True)
    arr[:,:,:3]=arr[nearest[0],nearest[1],:3]
    return Image.fromarray(arr)


def ground_leaves():
    """絡み合う匍匐茎を上から見た葉群。周囲にも葉を続けて隣の面に馴染ませる。"""
    rng=random.Random(60611)
    out=Image.new('RGBA',(512,512))
    draw=ImageDraw.Draw(out)
    for _ in range(154):
        p=np.array([rng.uniform(-90,590),rng.uniform(-90,590)])
        angle=rng.uniform(0,math.tau)
        for j in range(4):
            angle+=rng.uniform(-.65,.65)
            q=p+np.array([math.cos(angle),math.sin(angle)])*rng.uniform(21,44)
            draw.line([tuple(p),tuple(q)],fill=(63,72,44,255),width=2)
            a=angle+(-1 if j%2 else 1)*rng.uniform(.65,1.34)
            tip=q+np.array([math.cos(a),math.sin(a)])*rng.uniform(46,91)
            stamp(out,q,tip,rng.uniform(19,42),rng.uniform(.61,1.20),'vine')
            p=q
    arr=np.array(out)
    arr[:,:,:3]=np.clip(arr[:,:,:3]*[.88,.87,.83]+[6,6,5],0,255)
    nearest=distance_transform_edt(arr[:,:,3]==0,return_distances=False,return_indices=True)
    arr[:,:,:3]=arr[nearest[0],nearest[1],:3]
    return Image.fromarray(arr)


def main():
    atlas=Image.new("RGBA",(2048,2048))
    for i in range(15):
        atlas.paste(ground_leaves() if i==11 else sprig(i),(512*(i%4),512*(i//4)))
    # UV一周分に縦筋を、節間の境界に淡い輪と細い暗線を描く。
    y,x=np.mgrid[:512,:512]
    k=.92+.07*np.sin(x*.104)+.028*np.sin(x*.82+y*.0015)
    for pos in (23,129,223,328,435):
        k+=.21*np.exp(-((y-pos)/3)**2)-.22*np.exp(-((y-pos-5)/2)**2)
    cane=np.clip(k[:,:,None]*[78,91,54],0,255).astype('uint8')
    atlas.paste(Image.fromarray(cane).convert("RGBA"),(1536,1536))
    dest=HERE/'textures/bamboo_edge_color.png'
    atlas.save(dest)
    dest.with_suffix('.dds').write_bytes(dds_bytes(atlas,alpha_ref=ALPHA_REF,pixel_format='DXT5'))


if __name__=="__main__":
    main()
