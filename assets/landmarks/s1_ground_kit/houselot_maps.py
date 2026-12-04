"""01: 実寸12mの材質タイルから、配置規則どおりの16×64m見本を作る。"""
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt

from houselot_rules import KINDS, TILE_M, sample_layout

KIT = Path(__file__).resolve().parent
TEX = KIT / "textures"
PIXELS = 1024
TAU = 2 * math.pi


def remap(a, x, y):
    """単位区間UV、画像中心サンプリング。v=0が下。"""
    coord = np.broadcast_arrays((1-y)*a.shape[0]-.5, x*a.shape[1]-.5)
    return np.stack([map_coordinates(a[:,:,k],coord,order=1,mode="grid-wrap",prefilter=False)
                     for k in range(3)], axis=-1)


def fields(seed, scale, size=PIXELS):
    rng = np.random.default_rng(seed)
    # 周期境界条件の異なる周波数帯。タイルの両端で色・傾きが一致する。
    wave = gaussian_filter(rng.normal(size=(size,size)), scale, mode="wrap")
    return np.clip((wave-wave.mean())/wave.std(),-2.1,2.1)


def build_tile(kind):
    yy,xx = np.indices((PIXELS,PIXELS),dtype=np.float32)
    u,v=(xx+.5)/PIXELS, 1-(yy+.5)/PIXELS
    x,y=u*TILE_M,v*TILE_M
    colors = np.asarray(Image.open(TEX/f"{kind}_color.png").convert("RGB"),np.float32)
    normals = np.asarray(Image.open(TEX/f"{kind}_normal.png").convert("RGB"),np.float32)/127.5-1
    repeats=5 if kind in ("lawn","concrete") else 6
    blur=.5+.47*np.sin(TAU*(u+v)+.77*np.cos(TAU*u))*np.cos(TAU*v)
    color=remap(colors,u*repeats,v*repeats)
    n=remap(normals,u*repeats,v*repeats)
    if kind not in ("concrete","asphalt"):
        c2=remap(colors,v*repeats+.27,-u*repeats+.41)
        n2=remap(normals,v*repeats+.27,-u*repeats+.41)
        # Dx切線法線を回転して、色と同じ方向で混合。
        n2=n2[:,:,[1,0,2]]*np.array([1,-1,1])
        color=color*(1-blur[:,:,None])+c2*blur[:,:,None]
        n=n*(1-blur[:,:,None])+n2*blur[:,:,None]
    fog = fields(81,55)
    grime = fields(41,17)
    if kind in ("concrete","asphalt"):
        # 轍は進入方向 u に沿う。車幅1.44m、蛇行0.13m。1/2の車庫は原図の跡が薄い。
        pair=np.abs((y-.12*np.sin(TAU*u)-1.1+3)%6-3)
        tyre=np.exp(-((pair-.73)/.128)**2)
        fade=np.clip(.50+.35*np.cos(TAU*(u+.21))+.22*grime,0,1)
        if kind=="concrete":
            joint_x=np.abs((x+.26+1.5)%3-1.5)
            joint_y=np.abs((y+.48+2)%4-2)
            joint=np.minimum(joint_x,joint_y)
            groove=np.exp(-(joint/.022)**2)
            # 目地・目地に沿う雨染み・タイヤの跡。地表は暖灰色の刷毛引き。
            wet=np.exp(-(joint/.21)**2)*np.clip(.37+.24*grime,0,.86)
            color+=(np.array([7,9,14])+fog[:,:,None]*2)
            color*= (1-.38*groove-.19*wet-.135*tyre*fade)[:,:,None]
            n[:,:,0]+=.34*(np.roll(groove,-1,axis=1)-np.roll(groove,1,axis=1))
            n[:,:,1]+=.34*(np.roll(groove,-1,axis=0)-np.roll(groove,1,axis=0))
        else:
            color += np.array([-2,0,3])+fog[:,:,None]*4
            color*= (1-.13*tyre*fade)[:,:,None]
    elif kind=="lawn":
        # 刈り向きの波長4 m、濃淡のまとまりは約3～8 m。土露出ではなく草色同士を混ぜる。
        stripe=np.cos(TAU*(3*u+.19*np.sin(TAU*v)+.13*np.cos(TAU*(u+v))))
        dry=np.clip(.27+.26*fields(823,76)+.12*np.sin(TAU*(u-v)),0,1)
        cool=np.clip(.4+.28*fields(531,51),0,1)
        color+= np.array([-14,6,-9])+dry[:,:,None]*[53,35,15]+cool[:,:,None]*[-19,-20,-9]
        color*= (1+.10*stripe+.055*fog)[:,:,None]
    elif kind=="gravel":
        color+=np.array([-4,0,8])+fog[:,:,None]*3
    else:
        color+=fog[:,:,None]*3
    n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-5)
    for k,im in (("color",color),("normal",(n+1)*127.5)):
        Image.fromarray(np.uint8(np.rint(im).clip(0,255))).save(TEX/f"houselot_{kind}_{k}.png")


def build_bank():
    """盛土法面の草のまとまりと、露出した黒土。12m四方で色・法線を同時に繰り返す。"""
    yy,xx=np.indices((PIXELS,PIXELS),dtype=np.float32)
    u,v=(xx+.5)/PIXELS,1-(yy+.5)/PIXELS
    soil_color=np.asarray(Image.open(TEX/"houselot_soil_color.png"),dtype=float)
    soil_normal=np.asarray(Image.open(TEX/"houselot_soil_normal.png"),dtype=float)/127.5-1
    # 雑草地スキャンの葉と枯れ草を物理スケールで使用。地肌の上へ土手に沿う群落を重ねる。
    weeds_color=np.asarray(Image.open(TEX/"weeds_color.png").convert("RGB"),dtype=float)
    weeds_normal=np.asarray(Image.open(TEX/"weeds_normal.png").convert("RGB"),dtype=float)/127.5-1
    dx=.04*np.sin(TAU*v)
    grass=remap(weeds_color,6*u+dx,6*v+.35)
    grass_n=remap(weeds_normal,6*u+dx,6*v+.35)
    grass*=np.array([.75,.87,.82])
    grass+=np.array([-2.,1.,0.])
    clumps=.47+.24*fields(191,39)+.16*fields(807,9)+.07*fields(903,2)
    # スキャン中で緑の葉が見えている部分は境目に残す。
    leaves=np.clip((grass[:,:,1]-grass[:,:,0])/22,0,1)
    weight=np.clip((clumps-.23)*1.8+.17*leaves,0,1)[:,:,None]
    color=soil_color*(1-weight)+grass*weight
    normal=soil_normal*(1-weight)+grass_n*weight
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-5)
    for tag,im in (("color",color),("normal",(normal+1)*127.5)):
        Image.fromarray(np.uint8(np.rint(im).clip(0,255))).save(TEX/f"houselot_bank_{tag}.png")


def build_atlas():
    # 四方から見た刈り込み株と花壇用の小株、既存G02の枝と下草を1枚にまとめる。
    img=Image.open(TEX/"foliage_color.png").convert("RGBA")
    hedge=Image.open(KIT.parent/"plants_std/roadside_hedges.png").convert("RGBA")
    for j in range(4):
        cap=hedge.crop((1536,512*j,2048,512*(j+1))).resize((256,256),Image.Resampling.LANCZOS)
        img.paste(cap,(j*256,0))
    blooms=img.crop((0,512,256,768))
    pen=ImageDraw.Draw(blooms)
    rng=random.Random(179)
    alpha=np.asarray(blooms.getchannel("A"))
    for _ in range(140):
        x,y=rng.randrange(14,242),rng.randrange(12,173)
        if alpha[y,x]<220 or rng.random()<.35*(y/173):
            continue
        r=rng.uniform(1.1,2.8)
        hue=rng.choice([(200,153,161,255),(210,178,182,255),(223,214,194,255),(179,135,143,255)])
        for k in range(5):
            ang=TAU*k/5
            px,py=x+math.cos(ang)*r,y+math.sin(ang)*r
            pen.ellipse((px-r*.72,py-r*.72,px+r*.72,py+r*.72),fill=hue)
        pen.point((x,y),fill=(184,151,99,255))
    arr=np.array(blooms)
    zero=arr[:,:,3]<12
    idx=distance_transform_edt(zero,return_distances=False,return_indices=True)
    arr[zero,:3]=arr[idx[0][zero],idx[1][zero],:3]
    img.paste(Image.fromarray(arr),(0,256))
    img.save(TEX/"houselot_foliage_color.png")


def build_detail():
    # 小さな刷毛引き・骨材に共通する弱い粒。材料別の凹凸はparcelの法線にある。
    c=np.asarray(Image.open(TEX/"concrete_color.png").convert("L").resize((512,512)),dtype=float)
    hi=c-gaussian_filter(c,3,mode="wrap")
    grain=np.uint8(np.clip(239+hi*1.35,195,255))
    n=np.asarray(Image.open(TEX/"concrete_normal.png").convert("RGB").resize((512,512)),dtype=float)
    n=.26*(n-[127.5,127.5,255])+[127.5,127.5,255]
    for k,a in (("color",np.repeat(grain[:,:,None],3,axis=2)),("normal",n.astype('uint8'))):
        Image.fromarray(np.tile(a,(4,1,1))).save(TEX/f"micro_01_{k}.png")


def build_sample():
    patches,shrubs=sample_layout()
    # Blender内ではGEOSを必要としないよう、同じ規則で算出した見本の植栽位置を保存する。
    (KIT/"houselot_sample.json").write_text(json.dumps([s._asdict() for s in shrubs],indent=2)+"\n")
    n=2048
    labels=Image.new("I",(n,n))
    pen=ImageDraw.Draw(labels)
    def ring(r):
        return [(x*n/16,(44-y)*n/64) for x,y in r.coords]
    for i,p in enumerate(patches):
        pen.polygon(ring(p.geometry.exterior),fill=i+1)
        for hole in p.geometry.interiors:
            pen.polygon(ring(hole),fill=0)
    labels=np.asarray(labels)
    assert labels.min()>0
    for k in ("color","normal"):
        out=np.empty((n,n,3),np.uint8)
        for kind in KINDS:
            src=np.asarray(Image.open(TEX/f"houselot_{kind}_{k}.png").convert("RGB"))
            for i,p in enumerate(patches):
                if p.kind!=kind: continue
                rows,cols=np.where(labels==i+1)
                u,v=p.uv((cols+.5)*16/n,44-(rows+.5)*64/n)
                out[rows,cols]=remap(src,u,v)
        im=Image.fromarray(out)
        if k=="color": im.putalpha(102)
        im.save(TEX/f"parcel_01_{k}.png")
    build_detail()


def build():
    for kind in KINDS:
        build_tile(kind)
    build_bank()
    build_atlas()
    build_sample()


if __name__=="__main__":
    build()
