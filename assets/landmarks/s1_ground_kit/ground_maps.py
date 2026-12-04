"""16 × 64 m の試験区画に、実寸のスキャンと土地利用の境を焼き込む。"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent
TEX = ROOT / "textures"
N = 2048
WIDTH = 16
LENGTH = 64
YMIN = -20
TILES = dict(soil=2, lawn=2.51, weeds=2, bamboo=2.14, forest=3, gravel=2,
             asphalt=2, concrete=2.5, pavers=2, water=2, stone=1.9)


def noise(x, y, size, seed):
    x, y = x / size, y / size
    ix, iy = np.floor(x), np.floor(y)
    u, v = x-ix, y-iy
    u, v = u*u*(3-2*u), v*v*(3-2*v)

    def hashed(dx, dy):
        a = np.sin((ix+dx)*127.1 + (iy+dy)*311.7 + seed*31.4159)*43758.5453
        return a - np.floor(a)

    return ((1-u)*hashed(0,0)+u*hashed(1,0))*(1-v) + ((1-u)*hashed(0,1)+u*hashed(1,1))*v


def smooth(x, low, high):
    t = np.clip((x-low)/(high-low), 0, 1)
    return t*t*(3-2*t)


@lru_cache(maxsize=24)
def source(key, kind):
    return np.asarray(Image.open(TEX / f"{key}_{kind}.png").convert("RGB"), dtype=np.float32)


def sample(key, x, y):
    scale = TILES[key]
    # 石の目地・刷毛引きの方向は保ち、有機質の地表は向きの違うスキャンを交差させる。
    fixed = key in {"pavers","concrete","stone","water"}
    angles = [0.] if fixed else [0.16, -1.23]
    fade = smooth(noise(x,y,1.75,18),.25,.75)
    layers = []
    for j, a in enumerate(angles):
        c, s = np.cos(a), np.sin(a)
        co = source(key, "color")
        h,w = co.shape[:2]
        col = ((c*x-s*y)/scale+j*.411)*w
        row = (-(s*x+c*y)/scale+j*.183)*h
        coords = np.broadcast_arrays(row,col)
        def tex(kind):
            im = source(key,kind)
            return np.stack([map_coordinates(im[:,:,k],coords,order=1,mode="grid-wrap",prefilter=False)
                             for k in range(3)],axis=-1)
        color = tex("color")
        norm = tex("normal") / 127.5 - 1
        # DX の Y は画像の下向き。回転前の区画接線系へ戻す。
        nx, ny = norm[:,:,0].copy(), norm[:,:,1].copy()
        norm[:,:,0], norm[:,:,1] = c*nx-s*ny, s*nx+c*ny
        layers.append((color,norm))
    return layers[0] if fixed else mix(*layers,fade)


def mix(a,b,t):
    t = np.broadcast_to(t,a[0].shape[:2])[...,None]
    return tuple(left*(1-t)+right*t for left,right in zip(a,b))


def tint(pair, factor):
    if isinstance(factor,np.ndarray) and factor.ndim==2:
        factor=factor[:,:,None]
    return pair[0]*factor,pair[1]


def maps(cat,x,y):
    if cat == 1:
        # 家の車庫と庭の境界は敷地ごとに決まる。単一区画の照会は配布見本に合わせる。
        from houselot_maps import remap
        uv = (x/WIDTH, (y-YMIN)/LENGTH)
        return (remap(source("parcel_01","color"),*uv),
                remap(source("parcel_01","normal"),*uv)/127.5-1)
    wide=noise(x,y,5.6,cat+2)
    mid=noise(x,y,1.13,cat+9)
    fleck=noise(x,y,.16,cat+13)
    rough=(mid-.5)*.36+(fleck-.5)*.15
    def surf(k):
        return sample(k,x,y)
    if cat==2:
        ridge=.5+.5*np.cos((x-.45)*2*np.pi/.9)
        out=tint(surf("soil"),.81+.24*ridge+.18*mid)
    elif cat==3:
        mud=mix(surf("soil"),tint(surf("water"),np.array([.77,.85,.61])),
                .38+.47*wide)
        bank=np.minimum(x-1.01,np.abs(y-12.)-.43)
        turf=mix(surf("soil"),surf("lawn"),.48+.43*mid)
        out=mix(turf,mud,smooth(bank+rough*.40,-.12,.19))
    elif cat==4:
        cut=mix(surf("soil"),surf("lawn"),smooth(wide*.25+mid*.55+fleck*.20,.21,.50))
        out=tint(cut,.94+.07*np.sin(y*1.7+x*.22)+.05*mid)
    elif cat==5:
        dry=mix(surf("soil"),surf("weeds"),smooth(.44*wide+.42*mid+.14*fleck,.23,.52))
        out=mix(dry,surf("lawn"),.22*smooth(mid,.50,.92))
    elif cat==6:
        out=mix(surf("soil"),surf("bamboo"),.60+.38*mid)
        out=tint(out,np.array([.83,.83,.77]))
    elif cat==7:
        out=mix(surf("forest"),surf("soil"),.56*smooth(.45*mid+.55*wide,.52,.78))
    elif cat==8:
        center=2.92+1.07*np.sin((y-12)*.115)+.24*np.sin(y*.37)
        distance=np.minimum(abs(x-center+.74),abs(x-center-.74))
        wheel=(1-smooth(distance+rough*.5,.105,.36))*(.5+.48*wide)
        dust=smooth(.48*wide+.36*mid+.16*fleck,.35,.75)*.43
        sand=tint(surf("soil"),np.array([1.19,1.23,1.26]))
        out=mix(surf("gravel"),sand,np.maximum(wheel,dust))
    elif cat==9:
        p=surf("pavers")
        # 有色誘導ブロックを石畳に収める。各ブロックの溝・凸条も法線へ焼く。
        band=np.minimum(abs(x-1.52),abs(y+2.9))
        along=(abs(x-1.52)<abs(y+2.9))
        across=np.where(along,x-1.52,y+2.9)
        tilejoint=np.minimum(abs((x-.12)%.3-.15),abs((y+.05)%.3-.15))
        ridge=np.cos(across/.055*2*np.pi)
        tactile=tint(surf("concrete"),np.array([1.39,1.12,.59]))
        tactile=tint(tactile,(.88+.12*smooth(ridge,-.15,.55))*(.71+.29*smooth(tilejoint,0,.018)))
        nt=tactile[1].copy()
        nt[:,:,0]+=np.where(along,.42*np.sin(across/.055*2*np.pi),0)
        nt[:,:,1]+=np.where(along,0,-.42*np.sin(across/.055*2*np.pi))
        p=mix(p,(tactile[0],nt),1-smooth(band,.146,.155))
        # 広場の縁にコンクリート歩道、奥にアスファルトの乗り入れを作る。
        apron=1-smooth(x,.47,.50)
        seam=abs((y+.15)%2.2-1.1)
        p=mix(p,tint(surf("concrete"),.72+.28*smooth(seam,0,.024)),apron)
        asphalt=surf("asphalt")
        worn=.84+.24*wide+.11*smooth(mid,.4,.78)
        seam=np.abs(x-7.2-.18*np.sin(y*.62)-.12*np.sin(y*1.12))
        asphalt=tint(asphalt,worn*(.66+.34*smooth(seam,.015,.055)))
        out=mix(p,asphalt,smooth(np.maximum(y-29.,x-6.1),-.03,.03))
    else:
        water=surf("water")
        bank=mix(surf("soil"),surf("weeds"),smooth(mid*.6+wide*.4,.28,.61))
        out=mix(water,bank,smooth(x,1.78,1.82))
    return tint(out,.82+.28*wide+.09*mid)


def build(cat):
    if cat == 1:
        from houselot_maps import build as build_houselot
        build_houselot()
        return
    color=Image.new("RGB",(N,N))
    normal=Image.new("RGB",(N,N))
    x=(np.arange(N,dtype=np.float32)[None,:]+.5)*WIDTH/N
    for start in range(0,N,64):
        y=YMIN+LENGTH-(np.arange(start,start+64,dtype=np.float32)[:,None]+.5)*LENGTH/N
        co,no=maps(cat,x,y)
        no/=np.maximum(np.linalg.norm(no,axis=-1,keepdims=True),.0001)
        color.paste(Image.fromarray(np.clip(co,0,255).astype("uint8")),(0,start))
        normal.paste(Image.fromarray(np.clip((no+1)*127.5,0,255).astype("uint8")),(0,start))
    color.save(TEX/f"parcel_{cat:02}_color.png")
    normal.save(TEX/f"parcel_{cat:02}_normal.png")
    print(f"generated parcel {cat:02}",flush=True)


if __name__=="__main__":
    for num in sys.argv[1:] or range(1,11):
        build(int(num))
