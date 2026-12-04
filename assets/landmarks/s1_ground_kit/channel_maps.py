"""水路の洗い出し砂利・護岸の石肌と静水面を、配布用の色・DX法線へ焼く。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from encode_dds import encode

KIT=Path(__file__).resolve().parent
RAW=KIT.parents[2]/"data/raw/free_assets/g02_polyhaven"
TEX=KIT/"textures"
RNG=np.random.default_rng(543)


def scan(key,role,n):
    f=RAW/key
    p=f/json.loads((f/"source.json").read_text())["files"][role]["path"]
    return np.asarray(Image.open(p).convert("RGB").resize((n,n),Image.Resampling.LANCZOS),dtype=float)


def grade(c,mean,contrast):
    return (c-c.mean(axis=(0,1)))*contrast+mean


def save(key,arr):
    path=TEX/(key+".png")
    Image.fromarray(np.uint8(np.clip(np.rint(arr),0,255))).save(path)
    encode(path)


def masonry():
    color=np.empty((1024,1024,3))
    normal=np.empty_like(color)
    for idx,(src,mean,contrast) in enumerate([
        ("rock_05",(90,82,69),1.20),("rock_05",(112,103,88),1.38),
        ("brushed_concrete",(60,57,48),1.42),("dry_river_pebbles",(105,98,78),1.18),
    ]):
        r,c=divmod(idx,2)
        box=np.s_[r*512:(r+1)*512,c*512:(c+1)*512]
        color[box]=grade(scan(src,"color",512),mean,contrast)
        normal[box]=scan(src,"normal",512)
    save("channel_masonry_color",color)
    save("channel_masonry_normal",normal)


def stream():
    # 全長を一度だけ展開。y は区間の長手、x は両岸間の正規化距離。
    w,h=2048,256
    y,x=np.meshgrid(np.arange(w)*64/w,(np.arange(h)+.5)/h)
    drift=np.sin(y*.94+x*4.7)*.08+np.sin(y*.22+x*9.1)*.03
    broad=(np.sin(y*.33+x*2.8)+np.cos(y*.68-x*3.3)+np.sin(y*.21-x*9.4))/3
    sheet=np.exp(-((x-.45-drift)/.28)**2)
    depth=np.minimum(x,1-x)*2
    base=np.stack((61-17*depth,68+depth*1.5,58+depth*15),axis=-1)
    pebbles=scan("dry_river_pebbles","color",512)
    # 異なる向きと倍率を混ぜ、縁の浅い所だけ水底の輪郭が読めるようにする。
    def bed(scale,angle):
        u=(y*np.cos(angle)/scale+x*1.7*np.sin(angle)/scale+drift*.7)%1
        v=(-y*np.sin(angle)/scale+x*1.7*np.cos(angle)/scale+drift*.4)%1
        return pebbles[np.int32(v*512),np.int32(u*512)]
    bed_color=(bed(1.48,.11)*.7+bed(2.17,.41)*.3)
    mask=np.clip((.29-depth)*2.6,0,.63)+.06
    water=base*(1-mask[:,:,None])+grade(bed_color,(90,91,74),.65)*mask[:,:,None]
    # 波頭の位相・角度を流れの幅に沿って変える。縁の波の合流部に小さい反射を置く。
    phase=2*np.pi*(y*(2.15+.07*np.sin(x*8))+.53*np.sin(y*.68-x*8.6)+x*1.65)
    phase2=2*np.pi*(y*3.11+.26*np.sin(y*.41+x*13.9)-x*2.27)
    crest=np.maximum(0,np.sin(phase)*.73+np.cos(phase2)*.27)
    flux=.5+.5*np.sin(x*11.2-y*.67+drift*3.9)
    thin_light=(crest**6)*flux*(.25+.75*sheet)
    water+=(broad*6+11*sheet+thin_light*42)[:,:,None]*np.array([.75,.91,1.])
    ripple=(.0017+.0042*flux)*(.77*np.sin(phase)+.23*np.sin(phase2))
    sy,sx=np.gradient(ripple,1.7/h,64/w)
    vec=np.stack((-sx,-sy,np.ones_like(sx)),axis=-1)
    vec/=np.linalg.norm(vec,axis=-1,keepdims=True)
    save("channel_water_color",water)
    save("channel_water_normal",(vec+1)*127.5)


if __name__=="__main__":
    masonry()
    stream()
