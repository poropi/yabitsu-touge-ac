"""路側の白い波板の泥・剥がれ・退色した帯を描く。入力写真の画素は使わない。"""
from pathlib import Path
import numpy as np
from PIL import Image

def make():
    out=Path(__file__).resolve().parents[1]/'assets/landmarks/kitahara_goal'
    rng=np.random.default_rng(7105)
    w,h=768,128
    x,y=np.meshgrid(np.arange(w)/w,np.arange(h)/h)
    def grain(a,b):
        data=Image.fromarray(rng.integers(0,256,(b,a),dtype=np.uint8))
        return np.asarray(data.resize((w,h),Image.Resampling.BICUBIC)).astype(float)/255
    broad=grain(40,9)
    grit=grain(280,58)
    fine=rng.normal(0,3,(h,w))
    dirt=(broad*.58+grit*.42)*(.72+.25*np.cos(y*5*np.pi))
    for mark in ('worn','striped'):
        base=np.array([197,198,181] if mark=='worn' else [216,216,208],float)
        rgb=base[None,None,:]+fine[:,:,None]-(dirt*28)[:,:,None]
        pits=np.clip((grit*.69+broad*.31-.64)*6,0,1)*(.18+.82*np.sin(np.pi*y)**2)
        rgb=rgb*(1-pits[:,:,None]) + np.array([79,82,66])*pits[:,:,None]
        if mark=='striped':
            shift=(x+.032*y)%1
            stripe=((shift>.27)&(shift<.316))|((shift>.39)&(shift<.428))
            alpha=(stripe*np.clip((grit+0.4*broad-.22)*1.8,.03,.86))[:,:,None]
            rgb=rgb*(1-alpha)+np.array([171,75,38])*alpha
        Image.fromarray(np.uint8(rgb.clip(0,255))).save(out/f'rail_{mark}.png',optimize=True)

    # 既存の自作ドラムの展開図を使い、退色した反射シートと黒ずみを作る。
    atlas=np.asarray(Image.open(out.parent/'r70_construction/drum.png').convert('RGBA')).copy()
    original=atlas[:,:,:3].astype(float)
    red=(original[:,:,0]>original[:,:,1]*1.43)&(original[:,:,0]>original[:,:,2]*1.38)
    pale=(original.min(axis=2)>140)&(original.max(axis=2)-original.min(axis=2)<50)
    variance=rng.normal(0,1.65,original.shape[:2])
    dirt=np.asarray(Image.fromarray(rng.integers(0,255,(99,105),dtype=np.uint8)).resize((atlas.shape[1],atlas.shape[0]),Image.Resampling.BICUBIC)).astype(float)
    grime=((dirt-127)/13+variance)[:,:,None]
    original[red]=original[red]*.23+np.array([117,67,83])*.77
    original[pale]=original[pale]*.3+np.array([167,158,125])*.7
    atlas[:,:,:3]=np.uint8((original+grime).clip(0,255))
    Image.fromarray(atlas).save(out/'rail_drum_faded.png',optimize=True)

if __name__=='__main__':make()
