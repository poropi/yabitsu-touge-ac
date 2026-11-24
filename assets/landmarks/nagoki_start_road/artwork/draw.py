"""舗装の骨材、区画線の摩耗、点字板、鋳鉄蓋を白紙から描く。写真は使わない。"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw
OUT=Path(__file__).resolve().parent
rng=np.random.default_rng(24670)
N=768
def texture(name,rgb,grain,wash,pebble=0):
    white=rng.normal(size=(N,N))
    def band(radius):
        a=gaussian_filter(rng.normal(size=(N,N)),radius,mode='wrap')
        return (a-a.mean())/a.std()
    coarse=band(26); fine=band(1.0)
    values=white*grain + coarse*wash + fine*grain*.52
    if pebble:
        values+=np.where(fine>1.2,(fine-1.2)*pebble,0)-np.where(fine< -1.3,(-fine-1.3)*pebble*.65,0)
    image=np.clip(np.array(rgb)[None,None,:]+values[:,:,None],0,255).astype('uint8')
    Image.fromarray(image).save(OUT/(name+'.png'))
texture('junction',(104,103,99),7.8,2.1,15)
texture('prefecture',(73,73,73),4.3,1.6,8)
texture('repair',(79,78,76),5.4,2.1,8)
texture('walk',(105,101,94),6.4,3.3,10)
texture('curb',(158,154,142),6.8,3.6,12)
texture('plant',(87,87,51),10.5,6.1,16)
texture('white',(224,222,209),6,2.3,5)
texture('orange',(229,148,65),4.8,3.1,5)
def plate(kind):
    n=384; hi=3; img=Image.new('RGB',(n*hi,n*hi),'#bd965b');d=ImageDraw.Draw(img)
    def box(b):return tuple(round(t*n*hi/.30) for t in b)
    def feature(b,rounding):
        # 普通板の縁は面取り。突起の周囲を濃く、上面の光る側を淡くする。
        for inset,col in [(0,'#a3824e'),(.0012,'#c7a064'),(.0025,'#dbb475')]:
            p=(b[0]+inset,b[1]+inset,b[2]-inset,b[3]-inset)
            d.rounded_rectangle(box(p),radius=max(1,round((rounding-inset)*n*hi/.3)),fill=col)
    d.rectangle(box((0,0,.30,.30)),outline='#83715b',width=hi*2)
    if kind=='dots':
        for x in np.linspace(.031,.269,5):
            for y in np.linspace(.031,.269,5):feature((x-.011,y-.011,x+.011,y+.011),.011)
    else:
        for x in [.0375,.1125,.1875,.2625]:feature((x-.013,.017,x+.013,.283),.011)
    p=np.asarray(img.resize((n,n),Image.Resampling.LANCZOS)).astype(float)+rng.normal(0,3,(n,n,1))
    Image.fromarray(np.uint8(np.clip(p,0,255))).save(OUT/('tactile_'+kind+'.png'))
plate('dots');plate('bars')
n=384
im=Image.new('RGB',(n,n),'#4b4944');d=ImageDraw.Draw(im)
for i in range(-n,n*2,16):
    d.line((i,0,i+n,n),fill='#6e6b60',width=3);d.line((i,n,i+n,0),fill='#353733',width=3)
for i in (6,12,19,28):d.ellipse((i,i,n-i,n-i),outline='#49483e' if i%2 else '#777368',width=3)
im.save(OUT/'iron_cover.png')
im=Image.new('RGB',(240,360),'#6c6a61');d=ImageDraw.Draw(im)
for i in range(12,349,16):
    d.rounded_rectangle((13,i,226,i+10),radius=4,fill='#302f29')
    d.line((16,i+11,223,i+11),fill='#979287',width=2)
for x in (8,80,160,232):d.line((x,8,x,352),fill='#868477',width=4)
d.rectangle((2,2,237,357),outline='#49473d',width=6);im.save(OUT/'grating.png')
