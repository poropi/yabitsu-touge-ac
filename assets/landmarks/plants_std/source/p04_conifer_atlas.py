"""既存の2048角アトラスの近景領域に、スギの下垂枝とヒノキの扇状枝を描く。"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from p02_model import ASSET,ROOT

LIGHT=ASSET.parent/'trees_light'
ATLAS='near_satoyama.png'
BROAD_SIZE=204

def hinoki_tip(source,rng):
    # 鱗片葉の小枝は一平面上で扇状に二叉する。葉色はヒノキの元画像から拾う。
    image=Image.new('RGBA',(244,132))
    draw=ImageDraw.Draw(image);pixels=np.asarray(source)
    sample=pixels[(pixels[:,:,3]>230)&(pixels[:,:,1]>pixels[:,:,0]*1.12),:3]
    palette=np.quantile(sample,[.37,.61,.82],axis=0)
    def fork(point,angle,length,depth):
        vec=np.array([np.cos(angle),np.sin(angle)])
        end=point+vec*length
        color=palette[rng.integers(0,len(palette))]*rng.uniform(.85,1.08)
        rgba=tuple(np.clip(color,0,255).astype(int))+(255,)
        width=max(1,depth+1)
        draw.line([tuple(point),tuple(end)],fill=rgba,width=width)
        if depth:
            for sign in (-1,1):
                base=point+vec*length*rng.uniform(.53,.84)
                fork(base,angle+sign*rng.uniform(.34,.83),length*rng.uniform(.48,.67),depth-1)
            fork(end,angle+rng.uniform(-.22,.22),length*.68,depth-1)
        else:
            across=np.array([-vec[1],vec[0]])*2.0
            draw.polygon([tuple(point-across),tuple(end+vec*3),tuple(point+across)],fill=rgba)
    for j in range(4):
        fork(np.array([8.,66.]),(j-1.5)*.27,55+rng.uniform(-4,7),4)
    return image.crop(image.getbbox())

def cluster(species,variant,source):
    rng=np.random.default_rng(8621+variant+(911 if species=='hinoki' else 0))
    tile=Image.new('RGBA',(512,512));draw=ImageDraw.Draw(tile)
    cedar=species=='sugi'
    # 針葉の元画像の枝先だけを取り出す。幹から出る1枚の羽状葉には使わない。
    tips=[source.crop((540,12+dy,1018,470+dy)) for dy in (0,510)]
    if not cedar:tips=[hinoki_tip(source,rng) for _ in range(2)]
    origin=np.array([250+rng.uniform(-16,16),18.])
    count=10 if cedar else 9
    for j in range(count):
        x=2*j/(count-1)-1
        end=np.array([252+x*rng.uniform(197,239),rng.uniform(322,489)-abs(x)*rng.uniform(28,96)+48*np.sin(j*2.48)])
        ctrl=np.array([252+x*rng.uniform(188,267),rng.uniform(109,175) if cedar else rng.uniform(199,267)])
        def curve(t):return (1-t)**2*origin+2*t*(1-t)*ctrl+t*t*end
        draw.line([tuple(curve(t)) for t in np.linspace(0,1,24)],fill=(52,59,38,255),width=3)
        for k,t in enumerate(np.linspace(.12,.99,14 if cedar else 11)):
            xy=curve(t)
            sign=(-1)**(j+k)
            heading=(90+sign*rng.uniform(12,41)-x*23) if cedar else (90+sign*rng.uniform(42,67)-x*24)
            length=rng.uniform(77,119)*(1-.26*t)
            stamp=tips[k%2].resize((int(length),int(length*(rng.uniform(.53,.84) if cedar else rng.uniform(.61,.91)))),Image.Resampling.LANCZOS)
            pixels=np.array(stamp)
            shade=(.81+.67*t+.17*x)*rng.uniform(.81,1.16)
            pixels[:,:,:3]=np.clip(pixels[:,:,:3]*shade*(1.0 if cedar else np.array([.78,.78,.88])),0,255).astype('B')
            stamp=Image.fromarray(pixels).rotate(-heading,Image.Resampling.BICUBIC,expand=True)
            rad=np.deg2rad(heading)
            center=xy+length*.35*np.array([np.cos(rad),np.sin(rad)])
            tile.alpha_composite(stamp,tuple(np.rint(center-np.array(stamp.size)/2).astype(int)))
    bbox=tile.getbbox();inside=tile.crop(bbox).resize((494,494),Image.Resampling.LANCZOS)
    tile=Image.new('RGBA',(512,512));tile.alpha_composite(inside,(9,9))
    arr=np.array(tile);empty=arr[:,:,3]<20
    nn=distance_transform_edt(empty,return_distances=False,return_indices=True)
    arr[empty,:3]=arr[nn[0][empty],nn[1][empty],:3]
    return Image.fromarray(arr)

def bake():
    atlas=Image.open(LIGHT/'trees_light.png').convert('RGBA')
    for j,species in enumerate(('sugi','hinoki')):
        archive=ROOT/'export/forest/20261031_093533/extension/trees'/(species+'_a.zip')
        with ZipFile(archive) as z:
            leaf=Image.open(BytesIO(z.read(species+'_leaf.dds'))).convert('RGBA')
        for i in range(2):atlas.paste(cluster(species,i,leaf),(1024+512*i,512*j))
    broad=Image.open(ASSET/'broadleaf_summer.png').convert('RGBA')
    for i in range(14):
        x,y=i%4*512,i//4*512
        tile=broad.crop((x,y,x+512,y+512)).resize((BROAD_SIZE,BROAD_SIZE),Image.Resampling.LANCZOS)
        atlas.paste(tile,(1024+i%5*BROAD_SIZE,1024+i//5*BROAD_SIZE))
    atlas.save(ASSET/ATLAS)
if __name__=='__main__':bake()
