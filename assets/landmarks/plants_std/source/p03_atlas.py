"""竹の下垂枝、夏モミジの葉と生け垣用の枝葉。葉身の明暗はM1の写真素材から採る。"""
from PIL import Image, ImageDraw
import numpy as np
from scipy.ndimage import distance_transform_edt
from p02_atlas import stamp, line, ASSET, source
from scipy.ndimage import map_coordinates

SIZE=512
atlas=Image.new('RGBA',(2048,2048))
def bamboo(tile,rng):
    dr=ImageDraw.Draw(tile)
    base=np.array([256.,501.])
    # 主枝から左右へ細枝を互生させる。小枝の根元側にも葉を残す。
    bend=rng.uniform(-52,52)
    def axis(t):return np.array([256+bend*np.sin(t*2.4),497-447*t])
    line(dr,[axis(t) for t in np.linspace(0,1,36)],(72,86,41,255),4)
    for j,t in enumerate(np.linspace(.08,.98,21)):
        sign=(-1)**j
        foot=axis(t)
        arm=np.array([sign*(68+73*np.sin(np.pi*t))*rng.uniform(.77,1.15),-rng.uniform(29,65)])
        for k in range(5):
            u=(k+1)/5
            end=foot+arm*u+np.array([0,22*np.sin(u*np.pi)])
            line(dr,[foot,end],(55,69,34,255),2)
            for m in range(3):
                ang=-np.pi*.50+sign*(.36+.54*m)+rng.uniform(-.22,.22)
                length=rng.uniform(45,87)
                stamp(tile,end,end+length*np.r_[np.cos(ang),np.sin(ang)],length*rng.uniform(.15,.205),
                      rng.uniform(.67,1.30)*(1-.19*(1-u)),'bamboo')

def paste(idx,im):
    box=im.getbbox()
    im=im.crop(box).resize((488,488),Image.Resampling.LANCZOS)
    bg=Image.new('RGBA',(512,512)); bg.alpha_composite(im,(12,12))
    arr=np.array(bg);empty=arr[:,:,3]<18
    near=distance_transform_edt(empty,return_distances=False,return_indices=True)
    arr[empty,:3]=arr[near[0][empty],near[1][empty],:3]
    atlas.paste(Image.fromarray(arr),(idx%4*512,idx//4*512))


def maple_leaf(angle,shade,rng):
    n=94;center=np.array([46.,60.])
    mask=Image.new('L',(n,n));pen=ImageDraw.Draw(mask)
    veins=Image.new('L',(n,n));vein=ImageDraw.Draw(veins)
    for j in range(-3,4):
        az=np.radians(j*34+rng.uniform(-5,5)-90)
        axis=np.r_[np.cos(az),np.sin(az)];normal=axis[::-1]*[-1,1]
        length=(52-abs(j)*6)*rng.uniform(.91,1.03)
        t=np.linspace(0,1,29)
        edge=length*.161*np.sin(t*np.pi)**.81*(1-.48*t)*(1+.16*(np.arange(len(t))%2))
        mid=center+t[:,None]*length*axis
        points=np.r_[mid+normal*edge[:,None],(mid-normal*edge[:,None])[::-1]]
        pen.polygon(list(map(tuple,points)),fill=255)
        vein.line([tuple(center),tuple(center+axis*length*.86)],fill=55,width=1)
    y,x=np.mgrid[:n,:n]
    # M1の葉の隆起と明暗を掌状の輪郭に写す。
    u=x/n;v=y/n
    sampled=map_coordinates(source[:,:,1],[(132+10*v+8*u)*source.shape[0]/400,
                                          (76-40*u-7*v)*source.shape[1]/400],order=1)
    value=np.clip(sampled/72,.48,1.52)*shade*(1+.16*np.sin(u*6+v*2))
    rgb=(value[:,:,None]*[38,65,29]+np.array(veins)[:,:,None]*[.15,.19,.06])
    im=Image.fromarray(np.dstack([np.clip(rgb,0,255).astype('uint8'),np.asarray(mask)]))
    return im.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)

def maple(tile,rng):
    draw=ImageDraw.Draw(tile)
    base=np.array([256.,484.])
    for j in range(6):
        side=(j-2.5)/2.5
        tip=np.array([252+side*190,rng.uniform(66,110)+abs(side)*55])
        mid=(base+tip)*.5+[side*42,-45]
        def curve(t):return (1-t)**2*base+2*(1-t)*t*mid+t*t*tip
        line(draw,[curve(t) for t in np.linspace(0,1,21)],(67,61,38,255),4)
        for t in np.linspace(.25,1,6):
            joint=curve(t)
            for sign in (-1,1):
                end=joint+[sign*rng.uniform(13,33),-rng.uniform(8,26)]
                line(draw,[joint,end],(81,69,45,255),2)
                leaf=maple_leaf(-sign*rng.uniform(22,81)-side*27,rng.uniform(.63,1.17),rng)
                width=int(rng.uniform(36,70))
                leaf=leaf.resize((width,int(width*rng.uniform(.60,.90))),Image.Resampling.LANCZOS)
                tile.alpha_composite(leaf,tuple(np.round(end-np.array(leaf.size)*.5).astype(int)))

if __name__=='__main__':
    for idx in range(4):
        tile=Image.new('RGBA',(512,512));bamboo(tile,np.random.default_rng(2197+idx));paste(idx,tile)
    for idx in range(4,8):
        tile=Image.new('RGBA',(512,512));maple(tile,np.random.default_rng(730+idx));paste(idx,tile)
    pine=Image.open(ASSET.parents[2]/'export/plants_std/ref/before_samples/t06_t04_img_37.dds.png').convert('RGBA')
    arr=np.array(pine);light=arr[:,:,1].astype(float)
    arr[:,:,:3]=np.uint8(np.minimum(255,light[:,:,None]*np.array([.41,.63,.34])))
    paste(8,Image.fromarray(arr))
    original=Image.open(ASSET.parents[2]/'export/plants_std/ref/before_samples/t07_t04_img_39.dds.png').convert('RGBA').resize((1016,1016),Image.Resampling.LANCZOS)
    pixels=np.array(original);r,g,b=pixels[:,:,:3].astype(float).transpose(2,0,1)
    # 赤銅色の葉と既存の小枝を残した基層。明部は若葉、枝の奥は青味のある夏の緑。
    tone=np.clip((.59*r+.35*g+.06*b)/99,.19,2.2)
    rgb=tone[:,:,None]**1.16*np.array([32.,52.,25.])
    pixels[:,:,:3]=np.uint8(np.clip(rgb,0,255))
    atlas.paste(Image.fromarray(pixels),(1028,1028))
    # 稈の24節を全高に対応させる。上半分では同じ高さに幾何の枝元が来る。
    y,x=np.mgrid[:512,:512]
    t=np.clip((505-y)/499,0,1);phase=(t*24+.5)%1-.5
    grain=1+.09*np.sin(x*.073)+.045*np.cos(x*.33)
    shade=grain-.40*np.exp(-(phase/.068)**2)+.33*np.exp(-((phase-.087)/.064)**2)
    cane=np.uint8(np.clip(shade[:,:,None]*[70,91,45],0,255))
    atlas.paste(Image.fromarray(cane).convert('RGBA'),(512,1024))
    atlas.save(ASSET/'satoyama_summer.png')
