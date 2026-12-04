"""路肩4地点の葉の大きさ・刈り口に合わせ、奥から手前へ写真由来の小枝を焼く。"""
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,distance_transform_edt
from p02_atlas import ASSET,stamp,line

def twig(rng,site):
    tile=Image.new('RGBA',(150,160));dr=ImageDraw.Draw(tile)
    root=np.array([76.,150.]);end=np.array([rng.uniform(41,108),rng.uniform(11,26)])
    delta=end-root
    line(dr,[root,end],(47,50,29,255),3)
    for k in range(13):
        t=(k+.8)/14
        joint=root+delta*t;sign=(-1)**k
        tip=joint+np.r_[sign*rng.uniform(11,30)*(1.3-.7*t),-rng.uniform(8,17)]
        line(dr,[joint,tip],(49,59,32,255),2)
        for n in range(4):
            a=-1.32+sign*(.30+.40*n)+rng.uniform(-.24,.24)
            length=rng.uniform(23,42)*(1.13 if site==0 else .87 if site==1 else 1.)
            target=tip+length*np.r_[np.cos(a),np.sin(a)]
            ratio= (.29,.48,.41,.34)[site]
            stamp(tile,tip,target,ratio*length,rng.uniform(.69,1.28),'azalea')
    return tile.crop(tile.getbbox())

def panel(site,end_on,buds,rng):
    width=512 if end_on else 1536
    height=512
    im=Image.new('RGBA',(width,height));pen=ImageDraw.Draw(im)
    # 手前へ出る枝は明るく、陰の枝は低明度にする。葉先の外周は各小枝の透過輪郭そのもの。
    count=1 if end_on else (4 if site==1 else 3)
    pitch=width/(count+.42)
    draws=[]
    for j in range(count):
        cx=width/2 if end_on else pitch*(j+.71)
        rx=(width*.43 if end_on else pitch*.62)*rng.uniform(.91,1.02)
        rz=(.44 if site==3 else .42)*height*rng.uniform(.92,1.04)
        cz=height*(.50+.025*rng.uniform(-1,1))
        exponent=(2.3,2.25,1.9,2.9)[site]
        root=np.array([cx+rng.uniform(-9,9),height-13.])
        for k in range(7):
            tip=np.array([cx+rng.uniform(-.47,.47)*rx,cz+rz*rng.uniform(-.3,.6)])
            line(pen,[root,root+.46*(tip-root)+[rng.uniform(-9,9),5],tip],(46,46,29,255),int(rng.integers(3,6)))
        # 暗い内側の小枝を芯まで生やす。葉の抜けが同じ場所で前後に貫通するのを避ける。
        for k in range(560):
            theta=rng.uniform(0,np.pi*2);rad=np.sqrt(rng.random())*.88
            xx=np.cos(theta)*rad;zz=np.sin(theta)*rad
            draws.append((-.95+rng.uniform(0,.16),cx+xx*rx,cz-zz*rz,rng.uniform(49,75),
                          rng.uniform(-78,78),rng.uniform(.43,.65),rng.integers(len(buds))))
        for k in range(740 if end_on else 1170):
            # 前面だけでなく後方の葉も、同じ株の中に重ねる。
            n=rng.normal(size=3);n/=np.linalg.norm(n)
            surf=np.sign(n)*np.abs(n)**(2/exponent)
            x,depth,z=surf
            shadow=.60+.25*depth+.20*z-.12*x+rng.uniform(-.08,.12)
            px=cx+rx*x;py=cz-rz*z
            length=rng.uniform(42,78)*(1.2 if site==0 else .94 if site==1 else 1.)
            a=float(-x*55+z*17+rng.normal(0,27))
            draws.append((depth+rng.uniform(-.19,.19),px,py,length,a,np.clip(shadow,.39,1.20),rng.integers(len(buds))))
    for _,x,y,w,a,tone,idx in sorted(draws):
        pic=buds[idx].rotate(a,Image.Resampling.BICUBIC,expand=True)
        pic=pic.resize((int(w),max(5,int(w*rng.uniform(.72,1.23)))),Image.Resampling.LANCZOS)
        arr=np.array(pic);arr[:,:,:3]=np.uint8(np.clip(arr[:,:,:3]*tone*1.36,0,255))
        im.alpha_composite(Image.fromarray(arr),(round(x-pic.width*.5),round(y-pic.height*.5)))
    im=im.crop(im.getbbox()).resize((width-12,height-12),Image.Resampling.LANCZOS)
    frame=Image.new('RGBA',(width,height));frame.alpha_composite(im,(6,6))
    arr=np.array(frame);empty=arr[:,:,3]<20
    nearest=distance_transform_edt(empty,return_distances=False,return_indices=True)
    arr[empty,:3]=arr[nearest[0][empty],nearest[1][empty],:3]
    return Image.fromarray(arr)

if __name__=='__main__':
    atlas=Image.new('RGBA',(2048,2048))
    for j in range(4):
        rng=np.random.default_rng(4015+j)
        buds=[twig(rng,j) for _ in range(21)]
        atlas.paste(panel(j,False,buds,rng),(0,j*512))
        atlas.paste(panel(j,True,buds,rng),(1536,j*512))
    atlas.save(ASSET/'roadside_hedges.png')
