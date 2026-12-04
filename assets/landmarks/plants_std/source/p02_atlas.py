"""M1 の原木の写真から葉脈を取り、植形別に枝先・つる・長葉を1枚に焼く。"""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt

ASSET=Path(__file__).resolve().parents[1]
ROOT=ASSET.parents[2]
source=np.asarray(Image.open(ROOT/'data/raw/polyhaven_models/tree_small_02/textures/tree_small_02_leaves_diff_2k.jpg').convert('RGB'),float)
rng=np.random.default_rng(402714)
size=512
atlas=Image.new('RGBA',(2048,2048))
# 写真内の葉身を中央脈に沿って読み、小葉の長さ・幅・折れを個別に与える。
def leaf(length,width,angle,shade,kind):
    length=max(5,int(length));width=max(3,int(width))
    y,x=np.mgrid[0:width,0:length]
    u=(x+.5)/length; v=((y+.5)/width-.5)*2
    lobes=1-.15*np.exp(-((u-.40)/.085)**2) if kind=='vine' else 1
    profile=np.sin(np.pi*u)**(.63 if kind in ('vine','azalea') else .89)*lobes
    bend=.12*np.sin(np.pi*u)*(u-.17)
    across=(v-bend)/np.maximum(profile,.008)
    mask=np.clip((1-abs(across))*width*.48,0,1)
    # サンプル位置は 400 px 縮小時の左中段にある一枚の葉。
    xx=(77-51*u+2.4*across*profile)*source.shape[1]/400
    yy=(133+18*u+11*across*profile)*source.shape[0]/400
    rgb=np.stack([map_coordinates(source[:,:,j],[yy,xx],order=1) for j in range(3)],axis=-1)
    value=(rgb[:,:,1]/69)**1.18
    color={'azalea':[26,39,20],'vine':[33,50,24],'bamboo':[30,47,24],'fern':[24,38,20],'pine':[32,54,31]}[kind]
    value*=shade*(1+.20*across-.18*abs(across)**2)*(1+.10*np.sin(np.pi*u))
    rgba=np.dstack([np.clip(value[:,:,None]*color,0,250),255*mask]).astype('uint8')
    return Image.fromarray(rgba).rotate(-angle,Image.Resampling.BICUBIC,expand=True)

def line(draw,points,color,w):
    draw.line([tuple(p) for p in points],fill=color,width=w,joint='curve')

def blade(draw,base,ctrl,end,w,color):
    t=np.linspace(0,1,23)[:,None]
    path=(1-t)**2*base+2*t*(1-t)*ctrl+t*t*end
    tangent=np.gradient(path,axis=0);norm=tangent[:,[1,0]]*[-1,1]
    norm/=np.maximum(.001,np.linalg.norm(norm,axis=1)[:,None])
    side=norm*w*(1-t)**.63
    for sign,light in [(-1,.74),(1,1.13)]:
        poly=np.r_[path,(path+sign*side)[::-1]]
        draw.polygon(list(map(tuple,poly)),fill=tuple(np.clip(color*light,0,255).astype(int))+(255,))

def stamp(tile,start,end,w,shade,kind):
    delta=end-start; ang=np.degrees(np.arctan2(delta[1],delta[0]))
    pic=leaf(np.linalg.norm(delta),w,ang,shade,kind)
    center=(start+end)*.5
    tile.alpha_composite(pic,tuple(np.round(center-np.array(pic.size)*.5).astype(int)))

def twigs(tile,kind):
    d=ImageDraw.Draw(tile);hanging=kind=='vine'; bamboo=kind=='bamboo';pine=kind=='pine'
    base=np.array([rng.uniform(215,278),62. if hanging else 451.])
    for j in range(10 if kind=='azalea' else 6):
        a=(j+rng.uniform(.15,.85))/(10 if kind=='azalea' else 6)*np.pi
        tip=np.array([251+np.cos(a)*rng.uniform(130,181),rng.uniform(265,407) if hanging else 214-np.sin(a)*rng.uniform(62,154)])
        mid=(base+tip)*.5+[rng.uniform(-43,43),-35]
        curve=lambda t:(1-t)**2*base+2*t*(1-t)*mid+t*t*tip
        line(d,[curve(t) for t in np.linspace(0,1,22)],(62,67,35,255),4 if not pine else 6)
        for u in np.linspace(.30,.99,8 if kind!='azalea' else 10):
            side=(-1)**int(round(u*97)+j);pos=curve(u)
            twig=pos+np.array([side*rng.uniform(17,43),rng.uniform(5,29) if hanging else rng.uniform(-33,-12)])
            line(d,[pos,twig],(63,76,43,255),2)
            for k in range(3 if hanging else 5 if pine else 4):
                ang=(k-1)*( .93 if not pine else .36)+rng.uniform(-.32,.32)+(1.5 if hanging else -1.2)+(side*.62)
                l=rng.uniform(29,54) if bamboo or hanging else rng.uniform(17,33)
                w=l*({'azalea':.47,'vine':.69,'bamboo':.18,'pine':.055}[kind])*rng.uniform(.72,1.12)
                start=twig+(k%2)*.42*(pos-twig)
                stamp(tile,start,start+l*np.array([np.cos(ang),np.sin(ang)]),w,rng.uniform(.68,1.34)*(.74+.37*u),kind)

def bamboo_spray(seed):
    # 竹の末端は掌状の小枝に分かれ、細長い葉が重なりながら先へ垂れる。
    local=np.random.default_rng(seed)
    tile=Image.new('RGBA',(512,512))
    dr=ImageDraw.Draw(tile)
    base=np.array([252.,474.])
    for k in range(11):
        side=(k-5)/5
        tip=np.array([255+side*local.uniform(155,204),72+abs(side)*69+local.uniform(-35,45)])
        ctrl=(base+tip)*.5+[side*61,-65]
        curve=lambda t:(1-t)**2*base+2*t*(1-t)*ctrl+t*t*tip
        line(dr,[curve(t) for t in np.linspace(0,1,22)],(47,61,34,255),3)
        for j,t in enumerate(np.linspace(.24,1,10)):
            q=curve(t);sign=(-1)**(j+k)
            twig=q+[sign*local.uniform(17,46),-local.uniform(10,36)]
            line(dr,[q,twig],(51,68,33,255),2)
            for n in range(4):
                angle=-1.24+sign*(.44+.30*n)+side*.53+local.uniform(-.32,.32)
                length=local.uniform(50,91)*(1.08-.22*t)
                end=twig+length*np.array([np.cos(angle),np.sin(angle)])
                stamp(tile,twig,end,length*local.uniform(.175,.255),local.uniform(.60,1.23),'bamboo')
    return tile

if __name__ == '__main__':
    for j in range(16):
        im=Image.new('RGBA',(size,size));dr=ImageDraw.Draw(im)
        if j<7 or 10<=j<14:
            twigs(im,'azalea' if j<4 else 'vine' if j<7 else 'bamboo' if j<12 else 'pine')
        elif j==7:
            for angle in np.linspace(.27,2.9,9):
                base=np.array([253,463]);tip=base+np.array([np.cos(angle)*212,-np.sin(angle)*358])
                for t in np.linspace(.08,1,21):
                    p=base+t*(tip-base)+[0,-80*np.sin(np.pi*t)]
                    for sign in [-1,1]:
                        off=np.array([*(tip-base)[[1,0]]])*[-1,1]
                        q=p+off/np.linalg.norm(off)*sign*40*np.sin(np.pi*t)+(tip-base)*.06
                        stamp(im,p,q,7,rng.uniform(.78,1.36),'fern')
                line(dr,[base+t*(tip-base)+[0,-80*np.sin(np.pi*t)] for t in np.linspace(0,1,22)],(55,78,37,255),2)
        elif j==15:
            y,x=np.mgrid[0:512,0:512];tone=1.+.105*np.sin(x*.091)+.042*np.sin(x*.36)+rng.normal(0,.035,(512,512))
            # 一区画に5節。節間の長さと縁の濃さに小さな差を付ける。
            for pos in (52,153,251,354,455):
                tone-=.35*np.exp(-((y-pos)/1.8)**2)+.15*np.exp(-((y-pos-5)/3.)**2)
                tone+=.38*np.exp(-((y-pos-2.3)/1.1)**2)
            rgb=np.uint8(np.clip(tone[:,:,None]*[63,79,43],0,255));im=Image.fromarray(rgb).convert('RGBA')
        else:
            for k in range(115 if j!=14 else 74):
                a=rng.uniform(0,2*np.pi);side=np.cos(a)
                base=np.array([256+rng.normal(0,22),462+rng.normal(0,4)])
                reach=abs(side)*rng.uniform(86,228)
                top=rng.uniform(150,410)*(1-.32*abs(side))
                tip=base+[np.sign(side)*reach,-top*rng.uniform(.42,.91)]
                ctrl=base+[side*reach*.40,-top*1.45]
                col=np.array([62,87,37])*rng.uniform(.53,1.46)*(1 if k%11 else np.array([1.46,1.14,.96]))
                blade(dr,base,ctrl,tip,rng.uniform(1.6,4.1),col)
        if j in (10,11):im=bamboo_spray(221+j)
        if j!=15:
            box=im.getbbox();im=im.crop(box)
            im.thumbnail((488,488),Image.Resampling.LANCZOS)
            # 各タイルの実体部分は同じUV矩形に収め、縁には補間用の余白を残す。
            im=im.resize((488,488),Image.Resampling.LANCZOS)
            bg=Image.new('RGBA',(512,512));bg.alpha_composite(im,(12,12))
            arr=np.array(bg);empty=arr[:,:,3]<26
            near=distance_transform_edt(empty,return_distances=False,return_indices=True)
            arr[empty,:3]=arr[near[0][empty],near[1][empty],:3];im=Image.fromarray(arr)
        atlas.paste(im,(j%4*512,j//4*512))
    atlas.save(ASSET/'minoge_sprigs.png')
