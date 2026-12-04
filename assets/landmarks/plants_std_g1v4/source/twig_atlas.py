"""枝一本の針葉・鱗葉・互生葉を描き、BC3に圧縮した色相をP15の実測値に合わせる。"""
from pathlib import Path
import colorsys
import json
import math
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ASSET = Path(__file__).resolve().parents[1]
ROOT = ASSET.parents[2]
WORK = ROOT/'export/plants_std/work/p16'
P15 = ASSET.parent/'plants_std_g1v3'
sys.path[:0] = [str(ROOT), str(P15/'source'), str(WORK)]
from color_atlas import stats, shifted, measure_top
from road_dds import unpack
from yabitsu.kn5 import dds_bytes

def twig(species, seed, hue):
    rnd = np.random.default_rng(seed)
    padding = np.array([160.,160.])
    im = Image.new('RGBA', (2688,2688))
    draw = ImageDraw.Draw(im)
    base = np.array([454.,989.])
    # 正三角形に近いUVの底辺中央が枝の付け根。
    def ink(value):
        h = (hue + rnd.uniform(-6,6))/360
        rgb = colorsys.hsv_to_rgb(h, rnd.uniform(.34,.55), np.clip(value,0,235)/255)
        return tuple(round(x*255) for x in rgb) + (255,)
    def stroke(a,b,w0,w1,col):
        direction = b-a
        normal = np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
        pts = [a-normal*w0,b-normal*w1,b+normal*w1,a+normal*w0]
        draw.polygon([tuple(2*(p+padding)) for p in pts],fill=col)
    def path(t):
        return base + np.array([(70*math.sin(t*5.3)+20*t)*math.sin(math.pi*t),-945*t])
    def blade(root, vector, width, shade):
        vec = vector / np.linalg.norm(vector)
        n = np.array([-vec[1],vec[0]]) * width
        ridge = root + vector*.52
        edge = root + vector*.45
        tip = root+vector
        for sign in (-1,1):
            shell = [root, root+vector*.19+n*.70*sign, edge+n*sign,
                     root+vector*.75+n*.63*sign, tip, ridge]
            draw.polygon([tuple(2*(p+padding)) for p in shell],fill=ink(shade*(1+.09*sign)))
        if species=='broadleaf':
            stroke(root,root+vector*.85,.95,.28,ink(shade*1.22))
    levels = {'sugi':13,'hinoki':12,'broadleaf':10}[species]
    def vec(angle):
        return np.array([math.cos(angle),math.sin(angle)])
    def tuft(p, heading, size, shade):
        # 一つの小枝には、スギの針、ヒノキの扁平な鱗片、広葉樹の互生葉を描き分ける。
        count={'sugi':11,'hinoki':8,'broadleaf':5}[species]
        q=p.copy(); bend=rnd.uniform(-.48,.48)
        for k in range(count):
            f=k/count
            direction=heading+bend*f
            end=q+vec(direction)*size/count
            stroke(q,end,2.5*(1-.7*f),1.4*(1-.6*f),ink(shade*.75))
            for sign in ((1 if k%2 else -1,) if species=='broadleaf' else (-1,1)):
                a=direction+sign*rnd.uniform(.55,1.22)
                length=size*({'sugi':.27,'hinoki':.38,'broadleaf':.62}[species])*(1-.43*f)*rnd.uniform(.8,1.24)
                wide=length*{'sugi':.067,'hinoki':.14,'broadleaf':.29}[species]
                blade(q,vec(a)*length,wide,shade*rnd.uniform(.83,1.24))
                if species=='hinoki':
                    for ks in (-1,1):
                        blade(q+vec(a)*length*.31,vec(a+ks*.44)*length*.61,wide*.74,shade*rnd.uniform(.84,1.1))
            q=end
        blade(q,vec(heading+bend)*size*.26,size*.03,shade)
    # Alternating forks differ in sweep and length. Secondary shoots also leaf the main axis.
    for i in range(levels):
        t=i/levels
        stroke(path(t),path((i+1)/levels),6.2*(1-.78*t),5.8*(1-.78*t),(79,61,40,255))
        for side in (-1,1):
            u = (i+rnd.uniform(.1,.95))/levels
            r=path(u)
            strength=(1-u)**.92
            extent=strength*rnd.uniform(230,355)*(1+.22*side*math.sin(6*u+.8))+3
            sweep=rnd.uniform(.20,.75)
            axis=np.array([side*extent,-extent*sweep])
            curve=rnd.uniform(-32,32)*strength
            def rib(x):
                return r+axis*x+np.array([0,curve*math.sin(math.pi*x)])
            count=5+int(6*strength)
            shade=rnd.uniform(44,68)
            for k in range(count):
                f=k/count; p0=rib(f); q=rib((k+1)/count)
                stroke(p0,q,3.8*(1-.74*f),2.9*(1-.74*f),ink(shade*.74))
                direction=math.atan2(q[1]-p0[1],q[0]-p0[0])
                for wing in (-1,1):
                    heading=direction+wing*rnd.uniform(.58,1.28)
                    length=(51+71*strength)*(1-.40*f)*rnd.uniform(.78,1.14)
                    # A terminal tuft thins out at the collar and at the tip of the texture.
                    length*=min(1.,.20+5*u,.16+6*(1-u))
                    tuft(p0,heading,length,shade*rnd.uniform(.78,1.23))
            tuft(rib(.9),math.atan2(axis[1],axis[0]),(32+44*strength),shade)
    if species=='broadleaf':
        # 一本の落葉広葉樹の小枝。各二次枝に長さの違う互生葉を付ける。
        # 表面の中肋と先細りの側脈を光の当たる半面に沿わせる。
        im=Image.new('RGBA',(2688,2688)); draw=ImageDraw.Draw(im)
        def leaf(p,a,length,width,shade):
            axis=vec(a);side=np.array([-axis[1],axis[0]])
            curve=rnd.uniform(-.16,.16)*length
            def spine(t):return p+axis*length*t+side*curve*np.sin(t*np.pi*.84)
            def half(t):return width*np.sin(t*np.pi)**.78*(1.18-.34*t)
            for sign in (-1,1):
                ts=np.linspace(.005,.995,23)
                contour=[spine(t)+side*sign*half(t)*(.95 if i%2 else 1.02) for i,t in enumerate(ts)]
                points=[spine(0),*contour,spine(1),spine(.65),spine(.32)]
                draw.polygon([tuple(2*(v+padding)) for v in points],fill=ink(shade*(1+sign*.085)))
                for t in (.22,.38,.53,.67):
                    stroke(spine(t),spine(t+.12)+side*sign*half(t+.12)*.79,1.25,.30,ink(shade*1.08))
            stroke(spine(.02),spine(.75),1.35,.3,ink(shade*1.27))
        for i in range(7):
            stroke(path(i/7),path((i+1)/7),6*(1-.11*i),5*(1-.11*i),(83,67,48,255))
            for side in (-1,1):
                u=(i+rnd.uniform(.12,.92))/7
                size=(1-u)**.82
                origin=path(u)
                extent=(240+90*rnd.random())*size*(1+side*.15*np.sin(u*6))
                vec0=np.array([side*extent,-extent*rnd.uniform(.2,.92)])
                def sub(t):return origin+vec0*t+np.array([17*side,-25])*size*np.sin(t*np.pi)
                count=3+int(4*size)
                val=rnd.uniform(48,77)
                for k in range(count):
                    x=(k+.25)/count
                    p0=sub(x); q=sub((k+1)/count)
                    stroke(sub(k/count),q,2.8*(1-.62*x),1.7*(1-.6*x),(78,69,44,255))
                    az=np.arctan2(vec0[1],vec0[0])
                    for wing in (-1,1):
                        if rnd.uniform()<.18 and k<count-1:continue
                        a=az+wing*rnd.uniform(.44,1.17)
                        petiole=p0+vec(a)*rnd.uniform(6,13)
                        stroke(p0,petiole,1.4,.95,ink(val*.77))
                        length=(58+59*size)*(1-.23*x)*rnd.uniform(.78,1.27)
                        leaf(petiole,a,length,length*rnd.uniform(.22,.30),val*rnd.uniform(.80,1.22))
                length=(46+63*size)
                leaf(sub(.92),np.arctan2(vec0[1],vec0[0]),length,length*.255,val)
    # 各高さの枝先を余白ごとUVに収める。UV三角形の辺で葉を切断しない。
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d, map_coordinates
    art=np.asarray(im.resize((1344,1344),Image.Resampling.LANCZOS))
    ay,ax=np.where(art[:,:,3]>30)
    sy0,sy1=ay.min()-3,ay.max()+3
    cx=454+padding[0]
    radius=np.zeros(1344);np.maximum.at(radius,ay,np.abs(ax-cx))
    env=maximum_filter1d(radius,61)
    env=np.maximum(env,gaussian_filter1d(env,24))
    y,x=np.mgrid[:1024,:1024]
    # 段ごとの最大幅より少し小さい一様な縮尺で、枝葉の左右の非対称を残す。
    root_y=989+padding[1]
    sy=np.where(y<=991,sy0+(y-43)*(root_y-sy0)/(991-43),root_y+(y-991)*max(1,sy1-root_y)/15)
    max_width=np.maximum(1,(y-26)/(1009-26)*427)
    scale=np.minimum(.99,max_width/np.maximum(1,np.interp(sy,np.arange(1344),env)))
    sx=cx+(x-454)/scale
    remapped=np.stack([map_coordinates(art[:,:,c],[sy,sx],order=1,mode='constant') for c in range(4)],axis=2)
    im=Image.fromarray(remapped)
    # 樹皮は自作P15のセルを継承する。両者の間には透明な余白を取る。
    bark=Image.open(P15/f'near_{species}.png')
    box=(1794,0,2047,2048) if species=='broadleaf' else (1040,1040,2040,2040)
    im.paste(bark.crop(box).resize((100,1024),Image.Resampling.LANCZOS),(924,0))
    ar=np.array(im)
    valid=ar[:,:,3]>140
    idx=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    ar[:,:,:3][~valid]=ar[:,:,:3][tuple(idx[:,~valid])]
    return ar

if __name__=='__main__':
    ref=json.loads((WORK.parent/'p15/color.json').read_text())
    colors={}
    for i,s in enumerate(('sugi','hinoki','broadleaf')):
        target=ref[s]['csp']['hue_median_deg']
        ar=twig(s,16100+i,target); mask=np.zeros(ar.shape[:2],bool);mask[:,:910]=True
        best=None; delta=0.
        for j in range(6):
            image=shifted(ar,mask,delta)
            err=measure_top(image,mask)-target
            if best is None or abs(err)<best[0]: best=(abs(err),image)
            if abs(err)<.15:break
            delta-=err
        png=best[1]
        png.save(ASSET/f'front_{s}.png')
        for folder,alpha in ((WORK/'alpha03',.3),(ASSET/'export',.5)):
            dds=folder/f'front_{s}.dds'
            dds.write_bytes(dds_bytes(png,alpha_ref=alpha,pixel_format='DXT5'))
            unpack(dds,(folder if alpha==.3 else WORK)/f'front_{s}.npy')
        colors[s]={'csp_hue':target,**stats(np.asarray(Image.open(dds).convert('RGBA')),mask)}
        print(s,colors[s],flush=True)
    (WORK/'color.json').write_text(json.dumps(colors,indent=2)+'\n')
