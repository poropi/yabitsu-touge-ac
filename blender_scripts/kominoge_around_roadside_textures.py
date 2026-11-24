"""小蓑毛の路傍の手描き相当の色・凹凸。写真を使わずに決まった乱数から生成する。"""
from pathlib import Path
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

DEST = Path(__file__).resolve().parents[1] / 'assets/landmarks/kominoge_around/textures'
SIZE = 768
RNG = np.random.default_rng(4184)
Y, X = np.mgrid[:SIZE, :SIZE] / SIZE


def noise(sigma):
    a = gaussian_filter(RNG.normal(size=X.shape), sigma, mode='wrap')
    return a / a.std()


def masonry(name, natural):
    # Both UV axes tile. West's oblique courses are staggered on alternate rows.
    speck = noise(.45)
    granular = noise(2.1)
    cloud = noise(16)
    if natural:
        from scipy.spatial import cKDTree
        centers = np.array([((i + RNG.uniform(.14,.86)) / 7, (j + RNG.uniform(.14,.86)) / 6)
                            for i in range(7) for j in range(6)])
        ids = np.arange(len(centers))
        tiled = np.concatenate([centers + (i,j) for i in (-1,0,1) for j in (-1,0,1)])
        nearest = cKDTree(tiled * (4.0,3.0))
        points = np.stack((X + .007*noise(17), Y + .008*noise(19)),axis=-1)
        ds, ix = nearest.query(points * (4,3),k=2)
        d = (ds[:,:,1] - ds[:,:,0]) * .54
        cell = np.tile(ids,9)[ix[:,:,0]]
        tone = RNG.uniform(-21,15,len(centers))[cell]
        face = np.clip((d-.003)/.038,0,1)
        base = np.array((80,77,70))
        damp = np.clip(cloud*.65-.15,0,1)
    else:
        # With a 3.8 m square repeat, the rotated block face measures .42 x .30 m.
        v = 10*(Y - X) + .006*granular
        row = np.floor(v).astype(int)
        u = 6*(X+Y) + .5*(row % 2) + .005*noise(6)
        du = np.minimum(u%1,1-u%1)*.446
        dv = np.minimum(v%1,1-v%1)*.269
        d = np.minimum(du,dv)
        face = np.clip((d-.0015)/.009,0,1)
        rng = RNG.uniform(-6,6,(10,6))
        tone = rng[row%10,np.floor(u).astype(int)%6]
        base = np.array((156,145,117))
        damp = np.clip(cloud*.45,0,.7)
    shade = -30*(1-face) + tone*face + speck*5.7 + granular*3.3 + cloud*4.5
    rock = base[None,None,:] + shade[:,:,None] + damp[:,:,None]*np.array((-6,-3,-9))
    rock += np.clip(noise(3)*noise(15) - 1.65,0,1)[:,:,None]*np.array((17,17,15))
    z = .76*face + .09*granular + .06*cloud
    nx = .40*(np.roll(z,1,axis=1)-np.roll(z,-1,axis=1))
    ny = .40*(np.roll(z,-1,axis=0)-np.roll(z,1,axis=0))
    n = np.stack((nx,ny,np.ones_like(nx)),axis=-1)
    n /= np.linalg.norm(n,axis=-1)[:,:,None]
    Image.fromarray(np.clip(rock,0,255).astype('uint8')).save(DEST/f'road_{name}.png')
    Image.fromarray(((n*.5+.5)*255).astype('uint8')).save(DEST/f'road_{name}_normal.png')


def foliage(name, bamboo=False):
    rand=random.Random(2901 if bamboo else 220)
    size=512
    im=Image.new('RGBA',(size,size))
    d=ImageDraw.Draw(im)
    def branch(start,angle,length,depth):
        x,y=start
        bx=x+math.cos(angle)*length
        by=y+math.sin(angle)*length
        d.line((x,y,bx,by), fill=(93,99,53,255) if bamboo else (80,77,55,255),width=max(1,depth+1))
        if depth>0:
            for a in (-1,1):
                branch((bx,by),angle+a*rand.uniform(.21,.77),length*rand.uniform(.54,.78),depth-1)
            if depth>1:
                branch((x*.4+bx*.6,y*.4+by*.6),angle+rand.uniform(-1.0,1.0),length*.58,depth-1)
        if depth<2:
            for k in range(5 if bamboo else 11):
                t=rand.uniform(.05,1.1);x0=x+(bx-x)*t;y0=y+(by-y)*t
                a=angle+rand.choice((-1,1))*rand.uniform(.35,1.18)
                l=rand.uniform(13,26) if bamboo else rand.uniform(8,15); w=l*(.09 if bamboo else .23)
                ux,uy=math.cos(a),math.sin(a)
                v=rand.uniform(.70,1.18)
                rgb=(112,137,55) if bamboo else (84,114,52)
                col=tuple(int(c*v) for c in rgb)+(255,)
                d.polygon([(x0,y0),(x0+l*.55*ux-w*uy,y0+l*.55*uy+w*ux),
                           (x0+l*ux,y0+l*uy),(x0+l*.52*ux+w*uy,y0+l*.52*uy-w*ux)],fill=col)
    for _ in range(5):
        branch((256,425), -math.pi/2+rand.uniform(-.86,.86),rand.uniform(66,110),4)
    box=im.getbbox()
    im=im.crop(box)
    im.thumbnail((500,500),Image.Resampling.LANCZOS)
    out=Image.new('RGBA',(im.width+8,im.height+8));out.paste(im,(4,4))
    out.save(DEST/f'road_{name}.png')


def crown_spray(name, needle=False):
    # A whole branch silhouette, with a shaded mass behind the individual outer leaves.
    rng=random.Random(409 if needle else 119)
    scale=2;size=512*scale
    im=Image.new('RGBA',(size,size));d=ImageDraw.Draw(im)
    def line(points,col,width):
        d.line([tuple(int(k*scale) for k in v) for v in points],fill=col,width=max(1,int(width*scale)))
    def leaf(x,y,angle,l,w,col):
        u,v=math.cos(angle),math.sin(angle)
        pts=[(x,y),(x+l*.48*u-w*v,y+l*.48*v+w*u),(x+l*u,y+l*v),
             (x+l*.55*u+w*v,y+l*.55*v-w*u)]
        d.polygon([tuple(round(k*scale) for k in pt) for pt in pts],fill=col)
    def spray(x,y,a,l,depth):
        bend=rng.uniform(-.18,.18)
        ex=x+math.cos(a+bend)*l;ey=y+math.sin(a+bend)*l
        line([(x,y),(ex,ey)],(76,72,45,255),depth+.8)
        if depth:
            for sign in (-1,1):
                t=rng.uniform(.53,.83)
                spray(x+(ex-x)*t,y+(ey-y)*t,a+sign*rng.uniform(.38,.9),l*rng.uniform(.57,.73),depth-1)
            spray(ex,ey,a+rng.uniform(-.23,.23),l*.67,depth-1)
        if depth<2:
            for k in range(30 if needle else 14):
                t=rng.random()*1.15; lx=x+t*(ex-x);ly=y+t*(ey-y)
                ang=a+rng.choice([-1,1])*rng.uniform(.48,1.2)
                ln=rng.uniform(7,14) if needle else rng.uniform(4,12)
                val=rng.uniform(.68,1.38)*(1-.10*ly/512)
                base=(70,97,47) if needle else (75,114,46)
                col=tuple(min(255,max(0,int(c*val))) for c in base)+(255,)
                leaf(lx,ly,ang,ln,ln*(.059 if needle else .225),col)
    for a in (-2.59,-2.09,-1.65,-1.16,-.56):
        spray(250+rng.uniform(-11,11),446+rng.uniform(-7,7),a,rng.uniform(78,110),4)
    im=im.crop(im.getbbox());im.thumbnail((730,730),Image.Resampling.LANCZOS)
    out=Image.new('RGBA',(im.width+8,im.height+8));out.paste(im,(4,4))
    out.save(DEST/f'road_{name}.png')


if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    # Small leaf pairs over a shaded mottled crown. Swatches repeat at their edges.
    rand=random.Random(6225)
    speck=noise(.6); mid=noise(4.2); shade=noise(19)*.25
    for name,base in [('clip',(65,87,35)),('copper',(123,76,38))]:
        tone=np.clip(speck*.036 + mid*.08+shade*.3,-.36,.36)
        arr=(np.array(base)[None,None,:]*(1+tone[:,:,None])).clip(0,255).astype('uint8')
        im=Image.fromarray(arr); draw=ImageDraw.Draw(im)
        for _ in range(28500):
            x,y=rand.randrange(SIZE),rand.randrange(SIZE)
            col=tuple(int(np.clip(c*(rand.uniform(.66,1.6)),0,255)) for c in arr[y,x])
            a=rand.uniform(-3.14,3.14); n=rand.uniform(1.1,3.5)
            dx,dy=math.cos(a)*n,math.sin(a)*n
            draw.line((x-dx,y-dy,x+dx,y+dy),fill=col,width=rand.randint(1,2))
        # Overlapping pockets of little paired leaves, their light sides face upward.
        for _ in range(4400):
            ox,oy=rand.randrange(SIZE),rand.randrange(SIZE)
            stretch=rand.uniform(7,22);angle=rand.random()*6.28
            side=rand.uniform(.69,1.40)
            for j in range(7):
                u=(j-3)*.22
                xx=ox+math.cos(angle)*u*stretch+rand.uniform(-6,6)
                yy=oy+math.sin(angle)*u*stretch+rand.uniform(-5,5)
                a=angle+math.copysign(rand.uniform(.34,1.16),j%2-.5)
                l=rand.uniform(4,12);dx,dy=math.cos(a)*l,math.sin(a)*l
                tone=side*rand.uniform(.62,1.35)
                color=tuple(min(255,int(c*tone)) for c in base)
                draw.polygon([(xx,yy),(xx+dx*.45-dy*.24,yy+dy*.45+dx*.24),(xx+dx,yy+dy),(xx+dx*.50+dy*.24,yy+dy*.50-dx*.24)],fill=color)
                if j%3==0:draw.line((xx+dx*.2,yy+dy*.2,xx+dx*.77,yy+dy*.77),fill=tuple(min(255,int(c*1.17)) for c in color))

        im.save(DEST/f'road_{name}.png')
    masonry('west_blocks',False)
    masonry('east_stones',True)
    foliage('broadleaf')
    foliage('bamboo',True)
    crown_spray('crown')
    crown_spray('needles',True)
    leaf=np.asarray(Image.open(DEST/'road_crown.png')).copy()
    green=leaf[:,:,1].astype(float)
    leaf[:,:,0]=np.minimum(255,green*1.32)
    leaf[:,:,1]=green*.76
    leaf[:,:,2]=green*.35
    Image.fromarray(leaf).save(DEST/'road_crown_red.png')
