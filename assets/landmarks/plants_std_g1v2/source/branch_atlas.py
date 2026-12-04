"""Seeded botanical branch and bark atlas builder (Python, Pillow, NumPy, SciPy)."""
from pathlib import Path
import math
import random
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates

OUT = Path(__file__).resolve().parents[1]
SPECIES = ("sugi", "hinoki", "broadleaf")
PAL = {"sugi": (36, 61, 37), "hinoki": (41, 64, 37), "broadleaf": (46, 67, 37)}


def move(p, a, length):
    return (p[0] + math.sin(a) * length, p[1] - math.cos(a) * length)


def color(base, light):
    return tuple(max(0, min(255, round(c * light))) for c in base)


def branch(kind, seed, triangle, *, target=None, canvas=None):
    r = random.Random(seed)
    primitives = []
    green = PAL[kind]

    def stroke(p, angle, length, width, tint, bend=0):
        middle = move(p, angle, length * .52)
        end = move(middle, angle + bend, length * .48)
        points = [move(p, angle-1.57, width/2), move(middle, angle-1.57, width*.34),
                  end, move(middle, angle+1.57, width*.32), move(p, angle+1.57, width/2)]
        primitives.append((points, tint))
        return end

    def leaf(p, angle, light):
        # Give each terminal shoot its own RNG. Consume the same 19 random
        # draws as the original leaf so the parent branching remains identical.
        span = r.uniform(48,84)
        twig = random.Random(r.random())
        for _ in range(17):
            r.random()
        curvature = twig.uniform(-.34,.34)
        count = twig.choice((5,6,7))
        side = twig.choice((-1,1))
        for n in range(count):
            t = n/(count-1)
            heading = angle+curvature*t
            p = stroke(p,heading,span*twig.uniform(.10,.15),2.2-t,
                       color((69,68,42),light))
            side *= -1
            lateral = heading+side*twig.uniform(.52,1.18)*(1-.27*t)
            petiole = stroke(p,lateral,twig.uniform(2.5,5.5),1.5,
                             color((76,76,45),light))
            length = span*twig.uniform(.36,.55)*(1-.12*t)
            width = length*twig.uniform(.18,.29)
            shade = light*twig.uniform(.79,1.22)
            mid = move(petiole,lateral,length*.48)
            end = move(mid,lateral+twig.uniform(-.28,.28),length*.52)
            for face in (-1,1):
                edge = [petiole]
                for u in (.16,.32,.48,.64,.80,.92):
                    q = move(petiole,lateral,length*u)
                    offset = math.sin(math.pi*u)**.84*width*twig.uniform(.94,1.06)
                    edge.append(move(q,lateral+face*1.57,offset))
                primitives.append(([*edge,end,mid],color(green,shade*(.91 if face==1 else 1.10))))
            stroke(petiole,lateral,length*.74,1.05,color(green,shade*1.28))

    def spray(p, a, length, light):
        segments = max(5,round(length/5))
        drift = r.uniform(-.36,.36)
        for j in range(segments):
            t = j/segments
            angle = a + drift*t + .07*math.sin(5*t)
            here = p
            p = stroke(p,angle,length/segments,4*(1-t)+2,color(green,light*.85))
            for side in [-1,1]:
                lateral = angle+side*r.uniform(.48,1.02)
                extent = (1-.53*t)*r.uniform(15,27)
                if kind == "hinoki":
                    # Flattened, overlapping scale-leaf sprays have blunter ends.
                    stroke(here,lateral,extent,7.6,color(green,light*r.uniform(.87,1.17)),side*.18)
                    stroke(move(here,lateral,extent*.45),lateral+side*.35,extent*.53,4.1,color(green,light*1.16))
                else:
                    stroke(here,lateral,extent,5.0,color(green,light*r.uniform(.8,1.24)),side*.12)

    def axis(start, angle, length, thick, order, light):
        p = start
        steps = (10,8,7)[order]
        turn = r.uniform(-.55,.55)
        if order == 0:
            turn += .18
        # Side shoots emerge at unequal internodes and have unequal extension.
        sides = [-1,1]*steps
        if r.random()<.5:
            sides.reverse()
        for j in range(steps):
            t=(j+.5)/steps
            a = angle+turn*t+r.uniform(-.12,.12)
            dist=length/steps*r.uniform(.8,1.18)
            q=move(p,a,dist)
            width=thick*(1-.80*t)
            stroke(p,a,dist*1.12,width,color((65,52,37),light*(.9+.16*t)))
            stroke(move(p,a-1.57,width*.23),a,dist,width*.20,color((96,78,55),light))
            side=sides[j]
            if order == 0 and j in (0, 2, 5):
                # Low, reclined forks carry foliage into the adjoining space
                # below older sunward growth, including near the branch base.
                fork = a-side*r.uniform(.90,1.33)
                axis(q,fork,length*r.uniform(.37,.56)*(1-.4*t),thick*.39,1,light*r.uniform(.79,.99))
            if order < 2 and (order or j>0):
                la=a+side*r.uniform(.53,1.23)
                frac=(.73 if order==0 else .54)*(1-.49*t)*r.uniform(.74,1.28)
                if triangle and order == 0:
                    frac *= 1.17*(1-.63*t)
                axis(q,la,length*frac,thick*.48,order+1,light*r.uniform(.83,1.14))
            if order==1 and j in (1,3,5):
                inner=a-side*r.uniform(.65,1.16)
                base=stroke(q,inner,r.uniform(20,39),3.8,color((67,57,39),light))
                if kind=="broadleaf":
                    leaf(base,inner-.42,light*r.uniform(.8,1.13))
                    leaf(base,inner+.48,light*r.uniform(.78,1.09))
                else:
                    spray(base,inner-.33,r.uniform(35,65),light*.90)
                    spray(base,inner+.47,r.uniform(30,73),light*1.03)
            if kind=="sugi" and not triangle and order==2 and j%3==1:
                state=r.getstate()
                spray(q,a-side*r.uniform(.5,.92),r.uniform(33,63),light*r.uniform(.83,1.08))
                r.setstate(state)
            if order==2 or order==1:
                la=a+side*r.uniform(.43,1.15)
                if kind=="broadleaf":
                    stalk=stroke(q,la,r.uniform(6,15),2.6,color((71,71,40),light))
                    leaf(stalk,la,light*r.uniform(.72,1.32))
                else:
                    spray(q,la,r.uniform(25,85)*(1.15-.32*t),light*r.uniform(.77,1.22))
            p=q
        if order>=1 and kind!="broadleaf":
            spray(p,a,r.uniform(33,68),light)
        elif order>=1:
            leaf(p,a,light)

    axis((0,0),r.uniform(-.24,.24),690,19,0,1.0)
    coords=np.array([p for poly,_ in primitives for p in poly])
    sx=min(486/max(abs(coords[:,0])),1.6)
    sy=(837 if triangle else 960)/-coords[:,1].min()
    if not triangle:
        def frame(slope):
            return 486/max(abs(coords[:,0]-slope*coords[:,1]))
        shear=max(np.linspace(-.55,.55,81),key=frame)
        sx=min(frame(shear),(1.04 if kind=="broadleaf" else 1.18)*sx)
    if triangle:
        # Fit the whole branch in the tapered UV polygon by a single affine
        # transform so individual leaves retain their edges and spacing.
        room = (994+sy*coords[:,1]-4)*.495-10
        def fit(slope):
            aligned = np.abs(coords[:,0] - slope*coords[:,1])
            return min(sx, np.min(room/np.maximum(aligned,.001)))
        shear = max(np.linspace(-1.2,1.2,121),key=fit)
        sx = fit(shear)
        # Lower branches span more of the triangular card. Each band uses the
        # greatest horizontal scale its upper and lower neighbour both allow.
        ypix=994+sy*coords[:,1]
        aligned=np.abs(coords[:,0]-shear*coords[:,1])
        levels=np.linspace(0,1024,17 if target else 9)
        scale=[]
        for level in levels:
            in_band=(abs(ypix-level)<=levels[1]) & (aligned>.001)
            allowed=np.min(room[in_band]/aligned[in_band]) if np.any(in_band) else sx
            scale.append(min(allowed,(2.9 if target else 2.2)*sx))
    bottom_scale = min(sy, 14/max(1,coords[:,1].max()))

    def pixel(x, y):
        py = 994+y*(bottom_scale if y>0 else sy)
        px = (x-shear*y)*sx
        if triangle:
            # Align the distal shoot to the triangle apex.
            px = (x-shear*y)*float(np.interp(py,levels,scale))
        px += 512
        if target:
            # Barycentric coordinates of the local isosceles triangle, ordered
            # base left, base right, apex. Map to atlas before any rasterization.
            tip = (1018-py)/1014
            right = (px-4-508*tip)/1016
            left = 1-tip-right
            px = left*target[0][0]+right*target[1][0]+tip*target[2][0]
            py = left*target[0][1]+right*target[1][1]+tip*target[2][1]
        return (round(2*px),round(2*py))

    # Render at 2x for subpixel coverage. The bottom end of the twig is the UV anchor.
    im=canvas if canvas is not None else Image.new("RGBA",(2048,2048))
    d=ImageDraw.Draw(im)
    for poly,tint in primitives:
        d.polygon([pixel(x,y) for x,y in poly],fill=(*tint,255))
    if canvas is None:
        return bleed(im.resize((1024,1024),Image.Resampling.LANCZOS))


def bleed(im):
    rgba=np.array(im)
    # Preserve foliage RGB around cutouts for block compression and mip filtering.
    valid=rgba[:,:,3]>150
    index=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    rgb=rgba[:,:,:3]
    rgb[~valid]=rgb[tuple(index[:,~valid])]
    return Image.fromarray(rgba)


def bark(kind, seed):
    g=np.random.default_rng(seed)
    y,x=np.mgrid[:1024,:1024]
    def field(rows,cols):
        grid=g.normal(size=(rows,cols))
        return map_coordinates(grid,[y*rows/1024,x*cols/1024],order=3,mode="grid-wrap")
    warp=field(4,12)*9+field(9,23)*3
    density={"sugi":58,"hinoki":39,"broadleaf":66}[kind]
    phase=2*np.pi*(x+warp)*density/1024+field(4,40)
    ridge=(.5+.5*np.cos(phase))**5
    grain=field(40,310)*3+g.normal(0,2,(1024,1024))+field(10,66)*4
    val=grain-13*ridge+4*np.sin(phase)+field(8,20)*4
    if kind=="broadleaf":
        val+=field(30,70)*5+field(65,45)*3
    base={"sugi":(65,49,39),"hinoki":(73,57,43),"broadleaf":(67,63,52)}[kind]
    return Image.fromarray(np.uint8(np.clip(np.array(base)+val[:,:,None],0,255))).convert("RGBA")


def broadleaf_native():
    targets = (
        ((8,8),(1783,8),(8,2039)),
        ((1783,2039),(8,2039),(1783,8)),
    )
    canvas=Image.new("RGBA",(4096,4096))
    for seed,target in zip((2871,3013),targets):
        branch("broadleaf",seed,True,target=target,canvas=canvas)
    atlas=bleed(canvas.resize((2048,2048),Image.Resampling.LANCZOS))
    # The ridges are generated periodically. Repeat the native-height bark
    # vertically so its fine grain remains sharp throughout this narrow strip.
    strip=bark("broadleaf",422).crop((0,0,256,1024))
    for y in (0,1024):
        atlas.paste(strip,(1792,y))
    return atlas


if __name__=="__main__":
    sys.path.insert(0, str(OUT.parents[2]))
    from yabitsu.kn5 import dds_bytes

    (OUT / "export").mkdir(exist_ok=True)
    seeds = {"sugi": (1854,1908,1979), "hinoki": (2354,2425,2496), "broadleaf": (2871,2942,3013)}
    for i,kind in enumerate(SPECIES):
        if kind=="broadleaf":
            atlas=broadleaf_native()
        else:
            atlas=Image.new("RGBA",(2048,2048))
            for j,offset in enumerate(((0,0),(1024,0),(0,1024))):
                atlas.paste(branch(kind,seeds[kind][j],triangle=(j==2)),offset)
            atlas.paste(bark(kind,420+i),(1024,1024))
        atlas.save(OUT/f"near_{kind}.png")
        (OUT / "export" / f"near_{kind}.dds").write_bytes(dds_bytes(atlas, alpha_ref=.3, pixel_format="DXT5"))
