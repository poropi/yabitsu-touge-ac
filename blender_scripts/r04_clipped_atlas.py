"""CC0 original clipped plant atlases. UV origin is at lower left.

Upper half: four alpha-tested sprigs side by side, stems at the lower edge.
Lower left: opaque shaded inner foliage. Lower right: opaque bark.
Photographs are used only to measure aggregate colours, never as texture pixels.
"""
import argparse
from pathlib import Path
import sys
import math
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yabitsu.kn5 import dds_bytes
from r02_materials import decode_levels

WORK = ROOT / 'export/s1_roadside/work'
KIT = ROOT / 'assets/landmarks/s1_roadside_kit'
# Source JPEG, sun and shade crop bounds, upper-left coordinates (right/bottom exclusive).
SAMPLES = {
    'trained_pine_0800': (800, (596,209,698,243), (580,261,693,272)),
    'trained_pine_1500': (1500, (889,97,940,112), (862,151,945,178)),
    'trained_pine_2000': (2000, (203,192,265,211), (150,261,186,274)),
    'hedge_green_v2': (300, (313,382,442,396), (305,432,435,448)),
    'hedge_red_v2': (3000, (89,160,137,189), (68,239,112,251)),
    'round_shrub_v2': (800, (436,308,500,353), (580,261,693,272)),
}
BARK = np.array([62.,52.,42.])


def rgb(value):
    return tuple(np.clip(value, 0, 255).astype('uint8')) + (255,)


def blade(draw, base, axis, width, colour, needle):
    normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    tip = base + axis
    mid = base + axis*.51 + normal*width*.2
    for side, light in ((1,1.10),(-1,.90)):
        edge = normal * width * side
        shapes = [base, base+axis*.28+edge*.76, base+axis*.54+edge,
                  base+axis*.77+edge*.65, tip, mid]
        draw.polygon([tuple(p) for p in shapes], fill=rgb(colour*light))
    if not needle and width > 4:
        draw.line([tuple(base), tuple(mid), tuple(base+axis*.82)], fill=rgb(colour*1.13), width=1)


def shoot(rng, sun, shade, kind):
    # Square working space describes a roughly square real card. The atlas cell
    # is twice as tall; a linear resampling when painting the cell compensates.
    im = Image.new('RGBA',(512,512))
    draw = ImageDraw.Draw(im)
    pine = kind == 'needle'
    tilt = rng.uniform(-55,55)
    def trunk(t):
        return np.array([252+tilt*t+14*math.sin(t*4.6), 476-390*t])
    forks = []
    for sign in (-1,1):
        for step in range(6):
            t = (step+rng.uniform(.05,.75))/7
            p = trunk(t)
            extent = (90+95*math.sin(t*math.pi))*(1-.35*t)*rng.uniform(.72,1.12)
            axis = np.array([sign*extent, -extent*rng.uniform(.32,.92)])
            forks.append((p,axis, rng.uniform(.25,.86)))
    forks.append((trunk(.78), np.array([tilt*.27,-91]), .86))
    draw.line([tuple(trunk(t)) for t in np.linspace(0,1,14)], fill=rgb(BARK), width=6)
    for root, axis, exposure in sorted(forks,key=lambda f:f[2]):
        branch = root + axis
        draw.line([tuple(root),tuple(branch)],fill=rgb(BARK*(.7+exposure*.32)),width=3)
        angle = math.atan2(axis[1],axis[0])
        for i in range(8 if pine else 6):
            frac=(i+rng.uniform(.1,.8))/8 if pine else (i+rng.uniform(.05,.8))/6
            p=root+axis*frac
            side=1 if i%2 else -1
            heading=angle+side*rng.uniform(.45,1.5)
            twig=p+np.array([math.cos(heading),math.sin(heading)])*rng.uniform(12,26)
            draw.line([tuple(p),tuple(twig)],fill=rgb(BARK*.87),width=2)
            for k in range(rng.integers(12,21) if pine else rng.integers(4,8)):
                spread=1.55 if pine else 1.05
                a=heading+rng.uniform(-spread,spread)
                start=p+(twig-p)*rng.uniform(.25,1.)
                length=rng.uniform(23,51) if pine else rng.uniform(32,54)
                width=length*rng.uniform(.030,.056) if pine else length*rng.uniform(.16,.28)
                weight=np.clip(exposure+rng.uniform(-.36,.33),0,1.12)
                lit=sun
                if kind=='red' and rng.random()<.45:
                    lit=invert_light(np.array([72.,77.,35.]))
                colour=(shade*(1-weight)+lit*weight)*rng.uniform(.86,1.12)
                blade(draw,start,np.array([math.cos(a),math.sin(a)])*length,width,colour,pine)
    return im


def sprig(rng,sun,shade,kind):
    # Three staggered layers of lateral shoots broaden the fan and let the
    # back twigs show between the brighter leaves at the front.
    im=Image.new('RGBA',(640,640))
    arrangements=[(-39,365,(-59,49)),(34,372,(45,69)),
                  (-22,416,(-12,-45)),(20,406,(40,-39)),
                  (rng.uniform(-11,11),452,(0,24))]
    for i,(angle,size,(dx,dy)) in enumerate(arrangements):
        layer=shoot(rng,sun*(.87+.035*i),shade,kind)
        layer=layer.resize((size,size),Image.Resampling.LANCZOS)
        layer=layer.rotate(angle+rng.uniform(-10,10),Image.Resampling.BICUBIC,expand=True)
        im.alpha_composite(layer,((640-layer.width)//2+dx,(640-layer.height)//2+dy))
    content=im.crop(im.getchannel('A').point(lambda a: 255 if a>80 else 0).getbbox())
    im=Image.new('RGBA',(512,512))
    im.paste(content.resize((488,488),Image.Resampling.LANCZOS),(12,12))
    return im.resize((256,512),Image.Resampling.LANCZOS)


def invert_light(pixel):
    s=np.asarray(pixel,dtype=float)/255
    linear=np.where(s<.04045,s/12.92,((s+.055)/1.055)**2.4)/.58
    return 255*np.where(linear<.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)


def inner_tiles(rng, sun, shade):
    y,x=np.mgrid[:512,:512]
    broad=np.asarray(Image.fromarray(rng.normal(size=(23,23)).astype('f')).resize((512,512),Image.Resampling.BICUBIC))
    fine=rng.normal(size=x.shape)
    # Dark, irregular recesses behind the shoots.
    level=np.clip(.17+.075*broad+.045*fine,0,.42)
    core=Image.fromarray(np.uint8(shade+(sun-shade)*level[:,:,None])).convert('RGBA')
    draw=ImageDraw.Draw(core)
    for _ in range(4100):
        p=rng.uniform(-6,516,2)
        a=rng.uniform(0,math.tau)
        v=np.array([math.cos(a),math.sin(a)])*rng.uniform(4,13)
        f=rng.uniform(.03,.43)
        blade(draw,p,v,rng.uniform(.8,2.9),shade*(1-f)+sun*f,True)
    # Broken, roughly vertical ridges of varying widths with transverse flakes.
    bark=Image.fromarray(np.uint8(np.clip(BARK+(3*fine+4*broad)[:,:,None],0,255))).convert('RGBA')
    draw=ImageDraw.Draw(bark)
    for _ in range(4700):
        px,py=rng.uniform(-15,515,2)
        length=rng.uniform(4,43)
        width=rng.uniform(.7,3.5)
        shift=rng.uniform(-5,5)
        draw.polygon([(px,py),(px+width,py+length*.32),(px+shift,py+length),
                      (px-width,py+length*.54)],fill=rgb(BARK*rng.uniform(.56,1.32)))
    return core,bark


def build(slug):
    road, bright, dark = SAMPLES[slug]
    photo=f'sv_{road:04}.jpg'
    refpath=WORK/'r04_ref'/photo
    if road==300:
        refpath=ROOT/'.playwright-mcp/s1sv/sv_0300.png'
    with Image.open(refpath) as ref:
        sun,shade=[np.median(np.asarray(ref.crop(rect)),axis=(0,1)) for rect in (bright,dark)]
        if slug=='hedge_green_v2':
            # Both regions contain visible shade between tiny leaves. Select the
            # lit tips in the upper sample and the shaded foliage at the foot.
            sun=np.percentile(np.asarray(ref.crop(bright))[:,:,:3],82,axis=(0,1))
            shade=np.percentile(np.asarray(ref.crop(dark))[:,:,:3],28,axis=(0,1))
        if slug=='hedge_red_v2':
            leaves=np.asarray(ref.crop(bright)).reshape(-1,3)
            sun=np.median(leaves[leaves[:,0]>1.5*leaves[:,1]],axis=0)
    albedo_sun=invert_light(sun)
    albedo_shade=invert_light(shade)
    seed=int.from_bytes(hashlib.sha256(slug.encode()).digest()[:4],'little')
    rng=np.random.default_rng(seed)
    im=Image.new('RGBA',(1024,1024))
    for i in range(4):
        kind='broad'
        if slug=='trained_pine_1500':
            kind='needle'
        if slug=='hedge_red_v2' and i>=2:
            kind='red'
        lit=albedo_sun
        if slug in ('trained_pine_0800','trained_pine_2000') and i==2:
            lit=albedo_shade*.70+albedo_sun*.30
        if slug=='trained_pine_0800' and i==3:
            lit=invert_light([64.5,80.,43.])
        if slug=='hedge_red_v2' and i<2:
            lit=invert_light([72.,77.,35.])
        im.paste(sprig(rng,lit,albedo_shade,kind),(256*i,0))
    for i,tile in enumerate(inner_tiles(rng,albedo_sun,albedo_shade)):
        im.paste(tile,(512*i,512))
    pixels=np.array(im)
    empty=pixels[:,:,3]<8
    # Bleed only across the sprigs, never across to the bark below them.
    nearest=distance_transform_edt(empty[:512],return_distances=False,return_indices=True)
    pixels[:512,:,:3][empty[:512]]=pixels[nearest[0],nearest[1],:3][empty[:512]]
    im=Image.fromarray(pixels)
    folder=KIT/slug
    folder.mkdir(exist_ok=True)
    base=folder/f'r04_{slug}_atlas'
    im.save(base.with_suffix('.png'))
    path=base.with_suffix('.dds')
    path.write_bytes(dds_bytes(im,alpha_ref=.30,grid=4,pixel_format='DXT5'))
    data=path.read_bytes()
    assert data[84:88]==b'DXT5'
    levels=list(decode_levels(data))
    assert [level.size for level in levels]==[(1024>>i,1024>>i) for i in range(11)]
    assert np.asarray(levels[0])[512:,:,3].min()==255
    cover=[]
    for i in range(4):
        alpha=np.asarray(levels[0])[0:512,i*256:(i+1)*256,3]
        assert alpha.max()==255 and max(alpha[0].max(),alpha[-1].max(),alpha[:,0].max(),alpha[:,-1].max())==0
        cover.append(round(float((alpha>76).mean()),3))
    return dict(slug=slug,reference=str(refpath.relative_to(ROOT)),sun_crop=bright,shade_crop=dark,sun_rgb=sun.tolist(),
                sun_selection=('R > 1.5 G' if slug=='hedge_red_v2' else '82nd percentile' if slug=='hedge_green_v2' else 'median'),
                shade_selection=('28th percentile' if slug=='hedge_green_v2' else 'median'),
                shade_rgb=shade.tolist(),light_linear=.58,dds_bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                readback_mips=[level.width for level in levels],sprig_coverage=cover)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slugs',nargs='*',metavar='SLUG')
    args=parser.parse_args()
    unknown=set(args.slugs)-SAMPLES.keys()
    if unknown:
        parser.error('unknown plant: '+', '.join(sorted(unknown)))
    path=WORK/'r04_texture_readback.json'
    existing={r['slug']:r for r in json.loads(path.read_text())} if path.exists() else {}
    for slug in args.slugs or SAMPLES:
        existing[slug]=build(slug)
    path.write_text(json.dumps([existing[k] for k in SAMPLES if k in existing],ensure_ascii=False,indent=2)+'\n')
