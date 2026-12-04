"""R01の現地写真と、DDS読み戻しレンダーを比較用JPEGにまとめる。"""
from functools import lru_cache
from pathlib import Path
import json

from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'export/s1_roadside'
WORK=OUT/'work/r02'
KIT=ROOT/'assets/landmarks/s1_roadside_kit'
ORDER='hoarding_white hoarding_white_slit hoarding_mesh_gate block_screen block_stone_cap block_diagonal_screen chainlink_green iron_white iron_silver iron_white_rails hedge_green hedge_red gate_brick gate_gray gate_entry gate_scissor bollard_yellow bollard_red bollard_white bollard_orange sign_crossing sign_map sign_safety sign_round_back sign_green_case sign_boundary sign_40_parking sign_green_white sign_triangle_back trained_pine shed_red'.split()
BG='#19282c'
FG='#edf2f0'
MUTED='#b4c9c9'


@lru_cache(None)
def font(size,bold=False):
    paths=Path('/System/Library/Fonts').glob(f'*W{6 if bold else 3}.ttc')
    return ImageFont.truetype(str(next(p for p in paths if '角' in p.name)),size)


def label(draw,x,y,text,size=21,tone=FG,bold=False):
    draw.text((x,y),text,font=font(size,bold),fill=tone)


def load(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def crop_reference(im,rect):
    w,h=im.size
    x,y,x1,y1=(v*k for v,k in zip(rect,(w,h,w,h)))
    cx,cy=(x+x1)/2,(y+y1)/2
    cw=min(w,max(100,(x1-x)*1.22,(y1-y)*16/9*1.22))
    ch=cw*9/16
    if ch>h:
        ch=h
        cw=ch*16/9
    left=min(w-cw,max(0,cx-cw/2))
    top=min(h-ch,max(0,cy-ch/2))
    return im.crop((round(left),round(top),round(left+cw),round(top+ch)))


def main():
    refs=json.loads((WORK/'references.json').read_text())
    C=688
    H=C*9//16
    gap=16
    pad=20
    width=3*C+2*gap+2*pad
    summary=Image.new('RGB',(1600,84+((len(ORDER)+3)//4)*245+12),BG)
    sd=ImageDraw.Draw(summary)
    label(sd,23,14,'S1 道ぎわの見本　｜　仮囲いから小屋まで',36,bold=True)
    label(sd,1210,28,'R02　　番号は個別の比較画像に対応',19,tone=MUTED)
    for n,slug in enumerate(ORDER,1):
        w=WORK/slug
        a=json.loads((KIT/slug/'asset.json').read_text())
        models=json.loads((KIT/slug/'models.json').read_text())['models'][0]
        info=refs['items'][slug]
        capture=refs['photos'][a['ref']]
        picture=load(ROOT/a['ref'])
        rect=info['rect']
        focus=crop_reference(picture,rect)
        cut=ImageDraw.Draw(picture)
        x,y,x1,y1=(round(v*k) for v,k in zip(rect,picture.size*2))
        cut.rectangle((x,y,x1,y1),outline='#263236',width=6)
        cut.rectangle((x+2,y+2,x1-2,y1-2),outline='#f2cc53',width=3)
        card=Image.new('RGB',(width,2*(H+41)+92+248),BG)
        draw=ImageDraw.Draw(card)
        label(draw,pad,9,f'{n:02}　{a["label"]}',32,bold=True)
        label(draw,pad,52,'・'.join(a['ids'])+'　　'+f'{capture["station_m"]:,} m　{a["side"]}　｜　水平 100°・垂直 67.7°',20,tone=MUTED)
        right=f'KN5  {models["triangles"]:,} 三角形　　DDS  {sum(t["bytes"] for t in models["textures"].values())/1024:.1f} KiB'
        draw.text((width-pad,32),right,font=font(22),fill=FG,anchor='ra')
        date=capture['date'] or '撮影年月不詳'
        first= '現地　'+date+'　Google ストリートビュー'
        second='現地の対象部分　拡大　© Google'
        if slug=='iron_white_rails':
            first='旧250 m・振り返り　Google ストリートビュー'
            second='200 m・上り正面　R025　Google ストリートビュー'
            focus=load(ROOT/a['main_ref'])
        near=5 if slug=='trained_pine' else 4
        for k,(cap,im) in enumerate([(first,picture),(f'近く　{near} m ／ 目線 1.2 m',load(w/f'd{near:02}_h12.png')),
            ('遠く　25 m ／ 目線 1.2 m',load(w/'d25_h12.png')),(second,focus),
            (f'近く　{near} m ／ 目線 2.4 m',load(w/f'd{near:02}_h24.png')),('遠く　25 m ／ 目線 2.4 m',load(w/'d25_h24.png'))]):
            xx=pad+k%3*(C+gap); yy=85+k//3*(H+41)
            label(draw,xx,yy,cap,20)
            card.paste(ImageOps.pad(im,(C,H),color=BG,method=Image.Resampling.LANCZOS),(xx,yy+32))
        top=85+2*(H+41)+9
        for i,(key,caption) in enumerate([('front','正面'),('left','左側面'),('right','右側面'),('rear','背面・推定'),('top','真上'),('oblique','斜め')]):
            xx=pad+i*(width-2*pad)//6
            cell=(width-2*pad)//6-7
            label(draw,xx,top,caption,17,tone=MUTED)
            card.paste(load(w/(key+'.png')).resize((cell,cell*9//16),Image.Resampling.LANCZOS),(xx,top+30))
        card.save(OUT/f'r02_kit_{n:02}.jpg',quality=92,subsampling=0)
        x=(n-1)%4*400+10;y=84+(n-1)//4*245
        thumb=load(w/'oblique.png')
        summary.paste(ImageOps.pad(thumb,(380,199),color=BG,method=Image.Resampling.LANCZOS),(x,y))
        label(sd,x+3,y+205,f'{n:02}　{a["label"]}',18,bold=True)
    summary.save(OUT/'r02_kit_all.jpg',quality=92,subsampling=0)


if __name__=='__main__':
    main()
