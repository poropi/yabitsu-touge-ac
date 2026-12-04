"""比較用の元メッシュを読み、同じカメラと光で2距離の前後を並べる。"""
import sys
import subprocess
import unicodedata
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from p02_model import sample, SRC, ROOT, NAMES

OUT=ROOT/'export/plants_std/compare'
FONT={unicodedata.normalize('NFC',p.name):str(p) for p in Path('/System/Library/Fonts').glob('*.ttc')}
def font(size,w=5):
    return ImageFont.truetype(FONT[f'ヒラギノ角ゴシック W{w}.ttc'],size)

def draw_sheet(key,out):
    count=len(list(out.glob('*_near_after.png')))
    w,h=960,620;gap=12
    groups={'t02':['東の石積み沿い','鳥居前のツツジ類','東の林床'],'a03':['014　住宅前','041　庭先','075　鳥居手前','079　石垣上','041　支給切り出しの区間'],'m17':['生け垣と広葉樹','広葉樹 2 本のみ'],'m12':['橋','南の林','H08 の庭'],'m13':['南の林縁','橋のつる','北の下草','中央の分岐'],'m16':['西の生け垣','北の林床'],'m18':['南の庭木','北の竹林']}
    # 複数地点の見開きでは、同じ地点が前後の同じ位置に来る。
    # 橋を主図にするM12は、南・庭の2景をその下に並べる。
    if count==1: cells=[(0,0,w,h)]
    elif count==2: cells=[(j*(w+gap),0,w,h) for j in range(2)]
    elif key=='a03' and count==5:
        cells=[(j%2*486,h+44+j//2*344,474,306) for j in range(4)]+[(0,0,w,h)]
    elif count==3 and key=='m12': cells=[(0,0,w,h),(0,h+44,474,306),(486,h+44,474,306)]
    else: cells=[(j%2*(w+gap),j//2*(h+44),w,h) for j in range(count)]
    panel=max(x+cw for x,y,cw,ch in cells)
    band=max(y+ch+36 for x,y,cw,ch in cells)
    img=Image.new('RGB',(2*panel+68,2*band+170),'#f5f6f1')
    dr=ImageDraw.Draw(img);ink='#233329'
    dr.text((24,14),f'{key.upper().replace("M0","M")}　{NAMES[key]}',font=font(34,6),fill=ink)
    dr.text((img.width-24,24),('県道70号' if key=='a03' else '小蓑毛' if key.startswith('t') else '蓑毛')+'　視点高 1.2 m',anchor='ra',font=font(22),fill=ink)
    for c,(side,title) in enumerate([('before','前'),('after','後')]):
        left=24+c*(panel+20)
        dr.text((left,64),title,font=font(27,6),fill=ink)
        for row,(tag,d) in enumerate([('near',9),('far',25)]):
            for g,(xx,yy,cw,ch) in enumerate(cells):
                x=left+xx;y=106+row*(band+22)+yy
                desc=groups[key][g]+'　' if count>1 else ''
                dr.text((x,y),desc+('近景' if row==0 else '遠景')+f'　{d} m',font=font(20),fill=ink)
                photo=Image.open(out/f'{g}_{tag}_{side}.png').convert('RGB')
                img.paste(photo.resize((cw,ch),Image.Resampling.LANCZOS),(x,y+32))
    img.save(OUT/(key+'_compare.jpg'),quality=94,subsampling=0)

def overview(render_root):
    names={'m01':'バス停の雑木林（承認済み）', **NAMES}
    names.update(m12='橋の広葉樹',m13='南の林縁のつると下草',m16='北の林床',m18='北岸の竹')
    width,height=530,342
    column=2*width+12
    row=height+62
    img=Image.new('RGB',(column*2+96,128+5*row),'#f5f6f1')
    dr=ImageDraw.Draw(img)
    dr.text((26,16),'蓑毛の草木　10種類の近景比較',font=font(38,6),fill='#233329')
    dr.text((img.width-28,28),'距離 9 m　視点高 1.2 m',anchor='ra',font=font(23),fill='#233329')
    for col in range(2):
        x=26+col*(column+40)
        for j,label in enumerate(('前','後')):
            dr.text((x+j*(width+12),81),label,font=font(24,6),fill='#233329')
    for i,(key,title) in enumerate(names.items()):
        x=26+(i%2)*(column+40)
        y=122+(i//2)*row
        dr.text((x,y),f'M{int(key[1:])}　{title}',font=font(23,6),fill='#233329')
        for side,tag in enumerate(('before','after')):
            if key=='m01':
                with Image.open(OUT/'m01_compare.jpg') as sheet:
                    left=32+side*1256
                    photo=sheet.crop((left,163,left+1240,963))
            else:
                group=1 if key in ('m16','m18') else 0
                with Image.open(render_root/key/f'{group}_near_{tag}.png') as src:
                    photo=src.convert('RGB')
            img.paste(photo.resize((width,height),Image.Resampling.LANCZOS),(x+side*(width+12),y+40))
    img.save(OUT/'minoge_big_all.jpg',quality=95,subsampling=0)

if __name__=='__main__':
    key=sys.argv[1];render_root=Path(sys.argv[2]).resolve()
    if key=='all':
        overview(render_root)
        sys.exit(0)
    out=render_root/key;out.mkdir(parents=True,exist_ok=True)
    parts=sample(key);arrays={}
    for i,(v,f,_,_) in enumerate(parts):arrays.update({f'v{i}':v,f'f{i}':f})
    np.savez_compressed(out/'before.npz',**arrays,paths=[str(p[2]) for p in parts],alpha=[p[3] for p in parts])
    subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','--python',str(SRC/'p02_scene.py'),'--',key,str(out)],check=True)
    draw_sheet(key,out)
