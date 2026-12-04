"""P04 比較。水平カメラとレンズシフトで、広角で見上げたときの幹の倒れ込みを避ける。"""
import os,sys,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from p02_model import SRC,sample
from p02_compare import OUT,font
from p04_model import NAMES

def light_sheet(out, fork_detail=False):
    names=('スギ A','スギ B','ヒノキ A','ヒノキ B','広葉樹 A','広葉樹 B')
    width=278;gap=8;panel=(width+gap)*6-gap
    im=Image.new('RGB',(panel*2+66,1476),'#f5f6f1');d=ImageDraw.Draw(im);ink='#24372c'
    d.text((20,10),'G1　県道70号の近景樹木',font=font(35,6),fill=ink)
    d.text((im.width-24,19),'視点高 1.2 m　　スギ・ヒノキ 各244面　　広葉樹 各240面',anchor='ra',font=font(23),fill=ink)
    for side,tag in enumerate(('before','after')):
        left=20+side*(panel+26)
        d.text((left,64),('前','後')[side]+'　近景 9 m',font=font(26,6),fill=ink)
        for j,title in enumerate(names):
            x=left+j*(width+gap)
            d.text((x,109),title,font=font(22,6),fill=ink)
            photo=Image.open(out/f'{j}_near_{tag}.png')
            box=(345,2,657,618) if j>=4 else (324,2,636,618)
            if fork_detail and j>=4:
                # 同倍率で左右の枝先を含む。前後には同じ切り取り枠を適用する。
                left_px=(329,373)[j-4]
                box=(left_px,0,left_px+330,620)
                view=ImageOps.contain(photo.crop(box),(width,549),Image.Resampling.LANCZOS)
                im.paste(view,(x,145+(549-view.height)//2))
            else:
                im.paste(photo.crop(box).resize((width,549),Image.Resampling.LANCZOS),(x,145))
            # 同じ9 mの画素から、幹中段の枝先を左右共通の範囲で拡大する。
            detail=(390,228,600,392) if fork_detail and j>=4 else (411,127,579,258)
            im.paste(photo.crop(detail).resize((width,217),Image.Resampling.LANCZOS),(x,737))
            far=Image.open(out/f'{j}_far_{tag}.png')
            im.paste(far.crop((294,40,666,600)).resize((width,418),Image.Resampling.LANCZOS),(x,1038))
        d.text((left,698),'近景の枝　広葉樹は幹の分岐を拡大' if fork_detail else '近景の枝先　同じ範囲を拡大',font=font(21),fill=ink)
        d.text((left,986),('前','後')[side]+'　遠景 25 m',font=font(26,6),fill=ink)
    im.save(OUT/'g1_compare.jpg',quality=95,subsampling=0)

def sheet(key,out):
    if key=='g1':return light_sheet(out)
    cells=sorted(out.glob('*_near_after.png')); n=len(cells)
    w,h=960,620
    cw,ch=(640,413) if n>1 else (w,h)
    cols=3 if n==6 else n
    rows=(n+cols-1)//cols
    panel=cols*(cw+8);band=rows*(ch+34)
    views=[('near','近景 9 m'),('far','遠景 25 m')]
    if key=='t05' and (out/'0_elevation_after.png').is_file():
        views.append(('elevation','樹形の確認　林を真横から平行投影'))
    im=Image.new('RGB',(2*panel+54,len(views)*(band+15)+102),'#f5f6f1');d=ImageDraw.Draw(im)
    title=NAMES.get(key,'近景用のスギ・ヒノキ・広葉樹')
    site='県道70号' if key=='g1' else '宮ヶ瀬北原' if key.startswith('k') else '小蓑毛' if key.startswith('t') else '蓑毛'
    d.text((18,7),key.upper()+'　'+title,font=font(32,6),fill='#24372c')
    d.text((im.width-20,16),site+'　視点高 1.2 m',font=font(22),anchor='ra',fill='#24372c')
    for side,tag in enumerate(('before','after')):
        x0=18+side*(panel+14);d.text((x0,52),('前','後')[side],font=font(25,6),fill='#24372c')
        for r,(dist,label) in enumerate(views):
            for j in range(n):
                x=x0+(j%cols)*(cw+8);y=92+r*(band+15)+(j//cols)*(ch+34)
                sub=('スギ A','スギ B','ヒノキ A','ヒノキ B','広葉樹 A','広葉樹 B')[j] if key=='g1' else ('門','倉庫前')[j] if key=='m14' else ''
                d.text((x,y),label+'　'+sub,font=font(21),fill='#24372c')
                photo=Image.open(out/f'{j}_{dist}_{tag}.png')
                im.paste(photo.resize((cw,ch),Image.Resampling.LANCZOS),(x,y+31))
    im.save(OUT/(key+'_compare.jpg'),quality=94,subsampling=0)

def render(key,root):
    out=root/key;out.mkdir(parents=True,exist_ok=True)
    if key!='g1':
        parts=sample(key);data={}
        for i,(v,f,p,a) in enumerate(parts):data.update({f'v{i}':v,f'f{i}':f})
        np.savez_compressed(out/'before.npz',**data,paths=[str(p[2]) for p in parts],alpha=[p[3] for p in parts])
    env=dict(os.environ,PLANT_LEVEL_CAMERA="1")
    if key in ('t05','k05'):
        # P05の制作物に限り、林の重なり・二本の分岐が読める方位を使う。
        import json
        from p02_model import OUT as MODELS
        rec=next(r for r in json.loads((MODELS/'models.json').read_text())['models'] if r['name']==key)
        if rec['individuals'][0].get('source_model'):
            env.setdefault('P05_GROVE_VIEW','83' if key=='t05' else '56')
    subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','--python',str(SRC/'p02_scene.py'),'--',key,str(out)],check=True,env=env)
    sheet(key,out)
if __name__=='__main__':render(sys.argv[1],Path(sys.argv[2]).resolve())
