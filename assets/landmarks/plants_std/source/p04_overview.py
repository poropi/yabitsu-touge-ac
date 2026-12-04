"""個別比較と同じ9mのカットを、前後で同じ大きさに並べる。"""
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageOps
from p02_compare import OUT,font
from p04_model import NAMES

PAPER='#f5f6f1'
INK='#24372c'
MID='m05 m06 m07 m09 m11 m14 m19 k01 k02 k04 k05'.split()

def put(image,photo,box):
    w,h=box[2:]
    view=ImageOps.contain(photo.convert('RGB'),(w,h),Image.Resampling.LANCZOS)
    image.paste(view,(box[0]+(w-view.width)//2,box[1]+(h-view.height)//2))

def kominoge(root,previous=None):
    keys=('t02','t05','t06','t07','a03')
    names=('小蓑毛・東の生け垣',NAMES['t05'],NAMES['t06'],'夏のイロハモミジ','県道沿いの生け垣（041の切り出し）')
    w,h=800,422
    im=Image.new('RGB',(2*w+72,120+5*(h+54)+18),PAPER);d=ImageDraw.Draw(im)
    d.text((26,15),'小蓑毛の草木と道ぞいの生け垣',font=font(38,6),fill=INK)
    d.text((im.width-26,28),'近景 9 m　視点高 1.2 m',anchor='ra',font=font(23),fill=INK)
    for i,title in enumerate(('前','後')):d.text((24+i*(w+24),75),title,font=font(25,6),fill=INK)
    for j,(key,title) in enumerate(zip(keys,names)):
        y=117+j*(h+54);d.text((24,y),key[0].upper()+str(int(key[1:]))+'　'+title,font=font(24,6),fill=INK)
        for i,side in enumerate(('before','after')):
            if key in ('t05','t06'):pic=Image.open(root/key/f'0_near_{side}.png')
            elif previous and (previous/key/f'{4 if key=="a03" else 0}_near_{side}.png').is_file():
                pic=Image.open(previous/key/f'{4 if key=="a03" else 0}_near_{side}.png')
            else:
                whole=Image.open(OUT/(key+'_compare.jpg'))
                panel=(whole.width-68)//2
                x=24+i*(panel+20)
                pic=whole.crop((x,138,x+960,758))
            image=pic.crop((0,57,960,563)).resize((w,h),Image.Resampling.LANCZOS)
            im.paste(image,(24+i*(w+24),y+39))
    im.save(OUT/'kominoge_a03_all.jpg',quality=95,subsampling=0)

def medium(root):
    w,h=505,326;gap=10;panel=2*w+gap;row=h+72
    im=Image.new('RGB',(2*panel+86,106+6*row+2*(h+75)+56),PAPER);d=ImageDraw.Draw(im)
    d.text((26,14),'蓑毛・宮ヶ瀬北原・県道70号　12種類の草木',font=font(38,6),fill=INK)
    d.text((im.width-25,27),'近景 9 m　視点高 1.2 m',font=font(23),anchor='ra',fill=INK)
    locations=[(key,g) for key in MID for g in (range(2) if key=='m14' else range(1))]
    for j,(key,group) in enumerate(locations):
        x=24+(j%2)*(panel+30);y=82+j//2*row
        title=('門の植え込み','倉庫わきの刈り込み')[group] if key=='m14' else NAMES[key]
        d.text((x,y),key.upper()+'　'+title,font=font(26,6),fill=INK)
        for i,side in enumerate(('before','after')):
            left=x+i*(w+gap);d.text((left,y+34),('前','後')[i],font=font(19,5),fill=INK)
            put(im,Image.open(root/key/f'{group}_near_{side}.png'),(left,y+60,w,h))
    y=82+6*row
    d.text((24,y),'G1　県道沿いの近景樹木　6種',font=font(28,6),fill=INK)
    # 木を1本ずつ示す。前後でカメラ枠の同じ範囲を使う。
    cw=(im.width-66)//3;half=(cw-10)//2
    for j,title in enumerate(('スギ A','スギ B','ヒノキ A','ヒノキ B','広葉樹 A','広葉樹 B')):
        x=24+j%3*(cw+8);yy=y+49+j//3*(h+75)
        d.text((x,yy),title,font=font(24,6),fill=INK)
        for i,side in enumerate(('before','after')):
            left=x+i*(half+8)
            d.text((left,yy+31),('前','後')[i],font=font(19),fill=INK)
            pic=Image.open(root/'g1'/f'{j}_near_{side}.png').crop((160,0,800,620))
            put(im,pic,(left,yy+57,half,h))
    im.save(OUT/'mid_all.jpg',quality=95,subsampling=0)

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();kominoge(root,Path(sys.argv[2]) if len(sys.argv)>2 else None);medium(root)
