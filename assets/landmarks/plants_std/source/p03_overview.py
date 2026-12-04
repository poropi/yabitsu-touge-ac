"""個別比較と同じ9 mのカットから、地域別の一覧を組む。"""
from pathlib import Path
import sys
from PIL import Image,ImageDraw
from p02_compare import OUT,font,overview
from tempfile import TemporaryDirectory

def main(render,previous=None):
    # 前回のレンダーがあればその画素を使う。保管されていない場合も個別比較から再構成できる。
    with TemporaryDirectory() as tmp:
        staging=Path(tmp)
        for key in ('m02','m03','m08','m10','m12','m13','m16','m17','m18'):
            group=1 if key in ('m16','m18') else 0
            folder=staging/key;folder.mkdir()
            for side,tag in enumerate(('before','after')):
                filename=f'{group}_near_{tag}.png'
                source=(render if key in ('m17','m18') else previous or render)/key/filename
                out=folder/filename
                if source.is_file():out.symlink_to(source)
                else:
                    sheet=Image.open(OUT/f'{key}_compare.jpg')
                    panel=(sheet.width-68)//2
                    x=24+side*(panel+20)+(972 if group else 0)
                    sheet.crop((x,138,x+960,758)).save(out)
        overview(staging)

    w,h=800,422
    rows=[('t02',0,'T2　小蓑毛・東の生け垣'),('t05',0,'T5　鳥居の東の林'),('t06',0,'T6　参道の刈り込みと仕立て木'),
          ('t07',0,'T7　夏のイロハモミジ'),('a03',4,'A3　県道沿いの生け垣（041の切り出し）')]
    sheet=Image.new('RGB',(2*w+72,120+len(rows)*(h+54)+18),'#f5f6f1')
    draw=ImageDraw.Draw(sheet);ink='#233329'
    draw.text((26,15),'小蓑毛の草木と道ぞいの生け垣',font=font(38,6),fill=ink)
    draw.text((sheet.width-26,28),'近景 9 m　視点高 1.2 m',anchor='ra',font=font(23),fill=ink)
    for i,side in enumerate(('前','後')):draw.text((24+i*(w+24),75),side,font=font(25,6),fill=ink)
    for j,(key,group,title) in enumerate(rows):
        y=117+j*(h+54);draw.text((24,y),title,font=font(24,6),fill=ink)
        for i,side in enumerate(('before','after')):
            pic=Image.open(render/key/f'{group}_near_{side}.png').convert('RGB')
            # 共通の比率を保つ。植物の端を切らず余白を詰める。
            pic=pic.crop((0,57,960,563))
            sheet.paste(pic.resize((w,h),Image.Resampling.LANCZOS),(24+i*(w+24),y+39))
    sheet.save(OUT/'kominoge_a03_all.jpg',quality=94,subsampling=0)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None)
