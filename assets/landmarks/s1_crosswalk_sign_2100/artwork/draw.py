"""名古木の自作原画と、小札で判別できる色・人物の形を1枚にまとめる。"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
here=Path(__file__).resolve().parent
sheet=Image.new('RGB',(1024,1024),'#ebe9e0')
sign=Image.open(here.parents[1]/'nagoki_start_signal/artwork/crosswalk.png').convert('RGBA')
# 板の五角形の輪郭はメッシュで切り出す。境界の透明画素は板色で埋める。
# 写真の表裏と白柱で青の明るさが異なる。自作原画の二人・白線・縁を保存する。
sign=sign.resize((400,450),Image.Resampling.LANCZOS)
rgb=np.asarray(sign.convert('RGB'),dtype=float)
coverage=np.clip((rgb[:,:,0]-20)/(236-20),0,1)[:,:,None]
# 名古木原画の下段の白帯を残す。現地の二人は左の子の鞄が太く、右の子に髪飾りがある。
coverage[:int(450*.83)]=0
stencil=Image.fromarray(np.uint8(coverage.squeeze()*255)).resize((800,900))
d=ImageDraw.Draw(stencil)
def curve(points):
    return [(round(x*8),round(y*9)) for x,y in points]
def figure(points):d.polygon(curve(points),fill=255)
def oval(x,y,u,v):d.ellipse([round(x*8),round(y*9),round(u*8),round(v*9)],fill=255)
for x in (11,76):figure([(x,69),(x+13,69),(x+12,74),(x-1,74)])
# 帽子、首、上着、ランドセル、腕、膝を分けて外形を作る。
oval(38.5,29,50.5,40)
figure([(38,34),(40,30),(45,28.7),(49,30),(54,33.8),(50,35),(47,34.8)])
figure([(42,37),(47,37),(47,41),(51,44),(50,51),(49,57),(51,63),(48,65),(35,65),(36,57),(37,49),(38,43),(42,40)])
figure([(39,43),(35,44),(31,49),(27,55),(26,58),(31,60),(35,59),(37,54)])
figure([(48,43),(51,45),(53,49.5),(55.5,52),(60,53.5),(61,54.3),(59,56.2),(53,55.1),(49.4,52.5),(46,48)])
figure([(36.5,62),(43,63),(40,70),(35,75.5),(31.5,78.8),(32,82),(29.9,82.3),(26.7,78.2),(29.5,74.6),(33.6,69.5)])
figure([(43,62.5),(49.5,62),(50.3,67.5),(50.7,74.2),(51.6,79.6),(54.1,81.1),(54.8,82.3),(48,82.2),(46,77),(44.4,72.4),(43,68.6)])
oval(61.2,39.6,71.9,50.8)
figure([(61,43),(59.2,42.1),(60,40),(62.6,40.5),(62.1,37.5),(63.4,36.6),(65.1,39.2),(67.5,36.4),(69.1,37.8),(68.8,40.6),(70,41)])
figure([(64,48),(69.1,48),(70,51.1),(72.3,53.2),(73.2,57.5),(72.5,61),(74.1,68.2),(58.6,68.5),(59.4,62.2),(58,58.8),(59.7,54),(63.9,51.3)])
figure([(71,54),(73.6,56),(76.2,59.3),(80,60.7),(80.5,62.3),(78.9,62.9),(74.4,61.6),(71,59.4)])
figure([(59,67),(65.2,67),(63.9,71),(61.8,74.8),(59.7,78.6),(60.5,81.6),(58.8,82.1),(55.8,78),(58.1,74.5),(59.8,70.7)])
figure([(66.2,67),(72.5,66.9),(72.9,70.7),(71.9,76),(72.2,79.8),(75.2,81.5),(75.2,82.3),(68.7,82.2),(68.1,77.8),(68.3,73.7)])
mask=np.asarray(stencil.resize((400,450),Image.Resampling.LANCZOS),float)[:,:,None]/255
# 色の付いた外周のすぐ内側に、細い反射帯が一周する。
border=Image.new('L',(800,900))
d=ImageDraw.Draw(border)
path=curve([(50,2.6),(96.9,68.8),(97.1,96.8),(96.2,97.7),(3.8,97.7),(2.9,96.8),(3.1,68.8),(49.1,3.4),(50,2.6)])
d.line(path,fill=235,width=9,joint='curve')
band=np.asarray(border.resize((400,450),Image.Resampling.LANCZOS),float)[:,:,None]/255
for xy,blue,paper in [((0,0),(16,101,179),(208,207,193)),((410,0),(15,105,207),(198,201,192)),
                      ((0,460),(13,120,202),(235,233,220)),((410,460),(12,88,174),(218,218,207))]:
    body=mask*np.array(paper)+(1-mask)*np.array(blue)
    tile=Image.fromarray(np.uint8(body*(1-band)+band*np.array([210,214,207])))
    sheet.paste(tile,xy)
def notice(pale=False):
    panel=Image.new('RGB',(240,320),'#f5f1df');d=ImageDraw.Draw(panel)
    yellow='#f0de91' if not pale else '#e6dfb2'
    d.rounded_rectangle((8,6,231,191),radius=8,fill=yellow)
    # 遠目で判別できる二つの人物の色面だけを描き、小さい文字は空ける。
    for x,y,s in [(67,134,1.0),(163,100,.73)]:
        def box(a,b,c,e):return tuple(round(n) for n in (x+a*s,y+b*s,x+c*s,y+e*s))
        d.ellipse(box(-25,-47,24,1),fill='#5e514a')
        d.ellipse(box(-18,-38,18,-4),fill='#e3b89b')
        d.pieslice(box(-21,-43,18,-9),180,345,fill='#574b49')
        d.polygon([(x-23*s,y+1*s),(x-5*s,y-5*s),(x+17*s,y),(x+27*s,y+25*s),(x+5*s,y+33*s),(x-25*s,y+24*s)],fill='#bcb1bc')
    d.rectangle((10,212,229,218),fill='#cabca9')
    d.rectangle((10,263,229,274),fill='#d9caca')
    return panel
sheet.paste(notice().resize((186,248),Image.Resampling.LANCZOS),(828,0))
sheet.paste(notice(True).resize((186,248),Image.Resampling.LANCZOS),(828,266))
sheet.save(here/'crosswalk_atlas.png',optimize=True)
