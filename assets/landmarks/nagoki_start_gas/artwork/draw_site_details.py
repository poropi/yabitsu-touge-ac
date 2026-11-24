"""構内の遠景用掲示・窓・外壁を自作する。標語と商品の細字は書かない。"""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
import random
import draw_gas_art as core
dest=Path(__file__).resolve().parent
rng=random.Random(204)
for idx,colors in enumerate([('#182b42','#ae642d','#e3b24c'),('#57a5c6','#82b7cd','#deeff1'),('#242e52','#293957','#c6c6c0'),('#484959','#64616c','#d1bc8e'),('#9c3224','#574459','#e0b34e')]):
    im=Image.new('RGB',(192,320),colors[0]);d=ImageDraw.Draw(im)
    if idx in (0,3,4):
        d.polygon([(8,197),(62,124),(179,81),(189,130),(130,150),(89,198),(33,214)],fill=colors[1])
        for i in range(35):
            x=rng.randint(5,185);y=rng.randint(93,220);r=rng.randint(2,10)
            d.ellipse((x,y,x+r,y+r),fill=rng.choice([colors[1],colors[2]]))
        for j in range(3):
            d.rectangle((12,235+j*21,178,249+j*21),fill=colors[1])
            d.line((19,240+j*21,126+j*9,240+j*21),fill=colors[2],width=2)
        d.rectangle((6,4,185,41),fill=colors[2])
    elif idx==1:
        for j in range(17):
            d.line((12,25+j*15,168-rng.randint(0,38),25+j*15),fill=colors[2],width=2)
    else:
        for j in range(12):
            for i in range(3):
                x=54+31*i;y=19+22*j
                d.rectangle((x,y,x+13,y+12),fill=colors[2])
                d.line((x+2,y+3,x+11,y+8),fill=colors[0],width=3)
    d.rectangle((0,0,191,319),outline='#dedbd3',width=4)
    im.save(dest/('notice_'+str(idx)+'.png'))
im=Image.new('RGB',(500,270),'#50564f');d=ImageDraw.Draw(im)
for y in range(270):
    t=y/270;d.line((0,y,500,y),fill=(int(60+36*t),int(69+31*t),int(62+29*t)))
for i in range(23):
    x=rng.randint(18,478);y=rng.randint(103,207)
    d.rectangle((x,y,x+rng.randint(7,32),y+rng.randint(11,54)),fill=rng.choice(('#727a63','#524844','#767d6a','#655154')))
for x in (80,238,384):d.rectangle((x,0,x+4,268),fill='#60645a')
d.rectangle((12,120,152,209),fill='#9e6c66');d.rectangle((19,130,101,146),fill='#cec4ab')
for yy in (77,215):d.line((0,yy,500,yy+2),fill='#474d45',width=5)
im.filter(ImageFilter.GaussianBlur(1.5)).save(dest/'office_glass.png')
im=Image.new('RGB',(720,420),'#deded7');d=ImageDraw.Draw(im)
for y in range(420):
    shade=int(5*(1-y/420))
    d.line((0,y,720,y),fill=(220+shade,221+shade,217+shade))
for x,length in ((32,49),(35,18),(188,21),(296,43),(434,13),(590,78),(597,39)):
    for j in range(length):
        t=1-j/length;d.line((x,j,x+1,j),fill=(int(223-39*t),int(224-59*t),int(220-68*t)))
for y in (80,166,250,333):
    d.line((0,y,720,y),fill='#c4c5bd',width=2)
    d.line((0,y+2,720,y+2),fill='#f1f0e7',width=2)
im.save(dest/'wall_panels.png')
im=Image.new('RGB',(600,245),'#dfdfd8');d=ImageDraw.Draw(im)
core.fit(im,core.profile((145,112)),(25,22,177,163))
core.fit(im,core.word(),(195,37,568,107))
for i in range(509):
    d.line((42+i,180,42+i,209),fill=(245,int(170-i*.23),52))
im.save(dest/'wall_brand.png')
