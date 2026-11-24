"""木肌と現地で読めた表示を描く。入力は書体と乱数のみ。"""
from pathlib import Path
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT=Path(__file__).resolve().parent/'artwork'
OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(516)
random.seed(516)
sans='/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc'
serif=str(next(Path('/System/Library/AssetsV2/com_apple_MobileAsset_Font8').glob('*/AssetData/Kyokasho.ttc'),Path('/System/Library/Fonts/ヒラギノ明朝 ProN.ttc')))
def text(im,box,word,color,face=sans,stroke=0,stroke_color=None):
    # 幅・高さを現物の文字列に合わせる。
    ft=ImageFont.truetype(face,140)
    l,t,r,b=ft.getbbox(word,stroke_width=stroke)
    if r<=l or b<=t:return
    pic=Image.new('RGBA',(r-l+10,b-t+10))
    ImageDraw.Draw(pic).text((5-l,5-t),word,font=ft,fill=color,stroke_width=stroke,stroke_fill=stroke_color or color)
    dest=pic.resize((round(box[2]-box[0]),round(box[3]-box[1])),Image.Resampling.LANCZOS)
    im.paste(dest,(round(box[0]),round(box[1])),dest)
def surface(w,h,col,scales):
    noise=np.zeros((h,w),np.float32)
    for sx,sy,amp in scales:
        sample=Image.fromarray(rng.integers(0,256,(max(2,sy),max(2,sx)),dtype=np.uint8))
        noise+=(np.asarray(sample.resize((w,h),Image.Resampling.BICUBIC),dtype=float)/255-.5)*amp
    return Image.fromarray(np.clip(np.array(col)+noise[:,:,None],0,255).astype('uint8'))
def bark():
    im=surface(1024,384,(75,63,51),[(12,64,73),(28,167,60),(127,265,38),(950,374,27)])
    d=ImageDraw.Draw(im,'RGBA')
    for _ in range(2400):
        x=random.randrange(1024);y=random.randrange(384);length=random.uniform(3,62)
        d.line([(x,y),(x+length*.32,y+random.uniform(-1,1)),(x+length,y+random.uniform(-2,2))],fill=random.choice([(18,13,10,130),(173,153,119,134),(143,142,113,100)]),width=random.choice([1,1,2,3]))
    im.save(OUT/'log_bark.png')
    im=surface(320,320,(155,124,92),[(8,8,31),(38,39,14),(272,274,23)])
    d=ImageDraw.Draw(im,'RGBA')
    for r in range(5,237,6):
        phase=random.uniform(0,1); pts=[]
        for j in range(181):
            a=math.tau*j/180;rr=r*(1+.029*math.sin(a*3+.3)+.019*math.cos(a*7))+.7*math.sin(a*11+phase)
            pts.append((146+rr*math.cos(a),165+rr*.96*math.sin(a)))
        d.line(pts,fill=(66,47,36,random.randint(60,129)),width=random.choice([1,2]))
    for a,l in [(1.5,81),(3.55,54),(5.2,39)]:
        d.line([(146+r*math.cos(a)+random.uniform(-2,2),165+r*math.sin(a)) for r in range(l,225,6)],fill=(49,40,34,160),width=2)
    im.save(OUT/'log_end.png')
def arrow(d,x,y,w,h,direction,color,outline=None):
    pts=np.array([(0,.50),(.45,0),(.45,.22),(1,.22),(1,.78),(.45,.78),(.45,1)])-[.5,.5]
    if direction=='right':pts[:,0]*=-1
    if direction=='up':pts=pts@np.array([[0,1],[-1,0]])
    pts=(pts+[.5,.5])*[w,h]+[x,y]
    d.polygon([tuple(p) for p in pts],fill=color,outline=outline,width=3)
def brush_title(im):
    # 写真の太い運筆、はらい、四文字の傾きを輪郭から描き起こす。100角内の筆跡。
    glyphs=[
      [[(19,14),(31,17),(35,33),(31,78),(24,93),(18,88),(22,53)],[(21,18),(45,11),(69,9),(78,14),(79,79),(75,94),(61,91),(52,80),(65,83),(65,25),(33,29)],[(0,60),(13,50),(52,45),(90,39),(96,46),(88,54),(46,57),(4,66)],[(38,30),(47,28),(56,35),(55,44),(47,46)]],
      [[(9,12),(21,18),(23,28),(17,34),(8,28),(7,19)],[(2,41),(15,41),(22,47),(18,54),(6,56)],[(7,66),(20,58),(28,44),(23,70),(16,91),(10,94),(4,85)],[(39,18),(58,14),(81,10),(89,15),(85,42),(75,52),(63,51),(73,41),(75,23),(49,28),(42,29)],[(40,34),(51,35),(53,50),(49,71),(41,87),(31,96),(28,92),(36,72)],[(58,53),(66,48),(74,59),(84,73),(98,83),(99,91),(85,94),(77,87),(66,70)]],
      [[(45,9),(58,16),(60,24),(55,40),(69,34),(82,33),(88,39),(82,46),(58,50),(48,66),(34,82),(18,94),(3,90),(20,77),(32,63),(38,52),(16,59),(8,55),(10,47),(27,40),(42,38)],[(56,55),(69,59),(81,69),(92,80),(95,91),(86,96),(77,90),(72,79)]],
      [[(7,30),(17,32),(22,42),(20,75),(33,73),(37,67),(38,25),(35,8),(47,12),(53,22),(49,69),(61,66),(69,61),(72,36),(77,29),(85,33),(89,47),(88,79),(82,92),(73,95),(63,87),(71,77),(49,82),(24,87),(16,92),(8,89),(4,81)]]]
    d=ImageDraw.Draw(im); xs=[56,266,476,698]
    for x,shapes in zip(xs,glyphs):
        for shape in shapes:d.polygon([(x+int(i*2.01),142+int(j*2.01)) for i,j in shape],fill=(233,227,212))
def woodpanels():
    base=surface(960,960,(84,57,49),[(12,12,19),(41,69,15),(38,238,7),(945,941,16)])
    d=ImageDraw.Draw(base,'RGBA')
    for j in range(6):
        for i in range(5):
            x=round(i*192);y=j*160;d.rectangle((x,y,x+191,y+159),fill=random.choice([(21,16,13,13),(142,111,80,15),(128,113,103,14)]))
            d.line((x,y,x+190,y),fill=(28,21,18,112),width=2);d.line((x,y,x,y+160),fill=(30,20,17,118),width=2)
    for arrowdir in ('left','up','right'):
        im=base.copy();d=ImageDraw.Draw(im);ink='#e7e2d3'
        arrow(d,687 if arrowdir=="right" else 179,57,160,101,arrowdir,ink)
        for j,ch in enumerate('国定公園'):text(im,((177 if arrowdir=="right" else 401)+j*109,76,(237 if arrowdir=="right" else 461)+j*109,144),ch,ink)
        brush_title(im)
        lines=['ヤビツ峠 菩提峠','重要文化財大日堂','波多野城址','源実朝の首塚','自然観察の森','田原ふるさと公園']
        for row,line in enumerate(lines):
            y=368+row*92
            for j,ch in enumerate(line):
                if ch!=' ':text(im,(170+j*78,y,243+j*78,y+76),ch,ink)
        im.save(OUT/('park_'+arrowdir+'.png'))
def blue():
    im=surface(1200,310,(27,66,115),[(9,6,7),(230,106,4)])
    text(im,(25,61,1176,179),'全国名水百選の地 秦野市','#f5f1df')
    text(im,(304,217,458,268),'秦野市','#eaba53')
    d=ImageDraw.Draw(im)
    cx,cy=499,242
    for i in range(16):
        a=i*math.tau/16;d.line((cx+14*math.cos(a),cy+14*math.sin(a),cx+23*math.cos(a),cy+23*math.sin(a)),fill='#eaba53',width=6)
    for r in [17,9]:d.ellipse((cx-r,cy-r,cx+r,cy+r),outline='#ecc765',width=3)
    text(im,(540,217,1154,268),'秦野名水ロータリークラブ','#eaba53')
    im.save(OUT/'waters.png')
def spa():
    for direction in ('left','right','turnleft'):
        im=surface(288,1472,(47,43,53),[(6,21,6),(154,623,5)])
        badge=Image.new('RGB',(248,155),'#a2c6d1');d=ImageDraw.Draw(badge)
        d.polygon([(8,117),(57,88),(105,35),(125,26),(137,29),(177,75),(240,113),(240,155),(0,155)],fill='#728a9a')
        d.polygon([(81,65),(104,34),(124,25),(138,29),(160,57),(147,52),(144,63),(132,48),(118,57),(119,46),(103,60),(106,48)],fill='#f4ede6')
        for i,(x,y,c) in enumerate([(44,101,'#507894'),(122,113,'#c0a65e'),(196,104,'#a56663')]):
            d.ellipse((x-30,y+8,x+31,y+54),fill=c);d.ellipse((x-16,y-16,x+17,y+23),fill='#d3b58f');d.pieslice((x-18,y-18,x+18,y+10),180,355,fill='#5b4b40');d.point((x-6,y+5),fill='black');d.point((x+7,y+4),fill='black')
        mask=Image.new('L',badge.size);ImageDraw.Draw(mask).ellipse((1,1,246,153),fill='white');im.paste(badge,(20,16),mask)
        for j,ch in enumerate('名水'):text(im,(155,185+100*j,261,282+100*j),ch,'#f3ece4',serif,2)
        for j,ch in enumerate('はだの'):text(im,(28,184+95*j,123,275+95*j),ch,'#f3ece4',serif,2)
        for j,ch in enumerate('富士見の湯'):text(im,(57,469+146*j,231,609+146*j),ch,'#f4ede6',serif,2)
        if direction in ('right','turnleft'):text(im,(43,1202,245,1276),'ここ右折' if direction=='right' else 'ここ左折','#e6a4a4',sans,1,'#f5e2d8')
        text(im,(5,1280,282,1343),'次の信号左折','#e6a4a4',sans,1,'#f5e2d8')
        arrow(ImageDraw.Draw(im),24,1354,239,92,'right' if direction=='right' else 'left','#ba4243','#ead8c7'); im.save(OUT/('spa_'+direction+'.png'))
def guide():
    im=surface(420,650,(218,220,217),[(6,8,11),(137,155,5)])
    text(im,(21,32,399,85),'ご通行中の皆様へ','#c8b9ba')
    for j,s in enumerate(['名古木宮前方面は','下記のとおり','通行して下さい。']):
        text(im,(34,114+j*58,34+42*len(s),161+j*58),s,'#53667c')
    d=ImageDraw.Draw(im)
    for points in [[(4,358),(117,377),(276,446),(328,486),(414,481)],[(0,367),(142,393),(251,460),(316,503),(416,491)],[(25,566),(174,510),(265,477),(362,442)],[(34,579),(177,523),(272,490),(365,453)],[(129,378),(181,459),(219,504),(304,639)],[(139,380),(190,454),(234,499),(315,636)]]:
        d.line(points,fill='#87949b',width=3)
    for x,y in [(118,403),(192,460),(266,518),(277,487),(315,449)]:d.rectangle((x,y,x+13,y+9),fill='#80909a')
    im.save(OUT/'local_guide.png')
def walking():
    im=Image.new('RGB',(450,460));d=ImageDraw.Draw(im)
    for y in range(460):
        t=max(0,(y-82)/378);d.line((0,y,450,y),fill=(int(178-73*t),int(213-24*t),int(82-21*t)))
    d.rectangle((0,0,450,87),fill='#24251d');text(im,(69,17,372,71),'コース案内','#f1f0dc')
    for x,y,size in [(38,285,18),(66,277,21),(93,298,21),(120,308,15),(146,305,24),(160,326,17),(177,321,14),(320,218,20),(336,233,13),(427,355,12),(390,401,20),(359,421,15)]:
        for i in range(3):
            xx=x+i*8;yy=y-i%2*5
            d.polygon([(xx-size*.43,yy),(xx,yy-size),(xx+size*.43,yy)],fill='#76b64b')
            d.line((xx,yy,xx,yy+5),fill='#6f9a3c',width=2)
    roads=[
        ([(12,189),(118,209),(215,239),(310,263),(450,290)],24),
        ([(108,397),(213,350),(304,311),(385,285),(450,284)],28),
        ([(193,235),(244,263),(309,305),(369,356),(446,448)],26),
        ([(43,117),(70,166),(99,194)],12),
        ([(106,201),(152,151)],20)]
    for points,wd in roads:d.line(points,fill='#c58955',width=wd+7,joint='curve')
    for points,wd in roads:d.line(points,fill='#a7b1bc',width=wd,joint='curve')
    line=[(48,122),(71,166),(106,184),(208,220),(312,252),(347,262),(331,288),(303,298),(330,320),(345,329),(380,369)]
    d.line(line,fill='#c34838',width=4,joint='curve')
    for x,y in [(330,288),(210,221),(345,329)]:d.polygon([(x-6,y-4),(x+5,y),(x-5,y+4)],fill='#bd4039')
    for x,y in [(26,115),(351,225),(80,396),(275,360)]:
        d.rectangle((x-21,y-8,x+25,y+9),fill='#303b30')
        for a in range(4):
            xx=x-15+a*8;d.rectangle((xx,y-4,xx+4,y+4),fill='#e0e2c9')
    d.line((395,144,419,165),fill='#e5efd0',width=3);d.line((405,153,419,134),fill='#e5efd0',width=3)
    d.rounded_rectangle((191,107,391,147),7,fill='#f5bd68',outline='#a08346',width=3)
    text(im,(204,114,377,141),'車道横断注意','#855032')
    im.save(OUT/'small_guide.png')
    im=Image.new('RGB',(56,260),'#302f29')
    for j,ch in enumerate('神奈川県'):text(im,(4,9+j*61,52,61+j*61),ch,'#e8e6db')
    im.save(OUT/'pref.png')
    for file,place,latin in [('minoge','蓑毛 4.6km','Minoge'),('kobo','弘法山へ','Mt.Koboyama')]:
        im=Image.new('RGB',(480,178),'#302f29');d=ImageDraw.Draw(im)
        text(im,(25,11,281,45),'関東ふれあいの道','#eae9d9');text(im,(19,58,330,113),place,'#f1f1e5');text(im,(24,127,206,155),latin,'#e1e0d2')
        d.ellipse((364,38,460,138),fill='#7ab573');d.ellipse((408,55,425,72),fill='#364f30')
        d.polygon([(412,53),(403,71),(395,81),(402,81),(388,98),(397,97),(385,112),(408,111),(408,123),(418,123),(418,111),(438,113),(425,97),(434,98),(423,80),(430,82)],fill='#416537')
        
        im.save(OUT/(file+'.png'))
if __name__=='__main__':
    bark();woodpanels();blue();spa();guide();walking()
