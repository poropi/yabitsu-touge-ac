"""蓑毛バス折り返し場。読める文字と各面の描き起こし（写真を使用しない）。"""
from pathlib import Path
import random
import math
from PIL import Image, ImageDraw, ImageFont
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "assets/landmarks/minoge_bus/artwork"
rng = random.Random(714)
noise = np.random.default_rng(714)


def font(size, serif=False):
    family = "ヒラギノ明朝 ProN.ttc" if serif else "ヒラギノ角ゴシック W5.ttc"
    return ImageFont.truetype(str(Path("/System/Library/Fonts") / family), size)


def save(name, im):
    im.convert("RGB").save(OUT / ("terminal_" + name + ".png"))


def paper(color, size, variance=5):
    w, h = size
    grains = noise.normal(0, variance, (h, w))
    broad = Image.fromarray(noise.integers(0,45,(9,14),dtype=np.uint8)).resize((w,h),Image.Resampling.BICUBIC)
    return Image.fromarray(np.uint8(np.clip(np.array(color)+grains[:,:,None]+(np.asarray(broad).astype(float)[:,:,None]-22)*.46,0,255)))


def title(im, text, bounds, color, serif=True):
    x,y,w,h=bounds
    mask=Image.new("L",(1500,250)); dr=ImageDraw.Draw(mask)
    dr.text((2,0),text,font=font(106,serif),fill=255,stroke_width=0)
    mask=mask.crop(mask.getbbox()).resize((w,h), Image.Resampling.LANCZOS)
    im.paste(color,(x,y,x+w,y+h),mask)


def map_graph(im, bounds, palette):
    x,y,w,h=bounds
    dr=ImageDraw.Draw(im)
    for _ in range(75):
        cx=rng.uniform(.05,.95);cy=rng.uniform(.02,1)
        points=[]
        for i in range(7):
            a=i*math.tau/7
            points.append((x+w*(cx+.06*math.cos(a)*rng.random()), y+h*(cy+.09*math.sin(a)*rng.random())))
        dr.polygon(points,fill=rng.choice(palette))
    for _ in range(13):
        cx=rng.uniform(.05,.95);cy=rng.uniform(.05,.95);pts=[]
        for i in range(7):
            pts.append((x+cx*w,y+cy*h));cx=max(0,min(1,cx+rng.uniform(-.09,.13)));cy=max(0,min(1,cy+rng.uniform(-.10,.14)))
        dr.line(pts,fill=rng.choice(palette),width=2)


def draw():
    OUT.mkdir(parents=True,exist_ok=True)
    im=paper((137,86,52),(512,128),3);dr=ImageDraw.Draw(im)
    for _ in range(155):
        y=rng.randrange(128);x=rng.randrange(512);ln=rng.randrange(16,190)
        dr.line([(x,y),(x+ln*.45,y+rng.choice([-1,0,1])),(x+ln,y)],fill=rng.choice(["#8b5e3f","#815437","#986845","#a97851"]),width=1)
    save("log",im)
    im=paper((73,59,53),(512,512),7);dr=ImageDraw.Draw(im)
    for y in range(0,512,32):
        dr.line((0,y,512,y),fill="#382f2c",width=4)
        for x in range(0,512,96):
            k=x+rng.randrange(0,42);dr.line((k,y-31,k,y),fill="#423933",width=2)
    save("shingles",im)
    im=paper((183,182,177),(620,272),10)
    title(im,"丹 沢 大 山",(33,28,554,89),"#373438")
    title(im,"国 定 公 園",(30,147,560,93),"#36343a");save("park_stone",im)
    im=paper((201,193,172),(512,340),3);dr=ImageDraw.Draw(im);dr.rectangle((0,0,512,52),fill="#60574d")
    title(im,"丹 沢 大 山 国 定 公 園",(17,10,474,33),"#e2ded7")
    map_graph(im,(10,62,493,268),["#c5bea7","#cfc8b4","#b0a992","#aca897"])
    dr.ellipse((346,136,358,143),fill="#616667");save("park_map",im)
    im=paper((228,230,215),(484,322),2);map_graph(im,(11,30,250,265),["#c5d096","#d8dda6","#a4bd8b","#bbc8a2"])
    dr=ImageDraw.Draw(im);dr.rectangle((278,40,470,297),outline="#c7c0a8",width=1)
    for y in range(54,290,15):
        dr.line((284,y,rng.randint(365,461),y),fill="#b6b3a9",width=2)
    save("hiking_map",im)
    im=paper((229,228,213),(268,340),2); dr=ImageDraw.Draw(im);dr.rectangle((0,0,268,52),fill="#36577c")
    for x,y,w,h,c in [(13,66,85,47,'#a4b2bd'),(119,66,130,12,'#8aa2ac'),(27,188,58,56,'#9a9d94'),(111,188,68,53,'#9ba5ac')]:
        dr.rectangle((x,y,x+w,y+h),fill=c)
    for y in range(122,325,10):dr.line((14,y,rng.randrange(105,245),y),fill='#a7aba6',width=2)
    save("notice",im)
    im=paper((61,42,31),(420,100));title(im,"蓑毛化粧処",(21,12,380,73),"#e0dfd5");save("toilet_title",im)
    for male,color in [(True,'#354a94'),(False,'#ad4965')]:
        im=Image.new('RGB',(100,112),'#e6e5db');dr=ImageDraw.Draw(im);dr.ellipse((42,13,60,31),fill=color)
        dr.polygon([(41,35),(60,35),(71,67),(63,69),(57,48),(57,73),(44,73),(44,48),(36,69),(30,66)],fill=color)
        if not male:dr.polygon([(45,48),(58,48),(67,81),(34,81)],fill=color)
        for x in [44,53]:dr.rectangle((x,70,x+5,99),fill=color)
        save("male" if male else "female",im)
    im=paper((223,214,176),(820,300));title(im,"降車場",(90,71,638,159),"#302f29",False);save("alight",im)
    im=paper((226,221,172),(520,650))
    title(im,"み の げ",(140,65,240,48),"#5b5a50",False);title(im,"蓑 毛",(64,145,390,105),"#4e4b46",False)
    dr=ImageDraw.Draw(im)
    title(im,"秦野駅",(323,277,113,41),"#59604f",False)
    for x in [67,263]:
        dr.rectangle((x,352,x+167,469),fill="#ddd7b0",outline="#9d9a80",width=3)
        for j in range(3):dr.line((x+13,379+j*25,x+148-j*17,379+j*25),fill="#b6b395",width=3)
    save("stop_name",im)
    im=paper((237,237,225),(300,580)); dr=ImageDraw.Draw(im)
    dr.rectangle((14,15,286,40),fill='#a39e81');dr.rectangle((18,66,280,460),outline='#adafa7',width=3)
    for x in range(21,280,39):dr.line((x,65,x,456),fill='#c4c5b9')
    for y in range(85,457,14):dr.line((18,y,278,y),fill='#c2c1b6')
    dr.rectangle((23,503,148,546),fill='#d2c56b');save("schedule",im)
    im=Image.new('RGB',(360,390),'#e4ebdf');dr=ImageDraw.Draw(im)
    for row in range(3):
        for col in range(10):
            x=7+35*col;y=8+124*row;c=rng.choice(['#e2ab37','#6b9a72','#efe1c3','#5984ab','#c66c62','#679782'])
            dr.rounded_rectangle((x+3,y+18,x+24,y+91),5,fill=c);dr.rectangle((x+7,y+8,x+21,y+25),fill='#c4c9bf')
            dr.rectangle((x+3,y+49,x+24,y+64),fill=rng.choice(['#eeeade','#d5b761','#668fbb']))
        dr.rectangle((0,y+92,360,y+102),fill='#737d79');dr.rectangle((0,y+103,360,y+119),fill='#dae0da')
        for col in range(10):
            x=7+35*col;dr.ellipse((x+5,y+105,x+20,y+113),fill='#5991ac')
    save('vending',im)
    im=paper((227,226,213),(240,280)); d=ImageDraw.Draw(im)
    for y in [60,96,138,178]:d.rectangle((31,y,211-rng.randrange(0,55),y+6),fill='#a4837a')
    save("cone_notice",im)
if __name__=='__main__':
    draw()


def community_notices():
    im=paper((209,212,198),(610,391),4)
    dr=ImageDraw.Draw(im)
    dr.rectangle((18,8,590,37),fill='#deded2')
    title(im,"蓑 毛",(24,13,65,15),"#51534c")
    for ix,(x,y,w,h,color) in enumerate([(20,52,79,113,'#deddd7'),(108,52,101,155,'#7ca9c2'),(227,53,88,100,'#d6dfcc'),
                         (322,53,88,106,'#d5e2d6'),(420,50,118,101,'#d2dfd6'),(20,175,78,144,'#d6cbdc'),
                         (118,222,84,125,'#514d4c'),(230,196,55,124,'#dad9ce'),(292,193,50,123,'#dbd9cf'),
                         (349,194,49,127,'#d6d6c9'),(403,202,53,127,'#dad7ca'),(462,205,47,125,'#d9d5c9')]):
        dr.rectangle((x,y,x+w,y+h),fill=color,outline='#bbbfb5')
        if ix==1:
            title(im,'秦野名水',(x+5,y+8,w-10,15),'#355371',False)
            title(im,'フェスティバル',(x+4,y+26,w-8,14),'#ebe0a4',False)
            dr.ellipse((x+39,y+73,x+58,y+95),fill='#dbb595')
            dr.polygon([(x+40,y+95),(x+57,y+95),(x+70,y+144),(x+28,y+144)],fill='#4383aa')
        elif ix in (2,3,4):
            for j in range(5):
                xx=x+9+(j%3)*22;yy=y+15+(j//3)*27
                dr.ellipse((xx,yy,xx+12,yy+15),fill='#9eb4a8')
            dr.rectangle((x+7,y+h-10,x+w-8,y+h-6),fill='#86a89f')
        elif ix==6:
            for j in range(3):dr.rectangle((x+30,y+9+j*33,x+63,y+31+j*33),fill='#9e5d50')
        else:
            for j in range(5):dr.line((x+7,y+12+j*9,x+w-10-rng.randrange(0,9),y+12+j*9),fill='#a6aaa2',width=1)
    save("community",im)
    im=paper((224,219,187),(470,215),3); dr=ImageDraw.Draw(im)
    dr.ellipse((19,16,158,200),outline='#a0524e',width=11)
    dr.ellipse((76,51,96,71),fill='#586a81');dr.line([(86,73),(81,115),(63,154)],fill='#626d85',width=11);dr.line([(81,110),(102,147)],fill='#626d85',width=10)
    dr.line((47,38,127,174),fill='#a0524e',width=11)
    for i in range(4):dr.rectangle((192,55+i*30,422-i*17,61+i*30),fill='#959785')
    save("prohibition",im)
if __name__=='__main__':
    community_notices()


def fishing_banner():
    """縦書きの店頭案内。読める文字・矢印だけを原画にする。"""
    im=paper((241,239,234),(300,1050),1.8)
    dr=ImageDraw.Draw(im)
    blue='#384d80'
    def vertical(text,x,y,step,size):
        for i,ch in enumerate(text):
            if ch=='ー':
                dr.line((x,y+i*step+7,x,y+i*step+size-6),fill=blue,width=5)
            else:
                dr.text((x,y+i*step),ch,font=font(size),anchor='mt',fill=blue)
    vertical('みのげ',233,24,63,62)
    vertical('お食事処',233,264,68,65)
    vertical('マス釣りセンター',140,117,78,66)
    vertical('0463・82・2261',49,240,40,34)
    dr.line((44,798,250,798),fill='#bc9290',width=7)
    dr.line([(213,779),(251,798),(214,817)],fill='#bc9290',width=7)
    title(im,'200m先',(30,850,243,53),'#bc9290',False)
    title(im,'駐車場あり',(22,939,256,52),'#bc9290',False)
    save('fishing_banner',im)
if __name__=='__main__':
    fishing_banner()
