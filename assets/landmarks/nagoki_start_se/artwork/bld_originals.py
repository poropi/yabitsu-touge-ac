"""写真で判別できた形、色、文字から描く本社・近隣店舗の原画。入力画像は使わない。"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math, random
import numpy as np
D=Path(__file__).resolve().parent
fontfile=str(next(Path('/System/Library/Fonts').glob('*W6.ttc')))
lightfile=str(next(Path('/System/Library/Fonts').glob('*W3.ttc')))
def font(n,light=False):return ImageFont.truetype(lightfile if light else fontfile,n)
def make(w,h,col):return Image.new('RGB',(w,h),col)
def save(im,name):im.save(D/('bld_'+name+'.png'),optimize=True)
def linefit(im,box,txt,fg,light=False):
    if not txt:return
    ff=font(120,light); b=ff.getbbox(txt); mask=Image.new('L',(b[2]-b[0]+2,b[3]-b[1]+2)); ImageDraw.Draw(mask).text((-b[0]+1,-b[1]+1),txt,font=ff,fill=255)
    x,y,X,Y=box; mask=mask.resize((X-x,Y-y),Image.Resampling.LANCZOS);im.paste(fg,(x,y,X,Y),mask)
def path(pts): # Catmull-Rom digital ink line
    qs=np.array([pts[0],*pts,pts[-1]],float); out=[]
    for a,b,c,d in zip(qs,qs[1:],qs[2:],qs[3:]):
        for t in np.linspace(0,1,13):
            out.append(tuple(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3)))
    return out
def sp_logo(im,box,wall=False):
    icon=Image.new('RGBA',(288,206)); d=ImageDraw.Draw(icon)
    lines=[([(149,39),(101,36),(58,39),(41,67),(50,83),(105,90),(119,104),(100,128),(61,132),(25,128)],(43,141,81)),
           ([(140,39),(185,37),(220,40),(238,53),(232,76),(215,89),(165,92),(149,98),(146,148),(142,165)],(238,199,51))]
    for pts,col in lines:d.line(path(pts),fill=(25,58,98) if not wall else (78,75,77),width=37,joint='curve')
    for pts,col in lines:d.line(path(pts),fill=col if not wall else (224,219,213),width=23,joint='curve')
    icon=icon.crop(icon.getbbox());x,y,X,Y=box;icon=icon.resize((X-x,Y-y),Image.Resampling.LANCZOS);im.paste(icon,(x,y),icon)
im=make(1400,295,(221,224,211)); d=ImageDraw.Draw(im);d.rectangle((2,2,1398,293),outline=(126,137,128),width=6)
sp_logo(im,(24,78,287,248));linefit(im,(345,17,1142,73),'快適な住まいづくりのアドバイザー',(38,47,48));linefit(im,(314,103,473,157),'株式',(30,76,59));linefit(im,(314,169,473,229),'会社',(30,76,59));linefit(im,(481,87,1355,240),'サンペイント',(18,88,62));save(im,'roof')
im=Image.new('RGBA',(256,175));sp_logo(im,(2,5,254,170),True);save(im,'wall_sp')
im=make(912,315,(235,232,212));d=ImageDraw.Draw(im);d.rectangle((4,6,635,305),fill=(230,175,71));d.rectangle((9,10,624,64),fill=(209,99,53)); d.rectangle((651,45,894,162),fill=(245,240,224)); d.rectangle((645,172,901,228),fill=(246,210,68))
for ang in range(0,360,20):
 a=math.radians(ang);x=353+math.cos(a)*76;y=171+math.sin(a)*75;d.ellipse((x-25,y-40,x+26,y+40),fill=(245,196+(ang%4)*8,45))
d.ellipse((305,124,401,212),fill=(75,57,38)); d.ellipse((331,147,368,185),fill=(83,52,34))
linefit(im,(45,19,468,79),'サンペイント',(255,250,230));linefit(im,(665,68,878,99),'外壁　内装',(44,89,136));linefit(im,(665,113,881,144),'バリアフリー',(53,89,123));save(im,'flower')
im=make(225,540,(175,99,66));d=ImageDraw.Draw(im);d.rectangle((8,6,216,534),fill=(144,171,92));d.line((18,7,18,531),fill=(222,232,156),width=6)
for i,ch in enumerate('無料点検受付中'):linefit(im,(127,66+i*48,195,110+i*48),ch,(176,47,50))
for i,ch in enumerate('高所点検ロボットカメラ'):linefit(im,(37,76+i*36,98,110+i*36),ch,(251,249,206))
save(im,'green_flag')
im=make(187,520,(41,106,160))
for x,txt in [(19,'水まわりリフォーム'),(95,'おまかせください')]:
 for i,ch in enumerate(txt):linefit(im,(x,30+49*i,x+51,73+49*i),ch,(232,239,229))
save(im,'blue_flag')
im=make(190,500,(235,232,218));d=ImageDraw.Draw(im);d.polygon([(0,430),(190,350),(190,500),(0,500)],fill=(103,145,204));linefit(im,(35,160,149,252),'せ',(53,107,176));linefit(im,(41,255,151,359),'る',(53,107,176));save(im,'white_flag')
im=make(485,830,(30,58,163));d=ImageDraw.Draw(im);d.rounded_rectangle((23,22,449,526),radius=12,fill=(54,65,78));d.rectangle((35,41,437,498),fill=(194,204,198))
rng=random.Random(892)
for row in range(3):
    y=51+row*151;d.rectangle((38,y,435,y+110),fill=(220,216,198))
    for col in range(10):
        x=43+39*col;co=rng.choice([(217,109,52),(211,161,54),(120,168,85),(162,181,193),(77,110,151),(213,195,133),(108,83,65)])
        d.rounded_rectangle((x+5,y+23,x+30,y+99),radius=5,fill=co,outline=(110,112,104),width=1);d.rectangle((x+10,y+12,x+24,y+24),fill=(215,218,218));d.rectangle((x+9,y+44,x+26,y+67),fill=tuple(min(255,a+30) for a in co));d.line((x+10,y+52,x+24,y+52),fill=(235,232,214),width=2)
        d.ellipse((x+11,y+112,x+23,y+122),fill=(42,63,98),outline=(235,235,225),width=2)
    d.rectangle((40,y+127,431,y+135),fill=(35,75,159))
d.rectangle((45,548,244,638),fill=(201,188,81));linefit(im,(76,567,229,626),'100円',(248,226,86));d.rectangle((322,543,436,626),fill=(49,49,51));d.ellipse((376,552,416,592),fill=(146,121,77));d.rectangle((46,684,352,741), fill=(23,34,43)); d.rectangle((55,693,344,731),fill=(89,100,108));save(im,'vending')
im=make(870,275,(223,223,201));d=ImageDraw.Draw(im);d.rectangle((0,0,869,274),outline=(96,91,85),width=11)
# 隣店の横額は意味を特定せず、観察できた線の交差・長さを写生する。
strokes=[[(38,48),(45,80),(63,78),(71,41)],[(85,42),(84,74),(98,82),(106,59),(119,48),(137,78),(153,80),(160,45)],[(37,117),(80,108),(154,99),(190,78)],[(97,94),(95,175)],[(42,137),(90,130),(137,127),(177,132)],[(75,131),(60,154),(33,171)],[(115,131),(146,153),(194,163)],[(57,186),(97,166),(149,173),(143,206)],[(91,163),(89,199)],[(115,166),(120,201)],
[(300,95),(345,72),(380,37),(415,65),(451,81),(481,91)],[(375,46),(378,195)],[(344,91),(361,79),(379,72),(397,80),(411,96)],[(310,144),(341,123),(379,108),(418,131),(470,150)],[(315,196),(345,180),(378,157),(416,179),(470,194)],
[(566,47),(657,45),(697,52),(697,79)],[(624,45),(624,96)],[(580,69),(670,66)],[(565,112),(567,95),(600,87),(643,92),(652,106),(639,129),(611,133)],[(592,106),(615,110),(603,148),(579,179)],[(625,123),(605,160),(568,197)],[(648,130),(646,160),(670,184),(701,191),(736,186)],[(668,107),(665,157)],[(690,104),(690,143),(700,156)]]
for pts in strokes:d.line(path([(30+x*1.06,22+y*1.05) for x,y in pts]), fill=(40,39,45),width=10,joint='curve')
save(im,'neighbor_board')
for name,w,h in [('window',384,256),('windowwarm',384,256),('tile',320,320)]:
 im=make(w,h,(150,152,145)); d=ImageDraw.Draw(im); rng=random.Random(4)
 if name=='tile':
    for j in range(8):
     for i in range(16):
      a=rng.randint(-6,6);d.rectangle((i*20+1,j*40+1,i*20+18,j*40+38),fill=(170+a,146+a,117+a))
 else:
    cool=name=='window'
    for x in range(w):
     val=math.cos(x/4.1)*5+2*math.sin(x/39)+rng.uniform(-4,4); base=(101,129,132) if cool else (127,112,100); col=tuple(round(c+val) for c in base);d.line((x,0,x,h),fill=col)
    d.rectangle((1,1,w-2,h-2),outline=(53,57,58),width=7)
 save(im,name)
im=make(380,250,(121,79,68));d=ImageDraw.Draw(im)
for j in range(5):
 for i in range(10):
    x=i*38;y=j*50;c=random.Random(i+j*71).randint(-8,8);d.rectangle((x,y,x+37,y+48),fill=(142+c,89+c,79+c));d.line((x+3,y+2,x+4,y+47),fill=(178+c,122+c,108+c),width=6);d.line((x+32,y+1,x+32,y+46),fill=(105,67,64),width=4);d.line((x,y+48,x+37,y+48),fill=(87,63,63),width=3)
save(im,'roof_tile')
im=make(600,230,(75,87,83));linefit(im,(20,18,282,82),'営業スタッフ',(239,236,222));linefit(im,(320,18,578,82),'職人・大工',(239,236,222));linefit(im,(134,103,464,202),'募集中',(241,236,221));save(im,'recruit')
im=make(187,520,(41,106,160))
for x,txt in [(12,'水まわりリフォームで'),(97,'あなたらしい暮らし。')]:
 for i,ch in enumerate(txt):linefit(im,(x,52+38*i,x+49,86+38*i),ch,(237,241,230))
linefit(im,(8,464,179,480),'Takara standard',(230,235,231));linefit(im,(13,483,174,509),'パートナーショップ',(230,235,231));save(im,'blue_flag')
im=make(190,500,(235,232,218));d=ImageDraw.Draw(im)
for pts,clr in [([(0,29),(46,43),(73,25),(116,30),(162,13)],(67,105,157)), ([(38,151),(74,158),(113,145),(136,170)],(69,108,169)), ([(45,207),(94,196),(91,250),(106,261),(139,251)],(65,99,164)), ([(12,347),(54,323),(126,312),(159,328)],(86,122,180))]:
 d.line(path(pts),fill=clr,width=15)
d.polygon([(0,430),(190,350),(190,500),(0,500)],fill=(103,145,204));save(im,'white_flag')
im=make(512,256,(175,171,159));d=ImageDraw.Draw(im);rng=random.Random(112)
for j in range(5):
 for i in range(-1,8):
  x=i*76+(j%2)*38;y=j*49
  c=rng.choice([(138,85,61),(159,113,78),(209,203,187),(187,184,169),(161,151,136)])
  d.rectangle((x+3,y+3,x+73,y+46),fill=c)
  for n in range(140):
   xx=x+rng.randint(4,72);yy=y+rng.randint(4,45);lum=rng.randrange(-15,16);d.point((xx,yy),fill=tuple(a+lum for a in c))
save(im,'planter')
im=Image.new('RGBA',(320,384));d=ImageDraw.Draw(im);rng=random.Random(13)
for i in range(65):
 bx=159+rng.gauss(0,14);by=378;ex=abs(160+(rng.random()-.5)*300);ey=28+rng.random()*225;d.line((bx,by,ex,ey),fill=(78,71,45,255),width=2)
 for j in range(35):
  t=.24+.76*rng.random();x=bx+(ex-bx)*t+rng.gauss(0,8);y=by+(ey-by)*t+rng.gauss(0,11);co=rng.choice([(75,112,53),(79,120,57),(117,145,68),(87,120,60),(58,100,52),(143,155,79),(55,92,47)])
  d.ellipse((x-3.5,y-4,x+4,y+4.5),fill=(*co,255))
save(im,'plant')
# 店の奥のガラス戸。ボール状の照明、木枠、ひさしの影、道に並ぶ鉢は別の立体。
im=make(520,300,(63,59,53));d=ImageDraw.Draw(im)
for j in range(4):
 x=j*130; d.rectangle((x+7,12,x+123,287),fill=(79+j*3,79+j*3,71));d.rectangle((x+13,29,x+116,122),fill=(110+j*4,117+j*2,106))
 for i in range(3):d.line((x+12,159+i*33,x+115,162+i*33),fill=(119,104,87),width=5)
 d.rectangle((x+62,178,x+69,210),fill=(146,143,128))
save(im,'shopfront')
im=make(780,310,(233,224,193));d=ImageDraw.Draw(im);rng=random.Random(16)
# 山の緑と花弁は自作。市松の読み取り模様はコードとして機能する情報を持たせない。
d.rectangle((4,5,549,272),fill=(215,160,78));d.polygon([(4,112),(76,97),(153,101),(239,73),(314,101),(391,72),(492,82),(549,99),(549,273),(4,273)],fill=(85,109,68));d.polygon([(4,191),(112,143),(173,154),(254,123),(337,139),(437,110),(549,124),(549,273),(4,273)],fill=(50,89,61))
for i in range(950):
 x=rng.randrange(8,545);y=rng.randrange(155,271);d.ellipse((x,y,x+4,y+4),fill=rng.choice([(55,104,58),(88,111,62),(91,127,70)]))
for j in range(28):
 angle=j*math.pi/14
 points=[]
 for k in range(22):
  a=k*math.tau/22;rad=72+35*math.cos(a);side=12*math.sin(a)
  points.append((284+rad*math.cos(angle)-side*math.sin(angle),171+rad*math.sin(angle)+side*math.cos(angle)))
 d.polygon(points,fill=rng.choice([(244,199,63),(248,206,50),(239,182,48),(248,214,73)]))
d.ellipse((242,130,326,213),fill=(102,62,39))
for i in range(520):
 x=rng.randrange(243,326);y=rng.randrange(131,213)
 if (x-284)**2+(y-171)**2<1520:d.point((x,y),fill=(156,105+rng.randrange(25),55))
linefit(im,(48,22,462,88),'サンペイント',(250,241,216));linefit(im,(53,27,457,84),'サンペイント',(190,56,49))
d.rectangle((482,204,533,255),fill=(236,227,207))
for y in range(14):
 for x in range(14):
  if rng.random()<.48:d.rectangle((485+3*x,207+3*y,487+3*x,209+3*y),fill=(56,60,51))
d.rectangle((550,8,772,302),fill=(230,229,206));linefit(im,(566,42,759,74),'外壁　内装',(48,87,139));linefit(im,(565,96,758,126),'バリアフリー',(48,87,139));d.rectangle((558,139,767,190),fill=(241,205,55));save(im,'flower')
im=make(256,540,(39,64,158));d=ImageDraw.Draw(im);linefit(im,(29,56,224,118),'Asahi',(245,242,224));linefit(im,(41,126,219,153),'アサヒ飲料',(240,237,216));d.rectangle((16,193,242,287),fill=(117,151,116));linefit(im,(34,213,226,279),'100円',(246,225,111));save(im,'vending_side')
