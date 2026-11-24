"""セルフR246ハタノの表示を図形・文字で描く。参照写真は一切読み込まない。"""
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DEST = Path(__file__).resolve().parent
REG = '/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc'
BOLD = '/System/Library/Fonts/ヒラギノ角ゴシック W8.ttc'
RED = '#bd182b'
WHITE = '#f5f2e8'
NAVY = '#424e5d'
SILVER = '#d7d9d6'
YELLOW = '#f6ac1b'
BLACK = '#1c1f24'
LANCZOS = Image.Resampling.LANCZOS

def label(im, box, text, color, font=BOLD):
    f = ImageFont.truetype(font, 160)
    left,top,right,bottom = f.getbbox(text)
    mask = Image.new('L', (right-left+2, bottom-top+2))
    ImageDraw.Draw(mask).text((1-left,1-top), text, font=f, fill=255)
    x,y,r,b = [round(v) for v in box]
    im.paste(color,(x,y,r,b),mask.resize((r-x,b-y),LANCZOS))

def save(im, name, width=None):
    if width:
        im=im.resize((width, round(im.height*width/im.width)), LANCZOS)
    im.save(DEST/(name+'.png'), optimize=True)

def profile(size):
    """横顔の輪郭と三本の髪、抜いた三角の目。100四方の描画座標。"""
    k=6
    im=Image.new('RGBA',(100*k,100*k))
    def path(d, parts, fill):
        p=[parts[0]]
        for segment in parts[1:]:
            if len(segment)==2:
                p.append(segment)
            else:
                x0,y0=p[-1]
                ax,ay,bx,by,x1,y1=segment
                for i in range(1,17):
                    t=i/16; s=1-t
                    p.append((s**3*x0+3*s*s*t*ax+3*s*t*t*bx+t**3*x1,
                              s**3*y0+3*s*s*t*ay+3*s*t*t*by+t**3*y1))
        d.polygon([(round(x*k),round(y*k)) for x,y in p],fill=fill)
    d=ImageDraw.Draw(im)
    path(d,[(5,56),(12,49,14,45,17,37),(19,30,22,20,30,16),(36,13,42,13,48,14),
            (62,14,80,13,98,10),(92,23),(77,25,63,21,50,22),(43,22,38,23,34,26),
            (36,31),(42,28,49,27,60,27),(74,27,81,28,88,28),(83,38),(72,39,59,35,51,37),
            (46,37,41,38,38,40),(39,46),(45,44,50,43,57,43),(64,43,72,45,79,45),
            (73,56),(63,54,51,52,42,54),(42,61),(50,59,61,60,69,62),(52,88),
            (44,82,36,80,27,81),(20,82,16,84,13,83),(11,82,12,79,12,76),(10,75),(11,72),
            (9,71),(10,68),(8,66,8,63,9,61),(4,60),(4,58,4,57,5,56)],RED)
    path(d,[(18,40),(31,40),(21,51)],'#fcf7e7')
    path(d,[(20,42),(27,42),(22,46)],RED)
    return im.resize(size,LANCZOS)

def word():
    """丸い輪郭をもつ一階建てのaと、apolloからstationへ変わる線幅。"""
    im=Image.new('RGBA',(680,104))
    d=ImageDraw.Draw(im)
    def ring(x,thick):
        d.ellipse((x,31,x+57,88),fill=RED)
        d.ellipse((x+thick,31+thick,x+57-thick,88-thick),fill=(0,0,0,0))
    ring(2,12); d.rectangle((48,32,59,87),fill=RED)
    ring(68,12); d.rectangle((68,33,79,103),fill=RED)
    ring(134,12)
    for x in [201,224]:d.rectangle((x,15,x+12,87),fill=RED)
    ring(247,12)
    # s は小さな曲線を描き、右下がりの中央線で結ぶ。
    label(im,(308,30,355,90),'s',RED,font='/System/Library/Fonts/Helvetica.ttc')
    for x in [360,466]:
        d.rounded_rectangle((x+9,16,x+16,86),3,fill=RED)
        d.rectangle((x,33,x+32,39),fill=RED)
        d.arc((x+9,62,x+41,88),80,180,fill=RED,width=7)
    ring(399,7);d.rectangle((451,32,457,88),fill=RED)
    d.rectangle((507,32,513,88),fill=RED);d.ellipse((506,15,515,24),fill=RED)
    ring(525,7)
    d.line((595,87,595,32),fill=RED,width=7)
    d.arc((593,31,646,83),180,360,fill=RED,width=7)
    d.rectangle((641,54,647,88),fill=RED)
    return im.crop(im.getbbox())

def fit(im, icon, box):
    x,y,r,b=box
    tile=icon.resize((r-x,b-y),LANCZOS)
    im.paste(tile, (x,y),tile)

def emblem():
    im=Image.new('RGB',(500,540),SILVER);d=ImageDraw.Draw(im)
    d.rectangle((13,13,486,526),fill='#dfe1e0')
    d.rectangle((33,256,465,496),fill='#798a9e')
    icon=profile((397,366))
    # 紺の背景が赤いあごに接するところは白く縁取られる。
    white=Image.new('RGBA',icon.size,WHITE);white.putalpha(icon.getchannel('A'))
    im.paste(white,(54,106),white);im.paste(icon,(52,99),icon)
    for x,y in [(20,23),(479,23),(20,513),(479,513)]:d.ellipse((x-1,y-1,x+1,y+1),fill='#8e999e')
    save(im,'mark',384)
    im=Image.new('RGB',(700,174),NAVY);d=ImageDraw.Draw(im)
    d.rectangle((3,3,696,170),outline='#adb3b6',width=4)
    label(im,(141,34,558,144),'セルフ','#f7f6f0')
    save(im,'self',512)

def fascia(kind):
    w=3072;h=138
    im=Image.new('RGB',(w,h),'#cdd1d1');d=ImageDraw.Draw(im)
    d.rectangle((1,8,w-2,h-10),fill='#eceeeb')
    d.line((0,5,w,5),fill='#b3bbbc',width=3)
    d.line((0,h-8,w,h-8),fill='#9fa8ab',width=4)
    stop={'word':2055,'mark':2861,'plain':3040,'kerosene':2400}[kind]
    d.rectangle((24,28,stop+4,98),fill='#c1c4c1')
    stops=[(0,(250,175,48)),(.39,(251,159,48)),(.67,(239,102,58)),(1,(201,26,48))]
    for x in range(27,stop):
        t=(x-27)/(stop-27)
        a,b=next((a,b) for a,b in zip(stops,stops[1:]) if a[0]<=t<=b[0])
        ff=(t-a[0])/(b[0]-a[0])
        d.line((x,30,x,94),fill=tuple(round(u+(v-u)*ff) for u,v in zip(a[1],b[1])))
    if kind!='plain':
        sx=stop+35
        d.rectangle((sx,10,w-10,h-9),fill='#c2c9c8')
        d.rectangle((sx+6,17,w-15,h-15),fill='#eeeeeb')
        if kind=='word':fit(im,word(),(sx+26,30,w-48,h-27))
        elif kind=='kerosene':label(im,(sx+65,27,w-56,h-22),'灯油',RED)
        else:fit(im,profile((96,88)),(sx+34,25,w-45,h-27))
    save(im,'fascia_'+kind)

SEGMENTS={'0':'ab cdef'.replace(' ',''),'1':'bc','2':'abdeg','3':'abcdg','4':'bcfg',
          '5':'acdfg','6':'acdefg','7':'abc','8':'abcdefg','9':'abcdfg'}
def seven_digits(im, box, string, color):
    x,y,r,b=box
    h=b-y;gap=h*.058
    dw=(r-x-(len(string)-1)*gap)/len(string)
    bar=.17
    horizontal=[(.07,0),(.91,0),(1-bar,.075),(.18,.075)]
    def points(key):
        if key in 'adg':
            if key=='a':return horizontal
            if key=='g':return [(0,.5),(.14,.465),(.86,.465),(.99,.5),(.85,.535),(.15,.535)]
            return [(xx,1-yy) for xx,yy in horizontal]
        top=[(.022,.018),(.145,.086),(.145,.437),(.037,.488),(.015,.463)]
        return [(1-xx if key in 'bc' else xx,1-yy if key in 'ce' else yy) for xx,yy in top]
    d=ImageDraw.Draw(im)
    for i,digit in enumerate(string):
        for seg in SEGMENTS[digit]:
            d.polygon([(x+i*(dw+gap)+a*dw,y+c*h) for a,c in points(seg)],fill=color)

def badges(im,x,y,size):
    d=ImageDraw.Draw(im)
    for j,c in enumerate(('#c74433','#db9b48','#bd3b48')):
        xx=round(x+(j%2)*size*.96);yy=round(y+(j//2)*size*.94)
        d.rounded_rectangle((xx,yy,xx+size,yy+size),3,fill='#ebe4de')
        d.ellipse((xx+size*.2,yy+size*.14,xx+size*.78,yy+size*.77),fill=c)
        d.ellipse((xx+size*.36,yy+size*.31,xx+size*.63,yy+size*.55),fill='#faf5e3')

def prices():
    im=Image.new('RGB',(500,650),NAVY);d=ImageDraw.Draw(im)
    d.rectangle((0,0,499,649),outline='#a1a8ac',width=8)
    label(im,(39,41,238,75),'レギュラー','#eeeadb')
    label(im,(256,47,319,74),'¥/L','#eeeadb',REG)
    d.rectangle((25,98,474,265),fill='#251e24')
    badges(im,98,187,20)
    seven_digits(im,(229,109,466,252),'165','#ff514c')
    for j,(name,price) in enumerate([('ハイオク','175'),('軽　油','136')]):
        y=307+j*157
        label(im,(30,y+14,194,y+48),name,'#e8e7de')
        label(im,(138,y+60,194,y+83),'¥/L','#e8e7de',REG)
        d.rectangle((202,y,474,y+111),fill='#241d23')
        badges(im,217,y+50,16)
        seven_digits(im,(296,y+5,467,y+102),price,'#ff514c')
    save(im,'prices',460)
    
def pump():
    w,h=520,800
    im=Image.new('RGB',(w,h),'#d9dddd');d=ImageDraw.Draw(im)
    d.rounded_rectangle((3,3,w-4,h-3),18,outline='#a1abad',width=6)
    d.rectangle((30,72,490,215),fill='#4c5050')
    d.rectangle((39,87,480,203),fill='#bfc4b9')
    d.rectangle((37,161,481,207),fill='#d1d3c7')
    fit(im,word(),(218,23,334,44))
    d.rectangle((41,229,478,527),fill='#adb6b4')
    d.rectangle((50,237,470,515),fill='#d9dacf')
    d.rectangle((176,275,324,365),fill='#c0c5b8')
    for x0,y0,x1,y1 in [(189,283,250,304),(189,319,250,341),(273,284,314,340)]:
        d.rectangle((x0-3,y0-3,x1+3,y1+3),fill='#9aa197')
        d.rectangle((x0,y0,x1,y1),fill='#233d36')
        for yy in range(y0+4,y1-2,4):d.line((x0+3,yy,x1-3,yy),fill='#344a3e',width=1)
    d.rectangle((66,329,122,364),fill=YELLOW);label(im,(87,333,107,362),'1','#443929')
    d.rectangle((55,387,412,502),fill='#677275')
    for box,col in [((61,393,134,497),'#eee4da'),((146,395,254,484),'#28373e'),
                    ((156,405,246,467),'#6f7e80'),((264,396,320,495),'#616976'),
                    ((330,396,402,492),'#d6dbcb'),((427,454,458,486),'#20292b')]:
        d.rectangle(box, fill=col)
    for i,col in enumerate(('#edc157','#dc7240','#939ab9','#bd4f6a','#6891aa')):
        d.rectangle((65,398+i*18,128,409+i*18),fill=col)
    for row in range(4):
        for col in range(3):
            x=272+col*13;y=407+row*15
            d.rectangle((x,y,x+9,y+8),fill='#cdc7ab')
    d.rectangle((337,406,394,433),fill='#3b5591')
    d.rectangle((44,522,476,653),fill='#26292e')
    for x,col in [(87,'#bc2c31'),(248,'#e9aa27'),(404,'#366c58')]:
        d.rounded_rectangle((x-30,528,x+29,645),13,fill='#131b20')
        d.rounded_rectangle((x-14,551,x+12,621),8,fill=col)
        d.rectangle((x-7,597,x+4,623),fill='#383c3c')
    d.rectangle((129,580,200,649),fill='#dbe1e4')
    d.rectangle((288,579,361,649),fill='#d4dbdd')
    d.rectangle((300,590,350,610),fill='#334a51')
    d.rectangle((135,587,194,595),fill='#b65259')
    d.ellipse((327,530,358,561),fill='#c8bec0');d.ellipse((331,534,355,558),fill='#792b43')
    d.rectangle((36,658,484,786),fill='#b72429')
    for x in (43,165,342,475):d.line((x,659,x,782),fill='#7d3232',width=3)
    wm=word(); plain=Image.new('RGBA',wm.size,'#fff5e4');plain.putalpha(wm.getchannel('A'))
    fit(im,plain,(281,703,453,731))
    d.rectangle((31,786,489,799),fill='#383c40')
    save(im,'pump',416)

def member():
    im=Image.new('RGB',(340,575),'#8b969a');d=ImageDraw.Draw(im)
    d.rectangle((13,15,327,128),fill='#404452')
    label(im,(23,30,318,104),'現金会員',WHITE)
    for i,(text,number) in enumerate([('レギュラー','165'),('ハイオク','175'),('軽　油','136'),('灯　油','2106')]):
        y=142+104*i
        d.rectangle((13,y,326,y+92),fill=NAVY)
        d.rectangle((164,y+1,326,y+91),fill='#bda85e')
        label(im,(23,y+27,155,y+68),text,WHITE)
        seven_digits(im,(172,y+13,319,y+79),number,'#443e35')
    save(im,'member')
    # 国道西側から見える別の現金会員板の数字は逆光で読めない。
    for i in range(4):
        y=142+104*i
        d.rectangle((164,y+1,326,y+91), fill='#bda85e')
    save(im,'member_unreadable')

def wall():
    im=Image.new('RGB',(452,480),'#efab49');d=ImageDraw.Draw(im)
    d.rectangle((0,0,451,479),outline='#c4c4b9',width=6)
    d.rectangle((318,4,447,475),fill='#f0eee9')
    label(im,(14,45,304,116),'レギュラー',WHITE)
    label(im,(17,49,301,112),'レギュラー',RED)
    seven_digits(im,(26,144,291,369),'169','#2c3031')
    badges(im,21,402,19)
    label(im,(70,400,223,438),'現金会員',WHITE)
    label(im,(239,428,300,451),'円/ℓ',WHITE,REG)
    for i,tx in enumerate(['セ','ル','フ','24','H']):
        label(im,(335,12+i*92,431,91+i*92),tx,RED)
    save(im,'wall_price')

def flag():
    im=Image.new('RGB',(264,850),'#e83244');d=ImageDraw.Draw(im)
    d.polygon([(0,0),(264,0),(264,167),(0,141)],fill='#fcfaf0')
    d.polygon([(0,769),(264,787),(264,850),(0,850)],fill='#f2efdf')
    wm=word()
    # a! は上半分の白場に印刷した丸いaと感嘆符。
    icon=wm.crop((0,15,61,77))
    fit(im,icon,(29,22,161,129))
    d.polygon([(189,26),(228,23),(215,98),(190,98)],fill=RED)
    d.rectangle((188,105,212,127),fill=RED)
    for i in range(25):
        x=(i*47+13)%260;y=174+(i*117)%569;r=4+i%7
        if 54<x<206 and 187<y<709:continue
        d.polygon([(x-r,y+2),(x-2,y-r),(x+r,y-2),(x+4,y+r)],fill='#f7bd44')
    for x,y,tx in [(146,200,'目'),(146,252,'指'),(146,304,'せ'),(146,356,'!!')]:
        label(im,(x,y,x+62,y+49),tx,WHITE)
    for i,tx in enumerate('ゴールドランク'):
        if tx=='ー': d.rounded_rectangle((83,285+i*54,90,327+i*54),3,fill=WHITE)
        else:label(im,(61,278+i*54,120,330+i*54),tx,WHITE)
    label(im,(68,665,120,709),'!!',WHITE)
    for x,c in [(28,'#9b5834'),(96,'#c9c9c0'),(161,'#d0ad60')]:
        d.rounded_rectangle((x,733,x+47,780),radius=5,fill=c)
    fit(im,wm,(17,795,244,830))
    save(im,'flag')

def menu():
    im=Image.new('RGB',(580,400),'#e7e8e6');d=ImageDraw.Draw(im)
    d.rectangle((8,7,570,391),fill='#17539b')
    label(im,(26,19,455,54),'ドライブスルー洗車',WHITE)
    for j in range(3):
        x=24+182*j
        d.rectangle((x,69,x+171,134),fill=('#e78f2a','#e8a143','#ee9532')[j])
        for k in range(5):
            d.rectangle((x+6+30*k,78+(k%2)*9,x+30*k+24,96+(k%2)*9),fill=('#ffcb46','#c65a30')[k%2])
    for j in range(2):
        for i in range(3):
            x=23+181*i;y=146+j*99
            d.rectangle((x,y,x+173,y+93),fill='#eaece6')
            d.rectangle((x+4,y+6,x+166,y+19),fill=('#a27587','#5997ad','#637297')[(i+j)%3])
            # 小さな洗車コース写真の代わりに、自作の車のシルエットを色面で示す。
            d.rectangle((x+4,y+32,x+87,y+73),fill='#a3bdc8')
            d.polygon([(x+8,y+64),(x+19,y+59),(x+33,y+46),(x+56,y+44),(x+73,y+56),(x+82,y+61),(x+81,y+70),(x+9,y+70)],fill='#475c73')
            for cx in (x+23,x+70):d.ellipse((cx-6,y+65,cx+5,y+76),fill='#262e36')
            d.rectangle((x+97,y+57,x+163,y+77),fill='#e9a13b')
    d.rectangle((22,352,556,376),fill='#589985')
    save(im,'menu')

def entry(name, arrow):
    im=Image.new('RGB',(320,400),WHITE);d=ImageDraw.Draw(im)
    d.rectangle((5,5,314,394),outline='#c0c3be',width=5)
    label(im,(45,49,275,162),name,RED)
    pts=[(37,254),(180,254),(180,203),(274,274),(180,350),(180,298),(37,298)]
    if arrow=='left':pts=[(320-x,y) for x,y in pts]
    d.polygon(pts,fill=RED);save(im,name.lower()+('_left' if arrow=='left' else ''))

def kerosene():
    im=Image.new('RGB',(480,222),'#e7e6d8');d=ImageDraw.Draw(im)
    d.rectangle((4,4,475,217),outline='#b7b6ae',width=4)
    label(im,(105,21,457,77),'セルフ灯油','#af432a')
    d.line((27,86,453,86),fill='#a24c30',width=4)
    label(im,(78,104,382,200),'2106','#181e20',REG)
    label(im,(395,117,463,176),'¥/','#222627',REG)
    save(im,'kerosene',400)

def police():
    im=Image.new('RGB',(80,400),'#14509a');d=ImageDraw.Draw(im)
    pts=[]
    for i in range(24):
        t=i*math.pi/12; r=24 if i%2==0 else 17
        pts.append((40+math.sin(t)*r,40-math.cos(t)*r))
    d.polygon(pts,fill='#f3efcf');d.ellipse((34,34,46,46),fill='#809ec2')
    for i,s in enumerate('警察官立寄所'):
        label(im,(30,72+i*51,72,116+i*51),s,WHITE)
    # 縦の英字は判読できる冒頭だけ残す。
    side=Image.new('RGB',(84,17),'#14509a')
    label(side,(1,1,83,16),'POLICE',WHITE,REG)
    side=side.rotate(-90,expand=True)
    im.paste(side,(5,83))
    save(im,'police')

def wash_finish():
    im=Image.new('RGB',(580,365),'#48a1cf');d=ImageDraw.Draw(im)
    d.rectangle((2,2,577,362),outline='#dadbd2',width=10)
    label(im,(33,36,277,86),'洗車仕上げ',WHITE)
    label(im,(32,119,467,155),'・マットクリーナー　無料',WHITE,REG)
    label(im,(32,182,487,221),'・掃除機　¥100/5分',WHITE,REG)
    for i,length in enumerate([478,432,466,361]):d.line((40,260+i*15,length,260+i*15),fill='#c8dfde',width=2)
    save(im,'wash_finish',460)

def vending():
    im=Image.new('RGB',(290,500),'#edeeea');d=ImageDraw.Draw(im)
    d.rectangle((8,7,281,491),outline='#b0b6b7',width=5)
    colors=['#e8cf76','#5f90a0','#6ca465','#a2644d','#e8b254','#bebbc0','#408aba']
    for r in range(3):
        y=37+r*64
        d.rectangle((15,y,273,y+59),fill='#c1cbc6')
        for i in range(10):
            x=21+25*i
            d.rounded_rectangle((x,y+12,x+13,y+43),3,fill=colors[(r*4+i*3)%7])
            d.rectangle((x+2,y+7,x+11,y+12),fill='#e7e4d6')
            d.rectangle((x+1,y+26,x+12,y+32),fill=colors[(r+i*2+1)%7])
            d.rectangle((x,y+47,x+15,y+52),fill='#a49773')
    d.rectangle((16,238,203,309),fill='#dbe3df');d.rectangle((27,252,183,300),fill='#9eb0ba')
    d.rectangle((219,240,269,302),fill='#182e31');d.ellipse((225,246,248,270),fill='#487458')
    d.rectangle((38,374,246,430),fill='#bbc6c5');d.rectangle((47,380,236,414),fill='#6b7171')
    save(im,'vending',240)

def terminal():
    im=Image.new('RGB',(288,436),'#d8dddc');d=ImageDraw.Draw(im)
    d.rectangle((11,8,276,417),fill='#eee8cd',outline='#909995',width=6)
    d.rectangle((26,57,260,244),fill='#dbbf69')
    d.rectangle((37,95,248,142),fill='#d88551');d.rectangle((41,147,243,217),fill='#c84d3a')
    d.rectangle((33,262,252,357),fill='#d4d4bd')
    d.rectangle((44,276,151,338),fill='#72887f')
    for i in range(3):
        for j in range(3):
            x=169+i*23;y=280+j*18
            d.rectangle((x,y,x+17,y+12),fill='#a5aaa3')
    d.rectangle((61,375,231,382),fill='#5e6665')
    save(im,'terminal',240)

def stand():
    im=Image.new('RGB',(256,436),'#f4f2e6');d=ImageDraw.Draw(im)
    fit(im,word(),(34,22,224,52))
    for i in range(213):
        f=i/212
        d.line((22+i,66,22+i,86),fill=(239,int(172-134*f),int(40+10*f)))
    for i,(text,col) in enumerate([('セルフサービス','#3a504c'),('レギュラー','#b72b37'),('ハイオク','#d9a230'),('軽油','#4b893e')]):
        y=110+i*76
        d.rectangle((22,y,233,y+63),fill=col)
        label(im,(43,y+19,207,y+47),text,WHITE)
    save(im,'stand',210)

def poster():
    im=Image.new('RGB',(250,340),'#d84443');d=ImageDraw.Draw(im)
    d.rectangle((3,4,246,335),outline='#e4e4d5',width=7)
    d.rectangle((16,19,226,58),fill='#f4e9c9')
    for i,c in enumerate(('#dfa34f','#819e97','#ecd3a8')):
        x=25+i*62;y=110-i*13
        d.rounded_rectangle((x,y,x+62,y+75),radius=6,fill=c)
        d.rectangle((x+4,y+8,x+58,y+18),fill='#e7e3d3')
    d.rectangle((14,245,233,307),fill='#e4dfcb')
    for i in range(3):
        d.line((28,262+i*11,203-i*22,262+i*11), fill='#b9aca0', width=2)
    save(im,'poster',210)

def main():
    emblem();prices();pump()
    for kind in ('plain','word','mark','kerosene'):fascia(kind)
    member();wall();flag();menu()
    entry('IN','right');entry('IN','left');entry('OUT','right')
    kerosene();police();wash_finish();vending();terminal();stand();poster()

if __name__=='__main__':main()
