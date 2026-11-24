"""実写を使わず、外壁、窓、金属設備の原画を描く。"""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter,ImageFont
import numpy as np
import math
out=Path(__file__).resolve().parent/'artwork'
rng=np.random.default_rng(625)
def save(im,name): im.save(out/(name+'.png'),optimize=True)
def tile(name,base,pitch_x,pitch_y,variation,stagger=0,speck=3):
 w=h=512; y,x=np.indices((h,w));r=y//pitch_y;c=(x+(r%2)*stagger)//pitch_x
 patches=rng.normal(0,variation,(h//pitch_y+1,w//pitch_x+3))
 value=patches[r,c]+rng.normal(0,speck,(h,w))
 lx=(x+(r%2)*stagger)%pitch_x;ly=y%pitch_y
 value[(lx==0)|(ly==0)]-=18;value[(lx==1)|(ly==1)]+=4
 arr=np.clip(np.array(base)+value[:,:,None],0,255).astype('uint8')
 save(Image.fromarray(arr),name)
tile('brown_mosaic',(142,109,94),12,8,25,4,7)
tile('grey_brown_tile',(108,101,99),32,10,5,16,3)
tile('white_ceramic',(215,217,213),32,32,2,0,2)
tile('roof_tiles',(103,98,94),32,32,8,16,3)
def frame(d,q,c,n=1):d.rectangle(q,outline=c,width=n)
def window(name,body,curtain,transom=False,silver=True):
 w,h=384,384; yy,xx=np.indices((h,w));c=np.zeros((h,w,3))+np.array(body)
 # カーテンの縦ひだと、空・地面を反射するガラスの明暗。窓ごとに開き幅を変える。
 noise=rng.normal(0,2,(h,w));wave=6*np.sin(xx/5.5)+3*np.sin(xx/2.6)
 value=(1-yy/h)*13+noise
 mask=(xx<curtain[0]*w)|(xx>curtain[1]*w)
 c+=value[:,:,None];c[mask]+=np.stack([wave+21,wave+18,wave+13],axis=-1)[mask]
 c[:,:,2]+=4*np.sin(yy/40);im=Image.fromarray(np.clip(c,0,255).astype('uint8'));d=ImageDraw.Draw(im)
 rim='#c1c1b9' if silver else '#655e56';ed='#707772' if silver else '#494643'
 d.polygon([(5,270),(80,239),(120,258),(209,215),(280,253),(380,233),(380,278),(7,310)],fill=tuple(np.array(body)+2))
 frame(d,(1,1,w-2,h-2),'#33393a',6);frame(d,(7,6,w-8,h-8),rim,6);frame(d,(14,13,w-15,h-15),ed,4)
 d.rectangle((w//2-4,7,w//2+4,h-9),fill=rim);d.line((w//2+4,9,w//2+4,h-8),fill=ed,width=2)
 d.line((16,h-18,w-14,h-18),fill='#a2a6a1',width=2)
 if transom:d.rectangle((9,70,w-9,77),fill=rim)
 save(im,name)
window('sash_curtain',(66,78,80),(.32,.71))
window('sash_lace',(90,96,98),(.55,.79))
window('sash_smoke',(51,65,73),(.09,.85),silver=False)
window('white_transom',(56,74,72),(.04,.96),True)
im=Image.new('RGB',(384,256),'#c6c7c1');d=ImageDraw.Draw(im);d.rounded_rectangle((2,3,380,250),radius=14,outline='#90958e',width=5)
d.ellipse((28,18,244,234),fill='#525956',outline='#d8d9d2',width=4)
for i in range(20,108,7): d.ellipse((136-i,126-i,136+i,126+i),outline='#a5aaa2',width=2)
for an in range(0,360,18):
 t=math.radians(an);d.line((136,126,136+103*math.cos(t),126+103*math.sin(t)),fill='#92988f',width=3)
d.ellipse((113,103,159,149),fill='#737971')
for y in range(38,209,8):d.line((277,y,352,y),fill='#9da49d',width=2)
save(im,'condenser')
im=Image.new('RGB',(512,512),'#67665f');d=ImageDraw.Draw(im)
for y in range(0,512,9):d.rectangle((0,y,511,y+2),fill='#53534d');d.line((0,y+3,511,y+3),fill='#898880')
save(im,'shutter')
im=Image.new('RGB',(384,256),'#748a90');d=ImageDraw.Draw(im)
for y in range(256):d.line((0,y,384,y),fill=(96+y//10,120+y//15,130+y//17))
for x in [3,128,255,381]:d.line((x,0,x,255),fill='#393d39',width=5)
d.rectangle((0,2,383,252),outline='#393d39',width=5);d.line((0,32,383,32),fill='#626664',width=2);save(im,'smoked_railing')
im=Image.new('RGB',(384,512),'#726461'); d=ImageDraw.Draw(im)
font=lambda n:ImageFont.truetype('/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc',n)
for y,word,n in [(48,'Nisshin',51),(120,'パレステージ',42),(188,'秦 野',58)]:d.text((192,y),word,font=font(n),anchor='mt',fill='#eae6d5',stroke_width=1,stroke_fill='#9c9e93')
save(im,'tower_name')
# 店先のガラスの向こうに見える照明・陳列棚。商品の文字は判読できない。
for j in range(3):
    w,h=384,512;im=Image.new('RGB',(w,h),'#354345');d=ImageDraw.Draw(im)
    d.polygon([(0,0),(w,0),(w,95),(0,131)],fill='#544d41')
    for i in range(5):
        x=i*93+15;d.rounded_rectangle((x,26+(i%2)*14,x+39,31+(i%2)*14),3,fill='#e6cf92')
        d.ellipse((x+14,75,x+27,78),fill='#e9c584')
    for row in range(4):
        y=162+row*69
        d.rectangle((11,y+36,352,y+43),fill='#a49b82')
        for i in range(13):
            x=i*26+13+rng.integers(-2,3); hh=rng.integers(15,34)
            color=['#8f6c5d','#809285','#c3aa86','#a68b77','#c1b5a1','#816e76','#768e92'][rng.integers(7)]
            d.rounded_rectangle((x,y+35-hh,x+17,y+35),3,fill=color)
            if i%3:d.rectangle((x+2,y+23,x+15,y+26),fill='#cec3aa')
    glaze=Image.new('RGBA',im.size,(0,0,0,0));gd=ImageDraw.Draw(glaze)
    gd.polygon([(0,167),(65,146),(144,172),(244,116),(384,123),(384,203),(0,254)],fill=(107,149,166,92))
    im=Image.alpha_composite(im.convert('RGBA'),glaze).convert('RGB');d=ImageDraw.Draw(im)
    frame(d,(1,1,382,510),'#60534b',9);d.line((193,2,193,510),fill='#867466',width=5)
    if j==1:d.rectangle((221,198,308,291),fill='#b4b9ab');d.rectangle((229,208,301,228),fill='#9c6757')
    save(im,'shopglass'+str(j))
im=Image.open(out/'white_transom.png');d=ImageDraw.Draw(im)
for i,(x,c) in enumerate([(28,'#e2c7b4'),(95,'#92b0b0'),(209,'#d5b9c4'),(270,'#c0af63')]):
    d.rectangle((x,96,x+40,289-i*13),fill=c)
    for y in range(114,246-i*13,15):d.line((x+8,y,x+31,y),fill='#71838a',width=2)
save(im,'office_posters')
im=Image.new('RGB',(256,384),'#dddfdb');d=ImageDraw.Draw(im)
d.rectangle((20,16,236,196),fill='#8a9ca3')
for row in range(3):
 for i in range(8):
    x=26+25*i;y=26+55*row
    d.rounded_rectangle((x,y+4,x+14,y+34),3,fill=['#a2604e','#ded8b2','#547794','#75895c'][(i+row)%4])
    d.line((x,y+18,x+14,y+18),fill='#e7e5cd',width=3)
 d.line((22,y+38,233,y+38),fill='#e7e8dc',width=4)
d.rectangle((27,260,175,286),fill='#545757');d.text((23,305),'KIRIN',font=font(36),fill='#b44842');save(im,'drinks')
im=Image.new('RGB',(256,128),'#6d584e');d=ImageDraw.Draw(im);d.text((9,5),'KAI',font=font(62),fill='#66b4d5');d.text((9,82),'ANIMAL HOSPITAL',font=font(21),fill='#91c2d5');save(im,'animal_clinic')

# 日動計画の敷地正面に見える、斜め目地の擁壁。
yy,xx=np.indices((512,512));dg0=(xx+yy)%64;dg1=(xx-yy)%64
shade=rng.normal(0,5,(512,512))
shade[(dg0<3)|(dg1<3)]-=22
shade[(dg0==4)|(dg1==4)]+=17
shade+=3*np.cos((xx+yy)*math.pi/32)
save(Image.fromarray(np.clip(np.array([112,109,95])+shade[:,:,None],0,255).astype('uint8')),'retaining_blocks')

tile('pale_grey_roof',(156,155,151),20,17,6,10,3)

# アイエンスの外壁。板と板の境に細い影と明るい縁を描く。
siding=Image.new('RGB',(128,128),(183,196,216))
lines=ImageDraw.Draw(siding)
for y in range(0,128,16):
    lines.line((0,y,127,y),fill=(145,161,180))
    lines.line((0,y+1,127,y+1),fill=(198,210,224))
siding.save(out/'aiens_siding.png')
