"""北原で読めた公共表示のみを描く。写真の画素は使わない。"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
O=Path(__file__).resolve().parent
FONT='/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc'
blue='#0e509b'; white='#ecedef'; yellow='#f7a722'; dark='#212222'
def base(size,bg):
 global im,d
 im=Image.new('RGB',size,bg);d=ImageDraw.Draw(im)
def words(x,y,s,h,color=white):
 d.text((x,y),s,anchor='mm',font=ImageFont.truetype(FONT,h),fill=color,stroke_width=0)
def save(name): im.save(O/(name+'.png'),optimize=True)
def shield(x,y,h,n):
 w=h*.65;dy=h*.5
 poly=[(x-w,y),(x-w*.55,y-dy),(x+w*.55,y-dy),(x+w,y),(x+w*.55,y+dy),(x-w*.55,y+dy)]
 d.polygon(poly,fill=blue,outline=white,width=3);words(x,y-1,n,int(h*.72))
def narrow(x,y,r):
 d.polygon([(x,y-r),(x+r*.85,y),(x,y+r),(x-r*.85,y)],fill=yellow,outline=dark,width=max(2,int(r*.037)))
 for side in [-1,1]:
  d.line([(x+side*r*.28,y+r*.43),(x+side*r*.28,y+r*.06),(x+side*r*.12,y-r*.16),(x+side*r*.12,y-r*.48)],fill=dark,width=int(r*.095))
base((704,544),blue);d.rounded_rectangle((2,2,701,541),radius=11,outline='#aebbc5',width=6)
for x,n,en,n2,en2 in [(169,'相模湖','Sagamiko','津久井','Tsukui'),(529,'厚木','Atsugi','伊勢原','Isehara')]:
 words(x,76,n,71);words(x,133,en,35);words(x,221,n2,68);words(x,277,en2,35)
d.line([(350,484),(350,383),(122,383)],fill=white,width=30)
d.line([(349,383),(570,354)],fill=white,width=31)
d.polygon([(69,384),(145,344),(130,383),(145,420)],fill=white)
d.polygon([(625,344),(551,319),(569,354),(556,399)],fill=white)
shield(247,381,68,'64');shield(472,367,68,'64');save('guide')
base((840,242),'#e99e1a');narrow(113,120,99);words(528,43,'2km先より幅員狭小',62,blue);words(528,125,'大型車通り抜け困難',61,'#8b291b');words(524,201,'（Uターンも出来ません）',41,'#713c22');save('width_back')
base((328,616),'#e3e2d7');words(164,54,'ヤビツ峠方面',43,dark);words(164,123,'2 Km 先',44,dark);narrow(164,296,108);d.rectangle((0,440,328,616),fill='#efa129');words(162,485,'大　型　車',41,'#a63a21');words(163,565,'通り抜け困難',42,'#a63a21');save('width_e')
base((590,224),white);d.rectangle((4,4,584,219),outline=blue,width=6);words(293,74,'宮ヶ瀬北原',83,blue);words(295,168,'Miyagasekitahara',49,blue);save('nameplate')
base((340,156),'#dbdedc');words(170,38,'清 川 村',54,dark);words(170,118,'宮 ヶ 瀬',54,dark);save('place70')
for n in ('64','70'):
 base((340,142),'#1e5a9a');d.polygon([(4,71),(28,5),(312,5),(336,71),(312,137),(28,137)],fill='#35ad87',outline=white,width=4);shield(170,70,128,n);save('arrow'+n)
base((224,224),white);d.ellipse((2,2,221,221),fill='#be3535');d.ellipse((14,14,210,210),fill=blue);d.line((43,43,183,183),fill='#c33238',width=21);save('no_parking')
base((224,224),white);d.ellipse((2,2,221,221),fill='#f0efe4',outline='#73787b',width=4);d.line((82,212,144,12),fill='#25669d',width=21);save('end_rule')
base((156,404),'#efefda');d.rectangle((1,1,154,402),outline=blue,width=7)
for i,c in enumerate('押ボタン式'):words(78,45+i*76,c,53,blue)
save('button')
base((256,256),'#f5ae25');d.polygon([(128,5),(250,128),(128,251),(6,128)],fill='#f5ae25',outline=dark,width=8);d.line([(132,218),(132,170),(103,134),(102,108),(133,74),(133,58)],fill=dark,width=15);d.polygon([(132,35),(108,67),(156,67)],fill=dark);save('winding')
