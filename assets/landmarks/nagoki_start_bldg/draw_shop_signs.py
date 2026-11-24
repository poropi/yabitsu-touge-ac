"""O06 店の表示を写真で確認した輪郭・文字から描き起こす（Pillow）。"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ARTWORK = Path(__file__).resolve().parent / "artwork"
FONTS = Path("/System/Library/Fonts")
EN = FONTS / "Supplemental" / "Arial Rounded Bold.ttf"
JP = next(FONTS.glob("* W8.ttc"))
WHITE = "#f9f8f4"
CYAN = "#63b9d2"
BROWN = "#704936"


def lettering(image, box, words, color, face=EN, stretch=True):
    font = ImageFont.truetype(str(face), 150)
    bounds = font.getbbox(words)
    mask = Image.new("L", (bounds[2]-bounds[0], bounds[3]-bounds[1]))
    ImageDraw.Draw(mask).text((-bounds[0], -bounds[1]), words, font=font, fill=255)
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    if not stretch:
        scale = min(w / mask.width, h / mask.height)
        new_w, new_h = round(mask.width * scale), round(mask.height * scale)
        x += (w - new_w) // 2
        y += (h - new_h) // 2
        w, h = new_w, new_h
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    image.paste(color, (x, y, x + w, y + h), mask)


def curved_shape(draw, start, segments, ink, box):
    """100 × 70 の型紙上に描いた輪郭を拡縮する。"""
    x, y, width, height = box
    path = [start]
    for c1, c2, end in segments:
        a = path[-1]
        for step in range(1, 25):
            t = step/24
            u = 1-t
            path.append(tuple(u**3*a[i]+3*u*u*t*c1[i]+3*u*t*t*c2[i]+t**3*end[i] for i in (0,1)))
    draw.polygon([(x+p[0]*width/100, y+p[1]*height/70) for p in path], fill=ink)


def dog(im, box, white=False):
    d = ImageDraw.Draw(im)
    face, ear, eye = (WHITE, "#f5f3ee", "#765f50") if white else (CYAN, BROWN, "#593e38")
    curved_shape(d, (5,27), [
        ((12,23),(25,28),(35,18)), ((49,-1),(78,-3),(87,17)),
        ((100,33),(95,55),(79,62)), ((57,70),(27,65),(15,57)),
        ((6,52),(1,41),(5,27))], face, box)
    # 耳は顔と輪郭を共有する。白い壁文字だけは境を細く残す。
    ear_path = [((77,-3),(90,10),(96,23)),((109,52),(95,70),(79,69)),
                ((67,69),(61,62),(62,49)),((63,34),(57,11),(64,6))]
    if white:
        curved_shape(d,(64,6),ear_path,"#907e71",box)
        x,y,w,h = box
        curved_shape(d,(64,6),ear_path,ear,(x+.012*w,y+.008*h,.989*w,.983*h))
    else:
        curved_shape(d,(64,6),ear_path,ear,box)
    x,y,w,h = box
    def oval(a,b,c,e,color):
        d.ellipse((x+a*w/100,y+b*h/70,x+c*w/100,y+e*h/70),fill=color)
    oval(.9,25,10.4,34,eye)
    oval(38,24,44.3,30.3,eye)


def english_logo(im, box, color=CYAN, stacked=False):
    x, y, w, h = box
    if stacked:
        lettering(im, (x,y,x+int(.86*w),y+int(.48*h)), "COO",color)
        lettering(im, (x+int(.86*w),y+int(.28*h),x+w,y+int(.48*h)), "&",color)
        lettering(im, (x,y+int(.52*h),x+w,y+h), "RIKU",color)
    else:
        for word,left,right,top in [("COO",0,.44,0),("&",.45,.54,.43),("RIKU",.55,1,0)]:
            lettering(im,(x+int(w*left),y+int(h*top),x+int(w*right),y+h),word,color)


def save(im, name):
    im.save(ARTWORK / ("shop_"+name+".png"), optimize=True)


def pet_roof():
    for key in ("roof", "roof_ja"):
        im=Image.new("RGB",(1152,480),"#f7f7f4")
        d=ImageDraw.Draw(im)
        for x in (288,576,864):d.line((x,0,x,480),fill="#e6e6e2",width=1)
        dog(im,(400,46,352,242))
        if key=="roof":
            english_logo(im,(290,322,572,75))
        else:
            lettering(im,(344,321,808,406),"クーリク",CYAN,JP)
        save(im,"pet_"+key)


def pet_wall():
    im=Image.new("RGBA",(640,800),(0,0,0,0))
    dog(im,(30,16,580,398),white=True)
    english_logo(im,(28,434,583,337),WHITE,True)
    save(im,"pet_wall")
    im=Image.new("RGBA",(1200,270),(0,0,0,0))
    dog(im,(6,17,336,233),white=True)
    english_logo(im,(398,71,792,156),WHITE)
    save(im,"pet_front")


def pylon():
    im=Image.new("RGB",(504,960),"#f2f3f3")
    dog(im,(71,52,362,242))
    english_logo(im,(62,314,380,207),CYAN,True)
    lettering(im,(90,545,410,586),"HADANO","#56626b")
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((53,787,154,882),8,outline=CYAN,width=5)
    lettering(im,(77,799,132,872),"P",CYAN)
    d.polygon([(171,834),(258,834),(253,819),(286,848),(171,848)], fill=CYAN)
    save(im,"pet_pylon")


def canopy():
    im=Image.new("RGB",(2400,170),"#563b32")
    d=ImageDraw.Draw(im)
    d.rectangle((0,5,2400,15),fill="#715247"); d.rectangle((0,153,2400,169),fill="#3d2d26")
    # 店舗公式の正面写真で、旗の間に見える中央の表示も照合した。
    for x in (20,464,914,1785,2388):
        d.line((x,17,x,153), fill="#432e26",width=2)
    def stroke(points):
        d.line(points,fill=WHITE,width=6,joint="curve")
    stroke([(55,112),(53,124),(64,133),(75,127),(80,116),(121,69),(132,68),
            (139,60),(137,49),(129,44),(119,47),(118,39),(111,35),(100,39),
            (98,50),(99,60),(65,103),(53,100),(46,105),(47,114),(55,119)])
    lettering(im,(153,49,425,127),"Food",WHITE,stretch=False)
    stroke([(502,63),(521,45),(544,37),(556,48),(573,48),(583,36),(604,44),
            (624,65),(614,83),(599,74),(599,127),(520,127),(520,74),(509,84),(502,76),(502,63)])
    lettering(im,(638,47,887,127),"Goods",WHITE,stretch=False)
    stroke([(949,95),(994,47),(1039,95),(1039,130),(1006,130),(1006,105),(981,105),(981,130),(949,130),(949,95)])
    lettering(im,(1054,47,1264,127),"Hotel",WHITE,stretch=False)
    d.ellipse((1284,99,1304,119), outline=WHITE,width=4)
    d.ellipse((1314,99,1334,119), outline=WHITE,width=4)
    stroke([(1294,100),(1324,59)])
    stroke([(1324,100),(1294,59)])
    lettering(im,(1345,53,1548,121),"Trimming",WHITE,stretch=False)
    stroke([(1583,71),(1596,71),(1596,56),(1613,56),(1613,71),(1628,71),
            (1628,91),(1613,91),(1613,107),(1596,107),(1596,91),(1583,91),(1583,71)])
    lettering(im,(1641,53,1800,121),"Hospital",WHITE,stretch=False)
    stroke([(1834,122),(1829,105),(1835,84),(1847,76),(1858,59),(1860,40),(1876,51),
            (1892,40),(1895,60),(1902,70),(1904,90),(1897,111),(1908,125)])
    lettering(im,(1920,46,2355,128),"Cat Cafe",WHITE,stretch=False)
    save(im,"pet_canopy")


def aiens():
    blue="#1344a2"; im=Image.new("RGB",(1440,220),"#d6d9d2")
    d=ImageDraw.Draw(im); d.rectangle((8,8,1430,212),fill=blue)
    # 丸地を切る帯と折れ曲がった脚。
    def brand(draw,x,y,side,fill,cut):
        draw.ellipse((x,y,x+side,y+side),fill=fill)
        pts=[(.12,.29),(.80,.29),(.80,.44),(.65,.56),(.47,.59),(.42,.75),(.28,.86),(.29,.70),(.33,.55),(.40,.48),(.60,.45),(.64,.42),(.15,.42)]
        draw.polygon([(x+u*side,y+v*side) for u,v in pts],fill=cut)
    brand(d,58,35,150,WHITE,blue)
    lettering(im,(236,61,587,171),"株式会社",WHITE,JP)
    lettering(im,(625,37,1352,179),"アイエンス",WHITE,JP)
    save(im,"aiens")
    im=Image.new("RGB",(220,736),"#24b5ca");d=ImageDraw.Draw(im)
    d.rectangle((10,10,210,140), fill="#e7eeee")
    brand(d,56,23,106,"#258bad",WHITE)
    for i,c in enumerate("アイエンス"):
        lettering(im,(46,160+107*i,177,256+107*i),c,WHITE,JP)
    save(im,"aiens_flag")


def pet_flags():
    im=Image.new("RGB",(240,720),"#e8e4e4");d=ImageDraw.Draw(im)
    d.rectangle((0,0,240,160),fill="#e9d7cd");d.rectangle((10,195,230,630),fill="#f4ded1")
    d.ellipse((10,250,233,496),fill="#e2aca3")
    lettering(im,(24,317,209,432),"40","#ca6b79"); lettering(im,(60,443,178,496),"OFF","#c96878")
    d.polygon([(0,646),(240,578),(240,720),(0,720)],fill="#c1d6e1")
    save(im,"pet_flag")


def jolly():
    im=Image.new("RGBA",(770,440),(0,0,0,0)); d=ImageDraw.Draw(im)
    d.ellipse((5,6,765,324),fill="#f3b439",outline="#733c24",width=12)
    lettering(im,(61,85,711,216),"Jolly Pasta","#ad3629",FONTS / 'Supplemental' / 'Brush Script.ttf')
    lettering(im,(206,229,576,278),"ジョリーパスタ","#764523",JP)
    d.rounded_rectangle((156,363,616,435),radius=30,fill="#44394a",outline="#f2c446",width=6)
    lettering(im,(189,379,583,423),"パスタ専門店","#ecd250",JP)
    save(im,'jolly')
    letters=Image.new('RGBA',(920,210),(0,0,0,0))
    lettering(letters,(4,3,916,204),'Jolly Pasta','#923828',FONTS/'Supplemental'/'Brush Script.ttf')
    save(letters,'jolly_wall')
    im=Image.new('RGB',(290,460),'#5c4636'); d=ImageDraw.Draw(im)
    d.polygon([(20,180),(120,78),(120,110),(270,110),(270,230),(120,230),(120,265)],fill=WHITE)
    lettering(im,(132,125,255,217),'IN','#a8342f');d.ellipse((34,308,253,411),fill='#ecb534')
    lettering(im,(44,331,243,390),'Jolly Pasta','#ae3124',FONTS/'Supplemental'/'Brush Script.ttf')
    save(im,'jolly_entry')


def kfc():
    im=Image.new('RGBA',(432,590),(0,0,0,0));d=ImageDraw.Draw(im)
    d.rectangle((8,4,424,412),fill='#f8f6ed',outline='#463d3b',width=7)
    d.rectangle((18,16,72,401),fill='#a92236'); d.rectangle((360,16,412,401),fill='#a92236')
    # 遠景に残る白髪・黒ぶち眼鏡・ひげ・蝶ネクタイを描く。
    ink='#343539';pale='#fff8e4'
    d.polygon([(91,314),(110,243),(163,218),(263,215),(306,237),(339,317)],fill=ink)
    d.polygon([(97,316),(121,250),(172,226),(212,281),(249,221),(303,240),(329,316)],fill=pale)
    d.polygon([(158,87),(175,52),(212,36),(246,38),(276,51),(291,78),(299,116),(287,162),(276,196),(244,224),(218,243),(186,230),(166,201),(141,180),(134,149),(141,122)],fill=ink)
    d.polygon([(156,105),(161,78),(189,56),(206,60),(229,50),(255,54),(275,72),(283,100),(272,113),(277,139),(267,164),(270,178),(256,198),(233,208),(216,219),(195,209),(182,187),(161,174),(151,145)],fill=pale)
    d.line([(160,103),(179,90),(198,87),(213,90)],fill=ink,width=7);d.line([(235,88),(259,88),(273,94)],fill=ink,width=6)
    for x in (159,228):
        d.rounded_rectangle((x,112,x+45,139),radius=10,outline=ink,width=6)
        d.ellipse((x+17,121,x+23,127),fill=ink)
    d.line([(201,120),(216,116),(231,119)],fill=ink,width=5)
    d.line([(214,124),(205,150),(211,156),(224,153)],fill=ink,width=4)
    d.polygon([(178,171),(203,157),(214,160),(224,156),(249,170),(230,171),(215,167),(193,173)],fill=ink)
    d.line([(197,180),(217,185),(235,177)],fill=ink,width=4)
    d.polygon([(192,199),(207,204),(219,201),(242,190),(233,215),(217,230),(207,218)],fill=ink)
    d.polygon([(168,235),(214,247),(257,229),(250,258),(217,253),(238,301),(224,298),(210,264),(193,299),(182,299),(203,254),(169,265)],fill=ink)
    lettering(im,(85,335,348,393),'KFC',ink,FONTS/'Supplemental'/'Georgia Bold Italic.ttf')
    d.rectangle((8,466,424,579),fill='#ac263b',outline='#6e3339',width=4)
    d.polygon([(40,522),(111,482),(111,501),(189,501),(189,542),(111,542),(111,562)],fill=WHITE)
    lettering(im,(212,478,340,568),'P',WHITE)
    save(im,'kfc')


def summer_pasta():
    im=Image.new('RGB',(240,720),'#4b9bd4');d=ImageDraw.Draw(im)
    d.rectangle((0,0,240,98),fill='#e7d651');lettering(im,(19,18,217,80),'夏パスタ','#597951',JP)
    for x,word in [(141,'冷製'),(48,'カッペリ')]:
        for i,letter in enumerate(word):
            lettering(im,(x,127+75*i,x+55,189+75*i),letter,WHITE,JP)
    d.ellipse((14,526,216,696),fill='#ddd9d1');d.ellipse((37,545,194,672),fill='#dca878')
    for x,y in [(72,600),(106,569),(141,626),(110,641)]:d.ellipse((x,y,x+24,y+16),fill='#cc795e')
    save(im,'summer_pasta')


def car_signs():
    neutral='#f1f0e9'; navy='#174482'; im=Image.new('RGB',(990,476),neutral); d=ImageDraw.Draw(im)
    d.rectangle((6,6,984,135),fill=navy);lettering(im,(48,30,930,113),'Panasonic',WHITE,FONTS/'Supplemental'/'Arial Bold.ttf')
    lettering(im,(34,177,954,236),'カーナビ・ETC・カーバッテリー',navy,JP)
    lettering(im,(218,267,947,343),'たの街の車屋さん','#a94443',JP)
    lettering(im,(478,380,950,422),'0463-68-5278',navy)
    board=Image.new('RGB',(990,930),'#efeee7');board.paste(im,(0,0))
    bd=ImageDraw.Draw(board);bd.rectangle((0,471,989,479),fill='#73808c')
    bd.polygon([(817,610),(890,501),(962,610),(925,610),(925,679),(854,679),(854,610)],fill='#ab3934')
    for i,words in enumerate(['この先','信号','3つ目','右折']):
        lettering(board,(813,690+i*53,962,731+i*53),words,'#b44239' if i==3 else navy,JP)
    lettering(board,(603,643,764,758),'売','#b44239',JP)
    save(board,'panasonic')
    for key,short in [('panasonic_vertical','カーナビゲーション'),('panasonic_vertical_etc','ETC車載器')]:
        # 縦長の柱は両面とも上から下へ横欧文が走る。白い側帯だけ方角で異なる。
        strip=Image.new('RGB',(900,210),navy)
        lettering(strip,(40,26,860,181),'Panasonic',WHITE,FONTS/'Supplemental'/'Arial Bold.ttf')
        im=Image.new('RGB',(280,920),neutral);im.paste(strip.transpose(Image.Transpose.ROTATE_270),(65,10))
        face=Image.new('RGB',(680,55),neutral);lettering(face,(13,4,666,48),short,navy,JP)
        im.paste(face.transpose(Image.Transpose.ROTATE_270),(8,117));save(im,key)


def soba():
    im=Image.new('RGB',(340,930),'#302f36');d=ImageDraw.Draw(im)
    brush=next(Path("/System/Library/AssetsV2/com_apple_MobileAsset_Font8").glob("*.asset/AssetData/Kyokasho.ttc"), next(FONTS.glob("*明朝*.ttc")))
    for i,c in enumerate('手打ちそば'):
        lettering(im,(252,32+i*93,315,113+i*93),c,WHITE,brush)
    for i,c in enumerate('石庄庵'):
        lettering(im,(22,67+i*195,220,236+i*195),c,WHITE,brush)
    for line,box in [('次の信号',(17,656,255,714)),('左折3km',(74,730,322,788))]:
        x,y,r,b=box
        for dx,dy in [(-3,0),(3,0),(0,3),(0,-3)]:
            lettering(im,(x+dx,y+dy,r+dx,b+dy),line,WHITE,JP)
        lettering(im,box,line,'#c45042',JP)
    lettering(im,(28,814,314,868),'☎ 82-1222',WHITE,JP)
    lettering(im,(32,883,310,919),'秦野市寺山1580',WHITE,JP)
    save(im,'soba')


def rental():
    im=Image.new('RGB',(780,460),'#f3efe6'); d=ImageDraw.Draw(im)
    d.rectangle((8,9,772,111),fill='#c5443a');lettering(im,(36,25,740,93),'お部屋探しは',WHITE,JP)
    lettering(im,(108,144,511,225),'テクトピア','#293c51',JP)
    lettering(im,(519,174,667,224),'伊勢原店','#39434b',JP)
    for x,y,col in [(26,142,'#e1b669'),(683,180,'#c68cb1')]:
        d.ellipse((x,y,x+67,y+87),fill=col); d.ellipse((x+9,y+6,x+37,y+29),fill='#f0e5d5'); d.ellipse((x+34,y+16,x+43,y+23),fill='#454849');d.ellipse((x+49,y+19,x+57,y+25),fill='#454849');d.ellipse((x+9,y+64,x+66,y+136),fill=col)
    # 遠景で読めない連絡先には数字を補わない。淡い線は元の文字列の濃淡に合わせる。
    for y,w,c in [(257,367,'#d2b6ab'),(291,388,'#a9afae'),(317,326,'#c7c6bd')]:
        d.rounded_rectangle((168,y,168+w,y+7),3,fill=c)
    d.rectangle((10,365,768,449),fill='#d5df72');lettering(im,(42,382,299,429),'クラスト','#485037',JP)
    for x in (335,390,450,526,602):d.line((x,410,x+39,410),fill='#8e985b',width=6)
    save(im,'rental')


if __name__ == "__main__":
    ARTWORK.mkdir(parents=True, exist_ok=True)
    pet_roof()
    pet_wall()
    pylon()
    canopy()
    aiens()
    pet_flags()
    jolly()
    kfc()
    summer_pasta()
    car_signs()
    soba()
    rental()
