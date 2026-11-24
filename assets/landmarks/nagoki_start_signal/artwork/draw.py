"""名古木で判読した信号・標識の正面原画を描き起こす。実写画像は使用しない。"""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
FONT_DIR = Path("/System/Library/Fonts")
PAPER = "#e9ebe4"
BLUE = "#1552a5"
NAVY = "#214e89"
RED = "#c93836"
INK = "#222831"


@lru_cache
def font(style):
    if style == "number":
        return ImageFont.truetype(str(FONT_DIR / "Helvetica.ttc"), 320, index=0)
    if style == "latin":
        return ImageFont.truetype(str(FONT_DIR / "Helvetica.ttc"), 320, index=1)
    weight = 5 if style == "medium" else 6
    path = next(FONT_DIR.glob(f"*角* W{weight}.ttc"))
    return ImageFont.truetype(str(path), 320)


class Board:
    """位置は正面の外接矩形に対する百分率。負値は板の外枠で切り落とされる。"""
    def __init__(self, key, size=(512, 512), bg=(0, 0, 0, 0)):
        self.key, self.size = key, size
        self.image = Image.new("RGBA", (size[0]*2, size[1]*2), bg)
        self.d = ImageDraw.Draw(self.image)

    def xy(self, point):
        return (round(point[0]*self.image.width/100), round(point[1]*self.image.height/100))

    def width(self, value):
        return max(1, round(value*min(self.image.size)/100))

    def poly(self, points, color):
        self.d.polygon([self.xy(p) for p in points], fill=color)

    def box(self, rect, color, radius=0):
        self.d.rounded_rectangle([self.xy(rect[:2]), self.xy(rect[2:])],
                                 radius=self.width(radius) if radius else 0, fill=color)

    def ellipse(self, rect, color, stroke=None, width=1):
        self.d.ellipse([self.xy(rect[:2]), self.xy(rect[2:])],
                       fill=color, outline=stroke, width=self.width(width))

    def line(self, points, color, width):
        self.d.line([self.xy(p) for p in points], fill=color, width=self.width(width), joint="curve")

    def label(self, text, rect, color=NAVY, style="medium"):
        face = font(style)
        box = face.getbbox(text)
        ink = Image.new("L", (box[2]-box[0], box[3]-box[1]), 0)
        ImageDraw.Draw(ink).text((-box[0], -box[1]), text, font=face, fill=255)
        x, y = self.xy(rect[:2])
        right, bottom = self.xy(rect[2:])
        mask = ink.resize((right-x, bottom-y), Image.Resampling.LANCZOS)
        self.image.paste(color, (x, y, right, bottom), mask)

    def save(self):
        self.image.resize(self.size, Image.Resampling.LANCZOS).save(OUT / (self.key+".png"), optimize=True)


def framed(key, size, edge=NAVY):
    b = Board(key, size, PAPER)
    b.box((.8, 1.2, 99.2, 98.8), edge, 1.5)
    b.box((2, 3.5, 98, 96.5), PAPER, .9)
    return b


def round_sign(key, field=BLUE):
    b = Board(key)
    b.ellipse((0,0,99.96,99.96), PAPER)
    b.ellipse((1.65,1.65,98.35,98.35), field)
    return b


def writing_boards():
    b = framed("name", (768, 423))
    b.label("名古木", (11,12,89,58), style="bold")
    b.label("Naganuki", (17,66,83,88), style="latin")
    b.save()

    b = framed("city", (900,405))
    # 市章。左右の楔と中央の「は」を一筆にした外形。
    b.poly([(7,16),(13.8,16),(10.6,30)], BLUE)
    b.poly([(21.8,16),(28.6,16),(25.3,29.5)], BLUE)
    b.poly([(17.8,14),(24.5,32),(20.5,47),(17.3,54),(14.5,48),(18.6,35),
            (17.1,30),(14.4,36),(16.2,41),(13.4,47),(10.6,33)], BLUE)
    b.label("市役所", (34,15,92,52), color=BLUE)
    b.label("City Office", (35,62,92,83), color=NAVY, style="latin")
    b.poly([(6,71),(12,57),(16,57),(11.5,67),(29.2,67),(29.2,74),(11.5,74),
            (16,84.5),(12,84.5)], "#b64242")
    b.save()

    b = framed("shared_sub", (384,224), "#888d8a")
    b.label("自転車通行可", (6,14,94,46), INK, "bold")
    b.label("ここから", (12,57,88,88), INK, "bold")
    b.save()
    b = framed("shared_priority", (480,232), "#888d8a")
    b.label("歩行者優先", (7,21,93,78), INK, "bold")
    b.save()

    b = framed("start_here", (418,220), "#888d8a")
    b.label("ここから", (8,22,92,78), INK, "bold")
    b.save()

    b = framed("ped_sub", (152,512))
    # 縦書きの二列は右から読む。
    for x, string in ((54,"歩行者"),(12,"自転車")):
        for j, ch in enumerate(string):
            b.label(ch,(x,6+18*j,x+32,20+18*j))
    for j,ch in enumerate("専用"):
        b.label(ch,(33,62+17*j,68,76+17*j))
    b.save()


def national_shield(b, center, height):
    # 国道標識の輪郭を両方向に使う。
    shape=[(-5.6,-6),(-4.7,-8),(-1.6,-8.9),(2.4,-8.8),(5.1,-7.8),(5.65,-5.9),
           (5.3,-2),(3.3,3.8),(1.0,8.4),(0,9),(-1.3,8.1),(-3.9,2.9),(-5.4,-2.8)]
    for scale, col in ((1,PAPER),(.88,"#164e91")):
        b.poly([(center+x*scale,height+y*scale) for x,y in shape],col)
    b.label("246",(center-4.1,height-4.3,center+4,height+2.3),PAPER,"latin")


def guide_board():
    b = Board("guide",(1024,595),"#d5dad7")
    b.box((.45,.72,99.55,99.28),"#114d92")
    b.line([(.7,25.3),(99.3,25.3)],"#174986",.21)
    b.label("秦野",(34,7.4,52,22.5),PAPER)
    b.label("市街",(54.5,12,66.5,22.5),PAPER)
    b.label("厚木",(2.5,54,23.7,71),PAPER)
    b.label("松田",(72.4,52.5,94.6,69),PAPER)
    b.poly([(47.5,93.8),(52.5,93.8),(52.5,45.6),(54.8,45.6),(50,33),(45.2,45.6),(47.5,45.6)], PAPER)
    b.poly([(13,79.8),(21.8,71.6),(21.8,76),(78.2,76),(78.2,71.6),(87,79.8),
            (78.2,87.6),(78.2,83.6),(21.8,83.6),(21.8,87.6)], PAPER)
    for center in (34,65.5):
        national_shield(b, center, 79.5)
    b.save()



    b = Board("guide_rear",(1024,545),"#edf0e9")
    for x,ch in zip((18,37,56,75),"通行規制"):
        b.label(ch,(x,6,x+9,21),RED,"bold")
    def line(parts,y):
        for text,x1,x2,color in parts:
            b.label(text,(x1,y,x2,y+13),color)
    line([("この道路は連続雨量",11,75,BLUE),("100mm",76,97,RED)],24)
    line([("時間雨量",3,35,BLUE),("20mm",35.8,54,RED),("で、蓑毛より",54,98,BLUE)],39.3)
    line([("宮ヶ瀬地内まで、",3,62,BLUE),("通行止",62,86,RED),("と",87,95,BLUE)],54.5)
    line([("なります。",3,39,BLUE)],69.8)
    for x,ch in zip((74,81,88,95),"神奈川県"):
        b.label(ch,(x,87,x+4.3,96),BLUE)
    b.save()


def approach_boards():
    b=Board("guide_s",(1024,650),"#b5c9d7")
    b.box((.45,.65,99.55,99.35),"#155499")
    b.label("ヤビツ峠",(22,4.5,63.5,19.2),PAPER)
    b.label("Yabitsu Pass",(25.2,21,60,28),PAPER,"latin")
    b.label("松田",(6.5,46.5,30,60.5),PAPER)
    b.label("Matsuda",(6.8,62.6,29.5,68.6),PAPER,"latin")
    b.label("伊勢原",(65,45.5,95,60.2),PAPER)
    b.label("Isehara",(70,62,90.5,68.5),PAPER,"latin")
    b.poly([(46,95),(50.7,95),(50.7,56),(45.1,37.5),(47.4,37.7),(41.5,30),
            (40.1,43),(42.5,40.5),(46,56)],PAPER)
    b.poly([(15.3,80),(23,73.6),(23,77.1),(73.8,77.1),(73.8,73.6),(81.5,80),
            (73.8,86.4),(73.8,82.8),(23,82.8),(23,86.4)],PAPER)
    for x in (35,61.8):
        national_shield(b,x,80)
    # 県道の六角形。画面の上が進入先のヤビツ峠。
    for scale,col in ((1,PAPER),(.91,"#185398")):
        b.poly([(47.6+scale*x,55.6+scale*y) for x,y in
                ((-5.9,0),(-2.9,-7.3),(2.9,-7.3),(5.9,0),(2.9,7.3),(-2.9,7.3))],col)
    b.label("70",(43.7,50.9,51.6,59.4),PAPER,"latin")
    b.save()

    b=Board("lane_w",(768,476),"#174e99")
    for x in (1,50,99):
        for y in (4,29,54,79):
            b.box((x-.55,y,x+.55,y+12),PAPER)
    b.poly([(34.2,81),(39.6,81),(39.6,38),(43.1,38),(36.9,20),(30.7,38),
            (34.2,38),(34.2,60),(31.5,57),(27,55),(22.8,55),(22.8,49),(11,59),
            (22.8,69.5),(22.8,63.5),(27.5,63.5),(31.8,66),(34.2,71)],PAPER)
    b.poly([(62.2,81),(67.8,81),(67.8,54),(68.3,49),(71.2,45),(75.4,43),
            (80.4,43),(80.4,49),(91.5,38.8),(80.4,28.6),(80.4,34.5),(74.4,34.5),
            (69,36.5),(65.3,40.2),(63,45),(62.2,50.4)],PAPER)
    b.save()


def figures(b, adult, child, color):
    """歩道標識の大人と子供（正面・手をつなぐ姿）。"""
    ax,ay,s=adult
    cx,cy,t=child
    def person(x,y,k,small):
        def at(i,j): return x+i*k,y+j*k
        b.ellipse((*at(-2.6,-3.2),*at(2.6,2.7)),color)
        if small:
            b.poly([at(-2,4),at(2,4),at(3,12),at(4.3,17),at(-4,17),at(-2.9,12)],color)
        else:
            b.poly([at(-2.5,3.7),at(2.5,3.7),at(3.2,15.1),at(-3.3,15.2)],color)
        for pts in [[(-1.6,14),(-2.2,24),(-2.4,30)],[(1.5,14),(2.4,23),(2.5,30)],
                    [(-2,5),(-4.7,12),(-5.4,17)],[(2,5),(4.6,11),(6.1,14)]]:
            b.line([at(i,j) for i,j in pts],color,2.5*k)
    person(ax,ay,s,False)
    person(cx,cy,t,True)
    b.line([(ax+5.5*s,ay+13.5*s),(cx-4.8*t,cy+11*t)],color,1.8*s)


def regulatory():
    b = Board("oneway_left",(640,385),BLUE)
    b.box((0,0,100,100),PAPER,3)
    b.box((2,3.4,98,96.6),BLUE,2)
    b.poly([(8,50),(39,15),(39,34),(91.5,34),(91.5,66),(39,66),(39,85)],PAPER)
    b.save()
    b.image=b.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    b.key="oneway_right"
    b.save()
    b = round_sign("no_entry",RED)
    b.box((9,40.3,91,59.7),PAPER)
    b.save()
    b = round_sign("straight")
    b.poly([(44,88),(56,88),(56,39),(67,47),(50,9),(33,47),(44,39)],PAPER)
    b.save()
    b = round_sign("bear_right")
    b.poly([(38,90),(50,90),(50,62),(52,52),(58,42),(65,35),(72,42),(74,12),
            (45,27),(53,31),(47,38),(42,46),(38,58)],PAPER)
    b.save()
    b = round_sign("end",PAPER)
    b.ellipse((1.4,1.4,98.6,98.6),None,BLUE,2)
    b.poly([(16.7,84.1),(26,92.1),(85,16.0),(75,7.7)],BLUE)
    b.save()
    b = round_sign("no_parking",RED)
    b.ellipse((12,12,88,88),BLUE)
    b.line([(19,20),(81,80)],RED,9.0)
    b.save()
    b = round_sign("speed50", RED)
    b.ellipse((12.5,12.5,87.5,87.5), PAPER)
    b.label("50",(23,28,77,73),NAVY,"number")
    b.save()
    b = round_sign("faded_slash", "#dddcd3")
    b.ellipse((12,12,88,88),"#1754ac")
    b.line([(19,20),(81,80)],"#dfded4",7.0)
    b.save()
    b = round_sign("shared")
    figures(b,(37,10,1.09),(50.5,22,.60),PAPER)
    for x in (34,71):
        b.ellipse((x-10,62,x+10,82),None,PAPER,2.3)
    b.line([(34,72),(43,55),(51,72),(34,72),(60,52),(71,72)],PAPER,2.2)
    b.line([(51,72),(60,52),(63.5,50),(63.5,47),(59,47)],PAPER,2.2)
    b.line([(43,55),(40.5,51),(35.8,51),(45,51)],PAPER,2.1)
    b.save()
    b.image=b.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    b.key="shared_reverse"
    b.save()
    b = Board("bend_right")
    b.poly([(50,0),(100,50),(50,100),(0,50)],"#edac31")
    b.line([(50,1.4),(98.6,50),(50,98.6),(1.4,50),(50,1.4)],INK,1.7)
    b.poly([(25,71),(27,62),(31,53),(37,46),(44,40),(55,33),(52,27),
            (73,27),(67,47),(61,41),(52,45),(45,50),(40,58),(36,67),(35,75)],INK)
    b.save()
    b.image=b.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    b.key="bend_left"
    b.save()
    b=Board("signal_ahead")
    b.poly([(50,0),(100,50),(50,100),(0,50)],"#e9b344")
    b.line([(50,1.4),(98.6,50),(50,98.6),(1.4,50),(50,1.4)],INK,1.65)
    b.box((15,38,85,62),INK,11)
    for x,col in ((28,"#55a187"),(50,"#d5d5c1"),(72,"#c8c6c4")):
        b.ellipse((x-9,40.2,x+9,59.8),col)
    b.save()
    b = Board("stop",(580,512))
    b.poly([(0,0),(100,0),(50,100)],PAPER)
    b.poly([(1.6,1.8),(98.4,1.8),(50,97)],"#bd3938")
    b.label("止まれ",(18.3,16,81.7,32.5),PAPER,"bold")
    b.save()
    b = Board("crosswalk", (512,570))
    b.poly([(50,0),(100,67.4),(100,100),(0,100),(0,67.4)],PAPER)
    b.poly([(50,1.8),(98.4,68),(98.4,98),(1.6,98),(1.6,68)],BLUE)
    # 正面写真の児童2人。帽子・後ろの鞄・手をつなぐ腕を分ける。
    b.line([(8,89),(92,89)],PAPER,4.5)
    for left,right in ((11,22),(43,50),(77,89)):
        b.line([(left,70),(right,70)],PAPER,4.0)
    for x,y,s in ((40.5,35,1),(62,44,.82)):
        def p(a,c): return (x+a*s,y+c*s)
        b.ellipse((*p(-5,-5),*p(4,5)),PAPER)
        b.poly([p(-6,-2),p(-5,-5),p(0,-7),p(3,-6),p(7,-3),p(4,-2)],PAPER)
        b.poly([p(-4,6),p(2,5),p(8,21),p(1,24),p(-8,24)],PAPER)
        b.poly([p(-6,8),p(-9,8),p(-11,17),p(-8,18)],PAPER)
        for pts in [[(-3,22),(-8,32),(-14,40)],[(2,22),(1,32),(6,41)],[(1,8),(7,15),(13,17)]]:
            b.line([p(a,c) for a,c in pts],PAPER,4.6*s)
    b.save()


def lens(key):
    # 光点の最も明るい部分と暗い地を描き分け、消灯時は材質側の色で減光する。
    side = 512
    mask = Image.new("L",(side,side))
    d = ImageDraw.Draw(mask)
    def coord(p): return tuple(round(v*side/100) for v in p)
    def stroke(pts,w): d.line([coord(p) for p in pts],fill=255,width=round(w*side/100),joint="curve")
    def face(poly): d.polygon([coord(p) for p in poly],fill=255)
    def oval(r): d.ellipse([coord(r[:2]),coord(r[2:])],fill=255)
    if key=="arrow_right":
        face([(13,45),(60,45),(42,26),(50,19),(82,50),(50,81),(42,74),(60,55),(13,55)])
    elif key=="walk_red":
        oval((42,12,58,27))
        face([(40,29),(60,29),(64,36),(66,57),(61,59),(57,38),(58,88),(51.7,88),
              (49.8,62),(48.2,88),(41.8,88),(43,38),(39,59),(34,57),(36,36)])
    else:
        oval((44.5,11,59,25))
        face([(45,27),(53,26),(58,32),(53,49),(53,57),(44,59),(37,53),(41,40)])
        stroke([(47,33),(36,40),(28,52)],5.6)
        stroke([(53,32),(60,44),(71,47)],5.6)
        stroke([(49,54),(57,69),(69,83)],7.3)
        stroke([(44,54),(40,69),(29,83)],7.3)
        stroke([(69,83),(73,83)],6);stroke([(29,83),(25.3,83)],6)
    img=Image.new("RGB",(side,side),"#14191a")
    dots=ImageDraw.Draw(img); on=("#fa4739" if key=="walk_red" else "#2ae0a4")
    core=("#ff8a6d" if key=="walk_red" else "#79fbc7")
    for row,y in enumerate(range(6,side,11)):
        for x in range(5+5*(row%2),side-4,11):
            state=mask.getpixel((x,y))>127
            dots.ellipse((x-3.9,y-3.9,x+3.9,y+3.9),on if state else "#262b2a")
            if state: dots.ellipse((x-1.8,y-2.1,x+1.4,y+1.1),core)
    img.save(OUT / (key+".png"), optimize=True)


if __name__ == "__main__":
    writing_boards()
    guide_board()
    approach_boards()
    regulatory()
    for key in ("walk_red","walk_green","arrow_right"):
        lens(key)
