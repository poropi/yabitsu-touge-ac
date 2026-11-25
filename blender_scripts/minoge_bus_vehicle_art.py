"""Draw the bus liveries, tinted glazing and wheel faces from shapes in metres."""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'assets/landmarks/minoge_bus/artwork'
SCALE = 256
CREAM = '#e1c98f'
ORANGE = '#d88a48'
RED = '#a33a48'
EDGE = '#9d423f'
BLUE = '#254880'
BLACK = '#172126'
RUBBER = '#293034'
METAL = '#b8bec1'
JP = '/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc'
SANS = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
SERIF = '/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf'


class Paint:
    def __init__(self, width):
        self.width = width
        self.img = Image.new('RGB', (round(width * SCALE), round(3.1 * SCALE)), CREAM)
        self.d = ImageDraw.Draw(self.img)

    def p(self, x, z):
        return round(x * SCALE), round((3.1-z) * SCALE)

    def rect(self, a, z, b, top, color, r=0):
        lo, hi = sorted((a,b))
        self.d.rounded_rectangle([self.p(lo,top), self.p(hi,z)], radius=round(SCALE*r), fill=color)

    def line(self, points, col, w=.008):
        self.d.line([self.p(*p) for p in points], fill=col, width=max(1,round(SCALE*w)))

    def polygon(self, points, color):
        self.d.polygon([self.p(*p) for p in points], fill=color)

    def oval(self, x, z, rx, rz, color):
        self.d.ellipse([self.p(x-rx,z+rz),self.p(x+rx,z-rz)], fill=color)

    def label(self, x, z, string, height, color, font=SANS, anchor='mm'):
        f=ImageFont.truetype(font, round(SCALE*height))
        self.d.text(self.p(x,z), string, font=f, fill=color, anchor=anchor)

    def stripe(self, z, top, c):
        self.rect(0,z,self.width,top,c)

    def save(self, name):
        # Give the glass a slight graduated tint while keeping rubber seals opaque.
        # Seat silhouettes and rails are drawn by the mesh inside the cabin.
        rgb=np.array(self.img)
        red,green,blue=rgb.transpose(2,0,1).astype(float)
        glass=(green>red*1.17)&(blue>red*1.16)&(red<83)&(green>43)&(green<96)
        yy,xx=np.indices(glass.shape)
        diagonal=.5+.5*np.sin(xx/137+yy/224)
        gradient=np.clip(1-yy/rgb.shape[0],0,1)
        shimmer=(diagonal**3*7+gradient*4-4)*glass
        rgb=np.uint8(np.clip(rgb.astype(float)+shimmer[:,:,None],0,255))
        alpha=np.where(glass,164+15*diagonal,255).astype('uint8')
        self.img=Image.fromarray(np.dstack([rgb,alpha]))
        self.img.save(OUT/f'bus_{name}.png', optimize=True)


def bands(p, skirt=True):
    if skirt:
        p.stripe(.00,.58, RED)
        p.stripe(.58,.59, '#833943')
    p.stripe(1.01,1.22, EDGE)
    p.stripe(1.03,1.20, ORANGE)
    p.stripe(2.54,2.57,RED)


def side(right):
    p=Paint(8.99)

    def x(d):
        return d if right else 8.99-d

    def r(a,z,b,top,c,radius=0):
        p.rect(x(a),z,x(b),top,c,radius)

    bands(p)
    for a,b in [(0,.38),(8.85,8.99)]:
        r(a,.23,b,.58,CREAM)
        r(a,.23,b,.42,'#aab0b8')
    r(.40,1.24,8.94,2.54,BLACK)
    # Windows and their opposite-side glazing, passenger grips and cloth below the sill.
    windows=[(.47,1.11),(1.20,1.87),(1.97,3.64),(3.72,5.00),(5.08,6.35),
             (6.43,7.20),(7.27,7.83),(7.92,8.87)]
    for i,(a,b) in enumerate(windows):
        if not right and (i in (3,7)):
            continue
        r(a,1.29,b,2.48,'#243439',.025)
        r(a+.025,1.34,b-.023,2.44,'#2c4546',.015)
        r(a+.04,1.99,b-.045,2.12,'#172e34')
        r(a+.04,2.30,b-.04,2.43,'#1e2e34')
        r(a+.04,1.36,b-.04,1.43,'#17292c')
        mid=(b+a)/2
        if b-a>.70:
            r(mid-.013,1.33,mid+.013,2.44,'#192c2f')
        # Coloured horizontal rails and seat backs, dimly visible behind tinted panes.
        if i!=7:
            r(a+.03,1.60,b-.03,1.616,'#51493b')
            for j in range(max(1,round((b-a)/.63))):
                at=a+.09+j*.62
                width=min(.42,b-at-.04)
                if width>.07:
                    r(at,1.31,at+width,1.54,'#253c48',.05)
                    r(at+.03,1.50,at+width-.03,1.54,'#39525a',.014)
            r(b-.09,1.32,b-.073,2.39,'#5e4b36')
            p.line([(x(a+.08),2.35),(x(b-.13),2.35)],'#576363',.010)
            if i in (2,4,5):
                r(a+.10,2.16,b-.13,2.34,'#66807b')
        else:
            p.polygon([(x(a+.1),1.38),(x(b-.06),1.38),(x(b-.06),1.48),(x(a+.18),1.57)],'#1a292d')
            p.line([(x(b-.50),1.39),(x(b-.27),1.64)],'#607273',.025)
        if i in (2,3,4,5,6):
            r(a,1.98,b,2.015,RUBBER)
    if right:
        r(7.91,2.24,8.89,2.49,'#192227',.021)
    # Front folding and middle sliding doors, on the kerb side only.
    if not right:
        for a,b,split in [(3.56,4.79,False),(7.73,8.93,True)]:
            r(a,.27,b,2.53,'#242b2c')
            r(a+.045,.32,b-.045,2.49,CREAM)
            r(a+.045,.32,b-.045,.59,RED)
            r(a+.045,1.01,b-.045,1.215,ORANGE)
            n=2 if split else 1
            for i in range(n):
                u=a+(b-a)*i/n+.055
                v=a+(b-a)*(i+1)/n-.055
                r(u,1.26,v,2.46,BLACK,.03)
                r(u+.025,1.3,v-.025,2.42,'#31474a',.03)
                r(u+.055,.71,v-.055,.98,'#2a3c3d',.025)
                r(u,1.43,v,1.455,'#9c8c6e')
        r(4.90,2.10,5.87,2.42,'#151d21')
    for d in (.44,1.16,1.93,3.68,5.04,6.39,7.88):
        r(d,.24,d+.008,1.24,'#6f6553')
    # Following the shoulder shape, the stripe and Japanese characters read front to rear.
    for i,c in enumerate('神奈川中央交通'):
        p.label(x(6.80-i*.77),1.115,c,.118,'#422f2c',JP)
    p.label(x(5.79),.813,'Non-Step Bus',.225,BLUE,SERIF)
    p.label(x(8.35),2.665,'Kanachu',.18,BLUE)
    p.label(x(.26),1.115,'は45',.13,'#40362b',JP)
    r(.51,.55,1.10,1.00,'#504738')
    for i in range(20):
        r(.516+i*.029,.55,.524+i*.029,.998,'#b3a37d')
    for i in range(19):
        r(.515,.56+i*.023,1.095,.565+i*.023,'#c2ac78')
    r(.53,.48,1.00,.52,'#593c38')
    r(.05,1.25,.37,1.60,'#aa9a74',.035)
    r(.06,1.26,.36,1.59,CREAM,.030)
    r(.17,1.34,.23,1.365,'#5e594b')
    for d in (.43,2.18,5.17,7.70):
        r(d,.37,d+.072,.405,'#caa05c',.01)
    p.save('driver_side' if right else 'door_side')


def wheelchair(p, x, z, size):
    p.rect(x,z,x+size,z+size,'#3665a1',.018)
    points=[(x+size*(.43+.24*math.cos(t/12)),z+size*(.42+.26*math.sin(t/12))) for t in range(8,66)]
    p.line(points,'#eaf1f0',size*.055)
    p.oval(x+size*.42,z+size*.80,size*.075,size*.075,'#eff4f0')
    p.line([(x+size*.40,z+size*.69),(x+size*.44,z+size*.47),(x+size*.66,z+size*.47),
            (x+size*.78,z+size*.26),(x+size*.88,z+size*.32)],'#edf1ee',size*.07)


def ends():
    p=Paint(2.30)
    p.stripe(.0,.42,'#aab0b8')
    p.stripe(1.015,1.22,EDGE)
    p.stripe(1.035,1.205,ORANGE)
    p.rect(.075,1.79,2.225,2.65,BLACK,.085)
    p.rect(.11,1.83,2.19,2.61,'#2e464a',.065)
    for x in (.30,.52,.75,1.16,1.49,1.88):
        p.rect(x,1.84,x+.025,2.38,'#182e32')
    p.rect(.55,2.31,1.71,2.54,'#192020',.02)
    p.rect(.96,1.93,1.36,2.19,'#405055',.045)
    p.oval(1.16,2.06,.12,.11,'#253638')
    wheelchair(p,.17,1.86,.26)
    p.rect(1.84,1.86,2.15,2.0,'#8a4e58',.015)
    p.label(1.72,1.68,'Kanachu',.231,BLUE)
    p.label(.30,1.32,'は45',.14,'#453c31',JP)
    p.rect(1.43,1.38,1.95,1.55,'#d9b952',.02)
    for x in (.12,1.82):
        p.rect(x,1.05,x+.34,1.26,'#46322e',.022)
        for i,color in enumerate(('#bc6f35','#9e3736')):
            p.oval(x+.086+i*.15,1.16,.06,.067,color)
    p.rect(.15,.44,.34,.99,'#423c32',.014)
    p.rect(1.75,.56,2.12,.74,'#627e72',.012)
    for x in (.14,1.88):
        p.rect(x,.30,x+.235,.39,'#696b70',.014)
        p.rect(x+.02,.32,x+.15,.374,'#e4dcbb')
        p.rect(x+.16,.32,x+.22,.374,'#a6504d')
    p.save('rear')

    p=Paint(2.30)
    p.stripe(.0,.55,'#aab0b5')
    p.stripe(1.00,1.21,ORANGE)
    p.rect(.035,1.18,2.265,2.72,BLACK,.095)
    p.rect(.095,1.22,2.205,2.59,'#385054',.074)
    for i in range(120):
        t=i/119
        color=(round(45+25*t),round(66+22*t),round(73+21*t))
        p.rect(.13,1.48+t*.83,2.18,1.489+t*.83,color)
    p.rect(.037,2.22,2.263,2.272,CREAM)
    p.rect(.105,2.27,2.195,2.30,'#293033')
    p.rect(.15,2.32,2.15,2.61,'#192328',.04)
    wheelchair(p,.16,2.32,.21)
    p.rect(1.06,1.24,1.085,2.32,'#202f34')
    p.polygon([(.13,1.23),(2.17,1.23),(2.15,1.42),(1.32,1.44),(.83,1.39),(.3,1.49)],'#29363a')
    for a in (.28,1.37):
        p.line([(a,1.30),(a+.41,1.55),(a+.62,1.61)],'#15242a',.024)
        p.line([(a+.16,1.42),(a+.89,1.67)],'#192a2e',.017)
    # Pairs of headlamp lenses in dark rounded recesses, silver bumper, central plate.
    for x in (.11,1.80):
        p.rect(x,.60,x+.38,.95,BLACK,.047)
        p.rect(x+.04,.67,x+.34,.90,'#adb9b9',.032)
        for offset in (.10,.24):
            p.oval(x+offset,.80,.064,.072,'#d3dddd')
            p.oval(x+offset,.80,.042,.055,'#788f96')
        p.rect(x+.045,.39,x+.27,.495,'#8c9091',.018)
        p.rect(x+.063,.40,x+.25,.48,'#e0d9b0',.014)
    p.rect(.95,.37,1.33,.54,'#607b71',.01)
    p.save('front')


def wheel():
    size=256
    im=Image.new('RGB',(size,size),'#acada9')
    d=ImageDraw.Draw(im)
    def ring(cx,cy,r,colour):
        d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=colour)
    for r,c in [(127,'#484949'),(122,'#a5aba8'),(118,'#d5d5cb'),(113,'#828682'),
                (103,'#bfc0b7'),(70,'#a6a79f'),(55,'#747976'),(47,'#afafa6'),
                (31,'#686e6e'),(26,'#838986')]:
        ring(128,128,r,c)
    for i in range(8):
        t=math.tau*i/8
        for rad,r,c in [(87,15,'#d3d0bd'),(87,12,'#383938'),(51,7,'#514f4b'),(51,4,'#cbc8b8')]:
            ring(128+rad*math.cos(t),128+rad*math.sin(t),r,c)
    im.save(OUT/'bus_wheel.png')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    side(True)
    side(False)
    ends()
    wheel()
