"""S1 R02 の門・車止め・標識・小屋。メートル、正面は -Y。"""
import math


def spec(group, label, ids, station, side, u, details, limits, require, view='road'):
    return dict(group=group, label=label, ids=ids.split(), details=details,
                limits=limits, require=require.split(), length=0, side=side,
                ref=f'.playwright-mcp/s1sv/sv_{station:04}.png', photo_u=u, view=view)


SPECS = {
    'gate_brick': spec('gate','レンガ門柱と濃色の門扉','R043',400,'右',.758,
        '原寸1600 pxの右端640 pxを拡大し、向かって左の細柱と右のレンガ袖の間にある両扉（中心x約1213 px）を採形。中央の縦枠と把手、暗い横ルーバー。扉幅1.35 m、柱高1.24 m。',
        '写真で切れている塀全長、鍵・表札は省略。レンガ寸法と戸の機構は推定。','Gate Pier'),
    'gate_gray': spec('gate','灰色の二枚戸','R058',600,'右',.748,
        '塀の間の銀灰の二枚戸。竪框・上下框が縦筋の曇り面を囲い、中央に二つの取手が出る。全幅2.55 m、高さ1.30 m。','面材の種類は不詳。曇りと縦筋を不透明な灰色の面材で近似。隣接する塀は別部品。','Gate Post'),
    'gate_entry': spec('gate','開いた車庫入口の角門柱','R095',1100,'左',.296,
        'ブロックを積んだ奥行きのある両袖と開いた駐車面を再現。開口3.15 m、袖高1.27 m。',
        '敷地奥の黒い囲いの接続と実測幅は不明。','Pier Cap'),
    'gate_scissor': spec('gate','金属の伸縮門扉','R135',1700,'右',.633,
        '両端の柱に茶灰色の交差桟が連なる。長さ3.2 m、高さ1.15 m、上下二段の菱形。','桟数と車輪間隔は推定。','Gate Lattice Wheel'),
    'bollard_orange': spec('bollard','橙の柔軟ポール（既設の参照例）','R002',0,'左',.221,
        '台帳で「ある」。既設と重ねず使用。足元は広がり、上端付近に銀色の細い反射帯3本。高さ0.80 m。','実径と台座ボルト位置は推定。','Post Reflector Base'),
    'bollard_yellow': spec('bollard','黒い短柱・黄帯','R074 R157 R210',800,'右',.799,
        '単柱、黄色の反射帯1本、丸い頂部。R01の高さ0.75〜0.80 mに対し見本0.80 m。','設置間隔や本数は地点で異なる。','Post Reflector Cap'),
    'bollard_red': spec('bollard','焦茶の短柱・赤帯','R106',1300,'右',.933,
        '丸い頭部の下の赤い反射帯。高さ0.75 m、直径約0.10 m。','頂部の小穴と実径は未計測。','Post Reflector Cap'),
    'bollard_white': spec('bollard','白い細柱と橙色の反射器','R223',3100,'左',.232,
        '砂利面の二本は別置き。一本の見本に薄いコンクリート台座、白い柱、橙の丸い反射面。高さ0.85 m。','台座の埋まりと個々の傾きは推定。','Post Reflector Base','traffic'),
    'sign_crossing': spec('sign','横断歩道の指示標識','R065',700,'左',.390,
        '青い五角形に白い外枠、大小の歩行者と横断帯。板幅0.55 m、上端2.40 m。','ピクトグラムは写真の大人と子供の輪郭を線分で自作。支柱金具は推定。','Board Post Icon','traffic'),
    'sign_map': spec('sign','沿道の地図案内板','R124',1600,'左',.096,
        '二本脚の白い横長パネル、中央の青い帯見出しと淡青の地図、両脇の風景枠。幅3.10 m、高さ1.8 m。',
        '地図の経路は意匠の近似。地名・見出し・個別写真の細部は判読できず省略。','Board Post Map'),
    'sign_safety': spec('sign','白い縦長の交通安全看板','R181',2400,'左',.325,
        '植栽の上に見える細長い白地と両脇の縁板。上端3.0 m、黒・赤の縦書き。','読める「交差点」「スピード落として」のみ自作字形で再現。下の文言、紋章の細部は省略。','Board Edge Ink','traffic'),
    'sign_round_back': spec('sign','丸板の裏側と取付金具','R195',2600,'右',.844,
        '板上端2.5 m、白っぽい支柱と銀灰の折り返し、上下二段の金具を見せる。','表示面は未確認。比較時に裏金具が見える面を−Yとする。','Board Post Clamp','traffic'),
    'sign_green_case': spec('sign','住宅前の緑色の箱形設備','R209',2900,'左',.108,
        '台帳は小型掲示板。拡大では白い壁付けケース・透明風防・緑の筐体と受話器状の部品が見える。箱幅0.58 m、高さ0.52 m。',
        '公衆電話様の外観。機種・表示・取付高さは推定。配置時の壁面中心高は約1.35 m。','Board Case Handset'),
    'sign_boundary': spec('sign','境界上の横長看板','R213',2900,'右',.619,
        '境界上に白地の横長面、青・赤の帯と緑の下端。面幅1.12 m、高さ0.65 m。','確実に読める「石」だけ採字。細字と右側の人物の個体情報は省略。配置時は境界上面に合わせる。','Board Ink','traffic'),
    'sign_40_parking': spec('sign','最高速度40と駐車禁止','R267',3900,'左',.255,
        '白柱に赤縁の丸板二枚。上が青数字40、下が青地に赤い左上から右下への斜線。上端3.0 m、直径0.54 m。','書体、板径と間隔は写真からの推定。','Board Post Digit Slash','traffic'),
    'sign_green_white': spec('sign','擁壁際の白緑の小看板','R272',4000,'右',.600,
        '草際に白地の小さな縦板、緑の裾と中央上部の青・緑・橙赤の図形。板高さ0.50 m。','表示内容と支柱の埋込みは不詳。配置の基準面は擁壁上の地面。','Board Mark','traffic'),
    'sign_triangle_back': spec('sign','三角形の標識裏面','R279',4100,'右',.628,
        '宅地壁前の白い柱と三角に見える明灰の板、背面に二つの取付金具。上端2.0 m。','斜めから見た板の下隅は不鮮明。表示内容は未確認。裏金具を−Y側に配置。','Board Post Clamp','traffic'),
    'shed_red': spec('shed','赤茶の縦張り小屋','R138',1800,'右',.913,
        '赤茶の縦張り壁、明灰の妻、暗い軒の出と端鼻、足元の低い基礎。棟高3.30 m、道路側の妻幅6.40 m、推定奥行5.10 m。',
        '画面外に続く妻の端、反対面・背面・開口は不詳。見えない出入口を追加していない。','Siding Roof Gable Foundation'),
}

# 画面周辺の透視拡大を含め、実写の板の投影幅／高さに合わせる。
# R195 は約0.65、R279 は約0.56。上り車から見えるのはいずれも裏側。
SPECS['sign_round_back']['camera_yaw_deg'] = -21
SPECS['sign_triangle_back']['camera_yaw_deg'] = -40


def col(b, name, rgb, style='paint'):
    return b.mat(name, rgb, style)


def prism(b,name,outline,y,depth,mat):
    """CCW viewed from -Y. All faces point outwards."""
    if sum(x*z2-x2*z for (x,z),(x2,z2) in zip(outline,outline[1:]+outline[:1])) < 0:
        outline = list(reversed(outline))
    n=len(outline)
    vs=[(x,s,z) for s in (y,y+depth) for x,z in outline]
    fs=[tuple(range(n)),tuple(range(2*n-1,n-1,-1))]
    fs += [(i,n+i,n+(i+1)%n,(i+1)%n) for i in range(n)]
    b.mesh(name,vs,fs,mat)


def disk(b,name,x,y,z,r,depth,mat,n=28):
    pts=[(x+r*math.cos(i*2*math.pi/n),z+r*math.sin(i*2*math.pi/n)) for i in range(n)]
    prism(b,name,pts,y,depth,mat)


def stroke(b,name,points,y,width,mat,thickness=.001):
    # Flat strips retain the painted appearance from an oblique driving angle.
    for (x,z),(xx,zz) in zip(points,points[1:]):
        dx,dz=xx-x,zz-z
        length=math.hypot(dx,dz)
        if length < 1e-7:
            continue
        nx,nz=-dz*width/(2*length),dx*width/(2*length)
        prism(b,name,[(x+nx,z+nz),(x-nx,z-nz),(xx-nx,zz-nz),(xx+nx,zz+nz)],y,thickness,mat)


def rect(b,name,x,y,z,w,h,m,d=.012):
    b.box(name,(x,y+d/2,z),(w,d,h),m)


def gate(key,b):
    gray=col(b,'Masonry',(132,127,117),'stone')
    edge=col(b,'Coping',(114,110,102),'stone')
    dark=col(b,'GateDark',(61,57,54),'metal')
    metal=col(b,'GateSilver',(164,163,149),'metal')
    if key=='gate_scissor':
        bronze=col(b,'GateBronze',(115,108,89),'metal')
        for x in (-1.55,1.55):
            b.box('GatePost',(x,0,.575),(.086,.087,1.15),bronze)
        for j in range(19):
            x=-1.50+j*3/19
            for base in (.18,.61):
                for y,ends in ((-.02,(base,base+.43)),(.02,(base+.43,base))):
                    b.beam('Lattice',(x,y,ends[0]),(x+3/19,y,ends[1]),.034,.024,bronze)
        for x in (-1.48,0,1.48):
            b.box('GateCarrier',(x,0,.56),(.045,.06,.95),bronze)
            disk(b,'Wheel',x,-.034,.071,.071,.068,dark,12)
        return
    if key=='gate_entry':
        for x in (-1.855,1.855):
            for row in range(6):
                for j in range(2):
                    b.box('PierCourse',(x,-.205+j*.41,.102+row*.203),(.55,.406,.199),gray)
            b.box('Cap',(x,0,1.245),(.58,.85,.053),edge)
            b.box('PierSideReturn',(x+math.copysign(.57,x),.055,.47),(.60,.36,.94),gray)
        return
    if key=='gate_brick':
        brick=[col(b,'Brick'+str(i),c,'stone') for i,c in enumerate([(143,91,70),(155,102,79),(138,90,75)])]
        mortar=col(b,'BrickMortar',(111,99,91),'stone')
        for center,w in ((-.855,.34),(1.785,2.20)):
            b.box('PierCore',(center,0,.62),(w,.30,1.24),mortar)
            for row in range(17):
                left=center-w/2
                stop=left+w
                x=left-(row%2)*.111
                while x<stop:
                    a,c=max(x,left),min(x+.222,stop)
                    if c-a>.014:
                        b.box('PierBrick',((a+c)/2,0,.038+row*.073),(c-a-.009,.313,.066),brick[(row+round(x*10))%3])
                    x+=.222
        b.box('GateSill',(0,0,.11),(1.36,.20,.22),gray)
        # Two opaque louvred leaves stand inside independent stiles.
        louvre=col(b,'GateLouvre',(64,65,68),'metal')
        shadow=col(b,'GateRecess',(39,39,42),'metal')
        handle=col(b,'GateHandle',(104,105,105),'metal')
        for center in (-.329,.329):
            b.box('GateRecess',(center,.018,.69),(.600,.034,.84),shadow)
            for dx in (-.302,.302):
                b.box('GateFrame',(center+dx,0,.69),(.036,.075,.89),dark)
            for z in (.265,1.116):
                b.box('GateRail',(center,0,z),(.62,.075,.039),dark)
            for i in range(19):
                z=.288+i*.044
                # Folded blade, slightly deeper and angled down towards the road.
                x=center-.288
                vs=[(xx,y,h) for xx in (x,x+.576)
                    for y,h in ((-.043,z),(-.018,z+.039),(-.008,z+.039),(-.033,z))]
                fs=[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
                b.mesh('GateLouvre',vs,fs,louvre)
            x=math.copysign(.060,center)
            b.box('GateHandlePlate',(x,-.044,.86),(.036,.021,.12),handle)
            b.box('GateHandle',(x,-.068,.86),(.022,.040,.082),dark)
        return
    glass=col(b,'GateFrosted',(153,152,139))
    flute=col(b,'GateFlute',(161,161,149))
    for x in (-1.22,1.22):
        b.box('Post',(x,0,.65),(.13,.18,1.30),gray)
    for x in (-.585,.585):
        b.box('GatePanel',(x,.014,.623),(1.09,.029,1.06),glass)
        for dx in (-.554,.554):
            b.box('GateFrame',(x+dx,0,.62),(.068,.069,1.16),metal)
        for z in (.079,1.164):
            b.box('GateRail',(x,0,z),(1.13,.067,.068),metal)
        for i in range(28):
            b.box('GateFlute',(x-.509+i*.0377,-.004,.623),(.007,.008,1.012),flute)
        handle_x=math.copysign(.092,x)
        b.box('GateHandle',(handle_x,-.073,.635),(.028,.030,.17),metal)
        for z in (.555,.715):
            b.box('GateHandleFoot',(handle_x,-.050,z),(.032,.055,.028),metal)


def bollard(key,b):
    black=col(b,'PostBlack',(43,44,41),'metal')
    cream=col(b,'PostWhite',(222,224,220),'metal')
    yellow=col(b,'Amber',(245,174,30))
    orange=col(b,'Orange',(232,85,50))
    if key=='bollard_white':
        concrete=col(b,'BaseConcrete',(171,168,157),'stone')
        b.box('Base',(0,.03,.045),(.42,.26,.09),concrete)
        b.rod('Post',(0,0,.089),(-.033,0,.85),.024,cream,10)
        reflector=col(b,'ReflectorOrange',(235,151,88))
        disk(b,'Reflector',-.026,-.035,.72,.073,.023,reflector,16)
        return
    if key=='bollard_orange':
        b.rod('Base',(0,0,0),(0,0,.025),.104,orange,18)
        b.rod('Post',(0,0,.024),(0,0,.80),.043,orange,18)
        for z in (.61,.683,.75):
            b.rod('Reflector',(0,0,z),(0,0,z+.024),.0438,cream,18)
        return
    h=.75 if key=='bollard_red' else .80
    body=col(b,'PostBrown',(75,64,57),'metal') if key=='bollard_red' else black
    r=.049
    b.rod('Post',(0,0,0),(0,0,h-.034),r,body,16)
    b.rod('Reflector',(0,0,h-.145),(0,0,h-.078),r+.0009,orange if key=='bollard_red' else yellow,16)
    n=16
    rings=[(h-.046,r*1.05),(h-.020,r*.91),(h-.007,r*.60),(h,r*.30)]
    vs=[(rr*math.cos(i*math.tau/n),rr*math.sin(i*math.tau/n),z) for z,rr in rings for i in range(n)]
    fs=[tuple(reversed(range(n))),tuple(range(3*n,4*n))]
    fs += [(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(3) for i in range(n)]
    b.mesh('Cap',vs,fs,body)

# 手描き文字の折線。各点は左上原点の 0..9 格子。
GLYPHS={
    '交':'40 51/12 82/33 15/63 85/24 45 67 88/75 57 38 19',
    '差':'20 31/70 61/12 82/43 53/24 74/15 85/35 26 08/37 77/57 59/29 89',
    '点':'50 55/51 81/24 74 76 26 24/28 19/48 49/68 69/88 99',
    'ス':'13 73 65 47 19/55 88',
    'ピ':'20 28 78/23 64 81/80 91 82 71 80',
    'ー':'51 58',
    'ド':'30 38/33 65/60 71/80 91',
    '落':'11 91/30 32/70 72/14 24/15 26/26 18/54 44/53 83 65 46/54 86/47 87 89 49 47',
    'と':'30 45/75 54 35 26 27 38 78',
    'し':'31 36 37 48 68 87',
    'て':'12 82 63 44 35 36 47 68',
    '石':'11 91/41 34 25 07/35 85 89 39 35',
    '4':'65 15 60 68','0':'32 41 61 72 76 67 47 36 32',
}
def glyph(b,name,c,x,z,w,h,y,mat):
    for path in GLYPHS[c].split('/'):
        points=[(x+(int(p[0])/9-.5)*w,z+(.5-int(p[1])/9)*h) for p in path.split()]
        stroke(b,name,points,y,w*.092,mat)


def shed(b):
    base=col(b,'Concrete',(133,130,115),'stone')
    wall=col(b,'SidingBase',(139,85,68),'wood')
    ribs=[col(b,'SidingTone'+str(i),c,'wood') for i,c in enumerate(((148,92,75),(144,87,69),(151,95,79)))]
    roof=col(b,'RoofIron',(86,67,64),'metal')
    fascia=col(b,'Fascia',(108,71,60),'wood')
    upper=col(b,'GableCream',(191,181,158))
    trim=col(b,'SillWood',(93,67,56),'wood')
    width,depth,eave,ridge=6.4,5.1,2.50,3.30
    b.box('Foundation',(0,0,.105),(width+.04,depth+.04,.21),base)
    b.box('SidingBody',(0,0,(eave+.20)/2),(width,depth,eave-.20),wall)
    # Asymmetric painted boards with a narrow lip catch the light grazing the wall.
    for side in (-1,1):
        y=side*(depth/2+.009)
        for i in range(48):
            x=-width/2+(i+.5)*width/48
            b.box('SidingBoard',(x,y,1.35),(width/48-.005,.021,2.30),ribs[(i*13+i//4)%3])
        for i in range(37):
            yside=-depth/2+(i+.5)*depth/37
            b.box('SidingReturn',(side*(width/2+.009),yside,1.35),(.021,depth/37-.005,2.30),ribs[(i*7+i//3)%3])
        yface=side*(depth/2+.018)
        prism(b,'Gable', [(-width/2,eave),(width/2,eave),(0,ridge)],min(yface,yface+side*.065),.065,upper)
        for i in range(-20,21):
            x=i*.15
            height=(ridge-eave)*(1-abs(x)/(width/2))-.04
            if height>0:
                b.box('GableBatten',(x,yface+side*.067,eave+height/2),(.019,.014,height),upper)
        b.box('Sill',(0,side*(depth/2+.031),.222),(width,.044,.050),trim)
    span=width/2+.34
    outer=eave-.34*(ridge-eave)/(width/2)
    for sign in (-1,1):
        x=span*sign
        prism(b,'RoofSlope',[(0,ridge+.065),(x,outer+.065),(x,outer),(0,ridge)],-depth/2-.37,depth+.74,roof)
        for side in (-1,1):
            b.beam('RoofFascia',(0,side*(depth/2+.375),ridge+.028),(x,side*(depth/2+.375),outer+.028),.080,.060,fascia)
            for i in range(1,5):
                xrun=sign*i*.69
                z=ridge-abs(xrun)*(ridge-eave)/(width/2)-.045
                b.box('RoofOutrigger',(xrun,side*(depth/2+.18),z),(.080,.37,.075),trim)
    b.box('RoofRidge',(0,0,ridge+.075),(.105,depth+.77,.044),roof)


def sign(key,b):
    white=col(b,'FaceWhite',(232,234,225))
    grey=col(b,'Aluminium',(159,161,154),'metal')
    dark=col(b,'Fitting',(93,98,93),'metal')
    blue=col(b,'RoadBlue',(35,92,168))
    red=col(b,'RoadRed',(207,57,53))
    green=col(b,'GrassGreen',(94,151,78))
    def pole(h,x=0,y=.050):
        b.rod('Post',(x,y,0),(x,y,h),.026,white,12)
    def board(x,z,w,h):
        rect(b,'BoardFrame',x,-.006,z,w+.018,h+.018,grey,.036)
        rect(b,'BoardFace',x,-.012,z,w,h,white,.006)
    if key in ('sign_round_back','sign_triangle_back'):
        rnd=key=='sign_round_back'
        h,r=(2.50,.265) if rnd else (2.0,.25)
        z=h-r
        if rnd:
            disk(b,'BoardLip',0,.014,z,r,.026,dark)
            disk(b,'BoardBack',0,.008,z,r-.012,.006,grey)
        else:
            prism(b,'BoardBack',[(-r,z-r),(r,z-r),(0,h)],.008,.022,grey)
        pole(h-.075,0,-.047)
        for dz in (-.112,.108):
            ww=.33 if rnd else (.31 if dz<0 else .15)
            rect(b,'ClampRail',0,-.016,z+dz,ww,.031,dark,.025)
            rect(b,'ClampBand',0,-.083,z+dz,.072,.028,grey,.060)
        return
    if key=='sign_40_parking':
        pole(2.94)
        for i,z in enumerate((2.73,2.17)):
            disk(b,'BoardRolledLip',0,-.012,z,.27,.028,grey,48)
            disk(b,'BoardRedRing',0,-.015,z,.265,.003,red,48)
            disk(b,'BoardFace',0,-.018,z,.206,.003,blue if i else white,48)
            rect(b,'Clamp',0,.035,z,.30,.025,grey,.031)
        pts=[(-.151,2.318),(.151,2.022)]
        stroke(b,'Slash',pts,-.021,.053,red)
        stroke(b,'Digit4',[(0,2.704),(-.128,2.704),(-.042,2.832),(-.042,2.631)],-.022,.027,blue)
        stroke(b,'Digit0',[(.045,2.806),(.070,2.830),(.102,2.828),(.125,2.799),(.129,2.674),(.112,2.643),(.078,2.636),(.049,2.651),(.039,2.686),(.041,2.78),(.045,2.806)],-.022,.024,blue)
        return
    if key=='sign_crossing':
        pole(2.33)
        pts=[(-.275,1.85),(.275,1.85),(.275,1.97),(.023,2.40),(-.023,2.40),(-.275,1.97)]
        prism(b,'BoardRim',pts,-.019,.025,white)
        prism(b,'BoardBlue',[(x*.95,2.10+(z-2.10)*.95) for x,z in pts],-.023,.004,blue)
        for x,z,s,direction in ((-.067,2.197,1,1),(.096,2.133,.67,-1)):
            disk(b,'IconHead',x,-.027,z,.034*s,.003,white,12)
            def body(coords,width):
                stroke(b,'IconPerson',[(x+direction*xx*s,z+zz*s) for xx,zz in coords],-.028,width*s,white)
            body([(0,-.043),(-.024,-.112),(-.018,-.171)],.043)
            body([(-.007,-.068),(.021,-.11),(.074,-.136)],.022)
            body([(-.011,-.065),(-.058,-.095),(-.081,-.152)],.019)
            body([(-.023,-.163),(-.065,-.209),(-.096,-.251)],.026)
            body([(-.017,-.162),(.035,-.204),(.065,-.246)],.027)
        for j in range(4):
            x=-.18+j*.099
            prism(b,'IconCrosswalk',[(x-.026,1.892),(x+.025,1.892),(x+.049,1.925),(x+.006,1.925)],-.028,.002,white)
        return
    if key=='sign_green_case':
        boxgreen=col(b,'PhoneGreen',(107,163,79))
        recess=col(b,'CaseShadow',(60,68,61))
        rect(b,'BoardBacking',0,.08,.26,.59,.52,grey,.035)
        rect(b,'CaseInterior',0,.069,.26,.54,.46,recess)
        for x in (-.288,.288):
            b.box('CaseSide',(x,-.044,.26),(.021,.25,.52),white)
        for z in (.016,.50):
            b.box('CaseShelf',(0,-.045,z),(.60,.28,.029),white)
        b.box('CaseTerminal',(.025,-.021,.22),(.31,.15,.27),boxgreen)
        rect(b,'CaseDisplay',.052,-.103,.27,.120,.044,recess)
        for x in (-.115,-.079):
            b.box('Handset',(x,-.106,.23),(.034,.046,.17),boxgreen)
        for z in (.149,.310):
            b.box('HandsetEnd',(-.095,-.115,z),(.078,.064,.041),boxgreen)
        return
    if key=='sign_map':
        for x in (-1.03,1.03):
            b.box('Post',(x,.06,.61),(.097,.103,1.22),white)
        board(0,1.16,3.1,1.26)
        pale=col(b,'MapBlue',(177,210,225))
        navy=col(b,'MapHeader',(63,91,143))
        rect(b,'MapField',0,-.015,1.14,1.58,1.04,pale,.003)
        rect(b,'MapHeader',0,-.018,1.707,1.59,.103,navy,.003)
        for j,points in enumerate((
            [(-.68,.65),(-.40,.81),(-.26,1.04),(.06,1.14),(.25,1.37),(.66,1.54)],
            [(-.76,1.29),(-.39,1.24),(-.09,1.11),(.17,1.02),(.35,.79),(.69,.70)],
            [(-.49,1.60),(-.36,1.42),(-.38,1.25),(-.26,1.04),(-.18,.65)],
            [(.28,1.61),(.25,1.37),(.36,1.21),(.40,1.01),(.67,.93)])):
            stroke(b,'MapRoute',points,-.019-j*.0007,.014 if j!=1 else .021,white)
        sky=col(b,'ScenerySky',(173,200,200))
        earth=col(b,'SceneryEarth',(154,153,111))
        for side in (-1,1):
            for j in range(4):
                x,z=side*1.167,.736+j*.280
                rect(b,'MapInset',x,-.016,z,.651,.245,sky,.003)
                pts=[(x-.325,z-.118),(x+.325,z-.118),(x+.325,z-.015),(x+.145,z+.025),
                     (x+.09,z-.002),(x-.095,z+.060-j*.010),(x-.325,z+.008)]
                prism(b,'MapLandscape',pts,-.020,.003,green if (j+side)%2 else earth)
        return
    if key=='sign_safety':
        board(0,1.50,.46,2.96)
        for x in (-.235,.235):
            b.box('Edge',(x,.003,1.50),(.037,.071,3.0),grey)
        darkink=col(b,'BlackInk',(59,58,56))
        for string,start,step,mat in [('交差点',2.59,.193,darkink),('スピード落として',1.96,.170,red)]:
            for j,c in enumerate(string):
                glyph(b,'Ink',c,0,start-j*step,.144,.153,-.016,mat)
        return
    if key=='sign_green_white':
        board(0,.27,.39,.50)
        rect(b,'MarkFoot',0,-.016,.082,.38,.112,green,.004)
        # 上の小さな色面だけを手描きする。下の細字は判読不能。
        for i,(x,z,m) in enumerate(((-.030,.342,red),(-.013,.376,green),(.025,.350,blue),(.009,.323,green))):
            shape=[(x-.016,z-.025),(x+.013,z-.017),(x+.021,z+.007),(x+.007,z+.025),(x-.010,z+.018)]
            prism(b,'MarkEmblem',shape,-.019-i*.0015,.001,m)
        return
    if key=='sign_boundary':
        board(0,.34,1.12,.65)
        darkink=col(b,'BlackInk',(68,72,74))
        glyph(b,'Ink', '石',-.453,.579,.104,.096,-.019,darkink)
        for z,h,m,w,x in ((.080,.079,green,1.09,0),(.142,.023,red,.61,-.18),(.425,.018,blue,.70,-.15)):
            rect(b,'InkBand',x,-.018,z,w,h,m,.003)
        disk(b,'InkDot',.488,-.017,.581,.042,.003,red,16)


def build(key,b):
    group=SPECS[key]['group']
    if group=='gate':
        gate(key,b)
    elif group=='bollard':
        bollard(key,b)
    elif group=='shed':
        shed(b)
    else:
        sign(key,b)
