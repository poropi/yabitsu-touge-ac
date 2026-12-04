"""道に面した約3 mに枝先を集めた、16 × 64 m の竹やぶ。"""
import math
import random
from mathutils import Vector
from flora import PlantMesh


def bamboo_edge(height, material, bounds):
    rng = random.Random(702206)
    uniform = rng.uniform
    mesh = PlantMesh(bounds[0])
    single_sided_faces = []
    margin_canes = []
    xmin, xmax, ymin, ymax = bounds

    def within(points):
        return all(xmin <= p.x <= xmax and ymin <= p.y <= ymax for p in points)

    def tube(a, b, r0, r1, sides=4, phase=0):
        axis = (b-a).normalized()
        # 直立にも傾いた側枝にも使える断面。
        u = axis.cross(Vector((0,1,0))).normalized()
        v = axis.cross(u)
        spokes = [math.cos(phase+i*math.tau/sides)*u+math.sin(phase+i*math.tau/sides)*v for i in range(sides)]
        for i, n in enumerate(spokes):
            m = spokes[(i+1)%sides]
            points = [a+r0*n,a+r0*m,b+r1*m,b+r1*n]
            if within(points):
                single_sided_faces.append(len(mesh.faces))
                mesh.face(points,15,[(i/sides,0),((i+1)/sides,0),((i+1)/sides,1),(i/sides,1)])

    def twig(a,b,radius):
        across=(b-a).cross(Vector((0,1,0))).normalized()*radius
        points=[a-across,a+across,b]
        if within(points):
            mesh.face(points,15,[(0,0),(1,0),(.50,1)])

    def spray(root, angle, reach, fall, width, tile):
        # 一枚は一つの枝先。幅方向もひねり、下向き・斜め・ほぼ水平を混ぜる。
        roll = uniform(-1.02,1.02)
        side = Vector((-math.sin(angle)*math.cos(roll), math.cos(angle)*math.cos(roll),math.sin(roll)))*width*.5
        tip = root + Vector((reach*math.cos(angle), reach*math.sin(angle), fall))
        points = [tip-side, tip+side, root]
        if within(points):
            mesh.face(points,tile,[(0,1),(1,1),(.5,0)])

    def fan(p, angle, scale, tile_pool, count, dipping=True):
        for j in range(count):
            a = angle + uniform(-1.30,1.30)
            reach = scale*uniform(.37,.78)
            dz = scale*uniform(-.90,-.16) if dipping else scale*uniform(.28,.95)
            spray(p, a, reach, dz, scale*uniform(.46,.90),rng.choice(tile_pool))

    def bamboo(x,y,h,lean,edge):
        base = Vector((x,y,height(x,y)-.012))
        spin = uniform(0,math.tau)
        radius = uniform(.032,.066)
        def spine(t):
            return base+Vector((lean[0]*t**1.9,lean[1]*t**1.9,h*t))
        segments=3 if edge else 2
        for j in range(segments):
            lo,hi=j/segments,(j+1)/segments
            tube(spine(lo),spine(hi),radius*(1-.75*lo),radius*(1-.75*hi),5 if edge else 4,spin)
        if edge:
            margin_canes.append((base,h,lean))
        branch_count = 8 if edge else 4
        for j in range(branch_count):
            t = .23 + .74*(j+uniform(0,.7))/branch_count if edge else .46+.50*(j+.5)/branch_count
            a = spin+2.39996*j+uniform(-.4,.4)
            if edge and j%2==0:
                a = math.pi + uniform(-1.18,1.18)
            length = uniform(.85,1.65)*(1.32-.50*t)
            start = spine(t)
            direction = Vector((math.cos(a),math.sin(a),0))
            lift = uniform(.1,.46)
            middle = start + length*(direction*.58+Vector((0,0,lift)))
            end = start + length*(direction+Vector((0,0,lift-uniform(.06,.31))))
            # 粗い幹の奥行きは残し、細い枝に面数を使いすぎない。
            twig(start,end,.010)
            pool = (0,1,2,3,6,7,14) if t>.63 else (2,3,4,5,13)
            for pos in (middle,end):
                fan(pos,a,uniform(.68,1.08),pool,4 if edge else 3)
        fan(spine(.98), spin, uniform(.60,.98), (0,1,2,6,14),6)

    # 林縁の稈。株間と背丈に数m単位のまとまりを作り、天端を平らにしない。
    y=ymin+.85
    while y<ymax-.65:
        crown = 5.0+1.25*math.sin(.26*y+.4)+.65*math.sin(.67*y)
        cx=uniform(2.1,3.5)
        for j in range(rng.randint(3,5)):
            x=cx+uniform(-.68,.80)
            yy=y+uniform(-.63,.63)
            bamboo(x,yy,crown*uniform(.72,1.13),(uniform(-1.25,.38),uniform(-.85,.85)),True)
        y+=uniform(1.20,1.92)
    # 奥の稈と樹冠。高さの違う株を重ねる。
    for _ in range(58):
        x,y=uniform(4.2,14.7),uniform(ymin+1.1,ymax-1.1)
        h=uniform(6.4,9.9)+.9*math.cos(y*.22+x*.31)
        for _ in range(rng.randint(2,3)):
            bamboo(x+uniform(-.60,.60),y+uniform(-.67,.67),h*uniform(.83,1.09),
                   (uniform(-1.4,.94),uniform(-1.15,1.15)),False)

    # 林縁の中段を埋める長い側枝。枝ごとに弓なりにたわみ、その曲線に
    # 沿って葉を付ける。足元から上部へ続く、奥行きのある葉の塊にする。
    for base,h,lean in margin_canes:
        for j in range(4):
            t=.23+.16*j+uniform(-.07,.07)
            root=base+Vector((lean[0]*t**1.9,lean[1]*t**1.9,h*t))
            end=Vector((uniform(.38,1.80),root.y+uniform(-1.9,1.9),root.z+uniform(-.75,.35)))
            if j==3: end.x+=uniform(.10,.90)
            a=math.atan2(end.y-root.y,end.x-root.x)
            previous=root
            rise=uniform(.33,.78)
            for n in range(1,5):
                f=n/4
                p=root.lerp(end,f)+Vector((0,0,rise*math.sin(f*math.pi)))
                twig(previous,p,.007)
                fan(p,a+uniform(-.44,.44),uniform(.78,1.12),
                    (0,1,3,6,7,14) if j>1 else (0,2,3,4,13),3)
                previous=p

    # 根元〜中段の道側。連なるつるには小葉を付け、竹の葉先とは形を変える。
    for _ in range(500):
        y=uniform(ymin+.60,ymax-.60)
        x=uniform(.33,1.90) + .16*math.sin(.43*y)
        z=height(x,y)
        a=uniform(0,math.tau)
        h=uniform(.45,2.25)*(1+.32*math.sin(.32*y))
        base=Vector((x,y,z))
        previous=base
        for j in range(4):
            t=(j+1)/4
            p=base+Vector((.28*math.cos(a+2*t),.55*math.sin(a+2*t),h*t))
            twig(previous,p,.004)
            previous=p
            fan(p, a+2.2*j,uniform(.43,.73),(8,9,10) if j%3 else (4,5,13),4)
    for _ in range(300):
        x,y=uniform(.19,1.75),uniform(ymin+.45,ymax-.45)
        fan(Vector((x,y,height(x,y))),uniform(0,math.tau),uniform(.32,.63),(12,12,13),4,False)
    # 舗装との境を這うつると短い笹。枝を道に沿って寝かせるため、
    # 路肩の外へ飛び出さずに落ち葉の帯を覆う。
    y=ymin+.4
    while y<ymax-.6:
        x=uniform(.10,.61)+.09*math.sin(y*.72)
        z=height(x,y)
        root=Vector((x,y,z+.015))
        direction=rng.choice((-1,1))
        for n in range(3):
            end=root+Vector((uniform(-.02,.19),direction*uniform(.12,.30),uniform(.04,.17)))
            twig(root,end,.005)
            for j in range(4):
                angle=direction*math.pi/2+uniform(-.75,.45)
                spray(end,angle,uniform(.18,.42),uniform(-.09,.26),uniform(.18,.35),
                      rng.choice((8,9,10,13,4)))
            root=end
        y+=uniform(.26,.53)
    # クズの匍匐茎を道に平行に通す。先端が低く折れ、直接道路へ
    # 顔を向けたときも茶色の地面が連続した帯として露出しない。
    y=ymin+.7
    while y<ymax-.8:
        across=uniform(.30,.68)
        base=Vector((across,y,height(across,y)+uniform(.08,.32)))
        direction=rng.choice((-1,1))
        for j in range(3):
            dy=direction*(j-1)*.29
            q=base+Vector((.12*math.sin(j+base.y*.4),dy,.09*math.sin(j)))
            for n in range(5):
                # 地面を這う枝では幅を沿道方向に使い、先端に別々の高さを与える。
                x=uniform(.008,.19) if n<3 else uniform(.4,1.25)
                end=Vector((x,q.y+uniform(-.57,.57),height(x,q.y)+uniform(.04,.28)))
                spread=uniform(.14,.33)
                corner1=end+Vector((uniform(0,.08),spread,uniform(-.02,.13)))
                corner2=end+Vector((uniform(0,.08),-spread,uniform(-.02,.13)))
                pts=[corner1,corner2,q+Vector((.16,0,.13))]
                if within(pts):
                    mesh.face(pts,rng.choice((8,9,10,4,13)),[(0,1),(1,1),(.5,0)])
        y+=uniform(.47,.74)
    # 幅約2 mの草本層。匍匐茎が作る小山を不揃いな三角に割り、
    # 低い部分では落ち葉が途切れ途切れにのぞく。全頂点は土より上。
    rows=[]
    for j in range(145):
        y=ymin+(ymax-ymin)*j/144
        row=[]
        for i,base_x in enumerate((.0,.22,.65,1.1,1.60,2.18,2.80,3.70,4.85,6.0)):
            x=(uniform(.003,.019) if i==0 else base_x+uniform(-.085,.085))
            yy=y if j in (0,144) else y+uniform(-.09,.09)
            envelope=1-math.exp(-x*3.6)
            rise=(.03+envelope*(.17+.12*math.sin(yy*1.37+x*1.7)+.08*math.sin(yy*3.7-x)))
            lift=uniform(.002,.014) if i==0 else rise+uniform(.0,.064)
            row.append(Vector((x,yy,height(x,yy)+lift)))
        rows.append(row)
    for j in range(len(rows)-1):
        for i in range(len(rows[j])-1):
            a,b=rows[j][i:i+2]
            d,c=rows[j+1][i:i+2]
            for pts in ((a,b,c),(a,c,d)):
                if rng.random()<.055+.025*i: continue
                # 写真の葉脈を持つ葉群の異なる部分を回転して使う。
                uv=[(.06,.08),(.91,.15),(.20,.91)]
                spin=rng.randrange(3)
                single_sided_faces.append(len(mesh.faces))
                mesh.face(pts,11,uv[spin:]+uv[:spin])
    # 林内の低い笹。正面の枝間から地平線が抜ける部分にも暗い葉の層が続く。
    for _ in range(300):
        x,y=uniform(2.8,8.4),uniform(ymin+.9,ymax-.9)
        z=height(x,y)+uniform(.48,2.75)
        a=uniform(0,math.tau)
        for j in range(3):
            p=Vector((x+.44*math.cos(a+j),y+.44*math.sin(a+j),z+.24*j))
            fan(p,a+j,uniform(1.00,1.32),(4,5,5,13),3)
    ob=mesh.finish(6,material)
    ob.data.materials.append(material("bamboo_solids"))
    for i in single_sided_faces:
        ob.data.polygons[i].material_index=1
    return ob
