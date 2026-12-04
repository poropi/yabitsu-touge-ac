"""G02 の見本区画に植生を作る。地面高は呼び出し側の関数から読む。"""
import math
import random

import bpy


def _tile_uv(tile, u, v):
    # 半画素＋余白。透明部は make_foliage.py 側で葉の縁の色を延ばしている。
    inset = 2 / 256
    return ((tile % 4 + inset + u*(1-2*inset)) / 4,
            1 - (tile // 4 + inset + (1-v)*(1-2*inset)) / 4)


class PlantMesh:
    """葉板、枝、稈を一材質の一メッシュにまとめる。"""
    def __init__(self, min_x):
        self.min_x = min_x
        self.vertices = []
        self.faces = []
        self.uvs = []

    def face(self, points, tile, uvs):
        idx = len(self.vertices)
        self.vertices.extend(points)
        self.faces.append(tuple(range(idx, idx+len(points))))
        self.uvs.extend(_tile_uv(tile,*p) for p in uvs)

    def card(self, x, y, z, width, height, angle, tile, lean=(0,0), flip=False, rise=0):
        dx,dy=math.cos(angle)*width/2,math.sin(angle)*width/2
        lx,ly=lean
        points=[(x-dx,y-dy,z-rise/2),(x+dx,y+dy,z+rise/2),
                (x+dx+lx,y+dy+ly,z+height+rise/2),
                (x-dx+lx,y-dy+ly,z+height-rise/2)]
        if any(px < self.min_x for px,py,pz in points):
            return
        u0,u1=(1,0) if flip else (0,1)
        self.face(points,tile,[(u0,0),(u1,0),(u1,1),(u0,1)])

    def twig(self, begin, end, root_r, tip_r, tile=10):
        """葉を支える枝。根元を親枝に重ね、小枝は両面板で残す。"""
        from mathutils import Vector
        a,b=Vector(begin),Vector(end)
        axis=(b-a).normalized()
        perp=axis.cross(Vector((0,0,1)))
        if perp.length < .0001: perp=axis.cross(Vector((0,1,0)))
        perp.normalize()
        other=axis.cross(perp).normalized()
        normals=(other,) if root_r<.014 else (perp,other)
        for direction in normals:
            points=[tuple(a-root_r*direction),tuple(a+root_r*direction),
                    tuple(b+tip_r*direction),tuple(b-tip_r*direction)]
            if min(p[0] for p in points)>=self.min_x:
                self.face(points,tile,[(0,0),(1,0),(1,1),(0,1)])

    def wood(self, x, y, z, height, radius, tile, lean, rng):
        bamboo = tile == 10
        sides = 5 if bamboo else 7
        # 節の間隔を幹の見本の高さに応じて同じ程度に保つ。
        segments = max(1, round(height / (1.8 if bamboo else 3.1)))
        spin=rng.uniform(0,math.tau)
        def ring(j):
            t=j/segments
            r=radius*(1-(.49 if bamboo else .62)*t)
            if not bamboo and j==0:
                r*=1.38
            return [(x+t*lean[0]+r*math.cos(spin+math.tau*i/sides),
                     y+t*lean[1]+r*math.sin(spin+math.tau*i/sides),
                     z+t*height) for i in range(sides)]
        for j in range(segments):
            bot,top=ring(j),ring(j+1)
            for i in range(sides):
                k=(i+1)%sides
                self.face([bot[i],bot[k],top[k],top[i]], tile,
                          [(i/sides,0),((i+1)/sides,0),((i+1)/sides,1),(i/sides,1)])

    def finish(self, category, material):
        if not self.faces:
            return None
        name = f'G02_{category:02d}_vegetation'
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices,[],self.faces)
        mesh.update()
        uv = mesh.uv_layers.new(name='UVMap')
        uv.data.foreach_set('uv', [n for pair in self.uvs for n in pair])
        mesh.materials.append(material('foliage'))
        obj=bpy.data.objects.new(name,mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def add_flora(category, height, material, bounds):
    """bounds 内の非道路側にのみ植生を作る。Blender の Z が上、単位は m。"""
    if category not in (2,3,4,5,6,7,10):
        return None
    xmin,xmax,ymin,ymax=bounds
    xmin=max(xmin,0.)
    rng = random.Random(7140+category)
    mesh=PlantMesh(xmin)

    def tuft(x,y,w,h,tiles,n=2):
        # 葉の端も道路・水路を越えない。水路から枝が生えたように見えるのを防ぐ。
        boundary=max(xmin,2.82 if category==10 else 0)
        if x < boundary + w*.53 or x > xmax-w*.5 or y < ymin+w*.5 or y > ymax-w*.5:
            return
        z=height(x,y)-.009
        ang=rng.uniform(0,math.pi)
        for j in range(n):
            mesh.card(x,y,z,w*rng.uniform(.88,1.01),h*rng.uniform(.89,1.04),
                      ang+j*math.pi/n,rng.choice(tiles),
                      (rng.uniform(-.025,.035)*w,rng.uniform(-.05,.05)*w),
                      rng.choice((True,False)))

    if category in (2,3):
        rice=category==3
        dx,dy=(.34,.39) if rice else (.90,.55)
        # 土の畝は x = 0.45 + 0.9n。稲だけは田の両側と横あぜに離隔を取る。
        origin=1.47 if rice else .45
        row=max(0, math.ceil((xmin-origin)/dx))
        while (x:=origin+row*dx)<xmax-.18:
            y=ymin+rng.uniform(.2,.62)
            while y<ymax-.1:
                if rice:
                    if abs(y-12)>.7:
                        xx=x+rng.uniform(-.022,.022)
                        h=rng.uniform(.48,.63)*(1+.045*math.sin(.18*y+.83*x))
                        tuft(xx,y,rng.uniform(.48,.64),h,(0,1),2)
                elif not (row%8==6 or 9 < (y+row//5*3)%24 < 11.4):
                    leafy=(row//3)%2==0
                    tuft(x+rng.uniform(-.024,.024),y,rng.uniform(.36,.56),
                         rng.uniform(.23,.35) if leafy else rng.uniform(.39,.62),
                         (2,) if leafy else (3,),2)
                y+=dy+rng.uniform(-.028,.028)
            row+=1

    if category in (4,5,6,7,10):
        # にじんで繋がる株の群れ。草刈り帯と明るい裸地を群れの間に残す。
        start=max(xmin,2.85 if category==10 else 0)
        area=max(0,xmax-start)*(ymax-ymin)
        counts={4:(.10,5),5:(.50,14),6:(.10,6),7:(.27,9),10:(.215,9)}
        density,clump=counts[category]
        for i in range(round(area*density)):
            cx,cy=rng.uniform(start,xmax),rng.uniform(ymin,ymax)
            kind=rng.random()
            climate=.5+.28*math.sin(.35*cy+.17*cx)+.2*math.cos(.21*cy-.75*cx)
            for j in range(rng.randint(1,clump)):
                x,y=cx+rng.gauss(0,.60),cy+rng.gauss(0,.77)
                if category==4:
                    h=rng.uniform(.055,.13)
                    tuft(x,y,h*1.7,h,(4,),1)
                elif category==5:
                    if climate<.42 and kind<.62:
                        h=rng.uniform(.24,.65)
                        tuft(x,y,h*.85,h,(5,),2)
                    elif kind<.27:
                        h=rng.uniform(.27,.48)
                        tuft(x,y,h*1.75,h,(6,8),2)
                    else:
                        h=rng.uniform(.35,.9)*(.68+.43*climate)
                        tuft(x,y,h*rng.uniform(.74,1.2),h,(4,5) if climate<.48 else (4,),2)
                elif category==6:
                    h=rng.uniform(.18,.47)
                    tuft(x,y,h*1.45,h,(7,9,8),2)
                else:
                    if kind<.30:
                        h=rng.uniform(.20,.61)
                        tuft(x,y,h*1.65,h,(7,6,8),2)
                    elif kind<.58:
                        h=rng.uniform(.23,.6)
                        tuft(x,y,h*1.05,h,(4,),2)
                    else:
                        h=rng.uniform(.36,.95)
                        tuft(x,y,h*1.52,h,(6,8),3)

    if category in (5,6,7):
        # 面で広がる地際の群落。蛇行する切れ目だけ下地がのぞく。
        spacing={5:.37,6:.66,7:.66}[category]
        y=ymin
        while y<ymax:
            x=xmin
            while x<xmax:
                xx=x+rng.uniform(-.19,.19)
                yy=y+rng.uniform(-.21,.21)
                growth=(.41*math.sin(.41*xx+.24*yy)+.31*math.cos(.72*xx-.15*yy)
                        +.17*math.sin(1.35*xx+.64*yy)+.11*math.cos(1.24*yy-.54*xx))
                edge=math.exp(-xx/4.5)
                threshold={5:-.48,6:.09-.25*edge,7:-.18}[category]
                if growth>threshold and xmin+.52<xx<xmax-.55 and ymin+.55<yy<ymax-.55:
                    if category==5:
                        tile=15 if math.sin(.22*yy-.45*xx)+.44*math.cos(.65*xx)>.0 else 14
                        w=rng.uniform(.35,.58); h=rng.uniform(.15,.34)*(.85+.32*growth)
                    elif category==6:
                        tile=rng.choice((9,9,7,6))
                        w=rng.uniform(.52,.86); h=rng.uniform(.29,.71)*(.81+.27*edge)
                    else:
                        tile=rng.choice((7,6,6,8))
                        w=rng.uniform(.55,.95); h=rng.uniform(.22,.50)
                    a=rng.uniform(0,math.pi)
                    z=height(xx,yy)-.037
                    dx=w*.5*math.cos(a);dy=w*.5*math.sin(a)
                    rise=height(xx+dx,yy+dy)-height(xx-dx,yy-dy)
                    if category==5:
                        # 繁った草の列も風向き一方向の垂直な板にせず、株ごとに扇を開く。
                        tuft(xx,yy,w,h,(5,15) if tile==15 else (4,14),2)
                    else:
                        mesh.card(xx,yy,z,w,h,a,tile,(.05,.07),rng.random()>.5,rise=rise)
                    if category!=5 and rng.random()<.60:
                        mesh.card(xx,yy,z,w*.83,h*.91,a+1.52,tile,(.04,-.12),True)
                x+=spacing
            y+=spacing

    if category in (6,7):
        bamboo=category==6
        start=max(xmin,.5 if bamboo else 1.6)
        area=max(0,xmax-start)*(ymax-ymin)
        for i in range(round(area*(.065 if bamboo else .038))):
            cx,cy=rng.uniform(start,xmax),rng.uniform(ymin,ymax)
            # 竹は地下茎に沿う数本組、雑木の幹は単木と株立ちの両方。
            for j in range(rng.randint(2,5) if bamboo else rng.choice((1,1,1,2))):
                x,y=cx+rng.gauss(0,.82 if bamboo else .38),cy+rng.gauss(0,.75)
                if not start<x<xmax-.4 or not ymin+.5<y<ymax-.5:
                    continue
                z=height(x,y)-.03
                h=rng.uniform(4.1,8.4) if bamboo else rng.uniform(4.7,8.8)
                r=rng.uniform(.032,.066) if bamboo else rng.uniform(.11,.23)
                lean=(rng.uniform(-.38,.60),rng.uniform(-.53,.53))
                mesh.wood(x,y,z,h,r,10 if bamboo else 11,lean,rng)
                phase=rng.uniform(0,math.tau)
                count=7
                for n in range(count):
                    a=n*2.40+phase
                    t=(.22 if bamboo else .42)+(.72 if bamboo else .53)*n/(count-1)
                    spread=(.90 if bamboo else 1.52)*(1.30-.65*t)*rng.uniform(.65,1.18)
                    # 枝葉の付け根を幹に寄せ、枝先を外方へ開く。
                    px=x+lean[0]*t+.28*spread*math.cos(a)
                    py=y+lean[1]*t+.28*spread*math.sin(a)
                    if bamboo:
                        root=(x+lean[0]*t,y+lean[1]*t,z+t*h)
                        stem=(root[0]+.50*spread*math.cos(a),root[1]+.50*spread*math.sin(a),root[2]+.20*spread)
                        mesh.twig(root,stem,.018,.010)
                        for j in range(2):
                            phi=a+(j-.5)*.61
                            dist=spread*rng.uniform(.52,.83)
                            leaf=(stem[0]+dist*math.cos(phi),stem[1]+dist*math.sin(phi),stem[2]+(.22+.17*j)*spread)
                            mesh.twig(stem,leaf,.010,.004)
                            mesh.card(leaf[0],leaf[1],leaf[2]-.04,spread*.67,spread*.58,phi+1.36,9,
                                      (.36*spread*math.cos(phi),.36*spread*math.sin(phi)),j%2)
                        continue
                    w=spread*1.84
                    high=spread*(.76 if bamboo else 1.18)
                    mesh.card(px,py,z+t*h,w,high,a+math.pi*.5,9 if bamboo else 12,
                              (spread*math.cos(a),spread*math.sin(a)), n%2)
                    if not bamboo:
                        mesh.card(px,py,z+t*h,w,high*.86,a+.3,12,
                                  (spread*math.cos(a)*.72,spread*math.sin(a)*.72),n%2)
    return mesh.finish(category,material)
