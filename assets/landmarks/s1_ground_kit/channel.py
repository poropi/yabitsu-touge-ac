"""区分10専用。路肩の切断面、浅い水路、積み石を一体の断面で作る。"""
import json
import math
import random

START,END=-20.,44.
LEVEL=-.235


def margins(y):
    """流れに接する砂利州の縁。1条の水面が両端まで切れずにつながる。"""
    left=.21+.055*math.sin(.72*y)+.045*math.sin(.28*y+.8)
    right=1.62+.075*math.sin(.39*y)+.041*math.sin(.91*y)
    return left,right


def atlas(tile,u,v):
    col,row=tile%2,tile//2
    return ((col+.025+.95*u)/2,1-(row+.025+.95*(1-v))/2)


def build_channel(game,make_material,mesh_obj,ground_height):
    rng=random.Random(505013)
    stone=make_material(10,"channel_masonry")
    water=make_material(10,"channel_water")
    bs=next(n for n in water.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
    bs.inputs["Roughness"].default_value=.19
    bs.inputs["IOR"].default_value=1.333
    bs.inputs["Specular IOR Level"].default_value=.50
    spec=json.loads(water["ac_spec"])
    spec["properties"].update(ksAmbient=.39,ksDiffuse=.55,ksSpecular=.55,ksSpecularEXP=65.)
    water["ac_spec"]=json.dumps(spec)

    vs,uv,fs=[],[],[]
    def face(points,coords):
        start=len(vs)
        vs.extend(points)
        uv.extend(coords)
        fs.append(tuple(range(start,start+len(points))))
    def flush(name,mat):
        ob=mesh_obj(name,vs,fs,uv,game)
        ob.data.materials.append(mat)
        vs.clear()
        uv.clear()
        fs.clear()
    def crossing(y):
        top=ground_height(10,2.8,y)
        left,right=margins(y)
        return [(0.,y,0.),(.055,y,-.011),(.082,y,LEVEL+.072),
                (left,y,LEVEL+.0015),(right,y,LEVEL+.0015),(1.8,y,LEVEL+.035),
                (2.8,y,top)]
    step=.40
    ys=[START+i*step for i in range(161)]
    for i,(a,b) in enumerate(zip(ys,ys[1:])):
        cross_a,cross_b=crossing(a),crossing(b)
        for j,tile in [(0,2),(1,2),(2,3),(4,3),(5,2)]:
            points=[cross_a[j],cross_a[j+1],cross_b[j+1],cross_b[j]]
            # 連続した縁石に露出面の幅に沿った肌を貼る。砂利州は別の粒度。
            u0=.05+rng.random()*.36
            width=math.dist(cross_a[j],cross_a[j+1])
            u1=u0+min(.57,width*.72)
            v0=(i%3)*.25
            face(points,[atlas(tile,u0,v0),atlas(tile,u1,v0),atlas(tile,u1,v0+.25),atlas(tile,u0,v0+.25)])
    # 両端の盛土を閉じ、低い角度からも背面の撮影台が透けないようにする。
    for y in (START,END):
        cross=crossing(y)
        for j in range(len(cross)-1):
            p,q=cross[j:j+2]
            points=[(p[0],y,-.77),(q[0],y,-.77),q,p]
            if y==END:
                points.reverse()
            face(points,[atlas(2,u,v) for u,v in [(0,0),(.8,0),(.8,.9),(0,.9)]])
    def wall(y,t,proud):
        top=ground_height(10,2.8,y)
        rise=top-(LEVEL+.035)
        den=math.hypot(rise,1)
        return (1.8+t-proud*rise/den,y,LEVEL+.035+t*rise+proud/den)

    # 自然石を4段に積む。幅・目地・前への張り・角の欠けは石ごとに変える。
    # 6〜8辺の根元と額縁と中心を結び、斜めから見ても額縁と目地に陰が落ちる。
    for row in range(4):
        y=START
        while y<END-.01:
            remaining=END-y
            sw=remaining if remaining<.83 else rng.uniform(.40,.71)
            mid=y+sw*.5
            def course(r):
                if r in (0,4):
                    return r/4
                return r/4+.023*math.sin(mid*.94+r*1.9)+.013*math.sin(mid*2.3-r)
            t0,t1=course(row),course(row+1)
            shape=[(-.49,-.32),(-.33,-.49),(.28,-.48),(.49,-.31),
                   (.50,.26),(.33,.49),(-.30,.49),(-.49,.28)]
            if rng.random()<.70:
                shape.pop(rng.choice([1,2,5,6]))
            coords=[(cx+rng.uniform(-.025,.025),ct+rng.uniform(-.023,.023)) for cx,ct in shape]
            tile=int(rng.random()<(.23 if row==0 else .51))
            ou,ov=rng.uniform(.02,.43),rng.uniform(.02,.45)
            tw,th=rng.uniform(.31,.52),rng.uniform(.24,.43)
            def patch(cx,ct):
                return atlas(tile,ou+(cx+.53)*tw,ov+(ct+.53)*th)
            def point(cx,ct,depth):
                return wall(mid+cx*sw,(t1+t0)/2+ct*(t1-t0),depth)
            root=[point(cx,ct,-.012) for cx,ct in coords]
            root_uv=[patch(cx,ct) for cx,ct in coords]
            protrude=rng.uniform(.045,.085)
            crown=[(cx*rng.uniform(.79,.93),ct*rng.uniform(.74,.88)) for cx,ct in coords]
            raised=[point(cx,ct,protrude*rng.uniform(.72,1.12)) for cx,ct in crown]
            raised_uv=[patch(cx,ct) for cx,ct in crown]
            center=point(.02,-.05,protrude+rng.uniform(.008,.046))
            for j in range(len(root)):
                k=(j+1)%len(root)
                face([root[j],raised[j],raised[k],root[k]],
                     [root_uv[j],raised_uv[j],raised_uv[k],root_uv[k]])
                face([raised[j],center,raised[k]],[raised_uv[j],patch(.02,-.05),raised_uv[k]])
            y+=sw

    # 水際のうち画面に残る頭だけを出す。水面の輪郭と石のシルエットを交差させる。
    for _ in range(310):
        y=rng.uniform(START+.08,END-.08)
        left,right=margins(y)
        x=rng.choice([left,right])+rng.uniform(-.055,.055)
        r=rng.uniform(.017,.070)
        z=LEVEL+.002
        tx,ty=rng.uniform(.10,.72),rng.uniform(.10,.72)
        ring=[]; ring_uv=[]
        for k in range(5):
            a=k*math.tau/5+.3
            ring.append((x+math.cos(a)*r,y+math.sin(a)*r*.78,z-.003))
            ring_uv.append(atlas(3,tx+math.cos(a)*.07,ty+math.sin(a)*.07))
        for k in range(5):
            j=(k+1)%5
            face([ring[k],ring[j],(x+.002,y+.003,z+r*.55)],
                 [ring_uv[k],ring_uv[j],atlas(3,tx,ty)])
    flush("G02_10_masonry_and_banks",stone)

    amounts=[0,.18,.45,.70,1]
    for a,b in zip(ys,ys[1:]):
        for u,v in zip(amounts,amounts[1:]):
            pts=[]; uvs=[]
            for y,t in [(a,u),(a,v),(b,v),(b,u)]:
                left,right=margins(y)
                x=left+(right-left)*t
                z=LEVEL+.0015+.002*math.sin(math.pi*t)*math.sin(y*1.4+t*7)
                pts.append((x,y,z))
                uvs.append(((y-START)/(END-START),1-t))
            face(pts,uvs)
    flush("G02_10_stream",water)
