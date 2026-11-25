"""蓑毛各棟の建具と、段違いの屋根・庇・ベランダ。寸法は houses.json に保持する。"""
import math
from pathlib import Path
import bpy
import kominoge_around_houses as kit

ASSET = Path(__file__).resolve().parents[1] / 'assets/landmarks/minoge_around'
PALETTE = {
    'flakingplank':'b3aea6','blackdoor':'403e3a','rustsheet':'915c50','brownmetal':'534746',
    'shuttershadow':'796f65','veg_leaf':'547346','veg_shade':'7f9448','pinkrender':'c39f91','ivory':'dfdcd2','putty':'bca68c','buff':'d1c4ab','khaki':'ada690','whiteplank':'d9dbd7',
    'aqua':'729995','weatherboard':'a0a09b','woodboard':'866448','charcoalboard':'605c55','wooddark':'554436',
    'graytile':'41434a','blacktile':'36373d','bluetile':'3f4f68','greenroof':'538278','redroof':'9b615a',
    'wine':'864e51','bluetin':'598ca5','silvertin':'a9acae','palerust':'9c8377','tealrail':'549188',
    'brickred':'a35853','scaffold':'554f59','reed':'b49a72','linen':'d9d4cb',
}
kit.COLORS.update(PALETTE)
kit.SOURCE=ASSET/'textures'
T=kit.translate
R=kit.turn


def facade_frame(part, side):
    length, depth = part['size_m']
    overhang = part.get('overhang', .42)
    distance, angle = {'front':(depth/2,0), 'right':(length/2,90),
                       'back':(depth/2,180),'left':(length/2,270)}[side]
    return R(angle) @ T(y=distance-overhang)


def external(g, part, f, X):
    kind=f['kind']; w=f['width']; z=f['z']; d=f.get('depth', .85)
    X = X @ facade_frame(part, f['side']) @ T(x=f.get('x',0))
    if kind in ('balcony','solid_balcony'):
        col=f.get('color','iron')
        g.box(col,-w/2,w/2,0,d,z-.13,z,X)
        if kind=='solid_balcony':
            g.box(part['wall'],-w/2,w/2,d-.12,d,z,z+.94,X)
            for u in (-w/2,w/2-.10):g.box(part['wall'],u,u+.10,0,d,z,z+.93,X)
        else:
            for h in (.07,.94):g.box(col,-w/2,w/2,d-.04,d,z+h,z+h+.045,X)
            for i in range(math.ceil(w/.16)+1):
                u=-w/2+w*i/math.ceil(w/.16)
                g.box(col,u-.011,u+.011,d-.035,d-.009,z+.07,z+.97,X)
            for u in (-w/2,w/2):
                g.box(col,u-.025,u+.025,0,d,z+.92,z+.97,X)
                g.box(col,u-.02,u+.02,d-.04,d,z,z+.97,X)
    elif kind=='awning':
        cover=f.get('color',part['cover'])
        pts=[(-w/2,0,z),(w/2,0,z),(w/2,d,z-.18),(-w/2,d,z-.18)]
        g.polygon(cover,pts,X)
        g.box('trim',-w/2,w/2,d-.045,d,z-.26,z-.18,X)
        for u in (-w*.42,w*.42):
            g.beam('frame',(u,.01,z-.55),(u,d*.85,z-.22),.029,X,5)
    elif kind=='ac':
        g.box('linen',-w/2,w/2,.03,d,z,z+.55,X)
        for i in range(10):
            h=z+.09+.037*i
            g.box('sill',-w*.42,w*.12,d,d+.01,h,h+.015,X)
        g.beam('linen',(w*.45,.1,z+.38),(w*.7,.025,z+.9),.032,X)
    elif kind=='drying':
        for u in (-w/2,w/2):
            g.beam('metal',(u,0,z-.34),(u,d,z),.025,X)
        for depth in (d*.55,d):g.beam('metal',(-w/2-.15,depth,z),(w/2+.15,depth,z),.023,X)
    elif kind=='reed':
        g.box('reed',-w/2,w/2,.10,.13,z,z+f['height'],X)
    elif kind=='fascia':
        g.box(f['color'],-w/2,w/2,-.02,.025,z,z+f['height'],X)
    elif kind=='shutter_slats':
        h=f['height'];col=f.get('color','shutter')
        g.box(col,-w/2,w/2,.067,.078,z,z+h,X)
        for j in range(1,round(h/.09)):
            v=z+j*.09
            g.box('shuttershadow',-w/2,w/2,.078,.082,v,v+.013,X)
    elif kind=='posts':
        for u in (-w/2,w/2):
            g.box('wooddark',u-.053,u+.053,.02,.12,.22,z,X)
    elif kind=='mailbox':
        g.box('metal',-w/2,w/2,.04,d,z,z+.17,X)
        g.box('shadow',-w*.37,w*.37,d,d+.01,z+.10,z+.13,X)
    elif kind=='garden_net':
        # 目の粗い菜園網。中間で緩み、上端は支柱ごとに戻る。
        h=f['height'];bays=4
        def tip(u):
            return z+h-.11*abs(math.sin(math.pi*bays*(u/w+.5)))
        segments=56
        for i in range(segments+1):
            u=w*(i/segments-.5);v=tip(u)
            g.polygon('linen',[(u-.007,d,z),(u+.007,d,z),(u+.007,d+.045,v),(u-.007,d+.045,v)],X)
        for j in range(1,10):
            t=j/9
            for i in range(bays*3):
                a=w*(i/(3*bays)-.5);b=a+w/(3*bays)
                v=z+t*(tip(a)-z);v2=z+t*(tip(b)-z)
                g.polygon('linen',[(a,d+.045*t,v),(b,d+.045*t,v2),(b,d+.045*t,v2+.010),(a,d+.045*t,v+.010)],X)
        for i in range(bays+1):
            u=w*(i/bays-.5)
            g.beam('woodboard',(u,d,z),(u+.04,d+.05,z+h+.21),.019,X)
    elif kind=='sliding_entry':
        for u in (-w/4,w/4):
            g.box('glass',u-w*.21,u+w*.21,.067,.075,z+.49,z+1.66,X)
            g.box('woodboard',u-w*.21,u+w*.21,.067,.075,z+.09,z+.45,X)
            for v in (-.11,0,.11):
                g.box('frame',u+v-.009,u+v+.009,.076,.085,z+.09,z+1.67,X)
    elif kind=='entry_glass':
        for u in (-.27,.27):
            g.box('glass',u-.066,u+.066,.066,.073,z+.25,z+1.48,X)
        g.box('glass',-w/2,w/2,.067,.073,z+1.75,z+1.92,X)
    elif kind=='downpipe':
        g.beam('frame',(0,d,z),(0,d,z+f['height']),w/2,X,6)
    elif kind=='wall_unit':
        g.box('linen',-w/2,w/2,.04,d,z,z+.37,X)
        g.box('sill',-w*.37,w*.37,d,d+.016,z+.02,z+.057,X)
        for u,drop in [(-.15,.75),(.14,.97)]:
            g.beam('linen',(u,.15,z),(u,.15,z-drop),.02,X,6)
            g.beam('linen',(u,.15,z-drop),(u,.035,z-drop),.024,X,6)
    elif kind=='vent':
        g.box('trim',-w/2,w/2,.04,d,z,z+.23,X)
        g.box('shadow',-w*.42,w*.42,d,d+.012,z+.02,z+.095,X)


def temple(g,p,X):
    L,D=p['size_m'];e=p['eave_m'];h=p['rise_m']
    # 左右の軒を少し反らせ、屋根の中腹は内側にすぼめる。
    def corners(scale,z):
        return [(x*L*.5*scale,y*D*.5*scale,z) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    bands=[corners(1,e+.14),corners(.61,e+h*.28),corners(.035,e+h)]
    for a,b in zip(bands,bands[1:]):
        for k in range(4):
            n=(k+1)%4;g.polygon(p['cover'],[a[k],a[n],b[n],b[k]],X)
            g.beam('trim',a[k],b[k],.083,X)
    g.polygon(p['cover'],bands[-1],X)
    g.box('wooddark',-L*.41,L*.41,-D*.41,D*.41,.35,e,X)
    g.box('concrete',-L*.44,L*.44,-D*.44,D*.44,0,.36,X)
    g.box('wooddark',-L/2,L/2,-D/2,D/2,e-.13,e+.13,X)
    for z,r in [(0,.26),(.13,.17),(.25,.24),(.4,.14),(.53,.08)]:
        g.beam('trim',(0,0,e+h+z),(0,0,e+h+z+.13),r,X,8)


def build_house(row):
    result=[]
    for i,p in enumerate(row['parts']):
        g=kit.Parts()
        X=T(*p['offset_m']) @ R(p.get('yaw_local_deg',0))
        if p['shape']=='garden_plot':
            import random
            rng=random.Random(1468)
            for j in range(4):
                x=(j-1.5)*1.18
                g.box('wooddark',x-.33,x+.33,-2.5,2.5,.03,.13,X)
                for k in range(7):
                    y=(k-3)*.68+rng.uniform(-.06,.06)
                    for leaf in range(6):
                        a=leaf*math.tau/6+rng.random()*.47
                        dx,dy=.24*math.cos(a),.24*math.sin(a)
                        g.polygon('veg_leaf' if leaf%3 else 'veg_shade',[(x,y,.16),
                                  (x+dx*.46-dy*.45,y+dy*.46+dx*.45,.34),
                                  (x+dx,y+dy,rng.uniform(.29,.48)),
                                  (x+dx*.46+dy*.45,y+dy*.46-dx*.45,.33)],X)
        elif p['shape']=='temple':
            temple(g,p,X)
        else:
            kit.structure(g,X,p)
        if p.get('gable_finish'):
            for idx,face in enumerate(g.faces):
                if g.material_keys[idx]==p['wall'] and len(face)==3:
                    g.material_keys[idx]=p['gable_finish']
        if p.get('aerial'):
            x=-p['size_m'][0]/2+.62;z=p['eave_m']+p['rise_m']
            g.beam('metal',(x,0,z),(x,0,z+.83),.016,X)
            g.beam('metal',(x-.62,.28,z+.74),(x+.62,-.28,z+.74),.012,X)
            for i in range(6):
                t=(i-2.5)*.19
                g.beam('metal',(x+t-.09,-.44*t-.19,z+.74),(x+t+.09,-.44*t+.19,z+.74),.011,X)
        if p.get('roof_heater'):
            L,D=p['size_m']; top=p['eave_m']+p['rise_m']
            y=-D*.15;z=top-p['rise_m']*.30+.13
            g.beam('linen',(-1.28,y,z),(1.28,y,z),.17,X,10)
            g.polygon('glass',[(-1.12,y-.14,z-.04),(1.12,y-.14,z-.04),(1.12,y-1.44,z-.36),(-1.12,y-1.44,z-.36)],X)
            for u in (-1.14,1.14):g.beam('metal',(u,y-.14,z-.045),(u,y-1.44,z-.36),.029,X)
        if p.get('weathered_eave'):
            L,D=p['size_m'];e=p['eave_m']
            for j in range(12):
                x0=L*(j/12-.5);x1=L*((j+1)/12-.5)
                depth=(.12,.09,.20,.11,.27,.15,.10)[j%7]
                g.polygon('rustsheet',[(x0,-D/2,e+.011),(x1,-D/2,e+.011),
                                       (x1,-D/2-depth,e-.03-.07*(j%3)),(x0,-D/2-depth,e-.04)],X)
        if p.get('lower_color'):
            # 同じ壁の平面形状を一階だけ別の材で組む。開口部の周囲にも色境界が続く。
            limit=p['color_break_m']+p['offset_m'][2]
            for face_idx,indices in enumerate(g.faces[:]):
                if g.material_keys[face_idx]!=p['wall']:continue
                pts=[g.vertices[k] for k in indices]
                if max(v.z for v in pts)<=limit+.001:
                    g.material_keys[face_idx]=p['lower_color']
                elif min(v.z for v in pts)<limit and len(pts)==4 and len({round(v.z,4) for v in pts})==2:
                    clipped=[]
                    for a,b in zip(pts,pts[1:]+pts[:1]):
                        if a.z<=limit:clipped.append(a.copy())
                        if (a.z-limit)*(b.z-limit)<0:clipped.append(a+(b-a)*((limit-a.z)/(b.z-a.z)))
                    if len(clipped)>=3:
                        from mathutils import Matrix
                        n=(pts[1]-pts[0]).cross(pts[-1]-pts[0]).normalized()
                        g.polygon(p['lower_color'],[v+n*.003 for v in clipped],Matrix.Identity(4))
        for fitting in p.get('fixtures',[]):external(g,p,fitting,X)
        if p.get('scaffolding'):
            L,D=p['size_m'];z=p['eave_m']+.45
            for side,length in [('front',L),('back',L),('right',D),('left',D)]:
                F=X @ facade_frame(p,side) @ T(y=.60)
                for j in range(5):
                    u=length*(j/4-.5)
                    g.beam('metal',(u,0,0),(u,0,z+.95),.034,F)
                for h in (.4,z-.1,z+.8):g.beam('steel',(-length/2,0,h),(length/2,0,h),.028,F)
                for j in range(4):
                    a=length*(j/4-.5);b=a+length/4
                    g.polygon('scaffold',[(a,.025,.45),(b,.025,.28),(b,-.02,z-.17),(a,.05,z)],F)
        mapping=row.get('material_substitutions',{})
        g.material_keys=[mapping.get(key,key) for key in g.material_keys]
        ob=g.emit(f"{row['id']}_{i+1:02}_{p['name']}")
        result.append(ob)
    return result
