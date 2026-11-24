"""国道246西側の遠景と北西の付属棟。Shapeの局所座標で描く。"""
import math

def window(s,a,b,lo,hi,skin='sash'):
    s.plane(a,b,lo,hi,skin)

def gable_x(s,x0,x1,y0,y1,z,rise,skin):
    center=(y0+y1)*.5
    a=(x0,y0,z); b=(x1,y0,z); c=(x1,y1,z); d=(x0,y1,z)
    p=(x0,center,z+rise); q=(x1,center,z+rise)
    s.box(x0,x1,y0,y1,z-.10,z,'ivory')
    for face in [(a,b,q,p),(c,d,p,q)]:s.face(face,skin)
    for face in [(b,c,q),(d,a,p)]:s.face(face,'ivory')

def home(s,L,D,H,detail):
    # 2025年のadは東を平屋、西を総二階とした二つの切妻。
    s.group='二つの切妻'
    sx=L*.48
    s.box(.20,sx,.12,D-.15,.06,H-1.28,'ivory')
    gable_x(s,-.08,sx+.25,-.12,D+.21,H-1.28,1.28,'west_shingle')
    s.box(sx,L-.18,D*.14,D-.12,.06,3.22,'ivory')
    gable_x(s,sx-.16,L+.16,D*.10,D+.16,3.22,1.10,'west_shingle')
    if detail:
        s.group='北の玄関と窓'
        s.box(.10,L-.10,.1,D,-.75,.17,'foundation')
        s.plane((sx-1.85,D-.143),(sx-2.82,D-.143),.2,2.23,'door')
        s.plane((L-2.2,D-.11),(L-3.30,D-.11),.18,2.21,'door')
        for x in [1.25,3.18]:
            window(s,(x+1.05,D-.135),(x,D-.135),4.2,5.52,'smoke')
        for x in [sx+.85,L-4.4]:
            window(s,(x+.69,D-.10),(x,D-.10),1.3,2.23,'lace')
        for y in [D*.29,D*.60]:
            window(s,(L-.17,y),(L-.17,y+.76),1.25,2.10,'sash')
        s.box(sx-3.3,sx-1.25,D-.13,D+.57,2.39,2.51,'bronze')
        for x in [sx+.5,sx+1.5]:
            s.box(x,x+.69,D-.05,D+.25,.19,.80,'white');s.plane((x+.69,D+.26),(x,D+.26),.23,.78,'fan')

def tower(s,L,D,H,detail):
    # 旧データの不整形の後棟と、交差点から空に抜ける青い前棟。
    outline=[]
    for x,y in s.b['outline_xy_m']:
        delta=Vector((x,y))-s.o
        q=(round(delta.dot(s.u),2),round(delta.dot(s.v),2))
        if not outline or math.dist(q,outline[-1])>.18:outline.append(q)
    s.group='後棟と南側の外壁'
    s.solid(outline,-5.10,.04,'west_blocks')
    s.box(-14,L+.90,-1.6,-1.34,-5.1,.07,'west_blocks')
    # 南側の前棟の窓を塞がないよう、後棟の輪郭を局所座標y=10で切る。
    clipped=[]
    for a,b in zip(outline,outline[1:]+outline[:1]):
        if a[1]>=10:clipped.append(a)
        if (a[1]>=10)!=(b[1]>=10):
            f=(10-a[1])/(b[1]-a[1]);clipped.append((a[0]+f*(b[0]-a[0]),10))
    s.solid(clipped,.04,8.13,'white')
    # 南西の白い袖棟は前棟より後退する。
    s.box(-12.44,-2.14,4.13,11.95,.05,8.91,'ivory')
    s.box(-2.14,.11,5.66,11.95,.05,8.91,'ivory')
    s.box(-12.52,-2.09,4.07,12,8.91,9.08,'silver')
    if detail:
        window(s,(-12.28,4.119),(-2.29,4.119),1.12,3.42,'smoke')
        for x in [-11.64,-8.78,-5.97]:
            window(s,(x,4.12),(x+.64,4.12),5.37,7.04,'smoke')
    s.box(.10,L-.15,.12,D-.40,.06,11.85,'ivory')
    s.box(.02,L-.07,.04,D-.31,11.85,12.02,'silver')
    s.box(.08,6.70,-.03,D*.66,.10,12.12,'aiblue')
    s.group='屋上の白い角塔'
    s.box(-2.67,1.64,2.58,6.61,11.68,H-.72,'white')
    s.box(-3.06,2.03,2.15,7.04,H-3.6,H-3.37,'silver')
    s.box(-3.18,2.15,2.02,7.17,H-1.81,H-1.56,'silver')
    s.box(-2.77,1.65,2.39,6.76,H-.74,H,'ivory')
    s.plane((-2.64,2.565),(1.62,2.565),H-3.35,H-2.03,'west_blueglass')
    if not detail:return
    s.group='紺の張出しと窓'
    for x0,x1 in [(5.16,5.81),(L-1.52,L-.72)]:s.box(x0,x1,-.19,.34,.1,12.27,'white')
    s.box(5.81,L-1.52,-.64,-.06,7.65,11.54,'aiblue')
    window(s,(6.33,-.65),(L-2.21,-.65),8.65,10.88,'french')
    window(s,(6.76,.105),(L-1.65,.105),4.65,6.95,'lace')
    window(s,(6.76,.105),(L-1.65,.105),.9,3.42,'smoke')
    for floor in range(3):
        z=.26+3.86*floor
        s.plane((.33,-.045),(5.16,-.045),z,z+3.77,'west_blueglass')
        s.beam((2.75,-.06,z),(2.75,-.06,z+3.77),.053,'iron')
        window(s,(L-.14,1.0),(L-.14,D*.89),z+.60,z+2.45,'smoke')
    for lo,hi in [(1.0,3.42),(4.65,6.95),(8.65,10.88)]:
        y=-.69 if lo>8 else .075
        for i in range(1,7):
            x=6.58+i*(L-8.46)/7
            s.beam((x,y,lo),(x,y,hi),.042,'silver')
    window(s,(-2.54,2.56),(1.48,2.56),H-3.28,H-2.06,'lace')

def tent(s,x0,x1,y,z,depth,color,reverse=False):
    sign=-1 if reverse else 1
    s.face([(x0,y,z),(x1,y,z),(x1,y+depth*sign,z-.42),(x0,y+depth*sign,z-.42)],color)
    s.plane((x1,y+depth*sign),(x0,y+depth*sign),z-.56,z-.42,color)

def summer_banner(s,x,y,z,turn=0):
    along=Vector((math.cos(turn),math.sin(turn)))
    pole=Vector((x,y));edge=pole+along*.69
    s.beam((*pole,z),(*pole,z+2.67),.034,'silver')
    s.beam((*pole,z+2.57),(*edge,z+2.57),.028,'silver')
    s.plane(pole,edge,z+.46,z+2.55,'shop_summer_pasta')
    offset=Vector((-along.y,along.x))*.008
    s.plane(edge+offset,pole+offset,z+.46,z+2.55,'shop_summer_pasta')


def restaurant(s,L,D,H,detail):
    s.group='橙色の妻と国道側の壁'
    s.box(.13,L-.13,.15,D-.15,-.76,H-.94,'orange')
    s.box(-.03,L+.04,-.02,D+.03,H-1.03,H-.90,'orange')
    # 東妻の薄い橙色の額、屋根中央の緩い立上り。
    s.face([(L+.047,-.06,H-.98),(L+.047,D+.1,H-.98),(L+.047,D*.58,H+.02)],'orange')
    if not detail:return
    s.group='瓦と縞のひさし'
    for x,y,t in [(30.99,12.83,1.03),(28.73,13.38,.92)]:summer_banner(s,x,y,0,t)
    for j in range(4):
        y=.53+j*D*.147
        s.plane((L-.116,y),(L-.116,y+D*.117),2.48,3.47,'smoke')
        s.plane((L-.116,y),(L-.116,y+D*.117),.43,2.17,'smoke')
    for y0,y1 in [(.53,D*.59),(D*.64,D-.45)]:
        s.face([(L-.10,y0,2.47),(L-.10,y1,2.47),(L+.55,y1,2.01),(L+.55,y0,2.01)],'redroof')
        s.plane((L+.55,y0),(L+.55,y1),1.88,2.02,'redroof')
    # 国道の方へ連なるアーチ状の白額と赤白緑の軒。
    for i in range(4):
        x=.47+i*(L-.90)/4;w=(L-.90)/4-.52
        s.plane((x+w,D-.138),(x,D-.138),.50,2.25,'smoke')
        for j in range(7):
            tent(s,x+j*w/7,x+(j+1)*w/7,D-.12,2.65,.59,['white','mint','white','redroof','white','mint','white'][j])
        s.beam((x-.07,D-.124,3.24),(x+.47*w,D-.124,3.92),.12,'ivory')
        s.beam((x+.47*w,D-.124,3.92),(x+w+.07,D-.124,3.24),.12,'ivory')
    s.plane((L*.89,D-.13),(L*.62,D-.13),3.96,4.65,'shop_jolly_wall')
    for x in [.1,L-.72]:s.box(x,x+.58,D-.20,D+.09,.15,H-.64,'lip')
    s.box(L+1.48,L+1.57,D-1.92,D-1.03,0,1.64,'ivory')
    s.plane((L+1.58,D-1.92),(L+1.58,D-1.03),.80,1.66,'shop_jolly_entry')

def chicken(s,L,D,H,detail):
    s.group='西側店舗と角すい屋根'
    s.box(.07,L-.08,.07,D-.08,.02,H-2.0,'white')
    s.box(-.09,L+.08,-.09,D+.09,H-2.04,H-1.86,'silver')
    ox,oy=L*.54,D*.54
    pts=[(ox-3.8,oy-3.8),(ox+3.8,oy-3.8),(ox+3.8,oy+3.8),(ox-3.8,oy+3.8)]
    for a,b in zip(pts,pts[1:]+pts[:1]):s.face([(*a,H-1.87),(*b,H-1.87),(ox,oy,H)],'white')

def sign(s,L,D,H,kind,detail):
    s.group='独立看板の支柱と表示'
    if kind in ('jolly_pole','kfc_pole'):
        low=H-(2.95 if kind=='jolly_pole' else 3.60)
        s.box(L*.46,L*.54,.055,D-.025,.01,low+.52,'silver' if kind=='jolly_pole' else 'iron')
        key='shop_jolly' if kind=='jolly_pole' else 'shop_kfc'
        s.plane((.0,.0),(L,.0),low,H,key);s.plane((L,D),(0,D),low,H,key)
        if kind=='jolly_pole' and detail:summer_banner(s,L*.52,.12,2.20,.0)
        if kind=='kfc_pole':s.box(.04,L-.04,.035,D-.035,low+.03,H-.03,'white')
        return
    if kind=='pana_tall':
        s.box(L*.29,L*.67,.03,D-.02,.02,H-1.1,'iron')
        lo=H-3.20
        s.box(0,L,0,D,lo,H,'white')
        s.plane((0,-.006),(L,-.006),lo,H,'shop_panasonic_vertical_etc')
        s.plane((L,D+.007),(0,D+.007),lo,H,'shop_panasonic_vertical')
        return
    if kind=='pana_wide':
        lo=H-2.39
        s.box(.015,L-.015,.03,D-.025,lo,H,'west_back')
        for x0,x1 in [(.10,L*.49),(L*.52,L-.10)]:
            s.beam((x0,-.010,lo+.09),(x1,-.010,H-.09),.034,'bronze')
        s.plane((L,D+.014),(.0,D+.014),lo,H,'shop_panasonic')
        for x in [.14,L*.51,L-.12]:s.box(x-.04,x+.04,-.08,.05,.01,H+.01,'bronze')
        for j in range(4):
            z=lo+.10+(H-lo-.21)*j/3;s.beam((0,-.08,z),(L,-.08,z),.046,'silver')
        return
    s.box(.02,L-.02,0,D,H-2.15,H,'dark')
    for x in [.0,L-.055]:s.box(x,x+.053,-.047,D+.058,.01,H+.15,'lip')
    s.plane((L-.02,D+.012),(.02,D+.012),H-2.15,H,'shop_soba')

def garage(s,L,D,H,detail):
    s.group='鋼板の二つの箱'
    s.box(0,L,.06,D*.60,0,H-.44,'ivory')
    s.box(0,L,D*.56,D,0,H-.06,'white')
    for y0,y1,z in [(0,D*.62,H-.38),(D*.53,D+.06,H)]:
        s.box(-.09,L+.09,y0-.06,y1,z-.15,z,'silver')
    if detail:
        for j in range(4):
            x=.10+j*(L-.2)/4
            s.plane((x,.045),(x+(L-.2)*.25-.024,.045),.10,H-.56,'dark' if j==1 else 'white')
        s.box(L*.43,L*.56,-.115,.031,H-.63,H-.54,'ivory')
        s.plane((-.009,D-.09),(-.009,D*.68),.75,H-.33,'smoke')

def cycle(s,L,D,H,detail):
    s.group='丸い縁の駐輪場上屋'
    zs=[H-.60,H-.19,H-.05,H,H-.05,H-.16,H-.40]
    for j in range(len(zs)-1):
        y=D*j/(len(zs)-1);y1=D*(j+1)/(len(zs)-1)
        s.face([(.55,y,zs[j]),(L,y,zs[j]),(L,y1,zs[j+1]),(.55,y1,zs[j+1])],'ivory')
    for x in [.58,L*.49,L-.11]:
        for y in [.1,D-.1]:s.box(x-.038,x+.038,y-.038,y+.038,.01,H-.38,'silver')
    if detail:
        s.group='波形の筋と囲い・募集板'
        for i in range(25):
            x=.57+i*(L-.60)/24
            for j in range(len(zs)-1):
                y=D*j/(len(zs)-1);y1=D*(j+1)/(len(zs)-1)
                s.face([(x,y,zs[j]+.009),(x+.037,y,zs[j]+.009),(x+.037,y1,zs[j+1]+.009),(x,y1,zs[j+1]+.009)],'soffit')
        s.box(-.76,L+.13,-.14,-.04,-.31,.40,'iron')
        s.plane((-.76,-.145),(L+.13,-.145),.135,.15,'bronze')
        for a,b in [((-.75,-.11),(L+.11,-.11)),((-.75,-.11),(-.75,D-.12))]:
            start,end=Vector(a),Vector(b);delta=end-start;count=round(delta.length/.075);n=delta.normalized()
            for ix in range(count+1):
                v=start+delta*(ix/count)
                s.plane(v,v+n*.018,.38,1.69,'silver')
            for ix in range(11):
                z=.4+ix*.125;s.plane(a,b,z,z+.014,'silver')
            for ix in range(5):
                v=start+delta*(ix/4)
                s.beam((*v,.38),(*v,1.73),.043,'silver')
        s.plane((-.33,-.14),(.80,-.14),.93,1.56,'shop_rental')

def build(s,L,D,H,detail):
    kind=s.b['west_type']
    PAINT['west_back']=('698780',None,0)
    PAINT['west_blocks']=('777265','retaining_blocks',2.25)
    PAINT['west_shingle']=('9e9789',None,0)
    PAINT['west_blueglass']=('6790a7',None,0)
    for k in ('summer_pasta','jolly','jolly_wall','jolly_entry','kfc','panasonic','panasonic_vertical','panasonic_vertical_etc','soba','rental'):
        key='shop_'+k
        PAINT[key]=('dddddd',key,0)
    builders={'home':home,'tower':tower,'restaurant':restaurant,'chicken':chicken,'garage':garage,'cycle':cycle}
    if kind in builders:builders[kind](s,L,D,H,detail)
    else:sign(s,L,D,H,kind,detail)
