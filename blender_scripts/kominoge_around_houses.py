"""小蓑毛の街道沿い。部品寸法は layout の各行、プレビューとゲームは同じ形状を使う。"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents/skills/japanese-house-kit/scripts"))
import kit

SOURCE = ROOT / "assets/landmarks/kominoge_around/textures"
COLORS = {
    "slate":"40444a", "redtile":"8b5357", "ochre":"bf9266", "bluegreen":"52676b", "zinc":"b0b2b2",
    "greenmetal":"4c8175", "rust":"948278", "purple":"92759f", "whiteboard":"d3d5ce", "plaster":"e2e0d3",
    "cream":"ded6bf", "sand":"baab9f", "board":"cdc9bd", "ochrewall":"b6a27e", "block":"aba59a",
    "shutter":"705343", "solar":"35435f", "rose":"994454", "trim":"585256", "soffit":"d5d1c3",
    "wood":"675143", "iron":"684e48", "steel":"88857e", "smoke":"9e9b88", "stone":"858278",
    "frame":"4f4a45", "metal":"bcbcb0", "glass":"526267", "net":"727777", "curtain":"b9b6a8",
    "shadow":"292d2f", "concrete":"a09e94", "sill":"98988d", "door":"543e32", "porchtile":"9c939a", "railwhite":"dddcd4",
}


def material(key):
    name = "t03_house_" + key
    found = bpy.data.materials.get(name)
    if found:
        return found
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    rgb = [v/255 for v in bytes.fromhex(COLORS[key])]
    m.diffuse_color = [((v+.055)/1.055)**2.4 if v>.04045 else v/12.92 for v in rgb] + [1.]
    bsdf = next(node for node in m.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = m.diffuse_color
    bsdf.inputs["Roughness"].default_value = .58 if key in ("glass","solar","metal") else .88
    bsdf.inputs["Specular IOR Level"].default_value = .17
    if key=='smoke':
        m.diffuse_color=(*m.diffuse_color[:3],.65)
        bsdf.inputs['Alpha'].default_value=.65
        m.surface_render_method='DITHERED'
    path = SOURCE / ("house_" + key + ".png")
    if path.is_file():
        image = bpy.data.images.load(str(path), check_existing=True)
        image.pack()
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def translate(x=0.,y=0.,z=0.):
    return Matrix.Translation((x,y,z))


def turn(bearing):
    return Matrix.Rotation(math.radians(-bearing),4,"Z")


class Parts:
    """一棟のうち一つの棟・庇・塀をまとめる。UV は部品のローカルな長さに追従する。"""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.material_keys = []
        self.uvs = []

    def polygon(self, key, points, T, uv=None):
        start = len(self.vertices)
        points = [Vector(p) for p in points]
        if uv is None:
            unit = points[1] - points[0]
            unit.normalize()
            normal = unit.cross(points[-1]-points[0]).normalized()
            if abs(normal.z) < .5:
                horizontal = Vector((0,0,1)).cross(normal).normalized()
                vertical = Vector((0,0,1))
            else:
                horizontal = Vector((1,0,0))
                vertical = Vector((0,1,0))
            uv=[(p.dot(horizontal)/2.4,p.dot(vertical)/2.4) for p in points]
        self.vertices.extend([T @ p for p in points])
        self.faces.append(tuple(range(start,start+len(points))))
        self.material_keys.append(key)
        self.uvs.append(uv)

    def box(self, key, x0,x1,y0,y1,z0,z1,T):
        a,b,c,d=(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)
        e,f,g,h=(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)
        if min(x1-x0,y1-y0,z1-z0)<.0001:
            return
        for face in ((d,c,b,a),(e,f,g,h),(a,b,f,e),(b,c,g,f),(c,d,h,g),(d,a,e,h)):
            self.polygon(key,face,T)

    def beam(self,key,start,end,radius,T,sides=5):
        a,b=Vector(start),Vector(end)
        v=b-a
        local=T @ translate(*a) @ v.to_track_quat("Z","Y").to_matrix().to_4x4()
        ring=[(radius*math.cos(k*2*math.pi/sides),radius*math.sin(k*2*math.pi/sides)) for k in range(sides)]
        low=[(*p,0) for p in ring]
        high=[(*p,v.length) for p in ring]
        self.polygon(key,low[::-1],local)
        self.polygon(key,high,local)
        for i in range(sides):
            j=(i+1)%sides
            self.polygon(key,(low[i],low[j],high[j],high[i]),local)

    def emit(self,name):
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices,[],self.faces)
        mesh.update()
        obj=bpy.data.objects.new(name,mesh)
        bpy.context.collection.objects.link(obj)
        uv=mesh.uv_layers.new(name='UVMap')
        keys=list(dict.fromkeys(self.material_keys))
        for k in keys: mesh.materials.append(material(k))
        for poly,key,coords in zip(mesh.polygons,self.material_keys,self.uvs):
            poly.material_index=keys.index(key)
            for index,tex in zip(poly.loop_indices,coords):
                uv.data[index].uv=tex
        return obj


def fitting(g,T,u,z,w,h,kind):
    a,b=u-w/2,u+w/2
    g.box("frame",a-.05,b+.05,-.09,.025,z-.055,z+h+.055,T)
    if kind=="door":
        g.box("door",a+.03,b-.04,.025,.047,z+.04,z+h-.06,T)
        for x in (a+.16,u-.08,u+.17):
            g.box("wood",x,x+.035,.047,.064,z+.15,z+h-.15,T)
        g.box("metal",b-.16,b-.12,.047,.085,z+.82,z+1.14,T)
        g.box("concrete",a-.16,b+.16,0,.55,z-.16,z-.035,T)
        return
    g.box("glass",a+.04,b-.04,.025,.037,z+.04,z+h-.045,T)
    # 凹んだ窓まわりの戸袋、網戸、サッシの召し合わせ・水切りを別立体にする。
    g.box("net",a+.045,u-.027,.038,.043,z+.047,z+h-.047,T)
    if kind not in ("shutter","both"):
        g.box("curtain",u+.027,u+w*.14,.039,.044,z+.045,z+h-.048,T)
    g.box("frame",u-.026,u+.026,.035,.064,z+.02,z+h-.03,T)
    g.box("sill",a-.09,b+.09,-.02,.095,z-.079,z-.048,T)
    if kind in ('shutter','shutter_right','both'):
        sw=w*.46 if kind!='both' else w*.37
        for left,right in ([(a-sw-.04,a-.02),(b+.02,b+sw+.04)] if kind=='both' else [(b+.02,b+sw+.04)] if kind=='shutter_right' else [(a-sw-.04,a-.02)]):
            g.box("frame",left,right,-.015,.045,z-.045,z+h+.045,T)
            g.box("shutter",left+.035,right-.035,.045,.058,z-.01,z+h+.01,T)
        g.box("trim",a-.14,b+.13,0,.23,z+h+.055,z+h+.12,T)
    if kind=='both':
        for offset in (-.24,.24):
            xx=u+offset*w
            g.box('frame',xx-.021,xx+.021,.035,.056,z+.02,z+h-.03,T)
    if kind=='rail':
        g.box("iron",a-.06,b+.06,.225,.267,z+.57,z+.625,T)
        g.box("iron",a-.06,b+.06,.21,.259,z-.08,z-.025,T)
        for i in range(8):
            v=a+i*w/7
            g.box("iron",v-.011,v+.011,.225,.25,z-.04,z+.60,T)


def facade(g,T,width,wall,eave,openings):
    # キットと同じ方法で開口の四周に厚い壁を組む。窓が上下に重なる場合は高さごとの帯に分ける。
    base=.29
    g.box("concrete",-width/2,width/2,-.12,0,0,base,T)
    rects=sorted([(a*width,z,w,h,k) for a,z,w,h,k in openings],key=lambda x:x[0])
    zs=sorted(set([base,eave]+[max(base,min(eave,z)) for _,s,_,h,_ in rects for z in (s,s+h)]))
    for low,high in zip(zs,zs[1:]):
        gaps=[(max(-width/2,c-w/2), min(width/2,c+w/2)) for c,s,w,h,k in rects if s<high and s+h>low]
        if len(gaps)==1:
            left,right=gaps[0]
            kit.wall_with_opening(g,{'wall':wall},T@translate(z=low),-width/2,width,
                                  left+width/2,right+width/2,0,high-low,h=high-low)
            continue
        chain=-width/2
        for left,right in gaps:
            if left>chain:
                g.box(wall,chain,left,-.12,0,low,high,T)
            chain=max(chain,right)
        if chain<width/2: g.box(wall,chain,width/2,-.12,0,low,high,T)
    for u,z,w,h,k in rects: fitting(g,T,u,z,w,h,k)


def roof(g,T,p,L,D):
    a,b=L/2,D/2
    e,r=p['eave_m'],p['rise_m']
    shape=p['shape']
    trim=p.get('trim','trim')
    thick=.115 if D>3 else .08
    base=[(-a,-b,e),(a,-b,e),(a,b,e),(-a,b,e)]
    if shape=='bowcarport':
        # 道に向かって口の開いたカーポート。幅の方向に半透明の屋根が弓なりに上がる。
        cross=[(-b+D*i/6,e+r*math.sin(math.pi*i/6)) for i in range(7)]
        for i in range(6):
            y0,z0=cross[i];y1,z1=cross[i+1]
            g.polygon('smoke',[(-a,y0,z0),(a,y0,z0),(a,y1,z1),(-a,y1,z1)],T)
        for xx in (-a,-a*.52,0,a*.52,a):
            for (y0,z0),(y1,z1) in zip(cross,cross[1:]):
                g.beam('metal',(xx,y0,z0-.01),(xx,y1,z1-.01),.040,T,4)
        for yy in (-b,b):g.beam('metal',(-a,yy,e),(a,yy,e),.054,T,4)
        return
    if shape in ('shed','carport','canopy','cantilever','flat'):
        pts=[(x,y,z+(.5+y/D)*r) for x,y,z in base]
        faces=[pts]
    else:
        setback=0.
        if shape in ('hip','hipcanopy'):setback=min(b,a-.08)
        if shape=='clipped':setback=min(.75,.22*a)
        left=(-a+setback,0,e+r)
        right=(a-setback,0,e+r)
        faces=[[base[0],base[1],right,left],[base[2],base[3],left,right]]
        if shape=='clipped':
            shoulder=.72
            v=b*(1-shoulder)
            ln=(-a,-v,e+r*shoulder);lp=(-a,v,e+r*shoulder)
            rn=(a,-v,e+r*shoulder);rp=(a,v,e+r*shoulder)
            faces=[[base[0],base[1],rn,right,left,ln],
                   [base[2],base[3],lp,left,right,rp],[ln,left,lp],[rn,rp,right]]
            for x,north,south in [(-a,lp,ln),(a,rp,rn)]:
                poly=[(x,-b,e),south,north,(x,b,e)]
                if x<0:poly.reverse()
                for aa,bb in zip(poly,poly[1:]):
                    g.polygon(trim,[aa,(aa[0],aa[1],aa[2]-.20),(bb[0],bb[1],bb[2]-.20),bb],T)
        elif setback>.001:
            faces.extend(([base[3],base[0],left],[base[1],base[2],right]))
        else:
            # 破風と軒天。正面から見える三角の壁は屋根より軒の出だけ奥に置く。
            ov=p.get('overhang',.42)
            for sign in (-1,1):
                x=sign*(a-ov)
                tri=[(x,-b+.04,e-.07),(x,b-.04,e-.07),(x,0,e+r-thick)]
                g.polygon(p['wall'],tri if sign>0 else tri[::-1],T)
        g.beam(p['cover'],left,right,.062,T,6)
    for f in faces: g.polygon(p['cover'],f,T)
    if shape in ('shed','carport','canopy','cantilever','flat'): outer=faces[0]
    else:outer=base
    g.polygon('soffit',[(x,y,z-thick) for x,y,z in outer[::-1]],T)
    for i in range(4):
        p0,p1=outer[i],outer[(i+1)%4]
        g.polygon(trim,[p0,(p0[0],p0[1],p0[2]-thick),(p1[0],p1[1],p1[2]-thick),p1],T)
    if shape in ('gable','gablecanopy'):
        for x in [-a,a]:
            for side in (-1,1):
                eave=(x,side*b,e)
                apex=(x,0,e+r)
                g.polygon(trim,[eave,(x,side*b,e-thick*1.35),(x,0,e+r-thick*1.35),apex] if side*(1 if x>0 else -1)>0 else
                          [apex,(x,0,e+r-thick*1.35),(x,side*b,e-thick*1.35),eave],T)
    if p.get("solar") or p.get("solar_strip"):
        full=bool(p.get("solar"))
        cols,rows=(9,5) if full else (4,1)
        xmin,xmax=(-a+.30,a-.30) if full else (-a*.65,a*.40)
        ymin,ymax=(-b+.24,b-.30) if full else (b*.30,b*.77)
        for i in range(cols):
            for j in range(rows):
                x0=xmin+i*(xmax-xmin)/cols+.018
                x1=xmin+(i+1)*(xmax-xmin)/cols-.018
                y0=ymin+j*(ymax-ymin)/rows+.018
                y1=ymin+(j+1)*(ymax-ymin)/rows-.018
                xy=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
                def roof_z(x,y):
                    if full:return e+(.5+y/D)*r
                    return e+r*min(1-abs(y)/b,(a-abs(x))/min(a,b))
                g.polygon("solar",[(x,y,roof_z(x,y)+.045) for x,y in xy],T,
                          uv=[(0,0),(1,0),(1,1),(0,1)])


def structure(g,T,p):
    L,D=p['size_m']
    e=p['eave_m']
    ov=p.get('overhang',.42)
    x,y=L/2-ov,D/2-ov
    shape=p['shape']
    if shape=='rail':
        g.box('railwhite',-L/2,L/2,-.03,.03,.10,.15,T)
        g.box('railwhite',-L/2,L/2,-.04,.04,e-.055,e,T)
        bays=round(L/1.99)
        for i in range(bays+1):
            u=-L/2+i*L/bays
            g.box('railwhite',u-.026,u+.026,-.031,.031,0,e,T)
        for i in range(bays*9):
            u=-L/2+(i+.5)*L/(bays*9)
            # 正方形の中桟は上下の胴縁で閉じる。見える側面4枚だけを作る。
            a=.012
            for x0,y0,x1,y1 in [(-a,-a,a,-a),(a,-a,a,a),(a,a,-a,a),(-a,a,-a,-a)]:
                g.polygon('railwhite',[(u+x0,y0,.13),(u+x1,y1,.13),(u+x1,y1,e-.02),(u+x0,y0,e-.02)],T)
        return
    if shape=='fence':
        g.box('block',-L/2,L/2,-.1,.1,0,.62,T)
        for i in range(4):
            center=(i-1.5)*(L-.62)/3
            g.box('block',center-.30,center+.30,-.11,.11,.62,e,T)
        for side in (-.9,.9):g.box('iron',-L/2,L/2,-.026,.026,.90+side*.24,.93+side*.24,T)
        for i in range(round(L/.14)):
            xx=-L/2+.07+i*.14
            g.box('iron',xx-.011,xx+.011,-.019,.019,.63,1.12,T)
        return
    if shape in ('carport','bowcarport','canopy','cantilever','hipcanopy','gablecanopy'):
        for xx in ([] if shape=='cantilever' else [-x,x]):
            for yy in [-y,y]:
                g.box(p['wall'],xx-.045,xx+.045,yy-.045,yy+.045,.0,e+((yy/D+.5)*p['rise_m'] if shape=='carport' else 0),T)
        if shape=='carport':
            for n in range(6):
                xx=-L/2+n*L/5
                g.beam("steel",(xx,-D/2,e+.016),(xx,D/2,e+p['rise_m']+.016),.033,T,4)
    else:
        for side,length,frame in [('front',2*x,translate(y=y)),('back',2*x,translate(y=-y)@turn(180)),
                                  ('right',2*y,translate(x=x)@turn(90)),('left',2*y,translate(x=-x)@turn(270))]:
            wp=p['wall']
            if side=='left' and p.get('recess'):
                frame=frame@translate(y=-.78)
                wp='porchtile'
                for edge in (-y,y):
                    g.box('porchtile',-x,-x+.79,edge-.065,edge+.065,.28,e,T)
            openings=p['openings'].get(side,[])
            if p.get('low_detail'):
                ft=T@frame
                g.box('concrete',-length/2,length/2,-.12,0,0,.24,ft)
                g.box(wp,-length/2,length/2,-.12,0,.24,e,ft)
                for center,z,w,h,kind in openings:
                    center*=length
                    for k,margin,depth in [('frame',0,.012),('door' if kind=='door' else 'glass',.045,.020)]:
                        a,b=center-w/2+margin,center+w/2-margin
                        g.polygon(k,[(b,depth,z+margin),(a,depth,z+margin),(a,depth,z+h-margin),(b,depth,z+h-margin)],ft)
            else:
                facade(g,T@frame,length,wp,e,openings)
        if shape in ('shed','flat'):
            for sign in (-1,1):
                tri=[(sign*x,-y,e),(sign*x,y,e),(sign*x,y,e+p['rise_m'])]
                g.polygon(p['wall'],tri if sign>0 else tri[::-1],T)
            g.box(p['wall'],-x,x,y-.1,y,e,e+p['rise_m'],T)
        elif shape=='clipped':
            # 半切妻の妻壁。短い妻側の斜面の下に台形の妻壁が立つ。
            ztop=e+p['rise_m']*.72
            half=(1-(ztop-e)/p['rise_m'])*D/2
            for sign in [-1,1]:
                pts=[(sign*x,-y,e),(sign*x,y,e),(sign*x,half,ztop),(sign*x,-half,ztop)]
                g.polygon(p['wall'],pts if sign>0 else pts[::-1],T)
        for side in (-1,1):
            g.beam('trim',(-L/2,side*D/2,e-.09),(L/2,side*D/2,e-.09),.059,T,5)
        g.beam('trim',(x-.14,y+.042,.10),(x-.14,y+.042,e-.08),.042,T,6)
    if p.get('recess'):
        # 妻側の暗いガラリ、玄関灯、引込んだ袖壁に沿う框。
        g.box('frame',-x-.035,-x+.02,-.46,.46,e+1.08,e+1.64,T)
        for j in range(7):
            g.box('shadow',-x-.042,-x-.034,-.39,.39,e+1.12+j*.066,e+1.142+j*.066,T)
        g.box('frame',-x+.70,-x+.75,1.51,1.69,1.63,1.97,T)
        g.box('soffit',-x+.682,-x+.70,1.53,1.67,1.66,1.94,T)
    if p.get('utility'):
        # 道路壁面に露出する電気メーター、引込管、給湯配管。
        frame=T@translate(y=-y)@turn(180)
        for uu in (-.26*x,.68*x):
            g.box('sill',uu-.105,uu+.105,.028,.113,1.44,1.74,frame)
            g.beam('sill',(uu,0.08,.18),(uu,0.08,1.43),.018,frame,5)
        g.beam('sill',(.72*x,.058,2.30),(.72*x,.058,e-.15),.019,frame,5)
        # 南面は洗濯物干しの張出しが道路側の角まで続く。
        frame=T@translate(x=x)@turn(90)
        g.box('iron',-1.72,1.64,0,.68,2.87,2.99,frame)
        g.box('iron',-1.72,1.64,.64,.68,3.83,3.89,frame)
        for i in range(22):
            u=-1.67+i*.151
            g.box('iron',u-.012,u+.012,.64,.67,2.99,3.86,frame)
    roof(g,T,p,L,D)
    if p.get('gallery'):
        g.box("concrete",-x,x,y,y+1.15,2.57,2.74,T)
        g.box("plaster",-x,x,y+1.03,y+1.15,2.73,3.72,T)
        for i in range(8):
            u=-x+i*2*x/7
            g.box("metal",u-.055,u+.055,y+.99,y+1.1,3.71,e-.05,T)
        for i in range(15):
            left=x+(.0+i*.25)
            g.box("concrete",left,left+.25,y-.42,y+1.13,0,2.74*(15-i)/15,T)


def build(row):
    objects=[]
    for number, part in enumerate(row["parts"]):
        g=Parts()
        center=part["offset_m"]
        T=translate(*center) @ turn(part['yaw_local_deg'])
        structure(g,T,part)
        objects.append(g.emit(f"{row['id']}_{number+1:02d}_{part['name']}"))
    return objects
