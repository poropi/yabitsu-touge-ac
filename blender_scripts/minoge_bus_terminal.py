"""蓑毛折り返し場の施設。元点は北緯35.41571、東経139.22850。+X東、+Y北、+Z上。"""
from pathlib import Path
import json
import math
import random
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "assets/landmarks/minoge_bus/artwork"
WORK = ROOT / "export/compare/minoge_bus/facilities/work"
MATERIALS = {}
SOURCES = {
    "市": "https://www.city.hadano.kanagawa.jp/material/files/group/3/R021118_shiryou1-6.pdf",
    "現地写真": "https://jnr103.seesaa.net/article/202209article_2.html",
    "観光": "https://tanzawa-oyama.jp/climb/route/minoge-afuri/",
    "電話寸法": "https://www.pref.kanagawa.jp/documents/28917/170honbun.pdf",
    "面板寸法": "https://busmaniax.com/view/item/000000000262?category_page_id=ct81",
    "神奈中": "https://transfer-cloud.navitime.biz/kanachu/courses?busstop=00021598",
    "自販機寸法": "https://www.fujielectric.co.jp/products/food/vending/product_series/c02_1.html",
}
RECORDS = {}
COLORS = {
    "log":"89583d","white":"e1e0d3","beam":"664631","dark":"393331","trim":"594637",
    "shingles":"594b43","slate":"53595a","concrete":"98978e","iron":"686b66","black":"353b38",
    "blue":"1f68a4","blue2":"165389","yellow":"edc04d","orange":"cf462e","brick":"9b5142",
    "red":"a84537","postred":"b44530","cream":"dedcce","aqua":"558a85","olive":"85a364",
    "green":"538245","gray":"a6a6a3","glass":"9aaea4","gutter":"655c53",
    "woodend":"d5cbbb","sill":"4d4e48","map":"dddacb","stone":"8a8981",
}


def linear(color):
    return tuple(((int(color[i:i+2],16)/255+.055)/1.055)**2.4 for i in (0,2,4))


def material(name, tex=None):
    key=(name,tex)
    if key in MATERIALS:
        return MATERIALS[key]
    rgb=linear(COLORS.get(name,name))
    m=bpy.data.materials.new("蓑毛・"+(tex or name))
    m.diffuse_color=(*rgb,1)
    m.use_nodes=True
    nt=m.node_tree
    sh=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
    sh.inputs['Base Color'].default_value=(*rgb,1)
    sh.inputs['Roughness'].default_value=.78
    if tex:
        nt.nodes.active=node=nt.nodes.new('ShaderNodeTexImage')
        node.image=bpy.data.images.load(str(ART/f'terminal_{tex}.png'),check_existing=True)
        nt.links.new(node.outputs['Color'],sh.inputs['Base Color'])
    elif name in {'concrete','stone'} or name not in COLORS and len(name)==6:
        coord=nt.nodes.new('ShaderNodeTexCoord');grain=nt.nodes.new('ShaderNodeTexNoise')
        grain.inputs['Scale'].default_value=6;grain.inputs['Detail'].default_value=4
        nt.links.new(coord.outputs['Object'],grain.inputs[0]);r=nt.nodes.new('ShaderNodeValToRGB')
        r.color_ramp.elements[0].color=(*[c*.65 for c in rgb],1)
        r.color_ramp.elements[1].color=(*[min(1,c*1.38) for c in rgb],1)
        nt.links.new(grain.outputs[0],r.inputs[0])
        fine=nt.nodes.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=135
        nt.links.new(coord.outputs['Object'],fine.inputs[0])
        speck=nt.nodes.new('ShaderNodeValToRGB')
        speck.color_ramp.elements[0].position=.27;speck.color_ramp.elements[0].color=(.40,.38,.34,1)
        speck.color_ramp.elements[1].position=.69;speck.color_ramp.elements[1].color=(1,1,1,1)
        nt.links.new(fine.outputs[0],speck.inputs[0])
        mix=nt.nodes.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.65
        nt.links.new(r.outputs[0],mix.inputs[1]);nt.links.new(speck.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],sh.inputs['Base Color'])
        bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=.007
        nt.links.new(fine.outputs[0],bump.inputs['Height']);nt.links.new(bump.outputs[0],sh.inputs['Normal'])
    if name=='glass':
        sh.inputs['Alpha'].default_value=.13;m.diffuse_color=(*rgb,.13)
        sh.inputs['Roughness'].default_value=.17
    MATERIALS[key]=m
    return m


class Part:
    def __init__(self, root):
        self.root=root
        self.verts=[];self.faces=[];self.slots=[];self.indices=[];self.uv=[]

    def surface(self, vertices, faces, mat, uv=None):
        base=len(self.verts);self.verts.extend(vertices)
        if mat not in self.slots:self.slots.append(mat)
        idx=self.slots.index(mat)
        for i,f in enumerate(faces):
            self.faces.append(tuple(v+base for v in f));self.indices.append(idx)
            self.uv.append(uv[i] if uv else [(0,0),(1,0),(1,1),(0,1)][:len(f)] if len(f)<=4 else [(0,0)]*len(f))

    def box(self,x,y,z,w,d,h,mat):
        v=[(x+a*w/2,y+b*d/2,z+c*h/2) for c in [-1,1] for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        self.surface(v,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat)

    def face(self,x,y,z,w,h,mat):
        self.surface([(x-w/2,y,z-h/2),(x+w/2,y,z-h/2),(x+w/2,y,z+h/2),(x-w/2,y,z+h/2)],[(0,1,2,3)],mat)

    def rod(self,a,b,r,mat,n=8,cap=None,r2=None):
        a,b=Vector(a),Vector(b);axis=(b-a).normalized()
        if abs(axis.z)<.95: u=axis.cross(Vector((0,0,1))).normalized()
        else:u=Vector((1,0,0))
        v=axis.cross(u).normalized()
        rings=[[p+rad*(u*math.cos(i*math.tau/n)+v*math.sin(i*math.tau/n)) for i in range(n)] for p,rad in [(a,r),(b,r if r2 is None else r2)]]
        faces=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        uvs=[[(0,i/n),(0,(i+1)/n),(1,(i+1)/n),(1,i/n)] for i in range(n)]
        self.surface(rings[0]+rings[1],faces,mat,uvs)
        self.surface(rings[0],[tuple(reversed(range(n)))],cap or mat)
        self.surface(rings[1],[tuple(range(n))],cap or mat)

    def commit(self,name):
        mesh=bpy.data.meshes.new(name);mesh.from_pydata(self.verts,[],self.faces);mesh.update()
        ob=bpy.data.objects.new(name,mesh);self.root.users_collection[0].objects.link(ob);ob.parent=self.root
        for mat in self.slots:mesh.materials.append(mat)
        uv=mesh.uv_layers.new(name='UVMap')
        for p,index,coords in zip(mesh.polygons,self.indices,self.uv):
            p.material_index=index
            for k,co in zip(p.loop_indices,coords):uv.data[k].uv=co
        return ob


def root(key,name,x,y,front,photos,basis,replace=None,other="",sources=("現地写真",),hit=True):
    o=bpy.data.objects.new(key,None);bpy.context.scene.collection.objects.link(o)
    o.empty_display_size=.2;o.location=(x,y,0);o.rotation_euler.z=math.radians(180-front)
    o['表示名']=name
    RECORDS[key]=dict(name=name,lat=round(35.41571+y/110946,8),lon=round(139.2285+x/(111320*math.cos(math.radians(35.41571))),8),
                      heading_deg=front,heading_basis="正面（局所−Y）を真北から時計回り",collision=hit,replace=replace,
                      photos=photos,dimension_basis=basis,limitations=other,sources=[SOURCES[s] for s in sources])
    return o


def roof(p,w,length,eave,ridge,mat):
    for k in [-1,1]:
        v=[(0,-length/2,ridge),(0,length/2,ridge),(k*w/2,length/2,eave),(k*w/2,-length/2,eave)]
        if k>0:v.reverse()
        low=[(x,y,z-.075) for x,y,z in v]
        # 頂面の長手方向にシングルを並べる。
        uv=[(y/3+1,z/.68) for x,y,z in v]
        p.surface(v,[(0,1,2,3)],mat,[uv])
        p.surface(low,[tuple(reversed(range(4)))],material("trim"))
        for i in range(4):
            j=(i+1)%4;p.surface([v[i],low[i],low[j],v[j]],[(0,1,2,3)],material("trim"))


def toilet():
    o=root('terminal_toilet','公衆トイレ「蓑毛化粧処」',-15.385,-6.348,115,
           ['shelter.png','terminal_inside.png','shelter_front.png','../sv/p025_l.png'],
           '棟端を上り・横・橋から見通した交点の距離5.98m。幅は妻面の両軒の間隔と標柱2.46mの写真比。',
           ['s2_minoge.shrine','s2_minoge.buildings[12]'],'外観のみ。建物内の区画と裏の配管は推定対象外。',('市','現地写真','観光'))
    p=Part(o);c=material('concrete');wood=material('log','log');ends=material('woodend');dark=material('dark')
    p.box(0,0,.18,4.78,4.90,.36,c); p.box(0,-2.77,.18,4.84,.70,.36,c)
    p.box(.83,-3.31,.105,2.13,.44,.21,c)
    p.box(-1.41,-3.44,.21,2.90,.73,.42,c)
    p.box(-1.42,-3.73,.21,2.92,.18,.42,c)
    for x in [-2.81,-1.64,-.20]:
        p.rod((x,-3.74,.40),(x,-3.74,.99),.027,material('iron'))
    p.rod((-2.81,-3.74,1),(-.20,-3.74,1),.03,material('iron'))
    for i in range(17):
        x=-2.79+i*.154;p.rod((x,-3.74,1),(x+.072,-3.74,1),.031,material('yellow'))
    p.box(0,0,1.45,4.39,4.50,2.2,dark)
    for i in range(13):
        z=.43+i*.179
        # 開口の丸太小口が山形を描く。
        gap=.46 if i<9 else .41 if i==9 else .28 if i==10 else .0
        if gap:
            spans=[(-2.38,-1.18-gap),(-1.18+gap,1.18-gap),(1.18+gap,2.38)]
        else:spans=[(-2.38,2.38)]
        for a,b in spans:
            p.rod((a,-2.44,z),(b,-2.44,z),.116,wood,8,ends)
        for x in [-2.26,0,2.26]:
            if x==0:p.rod((x,-2.57,z+.01),(x,-2.24,z+.01),.108,wood,8,ends)
            else:p.rod((x,-2.59,z+.009),(x,2.53,z+.009),.114,wood,8,ends)
        p.rod((-2.38,2.38,z),(2.38,2.38,z),.116,wood,8,ends)
    for x in [-1.18,1.18]:
        p.box(x,-2.20,1.28,1.04,.17,1.87,material('black'))
        p.face(x+(.56 if x>0 else -.56),-2.565,2.01,.19,.21,material('white','male' if x>0 else 'female'))
    for y in [-2.46,2.43]:
        p.surface([(-2.44,y,2.60),(2.44,y,2.60),(0,y,3.82)],[(0,1,2)],material('beam'))
        for i in range(-10,11):
            x=i*.205;top=3.71-abs(x)*.47
            p.box(x,y-.013,(top+2.59)/2,.176,.047,top-2.59,wood)
    p.box(0,-2.506,3.40,1.37,.06,.30,material('trim'))
    p.face(0,-2.539,3.40,1.32,.25,material('white','toilet_title'))
    roof(p,5.95,6.02,2.65,4.08,material('shingles','shingles'))
    for x in [-2.87,2.87]:
        p.rod((x,-2.94,2.57),(x,2.99,2.57),.055,material('gutter'))
    for y in [-1.43,.71]:
        p.box(2.38,y,1.95,.045,.71,.77,dark)
        for i in range(5):p.box(2.42,y+(i-2)*.143,1.95,.058,.051,.78,wood)
    p.rod((2.44,2.12,.06),(2.44,2.12,2.59),.064,material('gutter'))
    p.commit('化粧処・左右の入口と白い小口の丸太')


def pedestal(p,z,w,h,mat):
    p.box(0,0,z+h/2,w,w,h,mat)


def lantern():
    o=root('terminal_lantern','化粧処の脇の石灯籠',-12.467,-4.075,110,['shelter.png','entry.png','terminal_inside.png'],
           '2方向で台座中心を交差。石灯籠の頂と基壇を3方向で交会し、高さ2.365m。',other='竿の刻字は判読できず石面のみ。')
    p=Part(o);m=material('stone');c=material('concrete')
    for z,w,h in [(0,.85,.12),(.12,.74,.17),(.29,.59,.19),(.48,.47,.18)]:pedestal(p,z,w,h,m)
    p.rod((0,0,.64),(0,0,.90),.245,c,4,r2=.16);p.rod((0,0,.89),(0,0,1.18),.16,c,4,r2=.205)
    pedestal(p,1.15,.49,.12,c);pedestal(p,1.27,.40,.05,c)
    for x in [-.145,.145]:
        for y in [-.145,.145]:p.box(x,y,1.47,.07,.07,.32,c)
    pedestal(p,1.62,.44,.07,m)
    p.rod((0,0,1.69),(0,0,1.74),.39,m,8,r2=.37);p.rod((0,0,1.74),(0,0,1.88),.37,m,8,r2=.155)
    p.rod((0,0,1.87),(0,0,1.96),.10,c,8,r2=.12);p.rod((0,0,1.96),(0,0,2.07),.12,m,8,r2=.045)
    ob=p.commit('石灯籠・角窓と段状の基壇');ob.scale=(1.08,1.08,2.365/2.07)


def bulletin(key,name,x,y,w,h,art):
    o=root(key,name,x,y,26,['shelter.png','entry.png'],'2撮影点の板中央への方位交点、化粧処の横板を尺度にした推定。',other='地図と本文は色面・線で略記。')
    p=Part(o);frame=material('trim');z=.47+h/2
    for xx in [-w/2+.023,w/2-.023]:p.box(xx,0,(.47+h)/2,.073,.10,.47+h,frame)
    p.box(0,0,z,w,.067,h,frame);p.face(0,-.035,z,w-.08,h-.09,material('map',art));p.commit(name)


def wall():
    o=root('terminal_park_wall','丹沢大山国定公園の石名板と段違いの石積み',-14.92,.815,104.7,
           ['park_board.png','terminal_middle.png','terminal_inside.png'],'石名板と左の地図板の中心を各3方向から求め、その距離2.08mと欄干・標柱との比で採寸。',other='石面の割れ・刻字の深さと背面は近似。')
    p=Part(o);rng=random.Random(113);wallmat=material('55514b')
    p.box(-1.48,.02,.515,2.72,.70,1.03,wallmat);p.box(1.17,.02,.84,2.61,.70,1.68,wallmat)
    for row in range(4):
        left=-2.83 if row<2 else -.14
        right=2.52
        count=round((right-left)/(.55 if row>1 else .60))
        boundaries=[left]+[left+(right-left)*j/count+rng.uniform(-.14,.14) for j in range(1,count)]+[right]
        for a,b in zip(boundaries,boundaries[1:]):
            width=b-a;cx=(a+b)/2;z=(row+.5)*.425
            top=.245+rng.uniform(-.035,.04);bottom=.233+rng.uniform(-.02,.035)
            profile=[(-.49,-.64),(-.23,-1),(.25,-.98),(.49,-.60),(.50,.51),(.25,.99),(-.21,.99),(-.49,.54)]
            corners=[(cx+width*(dx+rng.uniform(-.018,.018)),z+dz*(top if dz>0 else bottom)) for dx,dz in profile]
            vv=[(x,-.285,z1) for x,z1 in corners]+[(cx+(x-cx)*.90,-.435-rng.random()*.055,z+(z1-z)*.90) for x,z1 in corners]+[(cx,-.52,z)]
            fs=[(i,(i+1)%8,(i+1)%8+8,i+8) for i in range(8)]+[(i+8,(i+1)%8+8,16) for i in range(8)]
            p.surface(vv,fs,material(rng.choice(['514c46','5a5550','62605a','58564f','55544b','68645d'])))
        # 端で道路側の面から奥へ回り込む小口石。
        for xx,direction in [(left,-1),(right,1)]:
            for j in range(2):
                cy=-.13+j*.37
                yz=[(cy+.20*dy,(row+.5)*.425+.232*dz) for dy,dz in [(-1,-.61),(-.58,-1),(.54,-.97),(1,-.60),(1,.59),(.46,1),(-.61,.99),(-1,.50)]]
                vv=[(xx-d  *direction,y,z1) for d in [.03,-.045] for y,z1 in yz]+[(xx+.081*direction,cy,(row+.5)*.425)]
                fs=[(j,(j+1)%8,(j+1)%8+8,j+8) for j in range(8)]+[(j+8,(j+1)%8+8,16) for j in range(8)]
                p.surface(vv,fs,material(rng.choice(['514c46','62605a','58564f'])))
    p.box(-.1,-.50,.053,5.58,.47,.106,material('concrete'))
    for i in range(6):
        xx=.14+i*.397;cy=.36+rng.uniform(-.06,.10);height=.20+rng.uniform(.04,.26)
        verts=[(xx,cy,1.76+height)]
        for zz,radius in [(1.76+height*.55,.32),(1.65,.40)]:
            for j in range(9):
                ang=j*math.tau/9;w=radius*rng.uniform(.89,1.14)
                verts.append((xx+w*math.cos(ang),cy+w*.67*math.sin(ang),zz+rng.uniform(-.052,.052)))
        faces=[(0,j+1,1+(j+1)%9) for j in range(9)]+[(1+j,10+j,10+(j+1)%9,1+(j+1)%9) for j in range(9)]
        p.surface(verts,faces,material(rng.choice(['40583d','365035','405d3c','4b603f'])))
        for _ in range(65):
            theta=rng.random()*math.tau
            phi=rng.uniform(.2,math.pi/2)
            x=xx+.37*math.cos(theta)*math.sin(phi)
            y=cy+.25*math.sin(theta)*math.sin(phi)
            z=1.72+height*math.cos(phi)
            width=rng.uniform(.034,.069)
            p.surface([(x-width,y,z),(x,y-.024,z-.024),(x+width,y,z+.008),(x,y+.021,z+.031)],
                      [(0,1,2,3)],material(rng.choice(['486341','3c593b','4e6943','395539'])))
    p.box(1.05,-.525,1.00,1.42,.06,.686,material('stone'))
    p.face(1.05,-.557,1.00,1.40,.666,material('gray','park_stone'))
    p.commit('名板・二段と四段の自然石')
    o=root('terminal_park_map','国定公園の地図板',-15.133,-.0475,100.8,['park_board.png','terminal_middle.png'],
           '石積み左半分の地図面。標柱・銘板との写真比。',other='読める見出しのみ記入。退色した地図の地名は略した。')
    p=Part(o);frame=material('trim')
    for x in [-.68,.68]:p.box(x,.04,.63,.073,.067,1.26,frame)
    p.box(0,0,1.72,1.58,.10,1.28,frame);p.face(0,-.052,1.72,1.54,1.24,material('map','park_map'));p.commit('石積み左手の退色した案内図')
    o=root('terminal_park_notice','石積み左端の白い掲示',-16.846,-1.439,102,['park_board.png','shelter.png'],'石垣左端と地図との寸法比。',other='掲示本文は判読できず色面のみ。')
    p=Part(o)
    for x in [-.34,.34]:p.box(x,0,.79,.034,.035,1.58,material('iron'))
    p.box(0,0,1.42,.84,.044,.61,material('white'));p.face(0,-.024,1.42,.82,.59,material('map','notice'));p.commit('石垣左の白い掲示')


def telephone():
    o=root('terminal_telephone','切妻屋根の公衆電話ボックス',-13.056,4.269,126,['park_board.png','stops.png','terminal_inside.png'],
           '県道路占用許可基準p75の一般型幅85cm・奥行96cm・高さ226cmを尺度に、現地の切妻・基壇を写真比で加えた。',other='現地型の製作寸法は未確認。',sources=('電話寸法','現地写真'))
    p=Part(o);frame=material('trim');glass=material('glass');p.box(0,0,.075,1.17,1.22,.15,material('concrete'))
    for x in [-.445,.445]:
        for y in [-.46,.46]:p.box(x,y,1.19,.054,.059,2.09,frame)
        p.box(x,0,1.26,.019,.88,1.96,glass);p.box(x,0,1.03,.045,.93,.055,frame)
    for y in [-.46,.46]:
        for z in [.22,1.02,2.20]:p.box(0,y,z,.925,.062,.060,frame)
        p.box(0,y,1.21,.91,.019,1.97,glass);p.box(0,y,1.21,.042,.049,1.94,frame)
        p.surface([(-.51,y,2.21),(.51,y,2.21),(0,y,2.57)],[(0,1,2)],material('cream'))
    p.box(-.18,.24,1.01,.50,.25,.047,frame)
    p.box(-.22,.22,1.22,.24,.17,.37,material('green'));p.box(-.22,.122,1.27,.14,.029,.128,material('dark'))
    p.rod((-.35,.109,1.14),(-.35,.109,1.39),.033,material('green'))
    roof(p,1.17,1.23,2.24,2.64,material('slate'))
    p.commit('木枠・切妻・緑の電話機')
    o=root('terminal_register','電話脇の屋根付き登山届入れ・マス釣りセンターの縦案内',-13.08,5.53,117,['stops.png','west_stop_back.png','west_stop_upper.png','terminal_inside.png','../sv/p000_f.png'],
           '電話箱と電柱の間の茶色い投函箱。登山届ポストの存在は丹沢・大山エリアナビで照合。隣の白い縦案内の四隅をstopsとwest_stop_backの別撮影点で交会し、幅0.42m・高さ1.58mと推定。',other='票の文字・様式は略記。',sources=('観光',))
    p=Part(o);b=material('beam');p.box(0,0,.115,.48,.42,.23,material('concrete'));p.box(0,0,.72,.17,.14,1.02,b)
    p.box(0,0,1.39,.43,.34,.59,b);p.face(0,-.175,1.42,.35,.32,material('map','notice'));roof_section=Part(o)
    roof(roof_section,.60,.58,1.72,1.93,material('trim'));roof_section.commit('投函箱・雨よけ');p.commit('登山届入れ')
    # カメラの校正座標で拾った四隅を、登山届グループのローカル座標に戻す。
    base_z=1.50
    inverse=o.rotation_euler.to_matrix().inverted()
    def relative(east,north,z):
        return inverse@Vector((east-o.location.x,north-o.location.y,z-base_z))
    p=Part(o)
    p.rod(relative(-14.063,6.648,1.61),relative(-13.916,6.585,5.444),.035,material('iron'),10)
    p.rod(relative(-14.063,6.648,1.54),relative(-14.059,6.647,1.61),.137,material('concrete'),8)
    # 外側にわずかに張り出す赤茶の縁。表示のある面は、撮影された東側。
    corners=[relative(-13.974,6.652,2.533),relative(-13.934,7.068,2.534),
             relative(-13.770,7.021,4.122),relative(-13.866,6.609,4.114)]
    extrude=inverse@Vector((-.020,.002,0))
    rear=[pt+extrude for pt in corners]
    p.surface(rear,[tuple(reversed(range(4)))],material('673d36'))
    for i in range(4):
        j=(i+1)%4
        p.surface([corners[i],rear[i],rear[j],corners[j]],[(0,1,2,3)],material('673d36'))
    p.surface(corners,[(0,1,2,3)],material('white','fishing_banner'))
    for a,b in [(relative(-13.96,6.6,4.08),corners[3]),(relative(-14.03,6.62,2.56),corners[0])]:
        p.rod(a,b,.017,material('trim'),6)
    p.commit('みのげマス釣りセンターの白い縦案内・支柱')



def stops():
    import s1_bus_stop as prototype
    c=bpy.data.collections.new('蓑毛・標柱の構成部品');bpy.context.scene.collection.children.link(c)
    for key,label,x,y,heading in [('terminal_stop_e','蓑毛・秦野駅方面の標柱',15.086,-1.531,199)]:
        o=root(key,label,x,y,heading,['stops_e.png','east_stop_face.png','round_stools.png','../sv/p000_b.png'],
               '白百合型のアーチ頭部と細く絞った脚が一致。既存s1_bus_stopの本体・台座形状を再利用。実物面板565×388mmが基準。写真2点から得た地面～頭頂2.35mに合わせ高さのみ0.955倍。',
               other='神奈中2番・秦野駅行。2022年の現地記録で下りカーブと照合。時刻は罫線。横断歩道脇の1番方面の古い標柱は2017年に確認、2025年7月は同位置の台座が写らず配置を保留。',sources=('面板寸法','神奈中','現地写真'))
        metal=material('gray');body=prototype.build_body(c,material('cream','schedule'),metal)
        body.name=label+'・白百合型';body.parent=o
        # 既存形状の各印刷面を、この停留所だけの原画へ割り付ける。
        me=body.data;me.materials.append(material('cream','stop_name'))
        uv=me.uv_layers.active.data
        for poly in me.polygons:
            if poly.material_index or abs(poly.normal.y)<.99:continue
            is_head=poly.center.z>=prototype.HEAD_BASE
            if is_head:poly.material_index=2
            lo=prototype.HEAD_BASE if is_head else prototype.PRINT_END
            hi=2.452 if is_head else prototype.HEAD_BASE
            for j in poly.loop_indices:
                co=me.vertices[me.loops[j].vertex_index].co
                uv[j].uv=(.5+(1 if poly.normal.y<0 else -1)*co.x/prototype.FACE_WIDTH,(co.z-lo)/(hi-lo))
        base=prototype.build_base(c,material('5b5546'));base.name=label+'・コンクリート脚';base.parent=o
        if key.endswith('_e'):
            p=Part(o);p.box(0,-.06,.668,.214,.03,.29,material('white'));p.face(0,-.078,.668,.204,.27,material('map','notice'))
            p.box(-.204,-.01,2.025,.008,.064,.275,material('ac7772'));p.commit('低い追掲札と面板脇の桃色の札')
        for cpart in o.children:
            cpart.scale.z=.955
    o=root('terminal_alight','商店前・降車場の角型標柱',5.27,-17.41,8,['shop_inside.png','return_bus.png'],'2022年の正面写真の黄色い角丸面板と自販機の高さの比較。2025年はバスに隠れる。',other='黄色い降車場の文字を再現。')
    p=Part(o);p.box(0,0,.095,.46,.35,.19,material('concrete'));p.rod((0,0,.16),(0,0,1.98),.030,material('gray'))
    p.box(0,0,1.92,.385,.046,.28,material('yellow'));p.face(0,-.025,1.92,.37,.25,material('cream','alight'));p.commit('降車場・黄色の面板')


def shop():
    o=root('terminal_shop_eave','商店前の緑色の庇とシャッター',8.12,-18.35,6,
           ['return_bus.png','../sv/p000_b.png','entry.png'],'東西の軒先を県道の2地点から見通し、軒高は隣の自販機との比で推定。',
           other='M03の南側住宅本体と接続する庇・店先だけを制作。待合所・切符売場・独立したベンチの用途を示すものは撮影範囲で確認できない。')
    p=Part(o);w=8.65; top=3.12;low=2.61
    p.surface([(-w/2,-1.0,low),(w/2,-1.0,low),(w/2,1.0,top),(-w/2,1.0,top)],[(0,1,2,3)],material('aqua'))
    p.box(0,-.99,low-.07,w,.09,.14,material('trim'))
    for i in range(20):
        x=-w/2+.08+i*(w-.16)/19
        p.rod((x,-1,low+.016),(x,1,top+.016),.019,material('aqua'),4)
    p.box(-.76,.10,2.30,6.96,.05,.53,material('log','log'))
    for sx in [-2.62,-.80,.98]:
        p.box(sx,.12,1.07,1.76,.07,2.02,material('gray'))
        for i in range(23):p.box(sx,.077,.13+i*.085,1.76,.014,.012,material('iron'))
    p.commit('緑の板金庇・シャッターの店先')
    o=root('terminal_vending','商店前の飲料自動販売機の列',2.70,-18.01,6,['shop_inside.png','return_bus.png'],
           '2017年の広場内で赤・白・青・青の順に4台。富士電機の同種機の公表外寸1.830×1.027×0.756mを尺度にした。',
           other='2025年は停車したバスが正面を遮る。台数・外装は2017年の配置を採用し、商品名は省略。',sources=('自販機寸法','現地写真'))
    p=Part(o)
    for i,color in enumerate(['red','white','blue2','blue']):
        x=(i-1.5)*1.06;b=material(color)
        for xx in [x-.35,x+.35]:p.box(xx,0,.045,.125,.59,.09,material('concrete'))
        p.box(x,0,.968,1.027,.756,1.737,b);p.box(x,-.388,1.26,.92,.026,.877,material('cream'))
        p.face(x,-.404,1.26,.87,.853,material('map','vending'))
        p.box(x-.07,-.393,.35,.60,.025,.132,material('dark'));p.box(x-.07,-.414,.40,.62,.045,.035,material('gray'))
        p.box(x+.315,-.39,.708,.218,.026,.261,material('gray'));p.box(x+.315,-.408,.75,.108,.009,.034,material('black'))
    p.commit('自販機4台・三段の商品と取出口')
    o=root('terminal_postbox','商店のシャッター脇の赤い郵便差出箱',6.51,-17.35,6,['return_bus.png','shop_inside.png'],
           '赤い箱は2025年に店先で確認。寸法はシャッターと隣の自販機との比。',other='郵便案内の細字は判読できず略記。')
    p=Part(o);p.box(0,0,.43,.115,.11,.86,material('iron'));p.box(0,0,1.10,.36,.255,.49,material('postred'))
    p.box(0,-.134,1.21,.228,.022,.054,material('dark'));p.face(0,-.136,1.05,.16,.10,material('map','notice'))
    p.commit('店先の郵便差出箱')


def bins():
    o=root('terminal_bins','化粧処の南側の青い蓋付き収納箱2台',-9.02,-12.86,64,
           ['terminal_reverse.png','terminal_middle.png','entry.png'],'正面・広場内で中央の境とそれぞれの蓋を確認。長辺2台計約3.0m。',other='収集日の袋の山は省略。')
    p=Part(o)
    for i in [-1,1]:
        x=i*.77
        for dx in [-.61,.61]:
            for y in [-.26,.26]:p.box(x+dx,y,.055,.075,.065,.11,material('black'))
        p.box(x,0,.399,1.50,.74,.61,material('blue'));p.box(x,0,.716,1.52,.78,.07,material('blue2'))
        p.box(x,-.182,.758,1.47,.395,.026,material('blue'))
        p.box(x-.59,-.374,.50,.14,.01,.055,material('yellow'))
    p.commit('左右の青い収納箱と蓋')


def enclosure():
    o=root('terminal_enclosure','青い箱と化粧処の間の低いコンクリート囲い',-10.87,-10.42,61,
           ['shelter.png','terminal_middle.png','entry.png'],'青い箱と入口手すりの間に続く囲いを3視点で照合。')
    p=Part(o);c=material('concrete')
    p.box(0,0,.266,3.55,.21,.532,c);p.box(-1.67,.49,.26,.21,.92,.52,c)
    p.box(-.02,-.112,.26,.60,.024,.325,material('black'));p.face(-.02,-.128,.26,.42,.20,material('yellow'))
    p.box(-1.26,.04,.69,.055,.052,.72,material('iron'));p.box(-1.26,.015,.915,.47,.05,.335,material('cream'))
    p.face(-1.26,-.013,.915,.43,.30,material('map','notice'))
    p.commit('低いコンクリート囲いと掲示札')


def stumps():
    for i,(x,y,h,radius) in enumerate([(16.169,-1.745,.35,.163),(17.040,-1.993,.393,.167)],1):
        o=root('terminal_stump_'+str(i),'東標柱脇の丸太'+str(i),x,y,160,
               ['east_stop_face.png','round_stools.png','stops_e.png'],'両撮影点で独立した2本を確認。木口と底の画像座標を交差させ高さを推定。',other='腰掛けとしての利用は未確認。')
        p=Part(o);rng=random.Random(120+i);n=13
        theta=[(k+rng.uniform(-.1,.1))*math.tau/n for k in range(n)]
        rr=[radius*rng.uniform(.89,1.13) for k in range(n)];wood=material('5c5348');tip=[]
        levels=[]
        for z,factor in [(0,1.05),(h*.32,1.0),(h*.86,.96),(h,.94)]:
            levels.append([(r*factor*math.cos(t),r*factor*math.sin(t),z+(0 if z==0 else rng.uniform(-.008,.008))) for t,r in zip(theta,rr)])
        for j in range(n):
            k=(j+1)%n
            for a,b in zip(levels,levels[1:]):
                p.surface([a[j],a[k],b[k],b[j]],[(0,1,2,3)],material(rng.choice(['514842','554d44','6d6356','645b4f'])))
            x0,y0,_=levels[1][j]
            p.surface([(x0*1.015,y0*1.015,.018),(x0*1.038-.010*math.sin(theta[j]),y0*1.038+.010*math.cos(theta[j]),h*.50),(x0*1.005,y0*1.005,h*.91)],[(0,1,2)],wood)
        p.surface(levels[0],[tuple(reversed(range(n)))],wood)
        p.surface(levels[-1],[tuple(range(n))],material('766b5a'))
        p.commit('割れと樹皮の残る丸太'+str(i))


def east_boards():
    for key,label,x,y,angle,w,high,h,art in [
        ('terminal_east_community','東の掲示板（蓑毛）',10.04,.79,214,1.61,2.02,1.00,'community'),
        ('terminal_east_prohibition','東の横長の注意板',11.70,.05,214,1.50,1.88,.66,'prohibition')]:
        o=root(key,label,x,y,angle,['east_boards.png','east_stop_face.png','stops_e.png','../sv/p000_b.png'],
               '掲示板の脚と天端の交点を県道の2点から算出。掲示の薄い銀色の枠と、注意板の青い上段を正面写真で照合。',other=('読めた「蓑毛」「秦野名水」「フェスティバル」と色・位置を描き起こし。細字は省略。' if art=='community' else '赤い禁止図と青い帯を描き起こし。小さな本文は判読できず省略。'))
        p=Part(o);frame=material('gray')
        for xx in [-w/2+.036,w/2-.036]:p.box(xx,0,high/2,.066,.061,high,frame)
        p.box(0,0,high-h/2,w,.071,h,frame)
        if art=='community':
            p.box(0,0,high+.018,w+.17,.19,.036,material('iron'))
            p.face(0,-.039,high-h/2,w-.08,h-.057,material('cream',art))
        else:
            p.box(0,-.009,high-.091,w-.085,.060,.149,material('6f8998'))
            p.face(0,-.040,high-h*.605,w-.094,h*.69,material('cream',art))
        p.commit(label)


def cones():
    for i,(x,y,letter) in enumerate([(3.01,-8.85,False),(3.34,-7.21,False),(-.49,-7.13,False),(-10.04,.32,True)],1):
        o=root('terminal_cone_'+str(i),'案内札つきのコーン' if letter else 'バス側のコーン'+str(i),x,y,118,
               ['terminal_middle.png','entry.png','return_bus.png'],'複数点の底位置の方位交点。高さは標柱・停車中のバスとの比。',other='赤いコーンは設置位置が変わり得る。',hit=False)
        p=Part(o);p.box(0,0,.019,.37,.37,.038,material('dark'))
        p.rod((0,0,.04),(0,0,.65),.15,material('orange'),12,r2=.030)
        if letter:
            p.box(0,-.115,.426,.32,.082,.28,material('white'))
            p.face(0,-.158,.426,.307,.265,material('map','cone_notice'))
        p.commit('矢印の前のコーン' if letter else '赤いコーン')
    o=bpy.data.objects['terminal_cone_1']
    p=Part(o)
    # 1番と2番の間の黄黒バー。各柱から外れない位置に置く。
    points=[Vector((3.01,-8.85,.57)),Vector((3.34,-7.21,.57))]
    rot=o.rotation_euler.to_matrix().inverted()
    a,b=[rot@(v-o.location) for v in points]
    for i in range(10):p.rod(a.lerp(b,i/10),a.lerp(b,(i+1)/10),.027,material('yellow' if i%2==0 else 'dark'),6)
    p.commit('コーン間の黄黒の横棒')


def build():
    """親台本から呼ぶ。既存のシーン、選択、ゲームの配置データを変更しない。"""
    import sys
    if str(ROOT/'blender_scripts') not in sys.path:sys.path.insert(0,str(ROOT/'blender_scripts'))
    MATERIALS.clear();RECORDS.clear()
    toilet();lantern()
    bulletin('terminal_notice','化粧処脇の青い掲示板',-13.32,-3.56,.68,1.23,'notice')
    bulletin('terminal_route_map','化粧処脇の横長の案内図',-14.45,-3.19,1.39,1.20,'hiking_map')
    wall();telephone();stops();shop();bins();enclosure();east_boards();stumps();cones()
    bpy.context.view_layer.update()
    for key,info in RECORDS.items():
        o=bpy.data.objects[key];all_points=[]
        for c in o.children_recursive:
            if c.type=='MESH':
                all_points.extend([o.matrix_world.inverted() @ c.matrix_world @ v.co for v in c.data.vertices])
        mn=[min(v[i] for v in all_points) for i in range(3)];mx=[max(v[i] for v in all_points) for i in range(3)]
        info['dimensions_m']=[round(mx[i]-mn[i],3) for i in range(3)]
        info['height_m']=round(mx[2],3)
        info['placement_basis']='県道の複数撮影点の見通し・施設同士の位置関係による推定。'
    (WORK/'terminal_records.json').write_text(json.dumps(RECORDS,ensure_ascii=False,indent=2)+'\n')
    return [bpy.data.objects[k] for k in RECORDS]
