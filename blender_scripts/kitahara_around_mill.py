"""宮ヶ瀬北原の製材所。m単位で地表を0とし、addに各棟の配置を渡す。"""
from pathlib import Path
import math
import bpy
import numpy as np
from mathutils import Vector


REPLACES = {
    "mill_office": ["osm769669296"],
    "mill_stilt_shed": ["osm769669293"],
    "mill_long_workshop": ["osm769669292"],
}


# 各色は sRGB。使用画像は下の式で生成し、blendに内蔵する。
SURFACES = {
    "外壁": ("#b4a897", "panel"), "白壁": ("#d0d3cb", "fine"),
    "古壁": ("#b39e81", "plaster"), "赤屋根": ("#986857", "roof"),
    "錆板": ("#895641", "panel"), "縁": ("#62463c", None),
    "鉄骨": ("#655d54", None), "柱": ("#aa9d85", None), "金物": ("#9fa59e", None),
    "奥壁": ("#51463c", None), "板": ("#917653", "plaster"),
    "青ガラス": ("#475864", None), "暗いガラス": ("#3b4141", None),
    "窓枠": ("#8e9186", None), "白板": ("#d6d2c3", None),
    "裾": ("#77766f", "plaster"), "白小屋": ("#a8b2a3", "panel"),
}


def rgb_linear(v):
    return np.where(v < .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def material(key):
    name = "北原製材_" + key
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    hex_color, surface = SURFACES[key]
    color = np.array([int(hex_color[i:i+2], 16) / 255 for i in (1, 3, 5)])
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb_linear(color), 1)
    mat.use_nodes = True
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = .84
    if surface:
        n = 256
        yy, xx = np.indices((n, n))
        x, y = xx / n, yy / n
        panels = {"panel":4, "fine":24, "roof":10, "plaster":1}[surface]
        # UVの一周は幅3 m。外壁は750 mmのパネルか細い角波、屋根は300 mm刻み。
        t = x * panels % 1
        if surface == "plaster":
            relief = .018*np.cos(2*math.pi*(3*x+2*y))
        else:
            relief = -.105*np.exp(-((t-.08)/.055)**2) + .042*np.exp(-((t-.15)/.065)**2)
        rng = np.random.default_rng(2323 + sum(map(ord, key)))
        grain = rng.normal(0, .013, size=(n,n))
        variation = .017*np.sin(2*math.pi*(x+2*y)) + .015*np.cos(2*math.pi*(3*x-y))
        tint = (1 + relief + grain + variation)[:, :, None] * color
        pixels = np.ones((n,n,4), dtype=np.float32)
        im = bpy.data.images.new(name, width=n, height=n, alpha=False)
        # Blenderのbyte画像はsRGB値を配列に直接格納する。
        pixels[:,:,:3] = np.clip(tint, 0, 1)
        im.pixels.foreach_set(pixels.reshape(-1))
        im.update()
        art = Path(__file__).resolve().parents[1] / 'assets/landmarks/kitahara_around/textures'
        art.mkdir(parents=True, exist_ok=True)
        im.filepath_raw = str(art / (im.name + '.png'))
        im.file_format = 'PNG'
        im.save()
        im.pack()
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = im
        mat.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return mat


class Part:
    """柱・羽目板・看板などを棟の部品単位で一つのメッシュに集める。"""
    def __init__(self, name):
        self.name = name
        self.verts = []
        self.faces = []
        self.colors = []

    def solid(self, verts, faces, m):
        base = len(self.verts)
        self.verts.extend(verts)
        for poly in faces:
            self.faces.append(tuple(base + i for i in poly))
            self.colors.append(m)

    def box(self, x, y, z, sx, sy, sz, m):
        a,b,c = sx/2,sy/2,sz/2
        self.solid([(x+i*a,y+j*b,z+k*c) for k in (-1,1) for j in (-1,1) for i in (-1,1)],
                   [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)], m)

    def bar(self, a, b, width, depth, m):
        start, end = Vector(a), Vector(b)
        direction = (end-start).normalized()
        if abs(direction.z) > .96:
            side = Vector((1,0,0))
        else:
            side = direction.cross(Vector((0,0,1))).normalized()
        normal = direction.cross(side).normalized()
        verts = [p + side*(i*width/2) + normal*(j*depth/2)
                 for p in (start,end) for j in (-1,1) for i in (-1,1)]
        self.solid(verts,[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)],m)

    def gable(self, x, y, w, d, eave, rise, m, skin=False):
        # 内部がのぞける作業場でも、軒や妻の板には厚みを付ける。
        if skin:
            for sign in (-1,1):
                points = [(x,y-d/2,eave+rise),(x+sign*w/2,y-d/2,eave),
                          (x+sign*w/2,y+d/2,eave),(x,y+d/2,eave+rise)]
                if sign < 0:
                    points.reverse()
                vs=[(a,b,c-.11) for a,b,c in points]+points
                self.solid(vs,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
        else:
            vs=[v for py in (y-d/2,y+d/2) for v in
                [(x-w/2,py,eave),(x+w/2,py,eave),(x,py,eave+rise)]]
            self.solid(vs,[(0,1,2),(5,4,3),(0,3,4,1),(1,4,5,2),(2,5,3,0)],m)

    def finish(self):
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.verts,[],self.faces)
        mesh.update()
        palette = list(dict.fromkeys(self.colors))
        for key in palette:
            mesh.materials.append(material(key))
        uv = mesh.uv_layers.new(name="板金を3mで一巡")
        for poly,m in zip(mesh.polygons,self.colors):
            poly.material_index=palette.index(m)
            nx,ny,nz=map(abs,poly.normal)
            for i in poly.loop_indices:
                x,y,z=mesh.vertices[mesh.loops[i].vertex_index].co
                if nz > max(nx,ny):
                    a,b=y,x
                elif nx>ny:
                    a,b=y,z
                else:
                    a,b=x,z
                uv.data[i].uv=(a/3,b/3)
        obj=bpy.data.objects.new(self.name,mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def opening(p, axis, plane, center, z, width, height, panes=2, door=False):
    """斜めからも枠とガラスの奥行きが読める表具。"""
    def put(d,u,v,w,h,thick,m):
        if axis=="y":
            p.box(u,d,v,w,thick,h,m)
        else:
            p.box(d,u,v,thick,w,h,m)
    put(plane,center,z,width+.095,height+.1,.085,"窓枠")
    out=.052 if plane>0 else -.052
    put(plane+out,center,z,width,height,.032,"暗いガラス" if door else "青ガラス")
    for i in range(1,panes):
        put(plane+out*1.5,center-width/2+width*i/panes,z,.045,height,.035,"窓枠")
    if door:
        put(plane+out*1.4,center,z-height*.32,width,height*.34,.04,"窓枠")
    put(plane+out*1.4,center,z-height*.50,width+.15,.052,.13,"金物")


def office(add):
    p=Part("製材事務所_段差と張り出し")
    p.box(0,0,.12,4.55,6.5,.24,"裾")
    p.box(0,0,1.55,4.36,6.3,2.86,"外壁")
    p.box(0,0,4.20,4.63,6.53,2.58,"外壁")
    p.box(0,0,5.98,5.12,7.09,1.12,"錆板")
    p.box(0,0,6.57,5.17,7.14,.09,"縁")
    p.box(0,0,5.45,5.18,7.12,.095,"縁")
    p.box(0,-3.19,2.94,4.42,.08,.084,"金物")
    p.box(0,0,.27,4.42,6.37,.16,"裾")
    for y in (-2.98,3.02):
        p.box(-2.35,y,3.45,.081,.08,5.87,"金物")
    q=Part("製材事務所_建具と無地看板")
    opening(q,"y",-3.28,.63,4.96,1.68,.87)
    opening(q,"x",-2.33,1.05,4.78,2.6,.86)
    opening(q,"y",-3.18,-.38,1.13,.78,2.03,1,True)
    q.box(.58,-3.37,4.0,1.98,.095,.90,"白板")
    for y in (-2.48,-.91,.66,2.23):
        q.box(-2.59,y,5.97,.075,1.37,.91,"白板")
    # 写真の右下にある張出し窓・低い庇。
    q.box(1.32,-3.71,1.46,2.15,1.16,1.53,"外壁")
    opening(q,"y",-4.31,1.32,1.67,1.94,.77)
    q.box(1.32,-3.88,2.52,2.76,1.62,.34,"錆板")
    add("mill_office","茶白の二階工場",35.51843525,139.23128915,38.3,
        [p.finish(),q.finish()],True,["k24_R","k26_b","k27_b","entrance","previous"],
        "osm769669296。航空写真・既存輪郭と、2025年7月と2024年4月の正面を照合。文字は無地。")
    p=Part("製材事務所_北の小室")
    p.box(0,0,1.21,3.85,3.30,2.42,"白小屋")
    p.box(0,0,2.45,4.02,3.51,.15,"鉄骨")
    opening(p,"x",-1.96,.08,1.42,2.04,1.01)
    opening(p,"y",1.67,.02,1.37,1.91,1.05)
    opening(p,"y",-1.67,.1,1.40,2.31,1.07)
    add("mill_office_annex","自販機奥の低い小室",35.51847774,139.23126724,38.3,
        [p.finish()],True,["k24_R","k26_b"],"二方向の窓の中央から推定。外側に見える面のみ作り込んだ。")


def elevated(add):
    p=Part("高床の白い小屋_鋼柱と白い上屋")
    x,y=.04,.02
    width,length=7.03,10.54
    floor,eave,rise=4.3,8.75,1.15
    p.box(x,y,floor-.14,width,length,.27,"鉄骨")
    p.box(x,y,(eave+floor)/2,width,length,eave-floor,"白壁")
    p.gable(x,y,width,length,eave,rise,"白壁")
    p.gable(x,y,width+.61,length+.66,eave+.03,rise+.09,"赤屋根",True)
    for side in (-1,1):
        for bay in (-1,0,1):
            xx=x+side*(width/2-.10); yy=y+bay*(length/2-.11)
            p.box(xx,yy,.1,.31,.32,.20,"裾")
            p.box(xx,yy,(floor+.18)/2,.17,.2,floor-.18,"柱")
            p.bar((xx,yy,floor-.91),(xx-side*.78,yy,floor-.23),.095,.10,"鉄骨")
        p.box(x+side*(width/2-.1),y,floor-.33,.17,length,.36,"鉄骨")
    for j in range(8):
        xx=x-width/2+.12+j*.18
        p.bar((xx,y-length/2+.06,.12),(xx-.09,y-length/2+.76,2.36+j*.17),.17,.30,"板")
    # 奥の板は側面だけを覆う。桁下の開口から奥の林がのぞく。
    p.box(x-width/2+.06,y+.55,1.87,.12,6.9,3.73,"奥壁")
    p.box(x,y+length/2-.08,1.42,width-1,.13,2.83,"奥壁")
    for j in range(6):
        p.bar((x-width/2+.35+j*.21,y-3.02,.1),(x-width/2+.17+j*.11,y-2.65,2.0+j*.16),.14,.25,"板")
    q=Part("高床の白い小屋_縦窓と外階段")
    plane=y-length/2-.035
    opening(q,"y",plane,-.47,6.73,.49,2.94,1)
    for z in (5.72,6.46,7.20,7.95):
        q.box(-.47,plane-.083,z,.50,.055,.05,"窓枠")
    opening(q,"x",x+width/2+.03,2.17,6.79,1.52,.94)
    q.box(x+width/2-.14,plane-.024,4.56,.10,.09,8.76,"金物")
    # 写真の外階段は室床より高い入口の踊り場まで登る。
    stair_x=x+width/2+.52; landing_z=5.96; start_y=-5.49
    n=29; run=.22; end_y=start_y+n*run
    q.box(stair_x,end_y+.53,landing_z-.075,1.07,1.15,.15,"鉄骨")
    opening(q,"x",x+width/2+.01,end_y+.43,landing_z+1,.81,1.95,1,True)
    for step in range(n):
        q.box(stair_x,start_y+(step+.5)*run,(step+1)*landing_z/n-.035,
              1.00,run+.025,.07,"金物")
    for side in (-.53,.53):
        xx=stair_x+side
        q.bar((xx,start_y,.10),(xx,end_y,landing_z-.03),.085,.17,"鉄骨")
        q.bar((xx,start_y,.97),(xx,end_y,landing_z+.94),.056,.056,"鉄骨")
        for t in (0,.25,.5,.75,1):
            q.box(xx,start_y+t*n*run,t*landing_z+.47,.053,.053,.94,"鉄骨")
    for t in (0,1):
        q.box(stair_x+.52,end_y+t*1.10,landing_z+.47,.056,.056,.94,"鉄骨")
    q.box(stair_x+.52,end_y+.55,landing_z+.94,.057,1.10,.056,"鉄骨")
    add("mill_stilt_shed","高床の白い小屋と外階段",35.51825980,139.23135295,134.3,
        [p.finish(),q.finish()],True,["k23_R","k24_R","k27_b","entrance","previous"],
        "osm769669293。柱の間を通して奥が見える。南側面の鉄階段、手すり・細長い窓。")
    # k23_R の淡い小屋、k24_Rで階段の後ろに見える。
    p=Part("高床脇の平屋物置")
    p.box(0,0,1.22,3.16,4.36,2.44,"白小屋")
    p.gable(0,0,3.16,4.36,2.44,.35,"白小屋")
    p.gable(0,0,3.44,4.58,2.48,.37,"赤屋根",True)
    add("mill_stair_annex","外階段の奥の物置",35.5182003,139.2313426,134.3,
        [p.finish()],True,["k23_R","k24_R","k24_b"],"外階段の奥で草地を背にする小屋。屋根奥行きは推定。")


def workshop(add):
    p=Part("赤い屋根の製材場_長い平屋と切妻")
    # 南の開放加工場とその北の背の高い棟。既存の一つの輪郭内に屋根違いがある。
    for mid,w,d,h,rise in [(-9.65,9.30,12.70,4.95,.78),(3.61,9.63,13.80,5.26,1.71)]:
        x=-1.97
        p.box(x+w/2-.10,mid,h/2,.20,d,h,"古壁")
        p.box(x,mid+d/2-.10,h/2,w-.36,.21,h,"古壁")
        p.gable(x,mid,w,d,h,rise,"古壁")
        p.gable(x,mid,w+.74,d+.68,h+.02,rise+.10,"赤屋根",True)
        for yy in (mid-d/2,mid,mid+d/2):
            p.box(x-w/2+.10,yy,h/2,.19,.20,h,"鉄骨")
        p.box(x-w/2+.08,mid,h-.26,.17,d,.47,"古壁")
        p.box(x+w/2-1.13,mid,1.47,.11,d-1.2,2.9,"奥壁")
    q=Part("製材場_開いた作業口と高窓")
    for yc,d,eave in [(-13.50,3.35,4.95),(-9.70,3.00,4.95),(-5.9,2.10,4.95),(1.33,3.70,5.26),(6.40,4.68,5.26)]:
        xx=-6.63 if yc<0 else -6.78
        q.box(xx,yc,eave-.82,.16,d,1.64,"古壁")
        q.box(xx,yc,1.32,.18,d-.21,2.64,"古壁")
        opening(q,"x",xx-.10,yc,eave-.75,min(2.28,d-.35),.66)
        if yc<0:
            opening(q,"x",xx-.1,yc,1.92,min(1.94,d-.55),1.03)
    # 加工場妻側の短い庇と奥の機械の板。屋内の通路は空ける。
    q.box(-.96,-15.94,2.5,6.3,.16,.79,"古壁")
    for yy in (-11.2,-7.8,3.5):
        q.box(-.3,yy,.42,3.3,.42,.82,"板")
    # 東側の段違いの張り出し。
    q.box(4.15,-6.60,1.77,2.9,6.43,3.54,"古壁")
    q.gable(4.15,-6.60,3.23,6.69,3.56,.42,"赤屋根",True)
    add("mill_long_workshop","赤茶の屋根の製材場",35.51840571,139.23151377,32.7,
        [p.finish(),q.finish()],True,["k24_R","k26_R","k27_b","entrance","previous"],
        "osm769669292。南と中央の段違いの屋根・加工口・高窓・東の張り出し。製材場の内部は見える範囲だけ。")


def collector(add):
    p=Part("製材場の奥_集じん塔と管")
    w,d=4.92,5.18
    for x in (-2.24,2.24):
        for y in (-2.35,2.35):
            p.box(x,y,1.61,.19,.20,3.22,"鉄骨")
            p.bar((x,y,.24),(-x,y,3.09),.10,.12,"縁")
    p.box(0,0,5.75,w,d,5.1,"白壁")
    p.gable(0,0,w,d,8.30,1.0,"白壁")
    p.gable(0,0,w+.54,d+.56,8.36,1.04,"赤屋根",True)
    p.box(-1.12,-d/2-.04,7.88,.33,.10,.49,"暗いガラス")
    p.box(-2.97,-.63,5.43,.99,1.76,.16,"鉄骨")
    p.box(-3.41,-.63,6.16,.045,1.76,.055,"鉄骨")
    for y in (-1.49,.23):
        p.box(-3.41,y,5.8,.055,.055,.78,"鉄骨")
        p.box(-2.97,y,6.16,.94,.045,.055,"鉄骨")
    for a,b,r in [((.36,0,9.18),(.36,0,10.54),.29),
                  ((.36,0,10.53),(2.40,0,10.53),.18),
                  ((2.40,0,10.53),(7.2,0,6.67),.18)]:
        p.bar(a,b,r,r,"鉄骨")
    p.box(.36,0,10.60,.56,.50,.09,"金物")
    # k26_Rの棟端の仰角に合わせ、脚の長さを増やす。
    p.verts = [(a,b,c + min(1.0,c/3.20)) for a,b,c in p.verts]
    add("mill_dust_tower","奥の集じん塔",35.51848619,139.23161452,134.3,
        [p.finish()],True,["k24_R","k26_R","k27_b"],"3視点で照合した集じん機。中央棟の奥に独立した柱、屋根上の管と踊り場。")


def build(add):
    office(add)
    elevated(add)
    workshop(add)
    collector(add)
