"""蓑毛の宅地・道際の外構。表示用の擁壁と、実際に配置する塀・柵・木を個別に返す。"""
import bisect
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None
from kominoge_around_roadside import Piece, card

ROOT = HERE.parent
ART = ROOT / 'assets/landmarks/minoge_around/textures'
AROUND = ROOT / 'export/compare/minoge_bus/around'
REF = AROUND.parent / 'work/jobs_all.json'
TAU = math.tau
CROWN = [(0,.25),(.18,.78),(.42,1),(.70,.88),(.92,.48),(1,.12)]

# 各横写真の位置を通る折れ線。sは撮影名の距離目盛、dは撮影位置から上り右へのm。
# 各節点は(s, d, z)。擁壁ではzが道路面からの天端。切れ目は車庫・通路。
WALLS = [
 ('east_low','手前東・緑金網下の谷積み','dark_stone',[(-149.60,3.10,2.49),(-143,3.0,3.15),(-135,2.9,3.55)] ,'m150_right・m150_f'),
 ('east_drive_return','砂利の上り口へ折れる東の谷積み','dark_stone',[(-158.99,8.0,2.61),(-156.85,7.2,3.47),(-152.76,5.1,3.04),(-149.60,3.10,2.49)],'south_east_home・garden_drive_near・garden_drive_far'),
 ('east_high','手前東・高い谷積み','dark_stone',[(-135,2.9,3.55),(-124,2.85,3.45),(-114.82,3.0,3.68),(-110,3.15,2.23),(-102.22,3.27,.31)],'m110_right・m110_b・m150_f'),
 ('east_old','茶板の物置前・苔の石積み','dark_stone',[(-99,3.55,.36),(-95,3.15,1.43),(-84.59,3.14,1.97),(-80,3.14,1.56),(-73.20,3.34,1.08),(-68.86,3.66,3.03),(-62,3.80,1.48),(-60.68,3.83,1.13)],'m080_right・m080_b・m050_b'),
 ('east_lip','坂の折れ目・草に覆われる石積み','dark_stone',[(-53.4,3.35,.64),(-50,3.1,1.73),(-42,3.08,2.02),(-35,3.55,1.32),(-29.5,4.05,.46)],'m050_right・m025_b'),
 ('west_low','手前西・砂利際の低い石積み','warm_stone',[(-151,-4.8,.52),(-148,-4.9,.27)],'m150_left・m150_b'),
 ('west_hedge','西の刈り込み下の自然石','rubble',[(-94,-5.50,.25),(-88,-5.35,.46),(-82.5,-5.35,.51)],'m080_left・m110_f'),
 ('west_red','赤屋根側の低い庭石','warm_stone',[(-77.2,-5.4,.28),(-68,-5.2,.67),(-59,-5.05,.89),(-56,-5.2,.62)],'m080_f・m050_b'),
 ('west_gatefoot','門柱と古い塀の基部','warm_stone',[(-44,-5.10,1.54),(-38,-5.15,1.24),(-30.7,-5.05,.48),(-26.1,-5.06,.25)],'m050_left・m050_f・m025_left'),
 ('stream_bank','橋を出た右の自然石','rubble',[(42,3.4,.96),(49,3.38,.72),(53.5,3.7,.31)],'p050_right・p050_b'),
 ('parking_low','駐車場の砂利手前の乱積み','rubble',[(105.8,4.1,.93),(110.67,4.06,.83),(115.37,4.17,.72)],'p110_right・p110_f'),
 ('parking_rear','駐車場奥の谷積み','warm_stone',[(111.97,15,3.15),(120.0,12.4,3.19),(126.77,8.1,2.16)],'p110_right・p110_f・p150_b'),
]
# 種類、形の根元の経路、柵の高さ。擁壁の法面勾配による天端側のセットバックを反映。
FENCES = [
 ('east_mesh','手前東・緑のひし形金網','green_mesh',[(-149.60,3.56,2.49),(-143,3.64,3.15),(-135,3.57,3.55)],.78,'m150_right・m150_f'),
 ('east_return_mesh','砂利入口の斜面の上の緑の金網','green_mesh',[(-156.85,7.45,3.47),(-152.76,5.45,3.04),(-149.60,3.56,2.49)],.69,'south_east_home・garden_drive_near'),
 ('east_white_a','東の白い縦格子・下の坂','white',[(-114.82,3.69,3.68),(-110,3.57,2.23),(-102.22,3.36,.31)],1.04,'m110_right・m110_b・m110_f'),
 ('east_black','物置前の黒い鉄柵','black',[(-84.59,3.54,1.97),(-80,3.46,1.56),(-73.20,3.58,1.08)],.79,'m080_right・m080_f・m080_b'),
 ('east_white_b','東の白い縦格子・上の坂','white',[(-68.86,4.25,3.03),(-62,4.11,1.48),(-60.68,4.09,1.13)],1.05,'m080_f・m050_b'),
 ('west_white_a','西の白い縦格子・下側','white',[(-135.55,-5.07,.14),(-133.15,-5.03,.12),(-126.82,-5.04,.12)],1.06,'m150_f・m110_b'),
 ('west_white_b','西の白い縦格子・平屋の前','white',[(-121.44,-5.05,.14),(-110,-5.12,.12),(-100.76,-5.25,.12)],1.06,'m110_left・m110_f・m110_b'),
 ('west_house_gate','西の低い門柱と伸縮門扉','accordion',[(-52.99,-5.3,.10),(-51.8,-5.3,.12),(-50.4,-5.3,.12)],.97,'m050_left・m050_b'),
 ('west_drive_side','門扉の下手の縦桟','black',[(-56.7,-5.33,.32),(-53.0,-5.30,.37)],.65,'m050_left・m050_b'),
 ('west_gate_panel','二階家の玄関の門扉','gate',[(-25.78,-5.45,.05),(-24.12,-5.45,.06)],1.15,'m025_left・m025_b'),
 ('bridge_yard','橋の脇の住宅の庭先の白い柵','white',[(27.8,-7.7,.15),(27.2,-13.8,.26),(26.4,-19.2,.22)],.80,'p025_left・p025_f'),
 ('west_stream_mesh','大木の前の薄緑の金網','mint_mesh',[(69.94,-6.25,.13),(79,-6.30,.16),(89.58,-6.2,.15)],.76,'p080_left・p080_b・p080_f'),
 ('west_curve_mesh','奥のカーブの木の前の金網','mint_mesh',[(136,-5.2,.14),(145,-5.20,.18),(151,-5.50,.12)],.78,'p150_left・p150_f・p150_b'),
 ('parking_pipe','駐車場手前の低い管柵','pipe',[(105.8,4.30,.93),(110.67,4.24,.83),(115.37,4.35,.72)],.67,'p110_right・p110_f'),
]
BLOCKS = [
 ('east_entry_l','東の枝道・平屋の門左袖の折れ',[(-17.46,9.69,.92),(-18.98,9.29,1.06),(-19.07,11.58,1.49)],.89,'fit18_0・fit18_2・fit18_8・h18_entrance'),
 ('east_entry_r','東の枝道・平屋の門右袖',[(-22.35,9.33,1.23),(-22.84,9.36,1.31),(-23.69,9.59,1.67)],.89,'fit18_0・fit18_2・h18_entrance'),
 ('east_garden_edge','東の枝道の植え込みの丸石',[(-30.77,28.53,4.00),(-29.91,30.19,4.04),(-28.88,31.39,4.11)],.50,'east_h18・east_h19・fit18_7'),
 ('west_gravel','手前西・砂利の奥の化粧塀',[(-147,-12.8,.05),(-145.4,-5.1,.05)],.92,'m150_left・m150_f'),
 ('west_drive_lower','伸縮門扉下手の低い根石',[(-56.7,-5.33,.02),(-53.0,-5.3,.02)],.32,'m050_left・m050_b'),
 ('west_drive_upper','門扉上手の低いブロック塀',[(-50.4,-5.3,.04),(-46.1,-5.31,.06)],.57,'m050_left・m050_f'),
 ('west_plaster','二階家前・郵便口のある塀',[(-44,-5.48,1.55),(-38,-5.48,1.24),(-30.7,-5.25,.48),(-26.05,-5.18,.25)],1.12,'m050_left・m025_left・m025_b'),
 ('west_pier_lower','車庫門・下手の濃い門柱と袖',[(-126.59,-5.68,.09),(-126.35,-6.90,.09),(-126.77,-7.32,.09)],1.37,'h39・south_yard・garden_south・m110_b'),
 ('west_pier_upper','車庫門・上手の濃い門柱',[(-121.05,-5.58,.10),(-121.09,-6.36,.10)],1.36,'h39・south_yard・garden_south・m110_b'),
 ('west_return','二階家前・門の袖と折れ',[(-24.05,-5.18,.12),(-23,-5.23,.12),(-22.7,-7.1,.12)],1.12,'m025_left・m025_b'),
 ('fork_block','枝道入口右側の生け垣下の塀',[(-3,3.3,.0),(1.5,3.2,.0),(2.3,5.5,.02)],.48,'p000_right・p000_b'),
 ('parking_block','駐車場の奥の透かし格子の敷地塀',[(114.3,14.75,3.16),(117,13.96,3.17),(120.0,13.0,3.19)],.89,'p110_right・p110_f'),
]
# 生け垣は開口を別の列で表す。草の一面を作る担当と重ねない。
HEDGES = [
 ('west_shed','平屋前の平らに刈った高い生け垣',[(-119.63,-6.31,-.30),(-112.21,-6.30,-.29)],2.32,1.40,'m110_left・m110_b'),
 ('west_garden1','庭の入口下側の刈り込み',[(-94,-5.85,.31),(-82.7,-5.88,.50)],.68,1.26,'m080_left・m110_f'),
 ('west_garden2','赤い屋根前の刈り込み',[(-77,-5.94,.25),(-69,-5.8,.65),(-57.1,-5.86,.69)],.92,1.46,'m080_left・m080_f・m050_b'),
 ('west_gate','門を覆う長い生け垣と伸びた梢',[(-32.67,-6.48,.31),(-28,-6.55,.27),(-24.1,-6.65,.23),(-21.87,-6.56,.18),(-18.53,-6.3,.15)],4.38,1.80,'m025_left・m025_b'),
 ('fork_island','枝道の二股の手前から奥へ高くなる灌木',[(-26.93,5.8,.25),(-28.1,7.8,.37),(-30.71,10.4,.55)],2.97,1.93,'m025_right・m025_b'),
 ('east_entry_hedge','東の平屋の門から右奥へ続く刈り込み',[(-22.64,10.14,1.57),(-23.61,12.77,2.25),(-23.66,15.39,2.46)],2.26,1.78,'h18_entrance・fit18_0・fit18_2・h18_door'),
 ('east_lane_hedge','東の枝道の桜の後ろの刈り込み',[(-30.27,28.10,4.41),(-28.63,31.11,4.34),(-26.19,31.44,4.13)],1.88,1.28,'east_h18・fit18_4・fit18_7・fit18_5'),
 ('fork_privet','枝道入口の高い生け垣',[(-3.5,4.9,.13),(1.6,4.51,.25),(3.1,6,.15)],2.41,2.13,'p000_right・p000_b'),
 ('bridge_box','橋の先の二階家の低い生け垣',[(33.7,-5.67,.0),(42.7,-5.65,.0)],1.20,.94,'p025_f・p050_left・p050_b'),
 ('red_front','南の赤屋根の宅地前の生け垣',[(-167.4,-9.0,-.05),(-162.95,-9.0,.07)],1.74,1.19,'south_red_front・south_red_rear・south_red_twin'),
 ('fruit_patch','手前西の畑際の小さな株',[(-150,-9.15,.23),(-147.9,-9.8,.20)],.52,.83,'m150_left・m150_b'),
 ('stone_topiary','木立入口の丸い刈り込み',[(70.2,4.55,.08),(77.8,4.93,.19)],.81,1.24,'p080_right・p080_b'),
]
# 個体または一体として見える株単位。樹種名は葉形と樹冠からの推定。
TREES = [
 ('front_pine','手前の庭の段に刈った松状の木',-143,-12,.08,4.4,3.8,'pine','m150_left・m150_f'),
 ('front_fruit','南の赤屋根前の高い広葉樹',-156.96,-8.55,.48,4.23,3.55,'round','south_red_front・south_red_rear・m150_left'),
 ('red_fruit','南の赤屋根前の小さい広葉樹',-159.85,-7.49,.38,3.03,2.56,'maple','south_red_front・south_red_rear'),
 ('round_high','西庭の太い幹の丸い大木',-85.12,-7.59,.60,8.7,7.47,'round','m080_left・m110_f・m080_b'),
 ('round_center','西庭の奥の丸い刈込木',-77.41,-10.7,.48,5.34,4.07,'round','m080_left・m050_b'),
 ('round_upper','赤屋根の前の傘形の庭木',-74.99,-7.4,.65,5.0,3.58,'round','m080_left・m080_f'),
 ('red_yard','赤い屋根裏の背の高い庭木',-62,-12.5,.51,5.65,4.38,'broad','m080_f・m050_b'),
 ('old_shed','東の物置の脇の広葉樹',-85.24,5.9,1.78,8.1,5.9,'broad','m080_right・m080_b・m080_f'),
 ('old_shed_north','東の黒柵の端の木',-77.04,5.7,1.49,8.7,6.47,'broad','m080_right・m080_f'),
 ('gable_yard','西門の枝が張り出す庭木',-22.73,-6.9,.22,4.25,4.65,'broad','m025_left・m025_b'),
 ('fork_yard','枝道の二股の奥の細長い針葉樹',-30.45,11.0,.61,8.08,3.85,'conifer','m025_right・m025_b・east_h18'),
 ('shop_tree','板張りの店先で屋根より高く伸びた木',-14.62,-11.45,-.35,7.92,4.86,'maple','h20_bus・facilities/sv/return_bus・facilities/sv/bus_nose'),
 ('shop_drive_tree','店脇の通路際・バスの前端の上の木',-7.50,-22.19,-.55,5.91,6.12,'broad','h20_bus・facilities/sv/return_bus・facilities/sv/bus_nose'),
 ('east_lane_cherry','東の枝道の桜状の太い木・夏葉',-29.51,28.64,4.68,7.40,7.03,'cherry','fit18_4・fit18_7・east_h18'),
 ('east_lane_lawn','東の枝道の芝で低く枝分かれする木',-27.04,33.64,4.90,5.29,5.22,'lawn','east_yard・fit18_7・fit18_4'),
 ('east_entry_sprout','東の平屋の刈り込みから伸びた若木',-24.11,12.91,2.20,3.68,2.27,'maple','h18_entrance・fit18_0・fit18_2'),
 ('fork_pine','枝道入口・高い生け垣から出る常緑樹',-.1,5.7,.33,6.14,4.3,'pine','p000_right・p000_b'),
 ('bridge_tree','橋際の川岸を覆う広葉樹',29.5,5.7,-.72,6.45,5.3,'broad','p025_right・p025_f・p050_b'),
 ('parking_pine','橋上の駐車場奥の庭木',52.2,-12.6,-.65,6.6,4.9,'pine','p050_left・p080_b'),
 ('shrine_palm','カーブミラー奥の扇形のヤシ',57.1,4.9,.28,5.4,4.0,'palm','p050_f・p080_b'),
 ('cedar_rise','ミラー後方の濃い針葉樹',62.2,7.1,.91,11.8,5.3,'conifer','p080_b・p050_right・p050_f'),
 ('west_canopy','金網の後ろの枝を広げた大木',71.98,-7.3,.03,12.0,9.8,'broad','p080_left・p080_b・p050_f'),
 ('small_palm','金網越しの低い扇葉の庭木',76.35,-8.0,-.22,4.45,3.23,'palm','p080_left・p080_b'),
 ('west_cedar','金網の後ろの直立する針葉樹',79.15,-8.5,-.40,14.9,5.2,'conifer','p080_left・p110_b・p050_f'),
 ('west_canopy2','金網の北端の太い木',85.62,-7.33,.13,10.3,7.8,'broad','p080_left・p080_f'),
 ('stone_maple','石の脇の枝分かれした庭木',81.35,4.86,.08,4.05,3.51,'maple','p080_right・p080_b'),
 ('stone_cloud','段に丸く刈られた庭木',77.81,6.24,.18,3.55,2.44,'pine','p080_right・p080_b'),
 ('curve_fork','カーブ左の太い二股の木',143.89,-7.6,.05,13.1,9.3,'broad','p150_left・p150_b'),
 ('curve_wood','カーブ右の砂利際の若木',148.6,5.0,.25,4.9,3.58,'maple','p150_right・p150_f'),
]

def mat(name, color, pic=None, normal=None, alpha=False):
    ident = 'M03庭_' + name
    m = bpy.data.materials.get(ident)
    if m: return m
    m = bpy.data.materials.new(ident)
    m.diffuse_color = (*color,1)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value = (*color,1)
    bs.inputs['Roughness'].default_value = .90
    if pic:
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.load(str(ART / f'm03_{pic}.png'),check_existing=True)
        links.new(tex.outputs['Color'], bs.inputs['Base Color'])
        if alpha:
            cut = nodes.new('ShaderNodeMath')
            cut.operation='GREATER_THAN'
            cut.inputs[1].default_value=.36 if 'mesh' not in pic else .08
            links.new(tex.outputs['Alpha'],cut.inputs[0])
            links.new(cut.outputs[0],bs.inputs['Alpha'])
    if normal:
        nt=nodes.new('ShaderNodeTexImage')
        nt.image=bpy.data.images.load(str(ART / f'm03_{normal}_normal.png'),check_existing=True)
        nt.image.colorspace_settings.name='Non-Color'
        nm=nodes.new('ShaderNodeNormalMap')
        nm.inputs['Strength'].default_value=.60
        links.new(nt.outputs['Color'], nm.inputs['Color'])
        links.new(nm.outputs['Normal'], bs.inputs['Normal'])
    return m


class Site:
    def __init__(self, xy, ground_z):
        self.xy=xy
        self.ground_z=ground_z
        self.points=[]
        for v in json.loads(REF.read_text()):
            if v['name'].endswith('_f'):
                k=v['name'].split('_')[1]
                self.points.append((int(k[1:])*(-1 if k[0]=='m' else 1),v['lat'],v['lon'],v['yaw']))
        self.points.sort()

    def ll(self,s,d):
        i=max(0,min(len(self.points)-2,bisect.bisect_right([a[0] for a in self.points],s)-1))
        a,b=self.points[i:i+2]
        t=(s-a[0])/(b[0]-a[0])
        yaw=math.radians(a[3]+t*((b[3]-a[3]+180)%360-180))
        lat=a[1]+t*(b[1]-a[1])-d*math.sin(yaw)/110946
        lon=a[2]+t*(b[2]-a[2])+d*math.cos(yaw)/90830
        return lat,lon

    def frame(self,s,d,z):
        lat,lon=self.ll(s,d)
        return Vector((*self.xy(lat,lon),self.ground_z(lat,lon)+z))


def stone(p,pts,material_name,west):
    m=mat(material_name,(.20,.19,.17),material_name,material_name)
    run=0.0
    repeat=3.67 if material_name != 'rubble' else 3.14
    for (base,cap),(end,top) in zip(pts,pts[1:]):
        next_run=run+(end-base).to_2d().length
        face=[base,end,top,cap]
        uv=[(run/repeat,0),(next_run/repeat,0),(next_run/repeat,(top.z-end.z)/repeat),(run/repeat,(cap.z-base.z)/repeat)]
        if not west: face.reverse();uv.reverse()
        p.face(face,m,uv)
        run=next_run


def block(p,pts,h,thickness=.15,surface=None):
    m=surface or mat('古いコンクリートブロック',(.30,.29,.26),'garden_block','garden_block')
    run=0
    for a,b in zip(pts,pts[1:]):
        tangent=(b-a).to_2d().normalized()
        side=Vector((tangent.y,-tangent.x,0))*(thickness/2)
        dz=Vector((0,0,h))
        span=(b-a).to_2d().length
        points=[a-side,b-side,b+side,a+side,a-side+dz,b-side+dz,b+side+dz,a+side+dz]
        faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        uv=[[(run/1.6,0),((run+span)/1.6,0),((run+span)/1.6,h/1.6),(run/1.6,h/1.6)] for _ in faces]
        p.part(points,faces,m,uv)
        run+=span


def rail(p,pts,h,kind):
    tint={'white':(.79,.82,.80),'black':(.055,.059,.053),'green_mesh':(.12,.24,.13),
          'mint_mesh':(.50,.60,.53),'accordion':(.16,.13,.1),'gate':(.16,.19,.15),'pipe':(.43,.48,.46)}[kind]
    metal=mat('柵_'+kind,tint)
    rise=Vector((0,0,1))
    mesh=kind.endswith('mesh')
    net=mat('金網_'+kind,tint,kind,alpha=True) if mesh else None
    post_spacing=2.05 if kind in ('white','black') else 2.5
    for section,(a,b) in enumerate(zip(pts,pts[1:])):
        length=(b-a).to_2d().length
        count=max(1,round(length/post_spacing))
        for k in range(count+1):
            if k==0 and section:continue
            loc=a.lerp(b,k/count)
            p.rod(loc,loc+rise*h,.033,.033,metal,4 if kind!='pipe' else 6)
        if mesh:
            p.face([a+rise*.09,b+rise*.09,b+rise*(h-.04),a+rise*(h-.04)],net,
                   [(0,0),(length/.11,0),(length/.11,(h-.13)/.11),(0,(h-.13)/.11)])
        if kind in ('accordion','gate'):
            step=.18 if kind=='gate' else .33
        else:
            step=.145 if kind=='white' else .17
        for z in ((h-.03,) if kind=='pipe' else (.10,h-.03)):
            p.rod(a+rise*z,b+rise*z,.025,.025,metal,6 if kind=='pipe' else 4)
        if mesh or kind=='pipe': continue
        steps=max(1,round(length/step))
        for i in range(steps):
            lo=a.lerp(b,(i+.5)/steps)
            if kind=='accordion':
                hi=a.lerp(b,(i+1)/steps)
                left=a.lerp(b,i/steps)
                for start,end in ((left,hi),(hi,left)):
                    p.rod(start+rise*.14,end+rise*(h-.10),.011,.011,metal,4)
            else:
                # The rail masks both ends of the pickets.
                rail_member(p,lo+rise*.10,lo+rise*(h-.03),.012 if kind=='white' else .009,metal)

def rail_member(p,a,b,half,metal):
    corners=[(-half,-half*.72),(half,-half*.72),(0,half)]
    pts=[v+Vector((x,y,0)) for v in (a,b) for x,y in corners]
    p.part(pts,[(i,(i+1)%3,3+(i+1)%3,3+i) for i in range(3)],metal)

def shrub(p,pts,height,width,rng):
    leaf=mat('刈り込み',(.14,.21,.055),'clip')
    limb=mat('小枝葉',(.14,.22,.07),'broadleaf',alpha=True)
    wood=mat('細い幹',(.13,.096,.06))
    for a,b in zip(pts,pts[1:]):
        length=(b-a).to_2d().length
        count=max(1,math.ceil(length/1.85))
        az=math.atan2(b.y-a.y,b.x-a.x)
        for j in range(count):
            mid=a.lerp(b,(j+.5)/count)
            z=height*rng.uniform(.92,1.05)
            spread=length/count*.67
            thick=width*rng.uniform(.44,.54)
            p.rod(mid,mid+Vector((.04,0,z*.65)),.04,.018,wood,5)
            start=len(p.v)
            p.shell((0,0,z*.17),(spread,thick,z*.82),[(0,.55),(.44,1),(.90,.8),(1,.42)],leaf,rng,6,.105)
            for k in range(start,len(p.v)):
                x,y,h=p.v[k]
                p.v[k]=mid+Vector((x*math.cos(az)-y*math.sin(az),x*math.sin(az)+y*math.cos(az),h))
            for k in range(7):
                angle=rng.uniform(0,TAU)
                side=spread*math.cos(angle)
                across=thick*math.sin(angle)
                xyz=(mid.x+math.cos(az)*side-math.sin(az)*across,mid.y+math.sin(az)*side+math.cos(az)*across,mid.z+z*rng.uniform(.23,.77))
                card(p,xyz,rng.uniform(.47,.74),rng.uniform(.23,.40),az+angle+.8,limb,dy=.1)


def palm(p,h,w,rng):
    """シュロ状の1軸。葉柄と、放射する裂片・古い垂れ葉の形。"""
    bark=mat('シュロの幹',(.14,.096,.044))
    frond=mat('ヤシの葉表',(.11,.244,.09)); hilite=mat('ヤシの葉裏',(.21,.34,.122))
    fading=mat('垂れた古葉',(.267,.224,.104))
    p.rod((0,0,0),(.18,.13,h*.76),.158,.11,bark,9)
    for i in range(20):
        a=i*2.4
        ca,sa=math.cos(a),math.sin(a)
        old=i<7
        rad=w*(.28 if old else .34)*rng.uniform(.78,1.02)
        z=h*(.64 if old else .73+(i%4)*.04)
        hub=Vector((.18+rad*ca,.13+rad*sa,z))
        p.rod((.18,.13,h*.72),hub,.021,.012,bark if old else frond,4)
        for k in range(7):
            f=(k-3)/3
            direction=a+f*1.12
            reach=w*rng.uniform(.13,.20)
            tip=hub+Vector((math.cos(direction)*reach,math.sin(direction)*reach,(-.41 if old else -.16+.13*(1-abs(f)))*h))
            rib=hub.lerp(tip,.56)+Vector((0,0,h*.048))
            half=Vector((-math.sin(direction),math.cos(direction),0))*w*.011
            p.part([hub,rib+half,tip,rib-half,rib+Vector((0,0,.027))],[(0,1,4),(1,2,4),(2,3,4),(3,0,4)],fading if old else (frond if k%2 else hilite))


def branch_member(p,a,b,r0,r1,material):
    axis=(b-a).normalized()
    normal=axis.cross(Vector((0,0,1)))
    if normal.length<.02: normal=Vector((1,0,0))
    normal.normalize()
    across=axis.cross(normal)
    directions=[math.cos(i*TAU/3)*normal+math.sin(i*TAU/3)*across for i in range(3)]
    p.part([v+d*r for v,r in ((a,r0),(b,r1)) for d in directions],
           [(i,(i+1)%3,3+(i+1)%3,3+i) for i in range(3)],material)


def formal_hedge(p,pts,height,width,rng,formal,raised=True):
    leaf=mat('刈り込み',(.14,.21,.055),'clip')
    twig=mat('小枝葉',(.14,.22,.07),'broadleaf',alpha=True)
    wood=mat('細い幹',(.13,.096,.06))
    factors=(.70,.87,1.0,.97,.60)
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        length=(b-a).to_2d().length
        az=math.atan2(b.y-a.y,b.x-a.x)
        tangent=(b-a).to_2d().normalized()
        side=Vector((-tangent.y,tangent.x,0))
        along=Vector((tangent.x,tangent.y,0))
        count=max(2,math.ceil(length/(1.50 if formal else 1.10)))
        for j in range(count):
            t=(j+.5)/count
            mid=a.lerp(b,t)
            h=height*(1.0 if formal else factors[i]*(1-t)+factors[i+1]*t)
            span=length/count
            p.rod(mid,mid+Vector((.03,.06,h*.86)),.049,.025,wood,5)
            if formal:
                corners=[mid+side*(s*width*.5)+along*(v*span*.503) for s,v in ((-1,-1),(-1,1),(1,1),(1,-1))]
                verts=[q+Vector((0,0,h*f)) for f in ((.48 if raised else .07),1) for q in corners]
                faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
                p.part(verts,faces,leaf,[[(0,0),(span,0),(span,h*.48),(0,h*.48)]]*6)
            else:
                p.shell(tuple(mid+Vector((0,0,h*.28))),(span*.76,width*.49,h*.59),CROWN,leaf,rng,9,.13)
            for k in range(11 if formal else 29):
                v=rng.random()*TAU
                lateral=side*math.cos(v)*width*.49+along*math.sin(v)*span*.49
                size=rng.uniform(.24,.48) if formal else rng.uniform(.64,1.12)
                at=mid+lateral+Vector((0,0,h*rng.uniform(.53,.92 if formal else .81)))
                card(p,at,size,size*rng.uniform(.48,.78 if formal else 1.32),az+v,twig,dy=.16)


def east_yard_hedge(p,pts,height,width,rng,entry):
    leaf=mat('刈り込み',(.14,.21,.055),'clip')
    spray=mat('小枝葉',(.14,.22,.07),'broadleaf',alpha=True)
    bark=mat('細い幹',(.13,.096,.06))
    up=Vector((0,0,1))
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        direction=(b-a).to_2d()
        length=direction.length
        along=Vector((direction.x/length,direction.y/length,0))
        side=Vector((-along.y,along.x,0))
        az=math.atan2(along.y,along.x)
        count=math.ceil(length/1.28)
        span=length/count
        for j in range(count):
            t=(j+.5)/count
            mid=a.lerp(b,t)
            h=height*rng.uniform(.94,1.04)
            if entry and i==0:
                h*=.82+.18*t
            p.rod(mid-up*.04,mid+up*h*.69+side*.06,.048,.018,bark,5)
            # Overlapping compact crowns have rounded shoulders and individually exposed branch tips.
            profile=[(0,.29),(.21,.78),(.54,1),(.78,.91),(.95,.62),(1,.22)]
            start=len(p.v)
            p.shell((0,0,h*.07),(span*.73,width*.41,h*.78),profile,leaf,rng,7,.08)
            for v in range(start,len(p.v)):
                x,y,z=p.v[v]
                p.v[v]=mid+along*x+side*y+up*z
            for k in range(48):
                angle=k*2.399+rng.uniform(-.20,.20)
                high=rng.uniform(.13,.79) if k<30 else rng.uniform(.01,.19) if k<40 else rng.uniform(.77,.86)
                radius=.63 if high<.16 else .90 if high<.76 else .62
                leaf_width=rng.uniform(.43,.81)
                leaf_height=rng.uniform(.36,.65)
                at=mid+along*(math.cos(angle)*span*.73*radius)+side*(math.sin(angle)*width*.51*radius)+up*(h*high-.09)
                card(p,at,leaf_width,leaf_height,az+angle+math.pi*.5,spray,dy=rng.uniform(-.48,.33))


def summer_fork(p,h,w,mature,rng):
    # The trunk and its two main forks remain visible at eye level in the side lane.
    # The April panoramas supply their shape; foliage here is the leafy summer state.
    bark=mat('桜の古幹' if mature else '芝の滑らかな幹',(.103,.076,.066) if mature else (.19,.178,.114))
    crown=mat('桜の夏葉' if mature else '芝の若葉',(.12,.22,.085),'crown' if mature else 'broadleaf',alpha=True)
    rise=Vector((0,0,1))
    foot=Vector((0,0,-.045))
    fork=Vector((.08,-.05,h*(.23 if mature else .065)))
    thick=.235 if mature else .111
    p.rod(foot,fork,thick,thick*.89,bark,9)
    # Most photographed fork spread is across the view from the eastern lane (camera right ~ENE).
    for j,az in enumerate((1.03,4.21,2.71,5.55, .12) if mature else (1.21,4.22,2.83,5.66)):
        axis=Vector((math.cos(az),math.sin(az),0));side=Vector((-axis.y,axis.x,0))
        start=fork if j<2 else fork+rise*h*(.035*j)
        knuckle=axis*w*(.11+.018*j)+rise*h*(.46 if mature else .28)
        tip=axis*w*(.31 if j<2 else .25)+rise*h*(.70+.042*(j%3))
        p.rod(start,knuckle,thick*(.78 if j<2 else .46),thick*.39,bark,7 if j<2 else 6)
        p.rod(knuckle,tip,thick*.41,thick*.18,bark,5)
        for k in range(3):
            outer=tip+axis*w*(.07+.055*k)+side*w*((k-1)*.11)+rise*h*(.13+.07*(2-k))
            branch_member(p,tip,outer,thick*.19,thick*.045,bark)
            for t in range(6 if mature else 7):
                a=az+t*2.399+rng.uniform(-.3,.3)
                width=w*rng.uniform(.24,.43)
                ch=h*rng.uniform(.16,.24)
                center=outer+Vector((math.cos(a)*width*.25,math.sin(a)*width*.25,-ch*.62))
                card(p,center,width,ch,a,crown,dy=rng.uniform(-.43,.49))
        if mature and j<4:
            joint=knuckle.lerp(tip,.22+.10*(j%2))
            elbow=joint+axis*w*.14+side*w*(.045 if j%2 else -.07)+rise*h*.029
            end=elbow+axis*w*.09+side*w*.078+rise*h*.044
            p.rod(joint,elbow,.067,.041,bark,5)
            branch_member(p,elbow,end,.043,.015,bark)
            for k in range(15):
                angle=az+k*2.399
                center=elbow.lerp(end,rng.uniform(.15,1.48))
                center+=Vector((math.cos(angle)*w*.059,math.sin(angle)*w*.059,-h*rng.uniform(.035,.098)))
                card(p,center,w*rng.uniform(.14,.23),h*rng.uniform(.10,.17),angle,crown,dy=rng.uniform(-.38,.46))


def garden_tree(p,h,w,shape,rng):
    if shape in ('cherry','lawn'):
        summer_fork(p,h,w,shape=='cherry',rng)
        return
    if shape=='palm':
        palm(p,h,w,rng)
        return
    wood=mat('樹皮',(.095,.079,.057))
    picture='needles' if shape in ('conifer','pine') else 'crown'
    sprig=mat('樹冠の房_'+picture,(.11,.21,.067),picture,alpha=True)
    rise=Vector((0,0,1))
    if shape=='conifer':
        p.rod((0,0,0),(.07,.05,h*.96),h*.017,.02,wood,7)
        for i in range(8):
            f=i/8
            for j in range(5):
                az=(j/5+i*.14)*TAU
                radius=.47*w*(1-f)*rng.uniform(.85,1.04)
                start=Vector((0,0,h*(.29+.67*f)))
                end=start+Vector((radius*math.cos(az),radius*math.sin(az),h*.045))
                if i<4:
                    p.rod(start+rise*.04*h,end,.045,.008,wood,4)
                for t in (.38,.82):
                    card(p,start.lerp(end,t)-rise*.06*h,max(.25,radius*1.28),h*(.21-.10*f),az+math.pi/2,sprig,dy=-.88)
        return
    if shape=='round':
        p.rod((0,0,0),(.10,.05,h*.47),h*.029,h*.014,wood,7)
    else:
        p.rod((0,0,0),(.10,.05,h*.27),h*.024,h*.013,wood,7)
    tuft_count={'pine':7,'round':7,'broad':8,'maple':7}[shape]
    for i in range(tuft_count):
        ang=i*2.399+rng.uniform(-.30,.30)
        high=i/(tuft_count-1)
        lower=h*(.64 if shape=='round' else .38)
        top=lower+(h*.92-lower)*high
        radius=w*(.37-(.27 if shape!='round' else .26)*high)*rng.uniform(.79,1.05)
        end=Vector((radius*math.cos(ang),radius*math.sin(ang),top))
        join=Vector((.10+end.x*.31,.05+end.y*.31, (h*.37 if shape=='round' else h*.22)+high*h*.28))
        branch_member(p,Vector((.08,.04,h*(.33 if shape=='round' else .20))),join,h*.012,h*.007,wood)
        branch_member(p,join,end,h*.007,h*.003,wood)
        cw=w*(.39 if shape in ('pine','maple') else .49)*(1-.24*high)
        ch=h*({'round':.24,'broad':.28,'pine':.096,'maple':.16}[shape])*(1-.19*high)
        # Each tuft has an inner crossed pair and an outer layer of irregular cut-out branch sprays.
        # Opaque envelopes leave straight facets against the sky in close driver views.
        for j in range(12 if shape in ('broad','round') else 8):
            v=j*2.399+ang+rng.uniform(-.15,.15)
            radius_fraction=.18 if j<3 else rng.uniform(.20,.40)
            xyz=end+Vector((math.cos(v)*cw*radius_fraction,math.sin(v)*cw*radius_fraction,
                            -ch*.49+rng.uniform(.01,.42)*ch))
            card(p,xyz,cw*rng.uniform(.79,1.18),ch*rng.uniform(.88,1.29),v,sprig,dy=rng.uniform(-.58,.59))



def build(xy, ground_z):
    """xy(lat,lon)→東X・北Y、ground_z(lat,lon)→路面基準比高。Blenderシーンに追加する。"""
    site=Site(xy,ground_z)
    items=[]
    def add(key,name,category,stations,width,height,photos,build_piece,preview=False,tree_kind=None):
        middle=stations[len(stations)//2]
        if len(stations)==2:
            middle=tuple((a+b)/2 for a,b in zip(*stations))
        s,d,offset=middle
        lat,lon=site.ll(s,d)
        origin=site.frame(s,d,offset)
        pts=[site.frame(*v)-origin for v in stations]
        yaw=0.0
        if len(pts)>1:
            yaw=math.degrees(math.atan2(pts[-1].x-pts[0].x,pts[-1].y-pts[0].y))%360
        ident='m03_g_'+key
        p=Piece(ident+' '+name)
        rng=random.Random(ident)
        build_piece(p,pts,origin,rng)
        # Vertices of paths are assembled in EN, tree trunks in their site's local EN.
        angle=math.radians(yaw)
        co,si=math.cos(angle),math.sin(angle)
        p.v=[(v[0]*co-v[1]*si,v[0]*si+v[1]*co,v[2]) for v in p.v]
        ob=p.make(preview)
        ob.location=origin
        ob.rotation_euler.z=-angle
        ob['object_id']=ident
        ob['preview_only']=preview
        ob['collision']=category in ('柵','塀')
        row={'id':ident,'name':name,'category':category,'lat':round(lat,8),'lon':round(lon,8),
             'yaw_deg':round(yaw,4),'height_m':round(height,3),'width_m':round(width,3),
             'ground_z':round(float(ground_z(lat,lon)),4),'base_z_m':round(origin.z,4),'road_surface_offset_m':round(offset,3),
             'collision':bool(ob['collision']),'preview_only':preview,'replace_ids':[],'object':ob.name,
             'photos':photos,'dimensions_basis':'実写に写る柵高・石の寸法・庭木の輪郭に基づく推定'}
        if len(pts)>1:
            row['path_lat_lon_offset_m']=[[round(v,8) for v in site.ll(s2,d2)]+[round(z,3)] for s2,d2,z in stations]
        if tree_kind:
            row['tree_shape']=tree_kind
            row['species_confidence']='樹形からの大分類。樹種・株数は現地未確認'
        items.append(row)
        return row
    for k,n,tex,line,photo in WALLS:
        def surface(p,pts,origin,rng):
            ab=[]
            for ix,(s,d,h) in enumerate(line):
                base_heights={'parking_rear':(1.80,1.11,.56),'east_drive_return':(2.47,1.74,.78,-.05)}
                base_offset=base_heights[k][ix] if k in base_heights else -.05
                base=site.frame(s,d,base_offset)-origin
                cap=site.frame(s,d+math.copysign(h*.185,d),h)-origin
                ab.append((base,cap))
            stone(p,ab,tex,line[0][1]<0)
        # Anchor the preview at the foot, just as a terrain wall would be placed.
        row=add(k,n,'擁壁の見本',[(s,d,0) for s,d,h in line],.0,max(v[2] for v in line),photo,surface,True)
        row['wall_profile_lat_lon_height_m']=[[round(v,8) for v in site.ll(s,d)]+[h] for s,d,h in line]
        row['wall_texture']='textures/m03_'+tex+'.png'
        if k=='parking_rear': row['wall_base_road_offset_m']=[1.80,1.11,.56]
        if k=='east_drive_return': row['wall_base_road_offset_m']=[2.47,1.74,.78,-.05]
    for k,n,kind,line,height,photo in FENCES:
        add(k,n,'柵',line,.065,height,photo,lambda p,pts,origin,rng: rail(p,pts,height,kind))
    for k,n,line,height,photo in BLOCKS:
        def wall_with_details(p,pts,origin,rng):
            if k=='east_garden_edge':
                stones=[mat('庭石'+str(i),c) for i,c in enumerate([(.19,.17,.14),(.27,.255,.217),(.22,.218,.201),(.17,.177,.169)])]
                for a,b in zip(pts,pts[1:]):
                    count=max(2,round((b-a).to_2d().length/.47))
                    for j in range(count):
                        v=a.lerp(b,(j+.46)/count)+Vector((rng.uniform(-.11,.11),rng.uniform(-.08,.08),0))
                        p.shell(v,(rng.uniform(.20,.33),rng.uniform(.20,.33),rng.uniform(.28,.53)),[(0,.53),(.30,.99),(.69,.93),(1,.48)],rng.choice(stones),rng,6,.13)
            elif k.startswith('east_entry_'):
                concrete=mat('粗い打ち放しコンクリート',(.27,.273,.244))
                block(p,pts,height,.18,concrete)
                if k=='east_entry_l':
                    rail(p,[v+Vector((0,0,height)) for v in pts[0:2]],.59,'green_mesh')
            elif k.startswith('west_pier'):
                dark=mat('濃い焼き色の門柱',(.12,.106,.09),'gate_clinker','gate_clinker')
                block(p,pts,height,.40,dark)
                block(p,[a+Vector((0,0,height)) for a in pts],.07,.45,mat('門柱の雨だれと笠',(.16,.14,.12)))
            elif k=='parking_block':
                # Three open ornamental panels sit between solid block piers above the retaining wall.
                total=sum((b-a).to_2d().length for a,b in zip(pts,pts[1:]))
                metal=mat('透かし格子の細鉄',(.135,.133,.114))
                up=Vector((0,0,1))
                solid=height*.49
                for a,b in zip(pts,pts[1:]):
                    block(p,[a,b],solid)
                def position(t):
                    run=t*total
                    for j,(a,b) in enumerate(zip(pts,pts[1:])):
                        span=(b-a).to_2d().length
                        if run<=span or j==len(pts)-2: return a.lerp(b,min(1,run/span))
                        run-=span
                for start,end in ((0,.083),(.245,.36),(.55,.67),(.868,1)):
                    block(p,[position(start)+up*solid,position(end)+up*solid],height-solid)
                for start,end in ((.083,.245),(.36,.55),(.67,.868)):
                    a,b=position(start),position(end);tangent=(b-a).normalized()
                    for dz in (solid+.019,height-.021):
                        p.rod(a+up*dz,b+up*dz,.012,.012,metal,4)
                    for t in (.08,.28,.51,.74,.94):
                        c=a.lerp(b,t);p.rod(c+up*(solid+.02),c+up*(height-.02),.009,.009,metal,4)
                        # A pair of light, round-edged scrolls within each bay.
                        for sign in (-1,1):
                            qq=[c+up*(solid+.16+.09*math.sin(j*TAU/8))+tangent*(sign*.043+.043*math.cos(j*TAU/8)) for j in range(9)]
                            for v,w in zip(qq,qq[1:]): branch_member(p,v,w,.0038,.0038,metal)
            else: block(p,pts,height)
            if k=='west_plaster':
                pos=site.frame(-27.85,-5.04,.19+height*.81)-origin
                # The postal slot faces the lane. The mounting face is further toward the road than the block face.
                delta=(site.frame(-27.85,-4.0,0)-site.frame(-27.85,-5.0,0)).to_2d().normalized()
                az=math.atan2(delta.y,delta.x)-math.pi/2
                beg=len(p.v)
                p.box((0,0,0),(.30,.061,.084),mat('郵便口の枠',(.50,.53,.52)))
                p.box((0,.035,-.014),(.24,.012,.021),mat('郵便口の影',(.055,.06,.055)))
                for i in range(beg,len(p.v)):
                    x,y,z=p.v[i]
                    p.v[i]=pos+Vector((x*math.cos(az)-y*math.sin(az),x*math.sin(az)+y*math.cos(az),z))
        add(k,n,'塀',line,.15,height,photo,wall_with_details)
    for k,n,line,height,width,photo in HEDGES:
        def yard_row(p,pts,origin,rng):
            if k=='fork_island':
                # No planting on the left branch: taper the vegetation down toward the small stone at the fork.
                for j,(a,b) in enumerate(zip(pts,pts[1:])):
                    shrub(p,[a,b],(1.23,2.38)[j],(1.03,1.68)[j],rng)
            elif k in ('east_lane_hedge','east_entry_hedge'):
                east_yard_hedge(p,pts,height,width,rng,k=='east_entry_hedge')
            elif k in ('west_gate','west_shed'):
                formal_hedge(p,pts,height,width,rng,k!='west_gate', raised=k=='west_shed')
            else:
                shrub(p,pts,height,width,rng)
        add(k,n,'生け垣',line,width,height,photo,yard_row)
    # Sparse waist-high tussocks stand apart from the continuous bank vegetation assigned to M02.
    for key,name,line,height,width,photo in [
        ('grass_bend','奥の空地の道寄りの草株',[(108,-6.90,.20),(109.4,-7.48,.34),(110.8,-8.11,.48)],1.34,2.12,'p110_left・p110_f'),
        ('grass_gravel','砂利の向こうの垂れた草株',[(110,13.2,1.11),(108.7,13.44,1.03)],1.14,1.97,'p110_right・h01')]:
        def tussocks(p,pts,origin,rng):
            mats=[mat('草葉'+str(i),color) for i,color in enumerate([(.104,.17,.034),(.18,.25,.062),(.276,.33,.084)])]
            for center in pts:
                for _ in range(38):
                    a=rng.random()*TAU
                    foot=center+Vector((rng.uniform(-.23,.23),rng.uniform(-.23,.23),0))
                    leaf=height*rng.uniform(.54,1.0)
                    tip=foot+Vector((width*rng.uniform(.27,.48)*math.cos(a),width*rng.uniform(.27,.48)*math.sin(a),leaf*rng.uniform(.30,.85)))
                    mid=foot.lerp(tip,.54)+Vector((0,0,leaf*.55))
                    edge=Vector((-math.sin(a),math.cos(a),0))*rng.uniform(.009,.022)
                    p.part([foot-edge,foot+edge,mid+edge*.72,mid-edge*.72,tip],[(0,1,2,3),(3,2,4)],rng.choice(mats))
        add(key,name,'草株',line,width,height,photo,tussocks)
    for k,n,s,d,off,h,w,shape,photo in TREES:
        def plant(p,pts,origin,rng):
            garden_tree(p,h,w,shape,rng)
            peak=max(v[2] for v in p.v)
            # Scale the hand-built crown to its observed ground-to-tip dimension.
            span=max(max(v[i] for v in p.v)-min(v[i] for v in p.v) for i in (0,1))
            p.v=[(v[0]*w/span,v[1]*w/span,v[2]*h/peak) for v in p.v]
        add(k,n,'庭木・大木',[(s,d,off)],w,h,photo,plant,tree_kind=shape)
    trees=[{key:r[key] for key in ('id','name','lat','lon','height_m','width_m','tree_shape','road_surface_offset_m','photos','species_confidence')}
           for r in items if 'tree_shape' in r]
    tree_names={'pine':'松状・刈り込み','conifer':'針葉樹','round':'丸く刈られた広葉樹','broad':'広葉樹','palm':'扇形の葉のヤシ類','maple':'細枝の広葉樹','lawn':'低い二股の広葉樹','cherry':'春に桃色の花が見える桜状の広葉樹（夏葉姿）'}
    for tree in trees:
        tree['type_ja']=tree_names[tree['tree_shape']]
    (AROUND/'trees_table.json').write_text(json.dumps(trees,ensure_ascii=False,indent=2)+'\n')
    lines=['# 蓑毛の塀・柵・庭木','',
           '県道は2025年7月、東の枝道は2024年4月の撮影点を参照。枝道の桜状の木は花が見える春の写真から太い枝と幹を読み、夏の緑の葉で表した。写真名の left / right は around/sv/、f / b はひとつ上の sv/。位置は写真の道端と既知の撮影点から、寸法は柵・家と樹冠の比から推定した。庭木の枝の本数と葉の分類は外観推定。','',
           '斜めに積む石は揖斐川工業「間知ブロック」基本A（420 × 280 mmの面）を目安とし、3.67 m角の画像を繰り返した。白い縦格子は朝日スチールの転落防止柵高1.10 mを尺度とし、現地写真での見付けに合わせた。塀は古本建設のブロック寸法390 × 190 mmと10 mm目地を使った。いずれも現地製品の特定や実測はしていない。','',
           '[揖斐川工業の間知ブロック](https://www.ik-con.com/product/kanchiblock/index.html)・[朝日スチールの縦格子](https://www.asahi-fence.co.jp/productdetail/subs?product=74)・[古本建設の寸法表](https://fmgc.jp/service/concrete/product/)','',
           '|対象|写真|中心の緯度、経度|高さ|制作した形と推定箇所|','|---|---|---|---|---|']
    for r in items:
        desc={'擁壁の見本':'石と目地の自作模様。壁面は表示用。端部・天端高は推定。','柵':'支柱と横材、縦格子または菱形網。支柱の間隔・区間端は推定。','塀':'厚みのある塀。車や植栽が隠す内側は簡略。','生け垣':'刈り込んだ葉の塊、小枝と幹。敷地側の形は推定。','草株':'砂利の端から立つ葉と垂れ下がる先端。株数・葉数は推定。','庭木・大木':'幹と枝、樹冠。種類・枝の広がりと地際は推定。'}[r['category']]
        lines.append(f"|{r['name']}|{r['photos']}|{r['lat']:.6f}、{r['lon']:.6f}|約{r['height_m']:.2f} m|{desc}|")
    (AROUND/'work/m03_garden_table.md').write_text('\n'.join(lines)+'\n')
    return items
