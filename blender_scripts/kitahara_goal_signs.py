"""北原の街路写真に写る信号柱、標識、照明。局所座標は東・北・上。"""
from math import sin, cos, pi, radians
from pathlib import Path
import json
import bpy
from mathutils import Matrix, Vector


def bearing(az):
    return Vector((sin(radians(az)), cos(radians(az)), 0))


Z = Vector((0,0,1))


class StreetEquipment:
    def __init__(self,k):
        self.k=k
        self.points=json.loads((k.assets/'sign_locations.json').read_text())
        self.steel=k.mat('北原の溶融亜鉛柱',(.33,.36,.37))
        self.silver=k.mat('北原の裏板',(.48,.49,.47))
        self.dark=k.mat('北原の暗色鋼柱',(.11,.092,.083))
        self.white=k.mat('北原の白い鋼管',(.65,.66,.61))
        self.yellow=k.mat('北原の山吹',(.87,.56,.028))
        self.black=k.mat('北原の黒い防護帯',(.025,.026,.024))
        self.templates={}

    def group(self,key,label,yaw,replaces=None):
        lat,lon=self.points[key]
        s=self.k.station(*self.k.xy(lat,lon))
        self.k.group('sign_'+key,label,s,heading=yaw,lat=lat,lon=lon,replaces=replaces,
                     note='2025年7月の複数の写真の交点。structures/work/sign_positions.json に使用写真と画面の点。')
    def texture(self,name):
        k=self.k; mat=k.mat('北原の原画 '+name,(.6,.60,.56))
        nt=mat.node_tree
        if not any(n.type=='TEX_IMAGE' for n in nt.nodes):
            tex=nt.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(k.assets/'artwork'/(name+'.png')),check_existing=True)
            tex.extension='EXTEND'
            nt.links.new(tex.outputs['Color'],next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color'])
        return mat

    def face(self,name,c,az,w,h,art,shape=None):
        k=self.k
        side=bearing(az-90);c=Vector(c)
        outline=shape or [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
        vertices=[c+side*w*x+Z*h*z for x,z in outline]
        o=k.mesh(name,vertices,[tuple(range(len(vertices)))],self.texture(art))
        uv=o.data.uv_layers.new(name='UVMap')
        for loop in o.data.loops:
            x,z=outline[loop.vertex_index];uv.data[loop.index].uv=(x+.5,z+.5)
        return o

    def plate(self,name,c,az,w,h,art,depth=.05):
        k=self.k; c=Vector(c);normal=bearing(az);side=bearing(az-90)
        corners=[c+side*w*x+Z*h*z+normal*d for d in (0,-depth)
                 for x,z in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
        k.mesh(name+'の裏板',corners,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],self.silver)
        return self.face(name,c+normal*.002,az,w,h,art)

    def stripes(self,height,radius):
        k=self.k;n=16; verts=[];faces=[];uvs=[]
        mat=k.mat('北原の斜め警戒帯',(.72,.52,.05))
        nt=mat.node_tree
        if not any(n.type=='TEX_IMAGE' for n in nt.nodes):
            im=bpy.data.images.load(str(k.root/'assets/landmarks/s1_signal_uehara/artwork/signal_atlas.png'),check_existing=True)
            tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im
            nt.links.new(tex.outputs['Color'],next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color'])
        for i in range(n+1):
            v=bearing(i*360/n)*radius
            verts.extend((v+Z*.38,v+Z*(height+.38)))
            for j in (0,1):uvs.append(((.5+i/n*254)/1024,(255.5-j*254)/512))
        for i in range(n):faces.append((i*2,i*2+1,i*2+3,i*2+2))
        o=k.mesh('黄黒の螺旋巻き',verts,faces,mat);uv=o.data.uv_layers.new()
        for l in o.data.loops:uv.data[l.index].uv=uvs[l.vertex_index]

    def reuse_sign(self,key,label,az,asset,texture):
        self.group(key,label,az)
        return self.k.part('r70_road_signs',asset,texture)

    def roadsigns(self):
        k=self.k
        for key,az in [('left40',342),('right40',162)]:
            self.reuse_sign(key,'最高速度40 km/h',az,'regulatory_round','regulatory_round_face_40')
        self.reuse_sign('rightbend','右方屈曲の注意標識',162,'warning_diamond','warning_diamond_face_right')
        for key,az in [('leftwinding',342),('laterwinding',172)]:
            self.reuse_sign(key,'連続した曲がりの注意標識',az,'warning_diamond','warning_diamond_face_left')
            self.face('連続した曲がりの表示',(0,-.070,2.20),180,.633,.633,'winding',[(0,-.5),(.5,0),(0,.5),(-.5,0)])
        self.group('marker70','県道70号と清川村宮ヶ瀬の補助板',170)
        o=k.part('r70_road_signs','route_hexagon_place','route_hexagon_place_face_70_清川村')
        o.scale=(1.25,1.05,1.32)
        self.face('地名の補助板',(0,-.072,2.629),180,.524,.208,'place70')
        for key,az in [('uturn_e',167),('uturn_w',347)]:
            self.reuse_sign(key,'転回禁止の丸標識',az,'regulatory_round','regulatory_round_face_no_uturn')
            if key=='uturn_w':
                k.cyl('規制終わりの支柱の上端',(0,0,2.35),(0,0,3.02),.027,self.white)
                k.cyl('規制終わりの丸板',(0,-.03,2.80),(0,-.068,2.80),.28,self.silver,n=24)
                self.face('規制終わり',(0,-.070,2.80),180,.555,.555,'end_rule',
                          [(sin(i*pi/12)*.5,-cos(i*pi/12)*.5) for i in range(24)])
            else:
                k.box('横矢印の補助板',(0,-.042,1.79),(.49,.035,.12),self.white)
        self.reuse_sign('park64','県道64号西側の駐車禁止',237,'regulatory_round','regulatory_round_face_30')
        circle=[(sin(i*pi/20)*.5,-cos(i*pi/20)*.5) for i in range(40)]
        self.face('駐車禁止',(0,-.071,2.20),180,.599,.599,'no_parking',circle)

        for key,az in [('front64',338),('route_stack_e',326),('route_stack_w',326)]:
            self.group(key,'県道64号の交差道路標識'+('' if key=='front64' else 'と下段の70号'),az,
                       ['data/manual/s5_kitahara.json:pole_signs[2]'] if key=='route_stack_e' else [])
            k.part('r70_road_signs','route_crossroad_64','route_crossroad_64_face_64')
            hexagon=[(-.5,0),(-.42,-.5),(.42,-.5),(.5,0),(.42,.5),(-.42,.5)]
            self.face('県道64号の裏面',(0,.04,2.6),0,.796,.237,'arrow64',hexagon)
            if key!='front64':
                angle=105
                v=bearing(angle)
                pos=v*.091+Z*2.18
                back=k.box('下段の方向板',pos,(.69,.033,.23),self.steel)
                back.rotation_euler.z=-radians(angle)
                for sign in (1,-1):
                    self.face('下段の県道70号',pos+v*sign*.018,angle+(180 if sign<0 else 0),.69,.23,'arrow70',hexagon)

        self.group('guide','青い案内標識と橙色の幅員注意板（裏表）',353)
        k.cyl('片持ち案内柱',(0,0,0),(0,0,7.43),.135,self.steel,16)
        for level in [5.37,7.1]:
            k.cyl('案内標識の腕',(0,0,level),(3.62,0,level),.079,self.steel)
        self.plate('相模湖・津久井／厚木・伊勢原',(2.44,-.125,6.28),180,2.98,2.42,'guide',.08)
        for x in (1.44,2.9):
            k.box('背板補強桟',(x,.04,6.28),(.077,.055,2.34),self.steel)
        self.plate('黄色い狭路注意板',(2.44,.103,5.58),0,2.98,.91,'width_back',.04)
        for key,az in [('width_e',330),('width_w',341)]:
            self.group(key,'交差点入口のヤビツ峠方面注意標識',az,
                       ['data/manual/s5_kitahara.json:objects[2]'] if key=='width_e' else [])
            if key=='width_w':
                # 西の板はコンクリート柱の交差点側に金具で留める。
                self.plate('ヤビツ峠方面二キロ先、幅員注意',(.12,.245,2.76),0,.68,1.45,'width_e')
            else:
                k.cyl('白い注意板支持柱',(0,0,0),(0,0,3.51),.057,self.steel)
                self.plate('ヤビツ峠方面二キロ先、幅員注意',(0,.072,2.69),0,.68,1.43,'width_e')

    def lamps_and_utility(self):
        k=self.k
        for key,az,scale in [('lamp_bridge',55,1.0),('lamp_curve',220,1.04),('lamp_junction',80,1.1)]:
            self.group(key,'曲がり腕の道路照明'+('（橙色の灯具）' if key=='lamp_junction' else ''),az)
            o=k.part('r70_lights','arm_arc')
            o.scale=(1,1.32,scale)
            if key=='lamp_junction':
                # 灯具の側面は現地では濃い橙色。既存部品の頭部だけ色替えする。
                o.data=o.data.copy()
                component=json.loads((k.root/'assets/landmarks/r70_lights/asset.json').read_text())['parts']
                part=next(p for p in component if p['name']=='arm_arc')
                o.data.materials.append(k.mat('橙色の灯具側板',(.66,.20,.055)))
                for c in part['components']:
                    if '灯具' in c['name'] and not any(n in c['name'] for n in ['下面','発光','白']):
                        for f in list(o.data.polygons)[c['triangle_start']:c['triangle_start']+c['triangle_count']]:f.material_index=1
        for key in ['utility_w','utility_e']:
            self.group(key,'交差点手前の電柱',345)
            k.part('r70_utility_pole','concrete')
            if key=='utility_w':self.stripes(1.54,.203)
        for key,label,step,height in [
            ('power_mill','青案内板の向かいの電柱',.12,1.0),
            ('power_north_w','交差点正面・擁壁の上の電柱',2.22,1.0),
            ('power_north_mid','擁壁の奥の細い柱',2.22,.62),
            ('power_north_e','県道64号東側の配電柱',.10,1.0),
        ]:
            self.group(key,label,140)
            k.current.location.z+=step
            pole=k.part('r70_utility_pole','concrete')
            pole.scale.z=height

    def wires(self):
        k=self.k
        origin=k.xy(*self.points['utility_e'])
        s=k.station(*origin)
        g=k.group('sign_wires','交差点の架空線',s,heading=0,lat=self.points['utility_e'][0],
                  lon=self.points['utility_e'][1],collision=False,
                  replaces=['scripts/dress_mountain.py:add_kitahara_details の mt_kitahara_wires'],
                  note='県道64号の両側からの写真とk23・k26で見える幹線と信号柱間。線径とたるみは推定。')
        cable=k.mat('北原の架空線',(.048,.045,.039))
        def point(key,height):
            pole=bpy.data.objects['sign_'+key]
            return pole.location-g.location+Z*height
        for start,end,za,zb,count in [
            ('power_mill','utility_e',9.15,9.15,4),
            ('utility_e','signal_e',8.6,6.22,3),
            ('utility_w','power_north_w',8.2,7.9,3),
            ('power_north_w','power_north_e',7.3,9.5,4),
            ('signal_w','signal_e',6.16,6.18,3),
            ('signal_nw','signal_center',5.35,5.75,2),
            ('signal_center','signal_ne',5.75,5.9,2),
            ('signal_ne','signal_e',5.97,6.05,2),
        ]:
            a,b=point(start,za),point(end,zb)
            span=b-a
            normal=Vector((span.y,-span.x,0)).normalized()
            sag=min(.39,span.length*.009)
            for j in range(count):
                offset=normal*((j-(count-1)/2)*.20)
                points=[a+span*t+offset-Z*(4*sag*t*(1-t)) for t in (0,.25,.5,.75,1)]
                # 一本を通した三角断面にすると内部に見えない端面が残らない。
                r=.015 if j==0 else .010
                vertices=[p+(normal*cos(i*2*pi/3)+Z*sin(i*2*pi/3))*r for p in points for i in range(3)]
                faces=[(u*3+i,u*3+(i+1)%3,(u+1)*3+(i+1)%3,(u+1)*3+i) for u in range(4) for i in range(3)]
                k.mesh('支持点間の電線',vertices,faces,cable)

    def load_heads(self):
        """上原入口の灯室とひさしの原形を抽出。元シーンの信号周期・配置は持ち込まない。"""
        k=self.k
        source=k.root/'assets/landmarks/s1_signal_uehara'
        poles=json.loads((source/'layout.json').read_text())['poles']
        fixtures={f['id']:f for f in poles[0]['fixtures']}
        prefixes=('車灯の連結背板','車灯の鋳物枠','車灯の裏蓋','深い丸ひさし','ガラス押さえ',
                  '歩灯の一体筐体','歩灯の窓枠','歩灯の側面蝶番','角ひさし','lamp_')
        before_scenes=set(bpy.data.scenes)
        with bpy.data.libraries.load(str(source/'s1_signal_uehara.blend'),link=False) as (src,dst):
            dst.meshes=[n for n in src.meshes if n.startswith(prefixes) and ('_V1' in n or '_P1' in n)]
        for mesh in dst.meshes:
            code='V1' if '_V1' in mesh.name else 'P1'
            f=fixtures[code]
            reference=Matrix.Rotation(radians(f['azimuth']),4,'Z') @ Matrix.Translation(-Vector(f['center']))
            mesh.transform(reference);self.templates.setdefault(code,[]).append(mesh)
        # 信号レンズの表示は北原の赤・青の状態に割り当てる。
        source_scene=bpy.context.scene
        for meshes in self.templates.values():
            for me in meshes:
                for mat in me.materials:
                    nt=mat.node_tree
                    if not nt or not nt.animation_data:continue
                    for curve in nt.animation_data.drivers:
                        for var in curve.driver.variables:
                            for tar in var.targets:tar.id=source_scene
        for sc in set(bpy.data.scenes)-before_scenes:bpy.data.scenes.remove(sc)
        assert len(self.templates['V1'])>=16 and len(self.templates['P1'])>=8

    def head(self,code,center,az,kind,phase):
        k=self.k; template='V1' if kind=='vehicle' else 'P1'
        for me in self.templates[template]:
            name=me.name.replace(template,code)
            ob=k.attach(bpy.data.objects.new(name,me))
            ob.location=center;ob.rotation_euler.z=-radians(az)
            if me.name.startswith('lamp_'):
                ob.material_slots[0].link='OBJECT'
                base=me.materials[0]
                mname='北原の灯色_'+phase+'_'+base.name
                mat=bpy.data.materials.get(mname)
                if not mat:
                    mat=base.copy();mat.name=mname
                    for fcurve in mat.node_tree.animation_data.drivers:
                        tgt=fcurve.driver.variables[0].targets[0];tgt.id=bpy.context.scene;tgt.data_path='["signal_'+phase+'"]'
                ob.material_slots[0].material=mat
        arm_base=Vector((0,0,center.z));back=center-bearing(az)*.11
        if kind=='vehicle':
            k.cyl('車灯の水平腕',arm_base,back,.047,self.steel)
            k.cyl('腕の斜め支え',arm_base-Z*.69,back*.72+Vector((0,0,center.z*.28)),.035,self.steel)
        else:
            for h in [-.39,.39]:
                k.cyl('歩灯の取付け腕',arm_base+Z*h,back+Z*h,.027,self.steel)
                k.cyl('歩灯の留め金',back+Z*h,back+Z*h*.79,.021,self.steel)

    def signal_array(self):
        k=self.k
        self.load_heads()
        bpy.context.scene['signal_r64']=1;bpy.context.scene['signal_r70']=3
        bpy.context.scene['signal_p64']=3;bpy.context.scene['signal_p70']=1
        # 灯器の表示面の方位、腕の方位・長さ、中心高は現地の別地点の写真から。
        specs={
          'center':[( 'V0',166,82,3.02,5.65,'r70','side')],
          'ne': [('V1',222,132,3.22,5.52,'r64','side'),('P1',133,159,.69,3.04,'p64','')],
          'nw': [('P2',140,114,.62,2.98,'p64','')],
          'e': [('V2',38,143,1.88,5.4,'r64',''),('P3',313,165,.55,2.91,'p64',''),('P4',229,158,1.60,2.91,'p70','')],
          'w': [('V3',43,332,1.92,5.44,'r64','top'),('V4',238,149,2.78,5.44,'r64',''),
                ('P5',325,141,.52,2.96,'p64',''),('P6',46,138,1.44,2.96,'p70','')]}
        oldnames={'center':'crossings[2]','ne':'crossings[1]','nw':'crossings[0]','e':'crossings[1,2]','w':'crossings[0,2]'}
        oldp={'center':0,'ne':1,'w':2}
        for site,heads in specs.items():
            replace=['data/manual/s5_kitahara.json:'+oldnames[site]+' → town.signals() の仮灯器だけ']
            if any(f[-1] for f in heads):replace.append('data/manual/s5_kitahara.json:signal_plate の当該方向')
            if site in oldp:replace.append('data/manual/kitahara_poles.json:poles['+str(oldp[site])+'] の交差点内の仮しま柱')
            self.group('signal_'+site,'交差点の信号柱・'+{'center':'正面中央','ne':'北東・壁側','nw':'南西・壁側','e':'東角','w':'西角'}[site],0,replace)
            if site in ('e','w'):
                k.current.location.z+=.23
            mat=self.dark if site in ['e','w'] else self.steel
            height=6.65 if site!='nw' else 5.95
            k.cyl('信号柱',(0,0,0),(0,0,height),.105,mat,12)
            self.stripes(1.48,.11)
            for code,az,arm,l,h,phase,plate in heads:
                if site in ('e','w'):h+=.23
                car=code.startswith('V');kind='vehicle' if car else 'pedestrian'
                center=bearing(arm)*l+Z*h
                self.head(code,center,az,kind,phase)
                if plate:
                    pos=(center+Z*.42 if plate=='top' else bearing(arm)*(l*.45)+Z*h)
                    self.plate('宮ヶ瀬北原の地名板',pos+bearing(az)*.05,az,1.08,.44,'nameplate')
                if not car:
                    q=center+bearing(az-90)*.235
                    self.plate('押ボタン式の表示',q,az,.116,.58,'button',.019)
                    k.box('黄色い押しボタン箱',bearing(az)*.132+Z*.98,(.10,.10,.16),self.yellow)
            for z in (height-.28,height-.55):
                k.cyl('信号柱の巻き金',(0,0,z-.017),(0,0,z+.017),.11,self.silver)
        return specs


def build(k):
    equipment=StreetEquipment(k)
    equipment.roadsigns()
    equipment.lamps_and_utility()
    equipment.signal_array()
    equipment.wires()
