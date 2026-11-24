"""名古木交差点南東角。blender -b --python-exit-code 1 --python blender_scripts/nagoki_start_se.py
-- --render a,b,c で比較撮影。原画・寸法・制作モジュールは制作元フォルダに収録。
"""
import argparse
import json
import math
import random
import runpy
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/'assets/landmarks/nagoki_start_se'
WORK=ROOT/'export/compare/nagoki/start/obj04_se/work'
ART=ASSET/'artwork'
SCENE=None
SIGNS=None
STUDIO=None
MATS={}
rng=random.Random(948)
up=Vector((0,0,1))
def load(name):
    return json.loads((ASSET/name).read_text())
def collection(name,parent):
    col=bpy.data.collections.new(name);parent.children.link(col);return col
def lin(v):
    v=int(v,16)/255
    return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
def mat(name,color,art=None,metal=0):
    if name in MATS:return MATS[name]
    m=bpy.data.materials.new(name);m.use_nodes=True
    rgb=tuple(lin(color[i:i+2]) for i in (0,2,4))+(1,)
    bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=rgb
    bs.inputs['Roughness'].default_value=.83;bs.inputs['Metallic'].default_value=metal;m.diffuse_color=rgb
    if art:
        node=m.node_tree.nodes.new('ShaderNodeTexImage')
        node.image=bpy.data.images.load(str(ART/art),check_existing=True)
        m.node_tree.links.new(node.outputs['Color'],bs.inputs['Base Color']);m.node_tree.nodes.active=node
        if art=='log_bark.png':
            bump=m.node_tree.nodes.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.035;bump.inputs['Strength'].default_value=.32
            m.node_tree.links.new(node.outputs['Color'],bump.inputs['Height']);m.node_tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    MATS[name]=m;return m
def mesh(name,verts,faces,materials,ids=None,uvs=None,col=None):
    me=bpy.data.meshes.new(name);me.from_pydata(verts,[],faces);me.update()
    for m in materials:me.materials.append(m)
    if ids:
        for p,i in zip(me.polygons,ids):p.material_index=i
    if uvs:
        uv=me.uv_layers.new(name='絵の向き')
        for p,coords in zip(me.polygons,uvs):
            for i,co in zip(p.loop_indices,coords):uv.data[i].uv=co
    obj=bpy.data.objects.new(name,me);(col or SIGNS).objects.link(obj);return obj
def V(xy,z):return Vector((*xy[:2],z))
def rod(name,a,b,r,side,n=10,end=None,wood=False):
    a,b=Vector(a),Vector(b);axis=(b-a).normalized()
    along=axis.cross(up if abs(axis.z)<.92 else Vector((1,0,0))).normalized();other=axis.cross(along)
    theta=rng.uniform(0,.3) if wood else 0
    rr=[r*(rng.uniform(.945,1.045) if wood else 1) for _ in range(n)]
    ring=[rr[j]*(along*math.cos(theta+math.tau*j/n)+other*math.sin(theta+math.tau*j/n)) for j in range(n)]
    vert=[p+offset for p in (a,b) for offset in ring]
    faces=[];ids=[];uv=[]
    off=rng.random() if wood else 0
    length=(b-a).length
    for j in range(n):
        k=(j+1)%n
        faces.append((j,k,n+k,n+j));ids.append(0)
        uv.append([(off,j/n),(off,(j+1)/n),(off+length/2,(j+1)/n),(off+length/2,j/n)])
    for shift,indices in ((0,list(reversed(range(n)))),(n,list(range(n)))):
        faces.append(tuple(i+shift for i in indices));ids.append(1 if end else 0)
        uv.append([(.5+.49*math.cos(theta+i*math.tau/n),.5+.49*math.sin(theta+i*math.tau/n)) for i in indices])
    return mesh(name,vert,faces,[side,end] if end else [side],ids,uv)
def panel(name,a,b,lo,hi,skin,back,depth=.055):
    a,b=V(a,0),V(b,0);normal=(b-a).cross(up).normalized()
    v=[p+up*z-off*normal for off in (0,depth) for p,z in ((a,lo),(b,lo),(b,hi),(a,hi))]
    return mesh(name,v,[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)],[skin,back],[0,1,1,1,1,1],[[(0,0),(1,0),(1,1),(0,1)]]*6)
def getpts(s):return [V(x,0) for x in s]
def signboards(geom):
    bark=mat('樹皮','47382b','log_bark.png');end=mat('風雨にさらされた木口','846e53','log_end.png')
    alum=mat('アルミ縁','a3a29b',metal=.32);steel=mat('亜鉛めっき','a7a9a8',metal=.33);dark=mat('風見の黒鉄','292b2b',metal=.2)
    edges=getpts(geom['vertices_xy']);center=sum(edges,Vector((0,0,0)))/3
    top,bottom=geom['top_log_center_z'],geom['bottom_log_center_z']
    # 長い横丸太を積み、隣面の木口が互いにせり出す三方組。支柱は内側に寄せる。
    for j,vertex in enumerate(edges):
        p=center+(vertex-center)*.66
        rod('丸太柱 '+str(j+1),p-up*.13,p+up*(top+.36),.205,bark,14,end,True)
    arrows=['left','up',geom.get('east_arrow','left')]
    for j,a in enumerate(edges):
        b=edges[(j+1)%3];axis=(b-a).normalized();normal=axis.cross(up).normalized()
        # 交差する2方向の中心線は木口から一歩内側。
        inside_a=center+(a-center)*.90;inside_b=center+(b-center)*.90
        for row in range(10):
            z=bottom+(top-bottom)*row/9+.023*(j-1)
            e1=rng.uniform(.35,.49);e2=rng.uniform(.35,.49)
            rod('横丸太 %d面 %02d段'%(j+1,row+1),inside_a-e1*axis+up*z,inside_b+e2*axis+up*z,.158,bark,12,end,True)
        mid=(inside_a+inside_b)/2+normal*.159
        half=(b-a).length*(.308 if j==0 else .316)
        wood=mat('国定公園の板 '+arrows[j],'584038','park_'+arrows[j]+'.png')
        panel('丹沢大山の案内面 '+str(j+1),mid-axis*half,mid+axis*half,bottom+.124,top-.13,wood,bark,.085)
    blue=geom['blue'];pts=getpts(blue['xy_m'])
    base=mat('名水の青い表示','234675','waters.png')
    mesh('横額上の薄い雨覆い',[p+up*(blue['top_z']-.025) for p in pts],[(0,1,2)],[alum])
    for j,a in enumerate(pts):
        b=pts[(j+1)%3];axis=(b-a).normalized(); normal=axis.cross(up).normalized()
        low,hi=blue['bottom_z'],blue['top_z']
        panel('名水案内のアルミ枠 '+str(j+1),a,b,low,hi,alum,alum,.10)
        panel('全国名水百選の地 '+str(j+1),a+.043*axis+.012*normal,b-.043*axis+.012*normal,low+.043,hi-.042,base,alum,.006)
        for u in [.20,.80]:
            p=a.lerp(b,u)-.13*normal
            rod('名水案内の取付支柱',p+up*(top+.10),p+up*low,.072,bark,9,end,True)
        for u in [.28,.35,.42,.49,.56,.63,.70,.77]:
            p=a.lerp(b,u)-.25*normal
            panel('横額下の青い裏桟',p-.022*axis,p+.022*axis,top+.08,low+.01,mat('横額の青裏','314e74'),alum,.037)
    # 板の背面にある補強さんと雨覆いは、表示中央より奥に収める。
    for p in pts:
        p=center+(p-center)*.68
        rod('横額の内側控え',center+up*(top+.11),p+up*(blue['bottom_z']+.16),.025,steel,7)
    spa=geom['spa'];pts=getpts(spa['xy_m']);mid=sum(pts,Vector((0,0,0)))/3;lo=spa['bottom_z'];hi=spa['top_z']
    rod('富士見の湯の脚',mid-up*1.05,mid+up*hi,.107,steel,12)
    mesh('富士見の湯の天板',[p+up*hi for p in pts],[(0,1,2)],[dark])
    for j,a in enumerate(pts):
        b=pts[(j+1)%3]; skin=mat('温浴案内 '+str(j),'302b35','spa_'+('right','left','turnleft')[j]+'.png')
        panel('富士見の湯の表示 '+str(j+1),a,b,lo,hi,skin,dark,.016)
    rod('風見鶏の軸',mid+up*hi,mid+up*(hi+.88),.019,dark,8)
    for u in [Vector((1,0,0)),Vector((0,1,0))]:
        rod('風向の横軸',mid-u*.29+up*(hi+.37),mid+u*.29+up*(hi+.37),.013,dark,6)
    # 鶏の嘴、胸、尾羽、止まり木。薄い鉄板を切り抜いた外形。
    axis=(pts[1]-pts[0]).normalized()
    shape=[(-.17,.77),(-.20,.89),(-.14,.86),(-.10,.80),(-.12,.93),(-.05,.87),(-.02,.78),(.04,.76),(.083,.83),(.08,.876),(.105,.85),(.13,.886),(.14,.85),(.188,.82),(.14,.80),(.135,.72),(.09,.66),(.015,.64),(-.07,.65),(-.12,.70)]
    mesh('風見鶏の尾と胴',[mid+axis*x+up*(hi+z) for x,z in shape],[tuple(range(len(shape)))],[dark])
    # 鉄板の方位文字。東西の横桟に切り文字を据える。
    for code,off in [('E',-.27),('W',.27)]:
        origin=mid+axis*off+up*(hi+.32)
        paths=[[(0,0),(0,.085),(.045,.085)],[(0,.045),(.033,.045)],[(0,0),(.045,0)]] if code=='E' else [[(0,.085),(.017,0),(.038,.057),(.058,0),(.078,.085)]]
        for path in paths:
            for a,b in zip(path,path[1:]):
                rod('方位文字 '+code,origin+axis*a[0]+up*a[1],origin+axis*b[0]+up*b[1],.005,dark,5)
    for xx in [-.016,.04]:
        rod('風見鶏の脚',mid+axis*xx+up*(hi+.58),mid+axis*(xx+.012)+up*(hi+.67),.009,dark,6)
    guide=geom['guide'];a,b=getpts(guide['xy_m']);mid=(a+b)/2
    rod('地区案内の支柱',mid-(b-a).cross(up).normalized()*.07-up*.82,mid-(b-a).cross(up).normalized()*.07+up*guide['top_z'],.041,steel,9)
    panel('名古木宮前方面の案内',a,b,guide['bottom_z'],guide['top_z'],mat('地区の経路図','d8d8d6','local_guide.png'),alum,.035)
    if 'small_sign' in geom:
        s=geom['small_sign'];a,b=getpts(s['xy_m']);p=(a+b)/2
        axis=(b-a).normalized();fac=axis.cross(up);post=p-fac*.097
        tag=mat('道標柱の県名','252621','pref.png')
        panel('小案内の黒い角支柱',post+axis*.022+fac*.027,post-axis*.022+fac*.027,s['base_z'],.99,dark,dark,.045)
        panel('道標の神奈川県',post-axis*.019+fac*.075,post+axis*.019+fac*.075,-.35,-.13,tag,dark,.003)
        for label,file,z,vec in [('蓑毛','minoge',.96,axis),('弘法山','kobo',.77,Vector((-.965,-.262,0)))]:
            a1=post-vec*.52;b1=post-vec*.026;norm=vec.cross(up)
            skin=mat('関東ふれあいの道 '+label,'33332c',file+'.png')
            outline=[a1+vec*.060+norm*.020+up*(z-.17),b1+norm*.020+up*(z-.17),b1+norm*.020+up*z,a1+norm*.020+up*z]
            reverse=[v-norm*.041 for v in outline]
            mesh('関東ふれあいの道 '+label,outline+reverse,[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)],[skin,dark],[0,1,1,1,1,1],[[(.12,0),(1,0),(1,1),(0,1)]]*6)
            mesh('道標の反対表示 '+label,[v-norm*.001 for v in reverse],[(1,0,3,2)],[skin],uvs=[[(0,0),(.88,0),(1,1),(0,1)]])
        panel('黒と緑の小案内',a,b,s['bottom_z'],s['top_z'],mat('緑の小案内','343730','small_guide.png'),dark,.035)
    # 南側から脚の間に見える分電箱。手前に厚い戸、蝶番と取手を付ける。
    a,b=Vector((6.48,10.27,0)),Vector((7.39,10.18,0));front=(b-a).cross(up).normalized()
    boxmat=mat('分電箱の塗装','53504a')
    panel('植え込みの分電箱',a,b,.26,1.81,boxmat,boxmat,.58)
    panel('分電箱の基礎',a-.035*(b-a),b+.035*(b-a),.12,.26,steel,steel,.64)
    panel('分電箱の扉',a.lerp(b,.044)+front*.024,a.lerp(b,.956)+front*.024,.44,1.72,boxmat,dark,.03)
    p=a.lerp(b,.84)+front*.04
    rod('分電箱の取手',p+up*.65,p+up*.78,.012,steel,6)
def camera(name,xyz,heading=0,pitch=0,vfov=75,ortho=None):
    d=bpy.data.cameras.new(name);d.clip_end=1200
    o=bpy.data.objects.new(name,d);STUDIO.objects.link(o);o.location=xyz
    if ortho:
        d.type='ORTHO';d.ortho_scale=ortho;o.rotation_euler=(0,0,0)
    else:
        d.sensor_fit='VERTICAL';d.sensor_height=24;d.lens=12/math.tan(math.radians(vfov)/2)
        h,p=map(math.radians,(heading,pitch))
        o.rotation_euler=Vector((math.sin(h)*math.cos(p),math.cos(h)*math.cos(p),math.sin(p))).to_track_quat('-Z','Y').to_euler()
    return o
def studio(meta):
    world=bpy.data.worlds.new('夏の日中');SCENE.world=world;world.use_nodes=True
    tree=world.node_tree;new=tree.nodes.new;link=tree.links.new
    illum=next(n for n in tree.nodes if n.type=='BACKGROUND');illum.inputs[0].default_value=(.87,.90,1,1);illum.inputs[1].default_value=.74
    sky=new('ShaderNodeBackground');tex=new('ShaderNodeTexCoord');sep=new('ShaderNodeSeparateXYZ');link(tex.outputs['Generated'],sep.inputs[0])
    ramp=new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.63,.75,.88,1);ramp.color_ramp.elements[1].position=.75;ramp.color_ramp.elements[1].color=(.19,.39,.82,1)
    link(sep.outputs[2],ramp.inputs[0]);link(ramp.outputs[0],sky.inputs[0])
    mix=new('ShaderNodeMixShader');link(new('ShaderNodeLightPath').outputs['Is Camera Ray'],mix.inputs[0]);link(illum.outputs[0],mix.inputs[1]);link(sky.outputs[0],mix.inputs[2]);link(mix.outputs[0],next(n for n in tree.nodes if n.type=='OUTPUT_WORLD').inputs[0])
    sun=bpy.data.lights.new('日光','SUN');sun.energy=2.45;sun.angle=.036
    lamp=bpy.data.objects.new('撮影の日光',sun);STUDIO.objects.link(lamp);lamp.rotation_euler=Vector((-.35,.55,-.80)).to_track_quat('-Z','Y').to_euler()
    def planar(x,y):
        station=(x+5)*.795+(y+4.4)*.606
        grade=.02227*(x-3)+.05791*(y-6)-.51938+.28*min(1,max(0,(-station-4)/8))
        return min(3.0,max(-4.,grade))-.035
    # コース本体は別途配置される。比較専用の地面は側道下の傾斜を連続させる。
    coords=[-420,-80,*range(-50,65,3),80,420];n=len(coords)
    ground=mesh('撮影専用の地面',[(x,y,planar(x,y)) for y in coords for x in coords],[(j*n+i,j*n+i+1,j*n+i+n+1,j*n+i+n) for i in range(n-1) for j in range(n-1)],[mat('周囲の舗装','8c8985')],col=STUDIO)
    ground.hide_set(True)
    for v in meta['views']:camera('比較 '+v['key'],v['xyz_m'],v['heading'],v['pitch'],v['vfov'])
    a=meta['aerial'];camera('比較 top',[*a['center_xy'],85],ortho=a['width_m'])
    for name,head in [('北',0),('東',90),('南',180),('西',270)]:
        h=math.radians(head);camera('確認 '+name,[17+69*math.sin(h),4+69*math.cos(h),23],(head+180)%360,-15,40)
    SCENE.camera=bpy.data.objects['比較 b'];SCENE.render.engine='CYCLES';SCENE.cycles.samples=10
    SCENE.cycles.use_denoising=True;SCENE.cycles.max_bounces=3;SCENE.cycles.transparent_max_bounces=32;SCENE.render.threads_mode='AUTO'
    SCENE.view_settings.view_transform='Standard';SCENE.view_settings.exposure=.36
    SCENE.render.resolution_x=1500;SCENE.render.resolution_y=1000;SCENE.render.resolution_percentage=100
    SCENE.render.image_settings.file_format='PNG'
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d;reg.view_location=(8,5,3);reg.view_distance=48;reg.view_rotation=Vector((.45,-.85,-.32)).to_track_quat('-Z','Y')
            area.spaces.active.shading.color_type='TEXTURE';area.spaces.active.overlay.show_extras=False
def render(keys,scale,meta):
    scene=bpy.context.scene
    for key in keys:
        top=key=='top';card=key in '北東南西'
        scene.camera=bpy.data.objects[('確認 ' if card else '比較 ')+key]
        bpy.data.objects['撮影専用の地面'].hide_render=top
        scene.render.film_transparent=top
        scene.view_settings.exposure=.85 if key in ('s','n','i','t','h','m') else .36
        scene.render.resolution_x,scene.render.resolution_y=meta['aerial']['render_px'] if top else (1500,1000)
        scene.render.resolution_percentage=scale
        scene.render.filepath=str(WORK/(('render_' if scale==100 else 'draft_')+key+'.png'))
        bpy.ops.render.render(write_still=True)
def main():
    global SIGNS,STUDIO,SCENE
    p=argparse.ArgumentParser()
    p.add_argument('--render',default='');p.add_argument('--scale',type=int,default=100);p.add_argument('--study',action='store_true');p.add_argument('--render-saved',action='store_true')
    opt=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    meta=load('asset.json')
    if not opt.render_saved:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        SCENE=bpy.context.scene;SCENE.unit_settings.system='METRIC'
        SIGNS=collection('O05 看板',SCENE.collection);STUDIO=collection('比較用のカメラと照明',SCENE.collection)
        signboards(meta['signs'])
        for name in ['ground.py','buildings.py']:
            if not opt.study or (ASSET/name).exists():runpy.run_path(str(ASSET/name),run_name='__main__')
        studio(meta)
        for im in bpy.data.images:
            if im.source=='FILE' and im.filepath:
                im.pack();im.filepath='//artwork/'+Path(im.filepath).name
        if not opt.study:
            # 制作元と同じ状態から書出し時の面数を記録する。
            counts={}
            for col in SCENE.collection.children:
                if col.name.startswith('O05'):
                    count=0
                    for obj in col.all_objects:
                        if obj.type=='MESH' and not obj.hide_render:
                            obj.data.calc_loop_triangles()
                            count+=len(obj.data.loop_triangles)
                    counts[col.name]=count
            meta['game_faces']={'total':sum(counts.values()),'groups':counts,'basis':'撮影用地面を除く本体をゲーム書出し時の面に分割して集計。'}
            meta['buildings']=load('buildings.json');meta['ground']=load('ground.json')
            (ASSET/'asset.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
            bpy.context.preferences.filepaths.save_version=0
            bpy.context.preferences.filepaths.file_preview_type = "NONE"
            bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'nagoki_start_se.blend'),compress=True)
    if opt.render:render(opt.render.split(','),opt.scale,meta)
if __name__=='__main__':main()
