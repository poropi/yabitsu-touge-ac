"""Blender にモデルを保存し、同じカメラと日光で新旧の切り出しを撮る。"""
import bpy
import json
import sys
import math
import os
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

ASSET=Path(__file__).resolve().parents[1]
key,out=sys.argv[sys.argv.index('--')+1:]; out=Path(out).resolve()
record=next(m for m in json.loads((ASSET/'export/models.json').read_text())['models'] if m['name']==key)
sc=bpy.context.scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
bpy.context.preferences.filepaths.save_version=0


def object_mesh(name,v,f,uv=None,normal=None):
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(v.tolist(),[],f.tolist())
    if uv is not None:
        layer=mesh.uv_layers.new()
        layer.data.foreach_set('uv',np.ascontiguousarray(uv[f],dtype=np.float32).ravel())
    if normal is not None:
        mesh.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
        mesh.normals_split_custom_set_from_vertices(normal.tolist())
    obj=bpy.data.objects.new(name,mesh);sc.collection.objects.link(obj)
    return obj


def plain_material(name,path,alpha):
    mat=bpy.data.materials.new(name);nodes=mat.node_tree.nodes
    shader=nodes.get('Principled BSDF');shader.inputs['Roughness'].default_value=.93
    shader.inputs['Specular IOR Level'].default_value=.20
    tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(path),check_existing=True)
    mat.node_tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
    if alpha:mat.node_tree.links.new(tex.outputs['Alpha'],shader.inputs['Alpha'])
    if key.startswith('near_'):
        mat.use_backface_culling=True
        threshold=nodes.new('ShaderNodeMath');threshold.operation='GREATER_THAN';threshold.inputs[1].default_value=.30
        mat.node_tree.links.new(tex.outputs['Alpha'],threshold.inputs[0])
        mat.node_tree.links.new(threshold.outputs[0],shader.inputs['Alpha'])
        mat.node_tree.links.new(tex.outputs['Color'],shader.inputs['Emission Color'])
        shader.inputs['Emission Strength'].default_value=1.34 if 'broadleaf' in key else .58
        shader.inputs['Specular IOR Level'].default_value=.02
    return mat


with bpy.data.libraries.load(str(ASSET/'m01.blend'),link=False) as (source,dest):
    dest.materials=[next(n for n in source.materials if '広葉' in n)]
broad=dest.materials[0]
for node in broad.node_tree.nodes:
    if node.type=='TEX_IMAGE':node.image.filepath='//broadleaf_summer.png'
materials=[]
for path in record['textures']:
    if path.endswith('broadleaf_summer.png'):mat=broad
    elif key.startswith('near_'):
        mat=plain_material('G1 共通の樹皮・枝葉',ASSET/'export'/path,True)
        next(n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE').image.filepath='//'+Path(path).name
    else:
        mat=plain_material('林縁の小枝・葉・竹稈',ASSET/'export'/path,True)
        nt=mat.node_tree;tex=next(n for n in nt.nodes if n.type=='TEX_IMAGE')
        tex.image.filepath='//'+Path(path).name
        sh=nt.nodes.get('Principled BSDF');sh.inputs['Specular IOR Level'].default_value=.02
        nt.links.new(tex.outputs['Color'],sh.inputs['Emission Color'])
        sh.inputs['Emission Strength'].default_value=.38 if key=='t07' or path.endswith('roadside_hedges.png') else 1.4
        if path.endswith('shuro_summer.png'):
            mat.name='シュロの掌状葉・古葉・樹皮'
            sh.inputs['Emission Strength'].default_value=.24
        threshold=nt.nodes.new('ShaderNodeMath');threshold.operation='GREATER_THAN';threshold.inputs[1].default_value=.26
        nt.links.new(tex.outputs['Alpha'],threshold.inputs[0]);nt.links.new(threshold.outputs[0],sh.inputs['Alpha'])
    if path.endswith('roadside_hedges.png'):
        # 葉の房の表裏で直射光が不連続にならないよう、焼いた陰影に少量の拡散光を足す。
        diffuse=nt.nodes.new('ShaderNodeVectorMath');diffuse.operation='SCALE'
        diffuse.inputs['Scale'].default_value=.10
        nt.links.new(tex.outputs['Color'],diffuse.inputs[0])
        nt.links.new(diffuse.outputs[0],sh.inputs['Base Color'])
        sh.inputs['Emission Strength'].default_value=1.21
    materials.append(mat)

after=[];before=[]
data=np.load(ASSET/'export'/record['npz'])
matids=np.zeros(len(data['faces']),np.int32)
for part in record['parts']:
    matids[part['face_start']:part['face_end']]=record['textures'].index(part['texture'])
for i,p in enumerate(record['individuals']):
    a,b=p['start'],p['end'];faces=data['faces'][a:b]
    used,inv=np.unique(faces,return_inverse=True);root=np.array(p['root'])
    obj=object_mesh(f'{key}_{i:03}_{p["label"]}',data['verts'][used]-root,inv.reshape(-1,3),data['uvs'][used],data['normals_blender'][used])
    obj.location=root;after.append((p['group'],obj))
    if p.get('collision'):
        obj.name=p['object_name'];obj.hide_render=True;obj.display_type='WIRE';obj.hide_set(True)
        obj['collision']=True;obj['render']=False
    for mat in materials:obj.data.materials.append(mat)
    obj.data.polygons.foreach_set('material_index',matids[a:b])
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        sp=area.spaces.active;sp.shading.color_type='TEXTURE';sp.shading.type='MATERIAL'
        visible_group=1 if key=='m18' else 0
        pts=np.vstack([p['root'] for p in record['individuals'] if p['group']==visible_group])
        sp.region_3d.view_location=Vector((*pts[:,:2].mean(0),pts[:,2].mean()+1))
        sp.region_3d.view_distance=max(8,np.ptp(pts[:,:2],axis=0).max()*1.8)
if not os.getenv('PLANT_QA_ANGLE'):
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/(key+'.blend')),relative_remap=False)
else:
    for mat in materials:
        for n in mat.node_tree.nodes:
            if n.type=='TEX_IMAGE':n.image.filepath=str(ASSET/Path(n.image.filepath).name)
# 保存後に相対参照を解決し、同じ画像を使って比較する。
for mat in materials:
    for n in mat.node_tree.nodes:
        if n.type=='TEX_IMAGE':n.image.reload()
raw=np.load(out/'before.npz')
for i,path in enumerate(raw['paths']):
    f=raw[f'f{i}'];v=raw[f'v{i}'];ids,inv=np.unique(f,return_inverse=True)
    uv=np.c_[v[ids,6],1-v[ids,7]]
    pts=v[ids,:3][:,[0,2,1]]*[1,-1,1]-record['sample_origin_blender']
    obj=object_mesh('元_'+str(i),pts,inv.reshape(-1,3),uv)
    obj.data.materials.append(plain_material(str(i),str(path),bool(raw['alpha'][i])))
    g=4 if key=='a03' and i==4 else next(j for j,indices in enumerate(record['input_groups']) if i in indices)
    before.append((g,obj))
sc.render.engine='CYCLES';sc.cycles.samples=22;sc.cycles.use_denoising=True
sc.cycles.transparent_max_bounces=32;sc.cycles.max_bounces=4
bg=sc.world.node_tree.nodes['Background'];bg.inputs[0].default_value=(.77,.84,.94,1);bg.inputs[1].default_value=.8
sun=bpy.data.lights.new('日光','SUN');sun.energy=2.7;sun.angle=math.radians(9)
so=bpy.data.objects.new('日光',sun);sc.collection.objects.link(so)
so.rotation_euler=Vector((-.56,.36,-.77)).to_track_quat('-Z','Y').to_euler()
cam=bpy.data.cameras.new('共通カメラ');co=bpy.data.objects.new('視点',cam);sc.collection.objects.link(co);sc.camera=co
sc.view_settings.view_transform='AgX'
sc.render.resolution_x=960;sc.render.resolution_y=620;sc.render.resolution_percentage=100
sc.render.threads_mode='FIXED';sc.render.threads=9
gm=bpy.data.materials.new('比較用の地面');sh=gm.node_tree.nodes.get('Principled BSDF')
sh.inputs['Base Color'].default_value=(.205,.207,.19,1);sh.inputs['Roughness'].default_value=.98
groups=record['input_groups']
if key=='m17':groups=groups+[[0,1]]
if key=='a03':groups=groups+[[4]]
for g,indices in enumerate(groups):
    if os.environ.get('P02_RENDER_GROUP') not in (None,str(g)):continue
    tree_detail=key=='m17' and g==1
    roots=np.array([p['root'] for p in (record['individuals'][:2] if tree_detail else record['individuals']) if tree_detail or p['group']==g])
    if key=='a03':
        supports=np.array(record['ground_supports'][str(1 if g==4 else g)])
        roots=supports[13:30] if g==4 else supports
    allpts=np.vstack([raw[f'v{i}'][np.unique(raw[f'f{i}']),:3] for i in indices])[:,[0,2,1]]*[1,-1,1]-record['sample_origin_blender']
    if key.startswith('m03_'):
        allpts=np.vstack((allpts,data['verts']))
    lo,hi=allpts.min(0),allpts.max(0);target=(lo+hi)*.5
    if key.startswith('near_'):target[:2]=roots[0,:2]
    # 長い植栽は列に直交する側から撮影する。
    axis=np.linalg.svd(allpts[:,:2]-target[:2],full_matrices=False)[2][0]
    direction=np.array([-axis[1],axis[0]])
    if direction@[.6,-.8]<0:direction*=-1
    if key=='m10':
        hedge=roots[:-8,:2].mean(0)-roots[-8:,:2].mean(0)
        if direction@hedge<0:direction*=-1
    if key=='a03':
        yaw=.08 if np.ptp(allpts[:,:2],axis=0).max()>20 else .26
        direction=np.cos(yaw)*direction+np.sin(yaw)*axis
    if key=='t06' and direction[0]>0:direction*=-1
    if key=='m17':
        direction=np.array([-.70710678,-.70710678])
    if key in ('t05','k05') and os.environ.get('P05_GROVE_VIEW'):
        # 林の長辺に斜めから向き、端の個体が超広角で引き伸ばされるのを避ける。
        a=math.radians(float(os.environ['P05_GROVE_VIEW']))
        direction=direction@np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
        allpts=np.vstack((allpts,data['verts']))
    qa_angle=os.getenv('PLANT_QA_ANGLE')
    if qa_angle:
        angle=math.radians(float(qa_angle))
        direction=direction@np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
        sc.render.resolution_percentage=65
        sc.cycles.samples=8
    along=(roots[:,:2]-target[:2])@direction
    cross=np.maximum(0,((roots[:,:2]-target[:2])**2).sum(1)-along**2)
    eyes=[]; distances=(9.,25.)
    for d in distances:
        keep=cross<d*d
        eyes.append(target[:2]+direction*np.max(along[keep]+np.sqrt(d*d-cross[keep])))
    if key=='t05' and os.environ.get('P05_GROVE_VIEW'):
        # 一番手前の株から距離を取る。林の中央を通る直線上で距離だけを
        # 合わせると、カメラの真横や後ろに手前の樹冠が残る方位がある。
        outer_root=roots[np.argmax(roots[:,:2]@direction),:2]
        eyes=[outer_root+direction*d for d in distances]
    site=roots.copy()
    if len(site)>2 and key!='a03':
        # 同じXY上にある裾と梢は地面の点を共有する。
        keys=np.round(site[:,:2],3);_,unique=np.unique(keys,axis=0,return_index=True)
        site=site[unique]
    def outer_z(xy):
        dist=np.linalg.norm(site[:,:2]-xy,axis=1)
        w=1/np.maximum(dist,.1)**4
        if key=='a03':
            a,b=site[:-1],site[1:]
            segments=b[:,:2]-a[:,:2]
            t=np.clip(((xy-a[:,:2])*segments).sum(1)/np.maximum(.00001,(segments**2).sum(1)),0,1)
            nearest=np.linalg.norm(a[:,:2]+t[:,None]*segments-xy,axis=1).argmin()
            return a[nearest,2]+t[nearest]*(b[nearest,2]-a[nearest,2])
        if key=='m18' and g==1:
            # 谷の両岸で高さが4 m異なる。近傍の支持点が作る斜面を根元間に通す。
            delta=site[:,:2]-xy
            A=np.c_[np.ones(len(site)),delta]
            coef=np.linalg.lstsq(A*np.sqrt(w[:,None]),site[:,2]*np.sqrt(w),rcond=None)[0]
            return np.clip(coef[0],site[:,2].min()-.3,site[:,2].max()+.3)
        return np.average(site[:,2],weights=w)
    samples=[*site,*record.get('ground_supports',{}).get(str(g),[])]
    # 株列の左右にも地面の支持点を置き、遠方の一点から伸びる細長い三角形を避ける。
    for x in np.arange(lo[0]-6,hi[0]+7,1.2):
        for y in np.arange(lo[1]-6,hi[1]+7,1.2):
            samples.append([x,y,outer_z(np.array([x,y]))])
    for xy in [*eyes,*[target[:2]+[x,y] for x in (-160,0,160) for y in (-160,0,160) if x or y]]:
        samples.append(np.r_[xy,outer_z(xy)])
    samples=np.array(samples)
    vv,_,ff,orig,_,_=delaunay_2d_cdt([Vector(v[:2]) for v in samples],[],[],0,.0001,True)
    floor=object_mesh('地面',np.array([[*q,samples[ix[0],2]-.015] for q,ix in zip(vv,orig)]),np.array(ff))
    floor.data.materials.append(gm)
    for poly in floor.data.polygons:poly.use_smooth=True
    # 近景も端の株まで入る画角を求め、遠景にも同じ焦点距離を使う。
    eye=np.r_[eyes[0],outer_z(eyes[0])+1.185]
    front=target-eye;front/=np.linalg.norm(front)
    right=np.cross(front,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,front)
    delta=allpts-eye;depth=np.maximum(.05,delta@front)
    extent=max(np.max(abs(delta@right)/depth),np.max(abs(delta@up)/depth)*960/620)
    cam.lens=min(43,16.5/extent)
    views=list(zip(('near','far'),eyes,distances))
    elevation=key=='t05' and os.environ.get('P05_GROVE_VIEW') and not qa_angle
    if elevation:
        views.append(('elevation',eyes[1],25.))
    for tag,xy,d in views:
        co.location=(*xy,outer_z(xy)-.015+1.2)
        co.rotation_euler=(Vector(target)-co.location).to_track_quat('-Z','Y').to_euler()
        if key.startswith('near_'):
            flat=np.maximum(.2,(allpts[:,:2]-xy)@(-direction))
            angles=np.arctan2(allpts[:,2]-co.location.z,flat)
            pitch=.5*(angles.min()+angles.max())
            front=np.r_[-direction*np.cos(pitch),np.sin(pitch)]
            co.rotation_euler=Vector(front).to_track_quat('-Z','Y').to_euler()
            if tag=='near':
                right=np.cross(front,[0,0,1]);right/=np.linalg.norm(right)
                up=np.cross(right,front);dd=allpts-np.array(co.location)
                depth=np.maximum(.2,dd@front)
                span=max(np.max(abs(dd@right)/depth),np.max(abs(dd@up)/depth)*960/620)
                cam.lens=min(43,16.0/span)
        if os.getenv('PLANT_LEVEL_CAMERA'):
            # 目の高さを保ち、光軸を水平にして垂直線の収束を取り除く。
            forward_xy=-direction
            if key=='t05' and os.environ.get('P05_GROVE_VIEW'):
                forward_xy=target[:2]-xy
                forward_xy/=np.linalg.norm(forward_xy)
                right=np.array([forward_xy[1],-forward_xy[0],0.])
            co.rotation_euler=Vector((*forward_xy,0.)).to_track_quat('-Z','Y').to_euler()
            flat_depth=np.maximum(.1,(allpts[:,:2]-xy)@forward_xy)
            slopes=(allpts[:,2]-co.location.z)/flat_depth
            if tag=='near':
                span=max(abs((allpts[:,:2]-xy)@right[:2]/flat_depth).max(),np.ptp(slopes)*.5*960/620)
                cam.lens=min(43,15.5/max(span,.01))
            cam.shift_y=(slopes.min()+slopes.max())*.5*cam.lens/cam.sensor_width
        if tag=='elevation':
            # 林を長辺の横から平行投影し、広角遠近の影響を受けない樹冠も示す。
            horizontal=axis/np.linalg.norm(axis)
            normal=np.array([-horizontal[1],horizontal[0]])
            if normal@[.6,-.8]<0: normal*=-1
            along=allpts[:,:2]@horizontal
            depth=allpts[:,:2]@normal
            center=horizontal*(along.max()+along.min())*.5+normal*(depth.max()+depth.min())*.5
            center_z=(allpts[:,2].min()+allpts[:,2].max())*.5
            co.location=(*list(center+normal*60),center_z)
            co.rotation_euler=Vector((*(-normal),0.)).to_track_quat('-Z','Y').to_euler()
            cam.type='ORTHO'
            cam.ortho_scale=max(np.ptp(along),np.ptp(allpts[:,2])*960/620)*1.13
            cam.shift_y=0
        if qa_angle and tag=='far':continue
        for side in (('after',) if qa_angle else ('before','after')):
            for objects,active in ((before,side=='before'),(after,side=='after')):
                for j,(idx,obj) in enumerate(objects):
                    show=j<2 if tree_detail else idx==g
                    if key=='a03' and objects is after:
                        plant=record['individuals'][j]
                        if g==4:
                            a,b=plant.get('sections',[-1,-1])
                            show=idx==1 and 13<=a<b<=29
                        show=show and not plant.get('collision',False)
                    obj.hide_render=not active or not show
            sc.render.filepath=str(out/(f'qa_{g}_{qa_angle}.png' if qa_angle else f'{g}_{tag}_{side}.png'))
            bpy.ops.render.render(write_still=True)
        print(key,g,tag,'最寄りの株まで',np.linalg.norm(roots[:,:2]-xy,axis=1).min())
    bpy.data.objects.remove(floor,do_unlink=True)
