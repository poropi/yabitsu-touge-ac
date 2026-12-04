"""保存ファイルを新規Blenderで開く。形状検査とDDSの復号色による比較撮影。"""
import contextlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector, Matrix

ROOT=Path(__file__).resolve().parents[1]
KIT=ROOT/'assets/landmarks/s1_roadside_kit'
WORK=ROOT/'export/s1_roadside/work/r02'


def module_at(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inspect(slug):
    asset=json.loads((KIT/slug/'asset.json').read_text())
    scratch=WORK/slug
    blend=KIT/slug/asset['source']
    extract=module_at('r02_extract',ROOT/'assets/landmarks/s1_ground_kit/export_samples.py')
    extract.extract(blend,scratch)
    checker=module_at('r02_checker',ROOT/'.claude/skills/yabitsu-object-modeling/scripts/check_asset.py')
    old=sys.argv[:]
    sys.argv=['blender','--','--collection','GAME','--out',str(scratch/'shape.json')]
    for prefix in asset['require']:
        sys.argv+=['--require',prefix]
    try:
        with (scratch/'shape_stdout.log').open('w') as stream,contextlib.redirect_stdout(stream):
            checker.main()
    finally:
        sys.argv=old
    return asset,scratch


def studio(asset,work):
    scene=bpy.context.scene
    scene.render.engine='CYCLES'
    scene.cycles.samples=16
    scene.cycles.use_denoising=False
    scene.cycles.max_bounces=3
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.threads_mode='FIXED'
    scene.render.threads=4
    scene.view_settings.view_transform='Standard'
    world=bpy.data.worlds.new('Studio sky')
    scene.world=world
    world.use_nodes=True
    bg=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND')
    bg.inputs[0].default_value=(.68,.77,.86,1)
    bg.inputs[1].default_value=.80
    for img in list(bpy.data.images):
        if img.filepath:
            name=Path(img.filepath).stem
            img.filepath=str(work/(name+'_m0.png'))
            img.reload()
            if not img.size[0]:
                raise ValueError(name)
    sun=bpy.data.lights.new('Soft sun','SUN')
    sun.energy=2.3
    sun.angle=math.radians(15)
    light=bpy.data.objects.new('Studio sun',sun)
    scene.collection.objects.link(light)
    light.rotation_euler=Vector((.4,.65,-1)).to_track_quat('-Z','Y').to_euler()
    bpy.ops.mesh.primitive_plane_add(size=250,location=(0,0,-.006))
    ground=bpy.context.object
    grey=bpy.data.materials.new('Studio ground')
    grey.use_nodes=True
    grey_bsdf=next(n for n in grey.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    grey_bsdf.inputs['Base Color'].default_value=(.31,.30,.28,1)
    grey_bsdf.inputs['Roughness'].default_value=.95
    ground.data.materials.append(grey)
    camera=bpy.data.cameras.new('Measurement camera')
    obj=bpy.data.objects.new('Camera',camera)
    scene.collection.objects.link(obj)
    scene.camera=obj
    return scene,obj,ground


# The mount is a comparison fixture. It is excluded from all source files/exports.
MOUNT={'hedge_green':.74,'iron_white':1.0,'iron_silver':1.15,'sign_green_case':1.09,
       'sign_green_white':.72,'sign_boundary':.72}


def render(slug, asset, work, selected):
    scene,cam,ground=studio(asset,work)
    lo,hi=map(Vector,asset['bounds_m'])
    center=(lo+hi)/2
    record={}
    ground_z=-MOUNT.get(slug,0)
    ground.location.z=ground_z-.006
    support=None
    if ground_z<0:
        # 植栽地・壁天端の高さは写真からの推定。制作元には含まれない。
        bpy.ops.mesh.primitive_cube_add(size=1)
        support=bpy.context.object
        if slug=='sign_green_case':
            support.dimensions=(1.1,.14,-ground_z+hi.z+.15)
            support.location=(center.x,hi.y+.071,ground_z+support.dimensions.z/2)
        else:
            support.dimensions=(max(hi.x-lo.x,.70),max(hi.y-lo.y,.26),-ground_z)
            support.location=(center.x,center.y,ground_z/2)
        support.data.materials.append(ground.data.materials[0])
    front=Vector((0,1,0)) if asset.get('view')=='traffic' else Vector((1,0,0))
    is_right=asset['side']=='右'
    if asset['ref'].endswith('_b.png'):
        is_right=not is_right
    if is_right and asset.get('view')!='traffic':
        front=-front
    front=Matrix.Rotation(math.radians(asset.get('camera_yaw_deg',0)),3,'Z') @ front
    # 終端用の予備柱は同じモデルの始端柱だけを複製する。GAMEのデータは保存しない。
    cap=asset.get('terminal_post',{})
    if cap.get('add_at_run_end'):
        for source in list(bpy.data.collections['GAME'].objects):
            if not source.name.startswith(cap['source_prefix']):
                continue
            mesh=source.data.copy()
            bm=bmesh.new()
            bm.from_mesh(mesh)
            stop=cap['source_center_x_m']+cap['size_m'][0]*.6
            bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.x>stop],context='VERTS')
            if len(bm.faces):
                bm.to_mesh(mesh)
                end=bpy.data.objects.new('Studio end post',mesh)
                end.location.x=asset['length']-cap['source_center_x_m']-cap['end_center_inset_m']
                scene.collection.objects.link(end)
            bm.free()
    right=Vector((front.y,-front.x,0))
    tangent=math.tan(math.radians(50))
    bearing=(front+right*((2*asset['photo_u']-1)*tangent)).normalized()
    def shoot(tag):
        if not selected or tag in selected:
            scene.render.filepath=str(work/(tag+'.png'))
            bpy.ops.render.render(write_still=True)
    near_distance=5 if slug=='trained_pine' else 4
    for dist in (near_distance,25):
        for height in (1.2,2.4):
            scene.render.resolution_x,scene.render.resolution_y=960,540
            cam.data.type='PERSP'
            cam.data.sensor_fit='HORIZONTAL'
            cam.data.lens=cam.data.sensor_width/(2*tangent)
            # In front of a deep shed the target is its facade, not the centre of the roof.
            target=Vector((center.x,center.y if slug=='trained_pine' else lo.y,0))
            cam.location=target-bearing*dist
            cam.location.z=height+ground_z
            cam.rotation_euler=front.to_track_quat('-Z','Y').to_euler()
            tag=f'd{dist:02}_h{round(height*10)}'
            record[tag]=dict(camera=list(cam.location),look=list(front),ground_z=ground_z,
                eye_height_m=height,plan_distance_m=dist,target_xy=list(target[:2]),target_u=asset['photo_u'],
                horizontal_deg=100,vertical_deg=math.degrees(2*math.atan(tangent*9/16)))
            shoot(tag)
    ground.hide_render=True
    if support:
        support.hide_render=True
    for tag,direction in {'front':(0,-1,0),'rear':(0,1,0),'left':(-1,0,0),'right':(1,0,0),
                          'top':(0,0,1),'oblique':(-.65,-1,.48)}.items():
        scene.render.resolution_x,scene.render.resolution_y=640,360
        cam.data.type='ORTHO'
        direction=Vector(direction).normalized()
        cam.location=center+direction*26
        cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
        quat=cam.rotation_euler.to_quaternion()
        xaxis=quat@Vector((1,0,0))
        yaxis=quat@Vector((0,1,0))
        size=hi-lo
        extent=lambda axis:sum(abs(axis[i])*size[i] for i in range(3))
        cam.data.ortho_scale=1.13*max(extent(xaxis),extent(yaxis)*16/9,.2)
        shoot(tag)
    (work/'cameras.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    slug=args[0]
    asset,work=inspect(slug)
    render(slug,asset,work,args[1:])
