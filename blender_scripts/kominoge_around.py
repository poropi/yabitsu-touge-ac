"""小蓑毛の沿道部品を layout.json の配置で再生成する。Blender -b --python-exit-code 1 --python このファイル。"""
from pathlib import Path
import importlib
import json
import math
import sys
import bpy
from mathutils import Matrix,Vector

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/'assets/landmarks/kominoge_around'
WORK=ROOT/'export/compare/kominoge_torii/around/work'
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.dont_write_bytecode=True

def collection(name):
    c=bpy.data.collections.new(name);bpy.context.scene.collection.children.link(c);return c

def make():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene.unit_settings.system='METRIC'
    sources=json.loads((ASSET/'layout.json').read_text())
    groups={k:collection(n) for k,n in [('houses','01 家と敷地'),('roadside','02 祠・庭木・道ぎわ'),('farm','03 畑'),('sample','04 石垣の模様の見本・比較専用')]}
    for row in sources['objects']:
        module=importlib.import_module('kominoge_around_'+row['source_group'])
        before=set(bpy.data.objects);module.build(row);objects=set(bpy.data.objects)-before
        if not any(o.type=='MESH' for o in objects):raise ValueError(row['id']+' の形が空')
        bpy.context.view_layer.update()
        group=groups['sample' if row.get('preview_only') else row['source_group']]
        anchor=bpy.data.objects.new('配置_'+row['id'],None);group.objects.link(anchor)
        anchor.empty_display_type='PLAIN_AXES';anchor.empty_display_size=.15
        anchor['object_id']=row['id'];anchor['物の名前']=row['name']
        anchor.location=(row['east_m'],row['north_m'],row['ground_m'])
        anchor.rotation_euler.z=-math.radians(row['heading'])
        anchor['collision_intent']=bool(row['collision']);anchor['preview_only']=bool(row.get('preview_only'))
        for ob in objects:
            for c in list(ob.users_collection):c.objects.unlink(ob)
            group.objects.link(ob)
            if ob.parent not in objects:ob.parent=anchor
            ob['object_id']=row['id']
    for im in bpy.data.images:
        if im.source=='FILE':
            if not im.packed_file:im.pack()
            # 原画を制作元の中で開けるよう相対参照も保持。
            ab=Path(bpy.path.abspath(im.filepath))
            if ab.is_relative_to(ASSET):im.filepath='//'+str(ab.relative_to(ASSET))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                region=area.spaces.active.region_3d;region.view_distance=115;region.view_location=(2,-5,1)
                region.view_rotation=Vector((-.35,.72,-.57)).to_track_quat('-Z','Y')
                area.spaces.active.shading.color_type='MATERIAL'
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'kominoge_around.blend'),compress=True)
if __name__=='__main__':make()
