"""宮ヶ瀬北原 K03。プロジェクトのルートで blender -b -P blender_scripts/kitahara_around.py。"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Vector
import kitahara_around_houses as houses
import kitahara_around_mill as mill
import kitahara_around_yard as yard
from kitahara_around_coords import ASSET, ORIGIN, ENTRY, en, ll, placement_height


def write_json(filename, value):
    (ASSET / filename).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = 'NONE'
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    asset_rows = []
    spare = collection('04 予備・現地未配置')
    spare.hide_render = True
    spare.hide_viewport = True

    def add(ident, label, lat, lon, heading, meshes, collision, photos, notes):
        active = not ident.endswith('_unplaced')
        c = group_collection if active else spare
        x,y = en(lat,lon)
        ground = placement_height(x,y,group)
        obj = bpy.data.objects.new('配置_'+ident, None)
        c.objects.link(obj)
        obj.empty_display_size = .3
        obj.location = (x,y,ground) if active else (0,0,0)
        obj.rotation_euler.z = -math.radians(heading)
        for mesh in meshes:
            for old in list(mesh.users_collection):
                old.objects.unlink(mesh)
            c.objects.link(mesh)
            mesh.parent = obj
            mesh['object_id'] = ident
            mesh['collision_intent'] = bool(collision and active)
        bpy.context.view_layer.update()
        corners = [mesh.matrix_world @ Vector(p) for mesh in meshes for p in mesh.bound_box]
        limits = [[round(fn(p[k] for p in corners),5) for k in (0,1,2)] for fn in (min,max)]
        obj['object_id'] = ident
        asset_rows.append(dict(id=ident, name=label, group=group, placed=active, lat=lat if active else None,
             lon=lon if active else None, east_m=float(x) if active else None, north_m=float(y) if active else None,
             heading_deg=heading%360, ground_relative_m=round(ground,5) if active else None,
             base_elevation_m=round(ground+ORIGIN['altitude_m'],5) if active else None,
             height_m=round(limits[1][2]-limits[0][2],4), bounds_m=limits if active else None,
             collision=bool(collision and active), replaces=getattr(module,'REPLACES',{}).get(ident,[]),
             root=obj.name, meshes=[o.name for o in meshes], photos=photos, notes=notes))

    for group,label,module in [('mill','01 製材所',mill),('yard','02 道沿いと広場',yard),
                               ('houses','03 県道沿いと敷地裏',houses)]:
        group_collection = collection(label)
        module.build(add)
    artwork = ASSET/'textures'
    artwork.mkdir(exist_ok=True)
    files = []
    for img in bpy.data.images:
        if img.name in ('Render Result','Viewer Node'): continue
        if not img.packed_file: img.pack()
        filename = (Path(img.filepath).name if img.filepath else img.name)
        if not Path(filename).suffix: filename += '.png'
        path = artwork/filename
        raw = img.packed_file.data
        if path.exists() and path.read_bytes()!=raw and filename in files:
            raise ValueError('原画名の重複 '+filename)
        path.write_bytes(raw)
        img.filepath_raw = str(path.resolve())
        if img.packed_file:
            for packed in img.packed_files:packed.filepath=str(path.resolve())
        files.append(filename)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                view=area.spaces.active
                view.shading.color_type='MATERIAL'
                view.region_3d.view_location=(23,6,2)
                view.region_3d.view_distance=68
                view.region_3d.view_rotation=Vector((.90,.25,-.48)).to_track_quat('-Z','Y')
    write_json('layout.json',dict(origin=ORIGIN,
        axes='真東がX、真北がY、上がZ。方位はローカル+Yを真北から時計回りに回した角度。標高は現コースに合わせた推定。',
        objects=asset_rows,ground_handoff=dict(name='砂利広場の入口',owner='K02',polygon_lat_lon=[list(ll(x,y)) for x,y in ENTRY],
        notes='道路との境界から工場前へつながる平坦な砂利。比較用背景で表現。重なる地面を配置しない。'),
        existing_open_lot='gsi1148_10058', inactive_spares=[r['id'] for r in asset_rows if not r['placed']]))
    write_json('asset.json',dict(id='kitahara_around',title='宮ヶ瀬北原の製材所と交差点周辺',file='kitahara_around.blend',
        build='blender -b --factory-startup --python-exit-code 1 --python blender_scripts/kitahara_around.py',layout='layout.json',
        units='メートル',images=['textures/'+p for p in sorted(set(files))],image_source='自作の外装、葉、文字の原画。葉の原画は同じコースの蓑毛から再使用。',
        reference='export/compare/kitahara_goal/around/objects_table.md',
        limits='背面・奥行き・製材所内の作業機械と駐車車両は写真による推定。図面で未確認。接触は配置予定。',
        integration='Macの単体制作元。正式コースへ未組み込み。'))
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'kitahara_around.blend'),compress=True)
    print('制作物',len(asset_rows),'原画',len(set(files)))
if __name__=='__main__': build()
