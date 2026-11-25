"""蓑毛の住宅・外構を制作寸法から組み立てる。リポジトリのルートから blender -b -P で実行。"""
from pathlib import Path
import json
import math
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import bpy
from mathutils import Vector
from minoge_around_houses import build_house
from minoge_around_garden import build as build_garden

ROOT=HERE.parent
ASSET=ROOT/'assets/landmarks/minoge_around'
WORK=ROOT/'export/compare/minoge_bus/around/work'
LAT0,LON0=35.41571,139.2285

def collection(name):
    c=bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c

def move(ob,c):
    for old in list(ob.users_collection):old.objects.unlink(ob)
    c.objects.link(ob)

def bounds(meshes):
    coords=[ob.matrix_world@Vector(v) for ob in meshes for v in ob.bound_box]
    return [[round(fn(p[i] for p in coords),5) for i in range(3)] for fn in (min,max)]

def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.scene.unit_settings.system='METRIC'
    homes=collection('01 住宅・付属棟・境内')
    garden=collection('02 塀・柵・庭木')
    sample=collection('03 比較専用の擁壁面')
    model=json.loads((ASSET/'houses.json').read_text())
    layout=[]
    for row in model['objects']:
        obj=bpy.data.objects.new('配置_'+row['id'],None)
        homes.objects.link(obj);obj.empty_display_size=.22
        obj.location=(row['east_m'],row['north_m'],row['ground_m'])
        obj.rotation_euler.z=-math.radians(row['heading'])
        obj['object_id']=row['id']
        objects=build_house(row)
        for ob in objects:
            move(ob,homes);ob.parent=obj;ob['object_id']=row['id']
        bpy.context.view_layer.update()
        item={k:v for k,v in row.items() if k!='parts'}
        item.update(objects=[ob.name for ob in objects],category=row.get('category','建物・付属棟'),
                    bbox_en_z_m=bounds(objects))
        item['height_m']=round(item['bbox_en_z_m'][1][2]-item['bbox_en_z_m'][0][2],4)
        layout.append(item)
    info=json.loads((ASSET/'road_reference.json').read_text())
    def xy(lat,lon):
        return ((lon-LON0)*info['m_per_degree_lon'],(lat-LAT0)*info['m_per_degree_lat'])
    road=info['east_north_z']
    def road_z(lat,lon):
        x,y=xy(lat,lon)
        idx=min(range(len(road)),key=lambda i:(x-road[i][0])**2+(y-road[i][1])**2)
        best=(float('inf'),road[idx][2])
        for i in range(max(0,idx-1),min(len(road)-1,idx+1)):
            ax,ay,az=road[i];bx,by,bz=road[i+1];dx=bx-ax;dy=by-ay
            t=max(0,min(1,((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy)))
            best=min(best,((x-ax-t*dx)**2+(y-ay-t*dy)**2,az+t*(bz-az)))
        return best[1]
    for r in build_garden(xy,road_z):
        ob=bpy.data.objects[r['object']];move(ob,sample if r['preview_only'] else garden)
        bpy.context.view_layer.update()
        r.update(source_group='garden',heading=r['yaw_deg'],ground_m=r['base_z_m'],
                 east_m=round(ob.location.x,5),north_m=round(ob.location.y,5),objects=[ob.name],
                 replaces=r['replace_ids'],source_photos=r['photos'].split('・'),bbox_en_z_m=bounds([ob]))
        layout.append(r)
    for ob in bpy.data.objects:
        if ob.get('object_id'):
            row=next(r for r in layout if r['id']==ob['object_id'])
            ob['collision_intent']=row['collision'];ob['preview_only']=row['preview_only']
    for m in bpy.data.materials:
        if m.name.startswith('t03_house_'):m.name='M03住宅_'+m.name.removeprefix('t03_house_')
    for im in bpy.data.images:
        if im.source=='FILE':
            ab=Path(bpy.path.abspath(im.filepath))
            if not im.packed_file:im.pack()
            im.filepath='//'+ab.relative_to(ASSET).as_posix()
    bpy.context.view_layer.update()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                sp=area.spaces.active
                sp.region_3d.view_location=(-22,-16,2)
                sp.region_3d.view_distance=155
                sp.region_3d.view_rotation=Vector((-.40,.65,-.55)).to_track_quat('-Z','Y')
                sp.shading.color_type='MATERIAL'
    out=dict(origin={'lat':LAT0,'lon':LON0,'elevation_m':info['z0']},
             axes='X 真東、Y 真北、Z 上。方位はローカル+Yが向く真北から時計回りの角度（度）。',
             vertical_reference='原点の地理院標高からの比高。敷地高は写真と標高からの推定。',
             objects=layout,assessed_without_mesh=model['assessed_without_mesh'])
    (ASSET/'layout.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'minoge_around.blend'),compress=True)
if __name__=='__main__':main()
