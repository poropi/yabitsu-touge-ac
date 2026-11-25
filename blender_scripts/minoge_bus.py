"""蓑毛の施設群と、原点で独立した路線バスを組み立てる。プロジェクト直下から実行。"""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Euler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSET = ROOT / "assets/landmarks/minoge_bus"
sys.path.insert(0, str(HERE))
import minoge_bus_stone
import minoge_bus_terminal
import minoge_bus_vehicle


def build_group(scene, title, make):
    before = set(bpy.data.objects)
    make()
    group = bpy.data.collections.new(title)
    scene.collection.children.link(group)
    for obj in set(bpy.data.objects) - before:
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        group.objects.link(obj)
    return [o for o in group.objects if not o.parent]


def main():
    (ROOT / "export/compare/minoge_bus/facilities/work").mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.name = "蓑毛　折り返し場から大日堂まで"
    roots = build_group(scene, "折り返し場の施設", minoge_bus_terminal.build)
    roots += build_group(scene, "石造物・蓑毛橋・寺の入口", minoge_bus_stone.build)
    layout = ASSET / "layout.json"
    if layout.exists() and '--raw' not in sys.argv:
        rows = {r['id']:r for r in json.loads(layout.read_text())['objects']}
        assert set(rows) == {o.name for o in roots} | {'kanachu_bus'}
        for o in roots:
            o.location = rows[o.name]['root_enu_m']
            o.rotation_euler = rows[o.name]['root_rotation_xyz_rad']
            o.scale = rows[o.name]['root_scale']
            o['名称'] = rows[o.name]['name_ja']
    bus = bpy.data.scenes.new("神奈中バス　車両単体")
    bus_roots = build_group(bus, "神奈中バス　原点", minoge_bus_vehicle.build)
    assert len(bus_roots) == 1 and bus_roots[0].name == 'kanachu_bus'
    for s in (scene,bus):
        s.unit_settings.system = 'METRIC'
    for im in bpy.data.images:
        if im.source == 'FILE' and im.users:
            im.pack()
            source = Path(bpy.path.abspath(im.filepath)).resolve()
            im.filepath = '//' + source.relative_to(ASSET.resolve()).as_posix() if source.is_relative_to(ASSET.resolve()) else '//artwork/' + source.name
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            area.spaces.active.region_3d.view_distance = 66
            area.spaces.active.region_3d.view_location = (-19,11,2)
            area.spaces.active.region_3d.view_rotation = Euler((.99,0,.88)).to_quaternion()
            area.spaces.active.shading.color_type = 'TEXTURE'
    output = ROOT/'export/compare/minoge_bus/facilities/work/m01_raw.blend' if '--raw' in sys.argv else ASSET/'minoge_bus.blend'
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(output),compress=True,relative_remap=False)


if __name__ == '__main__':
    main()
