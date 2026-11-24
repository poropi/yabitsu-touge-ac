"""小蓑毛の石鳥居・常夜灯・石碑を、layout.json の実寸と地理配置で再生成する。"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSET = ROOT / 'assets/landmarks/kominoge_torii'
sys.path.insert(0, str(HERE))
from kominoge_torii_stones import build_stones

GROUPS = {'torii': '鳥居', 'west': '西灯籠', 'east': '東灯籠', 'monument': '北東の石碑'}
COLLECTIONS = {}
MATERIALS = {}
PARTS = {}


def material(key):
    if key in MATERIALS:
        return MATERIALS[key]
    mat = bpy.data.materials.new('小蓑毛_' + key)
    mat.use_nodes = True
    nt = mat.node_tree
    surface = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    surface.inputs['Roughness'].default_value = .91
    texture = nt.nodes.new('ShaderNodeTexImage')
    texture.image = bpy.data.images.load(str(ASSET / 'artwork' / (key + '.png')), check_existing=True)
    texture.image.pack()
    texture.image.filepath = '//artwork/' + key + '.png'
    nt.links.new(texture.outputs['Color'], surface.inputs['Base Color'])
    height = texture.outputs['Color']
    if key == 'plaque':
        relief = nt.nodes.new('ShaderNodeTexImage')
        relief.image = bpy.data.images.load(str(ASSET / 'artwork/plaque_relief.png'))
        relief.image.colorspace_settings.name = 'Non-Color'
        relief.image.pack()
        relief.image.filepath = '//artwork/plaque_relief.png'
        height = relief.outputs['Color']
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Distance'].default_value = .008 if key == 'plaque' else .002
    bump.inputs['Strength'].default_value = .8 if key == 'plaque' else .23
    nt.links.new(height, bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], surface.inputs['Normal'])
    nt.nodes.active = texture
    MATERIALS[key] = mat
    return mat


def make_mesh(group, name, vertices, faces, finish):
    label = GROUPS[group] + '_' + name
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(label, mesh)
    COLLECTIONS[group].objects.link(obj)
    part = PARTS[group]
    obj.location = (part['east'], part['north'], part['z'])
    obj.rotation_euler.z = math.radians(180 - part['yaw'])
    obj['part'] = group
    obj['component'] = name
    mesh.materials.append(material('stele' if group == 'monument' else finish))
    uv = mesh.uv_layers.new(name='StoneUV')
    # 面の向きに従い約1.4 mの範囲を原画一枚へ写す。切石同士に同じ斑点を作らない。
    phase = sum((i+1)*ord(c) for i, c in enumerate(label))
    for poly in mesh.polygons:
        axis = max(range(3), key=lambda i: abs(poly.normal[i]))
        for index in poly.loop_indices:
            x, y, z = mesh.vertices[mesh.loops[index].vertex_index].co
            u, v = ((y, z), (x, z), (x, y))[axis]
            uv.data[index].uv = (u*.74 + phase*.137, v*.74 + phase*.251)
    if name == 'roof':
        mesh.materials.append(material('dark'))
        for poly in mesh.polygons:
            if poly.normal.z < .08:
                poly.material_index = 1
    if name in ('jewel','jewel_calyx','scroll_table') or name.startswith('scroll_foot_'):
        for poly in mesh.polygons:
            poly.use_smooth = len(poly.vertices) == 4
    if group in ('west','east') and name in ('shaft','plinth_inscribed_front'):
        decorate_lantern(obj, group, name, part)
    return obj


def decorate_lantern(obj, group, name, part):
    shaft = name == 'shaft'
    if not shaft and group != 'west':
        return
    key = ('lantern_script' if group == 'west' else 'lantern_e_script') if shaft else 'donors'
    obj.data.materials.append(material(key))
    texture = next(n for n in material(key).node_tree.nodes if n.type == 'TEX_IMAGE')
    texture.extension = 'EXTEND'
    low = min(v.co.z for v in obj.data.vertices)
    high = max(v.co.z for v in obj.data.vertices)
    for poly in obj.data.polygons:
        z = (poly.center.z-low)/(high-low)
        if poly.normal.y > -.56 or (shaft and not .215 < z < .920):
            continue
        poly.material_index = 1
        for loop in poly.loop_indices:
            point = obj.data.vertices[obj.data.loops[loop].vertex_index].co
            u = .5 + point.x/(part['width'] * (.22 if shaft else .486))
            relative = (point.z-low)/(high-low)
            v = (relative-.215)/.704 if shaft else relative
            obj.data.uv_layers.active.data[loop].uv = (u,v)


def box(name, dimensions, center, finish, bevel=0):
    x, y, z = [v/2 for v in dimensions]
    verts = [(center[0]+a*x, center[1]+b*y, center[2]+c*z) for c in (-1,1)
             for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]
    faces = [(0,1,2,3),(4,5,6,7)] + [(i,(i+1)%4,(i+1)%4+4,i+4) for i in range(4)]
    obj = make_mesh('torii', name, verts, faces, finish)
    if bevel:
        mod = obj.modifiers.new('石の角取り','BEVEL')
        mod.width = bevel
        mod.segments = 1
    return obj


def join_rings(rings):
    n = len(rings[0])
    faces = [tuple(reversed(range(n)))]
    for j in range(len(rings)-1):
        for i in range(n):
            k = (i+1) % n
            faces.append((j*n+i, j*n+k, (j+1)*n+k, (j+1)*n+i))
    faces.append(tuple(range((len(rings)-1)*n, len(rings)*n)))
    return [v for ring in rings for v in ring], faces


def column(name, side, h, span, crown_span, diam, z0, z1, taper):
    rings = []
    for f in (0, 1):
        center = side*(span*(1-f)+crown_span*f)/2
        radius = diam/2*(1-(1-taper)*f)
        ring = []
        for i in range(28):
            a = -math.pi + i*math.tau/28
            ring.append((center + radius*math.sin(a), -radius*math.cos(a), z0+(z1-z0)*f))
        rings.append(ring)
    obj = make_mesh('torii',name,*join_rings(rings),'shaft_w' if side < 0 else 'shaft_e')
    mesh = obj.data
    for poly in mesh.polygons:
        if len(poly.vertices) != 4:
            continue
        poly.use_smooth = True
        segment = [i%28 for i in poly.vertices]
        seam = 27 in segment and 0 in segment
        for i in poly.loop_indices:
            vi = mesh.loops[i].vertex_index
            u = (vi%28)/28
            mesh.uv_layers.active.data[i].uv = (1 if seam and u==0 else u,(mesh.vertices[vi].co.z-z0)/(z1-z0))


def beam(name, width, section, finish):
    # 各断面は（幅方向の張出し倍率、奥行、標高、端へ向かう上反り）。
    rings = []
    for j in range(15):
        t = (j-7)/7
        rings.append([(t*width*.5*x, y, z+rise*abs(t)**2.8) for x,y,z,rise in section])
    return make_mesh('torii', name, *join_rings(rings), finish)


def bracket(name, profile, y, depth, finish):
    rings = [[(x,y+dy,z) for x,z in profile] for dy in (depth/2,-depth/2)]
    return make_mesh('torii',name,*join_rings(rings),finish)


def plaque(h, width, low, high, front):
    # 複数の枠を前へ引き出し、内側は谷を作って石面まで戻す。
    mid = (low+high)/2
    height = high-low
    def rect(w, ht, y):
        c = .012*h
        return [(x,y,mid+z) for x,z in [(-w/2+c,-ht/2),(w/2-c,-ht/2),
                (w/2,-ht/2+c),(w/2,ht/2-c),(w/2-c,ht/2),(-w/2+c,ht/2),
                (-w/2,ht/2-c),(-w/2,-ht/2+c)]]
    levels = [(1,1,front+.036*h),(1,1,front),(.84,.95,front-.008*h),
              (.76,.89,front-.016*h),(.69,.86,front-.010*h),(.62,.83,front+.001*h)]
    rings = [rect(width*w, height*ht, y) for w,ht,y in levels]
    ob = make_mesh('torii','額_彫りくぼみと題字',*join_rings(rings),'frame')
    inner = [p for p in ob.data.polygons if min(p.vertices)>=8*(len(levels)-1)][0]
    ob.data.materials.append(material('plaque'))
    inner.material_index = 1
    for i in inner.loop_indices:
        p = ob.data.vertices[ob.data.loops[i].vertex_index].co
        ob.data.uv_layers.active.data[i].uv = (.5+p.x/(width*.62), .5+(p.z-mid)/(height*.83))
    # 脇はこぶを刻んだ縁石。上下は太い巻き縁でつながる。
    for sign in (-1,1):
        profile = [(sign*width*.45, low), (sign*width*.45, high)]
        for i in range(33):
            t = 1-i/32
            scallop = (.5+.5*math.cos(8*math.pi*t))**1.2
            r = width*(.49 + .034*scallop + .012*math.cos(24*math.pi*t))
            profile.append((sign*r, low+t*height))
        bracket('額_脇の飾り縁'+str(sign),profile,front-.002*h,.035*h,'frame')
    for top in (False,True):
        z = high if top else low
        if top:
            rings = []
            for i in range(9):
                f = i/8
                x = (f-.5)*width*1.05
                variation = h*.006*(.5+.5*math.cos(7*math.pi*f))
                rings.append([(x,front+dy*h,z+dz*h+variation) for dy,dz in
                              ((.032,-.006),(.017,-.014),(-.023,-.010),(-.030,.004),
                               (-.021,.013),(.025,.012))])
            make_mesh('torii','額_上の巻き縁',*join_rings(rings),'frame')
        else:
            box('額_下の巻き縁',(width*1.06,.061*h,.026*h),
                (0,front+.004*h,z),'frame',.007*h)
    for sign in (-1,1):
        box('額_下受け'+str(sign),(.009*h,.044*h,.026*h),(sign*.30*width,front-.009*h,low+.003*h),'iron',.001*h)
    box('額_上の留め具',(.0043*h,.041*h,.029*h),(width*.12,front-.004*h,high+.004*h),'iron',.001*h)


def torii(p):
    h, width = p['height'], p['width']
    span = p.get('post_spacing', width*.602)
    top_span = p.get('post_top_spacing',span*.925)
    d = p.get('post_diameter', h*.081)
    top = p.get('shimaki_bottom',h*.851)
    nuki_lo = p.get('nuki_bottom',h*.692)
    nuki_hi = p.get('nuki_top',h*.765)
    base_h = p.get('base_height',h*.095)
    for side, name in [(-1,'西'),(1,'東')]:
        x = side*span/2
        box(name+'柱_下の礎石',(p['base_width'],p['base_width'],base_h*.46),(x,0,base_h*.23),'dark',h*.0023)
        box(name+'柱_上の礎石',(d*1.48,d*1.46,base_h*.55),(x,0,base_h*.727),'dark',h*.003)
        column(name+'柱_刻字',side,h,span,top_span,d,base_h,p.get('post_upper_z',top+.013*h)+.014*h,p.get('post_taper',.92))
        # 貫上の楔は柱を挟んで両方の先端が起きる。
        center = side*(span+(top_span-span)*.78)/2
        for out in (-1,1):
            dx=lambda a:center+out*d*a
            bracket(name+'柱_楔'+str(out),[(dx(.29),nuki_hi-.005*h),(dx(1.29),nuki_hi-.005*h),
                    (dx(1.38),nuki_hi+.032*h),(dx(1.30),nuki_hi+.036*h),
                    (dx(.75),nuki_hi+.017*h),(dx(.32),nuki_hi+.012*h)],0,d*.46,'granite')
    box('貫',(p.get('nuki_width',width*.89),h*.046,nuki_hi-nuki_lo),(0,0,(nuki_hi+nuki_lo)/2),'granite',.002*h)
    # 笠木の下の島木は一段短い。笠木の小口を斜めに落とす。
    caplow = p.get('cap_bottom', h*.901)
    caprise = p.get('cap_rise',h*.052)
    sh_rise = p.get('shimaki_rise',h*.022)
    beam('島木',width*.836,[(1,-h*.032,top,sh_rise),(1,h*.032,top,sh_rise),
         (1,h*.0325,caplow+.003*h,caprise*.68),(1,-h*.0325,caplow+.003*h,caprise*.68)],'granite')
    cap = beam('笠木',width,[(.962,-h*.037,caplow,caprise),(.962,h*.037,caplow,caprise),
         (.964,h*.038,caplow+.006*h,caprise),(.995,h*.043,h-caprise-.010*h,caprise),(1,0,h-caprise,caprise),
         (.995,-h*.043,h-caprise-.010*h,caprise),(.964,-h*.038,caplow+.006*h,caprise)],'granite')
    cap.data.materials.append(material('dripstone'))
    for poly in cap.data.polygons:
        if len(poly.vertices)==4 and set(i%7 for i in poly.vertices) in ({6,0},{1,2}):
            poly.material_index = 1
    box('額束',(h*.070,h*.044,caplow-nuki_hi),(0,0,(caplow+nuki_hi)/2),'granite',.003*h)
    existing = set(COLLECTIONS['torii'].objects)
    plaque(h,p.get('plaque_width',h*.124),p.get('plaque_bottom',nuki_lo+.017*h),
           p.get('plaque_top',h*.937),-h*.051)
    front = -h*.051
    low, high = p['plaque_bottom'], p['plaque_top']
    for ob in set(COLLECTIONS['torii'].objects)-existing:
        for v in ob.data.vertices:
            frac = (v.co.z-low)/(high-low)
            v.co.x -= .033
            base, head = p['plaque_front']
            v.co.y -= base+frac*(head-base)+front
            # 上端を押さえる金具は額の背から笠木に掛かる。
            if ob['component'] == '額_上の留め具' and v.co.y>-.50:
                v.co.y = -.19
        ob.data.update()


def read_parts(layout):
    ids = dict(torii='torii',west='lantern_west',east='lantern_east',monument='stele')
    result = {}
    for group, key in ids.items():
        row = layout['objects'][key]
        part = {f:row[f] for f in ('east','north','z','yaw')}
        part['height'] = row['height_m']
        dim = row['dimensions']
        if group == 'torii':
            fields = dict(width='beam_width_m', post_spacing='post_span_base_m',
                          post_top_spacing='post_span_top_m', post_diameter='post_diameter_m',
                          base_height='pedestal_height_m',base_width='pedestal_width_m',
                          shimaki_bottom='lower_beam_center_bottom_m', cap_bottom='cap_center_bottom_m',
                          nuki_top='nuki_top_m', nuki_bottom='nuki_bottom_m', nuki_width='nuki_width_m',
                          plaque_top='plaque_top_m',plaque_bottom='plaque_bottom_m')
            part.update({label:dim[field] for label,field in fields.items()})
            part['cap_rise'] = part['height']-dim['cap_center_top_m']
            part['plaque_width'] = dim['plaque_width_m']
            part['plaque_front'] = [dim['plaque_face_offset_bottom_m'],dim['plaque_face_offset_top_m']]
            part['post_upper_z'] = dim.get('post_top_m',part['shimaki_bottom']+.023*part['height'])
        else:
            part.update(dim,width=dim['base_width_m'],depth=dim['base_depth_m'])
        result[group] = part
    return result


def main():
    global PARTS
    layout = json.loads((ASSET / 'layout.json').read_text())
    PARTS = read_parts(layout)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    for key, name in GROUPS.items():
        coll = bpy.data.collections.new(name)
        scene.collection.children.link(coll)
        COLLECTIONS[key] = coll
    torii(PARTS['torii'])
    build_stones(PARTS, make_mesh)
    scene['座標'] = '単位m、Xは真東、Yは真北、Zは上。地理原点はlayout.json参照。'
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                space = area.spaces.active
                space.shading.color_type = 'TEXTURE'
                space.region_3d.view_rotation = Vector((-.43,1,-.20)).to_track_quat('-Z','Y')
                space.region_3d.view_location = (0,3,2.4)
                space.region_3d.view_distance = 17
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSET / 'kominoge_torii.blend'), compress=True, relative_remap=False)


if __name__ == '__main__':
    main()
