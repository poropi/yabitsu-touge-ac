"""藤棚の6本の信号柱を組み立てる。上原入口の確定済みの筐体・光学面・柱を読み込む。"""
import json
from math import cos, pi, radians, sin
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/landmarks/s1_signal_fujidana"
UEHARA = ASSET.parent / "s1_signal_uehara"
layout = json.loads((ASSET / "layout.json").read_text())
reference = json.loads((UEHARA / "layout.json").read_text())
# G01のblendは読取元。生成物の保存先は下記の藤棚フォルダのみ。
bpy.ops.wm.open_mainfile(filepath=str(UEHARA / "s1_signal_uehara.blend"))
scene = bpy.context.scene
Z = Vector((0, 0, 1))
bpy.context.preferences.filepaths.save_version = 0


def direction(azimuth):
    a = radians(azimuth)
    return Vector((sin(a), cos(a), 0))


def pose(center, angle):
    return Matrix.Translation(Vector(center)) @ Matrix.Rotation(-radians(angle), 4, 'Z')


def keep_templates(fixture, prefixes):
    frame = pose(fixture['center'], fixture['azimuth']).inverted()
    result = []
    for ob in scene.objects:
        if fixture['id'] not in ob.name or not ob.name.startswith(prefixes):
            continue
        data = ob.data.copy()
        data.transform(frame @ ob.matrix_world)
        result.append((ob.name, data))
    return result


old_pole = reference['poles'][0]
old_car, old_ped = (next(f for f in old_pole['fixtures'] if f['id'] == code)
                    for code in ('V1', 'P1'))
cars = keep_templates(old_car, ('車灯の連結背板', '車灯の鋳物枠', '車灯の裏蓋', '深い丸ひさし',
                                'ガラス押さえ', 'lamp_'))
peds = keep_templates(old_ped, ('歩灯の一体筐体', '歩灯の窓枠', '歩灯の側面蝶番', '角ひさし', 'lamp_'))
pole_mesh = bpy.data.objects['柱_NW'].data.copy()
pole_mesh.transform(Matrix.Translation(-Vector(old_pole['base'])))
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for collection in list(bpy.data.collections):
    bpy.data.collections.remove(collection)
for mat in bpy.data.materials:
    if mat.name.startswith('lamp_'):
        mat.name = '参照_' + mat.name

original_atlas = next(im for im in bpy.data.images if im.source == 'FILE')
atlas = bpy.data.images.load(str(ASSET / 'artwork/signal_atlas.png'))
original_atlas.user_remap(atlas)
bpy.data.images.remove(original_atlas)
atlas.name = 'signal_atlas.png'
atlas.pack()
atlas.filepath = '//artwork/signal_atlas.png'
metal = bpy.data.materials['取付金具']
case = bpy.data.materials['淡い灰白の灯器外箱']
cabinet = bpy.data.materials['灰色の制御箱']
steel = bpy.data.materials['亜鉛めっき鋼管']
display = bpy.data.materials['自作原画・警戒帯と巻看板']
display.name = '自作原画・歩行者自転車専用'
pole_material = steel.copy()
pole_material.name = '灰色の先細り柱'
tree = pole_material.node_tree
bs = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
bs.inputs['Metallic'].default_value = .06
bs.inputs['Roughness'].default_value = .76
coords = tree.nodes.new('ShaderNodeTexCoord')
xyz = tree.nodes.new('ShaderNodeSeparateXYZ')
tree.links.new(coords.outputs['Generated'], xyz.inputs[0])
tone = tree.nodes.new('ShaderNodeValToRGB')
for stop, level, color in [(tone.color_ramp.elements[0], 0, (.50, .49, .45, 1)),
                           (tone.color_ramp.elements[1], 1, (.27, .24, .19, 1))]:
    stop.position = level
    stop.color = color
tone.color_ramp.elements.new(.76).color = (.43, .43, .39, 1)
tree.links.new(xyz.outputs['Z'], tone.inputs[0])
tree.links.new(tone.outputs[0], bs.inputs['Base Color'])

asset = bpy.data.collections.new('01 藤棚の信号')
scene.collection.children.link(asset)


def link(name, data):
    ob = bpy.data.objects.new(name, data)
    group.objects.link(ob)
    return ob


def mesh(name, verts, faces, material):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    data.materials.append(material)
    return link(name, data)


def tube(name, start, end, radius, material=metal, sides=8):
    start, end = Vector(start), Vector(end)
    axis = (end - start).normalized()
    side = axis.cross(Z if abs(axis.z) < .9 else Vector((1, 0, 0))).normalized()
    up = axis.cross(side)
    ring = [radius*(side*cos(i*2*pi/sides) + up*sin(i*2*pi/sides)) for i in range(sides)]
    verts = [p+r for p in (start, end) for r in ring]
    faces = [(i, (i+1)%sides, sides+(i+1)%sides, sides+i) for i in range(sides)]
    return mesh(name, verts, faces, material)


def box(name, center, az, w, h, depth, material):
    side = direction(az-90) * w/2
    face = direction(az) * depth/2
    verts = [center + side*x + face*y + Z*(h/2*z)
             for y in (1, -1) for x,z in ((-1,-1),(1,-1),(1,1),(-1,1))]
    return mesh(name, verts, [(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),
                              (2,6,7,3),(3,7,4,0)], material)


def pole_radius(height):
    fraction = min(1, max(0, height / pole['height']))
    # 下部・中段・頭部を別々に街路写真へ投影して採寸した。
    bottom, top = (.101, .071) if pole['id'] == 'SW' else (.160, .088)
    return bottom + (top-bottom) * fraction


def collar(name, z, width=.035):
    q = Vector((base.x, base.y, z))
    tube(name, q-Z*width/2, q+Z*width/2, pole_radius(z-base.z)+.006, steel, 12)


def make_pole():
    data = pole_mesh.copy()
    for vertex in data.vertices:
        q = vertex.co
        h = q.z / old_pole['height'] * pole['height']
        flat = Vector((q.x,q.y,0)).normalized()
        vertex.co = base + flat*pole_radius(h) + Z*h
    data.materials[0] = pole_material
    link('柱_'+pole['id'], data)
    # 灯器用引込みの高所小箱と上下の締付帯。写真で見える外形のみ。
    az = {'NW':191,'NE':244,'SE':297,'SW':7,'WS':325,'WN':136}[pole['id']]
    normal = direction(az)
    q = base + Z*(pole['height']-.90)
    box('柱上の中継箱_'+pole['id'], q+normal*(pole_radius(pole['height']-.90)+.055),
        az, .121, .245, .103, cabinet)
    for depth in (.34,.47,.99):
        collar('柱上の締付帯_'+pole['id'], base.z+pole['height']-depth, .033)


def optics(fixture, templates, prototype):
    code, az = fixture['id'], fixture['azimuth']
    for source_name, template in templates:
        data = template.copy()
        name = source_name.replace(prototype, code)
        if source_name.startswith('lamp_'):
            suffix = source_name.split(prototype+'_')[1]
            name = f"lamp_{fixture['group']}_{code}_{suffix}"
            mat = data.materials[0].copy()
            mat.name = name
            for curve in mat.node_tree.animation_data.drivers:
                target = curve.driver.variables[0].targets[0]
                target.id = scene
                target.data_path = '["signal_'+fixture['group']+'"]'
            data.materials[0] = mat
        elif source_name.startswith('深い丸ひさし') and code in ('V3', 'V6'):
            # z2_p06_176・z2_p06_231では枝道用の下側に長い遮光板が残る。
            # 280°の筒に、下端だけ後退させた開口を付ける。
            hue = source_name.split(prototype)[-1]
            x = {'green': .36, 'yellow': 0, 'red': -.36}[hue]
            radius = .166
            length = .48 if code == 'V3' else .51
            angles = [radians(-50 + i*280/18) for i in range(19)]
            verts = []
            for front in (False, True):
                for angle in angles:
                    z = radius*sin(angle)
                    setback = min(1, max(0, (-z-.018)/.113))
                    y = length-.19*setback if front else .008
                    verts.append((x+radius*cos(angle),y,z))
            n = len(angles)
            data.clear_geometry()
            data.from_pydata(verts, [], [(i,i+n,i+n+1,i+1) for i in range(n-1)])
            data.update()
            for face in data.polygons:
                face.use_smooth = True
        data.transform(pose(fixture['center'], az))
        data.name = name
        ob = link(name, data)
        if name.startswith('lamp_'):
            ob['group'] = fixture['group']


def walk(fixture):
    code = fixture['id']
    center = Vector(fixture['center'])
    az = fixture['azimuth']
    optics(fixture, peds, 'P1')
    anchor = center-direction(az)*.112
    for sign in (-1, 1):
        far = anchor+Z*(sign*.393)
        start = Vector((base.x,base.y,far.z))
        tube('歩灯の上下腕_'+code,start,far,.021)
        tube('歩灯の曲がり金具_'+code,far,anchor+Z*(sign*.32),.023)
        collar('歩灯の締付帯_'+code,far.z,.032)
    if code in ('P3', 'P4'):
        # 南の横断歩道の両端に札。P3は柱・庇に隠れ、青の「車」「歩」が一部見える。
        if code == 'P4':
            plate = pole['pedestrian_plate']
            plate_az = plate['azimuth']
            q = Vector(plate['center'])
            w, h = plate['width'], plate['height']
        else:
            plate_az = az
            q = center+direction(az-90)*.267-direction(az)*.04
            w, h = .19, .655
        r, d = direction(plate_az-90), direction(plate_az)
        box('歩行者自転車専用の白札_'+code,q,plate_az,w,h,.016,case)
        verts = [q+d*.0085+r*(w*.5*x)+Z*(h*.5*z) for x,z in ((-1,-1),(1,-1),(1,1),(-1,1))]
        ob = mesh('歩行者自転車専用の表示_'+code,verts,[(0,1,2,3)],display)
        uv = ob.data.uv_layers.new(name='自作アトラス')
        left = 864 if code == 'P3' else 704
        for i,(dx,y) in enumerate(((.5,486.5),(149.5,486.5),(149.5,2.5),(.5,2.5))):
            uv.data[i].uv = ((left+dx)/1024,1-y/512)
        for sign in (-1, 1):
            plate_back = q + Z*(sign*(h/2-.025)) - d*.009
            arm_end = anchor + Z*(sign*.393)
            arm_start = Vector((base.x,base.y,arm_end.z))
            span = arm_end-arm_start
            fraction = max(0,min(1,(plate_back-arm_start).dot(span)/span.length_squared))
            tube('専用札の取付金具_'+code,plate_back,arm_start+fraction*span,.012)


def back_rail(fixture):
    code = fixture['id']
    center = Vector(fixture['center'])
    az = fixture['azimuth']
    back = center-direction(az)*.278
    side = direction(az-90)
    for dz in (-.12,.12):
        tube('車灯の背面桟_'+code,back-side*.55+Z*dz,back+side*.55+Z*dz,.022)
    return back


def main_arm(code, tip):
    root = Vector((base.x,base.y,tip.z))
    v = tip-root
    top = root+Z*(.12 if v.length>1.6 else .061)
    collar('主腕の根元帯_'+code,top.z,.040)
    bottom = root-Z*(.65 if v.length>1.6 else .43)
    collar('支え腕の根元帯_'+code,bottom.z,.043)
    tube('車灯の上腕_'+code,top,tip+Z*.085,.035)
    # 下腕は根元で少し縦に立ち、車道側で上腕と平行になる。
    nodes = [bottom, bottom+v*.045+Z*.025, bottom+v*.059+Z*.14,
             bottom+v*.084+Z*.22, root+v*.76-Z*.071, tip-Z*.085]
    for a,b in zip(nodes,nodes[1:]):
        tube('車灯の下腕_'+code,a,b,.029)
    return root


def sway(code, root, tip):
    if code == 'NW':
        # 南北からの拡大で合わせた両端。斜め上へ出た端栓も見える。
        a,b = base+Vector((-.50,-.15,5.91)),base+Vector((.35,-.03,5.48))
    else:
        a,b = root+Vector((.42,.15,.43)),root+Vector((-.54,-.23,.28))
    side = (b-a).normalized()
    tube('横振れ止め_'+code,a,b,.025)
    for q in (a,b):
        tube('横振れ止めの端栓_'+code,q-side*.013,q+side*.013,.033)
        tube('腕の控え_'+code,q,tip,.006,metal,5)


def vehicles(fixtures):
    backs = {}
    for f in fixtures:
        optics(f, cars, 'V1')
        backs[f['id']] = back_rail(f)
    if pole['id'] == 'NW':
        # z2_c315では一つの上下腕が左右二方向の車灯に達する。
        center = (backs['V1']+backs['V4'])/2
        inward = (base-center)
        inward.z = 0
        tip = center+inward.normalized()*.49
        root = main_arm('V1_V4',tip)
        for f in fixtures:
            b = backs[f['id']]
            end = b+inward.normalized()*.48
            for dz in (-.085,.085):
                tube('背合わせ金具_'+f['id'],tip+Z*dz,end+Z*dz,.025)
        sway('NW',root,tip)
    else:
        for f in fixtures:
            code = f['id']
            side = direction(f['azimuth']-90)
            b = backs[code]
            if code == 'V3':
                # 枝道向け補助灯は南東柱のすぐ脇に上下2点で留まる。
                for dz in (-.12,.12):
                    q = Vector((base.x,base.y,b.z+dz))
                    tube('枝道車灯の取付腕_'+code,q,b+Z*dz,.026)
                    collar('枝道車灯の締付帯_'+code,q.z)
            else:
                tip = b+side*(.43 if (base-b).dot(side)>0 else -.43)
                root = main_arm(code,tip)
                if code == 'V2':
                    sway('SE',root,tip)


def equipment():
    if pole['id'] == 'SE':
        # 南の正面と北の側面を合わせた箱。後ろの支持金具と下から入る湾曲管が見える。
        az = 171
        face = direction(az)
        q = base+Vector((.027,-.367,1.201))
        box('制御箱_SE',q,az,.366,.85,.241,cabinet)
        box('制御箱の扉_SE',q+face*.126,az,.350,.824,.015,case)
        for dz in (-.30,.30):
            start = Vector((base.x,base.y,q.z+dz))
            collar('制御箱の固定帯_SE',start.z,.037)
            tube('制御箱の支持材_SE',start,q-face*.11+Z*dz,.035)
        for dx in (-.074,.074):
            a = q + direction(az-90)*dx - face*.057 - Z*.40
            b = a-Z*.11
            c = b-face*.055-Z*.071
            end = base+direction(az-90)*dx + face*.14+Z*.53
            for u,v in ((a,b),(b,c),(c,end)):
                tube('制御箱の保護管_SE',u,v,.022)
    elif pole['id'] == 'WN':
        az = 86
        q = base + direction(az)*.20 + Z*2.51
        box('歩灯下の小箱_WN',q,az,.25,.50,.151,cabinet)
        box('歩灯下の小箱の扉_WN',q+direction(az)*.082,az,.239,.487,.012,case)
        tip = Vector(pole['aux_arm_tip'])
        root = base + Z*5.71
        tube('先端金具の支持腕_WN',root,tip,.027)
        tube('先端金具の斜材_WN',root-Z*.59,root.lerp(tip,.54),.019)
        collar('先端金具の支持腕の締付帯_WN',root.z)
        collar('先端金具の斜材の締付帯_WN',root.z-.59)
        # 実写では吊金具よりさらに外側まで細長い管が続く。
        hanger = tip+(root-tip).normalized()*.28
        tube('先端の吊金具_WN',hanger,hanger-Z*.118,.016)
        tube('先端金具_WN',hanger-Z*.118,hanger-Z*.149,.038)


for pole in layout['poles']:
    group = bpy.data.collections.new('柱 '+pole['id'])
    asset.children.link(group)
    base = Vector(pole['base'])
    make_pole()
    equipment()
    for fixture in pole['fixtures']:
        if fixture['kind'] == 'pedestrian':
            walk(fixture)
    vehicles([f for f in pole['fixtures'] if f['kind'] == 'vehicle'])

bases = [Vector(p['base']) for p in layout['poles']]
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        view = area.spaces.active
        view.region_3d.view_location = sum(bases,Vector())/len(bases) + Z*2.3
        view.region_3d.view_rotation = Vector((-.39,.86,-.39)).to_track_quat('-Z','Y')
        view.region_3d.view_distance = 28
        view.shading.type = 'MATERIAL'
bpy.data.orphans_purge(do_recursive=True)
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.ops.wm.save_as_mainfile(filepath=str(ASSET / 's1_signal_fujidana.blend'), compress=True, relative_remap=False)
print(sum(len(p.vertices)-2 for o in asset.all_objects for p in o.data.polygons), 'triangles')
