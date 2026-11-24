"""上原入口の信号を layout.json から作る。実行は blender -b --python-exit-code 1 --python このファイル。"""
import json
import os
from math import cos, pi, radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/landmarks/s1_signal_uehara"
NAGOKI = ASSET.parent / "nagoki_start_signal/nagoki_start_signal.blend"
layout = json.loads(Path(os.getenv("UEHARA_LAYOUT", ASSET / "layout.json")).read_text())
output = Path(os.getenv("UEHARA_BLEND", ASSET / "s1_signal_uehara.blend")).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.view_settings.view_transform = 'Standard'
bpy.context.preferences.filepaths.save_version = 0
atlas = bpy.data.images.load(str(ASSET / "artwork/signal_atlas.png"))
atlas.pack()
atlas.filepath = "//artwork/signal_atlas.png"
Z = Vector((0, 0, 1))


def direction(azimuth):
    a = radians(azimuth)
    return Vector((sin(a), cos(a), 0))


def rgba(hexcode):
    values = [int(hexcode[i:i+2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in values) + (1,)


def material(name, color, metal=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba(color)
    bs = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value = mat.diffuse_color
    bs.inputs['Metallic'].default_value = metal
    bs.inputs['Roughness'].default_value = .52
    return mat, bs


zinc, _ = material("亜鉛めっき鋼管", "959a9c", .29)
case, _ = material("淡い灰白の灯器外箱", "dedfd8", .12)
metal, _ = material("取付金具", "838886", .32)
rubber, _ = material("窓のパッキン", "323839")
box_color, _ = material("灰色の制御箱", "b0b4bb", .18)
hood, hood_bs = material("庇の外板と内側", "c5c9c5", .18)
tree = hood.node_tree
sides = tree.nodes.new('ShaderNodeMixRGB')
sides.inputs[1].default_value = rgba("dcded7")
sides.inputs[2].default_value = rgba("5d5748")
tree.links.new(tree.nodes.new('ShaderNodeNewGeometry').outputs['Backfacing'], sides.inputs[0])
tree.links.new(sides.outputs[0], hood_bs.inputs['Base Color'])
printed, surf = material("自作原画・警戒帯と巻看板", "d6bf51")
tex = printed.node_tree.nodes.new('ShaderNodeTexImage')
tex.image = atlas
printed.node_tree.links.new(tex.outputs['Color'], surf.inputs['Base Color'])


def atlas_uv(box, uv):
    """画像の左上基準の矩形。外側の柄を拾わないよう端の画素中心まで。"""
    x, y, w, h = box
    u, v = uv
    return ((x + .5 + u * (w-1)) / 1024, 1 - (y + .5 + (1-v) * (h-1)) / 512)


def mesh(name, vertices, faces, mat, uvs=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.materials.append(mat)
    data.update()
    if uvs:
        layer = data.uv_layers.new(name='自作アトラス')
        for poly, points in zip(data.polygons, uvs):
            for loop, uv in zip(poly.loop_indices, points):
                layer.data[loop].uv = uv
    ob = bpy.data.objects.new(name, data)
    group.objects.link(ob)
    return ob


def rod(name, a, b, radius, mat=metal, count=6):
    a, b = Vector(a), Vector(b)
    axis = (b-a).normalized()
    side = axis.cross(Z if abs(axis.z)<.9 else Vector((1, 0, 0))).normalized()
    up = axis.cross(side)
    ring = [radius*(side*cos(i*2*pi/count) + up*sin(i*2*pi/count)) for i in range(count)]
    verts = [p + delta for p in (a,b) for delta in ring]
    faces = [(i, (i+1)%count, count+(i+1)%count, count+i) for i in range(count)]
    return mesh(name, verts, faces, mat)


def solid(name, center, az, outline, depth, mat, back_scale=1):
    n = len(outline)
    r, d = direction(az-90), direction(az)
    verts = [center + r*x*s + Z*z*s - d*t for t,s in [(0,1), (depth,back_scale)] for x,z in outline]
    faces = [tuple(range(n)),tuple(reversed(range(n,n*2)))]
    faces.extend((i, i+n, (i+1)%n+n, (i+1)%n) for i in range(n))
    return mesh(name,verts,faces,mat)


def corners(w, h, bevel):
    x, z = w/2, h/2
    return [(x-bevel,z),(-x+bevel,z),(-x,z-bevel),(-x,-z+bevel),
            (-x+bevel,-z),(x-bevel,-z),(x,-z+bevel),(x,z-bevel)]


def rounded_rectangle(w, h, radius):
    points = []
    for i,(x,z) in enumerate(((w/2-radius,h/2-radius),(-w/2+radius,h/2-radius),
                              (-w/2+radius,-h/2+radius),(w/2-radius,-h/2+radius))):
        for step in range(3):
            angle = pi/2*(i+step/2)
            points.append((x+radius*cos(angle),z+radius*sin(angle)))
    return points


def lamp(name, point, az, hue, pedestrian, group_id):
    """アトラスの下段が消灯時。シーンの灯色番号で各光学面を切り替える。"""
    index = {'green':0,'yellow':1,'red':2}[hue]
    if pedestrian:
        index = 3 if hue == 'green' else 4
    box = (128*index,128,128,128)
    mat, bs = material(name, {'red':'b53636','yellow':'dd921e','green':'479a74'}[hue])
    bs.inputs['Roughness'].default_value = .29
    bs.inputs['Coat Weight'].default_value = .27
    bs.inputs['Coat Roughness'].default_value = .17
    tree = mat.node_tree
    off, on = (tree.nodes.new('ShaderNodeTexImage') for _ in range(2))
    off.image = on.image = atlas
    offset = tree.nodes.new('ShaderNodeVectorMath')
    offset.operation = 'ADD'
    offset.inputs[1].default_value = (0, .25, 0)
    tree.links.new(tree.nodes.new('ShaderNodeTexCoord').outputs['UV'], offset.inputs[0])
    tree.links.new(offset.outputs[0], on.inputs['Vector'])
    mix = tree.nodes.new('ShaderNodeMixRGB')
    tree.links.new(off.outputs['Color'], mix.inputs[1])
    tree.links.new(on.outputs['Color'], mix.inputs[2])
    tree.links.new(mix.outputs[0], bs.inputs['Base Color'])
    tree.links.new(on.outputs['Color'], bs.inputs['Emission Color'])
    prop = 'signal_' + group_id
    if prop not in scene:
        scene[prop] = 2 if group_id=='main' else 3
        scene.id_properties_ui(prop).update(min=0, max=3, description="0 消灯・1 青・2 黄・3 赤")
    state = {'green':1, 'yellow':2, 'red':3}[hue]
    for target, value in ((mix.inputs[0],1), (bs.inputs['Emission Strength'],1.35)):
        driver = target.driver_add('default_value').driver
        var = driver.variables.new()
        var.name = 'state'
        var.type = 'SINGLE_PROP'
        tar = var.targets[0]
        tar.id_type = 'SCENE'
        tar.id = scene
        tar.data_path = f'["{prop}"]'
        driver.expression = f'{value} if state == {state} else 0'
    if pedestrian:
        shape = rounded_rectangle(.257,.255,.032)
        width = .257
    else:
        shape = [(.15*cos(i*2*pi/20), .15*sin(i*2*pi/20)) for i in range(20)]
        width = .30
    pts = [point + direction(az-90)*x + Z*z for x,z in shape]
    uv = [atlas_uv(box,(.5+x/width,.5+z/width)) for x,z in shape]
    ob = mesh(name, pts, [tuple(range(len(pts)))], mat, [uv])
    ob['group'] = group_id
    return ob


# 必要な部品の頂点だけ取り出す。名古木の標識・画像・表示ドライバは持ち込まない。
with bpy.data.libraries.load(str(NAGOKI), link=False) as (src, dst):
    dst.objects = [name for name in src.objects if name.startswith((
        '部品 信号の専用柱 柱_', '部品 歩行者縦二灯 歩灯窓_', '部品 車両横三灯 丸ひさし_V2'))]
parts = {}
for src in dst.objects:
    parts[src.name] = ([v.co.copy() for v in src.data.vertices], [tuple(p.vertices) for p in src.data.polygons])
    bpy.data.objects.remove(src)


def pole(p):
    base = Vector(p['base'])
    height = p['height']
    coords, faces = next(part for name,part in parts.items() if '専用柱' in name)
    # 元の柱は根元径0.22 m、高さ7.15 m。上原入口の細身の鋼柱に縮尺を合わせる。
    verts = [base+Vector((v.x*.84, v.y*.84, v.z*height/7.15)) for v in coords]
    mesh('柱_'+p['id'], verts, faces, zinc)
    n = 12
    verts = [base + Z*z + direction(i*360/n)*(.094-.002*z) for z in (.48,1.72) for i in range(n)]
    faces = [(i, n+i, n+(i+1)%n, (i+1)%n) for i in range(n)]
    uv = [[atlas_uv((0,256,256,256), xy) for xy in ((i/n,0),(i/n,1),((i+1)/n,1),((i+1)/n,0))] for i in range(n)]
    mesh('黄黒の帯_'+p['id'],verts,faces,printed,uv)
    rod('柱頭の継ぎ輪_'+p['id'],base+Z*(height-.065),base+Z*(height-.035),.081,metal,10)


def ped_head(code, g, center, az, foot):
    r, d = direction(az-90), direction(az)
    # 上下二灯を共通の薄い鋳物ケースで包む。側面は縦に通り、背面に向けて幅が絞られる。
    layers = [(.323,.677,.050,.019),(.334,.682,.053,.064),(.291,.635,.056,.151)]
    verts = []
    for w,h,corner,depth in layers:
        verts.extend(center+r*x+Z*z-d*depth for x,z in rounded_rectangle(w,h,corner))
    n = len(verts)//len(layers)
    faces = [tuple(range(n)),tuple(reversed(range(2*n,3*n)))]
    for k in range(2):
        faces.extend((k*n+i,(k+1)*n+i,(k+1)*n+(i+1)%n,k*n+(i+1)%n) for i in range(n))
    body = mesh('歩灯の一体筐体_'+code,verts,faces,case)
    for side in list(body.data.polygons)[2:]:
        side.use_smooth = True
    # 蓋を留める2箇所の小さな鉸具。z1_p06_190で側面に見える。
    for dz in (-.21,.105):
        q = center + r*.163 - d*.063 + Z*dz
        rod('歩灯の側面蝶番_'+code,q,q+Z*.052,.013,metal)
    for z,hue in ((.164,'red'),(-.164,'green')):
        q = center + Z*z
        coords, faces = parts['部品 歩行者縦二灯 歩灯窓_P5'+hue]
        # 名古木の角窓の押さえを一枚の枠として利用。
        rim_verts = [q+r*v.x*1.04+Z*(v.z-z)*1.03+d*.003 for v in coords]
        mesh('歩灯の窓枠_'+code+hue,rim_verts,faces,rubber)
        lamp(f'lamp_{g}_{code}_walk_{hue}',q+d*.006,az,hue,True,g)
        # 本物の角庇の側端は下に行くほどケースへ後退し、斜めからも窓を大きく見せる。
        profile = [( .123,-.079,.055),( .143,.058,.138),( .142,.105,.174),
                   ( .131,.131,.192),( .109,.141,.201),(-.109,.141,.201),
                   (-.131,.131,.192),(-.142,.105,.174),(-.143,.058,.138),(-.123,-.079,.055)]
        pts = [q+r*x+Z*y+d*(extent*t-.002) for t in (0,1) for x,y,extent in profile]
        count = len(profile)
        shell = mesh('角ひさし_'+code+hue,pts,[(i,i+1,count+i+1,count+i) for i in range(count-1)],hood)
        for face in shell.data.polygons:
            face.use_smooth = True
    anchor = center - d*.115
    for dz in (-.395,.395):
        near = Vector((foot.x,foot.y,center.z+dz))
        far = anchor + Z*dz
        # Keep the reference hardware proportions for the photo layout.
        # Where the in-game junction needs a longer span, use a wider tube.
        arm_radius = .022 if (far-near).length < 2 else .036
        rod('歩灯の上下腕_'+code, near, far, arm_radius)
        rod('歩灯の曲がり金具_'+code, far, anchor+Z*(.322 if dz>0 else -.322), .023)
        rod('歩灯の締付帯_'+code, near-Z*.014, near+Z*.014, .089, metal, 10)


def car_head(code, g, center, az, foot, vertical=False):
    r, d = direction(az-90), direction(az)
    w, h = (.396,1.131) if vertical else (1.143,.403)
    solid('車灯の連結背板_'+code,center-d*.090,az,rounded_rectangle(w,h,.132),.110,case,.964)
    for i,hue in enumerate(('green','yellow','red')):
        q = center+(Z if vertical else r)*((i-1)*.36)
        # 3灯の白い縁と三分割の厚い灯室。背面の絞りと整備蓋のふくらみ。
        solid('車灯の鋳物枠_'+code+hue,q-d*.014,az,corners(.357,.385,.078),.133,case,.94)
        if not vertical:
            solid('車灯の裏蓋_'+code+hue,q-d*.197,az,corners(.319,.30,.062),.066,case,.82)
        # ガラスがふさぐ面は作らず、外枠からレンズまでの見える縁だけを張る。
        ring = [r*cos(i*2*pi/20) + Z*sin(i*2*pi/20) for i in range(20)]
        verts = [q+v*radius-d*back for radius,back in ((.150,.001),(.160,.014)) for v in ring]
        mesh('ガラス押さえ_'+code+hue,verts,
             [(i,20+i,20+(i+1)%20,(i+1)%20) for i in range(20)],rubber)
        lamp(f'lamp_{g}_{code}_{hue}',q,az,hue,False,g)
        # 名古木の丸い庇を上原の長い丸胴に合わせる。横から見える後端の深さも取る。
        coords, faces = parts['部品 車両横三灯 丸ひさし_V2']
        verts = [q+r*((v.x+.42)*1.12)-d*(v.y*1.48)+Z*(v.z*1.095) for v in coords]
        shell = mesh('深い丸ひさし_'+code+hue,verts,faces,hood)
        for face in shell.data.polygons:
            face.use_smooth = True
    if vertical:
        # 下り正面の sig1_p30 と裏面の z1_m06_333 に見える上下二箇所の短い取付金具。
        anchor = center-d*.196
        for dz in (-.551,.551):
            far = anchor+Z*dz
            near = Vector((foot.x,foot.y,far.z))
            rod('縦車灯の取付腕_'+code,near,far,.024)
            rod('縦車灯の締付帯_'+code,near-Z*.019,near+Z*.019,.088,metal,10)
            rod('縦車灯の折曲金具_'+code,far,anchor+Z*(dz*.9),.021)
        return
    for dz in (-.112,.112):
        rod('車灯の背面桟_'+code,center-d*.264-r*.48+Z*dz,center-d*.264+r*.48+Z*dz,.019,metal)
    # 灯器側で腕は背面の取付桟まで届く。柱側の控えは途中で主腕と並行になる。
    target = center - d*.285
    attachment = target - r*.23 if (target-foot).dot(r)>0 else target+r*.23
    start = Vector((foot.x,foot.y,attachment.z+.018))
    upper = start+Z*.145 if code=='V2' else start
    lower_z = -.53 if code=='V2' else -.39
    rod('車灯の上腕_'+code,upper,attachment+Z*.07,.032)
    bend = start.lerp(attachment,.20)-Z*.12
    rod('車灯の下腕の根元_'+code,start+Z*lower_z,bend,.027)
    rod('車灯の下腕_'+code,bend,attachment-Z*.08,.025)
    if code=='V2':
        # z1_c135の黄壁の前。車道へ伸びる主腕の横揺れを止める短い横材。
        root = Vector((foot.x,foot.y,center.z-.057))
        arm = direction(344)
        tip = root+arm*.71
        rod('南東の横振れ止め',root-arm*.43,tip,.026)
        rod('振れ止めの端栓',tip-arm*.020,tip+arm*.009,.035)
        rod('振れ止めの支線',tip,upper.lerp(attachment+Z*.07,.31),.008)
        rod('振れ止めの締付帯',root-Z*.021,root+Z*.021,.088,metal,10)
    for z in (upper.z-start.z,lower_z):
        loc = start+Z*z
        rod('車灯の締付帯_'+code,loc-Z*.021,loc+Z*.021,.09,metal,10)


def equipment(p):
    base = Vector(p['base'])
    if p['id']=='SWV':
        az = 155
        face = direction(az)
        right = direction(az-90)
        center = base+face*.109+Z*1.77
        outline = corners(.205,1.02,.070)
        solid('巻看板の縁_SWV', center, az, outline,.018,case)
        face_outline = corners(.201,1.014,.068)
        verts = [center + face*.001 + right*x + Z*z for x,z in face_outline]
        uv = [atlas_uv((704,0,100,512),(.5+x/.201,.5+z/1.014)) for x,z in face_outline]
        mesh('巻看板_横断者注意',verts,[tuple(range(len(verts)))],printed,[uv])
        # 撮影点の右に回り込む制御箱と、柱に沿う細い保護管。
        q = base+right*.173+face*.060+Z*.97
        solid('制御箱_SWV',q,az,corners(.29,1.26,.014),.23,box_color)
        solid('制御箱の扉_SWV',q+face*.009,az,corners(.268,1.220,.008),.01,box_color)
        rod('制御箱の配管_SWV',base+right*.09+Z*.09,base+right*.09+Z*2.31,.014)
    # 小さい中継箱と配線留めの帯は背の高い鋼柱の上部に見える。
    if p['id'] in ('NW','SWV','SE','SWP'):
        q = base+direction(125)*.125+Z*(p['height']-.79)
        solid('柱上の中継箱_'+p['id'],q,125,corners(.095,.234,.012),.075,zinc)


asset = bpy.data.collections.new('01 上原入口の信号')
scene.collection.children.link(asset)
for p in layout['poles']:
    group = bpy.data.collections.new('柱 '+p['id'])
    asset.children.link(group)
    pole(p)
    equipment(p)
    for f in p['fixtures']:
        placement = (f['id'], f['group'], Vector(f['center']), f['azimuth'], Vector(p['base']))
        if f['kind']=='pedestrian':
            ped_head(*placement)
        else:
            car_head(*placement, vertical=f['kind']=='vehicle_vertical')

# 開いた直後は交差点全体が入る斜め上の視点にする。
bases = [Vector(p['base']) for p in layout['poles']]
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        view = area.spaces.active
        view.region_3d.view_location = sum(bases,Vector())/len(bases)+Z*2.3
        view.region_3d.view_distance = 22
        view.region_3d.view_rotation = Vector((.48,.84,-.38)).to_track_quat('-Z','Y')
        view.shading.type = 'MATERIAL'
        view.shading.color_type = 'MATERIAL'
bpy.data.orphans_purge(do_recursive=True)
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.ops.wm.save_as_mainfile(filepath=str(output),compress=True)
print(f'{sum(len(p.vertices)-2 for o in asset.all_objects for p in o.data.polygons)} triangles')
