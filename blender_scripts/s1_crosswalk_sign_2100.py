"""S1 約2,105 mの横断歩道標識。プロジェクト直下で blender -b --python-exit-code 1 --python このファイル。"""
import json
from math import cos, pi, radians, sin
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/s1_crosswalk_sign_2100'
SOURCE = ASSET.parent / 'nagoki_start_signal/nagoki_start_signal.blend'
layout = json.loads((ASSET / 'layout.json').read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
Z = Vector((0, 0, 1))

def collection(name, parent):
    item = bpy.data.collections.new(name)
    parent.children.link(item)
    return item

asset = collection('01 約2105m 横断歩道の標識', scene.collection)
with bpy.data.libraries.load(str(SOURCE), link=False) as (src, dst):
    dst.collections = ['部品 標識 crosswalk']
library = dst.collections[0]
template = next(o.data.copy() for o in library.objects if '裏桟' not in o.name)
template.materials.clear()
bpy.data.collections.remove(library)
# 未配置の原型を除き、写真・他地点の材質を同梱しない。

def direction(az):
    a = radians(az)
    return Vector((sin(a), cos(a), 0))

def surface(name, color, metal=0.0):
    mat = bpy.data.materials.new(name)
    rgb = [int(color[i:i+2], 16)/255 for i in (0, 2, 4)]
    mat.diffuse_color = tuple(((x+.055)/1.055)**2.4 if x>.04045 else x/12.92 for x in rgb)+(1,)
    mat.use_nodes = True
    bs = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value = mat.diffuse_color
    bs.inputs['Metallic'].default_value = metal
    bs.inputs['Roughness'].default_value = .65
    return mat

brown = surface('濃褐色の鋼管','575150',.2)
collar_m = surface('腕の継手','484646',.24)
base_m = surface('根元の塗膜','464448',.16)
white = surface('白塗装の支柱','deded8',.12)
silver = surface('標識板の素地','a4a5a3',.25)
rail = surface('取付金具','92918a',.32)
amber = surface('札の黄橙色','dfa251')
strap = surface('結束帯','554f49')
art = surface('横断歩道と注意札の自作原画','f1eee4')
im = bpy.data.images.load(str(ASSET / 'artwork/crosswalk_atlas.png'))
im.pack()
node = art.node_tree.nodes.new('ShaderNodeTexImage')
node.image = im
bs = next(n for n in art.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
art.node_tree.links.new(node.outputs['Color'], bs.inputs['Base Color'])

def place(name, data):
    ob = bpy.data.objects.new(name, data)
    group.objects.link(ob)
    return ob

def mesh(name, vertices, faces, materials):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    for m in materials:
        data.materials.append(m)
    return place(name, data)

def tube(name, start, end, radius, material, end_radius=None, sides=12):
    start, end = Vector(start), Vector(end)
    axis = (end-start).normalized()
    u = axis.cross(Z if abs(axis.z)<.9 else Vector((1,0,0))).normalized()
    v = axis.cross(u)
    ring = [u*cos(2*pi*i/sides)+v*sin(2*pi*i/sides) for i in range(sides)]
    verts = [start+t*radius for t in ring]+[end+t*(end_radius or radius) for t in ring]
    faces = [tuple(reversed(range(sides))),tuple(range(sides,2*sides))]
    faces += [(i,(i+1)%sides,(i+1)%sides+sides,i+sides) for i in range(sides)]
    ob = mesh(name,verts,faces,[material])
    for face in list(ob.data.polygons)[2:]:
        face.use_smooth=True
    return ob

def atlas_uv(uv, rect, flip=False):
    x,y,w,h = rect
    return ((x+w*(1-uv[0] if flip else uv[0]))/1024, 1-(y+h*(1-uv[1]))/1024)

def box(name, center, az, w, h, depth, material, image_rect=None, tilt=0):
    r,n = direction(az-90),direction(az)
    rot = Matrix.Rotation(radians(tilt),3,n)
    r,up = rot@r,rot@Z
    corners = [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
    verts = [center+r*x*w+up*z*h+n*d for d in (depth/2,-depth/2) for x,z in corners]
    ob=mesh(name,verts,[(0,1,2,3),(7,6,5,4)]+[(i,i+4,(i+1)%4+4,(i+1)%4) for i in range(4)],[material])
    if image_rect:
        ob.data.materials.append(art)
        ob.data.polygons[0].material_index=1
        uv=ob.data.uv_layers.new(name='原画')
        for i,(x,z) in zip(ob.data.polygons[0].loop_indices,corners):
            uv.data[i].uv=atlas_uv((x+.5,z+.5),image_rect)
    return ob

def board(f, mount):
    key=f['id']; w,h=f['width'],f['height']
    az=f['azimuth']; n,r=direction(az),direction(az-90)
    center=Vector(f['center'])
    # 名古木の板の五角形とUVを基に、現地の巻き縁に合わせ各角を丸める。
    polygon=template.polygons[0]
    corners=[]
    for i in polygon.vertices:
        co=template.vertices[i].co
        corners.append(Vector((co.x/.6,co.z/.6)))
    rim=[]
    for i,p in enumerate(corners):
        cut=.049 if p.y>.45 else .022
        a=p+(corners[i-1]-p).normalized()*cut
        b=p+(corners[(i+1)%len(corners)]-p).normalized()*cut
        for t in (0,.25,.5,.75,1):
            rim.append((1-t)**2*a+2*t*(1-t)*p+t*t*b)
    count=len(rim)
    verts=[center+r*(p.x*w)+Z*(p.y*h)-n*d for d in (0,.0105) for p in rim]
    faces=[tuple(range(count)),tuple(reversed(range(count,2*count)))]
    faces.extend((i,i+count,(i+1)%count+count,(i+1)%count) for i in range(count))
    ob=mesh('五角形_'+key,verts,faces,[art,silver])
    data=ob.data
    for poly in list(data.polygons)[1:]:
        poly.material_index=1
    uv=data.uv_layers.new(name='原画')
    tiles={'U':(0,0),'D':(410,0),'W':(0,460),'E':(410,460),'R':(410,460)}
    for i,p in zip(data.polygons[0].loop_indices,rim):
        uv.data[i].uv=atlas_uv((p.x+.5,p.y+.5),(*tiles[key],400,450),key=='D')
    ob['正面方位']=az
    for j,offset in enumerate((-.26,.09)):
        back=center-n*.021+Z*(offset*h)
        box('裏桟_'+key+str(j),back,az,w*(.74 if j==0 else .44),.025,.023,rail)
        foot=Vector((mount.x,mount.y,back.z))
        tube('留め金_'+key+str(j),foot,back-n*.012,.017,rail,sides=8)
    return center

def notice(key, base, z, az, w, h, tilt=0, rect=None):
    n=direction(az)
    center=base+Z*z+n*.058
    box('補助札_'+key,center,az,w,h,.012,silver,rect,tilt)
    for offs in [-.30,.30]:
        p=base+Z*(z+offs*h)
        tube('札の帯_'+key,p-Z*.009,p+Z*.009,.045,strap,sides=10)

for row in layout['poles']:
    key=row['id']
    group=collection(key+' '+row['label'],asset)
    base=Vector(row['base']); height=row['height']
    if key=='H':
        tube('支柱_H',base,base+Z*height,.108,brown,.080,16)
        tube('根元_H',base,base+Z*.62,.110,base_m,.106,16)
        tip=Vector(row['arm_tip'])
        root=Vector((base.x,base.y,tip.z))
        axis=(tip-root).normalized()
        tube('水平腕_H',root-axis*.20,tip,.071,brown,.052)
        tube('腕の継手_H',root+axis*.10,root+axis*.27,.104,collar_m,.088)
        tube('腕の口金_H',root+axis*.245,root+axis*.32,.089,collar_m,.072)
        for delta in [-.078,.078]:
            p=root+Z*delta
            tube('柱の取付帯_H',p-Z*.018,p+Z*.018,.088,collar_m)
        for f in row['fixtures']:
            center=Vector(f['center'])
            mount=center-direction(f['azimuth'])*.058
            tube('腕先の横つなぎ_'+f['id'],tip,Vector((mount.x,mount.y,tip.z)),.037,rail)
            tube('腕先の縦金具_'+f['id'],mount-Z*(.46 if f['id']=='U' else .30),mount+Z*.13,.025,rail)
            board(f,mount)
    else:
        f=row['fixtures'][0]
        # 白管の頭は五角形の頂点より下に収まり、銀色の裏板から一部見える。
        top=height-.016
        tube('支柱_'+key,base,base+Z*top,.037,white,.031)
        tube('柱端_'+key,base+Z*top,base+Z*(top+.016),.031,rail)
        board(f,base)
        plate=row['notice']
        rect={'W':(828,0,186,248),'E':(828,266,186,248),'R':None}[key]
        notice(key,base,plate['center_height'],plate['azimuth'],plate['width'],
               plate['height'],plate['tilt'],rect)
        if key=='E':
            box('縦札_E',base+Z*1.33+direction(138)*.045,138,.095,.59,.014,amber)
        if key=='R':
            az=plate['azimuth']
            box('縦札の表_R',base+Z*plate['center_height']+direction(az)*.066,az,
                plate['width']-.010,plate['height']-.012,.004,amber,tilt=plate['tilt'])

bpy.data.meshes.remove(template)
bpy.data.orphans_purge(do_recursive=True)
im.filepath='//artwork/crosswalk_atlas.png'
scene.view_settings.view_transform='Standard'
for a in bpy.context.screen.areas:
    if a.type=='VIEW_3D':
        view=a.spaces.active
        view.region_3d.view_location=(2,6,2.5)
        view.region_3d.view_rotation=Vector((-.19,1,-.25)).to_track_quat('-Z','Y')
        view.region_3d.view_distance=25
        view.shading.color_type='TEXTURE'
bpy.context.preferences.filepaths.save_version=0
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.ops.wm.save_as_mainfile(filepath=str(ASSET/'s1_crosswalk_sign_2100.blend'),compress=True)
