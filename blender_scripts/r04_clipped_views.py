"""R04 の現地・旧見本・新見本を固定条件で撮る。python3 r04_clipped_views.py all"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'export/s1_roadside'
WORK = OUT / 'work/r04_views'
REF = OUT / 'work/r04_ref'
KIT = ROOT / 'assets/landmarks/s1_roadside_kit'
# slug, 旧見本, 地点, 道路の側, 原写真上での対象中心（画幅比）, 元画像内の確認範囲
SPECS = {
    'trained_pine_0800': ('trained_pine', 800, '右', .90, (.74,.22,1,.62)),
    'trained_pine_1500': ('trained_pine', 1500, '右', .86, (.66,.19,1,.57)),
    'trained_pine_2000': ('trained_pine', 2000, '左', .14, (.045,.33,.23,.59)),
    'hedge_green_v2': ('hedge_green', 300, '左', .235, (.01,.32,.39,.59)),
    'hedge_red_v2': ('hedge_red', 3000, '左', .105, (.012,.34,.23,.61)),
    'round_shrub_v2': ('sample_01', 2000, '右', .81, (.67,.34,.99,.63)),
}
LABELS = ['段刈りの大株','曲がり枝の仕立松','浅い段の大株','緑の生け垣','赤い新芽の生け垣','庭先の丸低木']
LIGHT = (-.45, -.55, .72)
PHOTO = json.loads((OUT/'work/r02/references.json').read_text())['photos']


# 方位は撮影時の Google Maps の cbp（現地画像と同時保存したスナップショット）。
PHOTO.update({'.playwright-mcp/s1sv/sv_1500.png':{'heading_deg':31},
              '.playwright-mcp/s1sv/sv_2000.png':{'heading_deg':5}})


def photo_path(station):
    return f'.playwright-mcp/s1sv/sv_{station:04}.png'


def capture(slug, version, folder, source):
    import bpy
    from mathutils import Vector
    old, station, side, u, _ = SPECS[slug]
    output = WORK / slug
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    mesh_objects = [o for o in scene.objects if o.type == 'MESH']
    if version == 'old' and old == 'sample_01':
        mesh_objects = prepare_shrub(mesh_objects)
    info_path = folder/'models.json'
    catalog = json.loads(info_path.read_text())
    specs = catalog.get('materials') or catalog['models'][0]['materials']
    def shade(mat):
        spec = specs.get(mat.name,{})
        tree = mat.node_tree
        texture = next(n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image)
        name = spec.get('textures',{}).get('txDiffuse') or Path(texture.image.filepath).with_suffix('.dds').name
        decoded = output/(version+'_'+Path(name).stem+'.png')
        texture.image = bpy.data.images.load(str(decoded), check_existing=False)
        texture.image.alpha_mode = 'CHANNEL_PACKED'
        if version == 'new':
            # 制作元の表裏判定・切り抜き・光量を保存したまま、絵だけをDDS読み戻しに差し替える。
            return
        properties = spec.get('properties',{})
        ambient = properties.get('ksAmbient',.30)
        diffuse = properties.get('ksDiffuse',.30)
        ref = properties.get('ksAlphaRef',.30)
        is_cutout = spec.get('alpha_test',True)
        nodes, link = tree.nodes, tree.links.new
        out = next(n for n in nodes if n.type=='OUTPUT_MATERIAL')
        normal = nodes.new('ShaderNodeNewGeometry').outputs['Normal']
        dot = nodes.new('ShaderNodeVectorMath')
        dot.operation = 'DOT_PRODUCT'
        link(normal,dot.inputs[0])
        dot.inputs[1].default_value = Vector(LIGHT).normalized()
        pos = nodes.new('ShaderNodeMath')
        pos.operation = 'MAXIMUM'
        link(dot.outputs['Value'],pos.inputs[0])
        pos.inputs[1].default_value = 0
        power = nodes.new('ShaderNodeMath')
        power.operation = 'MULTIPLY_ADD'
        link(pos.outputs[0],power.inputs[0])
        power.inputs[1].default_value = diffuse
        power.inputs[2].default_value = ambient
        lit = nodes.new('ShaderNodeEmission')
        link(power.outputs[0],lit.inputs['Strength'])
        link(texture.outputs['Color'],lit.inputs['Color'])
        shader = lit.outputs[0]
        if is_cutout:
            test = nodes.new('ShaderNodeMath')
            test.operation = 'GREATER_THAN'
            link(texture.outputs['Alpha'],test.inputs[0])
            test.inputs[1].default_value = ref
            mix = nodes.new('ShaderNodeMixShader')
            link(test.outputs[0],mix.inputs[0])
            link(nodes.new('ShaderNodeBsdfTransparent').outputs[0],mix.inputs[1])
            link(shader,mix.inputs[2])
            shader = mix.outputs[0]
        link(shader,out.inputs['Surface'])
    for mat in {s.material for o in mesh_objects for s in o.material_slots if s.material}:
        shade(mat)
    points = [o.matrix_world@Vector(v) for o in mesh_objects for v in o.bound_box]
    lo = Vector([min(p[k] for p in points) for k in range(3)])
    hi = Vector([max(p[k] for p in points) for k in range(3)])
    center = (lo+hi)*.5
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 12
    scene.cycles.max_bounces = 1
    scene.cycles.transparent_max_bounces = 80
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.film_transparent = False
    world = bpy.data.worlds.new('Neutral sky')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value = (.55,.64,.70,1)
    bg.inputs[1].default_value = 1
    bpy.ops.mesh.primitive_plane_add(size=250, location=(center.x,center.y,-.004))
    ground = bpy.context.object
    ground_mat = bpy.data.materials.new('Comparison soil')
    ground_mat.use_nodes = True
    em = ground_mat.node_tree.nodes.new('ShaderNodeEmission')
    em.inputs[0].default_value = (.25,.24,.215,1)
    ground_mat.node_tree.links.new(em.outputs[0],ground_mat.node_tree.nodes.get('Material Output').inputs[0])
    ground.data.materials.append(ground_mat)
    camera = bpy.data.cameras.new('Driver')
    cam = bpy.data.objects.new('Driver',camera)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x,scene.render.resolution_y = 1024,576
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    def shoot(tag):
        scene.render.filepath = str(output/(version+'_'+tag+'.png'))
        bpy.ops.render.render(write_still=True)
    front = Vector((-1,0,0) if side=='右' else (1,0,0))
    right = Vector((front.y,-front.x,0))
    tangent = math.tan(math.radians(50))
    bearing = (front+right*(2*u-1)*tangent).normalized()
    records = {}
    for distance in ([5] if version=='old' else [5,25]):
        target = Vector((center.x,center.y if 'hedge' not in slug else lo.y,0))
        cam.location = target-bearing*distance
        cam.location.z = 1.2
        cam.rotation_euler = front.to_track_quat('-Z','Y').to_euler()
        camera.type = 'PERSP'
        camera.sensor_fit = 'HORIZONTAL'
        camera.lens = camera.sensor_width/(2*tangent)
        tag = f'd{distance:02}'
        records[tag] = dict(eye_xyz=list(cam.location),direction=list(front),target_xy=list(target[:2]),
                            distance_m=distance,height_m=1.2,azimuth_deg=PHOTO[photo_path(station)]['heading_deg'],
                            pitch_deg=0,photo_u=u,hfov_deg=100,vfov_deg=math.degrees(2*math.atan(tangent*9/16)))
        shoot(tag)
    ground.hide_render = True
    if version=='new' and slug.startswith('hedge_'):
        # 10 m 単位の接続部。正面から継ぎ目の左右1 m以上を撮る。複製は保存しない。
        copies=[]
        for source_obj in mesh_objects:
            obj=source_obj.copy()
            scene.collection.objects.link(obj)
            obj.location.x+=10
            copies.append(obj)
        span=2.70 if slug=='hedge_green_v2' else 4.15
        scene.render.resolution_x,scene.render.resolution_y=1024,768
        target=Vector((10,0,span*.375-.055))
        cam.location=target+Vector((0,-12,0))
        cam.rotation_euler=Vector((0,1,0)).to_track_quat('-Z','Y').to_euler()
        camera.type='ORTHO'
        camera.ortho_scale=span
        shoot('seam')
        for obj in copies:
            bpy.data.objects.remove(obj,do_unlink=True)
        scene.render.resolution_y=576
    for tag,xyz in dict(front=(0,-1,0),side=(1,0,0),top=(0,0,1),oblique=(-.6,-1,.45)).items():
        if version=='old' and tag!='oblique':
            continue
        direction = Vector(xyz).normalized()
        cam.location = center+direction*26
        cam.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
        camera.type = 'ORTHO'
        extent = lambda axis:sum(abs(axis[i])*(hi-lo)[i] for i in range(3))
        q = cam.rotation_euler.to_quaternion()
        camera.ortho_scale = 1.07*max(extent(q@Vector((1,0,0))),extent(q@Vector((0,1,0)))*16/9,.2)
        shoot(tag)
    (output/(version+'_cameras.json')).write_text(json.dumps(records,indent=2))


def prepare_shrub(mesh_objects):
    """単株の抽出は旧素材の制作元を読み戻す。"""
    import bmesh
    import bpy
    from mathutils import Vector
    obj = bpy.data.objects['G02_01_vegetation']
    for other in mesh_objects:
        other.hide_render = other != obj
    for other in bpy.context.scene.objects:
        if other.type=='LIGHT':
            other.hide_render=True
    seed = json.loads((ROOT/'assets/landmarks/s1_ground_kit/houselot_sample.json').read_text())[0]
    # make_shrubs() emits 3 core, 9 outer and 5 cap cards for the first positive seed.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    keep = {v for f in list(bm.faces)[:17] for v in f.verts}
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if v not in keep],context='VERTS')
    z = min(v.co.z for v in bm.verts) - .065*seed['height']+.006
    for v in bm.verts:
        v.co -= Vector((seed['x'],seed['y'],z))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    bpy.context.view_layer.update()
    return [obj]


def inspect_seam(slug, out):
    from PIL import Image
    import numpy as np
    span,height=(2.70,1.20) if slug=='hedge_green_v2' else (4.15,1.80)
    with Image.open(out/'new_seam.png') as im:
        rgb=np.asarray(im.convert('RGB'),dtype=float)
    sky=rgb[:6].mean(axis=(0,1))
    sky_pixels=np.max(abs(rgb-sky),axis=2)<12
    width=rgb.shape[1]
    pixel_m=span/width
    row=lambda z:round((span*.75-.055-z)/pixel_m)
    strip=sky_pixels[row(height):row(.02), round(width/2-.035/pixel_m):round(width/2+.035/pixel_m)]
    data=dict(x_joint_m=10,orthographic_width_m=span,examined_interval_m=[-.035,.035],
              height_range_m=[.02,height],sky_pixels=int(strip.sum()),pixels=int(strip.size),
              sky_rgb=sky.tolist())
    (out/'seam_check.json').write_text(json.dumps(data,indent=2)+'\n')


def render(slug, version):
    from PIL import Image
    out = WORK / slug
    out.mkdir(parents=True,exist_ok=True)
    old = SPECS[slug][0]
    folder = KIT/(old if version=='old' else slug)
    if old=='sample_01' and version=='old':
        folder = ROOT/'assets/landmarks/s1_ground_kit'
        source = folder/'sample_01.blend'
    else:
        source = next(folder.glob('*.blend'))
    for dds in ([folder/'textures/houselot_foliage_color.dds'] if source.name=='sample_01.blend' else folder.glob('*.dds')):
        with Image.open(dds) as im:
            im.convert('RGBA').save(out/(version+'_'+dds.stem+'.png'))
    inputs=[source,folder/'models.json']
    inputs += [folder/'textures/houselot_foliage_color.dds'] if source.name=='sample_01.blend' else sorted(folder.glob('*.dds'))
    digests={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','--python',__file__,
                    '--','capture',slug,version,str(folder),str(source)],check=True)
    if any(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=v for k,v in digests.items()):
        raise RuntimeError(f'撮影中に素材が更新されました: {slug}')
    if version=='new' and slug.startswith('hedge_'):
        inspect_seam(slug,out)
    (out/(version+'_inputs.json')).write_text(json.dumps(digests,indent=2)+'\n')


def compose(slugs):
    from PIL import Image,ImageDraw,ImageOps
    from r02_comparisons import crop_reference,font,load
    bg,fg,muted = '#19262a','#f0f3ee','#bbceca'
    cw,ch,g,pad=620,349,14,21
    w=2*pad+4*cw+3*g
    summary=Image.new('RGB',(1550,1090),bg)
    sd=ImageDraw.Draw(summary)
    sd.text((22,18),'S1　刈り込み植栽の見本',font=font(37,True),fill=fg)
    for slug in slugs:
        i=list(SPECS).index(slug)
        old,station,side,u,rect=SPECS[slug]
        sheet=Image.new('RGB',(w,1385),bg)
        draw=ImageDraw.Draw(sheet)
        work=WORK/slug
        def row(y,items):
            for j,(title,img) in enumerate(items):
                x=pad+j*(cw+g)
                draw.text((x,y),title,font=font(23,True),fill=fg)
                sheet.paste(ImageOps.pad(img,(cw,ch),color=bg,method=Image.Resampling.LANCZOS),(x,y+36))
        def shot(tag): return load(work/(tag+'.png'))
        heading=PHOTO[photo_path(station)]['heading_deg']
        picture=load(ROOT/photo_path(station))
        focus=crop_reference(picture,rect)
        xy=tuple(round(s*d) for s,d in zip(rect,picture.size*2))
        ImageDraw.Draw(picture).rectangle(xy,outline='#f7cf66',width=4)
        draw.text((pad,9),f'{i+1:02}　{LABELS[i]}　｜　{station:,} m {side}',font=font(38,True),fill=fg)
        draw.text((pad,64),f'上り・方位 {heading}°　目線 1.2 m　水平 100° × 垂直 67.7°　　距離はカメラから対象基準点までの平面距離',font=font(23),fill=muted)
        row(110,[('現地　Google ストリートビュー',picture),
                 ('G02c 旧丸株　5 m' if old=='sample_01' else 'R02 旧見本　5 m',shot('old_d05')),
                 ('新しい見本　5 m',shot('new_d05')),('新しい見本　25 m',shot('new_d25'))])
        row(517,[('現地の宅地側・個体の対応は不明 © Google' if old=='sample_01' else '現地の対象付近　拡大 © Google',focus),('ゲームの旧配置　記録画像',load(REF/f'c_{station:04}.jpg')),
                 ('旧見本　斜め・拡大',shot('old_oblique')),('新しい見本　斜め・拡大',shot('new_oblique'))])
        # 斜め像の肩を拡大し、シルエットを作る葉と、その奥の芯を同時に示す。
        detail=shot('new_oblique')
        from PIL import ImageChops
        mask=ImageChops.difference(detail,Image.new('RGB',detail.size,detail.getpixel((0,0)))).convert('L').point(lambda v:255 if v>30 else 0)
        left,top,right,bottom=mask.getbbox()
        xx=round(left+.63*(right-left))
        edge=mask.crop((xx,0,xx+1,detail.height)).getbbox()
        yy=edge[1] if edge else top
        window=min(208,right-left)
        hh=window*9//16
        xx=min(max(window//2,xx),detail.width-window//2)
        yy=min(max(hh//2,yy+hh//4),detail.height-hh//2)
        sample=detail.crop((xx-window//2,yy-hh//2,xx+window//2,yy+hh//2))
        row(926,[(cap,shot('new_'+tag)) for cap,tag in [('正面','front'),('側面','side'),('真上','top')]]+[('輪郭の拡大（斜め像の一部）',sample)])
        draw.text((pad,1333),'詳細は対象中央から 26 m の正投影。道路側の正面 −Y、側面 ＋X、真上 ＋Z。斜めは正面から左 31°・仰角 21°。各図は輪郭に合わせて拡大。',font=font(21),fill=muted)
        sheet.save(OUT/f'r04_plants_{i+1:02}.jpg',quality=93,subsampling=0)
        x=(i%3)*510+17;y=(i//3)*495+95
        sd.text((x,y),f'{i+1:02}　{LABELS[i]}',font=font(24,True),fill=fg)
        summary.paste(ImageOps.pad(focus,(495,185),color=bg),(x,y+42))
        summary.paste(ImageOps.pad(shot('new_oblique'),(495,220),color=bg),(x,y+237))
    if len(slugs)==len(SPECS):
        sd.text((1040,34),'上段は現地、下段は新しい見本',font=font(22),fill=muted)
        summary.save(OUT/'r04_plants_all.jpg',quality=93,subsampling=0)


if __name__=='__main__':
    if '--' in sys.argv:
        _,slug,version,folder,source=sys.argv[sys.argv.index('--')+1:]
        capture(slug,version,Path(folder),Path(source))
    else:
        p=argparse.ArgumentParser()
        p.add_argument('action',nargs='?',default='all',choices=['all','old','new','compose'])
        p.add_argument('slugs',nargs='*')
        opts=p.parse_args()
        slugs=opts.slugs or list(SPECS)
        for slug in slugs:
            for version in ('old','new'):
                if opts.action in ('all',version):
                    render(slug,version)
        if opts.action in ('all','compose'):
            compose(slugs)
