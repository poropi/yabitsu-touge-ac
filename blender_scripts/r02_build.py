"""Blender単体制作。写真とコースを読み込まず、原点の見本と自作材質を保存する。"""
import csv
import importlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPTS=Path(__file__).resolve().parent
ROOT=SCRIPTS.parent
sys.path.insert(0,str(SCRIPTS))
KIT=ROOT/'assets/landmarks/s1_roadside_kit'
WORK=ROOT/'export/s1_roadside/work/r02'
BOX_FACES=((3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


class Builder:
    def __init__(self):
        self.palette={}
        self.parts=defaultdict(lambda:([],[],[]))

    def mat(self,name,rgb,style='paint'):
        item=dict(name=name,rgb=list(rgb),style=style)
        if name in self.palette and item!=self.palette[name]:
            raise ValueError(name)
        self.palette[name]=item
        return name

    def mesh(self,name,verts,faces,material,uvs=None):
        vertices,polygons,coords=self.parts[name,material]
        first=len(vertices)
        vertices.extend(tuple(p) for p in verts)
        for i,f in enumerate(faces):
            polygons.append(tuple(first+j for j in f))
            coords.append(uvs[i] if uvs is not None else None)

    def box(self,name,center,size,material):
        c=Vector(center)
        x,y,z=(v/2 for v in size)
        self.mesh(name,[c+Vector(p) for p in [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
                    (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]],BOX_FACES,material)

    def beam(self,name,start,end,width,depth,material):
        p,q=Vector(start),Vector(end)
        axis=(q-p).normalized()
        across=Vector((0,0,1)).cross(axis)
        if across.length<.001:
            across=Vector((1,0,0))
        across.normalize()
        up=axis.cross(across).normalized()
        profile=[across*(w*width/2)+up*(h*depth/2) for w,h in ((-1,-1),(1,-1),(1,1),(-1,1))]
        self.mesh(name,[center+v for center in (p,q) for v in profile],BOX_FACES,material)

    def rod(self,name,start,end,radius,material,sides=8):
        p,q=Vector(start),Vector(end)
        axis=(q-p).normalized()
        across=axis.orthogonal().normalized()
        second=axis.cross(across)
        ring=[radius*(across*math.cos(i*math.tau/sides)+second*math.sin(i*math.tau/sides)) for i in range(sides)]
        faces=[tuple(reversed(range(sides))),tuple(range(sides,2*sides))]
        faces.extend((i,(i+1)%sides,(i+1)%sides+sides,i+sides) for i in range(sides))
        self.mesh(name,[c+v for c in (p,q) for v in ring],faces,material)


def make_material(slug,key,path,category):
    name='R02_'+slug+'_'+category
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    tree=mat.node_tree
    shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    tex=tree.nodes.new('ShaderNodeTexImage')
    tex.image=bpy.data.images.load(str(path),check_existing=True)
    tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
    wire=key!='surface'
    gloss=category=='metal'
    shader.inputs['Roughness'].default_value=.48 if gloss else .86
    if wire:
        test=tree.nodes.new('ShaderNodeMath')
        test.operation='GREATER_THAN'
        test.inputs[1].default_value=.38
        tree.links.new(tex.outputs['Alpha'],test.inputs[0])
        tree.links.new(test.outputs[0],shader.inputs['Alpha'])
    props={'ksAmbient':.5,'ksDiffuse':.6,'ksSpecular':.17 if gloss else .035,'ksSpecularEXP':24 if gloss else 10}
    if wire:
        props['ksAlphaRef']=.38
    mat['ac_spec']=json.dumps(dict(shader='ksPerPixelAT' if wire else 'ksPerPixel',
        two_sided=wire,alpha_test=wire,properties=props,textures={'txDiffuse':path.with_suffix('.dds').name}))
    return mat


def bake_geometry(builder,slug,folder,work):
    palette=list(builder.palette.values())
    write(work/'palette.json',palette)
    subprocess.run([str(ROOT/'.venv/bin/python'),str(SCRIPTS/'r02_materials.py'),str(folder),
                    slug,str(work/'palette.json'),str(work)],check=True)
    maps=json.loads((work/'textures.json').read_text())
    cols,rows=maps['columns'],maps['rows']
    opaque=[p['name'] for p in palette if p['style']!='mesh' and not p['style'].endswith('_spray')]
    indices={p['name']:i for i,p in enumerate(palette)}
    mats={}
    game=bpy.data.collections.new('GAME')
    bpy.context.scene.collection.children.link(game)
    for (name,swatch),(verts,faces,coords) in builder.parts.items():
        style=builder.palette[swatch]['style']
        wire=style=='mesh' or style.endswith('_spray')
        key=('wire_' if style=='mesh' else 'spray_')+str(indices[swatch]) if wire else 'surface'
        category=key if wire else ('metal' if style=='metal' else 'matte')
        if category not in mats:
            mats[category]=make_material(slug,key,folder/maps['images'][key]['png'],category)
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(verts,[],faces)
        mesh.update()
        layer=mesh.uv_layers.new(name='UVMap')
        obj=bpy.data.objects.new(name,mesh)
        game.objects.link(obj)
        obj.data.materials.append(mats[category])
        if not wire:
            tile=opaque.index(swatch)
            col,row=tile%cols,tile//cols
        for p,face,supplied in zip(mesh.polygons,faces,coords,strict=True):
            uv=supplied
            if uv is None:
                # Per-face planar projection with a 2px inset isolates the atlas colours at the edges.
                axis=max(range(3),key=lambda i:abs(p.normal[i]))
                a,b=((1,2),(0,2),(0,1))[axis]
                ps=[verts[j] for j in face]
                lo=[min(v[i] for v in ps) for i in (a,b)]
                span=[max(.24,max(v[i] for v in ps)-l) for i,l in zip((a,b),lo)]
                uv=[((v[a]-lo[0])/span[0],(v[b]-lo[1])/span[1]) for v in ps]
            for loop,(u,v) in zip(p.loop_indices,uv,strict=True):
                if not wire:
                    u=(col+.045+.91*u)/cols
                    v=(rows-row-1+.045+.91*v)/rows
                layer.data[loop].uv=(u,v)
    # 樹冠の同じ位置にある角の法線を、色タイルの境界をまたいで共有する。
    crowns=[o.data for o in game.objects if o.name.startswith('Crown')]
    normal_sums=defaultdict(lambda:Vector((0,0,0)))
    for mesh in crowns:
        for poly in mesh.polygons:
            for j in poly.vertices:
                normal_sums[tuple(mesh.vertices[j].co)]+=poly.normal*poly.area
            poly.use_smooth=True
    for mesh in crowns:
        normals=[normal_sums[tuple(v.co)].normalized() for v in mesh.vertices]
        mesh.normals_split_custom_set_from_vertices(normals)
    return maps


def build(module,slug,inventory):
    spec=module.SPECS[slug]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.scene.unit_settings.system='METRIC'
    work,folder=WORK/slug,KIT/slug
    for path in (work,folder):
        path.mkdir(exist_ok=True,parents=True)
    builder=Builder()
    module.build(slug,builder)
    maps=bake_geometry(builder,slug,folder,work)
    bpy.context.view_layer.update()
    points=[v.co for obj in bpy.data.collections['GAME'].objects for v in obj.data.vertices]
    bounds=[[fn(p[i] for p in points) for i in range(3)] for fn in (min,max)]
    blend=folder/(slug+'.blend')
    for img in bpy.data.images:
        if img.filepath:
            img.filepath='//'+Path(img.filepath).name
    bpy.ops.wm.save_as_mainfile(filepath=str(blend),relative_remap=False,compress=True)
    refs=[{k:inventory[id_][k] for k in ('id','種類','side','ゲームの状態','撮影地点_m','高さ目安_m','実物の説明','根拠')} for id_ in spec['ids']]
    if any(r['ゲームの状態']=='未確認' for r in refs):
        raise ValueError(refs)
    meta=dict(spec,slug=slug,units='m',up='+Z',front='-Y',length_axis='+X',
              origin='区間始点の地面' if spec['length'] else '設置面の中心',
              license='CC0-1.0',source=blend.name,generator='blender_scripts/'+Path(module.__file__).name,
              bounds_m=bounds,dimensions_m=[b-a for a,b in zip(*bounds)],r01=refs,
              textures=maps['images'],course_placement=False)
    write(folder/'asset.json',meta)
    print('R02 BUILD:',slug,len(points),flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    module=importlib.import_module(args[0])
    with (ROOT/'export/s1_roadside/r01_inventory.csv').open(encoding='utf-8-sig') as f:
        inventory={r['id']:r for r in csv.DictReader(f)}
    for slug in args[1:] or module.SPECS:
        build(module,slug,inventory)
