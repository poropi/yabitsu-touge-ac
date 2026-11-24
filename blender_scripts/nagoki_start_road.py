"""名古木交差点O09。配置表を読み、保存済み単体アセットを再生成する。"""
from pathlib import Path
import json,subprocess,math,sys
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];A=ROOT/'assets/landmarks/nagoki_start_road'
layout=json.loads((A/'layout.json').read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version=0
scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.view_settings.view_transform='Standard'
scene.render.engine='CYCLES';scene.cycles.samples=8
main=bpy.data.collections.new('01 名古木の車道と歩道');scene.collection.children.link(main)
art=A/'artwork'
colors=dict(joint='5e5c58',gutter='928e83',metal='b6b3aa',ivory='d3d1c5',chrome='969995',lens='e3dfc8',orange_ref='e9983d',red='a34e42',light_repair='88847c',dark='565650',asphalt='6b6965',yellow='e19446')
files=[p for p in sorted(art.glob('*.png'))]
colors.update(white_clean='e0ded1',orange_clean='e59441',junction='686763',prefecture='494949',walk='69655e',curb='9e9a8e',repair='4f4e4c',plant='575733',orange='e59441',white='e0ded1',tactile_dots='c49a60',tactile_bars='c49a60',grating='626158',iron_cover='5c594f')
materials={}
def material(k):
    if k in materials:return materials[k]
    col=colors[k];linear=[]
    for i in (0,2,4):
        u=int(col[i:i+2],16)/255;linear.append(u/12.92 if u<.04045 else ((u+.055)/1.055)**2.4)
    m=bpy.data.materials.new('O09 '+k);m.diffuse_color=(*linear,1);nodes=m.node_tree.nodes;links=m.node_tree.links
    bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(*linear,1);bs.inputs['Roughness'].default_value=.88
    if k in ('metal','chrome'):bs.inputs['Metallic'].default_value=.48;bs.inputs['Roughness'].default_value=.5
    path=art/(k.removesuffix('_clean')+'.png')
    if path.is_file():
        tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(path),check_existing=True);tex.image.pack();tex.image.filepath='//artwork/'+path.name;links.new(tex.outputs['Color'],bs.inputs['Base Color'])
        if k in ('junction','prefecture','walk','curb','tactile_bars','tactile_dots'):
            bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.16;bump.inputs['Distance'].default_value=.002;links.new(tex.outputs['Color'],bump.inputs['Height']);links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    if k in ('white','orange'):
        # 塗料の抜けは路面の陰影に追従させる。細線の形は下の舗装から独立。
        noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=38;noise.inputs['Detail'].default_value=3.8
        coords=nodes.new('ShaderNodeTexCoord');links.new(coords.outputs['Object'],noise.inputs['Vector'])
        wear=nodes.new('ShaderNodeValToRGB');wear.color_ramp.elements[0].position=.34;wear.color_ramp.elements[0].color=(.10,.10,.10,1)
        wear.color_ramp.elements[1].position=.53;links.new(noise.outputs['Fac'],wear.inputs[0]);links.new(wear.outputs['Color'],bs.inputs['Alpha'])
    materials[k]=m;return m
def mesh(name,faces,mats,uvs=None,ids=None):
    vs=[];fs=[];verts={};kept=[];seen=set()
    for j,face in enumerate(faces):
        indices=[]
        for xyz in face:
            p=tuple(round(float(c),7 if uvs else 5) for c in xyz)
            if p not in verts:verts[p]=len(vs);vs.append(p)
            indices.append(verts[p])
        key=tuple(sorted(indices))
        if len(indices)!=len(set(indices)) or key in seen:continue
        seen.add(key)
        fs.append(indices);kept.append(j)
    data=bpy.data.meshes.new(name);data.from_pydata(vs,[],fs);data.validate(verbose=True);data.update()
    ob=bpy.data.objects.new(name,data);main.objects.link(ob)
    names=list(dict.fromkeys(mats))
    for n in names:ob.data.materials.append(material(n))
    uv=data.uv_layers.new(name='自作原画') if uvs else None
    for face,j in zip(data.polygons,kept):
        face.material_index=names.index(mats[j])
        if uv:
            for ix,p in zip(face.loop_indices,uvs[j]):uv.data[ix].uv=p
    if ids:
        identifiers=list(dict.fromkeys(ids[j] for j in kept))
        ob['layout_ids']=' '.join(identifiers)
        lookup={identifier:i for i,identifier in enumerate(identifiers)}
        attribute=data.attributes.new('layout_index','INT','FACE')
        for face,j in zip(attribute.data,kept):face.value=lookup[ids[j]]

    return ob
groups=json.loads(subprocess.check_output([str(ROOT/'.venv/bin/python'),'-B',str(A/'build_surface.py')]))
for name,g in groups.items():
    mats=[m+'_clean' if m in ('white','orange') and (i.startswith(('N_','Z_N','EB_')) or i=='STOP_N') else m for m,i in zip(g['materials'],g['ids'])]
    mesh(name,g['faces'],mats,g['uv'],g['ids'])
hmap=layout['height_field'];S=hmap['step_m']
def ground(p):
    x,y=p[:2];u=(x-hmap['x0'])/S;v=(y-hmap['y0'])/S;i=math.floor(u);j=math.floor(v);a=u-i;b=v-j;z=hmap['z_m']
    if a>b:return z[j][i]*(1-a)+z[j][i+1]*(a-b)+z[j+1][i+1]*b
    return z[j][i]*(1-b)+z[j+1][i]*(b-a)+z[j+1][i+1]*a
Z=Vector((0,0,1))
def rod(f,m,a,b,r,mat,n=5,r2=None,cap=True):
    a,b=Vector(a),Vector(b);v=(b-a).normalized();u=v.cross(Z if abs(v.z)<.9 else Vector((1,0,0))).normalized();w=v.cross(u)
    ring=[u*math.cos(i*2*math.pi/n)+w*math.sin(i*2*math.pi/n) for i in range(n)]
    lo=[a+r*d for d in ring];hi=[b+(r2 if r2 is not None else r)*d for d in ring]
    for i in range(n):f.append([lo[i],lo[(i+1)%n],hi[(i+1)%n],hi[i]]);m.append(mat)
    if cap:f.extend([lo[::-1],hi]);m.extend([mat,mat])
def beam(f,m,path,w,h,kind):
    path=[Vector((*p,ground(p)+.10)) for p in path];dist=[0.]
    for a,b in zip(path,path[1:]):dist.append(dist[-1]+(b-a).length)
    def point(s):
        i=next((i for i in range(len(path)-1) if s<=dist[i+1]),len(path)-2)
        return path[i].lerp(path[i+1],(s-dist[i])/(dist[i+1]-dist[i]))
    count=max(1,round(dist[-1]/w));ps=[point(dist[-1]*i/count) for i in range(count+1)]
    for p in ps:rod(f,m,p-Z*.09,p+Z*(h+.025),.047 if kind=='beam' else .028,'ivory' if kind in ('beam','four_rail') else 'chrome',5 if kind in ('four_rail','wave','pipe') else 6)
    for a,b in zip(ps,ps[1:]):
        direction=(b-a).normalized();normal=Vector((-direction.y,direction.x,0))
        if kind=='beam':
            profile=[(-.135,0),(-.09,.038),(-.044,.01),(0,0),(.056,.038),(.091,.033),(.14,0)]
            for (v,off),(v2,off2) in zip(profile,profile[1:]):
                f.append([a+Z*(h-.14+v)+normal*off,b+Z*(h-.14+v)+normal*off,b+Z*(h-.14+v2)+normal*off2,a+Z*(h-.14+v2)+normal*off2]);m.append('ivory')
        else:
            for z in ([.23,.47,.76,h] if kind=='four_rail' else [.21,h]):rod(f,m,a+Z*z,b+Z*z,.022,'chrome' if kind=='wave' else 'ivory',4,cap=False)
            if kind=='wave':
                last=a+Z*.23
                for k in range(1,6):
                    t=k/5;pt=a.lerp(b,t)+Z*(.23+(.60*h)*math.sin(math.pi*t));rod(f,m,last,pt,.012,'chrome',4,cap=False);last=pt
def streetlight(f,m,row):
    x,y=row['points_xy'][0];p=Vector((x,y,ground((x,y))+.085));h=row['height_m'];az=math.radians(row['bearing_deg']);u=Vector((math.sin(az),math.cos(az),0));v=Vector((-u.y,u.x,0))
    rod(f,m,p-Z*.08,p+Z*.32,.14,'ivory',8);rod(f,m,p+Z*.29,p+Z*(h-.32),.092,'metal',8,.052)
    a=p+Z*(h-.32);b=a+u*.38+Z*.20;rod(f,m,a,b,.045,'metal',6)
    center=b+u*.26;top=center+Z*.10
    ring=[top+u*(.41*math.cos(math.pi*i/5))+v*(.165*math.sin(math.pi*i/5)) for i in range(10)]
    base=[q-Z*.115 for q in ring];f.extend([ring,base[::-1]]);m.extend(['metal','lens'])
    for i in range(10):f.append([ring[i],base[i],base[(i+1)%10],ring[(i+1)%10]]);m.append('chrome')
for r in layout['fittings']:
    f=[];m=[];kind=r['kind']
    if kind=='lamp':streetlight(f,m,r)
    elif kind=='reflector':
        x,y=r['points_xy'][0];p=Vector((x,y,ground((x,y))+r['height_m']));u=Vector((-.55,-.835,0));rod(f,m,p-Z*.29,p,.012,'metal',5);rod(f,m,p-u*.02,p+u*.02,r['width_m']/2,'orange_ref',10)
    else:
        beam(f,m,r['points_xy'],r['post_spacing_m'],r['height_m'],kind)
        if r['id']=='rail_S_E':
            a,b=[Vector((*p,ground(p)+.68)) for p in (r['points_xy'][0],r['points_xy'][-1])]
            u=(b-a).normalized();v=Vector((-u.y,u.x,0))*.067
            for n in range(14):
                p=a.lerp(b,.16+n*.045)+v
                f.append([p-Z*.12,p+u*.15-Z*.12,p+u*.31,p+u*.15+Z*.12,p+Z*.12,p+u*.15]);m.append('red')
    ob=mesh(r['name']+' '+r['id'],f,m);ob['layout_id']=r['id']
for s in bpy.data.screens:
    for a in s.areas:
        if a.type=='VIEW_3D':
            a.spaces.active.region_3d.view_distance=116;a.spaces.active.region_3d.view_location=(-9,12,0)
            a.spaces.active.shading.color_type='MATERIAL'
path=A/'nagoki_start_road.blend'
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.ops.wm.save_as_mainfile(filepath=str(path))
faces=sum(len(o.data.polygons) for o in main.objects);tris=sum(sum(len(f.vertices)-2 for f in o.data.polygons) for o in main.objects)
print('O09',len(main.objects),'部品',faces,'面',tris,'ゲーム換算面')
