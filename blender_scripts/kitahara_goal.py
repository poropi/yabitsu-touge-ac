"""宮ヶ瀬北原の沿道施設。プロジェクト直下で blender -b --python-exit-code 1 --python blender_scripts/kitahara_goal.py"""
from pathlib import Path
from math import sin, cos, radians, atan2, degrees, hypot, pi
import importlib
import json
import sys

sys.dont_write_bytecode=True

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'blender_scripts'))
ASSETS = ROOT / 'assets/landmarks/kitahara_goal'
WORK = ROOT / 'export/compare/kitahara_goal/structures/work'
ORIGIN = (35.51690319, 139.23233087)
# WGS84 のこの緯度での局所接平面。対象は半径300 m以内。
METRES = (110949.8, 90713.6)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Kit:
    root = ROOT
    assets = ASSETS

    def __init__(self):
        self.rows = []
        self.current = None
        self.cache = {}
        self.primitives = []
        self.stations = json.loads((WORK.parents[1] / 'work/stations.json').read_text())['stations']
        self.ss = np.array([r['s'] for r in self.stations])
        self.line = np.array([self.xy(r['lat'], r['lon']) for r in self.stations])
        with np.load(ROOT / 'data/processed/track_profile.npz') as data:
            self.dist = data['s']
            self.level = data['z']
        self.base_z = float(np.interp(29652.9, self.dist, self.level))

    def xy(self, lat, lon):
        return ((lon-ORIGIN[1])*METRES[1], (lat-ORIGIN[0])*METRES[0])

    def ll(self, x, y):
        return (ORIGIN[0]+y/METRES[0], ORIGIN[1]+x/METRES[1])

    def geo(self, s, offset=0):
        i = max(0, min(len(self.ss)-2, int(np.searchsorted(self.ss, s)-1)))
        t = (s-self.ss[i])/(self.ss[i+1]-self.ss[i])
        x,y = (1-t)*self.line[i] + t*self.line[i+1]
        a,b = [self.stations[j]['yaw'] for j in (i,i+1)]
        h = (a+np.clip(t,0,1)*((b-a+180)%360-180))%360
        return (*self.ll(x+offset*cos(radians(h)),y-offset*sin(radians(h))), float(h))

    def station(self, x, y):
        p = np.array((x,y))
        edges = np.diff(self.line, axis=0)
        t = np.clip(np.sum((p-self.line[:-1])*edges,axis=1)/np.sum(edges*edges,axis=1),0,1)
        err = self.line[:-1]+t[:,None]*edges-p
        i = np.argmin((err*err).sum(axis=1))
        return float(self.ss[i]+t[i]*(self.ss[i+1]-self.ss[i]))

    def z(self, s):
        return float(np.interp(s,self.dist,self.level))-self.base_z

    def group(self,id,label,s,offset=0,heading=None,collision=True,replaces=None,note='',lat=None,lon=None,preview=False):
        if bpy.data.objects.get(id):
            raise ValueError(f'配置名の重複 {id}')
        plat,plon,yaw = self.geo(s,offset)
        lat = plat if lat is None else lat
        lon = plon if lon is None else lon
        heading = yaw if heading is None else heading
        o=bpy.data.objects.new(id,None)
        bpy.context.scene.collection.objects.link(o)
        o.empty_display_type='PLAIN_AXES'
        o.empty_display_size=.22
        o.location=(*self.xy(lat,lon),self.z(s))
        o.rotation_euler.z=-radians(heading)
        o['名称']=label
        self.current=o
        self.rows.append(dict(id=id,label=label,station_m=round(s,3),lat=round(float(lat),9),lon=round(float(lon),9),
                              heading_deg=round(float(heading)%360,3),collision=collision,replaces=replaces or [],
                              placement='比較専用・K02で決定' if preview else '配置候補', note=note))
        return o

    def attach(self,obj):
        if not obj.users_collection:
            bpy.context.scene.collection.objects.link(obj)
        obj.parent=self.current
        return obj

    def mesh(self,name,verts,faces,mat):
        me=bpy.data.meshes.new(name)
        me.from_pydata(verts,[],faces)
        me.update()
        if mat is not None:
            me.materials.append(mat)
        return self.attach(bpy.data.objects.new(name,me))

    def mat(self,name,rgb):
        m=bpy.data.materials.get(name)
        if m:return m
        m=bpy.data.materials.new(name)
        m.diffuse_color=(*rgb[:3],1)
        m.use_nodes=True
        bs=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        bs.inputs['Base Color'].default_value=(*rgb[:3],1)
        bs.inputs['Roughness'].default_value=.82
        return m

    def box(self,name,center,size,mat):
        corners=[(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
        verts=[tuple(v[i]*size[i]/2 for i in range(3)) for v in corners]
        faces=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        o=self.mesh(name,verts,faces,mat)
        o.location=center
        self.primitives.append(o)
        return o

    def beam(self,name,a,b,width,depth,mat):
        a,b=Vector(a),Vector(b)
        o=self.box(name,(a+b)/2,(width,depth,(b-a).length),mat)
        o.rotation_euler=(b-a).to_track_quat('Z','Y').to_euler()
        return o

    def cyl(self,name,a,b,radius,mat,n=12):
        a,b=Vector(a),Vector(b)
        length=(b-a).length
        verts=[(radius*cos(2*pi*i/n),radius*sin(2*pi*i/n),z) for z in (-length/2,length/2) for i in range(n)]
        faces=[tuple(reversed(range(n))),tuple(range(n,2*n))]
        faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
        o=self.mesh(name,verts,faces,mat)
        o.location=(a+b)/2
        o.rotation_euler=(b-a).to_track_quat('Z','Y').to_euler()
        self.primitives.append(o)
        return o

    def part(self,family,part,texture=None):
        filename=Path(texture or part).stem
        key=(family,part,filename)
        if key not in self.cache:
            path=ROOT/'data/processed/landmarks'/family/(part+'.npz')
            tex=ROOT/'assets/landmarks'/family/(filename+'.png')
            with np.load(path) as data:
                me=bpy.data.meshes.new(f'{family}.{part}.{filename}')
                me.from_pydata(data['v'].tolist(),[],data['f'].tolist())
                me.update()
                uv=me.uv_layers.new(name='UVMap')
                coords=data['uv'][[q.vertex_index for q in me.loops]].copy()
                coords[:,1]=1-coords[:,1]
                uv.data.foreach_set('uv',coords.astype(np.float32).ravel())
            m=self.mat(f'{family}.{filename}',(.6,.6,.6))
            tree=m.node_tree
            bs=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
            if not bs.inputs['Base Color'].is_linked:
                node=tree.nodes.new('ShaderNodeTexImage')
                node.image=bpy.data.images.load(str(tex),check_existing=True)
                tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
                tree.links.new(node.outputs['Alpha'],bs.inputs['Alpha'])
            me.materials.append(m)
            self.cache[key]=me
        return self.attach(bpy.data.objects.new(part,self.cache[key]))


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.file_preview_type='NONE'
    bpy.context.preferences.filepaths.save_version=0
    k=Kit()
    for name in ['roadside','bridges','walls','signs']:
        importlib.import_module('kitahara_goal_'+name).build(k)
    # 同じ作りの支柱・縦格子・留め金は、変換だけを持つ共有メッシュへまとめる。
    # 形状、マテリアル、UVまで等しい場合に限る。各オブジェクトの名前と位置は保つ。
    identical={}
    for obj in k.primitives:
        me=obj.data
        key=(tuple(tuple(v.co) for v in me.vertices),
             tuple((tuple(p.vertices),p.material_index,p.use_smooth) for p in me.polygons),
             tuple(m.name if m else None for m in me.materials),
             tuple((uv.name,tuple(tuple(q.uv) for q in uv.data)) for uv in me.uv_layers))
        if key in identical:
            obj.data=identical[key]
        else:
            identical[key]=me
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    scene['原点の緯度経度']=list(ORIGIN)
    scene['原点の路面標高m']=k.base_z
    bpy.context.view_layer.update()
    for row in k.rows:
        root=bpy.data.objects[row['id']]
        corners=[(o.matrix_world@Vector(c)) for o in root.children_recursive if o.type=='MESH' for c in o.bound_box]
        if not corners:raise ValueError('部品が空 '+row['id'])
        row['height_m']=round(max(p.z for p in corners)-min(p.z for p in corners),3)
        row['anchor_elevation_m']=round(k.base_z+root.location.z,3)
        row['base_offset_from_road_m']=round(root.location.z-k.z(row['station_m']),3)
    write(ASSETS/'layout.json',dict(origin_latlon=ORIGIN,origin_elevation_m=k.base_z,axes='X東・Y北・Z上。方位は北0度・時計回り。高さは模型外接範囲。',objects=k.rows))
    bpy.ops.file.pack_all()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                reg=area.spaces.active.region_3d
                reg.view_rotation=Vector((-.45,-.82,-.52)).to_track_quat('-Z','Y')
                reg.view_distance=70
                reg.view_location=(*k.xy(*k.geo(29690)[:2]),2)
                area.spaces.active.shading.color_type='TEXTURE'
    bpy.ops.wm.save_as_mainfile(filepath=str(ASSETS/'kitahara_goal.blend'),compress=True)


if __name__=='__main__':
    build()
