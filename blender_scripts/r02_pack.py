"""ゲーム用の材質ごとに部品をまとめ、ローカルNPZと単体KN5を読み戻して検査する。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'assets/landmarks/s1_ground_kit'))
import export_samples

KIT=ROOT/'assets/landmarks/s1_roadside_kit'
WORK=ROOT/'export/s1_roadside/work/r02'


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def pack(slug):
    w=WORK/slug
    folder=KIT/slug
    asset=json.loads((folder/'asset.json').read_text())
    extracted=json.loads((w/(slug+'.json')).read_text())
    mats=extracted['materials']
    by_mat=defaultdict(list)
    for i,m in enumerate(extracted['meshes']):
        by_mat[m['material']].append((i,m['object']))
    mesh_list=[]
    arrays={}
    terminal=asset.get('terminal_post',{})
    # Save source-object ranges in the merged triangle stream for reusable end posts.
    with np.load(w/(slug+'.npz')) as data:
        for slot,(name,parts) in enumerate(by_mat.items()):
            start=0
            vertices=[]
            triangles=[]
            ranges=[]
            offset=0
            for i,part in parts:
                v,f=data[f'v{i}'],data[f'f{i}']
                vertices.append(v)
                triangles.append(f+offset)
                if terminal.get('add_at_run_end') and part.startswith(terminal['source_prefix']):
                    # Repeated posts can share a source mesh. Select the start-post faces only.
                    x=v[f,0].mean(axis=1)
                    at_start=x<=terminal['source_center_x_m']+terminal['size_m'][0]*.6
                    starts=np.flatnonzero(at_start & ~np.r_[False,at_start[:-1]])
                    ends=np.flatnonzero(at_start & ~np.r_[at_start[1:],False])+1
                    ranges.extend([[int(start+a),int(start+b)] for a,b in zip(starts,ends,strict=True)])
                start+=len(f)
                offset+=len(v)
            arrays[f'v{slot}']=np.concatenate(vertices)
            arrays[f'f{slot}']=np.concatenate(triangles)
            mesh_list.append(dict(object=name,material=name,slot=0,terminal_source_face_ranges=ranges))
    if terminal.get('add_at_run_end'):
        assert sum(b-a for m in mesh_list for a,b in m['terminal_source_face_ranges'])>0,slug
    np.savez_compressed(folder/(slug+'.npz'),**arrays)
    write(folder/(slug+'.json'),dict(meshes=mesh_list,materials=mats))
    verified=export_samples.pack(slug,folder,folder,texture_root=folder)
    write(w/'kn5_check.json',verified)
    assert verified['blender_triangles']==sum(o['triangles'] for o in json.loads((w/'shape.json').read_text())['objects'])
    models=dict(units='m',up='+Z',front='-Y',axis_conversion='KN5 (x,z,-y)',uv='NPZ: Blender bottom-left; KN5: V inverted',
        mesh_format='vN = x,y,z,nx,ny,nz,u,v ; fN = triangle indices',materials=mats,
        models=[dict(name=slug,blend=asset['source'],npz=slug+'.npz',kn5=slug+'.kn5',
                     parts=mesh_list,bounds_m=asset['bounds_m'],module_m=asset['length'],
                     triangles=verified['kn5_triangles'],reverse_triangles=verified['reverse_triangles'],
                     draw_nodes=len(verified['nodes']),textures=verified['textures'])])
    write(folder/'models.json',models)
    # The temporary pack manifest is equivalent to the material/part information in models.json.
    (folder/(slug+'.json')).unlink()
    annotate(slug)
    return verified


def annotate(slug):
    asset_path=KIT/slug/'asset.json'
    asset=json.loads(asset_path.read_text())
    sources=json.loads((WORK/'references.json').read_text())
    item=sources['items'][slug]
    capture=sources['photos'][item['ref']]
    asset['comparison_source']=dict(capture,reference_only=True,photo_u=asset['photo_u'],
                                    rect_normalized=item['rect'])
    asset['other_photo_evidence']=[dict(id=r['id'],file=r['ref'],**sources['photos'][r['ref']])
                                  for r in item['related']]
    asset['game_export']=dict(models='models.json',space='local',course_placement=False,
                              kn5_reread=True,dds_all_mips_decoded=True)
    asset['comparison_alignment']='写真に見える対象の左右位置と道路方向に合わせた単体の再構成。絶対設置位置・裏面方位・実写カメラ高は未測定。'
    write(asset_path,asset)
    w=WORK/slug
    cameras=json.loads((w/'cameras.json').read_text())
    for v in cameras.values():
        v['reference_heading_deg']=capture['heading_deg']
        v['reference_photo']=item['ref']
        # Azimuth is clockwise from +Y. Applying this yaw converts local heading to the photo frame.
        local=np.degrees(np.arctan2(v['look'][0],v['look'][1]))
        v['local_to_true_north_clockwise_deg']=float((capture['heading_deg']-local)%360)
    write(w/'cameras.json',cameras)


if __name__=='__main__':
    for slug in sys.argv[1:]:
        pack(slug)
