"""T5は承認個体を根元基準で相似変換する。K5はM12の同じ枝・葉房から面を選ぶ。"""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from model import write_json
from p02_model import OUT, Stand
from p04_model import grove
from p04_kitahara import woods


class Specimen:
    def __init__(self, record, folder):
        self.record = record
        with np.load(folder / record['npz']) as data:
            self.data = dict(data)

    def take(self, index, light=False):
        plant = self.record['individuals'][index]
        parts = []
        crown = 0
        for part in self.record['parts']:
            lo = max(part['face_start'], plant['start'])
            hi = min(part['face_end'], plant['end'])
            if hi <= lo:
                continue
            faces = self.data['faces'][lo:hi].copy()
            if light:
                if part['name']=='幹・枝':
                    # M12の幹・枝の既存断面から三角断面を取る。枝先は元の頂点。
                    trunk = lo==plant['start']
                    sides, levels = (7,2) if trunk else (4,1)
                    if not trunk and crown not in (0,1,3):
                        continue
                    selected = (0,2,5) if trunk else (0,1,3)
                    rings = faces[:levels*sides*2].reshape(levels,sides,2,3)
                    cap = faces[levels*sides*2:]
                    reduced = []
                    for ring in rings:
                        if not trunk and crown==3:
                            break
                        for j,k in zip(selected,selected[1:]+selected[:1]):
                            # 上下段で同じ円周上の点をつなぎ、樹皮の継ぎ目だけ分離する。
                            low,high = ring[j],ring[(k-1)%sides]
                            reduced.extend([[low[0,0],high[0,1],high[0,2]],
                                            [low[0,0],high[0,2],low[1,2]]])
                    for j,k in zip(selected,selected[1:]+selected[:1]):
                        if not trunk and crown==3:
                            reduced.append([rings[0,j,0,0],rings[0,(k-1)%sides,0,1],cap[j,2]])
                        else:
                            reduced.append([cap[j,0],cap[(k-1)%sides,1],cap[j,2]])
                    faces = np.asarray(reduced)
                else:
                    cards = [0,1,2,4] if crown in (0,2,4) else [0,1,2]
                    faces = faces.reshape(-1,2,3)[cards].reshape(-1,3)
                    crown += 1
            parts.append((part['name'],part.get('texture',self.record['texture']),faces))
        return plant,parts


def build(key):
    index = json.loads((OUT/'models.json').read_text())
    records = {r['name']:r for r in index['models']}
    donors = {k:Specimen(records[k],OUT) for k in ('m12','m01','m18')}
    # P04の株元と承認済みの下草を元の生成器から復元する。再実行時も同じ入力を使う。
    st = Stand(key)
    st.input_groups = [list(range(len(st.parts)))]
    (grove if key=='t05' else woods)(st)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp/'models.json').write_text('{"models":[]}')
        with patch('p02_model.OUT',tmp):
            st.save()
        prior = Specimen(json.loads((tmp/'models.json').read_text())['models'][0],tmp)
    record = dict(prior.record)
    vertices, normals, uvs, faces, parts, plants = [], [], [], [], [], []
    # 背の高い橋の成木と林縁の幅のあるM1を交ぜる。角度は鉛直軸回りのみ。
    choices = [('m12',3,35),('m01',2,108),('m12',2,177),('m18',4,21),
               ('m01',6,255),('m12',3,314),('m12',1,90),('m18',5,158),
               ('m12',3,213),('m01',15,62),('m01',2,283),('m12',2,137),
               ('m01',7,10),('m12',3,242)]
    for i,target in enumerate(prior.record['individuals']):
        root = np.asarray(target['root'])
        preserve = key=='k05' and i>=2
        if preserve:
            src,j,angle = key,i,0
        elif key=='k05':
            src,j,angle = [('m12',3,95),('m12',7,247)][i]
        else:
            src,j,angle = choices[i]
        source = prior if preserve else donors[src]
        source_plant, sections = source.take(j,light=key=='k05' and not preserve)
        cluster = [j]
        coords = source.data['verts']
        if src=='m18':
            # 隣り合う4本をひと株として流用。基準の稈を元の株元に置き、
            # 他の稈のXY間隔を引き継いで地際を同じ高さにそろえる。
            cluster = [4,3,5,6] if i==3 else [5,7,8,9]
            coords = coords.astype(float)
            sections = []
            for cane in cluster:
                individual,sub = source.take(cane)
                used = np.unique(np.vstack([f for _,_,f in sub]))
                coords[used,2] += source_plant['root'][2]-individual['root'][2]
                sections.extend(sub)
        srcroot = np.asarray(source_plant['root'])
        ids = np.unique(np.vstack([f for _,_,f in sections]))
        data = source.data
        original = prior.data
        old_ids = np.unique(original['faces'][target['start']:target['end']])
        height = (st.used(i)[:,2].max() - root[2] - record['sample_origin_blender'][2]
                  if key=='t05' else original['verts'][old_ids,2].max()-root[2])
        factor = 1 if preserve else height/(coords[ids,2].max()-srcroot[2])
        a = np.deg2rad(angle)
        rot = np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])
        offset = len(vertices)
        vertices.extend(data['verts'][ids] if preserve else (coords[ids]-srcroot)@rot*factor+root)
        normals.extend(data['normals_blender'][ids] if preserve else data['normals_blender'][ids]@rot)
        uvs.extend(data['uvs'][ids])
        entry = dict(target,start=len(faces))
        if not preserve:
            entry.update(source_model=src,source_individual=j,rotation_z_deg=angle,uniform_scale=float(factor))
            if src=='m18':
                entry['source_culms'] = cluster
            if key=='t05':
                entry['label']='林縁の竹' if src=='m18' else '林冠をつくる広葉樹'
        for label,texture,section in sections:
            start = len(faces)
            faces.extend(offset+np.searchsorted(ids,section))
            parts.append(dict(name=label,texture=texture,face_start=start,face_end=len(faces)))
        plants.append(dict(entry,end=len(faces)))
    verts = np.asarray(vertices,'f')
    textures = list(dict.fromkeys(p['texture'] for p in parts))
    record.update(individuals=plants,parts=parts,textures=textures,texture=textures[0],texture_dark=textures[0],
                  triangles=len(faces),**dict(zip(('width_m','depth_m','height_m'),map(float,np.ptp(verts,axis=0)))))
    assert len(faces)<=record['triangle_limit']
    np.savez_compressed(OUT/record['npz'],verts=verts,faces=np.asarray(faces,'i'),uvs=np.asarray(uvs,'f'),normals_blender=np.asarray(normals,'f'))
    index['models']=[record if r['name']==key else r for r in index['models']]
    write_json(OUT/'models.json',index)


if __name__=='__main__':
    import sys
    build(sys.argv[1])
