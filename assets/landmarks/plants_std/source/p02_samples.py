"""作業用KN5の読み取り専用コピーから、配布切り出しに含まれない部位を採る。"""
import io
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from yabitsu.kn5 import read_kn5
from p02_model import REF,SRC

kn=read_kn5(sys.argv[1])
def walk(n):
    yield n
    for child in n['children']:yield from walk(child)
nodes={n['name']:n for n in walk(kn['root']) if 'vertices' in n}
folder=SRC/'samples';folder.mkdir(exist_ok=True)
def extract(key,items):
    data={};textures=[];alpha=[]
    for i,(node,stride,indices,is_alpha) in enumerate(items):
        n=nodes[node];v=n['vertices'];f=n['indices'].reshape(-1,3)
        chosen=np.array(sorted(indices));mask=np.isin(f[:,0]//stride,chosen)
        used=(chosen[:,None]*stride+np.arange(stride)).ravel()
        remap=np.full(len(v),-1);remap[used]=np.arange(len(used))
        assert mask.any() and (remap[f[mask]]>=0).all()
        data[f'v{i}']=v[used];data[f'f{i}']=remap[f[mask]]
        fn=kn['materials'][n['material']]['textures'][0][2]
        matches=sorted(REF.glob('*_'+fn+'.png'))
        if matches: tex='../../../../../export/plants_std/ref/before_samples/'+matches[0].name
        else:
            tex=fn+'.png';Image.open(io.BytesIO(kn['textures'][fn])).convert('RGBA').save(folder/tex)
        textures.append(tex);alpha.append(is_alpha)
    np.savez_compressed(folder/(key+'.npz'),**data,textures=textures,alpha=alpha)

d=np.load(REF/'m08.npz');tree_ids=np.unique(d['f0'][:,0]//54//4)
extract('m08',[('hk_m07_woodland_m04_bark',20,tree_ids,False)])
stem='m10_forest_stems';sprig='m10_forest_m10_ref_forest_sprig';grass='m10_forest_m10_ref_forest_grass'
st=nodes[stem]['vertices'][:,:3].reshape(-1,36,3)[:,0];g=nodes[grass]['vertices'][:,:3].reshape(-1,12,3).mean(1)
xy=st[len(st)//2,[0,2]]
def closest(pts,xy,count):
    return np.argsort(np.linalg.norm(pts[:,[0,2]]-xy,axis=1))[:count]
sel=closest(st,xy,10)
extract('m16',[(stem,36,sel,False),(sprig,32,sel,True),(grass,12,closest(g,xy,16),True)])
stem='hk_m11_north_m11_north_bamboo';leaves='m11_north_leaves_m11_north_bamboo_leaf'
st=nodes[stem]['vertices'][:,:3].reshape(-1,28,3)[:,0];sel=closest(st,st[8,[0,2]],9)
extract('m18',[(stem,28,sel,False),(leaves,36,sel,True)])
# 広場の8本の足元は、樹冠とは別バッチに入った各幹の最初の六角リング。
wood=nodes['m07_plaza_wood']['vertices'][:,:3].reshape(8,-1,3)
anchors=wood[:,:24:4].mean(1)[:,[0,2,1]]*[1,-1,1]
np.save(folder/'m10_roots.npy',anchors)

extract('m10',[('m07_plaza_wood',wood.shape[1],range(8),False)])
extract('m12',[('m08_south_tree_2',372,[0],True),('m08_h08_garden_tree_1',372,[0],True)])
extract('m13',[
    ('hk_m08_vine_stems_m04_bark',20,range(8,13),False),('m08_vine_leaves',140,range(8,13),True),
    ('hk_m08_north_undergrowth_m04_bark',20,range(16,24),False),('m08_north_undergrowth_leaf',28,range(16,24),True),
    ('m08_central_fork_shrubs_m04_bark',20,range(5,10),False),('m08_central_fork_shrubs_m07_bank_leaf',96,range(5,10),True)])
from yabitsu.minoge_m02_ground import Layout
from yabitsu.kominoge_t04_placement import Height
layout=Layout()
xy=layout.at(layout.samples(122,133.5,.83),-5.5)
near_ground=[]
for n in nodes.values():
    if not n['name'].startswith(('1GRASS','1ROAD')):continue
    v=n['vertices'][:,:3][:,[0,2,1]]*[1,-1,1]
    faces=n['indices'].reshape(-1,3)
    keep=np.linalg.norm(v[:,:2]-xy.mean(0),axis=1)<18
    f=faces[keep[faces].any(1)]
    if len(f):near_ground.append(v[f])
z=Height(np.vstack(near_ground))(xy)
assert np.isfinite(z).all()
np.save(folder/'m02_roots.npy',np.c_[xy,z])
