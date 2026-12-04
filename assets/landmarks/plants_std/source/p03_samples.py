"""保管用の main.kn5 から4本の壁を抜き、元生成器から小蓑毛の不足部位を復元する。"""
import json
import sys
from pathlib import Path
import numpy as np
from p02_model import SRC, REF
from yabitsu import config, nagoki, kn5_patch, kominoge_t02b_greenery as greenery
from yabitsu.crosssection import Section
from yabitsu.kominoge_split import KominogeSplit,load_features,ISLAND_H
from yabitsu.kominoge_stage import Terrain
from yabitsu.kominoge_t02b_stage import SURVEY

def samples(main):
    folder=SRC/'samples'
    spec=json.loads(SURVEY.read_text())
    sec=Section.load_json(config.DATA_PROCESSED/'track_section.json')
    old,=nagoki.load_splits(sec);split=KominogeSplit(old,load_features())
    terrain=Terrain(main,split,old);split.terrain_z=terrain.z
    supports=np.array([q['xy'] for q in spec['supports'].values()])
    signs=np.array([spec['supports'][k]['xy'] for k in ('entry_east','curves')])
    rng=np.random.default_rng(34142)
    arrays={};tex='../../../../../export/plants_std/ref/before_samples/t02_t02b_azalea_leaf.dds.png'
    roots=split.features['shrubs']
    roots=roots[(np.linalg.norm(roots[:,None]-supports,axis=2).min(1)>=.38)]
    planted=np.c_[roots,split.ground.z(*roots.T)+ISLAND_H]
    def append(part,v,faces,uv):
        tri=np.concatenate([faces[:,[0,1,2]],faces[:,[0,2,3]]]) if faces.shape[1]==4 else faces
        arrays[f'v{part}']=np.c_[v[:,[0,2,1]]*[1,1,-1],np.zeros_like(v),uv[:,0],1-uv[:,1]].astype('f')
        arrays[f'f{part}']=tri.astype('i')
    for name,v,f,uv,*_ in greenery.island_planting(split,rng,supports):
        if name=='t02b_azaleas':append(0,v,f,uv)
    for name,v,f,uv,*_ in greenery.surroundings(split,terrain,rng,signs):
        if name=='t02b_wood_undergrowth':
            # 同じ24頂点（6枚）からなる株のうち、林縁の中央で連続する16株を比較に採る。
            blocks=v.reshape(-1,24,3)
            centers=blocks.mean(1);sel=np.argsort(np.linalg.norm(centers[:,:2]-np.median(centers[:,:2],axis=0),axis=1))[:16]
            subset=blocks[sel].reshape(-1,3);append(1,subset,np.arange(len(subset)).reshape(-1,4),uv.reshape(-1,24,2)[sel].reshape(-1,2))
            break
    np.savez_compressed(folder/'t02.npz',**arrays,textures=[tex,tex],alpha=[True,True])
    np.save(folder/'t02_roots.npy',planted)
    with kn5_patch.open_flat(main) as flat:
        arrays={}
        for i,suffix in enumerate(('014','041','075','079')):
            n=flat.nodes['1WALL_track_hedge_'+suffix];v,f=n.mesh(flat.data)
            arrays[f'v{i}']=v.copy();arrays[f'f{i}']=f.copy()
        np.savez_compressed(folder/'a03_full.npz',**arrays)

if __name__=='__main__':samples(Path(sys.argv[1]))
