"""作業用M12のKN5から倉庫前の6株を抜く。元形状と元画像の対応は材質表から確認する。"""
from pathlib import Path
import sys
import numpy as np
from yabitsu.kn5_patch import open_flat
from p02_model import SRC,REF

def warehouse(path):
    arrays={};textures=[];alpha=[]
    with open_flat(path) as flat:
        for i,suffix in enumerate(('m04_bark','m07_plaza_hedge','m07_bank_leaf')):
            node=flat.nodes['m09_warehouse_'+suffix];v,f=node.mesh(flat.data)
            filename=flat.diffuse_textures[node.material]
            image=next(REF.glob('*_'+filename+'.png'))
            arrays.update({f'v{i}':v.copy(),f'f{i}':f.copy()})
            textures.append('../../../../../export/plants_std/ref/before_samples/'+image.name)
            alpha.append(flat.alpha_tested[node.material])
    np.savez_compressed(SRC/'samples/m14.npz',**arrays,textures=textures,alpha=alpha)
if __name__=='__main__':warehouse(Path(sys.argv[1]))
