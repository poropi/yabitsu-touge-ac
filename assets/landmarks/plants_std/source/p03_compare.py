"""P03 の各地域を、共通の照明・カメラで撮影する。"""
from pathlib import Path
import subprocess
import sys
import numpy as np
from p02_compare import draw_sheet
from p03_model import NAMES, SRC
from p02_model import sample

def render(key,root):
    out=root/key;out.mkdir(parents=True,exist_ok=True)
    if key=='a03':
        from p03_hedges import parts as hedge_parts
        parts=hedge_parts()+sample(key)
    else:parts=sample(key)
    arrays={}
    for i,(v,f,_,_) in enumerate(parts):
        arrays[f'v{i}']=v;arrays[f'f{i}']=f
    np.savez_compressed(out/'before.npz',**arrays,paths=[str(p[2]) for p in parts],alpha=[p[3] for p in parts])
    subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','--python',str(SRC/'p02_scene.py'),'--',key,str(out)],check=True)
    draw_sheet(key,out)
if __name__=='__main__':render(sys.argv[1],Path(sys.argv[2]).resolve())
