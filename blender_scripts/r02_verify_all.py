"""各blendを独立プロセスで検査する。書き出し先はR02見本ディレクトリだけ。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

from r02_pack import KIT,WORK,pack


def check(folder):
    slug=folder.name
    with (WORK/slug/'verify.log').open('w') as log:
        subprocess.run([shutil.which('blender'),'-b','--factory-startup','--python-exit-code','1',
                        '--python',str(Path(__file__).with_name('r02_verify.py').resolve()),'--',slug],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    result=pack(slug)
    print(slug,result['kn5_triangles'],flush=True)


if __name__=='__main__':
    folders=[KIT/s for s in sys.argv[1:]] or sorted(p.parent for p in KIT.glob('*/asset.json'))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(check,folders))
