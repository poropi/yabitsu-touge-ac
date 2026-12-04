"""P17 のモデル一覧から道路比較用の共通背景を抽出する。通常の Python で実行。"""
import configparser
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from yabitsu.kn5_patch import open_flat, world_vertices

WORK = ROOT / 'export/plants_std/work/p18/views'
INTEG = ROOT / 'export/plants_std/integrate'
TRACK = INTEG / 'build_p17.final/yabitsu'
CAMERAS = INTEG / 'work/p17_views/cameras.json'


def textures():
    sys.path.insert(0,str(ROOT/'export/plants_std/work/p16'))
    from road_dds import unpack
    WORK.mkdir(parents=True,exist_ok=True)
    hashes={}
    for edition,version,prefix in [('p08',2,'near'),('p16',4,'front'),('p18',5,'near')]:
        for species in ('sugi','hinoki','broadleaf'):
            src=ROOT/f'assets/landmarks/plants_std_g1v{version}/export/{prefix}_{species}.dds'
            dest=WORK/f'{edition}_{species}.npy'
            unpack(src,dest)
            hashes[dest.stem]={'dds':hashlib.sha256(src.read_bytes()).hexdigest(),
                               'gpu_mip_array':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (WORK/'textures_verified.json').write_text(json.dumps(hashes,indent=2))


def prepare():
    config = configparser.ConfigParser()
    config.read(TRACK / 'models_full_kitahara_up.ini')
    files = [section['FILE'] for section in config.values() if 'FILE' in section]
    texdir = WORK / 'textures'
    texdir.mkdir(exist_ok=True, parents=True)
    caches = {}
    for cam in json.loads(CAMERAS.read_text()):
        origin = world_vertices(np.array([cam['pos']]))[0]
        dest = WORK / cam['name']
        dest.mkdir(exist_ok=True)
        records = []
        for file in files:
            with open_flat(TRACK / file) as flat:
                groups = {}
                for node in flat.nodes.values():
                    if not node.sphere or not flat.data[node.end-1]:
                        continue
                    mat = node.material
                    if file=='yabitsu_trees_light.kn5' and mat != 0:
                        continue
                    if node.name.startswith(('env_city','env_signal','env_window')):
                        continue
                    x, _, z, radius = node.sphere
                    limit = 25000 if flat.materials[mat] in ('horizon','ground_far') else 600
                    if np.hypot(origin[0]-x, origin[1]+z)>limit+radius:
                        continue
                    v,f = node.mesh(flat.data)
                    xyz = world_vertices(v) - origin
                    if limit == 600:
                        xy = xyz[f,:2]
                        f = f[((xy.min(1) <= limit) & (xy.max(1) >= -limit)).all(1)]
                    if not len(f):
                        continue
                    vals, idx = np.unique(f.ravel(), return_inverse=True)
                    vv = v[vals]
                    mesh = np.column_stack((xyz[vals],vv[:,6:8],world_vertices(vv[:,3:6]))).astype('f4')
                    groups.setdefault(mat,[]).append((mesh, idx.reshape(-1,3).astype('i4')))
                for mat, parts in groups.items():
                    texture = flat.diffuse_textures[mat]
                    if texture is None:
                        continue
                    key = (file, texture)
                    if key not in caches:
                        lo, hi = flat.texture_ranges[texture]
                        raw = flat.data[lo:hi]
                        name = hashlib.sha256(raw).hexdigest()[:20]+'.npy'
                        caches[key] = name
                        if not (texdir / name).exists():
                            pic = Image.open(io.BytesIO(raw)).convert('RGBA')
                            pic.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                            np.save(texdir/name,np.asarray(pic))
                    offsets = np.cumsum([0]+[len(v) for v,f in parts[:-1]])
                    stem = f'bg_{len(records):04d}'
                    np.savez(dest/(stem+'.npz'),v=np.concatenate([v for v,f in parts]),
                             f=np.concatenate([f+off for (v,f),off in zip(parts,offsets)]).astype('i4'))
                    cutoff = flat.alpha_ref[mat] if flat.alpha_tested[mat] or flat.blend[mat] else -1.
                    records.append([stem,caches[key],cutoff,file,flat.materials[mat]])
        (dest/'background.json').write_text(json.dumps(records))
        print(cam['name'],len(records),flush=True)

if __name__=='__main__':
    textures()
    if '--textures-only' not in sys.argv:
        prepare()
