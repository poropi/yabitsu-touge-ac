"""蓑毛用の壁面四種・網目を原寸の繰り返し寸法に合わせて生成する。実写は入力しない。"""
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent / "textures"
SHARED = OUT.parents[1] / "kominoge_around/textures"
rng = np.random.default_rng(41173)
n = 768
y, x = np.mgrid[0:n, 0:n] / n


def noise(sigma):
    a = gaussian_filter(rng.normal(size=(n, n)), sigma, mode="wrap")
    return a / a.std()


def masonry(name, kind, base):
    fine, grain, weather = noise(.5), noise(2.2), noise(24)
    warp = noise(5) * .016 + noise(17) * .014
    if kind == "rubble":
        pts = [(i + rng.uniform(.12, .88), j + rng.uniform(.08, .92)) for i in range(7) for j in range(6)]
        samples = np.array(pts)
        copies = np.concatenate([samples + (dx*7, dy*6) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        d, idx = cKDTree(copies).query(np.dstack((x*7+2*warp, y*6+2*warp)), k=2)
        edge = d[:,:,1] - d[:,:,0]
        stone = np.clip((edge-.018)/.18, 0, 1)
        tone = rng.uniform(-19, 14, 42)[idx[:,:,0] % 42]
    else:
        if kind == "oblique":
            v = 10*(y-x)+warp
            u = 6*(x+y)+.5*(np.floor(v).astype(int)%2)+warp
            count_u, count_v = 6, 10
        elif kind == "brick":
            v = y*20 + warp*.10
            u = x*8 + np.floor(v)%2*.5 + warp*.10
            count_u, count_v = 8, 20
        else:
            v = y * 8 + warp * .08
            u = x * 4 + warp * .08
            count_u, count_v = 4, 8
        r, c = np.floor(v).astype(int), np.floor(u).astype(int)
        edge = np.minimum(np.minimum(v%1, 1-v%1), np.minimum(u%1, 1-u%1)*1.5)
        stone = np.clip((edge - .004)/(.077 if kind == "oblique" else .022), 0, 1)
        tone = rng.uniform(-11, 11, (count_v, count_u))[r % count_v, c % count_u]
    moss = np.clip((weather + .5*grain - .55)*.52, 0, 1)
    height = .88*stone + .12*grain + .05*fine
    shade = 7*fine+5.1*grain+4.8*weather+tone*stone + (1-stone)*(31 if kind=="brick" else -26)
    col = np.asarray(base)+shade[:,:,None]+moss[:,:,None]*[-19,-11,-22]
    Image.fromarray(np.uint8(np.clip(col, 0, 255))).save(OUT/f"m03_{name}.png")
    slope_x = .5*(np.roll(height,1,1)-np.roll(height,-1,1))
    slope_y = .5*(np.roll(height,-1,0)-np.roll(height,1,0))
    norm = np.dstack((slope_x, slope_y, np.ones_like(height)))
    norm /= np.linalg.norm(norm, axis=2, keepdims=True)
    Image.fromarray(np.uint8(127.5*(1+norm))).save(OUT/f"m03_{name}_normal.png")


def main():
    OUT.mkdir(exist_ok=True)
    masonry("dark_stone","oblique",(74,75,74))
    masonry("warm_stone","oblique",(130,119,103))
    masonry("rubble","rubble",(115,111,98))
    masonry("garden_block","garden",(144,141,128))
    masonry("gate_clinker","brick",(68,66,61))
    size=256
    yy,xx=np.mgrid[:size,:size]/size
    a=np.minimum(np.abs((xx+yy+.5)%1-.5),np.abs((xx-yy+.5)%1-.5))
    for name,rgb in [("green_mesh",(56,95,58)),("mint_mesh",(155,180,167))]:
        out=np.empty((size,size,4),np.uint8)
        out[:,:,:3]=rgb
        out[:,:,3]=np.clip((.047-a)*size*3,0,1)*255
        Image.fromarray(out).save(OUT/f"m03_{name}.png")
    for tex in ("broadleaf","crown","clip","needles"):
        shutil.copyfile(SHARED/f"road_{tex}.png", OUT/f"m03_{tex}.png")


if __name__ == "__main__":
    main()
