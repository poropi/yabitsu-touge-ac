"""北原の積みブロックと金網の絵をメートル単位の模様から描く。写真の画素は使用しない。"""
from pathlib import Path
from math import sqrt

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets/landmarks/kitahara_goal'
TILE = 1.8 * sqrt(2)


def field(rng, size, n):
    """両端がつながる2次元の乱数面。"""
    corners = rng.uniform(-1, 1, (n, n))
    axis = np.arange(size) * n / size
    lo = axis.astype(int)
    hi = (lo + 1) % n
    f = axis - lo
    f = f * f * (3 - 2*f)
    a = corners[np.ix_(lo, lo)]*(1-f) + corners[np.ix_(lo, hi)]*f
    b = corners[np.ix_(hi, lo)]*(1-f) + corners[np.ix_(hi, hi)]*f
    return a*(1-f[:, None]) + b*f[:, None]


def paint_stones(path):
    size = 768
    rng = np.random.default_rng(7074)
    axis = (np.arange(size)+.5)*TILE/size
    x, z = np.meshgrid(axis, axis[::-1])
    long = (x+z)/sqrt(2)
    short = (z-x)/sqrt(2)
    rough = field(rng, size, 105)
    fine = rng.normal(0, .8, (size, size))
    long += .0065*rough + .003*field(rng,size,25)
    short += .004*field(rng, size, 83) + .003*field(rng,size,19)
    row = np.floor(short/.30).astype(int)
    long += (row%2)*.225
    col = np.floor(long/.45).astype(int)
    u = long % .45
    v = short % .30
    edge = np.minimum.reduce([u,.45-u,v,.30-v])
    joint = np.clip((.013-edge)/.009, 0, 1)
    chips = .017 + .021*(.6+field(rng,size,26))**2 + .004*rough
    # 面の一方にのみ張り出しを残し、写真に見える短い斜めの影を作る。
    lip = np.clip(1-u/chips, 0, 1)*np.clip((v-.008)/.038,0,1)
    rim = np.exp(-((u-chips)/.005)**2) * (1-joint)
    light = np.exp(-((.30-v-.009)/.006)**2)
    fracture = field(rng,size,58) + .4*field(rng,size,97)
    chips_in_face = np.exp(-abs(fracture)*7)*np.clip(field(rng,size,9)+.4,0,1)
    mottling = field(rng,size,13)*6 + field(rng,size,60)*7.5 + rough*5 + fine*4 - chips_in_face*11
    # タイルをx/z方向へ1枚移すと斜め格子の添字は(+4,-6)/(+4,+6)ずれる。
    variation = 8*np.sin(col*np.pi/2 + row*np.pi/3)*np.cos(row*np.pi/3)
    grime = field(rng,size,5)
    lichen = np.clip(2.2*grime + .85*field(rng,size,33) + .28*rough - .75,0,1)
    for name, color, moss_amount in [('gray',[89,88,79],.32),('moss',[72,75,59],.82),('brown',[115,101,82],.20)]:
        tone = mottling + variation + 5*grime - 61*lip - 17*joint + 17*rim + 12*light
        art = np.asarray(color)[None,None,:] + tone[:,:,None]
        art += moss_amount*lichen[:,:,None]*np.array([-4,7,-15])
        lime = np.clip(3.8*field(rng,size,17)+2.8*field(rng,size,32)-4.3,0,1)
        art += ((24+64*lime)*lime*np.clip(1-edge/.033,0,1))[:,:,None]
        Image.fromarray(np.uint8(np.clip(art,0,255))).save(path/f'wall_{name}.png',optimize=True)
    height = 155 + 19*rough + 8*field(rng,size,31) + fine*3 - 92*joint - 39*lip + 15*rim
    Image.fromarray(np.uint8(np.clip(height,0,255))).save(path/'wall_relief.png',optimize=True)


def paint_wire(path):
    """細い線材だけ描いた透過タイル。単位は4目ずつ。"""
    size=128
    y,x=np.mgrid[:size,:size]+.5
    for name,color,thick in [('front',(106,97,81),1.15),('net',(101,131,102),.87)]:
        edge=np.minimum(abs(x%32-16),abs(y%32-16))
        pixels=np.empty((size,size,4),dtype=np.uint8)
        pixels[:,:,:3]=color
        pixels[:,:,3]=np.uint8(np.clip(thick+.5-edge,0,1)*(132 if name=="net" else 235))
        Image.fromarray(pixels).save(path/f'wall_wire_{name}.png',optimize=True)


if __name__ == '__main__':
    ASSETS.mkdir(parents=True,exist_ok=True)
    paint_stones(ASSETS)
    paint_wire(ASSETS)
