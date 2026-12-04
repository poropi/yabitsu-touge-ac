"""Paint clipped broadleaf and needle sprays. All artwork is seeded geometry."""
import hashlib
from math import cos, sin

import numpy as np
from PIL import Image, ImageDraw


def _paint_leaf(draw, x, y, dx, dy, width, color):
    length = max(.001, (dx*dx+dy*dy)**.5)
    wx = -dy*width/length
    wy = dx*width/length
    draw.polygon([(x,y),(x+.43*dx+wx,y+.43*dy+wy),(x+dx,y+dy),
                  (x+.58*dx-wx,y+.58*dy-wy)],fill=color)
    draw.line([(x+.2*dx,y+.2*dy),(x+.76*dx,y+.76*dy)],
              fill=tuple(min(255, v+10) for v in color))


def _color(rgb, light):
    return tuple(max(0,min(255,round(v+light))) for v in rgb)


def crown_tile(name, rgb, style, size):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little'))
    pine = style == 'pine_crown'
    copper = name.endswith('hedge_red_foliage_4')
    base_rgb = (77,85,44) if copper else rgb
    canvas = Image.new('RGB',(size,size),_color(base_rgb,-11))
    draw = ImageDraw.Draw(canvas)
    # Texture relief comes from many oriented leaf overlaps on top of the
    # darker inner crown. Only the small sprays use alpha testing.
    for _ in range(420 if pine else 190):
        length = rng.uniform(3,10)*size/64
        a = rng.uniform(-3.1,3.1)
        x,y = rng.uniform(-5,size+5,2)
        light = rng.normal(0,14)+6*sin(.19*x+.09*y)
        _paint_leaf(draw,x,y,length*cos(a),length*sin(a),
                    length*(.12 if pine else .30),
                    _color((143,85,47) if copper and rng.random()<.52 else base_rgb,light))
    return canvas


def spray_tile(rgb, style, size=128):
    pine = style == 'pine_spray'
    rng = np.random.default_rng(1071 if pine else 1217)
    s = size*2
    canvas = Image.new('RGBA',(s,s),(*rgb,0))
    draw = ImageDraw.Draw(canvas)
    # In UV the root sits halfway along the base. Three climbing twigs
    # follow the triangular usable area and terminate just below its tip.
    for root_x, tip_x, tip_y in ((.48,.32,.50),(.5,.51,.09),(.51,.68,.46)):
        for i in range(3 if pine else 1):
            x0 = s*(root_x+rng.uniform(-.035,.035))
            y0 = s*.97
            x1 = s*(tip_x+rng.uniform(-.03,.03))
            y1 = s*(tip_y+rng.uniform(-.025,.025))
            draw.line((x0,y0,x1,y1),fill=(*_color(rgb,-26),255),width=max(2,s//80))
            for j in range(17 if pine else 9):
                t = (j+.4)/(17 if pine else 9)
                x,y = x0+(x1-x0)*t,y0+(y1-y0)*t
                direction = 1 if j%2 else -1
                dx = direction*s*rng.uniform(.065,.17)*(1-.40*t)
                dy = -s*rng.uniform(.075,.20)
                _paint_leaf(draw,x,y,dx,dy,s*(.011 if pine else .039),
                            _color(rgb,rng.uniform(-16,25)))
    return canvas.resize((size,size),Image.Resampling.LANCZOS)
