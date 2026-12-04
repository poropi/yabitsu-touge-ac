"""G02c の刈り込み株、低木、花壇の小株。Blender内で使用。"""
import math
import random

from flora import PlantMesh


def make_shrubs(shrubs, height_xy, material):
    """配置規則の5要素を受ける。負のseedは花壇の小株。半径・高さ以内に全頂点を置く。"""
    mesh=PlantMesh(-math.inf)
    for x,y,h,radius,seed in shrubs:
        rng=random.Random(seed)
        rot=rng.random()*math.tau
        z=height_xy(x,y)-.006
        if seed<0:
            for k in range(4):
                a=rot+k*math.pi/4
                mesh.card(x,y,z,1.9*radius,h*rng.uniform(.88,1),a,4)
            continue
        # 丸く刈った低木の芯を角度の違う3面で作り、傾けた外周枝で上からの抜けを防ぐ。
        # 外周枝の葉の大きさは芯の絵から独立する。どの方向から見ても同一の枝面は重ならない。
        cap=seed%4
        for k in range(3):
            mesh.card(x,y,z+.065*h,1.86*radius,.88*h,rot+k*math.pi/3,cap)
        for k in range(9):
            a=rot+k*math.tau/9+rng.uniform(-.11,.11)
            c,s=math.cos(a),math.sin(a)
            d=.54*radius
            mesh.card(x+d*c,y+d*s,z+h*rng.uniform(.20,.27),radius*rng.uniform(.53,.69),
                      h*rng.uniform(.45,.61),a+math.pi/2,8 if seed%3 else 12,
                      lean=(radius*.21*c,radius*.21*s),flip=k%2==0)
        # 冠の上側に各1枚の枝を水平に近く張る。下からも上からも直交板の隙間が覗かない。
        for k in range(5):
            a=rot+k*math.tau/5
            c,s=math.cos(a),math.sin(a)
            d=.43*radius
            mesh.card(x+d*c,y+d*s,z+h*.72,radius*.74,h*rng.uniform(.16,.25),
                      a+math.pi/2,cap,lean=(-d*c,-d*s),flip=k%2==1)
    return mesh.finish(1,material)
