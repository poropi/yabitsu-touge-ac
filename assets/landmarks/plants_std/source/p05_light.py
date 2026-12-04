"""近景の広葉樹。地際から伸びる細幹を三叉にし、下枝から梢まで七つの房を渡す。"""
import sys
from functools import partial
import numpy as np
from model import UV
from p02_model import CARDS
from p04_light import BROAD_SIZE, build, physical_wood, leaf_patch


def broadleaf(mesh, height, radius, rng, variant):
    # Hは高さ、水平は元の平均樹冠半径を単位とする。A/Bで利き枝と奥行きを変える。
    mirror = -1 if variant=='b' else 1
    def point(x,y,z):
        return np.array([mirror*x*radius,y*radius,z*height])
    def wood(path, radii, sides):
        physical_wood(mesh,path,[r*height for r in radii],sides,'broadleaf')

    hinge = point(.025,-.005,.265 if variant=='a' else .31)
    root = np.array([0.,0.,-.3])
    wood([root,point(-.027,.012,.14),hinge],[.0115,.0095,.0084],5)
    arms = [
        [hinge,point(-.25,.05,.405),point(-.55,.12,.54),point(-.73,.15,.66)],
        [hinge,point(.17,-.08,.415),point(.49,-.16,.56),point(.78,-.24,.70)],
        [hinge,point(.005,.085,.48),point(.045,.27,.69),point(.085,.31,.86)],
    ]
    if variant=='b':
        arms[0][2:] = [point(-.49,.10,.54),point(-.72,.14,.64)]
        arms[1][2:] = [point(.45,.03,.56),point(.74,.11,.70)]
        arms[2][2:] = [point(-.13,.15,.67),point(-.20,.22,.81)]
    for arm in arms:
        wood(arm,[.0069,.0055,.0032,0],4)
    low = point(-.91,-.19,.485 if variant=='a' else .455)
    back = point(.75,.50,.625) if variant=='a' else point(.55,.47,.635)
    for base,tip in ((arms[0][1],low),(arms[1][1],back)):
        wood([base,tip],[.0044,.0010],3)
    bark_end = len(mesh.faces)
    # 七房の肩を一部重ねる。左右に張る下枝と高さの異なる二つの肩は別の輪郭を作る。
    lobes = [
        (low, (.90,.99,.181), 5), (arms[0][-1],(1.13,1.24,.265),6),
        (arms[0][2]*.44+arms[2][-1]*.56,(1.19,1.34,.255),5),
        (back,(1.10,1.25,.229),5), (arms[1][-1],(1.09,1.32,.255),6),
        (arms[2][-1],(1.14,1.25,.271),5),
        (arms[1][2]*.56+arms[2][2]*.44+point(.03,-.25,.065),(1.21,1.25,.253),5)
    ]
    for n,(center,span,count) in enumerate(lobes):
        ids=np.array([2,7,12,1+(n%2)*2,6+(n%2)*2,11])[:count]
        xyz=CARDS[ids].copy()
        a=rng.uniform(0,2*np.pi)
        xyz[:,:,:2]=xyz[:,:,:2]@[[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]
        size=np.array(span)*[radius,radius,height]
        xyz=(xyz-(xyz.max((0,1))+xyz.min((0,1)))*.5)/np.ptp(xyz,axis=(0,1))
        for idx,quad in zip(ids,xyz*size+center):
            tile=UV[idx]
            local=np.c_[tile[:,0]*4-idx%4,(1-tile[:,1])*4-idx//4]
            pixel=local*BROAD_SIZE+[1024+idx%5*BROAD_SIZE,1024+idx//5*BROAD_SIZE]
            uv=pixel/2048
            uv[:,1]=1-uv[:,1]
            normals=(quad-center)/size+[0,0,.84]
            normals/=np.linalg.norm(normals,axis=1)[:,None]
            leaf_patch(mesh,quad,uv,normals)
    assert bark_end==92 and len(mesh.faces)==240
    return bark_end


if __name__=='__main__':
    for variant in sys.argv[1:] or ['a','b']:
        assert variant in ('a','b')
        build('near_broadleaf_'+variant,partial(broadleaf,variant=variant))
