"""G1。1本ずつ元と同じ根元・寸法で出力し、葉の表裏を含む予算を検算する。"""
import os,sys,json,subprocess,shutil
from pathlib import Path
import numpy as np
from model import Mesh,UV,write_json
from p02_model import ASSET,OUT,SRC,CARDS
from p04_conifer_atlas import LIGHT,ATLAS,BROAD_SIZE,bake
from p04_compare import sheet

NAMES=[f'near_{species}_{v}' for species in ('sugi','hinoki','broadleaf') for v in 'ab']
TEXTURE='../'+ATLAS

def direction(a):
    return np.array([np.cos(a),np.sin(a),0.])

def physical_wood(mesh,path,radii,sides,species):
    start=len(mesh.uvs)
    mesh.limb(np.array(path,float),radii,sides,.24)
    uv=np.asarray(mesh.uvs[start:])
    section=('sugi','hinoki','broadleaf').index(species)
    mesh.uvs[start:]=np.c_[.502+section*.166+(uv[:,0]-.503)*.326,.003+(uv[:,1]-.003)*.428].tolist()

def leaf_patch(mesh,coords,uv,normal):
    start=len(mesh.faces)
    mesh.patch(coords,uv,normal)
    mesh.faces.extend(tuple(reversed(f)) for f in mesh.faces[start:].copy())

def conifer(mesh,species,h,r,rng):
    cedar=species=='sugi'
    # 24面の四角幹＋4面の梢。残り216面を27本の折れた枝の表裏に割く。
    path=np.array([[0,0,-.30],[0,0,h*.31],[.015,-.04,h*.69],[.03,.03,h*.91],[.035,.04,h]])
    physical_wood(mesh,path,[h*.018,h*.014,h*.009,h*.004,0],4,species)
    bark_end=len(mesh.faces)
    phase=rng.uniform(0,6.28)
    count=[4,4,4,4,4,4,3] if cedar else [4,5,4,4,4,3,3]
    for j,n in enumerate(count):
        t=j/(len(count)-1)
        level=(.46+.54*t) if cedar else (.44+.56*t)
        span=r*(1-.80*t**1.22)*(.97 if cedar else 1.05)
        phase+=2.4+rng.uniform(-.35,.35)
        for i in range(n):
            a=phase+i*2*np.pi/n+rng.uniform(-.24,.24)
            side=direction(a);across=direction(a+np.pi/2)
            reach=span*rng.uniform(.85,1.10)
            top=h*level+rng.uniform(-.017,.017)*h*(1-t)
            droop=h*((.143-.095*t) if cedar else (.097-.065*t))*rng.uniform(.80,1.22)
            w=span*(.82 if cedar else .93)*rng.uniform(.92,1.16)
            # 主枝が左右に分かれる。2枚は独立した枝先で奥行きも稜線も一致させない。
            for k,sign in enumerate((-1,1)):
                leaf_heading=a+sign*rng.uniform(.26,.66)
                out=direction(leaf_heading);lat=direction(leaf_heading+np.pi/2)
                width=w*rng.uniform(.67,1.04)
                base=side*reach*.11+across*sign*width*.06+[0,0,top-droop*rng.uniform(0,.24)]
                roll=rng.uniform(.18,.62)*sign
                lateral=lat*width+np.array([0,0,width*roll])
                tip=base+out*reach*rng.uniform(.88,1.16)-[0,0,droop*(.78 if cedar else .46)]
                # 根元付近は水平に広がり、外葉の先が縦に巻き込む。先端の垂れは樹冠幅に応じる。
                tip_lateral=lat*width*.85+[0,0,width*roll*.41]
                p=[base-lateral*.57,base+lateral*.57,tip+tip_lateral,tip-tip_lateral-out*width*.23-[0,0,width*.31]]
                col=rng.integers(0,2);y=0 if cedar else 512
                u0,u1=(1024+512*col+np.array([4,508]))/2048
                vt=1-(y+4)/2048;vb=1-(y+508)/2048
                normal=out*.35+lat*roll+[0,0,.86];normal/=np.linalg.norm(normal)
                leaf_patch(mesh,p,[(u0,vt),(u1,vt),(u1,vb),(u0,vb)],[normal]*4)
    return bark_end

def broadleaf(mesh,h,r,rng):
    phase=rng.uniform(0,6.28);side=direction(phase)
    root=np.array([0.,0.,-.3]);fork=side*.24+[0,0,h*.39]
    top=-side*.32+[0,0,h*.88]
    physical_wood(mesh,[root,root*.48+fork*.52,fork,top],[h*.027,h*.022,h*.017,.07],6,'broadleaf')
    centers=[]
    for j in range(5):
        t=j/4;out=direction(phase+j*2.4);center=out*r*(.59-.39*t)+[0,0,h*(.57+.31*t)]
        base=fork+t*.68*(top-fork)
        physical_wood(mesh,[base,base*.49+center*.51-[0,0,h*.029],center],[h*(.014-.007*t),h*.007,.02],3,'broadleaf')
        centers.append(center)
    bark_end=len(mesh.faces)
    for j,center in enumerate(centers):
        a=phase+j*1.72;c,s=np.cos(a),np.sin(a)
        ids=[2,7,12,1,6,11,3,8][:8 if j==4 else 7]
        xyz=CARDS[ids].copy();xyz[:,:,:2]=xyz[:,:,:2]@[[c,s],[-s,c]]
        xyz=(xyz-(xyz.max((0,1))+xyz.min((0,1)))*.5)/np.ptp(xyz,axis=(0,1))
        geo=xyz*[r*1.56,r*1.42,h*.47]+center
        for idx,p in zip(ids,geo):
            old=UV[idx];local=np.c_[old[:,0]*4-idx%4,(1-old[:,1])*4-idx//4]
            pixel=local*BROAD_SIZE+[1024+idx%5*BROAD_SIZE,1024+idx//5*BROAD_SIZE]
            uv=pixel/2048;uv[:,1]=1-uv[:,1]
            normals=(p-center)/[r,r,h*.47]+[0,0,.83];normals/=np.linalg.norm(normals,axis=1)[:,None]
            leaf_patch(mesh,p,uv,normals)
    return bark_end

def build(name, broadleaf_builder=broadleaf):
    idx=NAMES.index(name);rng=np.random.default_rng(613802+idx)
    old=np.load(LIGHT/'export'/(name+'.npz'));pts=old['verts']
    h=pts[:,2].max();r=np.ptp(pts[:,:2],axis=0).mean()*.5
    species=name.split('_')[1];m=Mesh()
    bark_end=broadleaf_builder(m,h,r,rng) if species=='broadleaf' else conifer(m,species,h,r,rng)
    v=np.asarray(m.verts);norm=np.asarray(m.normals)
    raw=v.copy()
    for axis in range(3):
        for sign in (-1,1):
            take=raw[:,axis]*sign>0
            goal=(pts[:,axis]*sign).max()
            scale=goal/(raw[take,axis]*sign).max()
            v[take,axis]*=scale;norm[take,axis]/=scale
    norm/=np.linalg.norm(norm,axis=1)[:,None]
    f=np.array(m.faces,'i');assert len(f)==len(old['faces']) and 240<=len(f)<=244
    np.savez_compressed(OUT/(name+'.npz'),verts=v.astype('f'),uvs=np.array(m.uvs,'f'),faces=f,normals_blender=norm.astype('f'))
    info=json.loads((OUT/'models.json').read_text())
    record=dict(name=name,species=species,distance='near',height_m=float(h),width_m=float(np.ptp(v[:,0])),depth_m=float(np.ptp(v[:,1])),
                triangles=len(f),before_triangles=len(old['faces']),supplied_triangles=len(old['faces']),triangle_limit=244,
                triangle_count_includes_backfaces=True,backface_culling=True,texture=TEXTURE,texture_dark=TEXTURE,textures=[TEXTURE],npz=name+'.npz',
                sample_origin_blender=[0,0,0],input_groups=[[0]],individuals=[dict(root=[0,0,0],group=0,label=species,start=0,end=len(f))],
                parts=[dict(name='幹・枝',texture=TEXTURE,face_start=0,face_end=bark_end),
                       dict(name='両面の葉房',texture=TEXTURE,face_start=bark_end,face_end=len(f))])
    info['models']=[q for q in info['models'] if q['name']!=name]+[record]
    write_json(OUT/'models.json',info)
    return old

def render(root,names):
    out=root/'g1';out.mkdir(exist_ok=True,parents=True)
    for name in names:
        j=NAMES.index(name);old=build(name);p=out/name;p.mkdir(exist_ok=True)
        v=old['verts'];uv=old['uvs']
        data=np.c_[v[:,[0,2,1]]*[1,1,-1],np.zeros_like(v),uv[:,0],1-uv[:,1]]
        np.savez_compressed(p/'before.npz',v0=data,f0=old['faces'],paths=[str(LIGHT/'trees_light.png')],alpha=[True])
        subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','--python',str(SRC/'p02_scene.py'),'--',name,str(p)],
                       check=True,env=dict(os.environ,PLANT_LEVEL_CAMERA=''))
        for img in p.glob('0_*.png'):shutil.copyfile(img,out/(str(j)+img.name[1:]))
    if all((out/f'{j}_far_after.png').exists() for j in range(6)):sheet('g1',out)
if __name__=='__main__':
    bake();render(Path(sys.argv[1]).resolve(),sys.argv[2:] or NAMES)
