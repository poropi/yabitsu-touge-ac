"""P08の幹と分枝位置から、独立した小枝の三角形を作る。"""
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
from orient import orient_leaves

BASE=Path(__file__).resolve().parents[1]
OLD=BASE.parent/'plants_std_g1v2'
OUT=BASE/'export'
WORK=BASE.parents[2]/'export/plants_std/work/p16'
spec=importlib.util.spec_from_file_location('p08_tree',OLD/'source/build_models.py')
p08=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p08)
up=np.array([0.,0.,1.])

class Skeleton(p08.TreeMesh):
    def __init__(self,species):
        super().__init__(species)
        self.axes=[]
    def sprig(self,root,delta,*args,**kwargs):
        self.axes.append((root,delta,args[2]==2))
        super().sprig(root,delta,*args,**kwargs)

def compact(model,keep,path):
    faces=model['faces'][keep]
    ids,remap=np.unique(faces,return_inverse=True)
    np.savez_compressed(path,**{k:model[k][ids] for k in ('verts','uvs','normals_blender')},
                        faces=remap.reshape(faces.shape).astype('i4'),leaf_start=np.int32(keep[:int(model['leaf_start'])].sum()))

def build(old):
    name=old['name']; species=old['species']; variant=name[-1]
    rng=np.random.default_rng(8109+['sugi','hinoki','broadleaf'].index(species)*255+(variant=='b')*742)
    src=np.load(OLD/'export'/old['npz'])
    low,high=src['verts'].min(0),src['verts'].max(0)
    h=high[2];r=(high-low)[:2].mean()*.5
    sk=Skeleton(species)
    if species=='broadleaf': wood=p08.broadleaf(sk,h,r,rng,variant)
    else: wood=p08.conifer(sk,species,h,r,rng)
    ranges=np.array(sk.vertices)
    def project(v):
        return np.where(v<0,v*low/ranges.min(0),v*high/ranges.max(0))
    mesh=p08.TreeMesh('broadleaf')
    v=src['verts']; f=src['faces']; uv=src['uvs']; norms=src['normals_blender']
    def bark_uv(uv):
        x,y=uv.T
        if species=='broadleaf': x=(x-.881)/.112
        else: x=(x-.519)/.461; y=(y-.018)/.464
        return np.column_stack([.91+.081*x,.02+.96*y])
    for face in f[:wood]:
        mesh.polygon(v[face],norms[face],bark_uv(uv[face]))
    rng=np.random.default_rng(16400+int(variant=='b')+173*['sugi','hinoki','broadleaf'].index(species))
    axes=[]
    thin=[]
    for root,delta,secondary in sk.axes:
        a,b=project(root),project(root+delta)
        axes.append((a,b))
        before=len(mesh.uv)
        if secondary:thin.append(len(mesh.faces))
        mesh.wood([a,b],[max(.018,.013*np.linalg.norm(b-a)),0],3,rng.uniform(0,3))
        newuv=np.array(mesh.uv[before:]);newuv[:,0]=.91+.081*(newuv[:,0]-.881)/.112
        mesh.uv[before:]=newuv.tolist()
    start=len(mesh.faces)
    goal=954 if species=='broadleaf' else 700
    budget=goal+2*len(thin)-start
    lengths=np.array([np.linalg.norm(b-a) for a,b in axes])
    weights=lengths**.72
    portions=(budget-2*len(axes))*weights/weights.sum()
    per_axis=np.floor(portions).astype(int)+2
    per_axis[np.argsort(per_axis-2-portions)[:budget-per_axis.sum()]]+=1
    leaf_uv=[(.015,.014),(.872,.014),(.443,.975)]
    terminal=[]
    for k,((a,b),count) in enumerate(zip(axes,per_axis)):
        vdir=b-a; bearing=np.arctan2(vdir[1],vdir[0])
        for j in range(count):
            t=(j+rng.uniform(.25,.9))/count*.94
            if j==count-1: t=.92
            terminal.append(j==count-1)
            anchor=a+vdir*t
            phi=bearing+(-1)**j*rng.uniform(.50,1.34)*(1-.28*t)
            radial=np.arctan2(anchor[1],anchor[0])+rng.uniform(-.64,.64)
            top=np.clip((anchor[2]/h-.68)/.32,0,1)
            tilt=np.deg2rad(rng.uniform(6,24)+top*rng.uniform(18,57))
            n=np.array([np.cos(radial)*np.sin(tilt),np.sin(radial)*np.sin(tilt),-np.cos(tilt)])
            along=np.array([np.cos(phi),np.sin(phi),0.])
            along-=n*(along@n);along=p08.unit(along)
            width_dir=p08.unit(np.cross(n,along))
            area=rng.uniform(.45,.90)*(1-.10*top)
            length=np.sqrt(2*area)*rng.uniform(.96,1.15)
            width=2*area/length
            # 底辺中央の枝軸を木質部に密着させる。
            base=anchor-along*length*.012
            points=np.array([base+width_dir*width*.5,base-width_dir*width*.5,base+along*length])
            mesh.polygon(points,[n]*3,leaf_uv)
    vertices=np.array(mesh.vertices); faces=np.array(mesh.faces,'i4')
    # 根元を固定し、枝の左右・高さをP08の樹形寸法に合わせる。
    for d in (0,1):
        x=vertices[:,d]
        x[:]=np.where(x<0,x*low[d]/x.min(),x*high[d]/x.max())
    leaf_ids=faces[start:]
    lz=vertices[leaf_ids,2]; lower=float(v[f[wood:],2].min())
    z=vertices[:,2].copy()
    # 木質の骨組みとすべての付け根に同じ連続変換をかける。
    vertices[:,2]=np.interp(z,[-.30,0.,lz.min(),z.max()],[-.30,0.,lower,h])
    normals=np.array(mesh.normals)
    # 変換後の各小枝について面積範囲を守る。付け根と長さを固定して幅を調整する。
    if species=='broadleaf':
        # 三叉の横枝が作る肩を上げ、下枝の空間と横に張る樹冠を分ける。
        z=vertices[:,2];rad=np.linalg.norm(vertices[:,:2],axis=1)
        vertices[:,2]+=1.75*np.clip(rad/3.9,0,1)*np.clip((z-4)/3,0,1)*np.clip((h-z)/5,0,1)
    # 小枝の根元を保ったまま張りを出す。外寸の合わせ込みと交互に行う。
    target=rng.uniform(.81,1.16,len(leaf_ids))
    # 梢だけは面を小さくし、中心へ集まる先端の輪郭を保つ。
    if species!='broadleaf':
        ht=vertices[leaf_ids,:][:,:,2].mean(1)/h
        target*=1-.53*np.clip((ht-.74)/.26,0,1)
    vertices[leaf_ids]=orient_leaves(vertices[leaf_ids],species)
    # 樹冠の外側に、枝先から下がる葉房を混ぜる。梢と中段が同じ傾斜で重ならないようにする。
    crowns=vertices[leaf_ids]
    centers=crowns[:,:2].mean(1)
    heights=centers[:,2]
    outward=np.linalg.norm(centers[:,:2],axis=1)
    weights=np.clip((heights-(7 if species=='broadleaf' else 7.5))/4,0,1)
    hang=(rng.random(len(crowns)) < weights*(.55 if species=='broadleaf' else .43)) & (outward>.65)
    # 低い針葉樹の木質の枝先も、短く垂れる房で包む。
    if species!='broadleaf':
        hang|=np.array(terminal) & (heights<11) & (outward>1.)
    for j in np.flatnonzero(hang):
        p,q,tip=crowns[j];base=(p+q)/2
        edge=(p-q)/2; mid=tip-base
        heading=np.arctan2(mid[1],mid[0])
        pitch=-rng.uniform(.30,1.04)*(.79 if species=='broadleaf' else 1.)
        roll_scale=1.
        if heights[j]<11. and species=='sugi':
            pitch*=.64
            roll_scale=.60
        elif heights[j]<11. and species=='hinoki':
            pitch=-(1.34-.16*pitch) if heights[j]<4.8 else pitch*(.12 if heights[j]<8.5 else .45)
            roll_scale=.12 if heights[j]<8.5 else .45
        axis=np.array([np.cos(heading)*np.cos(pitch),np.sin(heading)*np.cos(pitch),np.sin(pitch)])
        wing=np.array([-np.sin(heading),np.cos(heading),0.])
        roll=rng.uniform(-.78,.78)*(.79 if species=='broadleaf' else roll_scale)
        wing=wing*np.cos(roll)+np.cross(axis,wing)*np.sin(roll)
        crowns[j]=[base+wing*np.linalg.norm(edge),base-wing*np.linalg.norm(edge),base+axis*np.linalg.norm(mid)]
    vertices[leaf_ids]=crowns
    for step in range(12):
        p,q,tip=vertices[leaf_ids].transpose(1,0,2)
        roots=(p+q)/2
        areas=np.linalg.norm(np.cross(q-p,tip-p),axis=1)*.5
        vertices[leaf_ids]=roots[:,None,:]+(vertices[leaf_ids]-roots[:,None,:])*np.sqrt(target/areas)[:,None,None]
        for d in range(3):
            x=vertices[:,d]
            x[:]=np.where(x<0,x*low[d]/x.min(),x*high[d]/x.max())
    # 実寸の面法線は表裏判定に使う。照明法線は木のふくらみを表す方向と合成する。
    p,q,t=vertices[leaf_ids].transpose(1,0,2)
    cross=np.cross(q-p,t-p)
    face_n=cross/np.linalg.norm(cross,axis=1)[:,None]
    center=(p+q+t)/3
    outward=center.copy();outward[:,2]*=.18
    outward/=np.linalg.norm(outward,axis=1)[:,None]
    shade=outward*.80+face_n*.20; shade/=np.linalg.norm(shade,axis=1)[:,None]
    normals[leaf_ids]=shade[:,None,:]
    # 垂下する葉房の一部に外表を向ける。背面カリングで裏側が露出する枝に表面を配る。
    turn=hang & (rng.random(len(hang))<.54)
    faces[start:][turn]=faces[start:][turn][:,[1,0,2]]
    face_n[turn]*=-1
    shade=outward*.80+face_n*.20; shade/=np.linalg.norm(shade,axis=1)[:,None]
    normals[leaf_ids]=shade[:,None,:]
    areas=np.linalg.norm(cross,axis=1)*.5
    assert len(faces)==goal+len(thin)*2 and areas.min()>=.30 and areas.max()<=1.20, (name,areas.min(),areas.max())
    data=np.c_[vertices,mesh.uv,normals].astype('f4')
    packed,inv=np.unique(data,axis=0,return_inverse=True)
    # 細い二次枝では下面の樹皮だけを描く。幹と主枝には周囲の三面をすべて残す。
    keep=np.ones(len(faces),bool)
    for offset in thin:
        tri=vertices[faces[offset:offset+3]]
        normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        keep[offset:offset+3]=False
        keep[offset+np.argmin(normals[:,2])]=True
    payload=dict(verts=packed[:,:3],uvs=packed[:,3:5],normals_blender=packed[:,5:],faces=inv.ravel()[faces].astype('i4'),leaf_start=np.int32(start))
    raw=WORK/'fullwood';raw.mkdir(exist_ok=True)
    np.savez_compressed(raw/old['npz'],**payload,export_face_mask=keep)
    with np.load(BASE/'source/clearance_adjustments.npz') as fit:
        fingerprint=hashlib.sha256(payload['verts'].tobytes()+payload['faces'].tobytes()).hexdigest()
        assert fingerprint==str(fit[name+'_hash']), '形状が変わったためP14固定配置で離隔を再検査する必要がある'
        ix=fit[name+'_ix']
        payload['verts'][ix]=fit[name+'_v']
        payload['normals_blender'][ix]=fit[name+'_n']
    compact(payload,keep,OUT/old['npz'])
    start-=2*len(thin)
    key=f'../front_{species}.png'
    entry=dict(old,triangles=goal,supplied_triangles=goal,triangle_limit=1000,texture=key,texture_dark=key,textures=[key],dds=f'front_{species}.dds',individuals=[dict(old['individuals'][0],end=goal)],parts=[dict(name=n,texture=key,face_start=a,face_end=b) for n,a,b in [('幹・枝',0,start),('小枝（独立三角形）',start,goal)]])
    with np.load(OUT/old['npz']) as final:
        finished=final['verts']
        a,b,c=finished[final['faces'][start:]].transpose(1,0,2)
        cross=np.cross(b-a,c-a)
        areas=np.linalg.norm(cross,axis=1)*.5
        vertical=cross[:,2]/(2*areas)
        assert areas.min()>=.3 and areas.max()<=1.2
        np.testing.assert_array_equal([finished.min(0),finished.max(0)],[low,high])
        stats={'wood':start,'leaves':goal-start,'area_quantiles':np.quantile(areas,[0,.1,.5,.9,1]).tolist(),
               'faces_up':int((vertical>0).sum()),'faces_down':int((vertical<0).sum()),
               'angle_from_horizontal_deg':np.rad2deg(np.quantile(np.arccos(np.clip(np.abs(vertical),0,1)),[0,.1,.5,.9,1])).tolist(),
               'bounds':[finished.min(0).tolist(),finished.max(0).tolist()]}
    print(name,stats,flush=True)
    return entry,stats
if __name__=='__main__':
    cat=json.loads((OLD/'export/models.json').read_text())
    built=[build(r) for r in cat['models']]
    cat['models']=[r for r,s in built]
    cat['material'].update(texture='../front_sugi.png',alternate='../front_sugi.png',alpha_ref=.5)
    (OUT/'models.json').write_text(json.dumps(cat,indent=2,ensure_ascii=False)+'\n')
    (WORK/'shape.json').write_text(json.dumps({r['name']:s for r,s in built},indent=2)+'\n')
    (WORK/'fullwood/models.json').write_bytes((OUT/'models.json').read_bytes())
