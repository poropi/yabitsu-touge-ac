"""元の当たり面を保存し、その内側で葉の肩が丸くなるように道ぞいの4列を作る。"""
import json
import numpy as np
from p02_model import SRC,REF,OUT,xyz,write_json,Mesh

SITES=('014','041','075','079')
TEXTURE='../roadside_hedges.png'
def parts():
    data=np.load(SRC/'samples/a03_full.npz')
    items=[(data[f'v{i}'],data[f'f{i}'],REF/'a03_hedge.dds.png',False) for i in range(4)]
    return items

def build():
    items=parts();mesh=Mesh();plants=[];materials=[];supports={};spans=[]
    for g,(v,f,_,_) in enumerate(items):
        points=xyz(v[:,:3]);rings=points.reshape(-1,4,3)
        path=(rings[:,0]+rings[:,3])*.5
        supports[str(g)]=path.tolist()
        name='1WALL_track_hedge_'+SITES[g]
        first=len(mesh.faces);offset=len(mesh.verts)
        mesh.verts.extend(points);mesh.faces.extend(f+offset)
        normals=np.zeros_like(points)
        fn=np.cross(points[f[:,1]]-points[f[:,0]],points[f[:,2]]-points[f[:,0]])
        for j in range(3):np.add.at(normals,f[:,j],fn)
        normals/=np.maximum(1e-10,np.linalg.norm(normals,axis=1)[:,None])
        mesh.normals.extend(normals);mesh.uvs.extend([[.12,.12]]*len(v))
        plants.append(dict(label=name,object_name=name,root=path[len(path)//2].tolist(),group=g,start=first,end=len(mesh.faces),collision=True,render=False))
        materials.append(dict(name='当たり判定・非表示',face_start=first,face_end=len(mesh.faces),texture='../satoyama_summer.png'))
        # 支給サンプル041の断面13～29を継ぎ目にし、切り出しと全長を同じ形で比較できるようにする。
        last=len(rings)-1
        cuts=(list(range(0,13,4))+list(range(13,30,4))+[34,last] if g==1 else list(range(0,last,4))+[last])
        cuts=sorted(set(cuts))

        def section(t):
            i=min(int(t),last-1)
            return rings[i]+(t-i)*(rings[i+1]-rings[i])
        def point(t,across,level):
            left,lt,rt,right=section(t)
            return left+(right-left)*across+(lt-left)*level
        def tex(u,v,end_on=False):
            x=(1542+u*499) if end_on else (6+u*1523)
            return [x/2048,1-(512*g+506-v*500)/2048]
        first=len(mesh.faces)
        for j,(start,end) in enumerate(zip(cuts,cuts[1:])):
            face_start=len(mesh.faces)
            middle=(start+end)*.5
            # 前後に二列、株の肩が少し内側へ傾く。輪郭同士を重ねて境に縦の線が出ないようにする。
            aa=max(0,start-.62);bb=min(last,end+.62)
            if g==1:
                if start in (13,29):aa=start
                if end in (13,29):bb=end
            for layer in (0,1):
                phases=(aa,middle+(.27 if layer else -.23),bb)
                side=[.02,.20,.05] if layer==0 else [.88,.99,.84]
                shoulders=[.46,.57,.38] if layer==0 else [.57,.40,.68]
                if start==0:side[0]=shoulders[0]=.43+.14*layer
                if end==last:side[-1]=shoulders[-1]=.43+.14*layer
                us=(0,.48,1) if (j+layer)%2==0 else (1,.48,0)
                ztop=np.array([.92,.99,.94]) if layer else np.array([.98,.92,.995])
                if start==0:ztop[0]*=.85
                if end==last:ztop[-1]*=.85
                for k in range(2):
                    points=[point(phases[k],side[k],.015),point(phases[k+1],side[k+1],.015),
                            point(phases[k+1],shoulders[k+1],ztop[k+1]),point(phases[k],shoulders[k],ztop[k])]
                    norm=section(phases[k])[3]-section(phases[k])[0]
                    norm=norm/np.linalg.norm(norm)*(1 if layer else -1)
                    norm[2]=.69;norm/=np.linalg.norm(norm)
                    uvs=[tex(us[k],0),tex(us[k+1],0),tex(us[k+1],1),tex(us[k],1)]
                    if np.dot(np.cross(points[1]-points[0],points[2]-points[0]),norm)<0:
                        points.reverse();uvs.reverse()
                    mesh.patch(points,uvs,[norm]*4)
            # 横から見通せないよう、列の中ほどと端に短軸方向の枝を入れる。
            cross=[middle] if g!=2 else []
            if j==0:cross.append(start+.33)
            if end==last:cross.append(end-.33)
            for t in cross:
                lo=max(start,t-.20);hi=min(end,t+.18)
                cap=(t<1 or t>last-1)
                level=.76 if cap else .91
                verts=[point(lo,.13,.01),point(hi,.87,.01),point(hi,.91,level),point(lo,.09,level+.015)]
                norm=path[min(last,int(t)+1)]-path[max(0,int(t)-1)]
                norm/=np.linalg.norm(norm);norm[2]=.58;norm/=np.linalg.norm(norm)
                mesh.patch(verts,[tex(0,0,True),tex(1,0,True),tex(1,1,True),tex(0,1,True)],[norm]*4)
            plants.append(dict(label='刈り込みの枝葉 '+SITES[g],root=path[(start+end)//2].tolist(),group=g,
                               start=face_start,end=len(mesh.faces),sections=[start,end]))
            spans.append((g,start,end,len(mesh.faces)-face_start))
        materials.append(dict(name='道ぞいの刈り込み',face_start=first,face_end=len(mesh.faces),texture=TEXTURE))
    origin=np.floor(np.mean([p['root'] for p in plants],axis=0))
    for p in plants:p['root']=(np.asarray(p['root'])-origin).tolist()
    for g,coords in supports.items():supports[g]=(np.array(coords)-origin).tolist()
    verts=(np.array(mesh.verts)-origin).astype('f')
    faces=np.array(mesh.faces,'i')
    np.savez_compressed(OUT/'a03.npz',verts=verts,faces=faces,uvs=np.array(mesh.uvs,'f'),normals_blender=np.array(mesh.normals,'f'))
    old=sum(len(item[1]) for item in items)
    slice_tris=96+sum(n for g,a,b,n in spans if g==1 and a>=13 and b<=29)
    assert slice_tris<=144 and len(faces)<=old*1.5
    size=np.ptp(verts,axis=0)
    rec=dict(name='a03',species='道ぞいの生け垣',distance='near',width_m=float(size[0]),depth_m=float(size[1]),height_m=float(size[2]),
             triangles=len(faces),before_triangles=old,triangle_limit=int(old*1.5),supplied_triangles=96,sample_after_triangles=slice_tris,
             npz='a03.npz',texture=TEXTURE,texture_dark=TEXTURE,textures=['../satoyama_summer.png',TEXTURE],sample_origin_blender=origin.tolist(),
             input_groups=[[i] for i in range(4)],individuals=plants,parts=materials,ground_supports=supports)
    index=json.loads((OUT/'models.json').read_text());index['models']=[p for p in index['models'] if p['name']!='a03']+[rec]
    index['models'].sort(key=lambda p:p['name']);write_json(OUT/'models.json',index)
    print('全長',old,len(faces),'同じ切り出し',96,slice_tris)
if __name__=='__main__':build()
