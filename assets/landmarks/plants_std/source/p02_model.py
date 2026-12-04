"""蓑毛の比較用切り出し。座標は元の根元を基準にしたメートル単位。"""
import json
import sys
from pathlib import Path
import numpy as np
from model import Mesh, BAKE, UV, xyz, write_json

SRC = Path(__file__).resolve().parent
ASSET = SRC.parent
ROOT = ASSET.parents[2]
REF = ROOT / 'export/plants_std/ref/before_samples'
OUT = ASSET / 'export'
BROAD = 'broadleaf_summer.png'
SPRIG = 'minoge_sprigs.png'
CARDS = np.array([p['volume_xyz'] for p in BAKE['cards']])
NAMES = {'m02':'橋の目隠しの低木', 'm03':'庭の刈り込みと下草', 'm08':'林冠と橋際のやぶ',
         'm10':'広場の植木とツツジの生け垣','m12':'橋沿いの夏の広葉樹','m13':'林縁のつると下草',
         'm16':'西の生け垣と北の林床','m17':'中央の広葉樹と生け垣','m18':'北の竹と南の庭木'}


def sample(key):
    row = next(r for r in json.loads((REF/'meta.json').read_text()) if r['id']==key)
    data = np.load(REF/(key+'.npz'))
    parts = []
    for i, item in enumerate(row['parts']):
        faces = data[f'f{i}'].astype(int)
        if key=='m02':
            faces=faces[(faces[:,0]//24>=152)&(faces[:,0]//24<167)]
        parts.append((data[f'v{i}'],faces,REF/item['tex'],item['alpha']))
    extra=SRC/'samples'/(key+'.npz')
    if extra.exists():
        with np.load(extra) as d:
            for i,path in enumerate(d['textures']):
                path=SRC/'samples'/str(path)
                parts.append((d[f'v{i}'],d[f'f{i}'],path,bool(d['alpha'][i])))
    return parts


class Stand:
    def __init__(self,key):
        self.key=key
        self.parts=sample(key)
        self.points=[xyz(v[:,:3]) for v,_,_,_ in self.parts]
        self.rng=np.random.default_rng(14281+int(key[1:]))
        self.mesh=Mesh()
        self.grass_vertices=[]
        self.plants=[]
        self.parts_index=[]
        self.batch=0

    def used(self,i):
        return self.points[i][np.unique(self.parts[i][1])]

    def units(self,i,stride):
        pts=self.points[i];faces=self.parts[i][1]
        for index in np.unique(faces[:,0]//stride):
            mask=faces[:,0]//stride==index
            yield index,pts[index*stride:(index+1)*stride],pts[np.unique(faces[mask])]

    def plant(self,root,name):
        self.plants.append(dict(root=np.asarray(root,dtype=float).tolist(),label=name,group=self.batch,
                                start=len(self.mesh.faces)))

    def section(self,start,tex,label):
        end=len(self.mesh.faces)
        if end>start:
            self.parts_index.append(dict(name=label,face_start=start,face_end=end,texture='../'+tex))

    def crown(self,center,span,count=14):
        """同一の立体葉群の投影を、個体ごとに回転し奥行き順に重ねる。"""
        rng=self.rng
        angle=rng.uniform(0,2*np.pi)
        c,s=np.cos(angle),np.sin(angle)
        points=CARDS.copy()
        points[:,:,:2]=points[:,:,:2]@[[c,s],[-s,c]]
        order=[2,7,12,1,6,11,3,8,13,4,9,0,5,10]
        ix=order[:count]
        points=points[ix];lo=points.min((0,1));hi=points.max((0,1))
        points=(points-(hi+lo)*.5)/(hi-lo)*span+center
        start=len(self.mesh.faces)
        for p,j in zip(points,ix):
            n=(p-center)/np.maximum(span,.01)+[0,0,.85]
            self.mesh.patch(p,UV[j],n/np.linalg.norm(n,axis=1)[:,None])
        self.section(start,BROAD,'広葉の房')

    def wood(self,path,radii,sides=7):
        start=len(self.mesh.faces)
        self.mesh.limb(np.asarray(path,dtype=float),radii,sides,self.rng.uniform(0,2*np.pi))
        self.section(start,BROAD,'幹・枝')

    def tree(self,root,lo,hi,full=True):
        size=hi-lo
        h=hi[2]-root[2]
        rad=np.maximum(.037,h*.021)
        center=(lo+hi)*.5
        crown_base=root[2]+h*.38
        top=np.array([*center[:2],hi[2]])
        yaw=self.rng.uniform(0,2*np.pi)
        drift=np.array([np.cos(yaw),np.sin(yaw),0.])
        across=np.array([-drift[1],drift[0],0.])
        mid=root+self.rng.uniform(.23,.35)*(top-root)+drift*h*.027
        fork=root+.55*(top-root)+drift*h*.018+across*h*.025
        if full:
            self.wood([root,mid,fork,top-[0,0,.14*h]],[rad*1.3,rad,rad*.73,0])
        for j in range(5):
            a=yaw+self.rng.random()*.6+2.4*j
            xy=np.array([np.cos(a),np.sin(a)])*size[:2]*.21
            t=.31+.122*j
            tip=np.r_[center[:2]+xy,crown_base+t*(hi[2]-crown_base)]
            base=mid+(.13*j+.10*self.rng.random())*(fork-mid)
            fork2=base+(tip-base)*.49+across*h*self.rng.uniform(-.022,.022)+[0,0,-.035*h]
            if full:self.wood([base,fork2,tip],[rad*(.64-.065*j),rad*.32,0],4)
            extent=np.r_[size[:2]*(.64 if j<4 else .54),h*(.37 if j<4 else .36)]
            self.crown(tip,extent,14)

    def save(self):
        f=np.array(self.mesh.faces,np.int32)
        v=np.array(self.mesh.verts,float)
        groups=sorted(set(p['group'] for p in self.plants))
        for j,p in enumerate(self.plants):
            p['end']=self.plants[j+1]['start'] if j+1<len(self.plants) else len(f)
        # 切り出し外周を個体の根元を動かさずに揃える。離れた地点は別々に合わせる。
        supports={g:[] for g in groups}
        for g in groups:
            pieces=[p for p in self.plants if p['group']==g]
            inputs=self.input_groups[g]
            raw=np.vstack([self.used(i) for i in inputs])
            lo,hi=raw.min(0),raw.max(0)
            owners=[];ids=[]
            for p in pieces:
                used=np.unique(f[p['start']:p['end']])
                owners.extend([p['root']]*len(used));ids.extend(used)
            org=np.array(owners);ids=np.array(ids)
            delta=v[ids]-org
            for axis in range(3):
                for sign,limit in [(-1,lo[axis]),(1,hi[axis])]:
                    take=sign*delta[:,axis]>.0005
                    if np.any(take):
                        slope=(limit-org[take,axis])/delta[take,axis]
                        positive=slope[slope>.001]
                        if len(positive):
                            scale=np.clip(min(positive),.42,2.1)
                            if scale<1 and self.key not in ('m02','m03'):
                                # 一株の枝が外周に触れても、林の内部の株幅は維持する。
                                limits=np.unique(org[take],axis=0,return_inverse=True)[1].ravel()
                                factors=np.full(limits.max()+1,1.)
                                np.minimum.at(factors,limits,np.maximum(slope,.06))
                                scale=factors[limits]
                            v[ids[take],axis]=org[take,axis]+scale*delta[take,axis]
            if self.key=='m03':
                # 境界線上に生えた下草の葉先を、庭の内側と地面の上へ向ける。
                for axis in (0,2):
                    v[ids,axis]=lo[axis]+np.abs(v[ids,axis]-lo[axis])
            if self.key in ('m13','m16'):
                bases=np.array([p['root'] for p in pieces if '切り出し端' not in p['label']])
                for group,start,end in self.grass_vertices:
                    if group!=g:continue
                    # 草の折り面の左端・中央・右端を、それぞれ現地の植え付け高の補間面に接地する。
                    for k in range(start,end,4):
                        for bottom,upper in [(k,k+3),(k+1,k+2)]:
                            dist=np.linalg.norm(bases[:,:2]-v[bottom,:2],axis=1)
                            z=np.average(bases[:,2],weights=1/np.maximum(dist,.1)**4)
                            dz=z-v[bottom,2]
                            v[[bottom,upper],2]+=dz
                            supports[g].append(v[bottom].copy())
            if self.key=='m13':
                # 接地後の株元と草の裾を保ち、梢までの高低差を元の区画に合わせる。
                raised=v[ids,2]-org[:,2]
                upper=raised>.8
                if np.any(upper):
                    target_top=v[ids,2].min()+hi[2]-lo[2]
                    ratio=np.min((target_top-org[upper,2]-.8)/(raised[upper]-.8))
                    v[ids[upper],2]=org[upper,2]+.8+(raised[upper]-.8)*ratio
        if hasattr(self,'after_fit'):self.after_fit(self,v,f)
        base=np.array([p['root'] for p in self.plants])
        origin=np.r_[base[:,:2].mean(0),base[:,2].min()]
        for p in self.plants:p['root']=(p['root']-origin).tolist()
        v=(v-origin).astype(np.float32)
        normals=np.array(self.mesh.normals,np.float32)
        old=sum(len(p[1]) for p in self.parts)
        supplied=next(r['tris'] for r in json.loads((REF/'meta.json').read_text()) if r['id']==self.key)
        limit=int(1.5*min(supplied,old))
        assert len(f)<=limit,(self.key,len(f),limit)
        np.savez_compressed(OUT/(self.key+'.npz'),verts=v,faces=f,uvs=np.array(self.mesh.uvs,np.float32),normals_blender=normals)
        tex=list(dict.fromkeys(p['texture'] for p in self.parts_index))
        size=np.ptp(v,axis=0)
        rec=dict(name=self.key,species=NAMES[self.key],distance='near',width_m=float(size[0]),depth_m=float(size[1]),
                 height_m=float(size[2]),triangles=len(f),before_triangles=old,npz=self.key+'.npz',texture=tex[0],texture_dark=tex[0],
                 textures=tex,sample_origin_blender=origin.tolist(),input_groups=self.input_groups,individuals=self.plants,parts=self.parts_index,
                 supplied_triangles=supplied,triangle_limit=limit)
        supports.update(getattr(self,'additional_ground',{}))
        rec['ground_supports']={str(g):np.unique(np.round(np.array(points)-origin,4),axis=0).tolist()
                                for g,points in supports.items() if points}
        index=json.loads((OUT/'models.json').read_text())
        index['models']=[p for p in index['models'] if p['name']!=self.key]+[rec]
        index['models'].sort(key=lambda r:r['name'])
        write_json(OUT/'models.json',index)
        print(self.key,old,len(f),'寸法',size)


def build_m02(st):
    anchors=np.load(SRC/'samples/m02_roots.npy')
    for (idx,p,_),root in zip(st.units(0,24),anchors,strict=True):
        lo,hi=p.min(0),p.max(0)
        st.plant(root,'橋ぎわの低木')
        st.wood([root,root+[.05,.02,.54]],[.039,0],4)
        st.crown((lo+hi)*.5,hi-lo,7)


from p02_botany import build_m03, build_m08, build_m10, build_m12, build_m13, build_m16, build_m17, build_m18

if __name__=='__main__':
    key=sys.argv[1]; st=Stand(key);st.input_groups=[list(range(len(st.parts)))]
    globals()['build_'+key](st)
    st.save()
