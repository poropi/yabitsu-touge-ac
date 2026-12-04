"""P04 の切り出し。写真の植生と旧メッシュの株元を使って小群落を組む。"""
import sys
import numpy as np
from p02_model import Stand, NAMES, SRC
from p02_botany import basal, spray
from p03_model import build_t06 as old_garden, bamboo_axis

NAMES.update(t05='鳥居の東の雑木と竹林',t06='参道の仕立て木と生け垣',
             m05='川ぞいの株立ち草',m06='川ぞいの低木',m07='川のスゲ',
             m09='道ばたの草と低木',m11='仁王門わきの低木',m14='門と倉庫の植え込み',
             m19='北の角の枝と林床',k01='北原の雑木と下草',k02='北原の低い茂み',
             k04='製材所の植え込みの縁',k05='北原の下草')

def radial(a):
    return np.array([np.cos(a),np.sin(a),0.])

def grove(st):
    template=np.load(SRC.parents[1]/'trees_light/export/near_broadleaf_a.npz')
    v,f=template['verts'],template['faces']
    crown=v[np.unique(f[(v[f,2]>.27*np.ptp(v[:,2])).all(1)])]
    for i,pts in enumerate(st.points):
        used=st.used(i)
        lo,hi=used.min(0),used.max(0)
        if len(pts)==len(crown):
            basis=np.c_[crown,np.ones(len(crown))]
            transform=np.linalg.lstsq(basis,pts,rcond=None)[0]
            assert abs(basis@transform-pts).max()<.001
            root=transform[-1];st.plant(root,'林縁の竹')
            h=hi[2]-root[2]
            for k in range(5):
                outward=radial(2.4*k+i)
                foot=root+outward*.39
                def cane(t):
                    return foot+np.r_[0,0,h*t*(1-.024*k)]+outward*(.22*t+.62*t**3)
                bamboo_axis(st,[cane(t) for t in (0,.42,.74,1)],[.045,.033,.023,.006],4)
                for j,t in enumerate(np.linspace(.39,.98,9)):
                    a=k*1.6+j*2.4
                    end=cane(t)+radial(a)*h*(.27-.14*t)-[0,0,h*.085]
                    spray(st,cane(t),end,h*(.10+.06*(1-t)),a+1.37,(2*k+j)%4,.24)
                    st.parts_index[-1]['texture']='../satoyama_summer.png'
            continue
        root=basal(pts);fragment=len(st.parts[i][1])<80
        st.plant(root,'林縁の枝先' if fragment else '林冠をつくる広葉樹')
        if fragment:
            st.crown((lo+hi)*.5,hi-lo,10)
            continue
        h=hi[2]-root[2]
        phase=st.rng.uniform(0,6.28)
        fork=root+radial(phase)*h*.012+[0,0,h*.47]
        tip=root+radial(phase+1)*h*.019+[0,0,h*.88]
        st.wood([root,root+[0,0,h*.22],fork,tip],[h*.031,h*.025,h*.017,.016],7)
        spread=max(6.4,h*.84)
        for j in range(7):
            a=phase+2.40*j
            t=j/6
            side=radial(a)
            center=root+side*spread*(.32-.23*t)+[0,0,h*(.48+.38*t)]
            start=root+(fork-root)*(.55+.39*t)
            st.wood([start,(start+center)*.5+side*h*.044-[0,0,h*.046],center],
                    [h*(.014-.006*t),h*.008,.005],4)
            st.crown(center,[spread*(.78-.17*t),spread*(.71-.11*t),h*(.52-.24*t)],12)
    def restore(st,v,f):
        # 林の縁で枝を切り詰めず、個々の木の高さと垂直な主幹を保持する。
        v[:]=np.array(st.mesh.verts)
        for i,p in enumerate(st.plants):
            if p['label']!='林冠をつくる広葉樹':continue
            ids=np.unique(f[p['start']:p['end']]);z=p['root'][2]
            v[ids,2]=z+(v[ids,2]-z)*(st.used(i)[:,2].max()-z)/(v[ids,2].max()-z)
    st.after_fit=restore

def build(key):
    st=Stand(key);st.input_groups=[list(range(len(st.parts)))]
    if key=='t05':grove(st)
    else:BUILDERS[key](st)
    st.save()

def garden(st):
    # P03の全体寸法合わせは庭木にも依存する。元の出力を一時領域で再現し、
    # 承認済みの個体の頂点と法線をそのまま使う。
    import json,tempfile
    from pathlib import Path
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp);(out/'models.json').write_text('{"models":[]}')
        original=Stand('t06');original.input_groups=st.input_groups
        old_garden(original)
        with patch('p02_model.OUT',out):original.save()
        info=json.loads((out/'models.json').read_text())['models'][0]
        data=np.load(out/'t06.npz')
        cut=info['individuals'][-1]['start']
        last=data['faces'][:cut].max()+1
        origin=np.array(info['sample_origin_blender'])
        st.mesh.verts=list(data['verts'][:last]+origin)
        st.mesh.faces=list(data['faces'][:cut])
        st.mesh.normals=list(data['normals_blender'][:last])
        st.mesh.uvs=list(data['uvs'][:last])
    st.parts_index=[p for p in info['parts'] if p['face_start']<cut]
    st.plants=[dict(p,root=(np.array(p['root'])+origin).tolist()) for p in info['individuals'][:-1]]
    root=np.array(info['individuals'][-1]['root'])+origin
    st.plant(root,'庭先の段仕立ての松')
    h=st.used(6)[:,2].max()-root[2]
    def axis(t):
        return root+np.array([.28*np.sin(t*5),-.24*np.sin(t*5.8),h*t])
    st.wood([axis(t) for t in (0,.24,.48,.69,.90)],[.18,.148,.115,.073,.021],9)
    for j in range(11):
        t=.27+.057*j;a=j*2.40+.32
        side=radial(a);across=radial(a+np.pi/2)
        span=2.0*(1-.59*j/10)
        joint=axis(t);elbow=joint+side*span*.46+[0,0,-.10]
        end=joint+side*span+[0,0,.34]
        st.wood([joint,elbow,end],[.103-.005*j,.065-.003*j,.021],7)
        for k in (-1,0,1):
            tip=end+across*.41*k+side*(.30-.13*abs(k))+[0,0,.14+.12*abs(k)]
            fork=elbow+.44*(end-elbow)
            st.wood([fork,tip],[.044,.009],4)
            # 各枝の肩から何本もの針葉束が上を向く。枝の外周は短く、中央は高い。
            for n in range(8):
                b=n*2.40+a+.28*k
                length=st.rng.uniform(.46,.72)
                start=tip+radial(b)*st.rng.uniform(.02,.24)-[0,0,.16]
                stop=start+radial(b)*length*.57+[0,0,length*(.82 if n<5 else .58)]
                spray(st,start,stop,.57+.20*st.rng.random(),b+1.29,8,.23)
                st.parts_index[-1]['texture']='../satoyama_summer.png'
    def restore(st,v,f):
        v[:]=np.array(st.mesh.verts)
        ids=np.unique(f[cut:]);v[ids,2]=root[2]+(v[ids,2]-root[2])*h/(v[ids,2].max()-root[2])
    st.after_fit=restore

from p04_banks import grasses,shrubs,verge,gate,corner
from p04_kitahara import woods,low,mill
BUILDERS={'k01':woods,'k02':low,'k04':mill,'k05':woods,'t06':garden,'m14':gate,'m19':corner,'m06':shrubs,'m09':verge,'m11':shrubs,'m05':grasses,'m07':lambda st: grasses(st,sedge=True)}
if __name__=='__main__':build(sys.argv[1])
