"""谷床の勾配を旧草の葉元から拾い、草株の肩と垂れた外葉を分けて配置する。"""
import numpy as np
from p02_botany import spray

def fan(st,root,h,r,a,tile):
    # 一束は二つ折り。株の中心から外へ反り、葉先側の法線も回る。
    side=np.array([np.cos(a),np.sin(a),0])
    across=np.array([-side[1],side[0],0])
    u=(tile%4+np.array([.02344,.50,.97656]))/4
    v=1-(tile//4+np.array([.97656,.50,.02344]))/4
    start=len(st.mesh.faces)
    rows=[]
    for t,bend,z,w in [(0,0,.00,.30),(.5,.42,.57,.84),(1,1,.79,1)]:
        center=root+side*bend*r+[0,0,z*h]
        width=r*(.88+.17*t)*w
        rows.append([center-across*width,center+side*width*.23,center+across*width])
    for j in range(2):
        for k in range(2):
            poly=[rows[j][k],rows[j][k+1],rows[j+1][k+1],rows[j+1][k]]
            n=side*(.43 if j==0 else .24)+[0,0,.87]
            st.mesh.patch(poly,[(u[k],v[j]),(u[k+1],v[j]),(u[k+1],v[j+1]),(u[k],v[j+1])],[n/np.linalg.norm(n)]*4)
    st.section(start,'minoge_sprigs.png','反り返る細葉')

def blade(st,root,height,reach,a):
    # 葉の稜線を三次元で折る。M1の葉身から不透明な葉緑を採る。
    side=np.array([np.cos(a),np.sin(a),0.])
    across=np.array([-side[1],side[0],0.])
    width=height*st.rng.uniform(.012,.031)
    rings=[]
    sag=st.rng.uniform(.48,1.36)
    for t in np.linspace(0,1,7):
        z=(2.35*t-(1.04+sag*.48)*t*t)
        center=root+side*reach*t**1.47+[0,0,z*height]
        w=width*(.30+.89*np.sin(np.pi*t)**.66)*(1-.94*t**4)
        rings.append([center-across*w,center+across*w])
    start=len(st.mesh.faces)
    u0=st.rng.uniform(.30,.45);v0=st.rng.uniform(.28,.37)
    for j in range(6):
        ids=[(j,0),(j,1),(j+1,1),(j+1,0)]
        normals=[side*.34+[0,0,.87]+across*(.23 if c else -.23) for b,c in ids]
        st.mesh.patch([rings[b][c] for b,c in ids],[(u0+c*.030,v0+b*.009) for b,c in ids],
                      [n/np.linalg.norm(n) for n in normals])
    st.section(start,'satoyama_summer.png','折れた長葉')

def grasses(st,part=0,sedge=False):
    step=12 if sedge else 55
    points=st.points[part];faces=st.parts[part][1]
    roots=[]
    for idx in np.unique(faces[:,0]//step):
        block=points[idx*step:(idx+1)*step]
        pieces=block[:len(block)//(4 if sedge else 5)*(4 if sedge else 5)].reshape(-1,4 if sedge else 5,3)
        if not len(pieces):continue
        roots.append(pieces[:,:2].mean((0,1)))
    roots=np.array(roots)
    accepted=[]
    for i in st.rng.permutation(len(roots)):
        root=roots[i]
        radius=st.rng.uniform(.68,1.12) if sedge else st.rng.uniform(.22,.60)
        if accepted and np.linalg.norm(np.asarray(accepted)[:,:2]-root[:2],axis=1).min()<radius:continue
        accepted.append(root)
    budget=int(len(faces)*1.45)
    for i,root in enumerate(accepted):
        # 株の偏りを作りつつ、近傍株元から求めた勾配に沿って移動する。
        near=np.argsort(np.linalg.norm(roots[:,:2]-root[:2],axis=1))[:7]
        slope=np.linalg.lstsq(roots[near,:2]-root[:2],roots[near,2]-root[2],rcond=None)[0]
        drift=st.rng.uniform(-.29,.29,2)
        root=root+np.r_[drift,drift@slope]
        st.plant(root,'谷のスゲの株' if sedge else '河岸の長草')
        allocation=budget//len(accepted)+(i<budget%len(accepted))
        n=min(3 if sedge else 4,max(1,allocation//20))
        phase=st.rng.uniform(0,6.28)
        h=st.rng.uniform(.43,.77) if sedge else st.rng.uniform(.47,1.02)
        width=h*st.rng.uniform(.48,.80)
        if sedge:
            # 短い内葉を放射状に密生させて、長く垂れる外葉で株間を部分的につなぐ。
            count=min(11,allocation//4)
            for j in range(count):
                a=phase+j*2.4+st.rng.uniform(-.32,.32)
                side=np.array([np.cos(a),np.sin(a),0])
                reach=h*st.rng.uniform(.45,1.18)
                base=root+side*.07
                end=root+side*reach+[0,0,h*st.rng.uniform(.49,.98)]
                spray(st,base,end,h*st.rng.uniform(.95,1.42),a+1.57,int(st.rng.choice([8,9,14])),.19)
            continue
        for j in range(n):
            a=phase+j*2.4+st.rng.uniform(-.29,.29)
            fan(st,root,h*st.rng.uniform(.64,.97),width*st.rng.uniform(.54,.83),a,int(st.rng.choice([8,9,14])))

        for j in range(min(9,(allocation-n*8)//12)):
            a=phase+2.40*j+st.rng.uniform(-.35,.35)
            blade(st,root,h*st.rng.uniform(.82,1.21),width*st.rng.uniform(.89,1.76),a)

def shrubs(st,part=0):
    # 元の7枚は同じ株の周囲に置いた葉。面の切り出し境界でも株全体の中心を使う。
    units=list(st.units(part,28))
    per=int(1.46*len(st.parts[part][1])/len(units))
    for i,pts,_ in units:
        lo,hi=pts.min(0),pts.max(0)
        root=np.r_[pts[:,:2].mean(0),lo[2]]
        st.plant(root,'石垣ぎわの小葉低木' if st.key=='m11' else '河畔の低木とつる')
        size=hi-lo
        w=size[:2]*st.rng.uniform(.88,1.10)
        z=max(.37,size[2]*.98)
        st.crown(root+[0,0,z*.48],np.r_[w,z],max(4,min(12,(per-4)//2)))
        for j in range(max(1,(per-2*max(4,min(12,(per-4)//2)))//4)):
            a=i*2.4+j*1.74
            side=np.array([np.cos(a)*w[0],np.sin(a)*w[1],0])
            start=root+side*.09+[0,0,z*.52]
            end=root+side*.54+[0,0,z*st.rng.uniform(.28,.74)]
            spray(st,start,end,w.mean()*.51,a+1.53,int(st.rng.integers(0,4) if st.key=='m11' else st.rng.integers(4,7)),.23)

def verge(st):
    shrubs(st);grasses(st,part=1)

def gate(st):
    from p03_model import rounded_shrub
    st.input_groups=[[0,1],[2,3,4]]
    wood=st.points[0].reshape(-1,5,4,3)
    roots=wood[:,:,0].mean(1);tips=wood[:,:,3].mean(1)
    starts=np.unique(roots.round(3),axis=0)
    # 2本の飛び出し枝は株の途中から伸びる。近くの親株を残す。
    stock=[r for r in starts if np.min(np.linalg.norm(starts[starts[:,2]<r[2]-.4,:2]-r[:2],axis=1),initial=100)>.08]
    parent=np.argmin(np.linalg.norm(np.array(stock)[:,None,:2]-roots[None,:,:2],axis=2),axis=0)
    for i,base in enumerate(stock):
        group=np.flatnonzero(parent==i)
        st.plant(base,'門の枝分かれした低木')
        radius=np.clip(np.median(np.linalg.norm(tips[group,:2]-base[:2],axis=1)),.40,.72)
        st.crown(base+[0,0,radius*.49],[radius*1.65,radius*1.52,radius],12)
        for j in group:
            end=tips[j];start=roots[j]
            d=end-start
            fork=start+d*.37;shoulder=start+.72*d+[0,0,.08]
            st.wood([start,fork,shoulder],[.029,.019,.006],5)
            is_shoot=start[2]>base[2]+.35
            if is_shoot:
                st.wood([shoulder,end],[.014,.002],4)
                for n,t in enumerate(np.linspace(.1,.99,13)):
                    a=2.4*n+j
                    length=.18*(1.2-.59*t)
                    loc=start+t*d
                    spray(st,loc,loc+[length*np.cos(a),length*np.sin(a),length*.95],length*1.6,a+1.4,n%4)
                continue
            rad=np.clip(np.linalg.norm(d[:2])*.96,.37,.81)
            for k,t in enumerate((.30,.57,.82,1)):
                loc=start+t*d
                size=np.array([rad*1.20,rad*1.23,max(.28,rad*1.31)])
                st.crown(loc,size,10)
                a=st.rng.uniform(0,6.28)
                spray(st,loc,loc+[np.cos(a)*rad*.64,np.sin(a)*rad*.64,.19],rad*.68,a+1.53,j%4,.17)
    st.batch=1
    crowns=list(st.units(3,len(st.points[3])//6))
    for (i,wood,_),(_,_,leaves) in zip(st.units(2,24),crowns,strict=True):
        root=wood[:24:4].mean(0);lo,hi=leaves.min(0),leaves.max(0)
        st.plant(root,'白い倉庫わきの刈り込み')
        rounded_shrub(st,root,lo,hi,18)
        joint=root+[.015,-.02,(hi[2]-root[2])*.30]
        st.wood([root,joint],[.043,.030],6)
        for a in (i,i+2.4,i+4.8):
            st.wood([joint,joint+[.25*np.cos(a),.25*np.sin(a),.30]],[.025,.008],4)

def corner(st):
    import json
    from p02_model import OUT
    m17=next(r for r in json.loads((OUT/'models.json').read_text())['models'] if r['name']=='m17')
    roots=np.array([p['root'] for p in m17['individuals']])+m17['sample_origin_blender']
    cards=st.points[0].reshape(-1,4,3)
    # M12は前半に38株×8束、そのあとに広葉樹の7枝を収める。
    for i in range(38):
        s=cards[i*8:(i+1)*8].reshape(-1,3);lo,hi=s.min(0),s.max(0)
        xy=s[:,:2].mean(0)
        root=roots[2+np.argmin(np.linalg.norm(roots[2:,:2]-xy,axis=1))]
        st.plant(root,'石垣の上の小葉と新梢')
        center=(lo+hi)*.5
        st.crown(center,(hi-lo)*[.93,.98,.98],9)
        a=i*2.4
        spray(st,center,center+[.63*np.cos(a),.63*np.sin(a),.52],.68,a+1.51,i%4,.18)
    # 7つの枝先には18枚ずつの主材と3枚ずつの小枝材が対応する。
    for j in range(7):
        s=np.vstack((cards[304+18*j:304+18*(j+1)].reshape(-1,3),st.points[1][12*j:12*(j+1)]))
        lo,hi=s.min(0),s.max(0);center=(lo+hi)*.5
        root=roots[np.argmin(np.linalg.norm(roots[:2,:2]-center[:2],axis=1))]
        st.plant(root,'北角の広葉樹の枝先')
        start=root+(center-root)*.53
        st.wood([start,start+.54*(center-start)-[0,0,.19],center],[.061,.034,.010],4)
        st.crown(center,hi-lo,13)
        a=st.rng.uniform(0,6.28)
        spray(st,center,center+[.75*np.cos(a),.75*np.sin(a),.34],.64,a+1.4,j%4,.17)
