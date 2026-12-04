"""P03 の植物。支給サンプルと同じ地点を、個体の根元基準で組み立てる。"""
import sys
import numpy as np
from p02_model import Stand, NAMES, BROAD, SPRIG, SRC
from p02_botany import basal, bamboo_axis, spray, clipped, grass, components, build_m17 as original_central

NAMES.update(t02='鳥居まわりの刈り込みと林床', t05='鳥居の東側の林', t06='参道の生け垣と庭の草木',
             t07='夏のイロハモミジ', a03='道ぞいの生け垣')


def build_m18(st):
    st.input_groups=[[0,1],[2,3]]
    # 南は P02 の乱数列・入力・生成順序をそのまま使う。
    for i,wood,_ in st.units(0,544):
        root=wood[:32:4].mean(0)
        leaves=st.points[1][i*792:(i+1)*792]
        st.plant(root,'南の庭の仕立て木')
        st.tree(root,leaves.min(0),leaves.max(0))
    st.batch=1
    for k,stem,_ in st.units(2,28):
        root=stem[:16:4].mean(0)
        reach=stem[3:16:4].mean(0)-root
        h=reach[2]
        st.plant(root,'北岸の竹')
        angle=st.rng.uniform(0,2*np.pi)
        bow=np.array([np.cos(angle),np.sin(angle)])*.11*h
        def stalk(t):
            return root+np.r_[reach[:2]*t**1.55+bow*(t**4-t),h*(1.12*t-.12*t**4)]
        tt=np.array([0,.25,.5,.73,.88,1.])
        radius=st.rng.uniform(.036,.048)
        st.plants[-1]['culm_diameter_m']=float(2*radius)
        start=len(st.mesh.verts)
        path=np.array([stalk(t) for t in tt])
        bamboo_axis(st,path,radius*(1-.93*tt**1.32),5)
        for step,(low,high) in enumerate(zip(tt,tt[1:])):
            for k in range(5):
                ofs=start+20*step+4*k
                for vert,u,t in zip(range(ofs,ofs+4),[k,k+1,k+1,k],[low,low,high,high]):
                    st.mesh.uvs[vert]=[(518+499*u/5)/2048,(519+499*t)/2048]
        st.parts_index[-1]['texture']='../satoyama_summer.png'
        phase=st.rng.uniform(0,6.28)
        for j,t in enumerate(np.arange(10,24)/24):
            a=phase+j*2.40+st.rng.uniform(-.31,.31)
            side=np.r_[np.cos(a),np.sin(a),0.]
            across=np.r_[-np.sin(a),np.cos(a),0.]
            # 中段には長い枝、梢には短い枝。枝元から上向きに伸び、先の葉束で垂れ返る。
            length=h*(.22-.115*t)*st.rng.uniform(.86,1.25)
            joint=np.array([np.interp(t,tt,col) for col in path.T])
            shoulder=joint+side*.64*length+[0,0,.37*length]
            bamboo_axis(st,[joint,shoulder],[.014,.005],3)
            for sign in (-1,1):
                end=shoulder+side*length*.67+sign*across*length*.23-[0,0,length*st.rng.uniform(.68,1.12)]
                start=joint+(shoulder-joint)*.22
                spray(st,start,end,length*st.rng.uniform(.81,1.15),a+np.pi/2+sign*.52,(k+j)%4)
                st.parts_index[-1]['texture']='../satoyama_summer.png'


def fit_culm_rings(st,v,f):
    # 外周合わせの異方性を稈の断面に持ち込まない。枝の付く中心線は保存する。
    levels=np.array([0,.25,.5,.73,.88,1.])
    for plant in st.plants[3:]:
        geo=v[np.unique(f[plant['start']:plant['start']+50])].reshape(5,5,4,3)
        centers=np.array([*(row[:,0].mean(0) for row in geo),geo[-1,:,3].mean(0)])
        tangent=np.gradient(centers,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None]
        e=np.cross(tangent,[0,1.,0]);e/=np.linalg.norm(e,axis=1)[:,None]
        side=np.cross(tangent,e);a=np.arange(5)*2*np.pi/5
        norm=e[:,None]*np.cos(a)[None,:,None]+side[:,None]*np.sin(a)[None,:,None]
        radius=plant['culm_diameter_m']*.5*(1-.93*levels**1.32)
        rings=centers[:,None]+radius[:,None,None]*norm
        ids=np.unique(f[plant['start']:plant['start']+50]).reshape(5,5,4)
        for j in range(5):
            for k in range(5):
                ii=[j,j,j+1,j+1];kk=[k,(k+1)%5,(k+1)%5,k]
                v[ids[j,k]]=rings[ii,kk]
                for vid,nn in zip(ids[j,k],norm[ii,kk]):st.mesh.normals[vid]=nn


def build_m17(st):
    original_central(st)
    # 同じ根元とP02の生け垣を保ち、林冠の下へ幹の二又と長い主枝を露出させる。
    for i,p in enumerate(st.plants[:2]):
        root=np.array(p['root'])
        height=st.used(i)[:,2].max()-root[2]
        for part in st.parts_index:
            if not p['start']<=part['face_start']<st.plants[i+1]['start']:continue
            ids=np.unique(st.mesh.faces[part['face_start']:part['face_end']])
            for idx in ids:
                v=np.array(st.mesh.verts[idx])
                t=(v[2]-root[2])/height
                v[2]=root[2]+height*(t+.37*t*(1-t))
                if part['name']=='広葉の房':
                    v[2]+=height*.19*max(0,1-t)
                    v[:2]=root[:2]+(v[:2]-root[:2])*.86
                st.mesh.verts[idx]=v



def rounded_shrub(st, root, lo, hi, detail):
    size=hi-lo
    center=(lo+hi)*.5
    # 陰になる中心の周囲に三つの張り出しをずらし、連続した刈り口をつくる。
    phase=st.rng.uniform(0,6.28)
    for j in range(3):
        yaw=phase+j*2.095
        offset=np.r_[np.cos(yaw)*size[0],np.sin(yaw)*size[1],0.]*.16
        st.crown(center+offset, size*[.74,.72,.84+.05*j],10)
    clipped(st,root,lo+.035*size,hi-.035*size,detail)


def build_t02(st):
    st.input_groups=[[0,1],[2],[3]]
    for i,_,used in st.units(0,91):
        lo,hi=used.min(0),used.max(0)
        bottom=st.points[0][i*91:i*91+13]
        root=bottom.mean(0)
        root[:2]=np.clip(root[:2],lo[:2]+.25*(hi-lo)[:2],hi[:2]-.25*(hi-lo)[:2])
        st.plant(root,'東の石積み沿いの刈り込み')
        rounded_shrub(st,root,lo,hi,22)
        h=hi[2]-root[2]
        st.crown(root+[0,0,h*.21],np.r_[(hi-lo)[:2]*.69,h*.46],7)
        fork=root+[.03,.04,h*.18]
        st.wood([root,fork,fork+[.14,-.09,h*.26]],[.063,.044,.009],5)
        st.wood([fork,fork+[-.19,.10,h*.15]],[.041,.008],4)
    st.batch=1
    roots=np.load(SRC/'samples/t02_roots.npy')
    centers=st.points[2].reshape(-1,4,3).mean(1)
    owners=np.linalg.norm(centers[:,None,:2]-roots[None,:,:2],axis=2).argmin(1)
    for j,root in enumerate(roots):
        leaves=st.points[2].reshape(-1,4,3)[owners==j].reshape(-1,3)
        if not len(leaves):continue
        lo,hi=leaves.min(0),leaves.max(0)
        lo[2]=root[2]
        st.plant(root,'鳥居前のツツジ類')
        clipped(st,root,lo,hi,10)
    st.batch=2
    for _,_,pts in st.units(3,24):
        lo,hi=pts.min(0),pts.max(0)
        root=np.r_[pts[:,:2].mean(0),lo[2]]
        st.plant(root,'東の林床の草と低木')
        st.crown((lo+hi)*.5,(hi-lo)*[.97,.97,.88],9)
        grass(st,root,(hi-lo)[2]*.87,min((hi-lo)[:2])*.72,n=4)
        yaw=st.rng.uniform(0,6.28)
        for j in range(4):
            a=yaw+j*2.4
            tip=root+np.r_[np.cos(a)*.5,np.sin(a)*.5,(hi-lo)[2]*.72]
            spray(st,root,tip,.62,a+1.1,7 if j%2 else 4)


def build_t05(st):
    # 二個体は、隣の竹の稈に載る樹冠だけがこの材質に含まれる。
    template=np.load(SRC.parents[1]/'trees_light/export/near_broadleaf_a.npz')
    verts=template['verts'];faces=template['faces']
    top=verts[np.unique(faces[(verts[faces,2]>.27*np.ptp(verts[:,2])).all(1)])]
    for i,pts in enumerate(st.points):
        used=st.used(i);lo,hi=used.min(0),used.max(0)
        if len(pts)==len(top):
            basis=np.c_[top,np.ones(len(top))]
            tr=np.linalg.lstsq(basis,pts,rcond=None)[0]
            assert np.max(abs(basis@tr-pts))<.001
            root=tr[-1];st.plant(root,'林内の竹')
            size=hi-lo
            mid=(lo+hi)*.5
            feet=[];tops=[]
            for k in range(4):
                a=2.40*k+i
                off=np.r_[np.cos(a),np.sin(a),0.]
                foot=root+off*.24
                tip=np.r_[mid[:2],hi[2]]+off*(.32+.11*k)-[0,0,.16*k]
                feet.append(foot);tops.append(tip)
                bamboo_axis(st,[foot,foot+.56*(tip-foot)-off*.11,tip],[.037,.029,.004],5)
            for j in range(40):
                t=(j//4+.5)/10;a=j*2.40
                mid=(lo+hi)*.5
                start=feet[j%4]+(.42+.55*t)*(tops[j%4]-feet[j%4])
                reach=(.32+.17*np.sin(t*3.14))*size[:2]*[np.cos(a),np.sin(a)]
                end=start+np.r_[reach,-size[2]*st.rng.uniform(.12,.26)]
                spray(st,start,end,min(size[:2])*.29,a+1.57,j%4)
                st.parts_index[-1]['texture']='../satoyama_summer.png'
        else:
            root=basal(pts);fragment=len(st.parts[i][1])<80
            st.plant(root,'切り出し端の枝葉' if fragment else '林の広葉樹')
            if fragment:st.crown((lo+hi)*.5,hi-lo,5 if i==1 else 12)
            else:st.tree(root,lo,hi)


def build_t06(st):
    # 同じ株に属する表面の葉と内部の殻は1株にまとめる。
    for part in (1,2):
        for pts in components(st.points[part],st.parts[part][1]):
            lo,hi=pts.min(0),pts.max(0)
            root=np.r_[(lo+hi)[:2]*.5,lo[2]]
            st.plant(root,'生け垣の刈り込み')
            rounded_shrub(st,root,lo,hi,17 if part==1 else 9)
            h=hi[2]-lo[2]
            st.crown(root+[0,0,h*.22],np.r_[(hi-lo)[:2]*.67,h*.42],7)
            st.wood([root,root+[.04,.02,h*.38]],[.043,.016],5)
    blades=np.concatenate([st.points[i][st.parts[i][1]].reshape(-1,3) for i in (4,5)])
    for x,y in np.unique(np.floor(blades[:,:2]/.36).astype(int),axis=0):
        pts=blades[((np.floor(blades[:,:2]/.36)==[x,y]).all(1))]
        root=basal(pts)
        h=max(.19,pts[:,2].max()-root[2])
        st.plant(root,'道ぎわの細葉の草')
        grass(st,root,h,.27,n=3)
    # 東の刈り込みの背後にある仕立て木。旧部品の7枚ずつがひとつの枝先に対応する。
    foliage=st.used(6);low,high=foliage.min(0),foliage.max(0)
    root=np.r_[1048.74553,-2299.70075,high[2]-4.10]
    st.plant(root,'松形の仕立て木')
    # 頂点はKN5で空間順に並ぶため、面の接続から126本の小枝を取り戻す。
    from scipy.cluster.vq import kmeans2
    cards=components(st.points[6],st.parts[6][1])
    centers=np.array([card.mean(0) for card in cards])
    scaled=centers*np.array([1,1,2.1])
    _,labels=kmeans2(scaled,14,minit='++',seed=1807)
    top=centers[centers[:,2].argmax()]
    mid=root+.43*(top-root)+[-.12,.11,0.]
    fork=root+.72*(top-root)+[.10,-.08,0.]
    st.wood([root,mid,fork,top],[.105,.084,.050,.015],8)
    for j in np.unique(labels):
        group=np.flatnonzero(labels==j);center=centers[group].mean(0)
        joint=mid+np.clip((center[2]-232.8)*.49,0,.88)*(fork-mid)
        elbow=joint+.55*(center-joint)+[0,0,-.17]
        st.wood([joint,elbow,center],[.049,.031,.006],5)
        for n in group:
            card=cards[n]
            extent=card.max(0)-card.min(0)
            xy=card[card[:,2].argmax(),:2]-card[card[:,2].argmin(),:2]
            a=np.arctan2(xy[1],xy[0])
            rise=max(.23,extent[2])
            base=centers[n]-np.r_[.28*xy,rise*.45]
            end=centers[n]+np.r_[.36*xy,rise*.55]
            spray(st,base,end,max(.41,np.linalg.norm(extent[:2])*.85),a+1.57,8)
            st.parts_index[-1]['texture']='../satoyama_summer.png'


def build_t07(st):
    old=st.used(0);lo,hi=old.min(0),old.max(0);size=hi-lo
    root=np.r_[1046.37456,-2300.49775,lo[2]]
    st.plant(root,'夏のイロハモミジ')
    h=size[2];rng=st.rng
    trunk=root+[.07,-.05,h*.24]
    fork=root+[-.03,-.12,h*.51]
    st.wood([root,trunk,fork],[.057,.048,.031],7)
    # 橙色の元木のしだれる外形を利用。カードを対角にねじり、幹から枝先までをつなぐ。
    v,f,_,_=st.parts[0]
    xyz=st.points[0].copy()
    delta=xyz-root
    xyz[:,2]=root[2]+.16*h+.84*delta[:,2]
    xyz[:,0]+=.044*np.sin(delta[:,2]*3.7+delta[:,0]*2.6)
    xyz[:,2]+=.060*np.sin(delta[:,1]*3.4+delta[:,0]*1.7)
    normal=xyz-(lo+hi)*.5
    normal[:,2]+=.70
    normal/=np.maximum(.001,np.linalg.norm(normal,axis=1)[:,None])
    uv=np.c_[(1028+1016*v[:,6])/2048,1-(1028+1016*v[:,7])/2048]
    start=len(st.mesh.faces)
    for face in f:st.mesh.patch(xyz[face],uv[face],normal[face])
    st.section(start,'satoyama_summer.png','夏色のモミジの樹冠')
    for j in range(7):
        a=j*2.40+.24
        side=np.r_[np.cos(a)*size[0]*.5,np.sin(a)*size[1]*.5,0.]
        end=root+side*(.59-.022*j)+[0,0,h*(.47+.064*j)]
        shoulder=(trunk+end)*.5+[0,0,-.09]
        base=trunk+j/10*(fork-trunk)
        st.wood([base,shoulder,end],[.026,.014,0],3)
        tip=end+side*.33+[0,0,-.36]
        start=len(st.mesh.uvs)
        spray(st,end,tip,.50,a+1.47,j%4)
        st.mesh.uvs[start:]=(np.asarray(st.mesh.uvs[start:])-[0,.25]).tolist()
        st.parts_index[-1]['texture']='../satoyama_summer.png'

if __name__=='__main__':
    key=sys.argv[1]
    st=Stand(key)
    st.input_groups=[list(range(len(st.parts)))]
    globals()['build_'+key](st)
    if key=='m18':st.after_fit=fit_culm_rings
    st.save()
