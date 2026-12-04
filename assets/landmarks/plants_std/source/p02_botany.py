import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
def components(pts,faces):
    coords,back=np.unique(pts[faces].round(4).reshape(-1,3),axis=0,return_inverse=True)
    f=back.reshape(-1,3)
    edge=coo_matrix((np.ones(f.size),(f.ravel(),np.roll(f,1,axis=1).ravel())),shape=(len(coords),len(coords)))
    _,labels=connected_components(edge,directed=False)
    return [coords[labels==i] for i in np.unique(labels)]


def basal(points):
    low=points[:,2].min()
    base=points[points[:,2]<=low+.023]
    return np.r_[np.unique(base[:,:2].round(5),axis=0).mean(0),low]


def spray(st,foot,tip,width,yaw,tile,fold=.11):
    """枝の長軸に沿って折った二面。葉脈の向きは根元から先端へ続く。"""
    foot,tip=np.asarray(foot),np.asarray(tip)
    lateral=np.array([np.cos(yaw),np.sin(yaw),.13*np.sin(yaw*2)])*width*.5
    ridge=np.array([-np.sin(yaw),np.cos(yaw),.17])*width*fold
    u0=(tile%4+.02344)/4;u1=(tile%4+.97656)/4
    v0=1-(tile//4+.97656)/4;v1=1-(tile//4+.02344)/4
    if tile in (4,5,6):v0,v1=v1,v0 # 絵のつるは上から下へ伸びる
    if st.rng.random()<.5:u0,u1=u1,u0
    norm=np.array([-.36*np.sin(yaw),.36*np.cos(yaw),.88]);norm/=np.linalg.norm(norm)
    start=len(st.mesh.faces)
    for left,right,ua,ub in [(-lateral,ridge,u0,(u0+u1)*.5),(ridge,lateral,(u0+u1)*.5,u1)]:
        st.mesh.patch([foot+left,foot+right,tip+right,tip+left],[[ua,v0],[ub,v0],[ub,v1],[ua,v1]],[norm]*4)
    st.section(start,'minoge_sprigs.png','枝先・草葉')


def clipped(st,root,lo,hi,detail=26):
    """刈り口に小葉の先が残る丸い株。外向きの新梢を小さく分散する。"""
    size=hi-lo;center=(hi+lo)*.5
    st.crown(center,size*.99,14)
    for j in range(detail):
        a=j*2.4+st.rng.uniform(-.19,.19)
        z=-.73+1.65*(j+.5)/detail
        side=np.sqrt(1-z*z)*np.array([np.cos(a),np.sin(a)])
        end=center+np.r_[side*size[:2]*.45,z*size[2]*.5]
        length=st.rng.uniform(.20,.34)*min(size)
        base=end-np.r_[side*length*.60,length*.68]
        spray(st,base,end,length*1.04,a+1.25,st.rng.integers(0,4))


def grass(st,root,h,width,tiles=(8,9,14),n=3):
    start=len(st.mesh.verts)
    for j in range(n):
        a=j*np.pi/n+st.rng.uniform(-.47,.47)
        lean=np.array([np.sin(a),np.cos(a)])*h*st.rng.uniform(.12,.42)
        spray(st,root,root+np.r_[lean,h*st.rng.uniform(.78,1.03)],width,a,st.rng.choice(tiles))
    st.grass_vertices.append((st.batch,start,len(st.mesh.verts)))


def build_m03(st):
    for part in (0,4):
        for block in components(st.points[part],st.parts[part][1]):
            lo,hi=block.min(0),block.max(0);root=basal(block)
            st.plant(root,'庭の刈り込み')
            clipped(st,root,lo,hi,36)
    for i in (1,2):
        # 細い三角形の足を残し、ひとつの株から曲がる細葉に置き換える。
        triangles=st.points[i][st.parts[i][1]]
        feet=triangles[np.arange(len(triangles)),triangles[:,:,2].argmin(1)]
        taken=[]
        for pts,root in zip(triangles,feet):
            if taken and np.linalg.norm(np.array(taken)-root,axis=1).min()<.27:continue
            taken.append(root);st.plant(root,'庭の下草')
            grass(st,root,max(.16,np.ptp(pts[:,2])),st.rng.uniform(.17,.35),n=2)
    block=st.used(6);lo,hi=block.min(0),block.max(0)
    # 上に残った枝葉は剪定した庭木の頂部。隣の株と同じ敷地高を基準に幹を通す。
    base=np.array([p['root'] for p in st.plants[:7]])
    xy=(lo+hi)[:2]*.5
    root=np.r_[xy,base[np.linalg.norm(base[:,:2]-xy,axis=1).argmin(),2]]
    st.plant(root,'段を残した庭木')
    top=np.r_[xy+.12,hi[2]];h=top[2]-root[2]
    mid=root+.42*(top-root)+[.09,-.14,0]
    st.wood([root,mid,top],[h*.024,h*.018,0],7)
    clusters=sorted(components(st.points[6],st.parts[6][1]),key=lambda p:p[:,2].mean())
    for chunk in np.array_split(np.arange(len(clusters)),5):
        pts=np.vstack([clusters[i] for i in chunk])
        low,high=pts.min(0),pts.max(0);center=(low+high)*.5
        joint=root+(top-root)*max(.2,(center[2]-root[2])/h-.12)
        st.wood([joint,center],[h*.012,0],5)
        st.crown(center,np.maximum(high-low,[.28,.28,.30]),12)


def skirt(st,root,radius,height,heading,n=8):
    """木陰の芯と、肩から垂れる三出葉、外縁で折れ返す長草を重ねる。"""
    rng=st.rng
    for j in range(3):
        a=heading+j*2.28+rng.uniform(-.4,.4)
        side=np.array([np.cos(a),np.sin(a)])
        center=root+np.r_[side*radius*.35,height*(.30+.13*j)]
        st.crown(center,[radius*1.75,radius*1.64,height*(.70+.05*j)],9)
    for j in range(n):
        a=heading+2.40*j+rng.uniform(-.45,.45)
        side=np.array([np.cos(a),np.sin(a)])
        tangent=side[[1,0]]*[-1,1]
        tip=root+np.r_[side*radius*rng.uniform(.76,1.12)+tangent*rng.uniform(-.51,.51)*radius,rng.uniform(.03,.31)*height]
        shoulder=root+np.r_[side*radius*.54,height*rng.uniform(.48,.80)]
        bend=shoulder+.47*(tip-shoulder)+np.r_[side*radius*.12,.10*height]
        width=rng.uniform(.43,.67)*radius
        spray(st,shoulder,bend,width,a+1.4,rng.integers(4,7))
        spray(st,bend,tip,width*.80,a+1.7,rng.integers(4,7))
    for j in range(3):
        a=heading+j*2.1
        xy=radius*.80*np.array([np.cos(a),np.sin(a)])
        foot=root+np.r_[xy,.005]
        grass(st,foot,min(height*.45,rng.uniform(.48,1.05)),radius*rng.uniform(.67,1.05),n=3)


def build_m08(st):
    ids=np.unique(st.parts[0][1][:,0]//216)
    lobes=list(st.units(0,54));source_roots=list(st.units(2,20))
    for slot,index in enumerate(ids):
        wood=source_roots[slot][1];root=wood[:20:4].mean(0)
        crowns=[p for j,p,_ in lobes if j//4==index]
        vertices=np.vstack(crowns);top=vertices[:,2].max();h=top-root[2]
        st.plant(root,'林冠と根元のやぶ')
        end=crowns[0].mean(0);mid=root+.45*(end-root)+[-.10,.14,0]
        st.wood([root,mid,end],[max(.12,h*.025),max(.10,h*.020),.04],7)
        for block in crowns:
            lo,hi=block.min(0),block.max(0);center=(lo+hi)*.5
            st.crown(center,np.maximum(hi-lo,.42),14)
            st.wood([mid,mid+.52*(center-mid)+[0,.11,-.15],center],[.09,.055,0],4)
        radius=np.clip(np.ptp(vertices[:,:2],axis=0).mean()*.41,1.07,2.2)
        lower=max(h*.49,vertices[:,2].min()-root[2]+.8)
        skirt(st,root,radius,lower,st.rng.uniform(0,2*np.pi),10)


def build_m10(st):
    from pathlib import Path
    roots=np.load(Path(__file__).with_name('samples')/'m10_roots.npy')
    # 元の8枚断面を一列おきに読み、足元と天端の起伏を拾う。
    strips=st.points[0][:1312].reshape(-1,32,3)
    for j in range(0,len(strips),2):
        pts=strips[j:min(j+2,len(strips))].reshape(-1,3)
        low,high=pts[:,2].min(),pts[:,2].max()
        xy=pts[:,:2].mean(0);root=np.r_[xy,low]
        width=st.rng.uniform(1.10,1.26)
        st.plant(root,'折り返し場のツツジ')
        clipped(st,root,np.r_[xy-width*.5,low],np.r_[xy+width*.5,high],8)
        fork=root+[.035,-.025,.26*(high-low)]
        st.wood([root,fork],[.044,.027],4)
        st.wood([fork,fork+[.10,.04,.18]],[.026,0],3)
    species=[3,4,4,5,3,5,4,3]
    for i,root in enumerate(roots):
        part=species[i];serial=species[:i].count(part)
        quads=st.points[part].reshape(-1,4,3)[serial*52:(serial+1)*52]
        pts=quads.reshape(-1,3);top=pts[:,2].max();h=top-root[2]
        st.plant(root,'仕立てた松' if part==4 else '広場の庭木')
        crown_top=quads[-4:].reshape(-1,3).mean(0)
        mid=root+.45*(crown_top-root)+[.11,.05,0]
        knee=root+.72*(crown_top-root)+[-.09,.16,0]
        st.wood([root,mid,knee,crown_top],[h*.024,h*.018,h*.010,0],7)
        for branch in quads.reshape(-1,16,3):
            lo,hi=branch.min(0),branch.max(0);center=(lo+hi)*.5
            joint=root+(crown_top-root)*max(.21,(center[2]-root[2])/h-.14)
            elbow=joint+(center-joint)*.60+[0,0,-.09]
            st.wood([joint,elbow,center],[h*.012,h*.006,0],3)
            span=np.maximum(hi-lo,[.27,.27,.19])*[1.12,1.13,.78 if part==4 else .97]
            st.crown(center,span,5 if part==4 else 7)
            if part==4:
                a=st.rng.uniform(0,6.28);off=np.r_[np.cos(a),np.sin(a),.5]
                spray(st,center-.05*off,center+.35*off,.41,a+1.55,st.rng.integers(12,14))


def build_m12(st):
    st.input_groups=[list(range(6)),[6],[7]]
    for j in range(len(st.parts)):
        st.batch=0 if j<6 else j-5
        pts=st.used(j);lo,hi=pts.min(0),pts.max(0)
        base=basal(st.points[j]);st.plant(base,'広葉樹' if j else '切り出し端の枝葉')
        if j==0:
            st.crown((lo+hi)*.5,hi-lo,3)
        else:
            st.tree(base,lo,hi)


def low_growth(st,root,span,mode):
    h=span[2];width=span[:2]
    rim=root+[0,0,.45*h]
    st.crown(rim,[*width,.92*h],9)
    for j in range(4):
        a=st.rng.uniform(-.5,.5)+j*2.4
        side=np.r_[np.cos(a)*width[0],np.sin(a)*width[1],0]
        if mode=='vine':
            foot=rim+side*.24+[0,0,h*.30];end=root+.46*side+[0,0,h*.11]
            spray(st,foot,end,min(width)*.46,a+1.56,st.rng.integers(4,7))
        else:
            end=root+side*.41+[0,0,h*st.rng.uniform(.57,.95)]
            spray(st,root+side*.11,end,min(width)*.55,a+.68,7 if j%2==0 else st.rng.integers(0,4))
    grass(st,root+.24*side,h*.78,min(width)*.77,n=2)


def build_m13(st):
    st.input_groups=[list(range(5)),[5,6],[7,8],[9,10]]
    # 南の林縁では一本の木から出る6本の横枝が独立した断面に分かれている。
    branches=list(st.units(0,20));lobes=dict((i,p) for i,p,_ in st.units(1,200))
    heights=[5.9,7.65,7.1,7.7,6.25,6.7,4.5]
    for index in np.unique([j//6 for j,_,_ in branches]):
        subset=[(j,p) for j,p,_ in branches if j//6==index]
        j,first=subset[0];root=first[::4].mean(0);h=heights[index]
        root[2]-=h*(.30+(j%6)*.092)*.59
        st.plant(root,'林縁の低い枝とつる')
        for j,wood in subset:
            foot=wood[::4].mean(0);end=wood[3::4].mean(0)
            st.wood([foot,end],[.068,.026],5)
            if j in lobes:
                block=lobes[j];lo,hi=block.min(0),block.max(0)
                st.crown((lo+hi)*.5,hi-lo,14)
        skirt(st,root,1.60,h*.51,st.rng.uniform(0,6.28),8)
    for (i,p,_),(_,v,_) in zip(st.units(3,16),st.units(4,36)):
        root=p[::4].mean(0);h=max(.25,np.max(v[:,2])-root[2])
        st.plant(root,'道側の長草と低木')
        low_growth(st,root,np.r_[np.maximum(np.ptp(v[:,:2],axis=0),.4),h],'vine')
    # 切り出し境界の枝葉。幹の面がサンプル外にある個体は、見えている枝先だけを再現する。
    for part,stride,missing,woodpart,ws in [(1,200,{17},0,20),(4,36,{25,26},3,16)]:
        for i,_,p in st.units(part,stride):
            if i not in missing:continue
            w=st.points[woodpart][i*ws:(i+1)*ws]
            root=w[::4].mean(0)
            if part==1:root[2]-=heights[i//6]*(.30+(i%6)*.092)*.59
            lo,hi=p.min(0),p.max(0)
            st.plant(root,'切り出し端の枝葉')
            st.crown((lo+hi)*.5,np.maximum(hi-lo,.08),6)
    # 橋の斜面のつるは高所から足元まで連なり、節の間で横へ回り込む。
    st.batch=1
    for (_,w,_),(_,leaf,_) in zip(st.units(5,20),st.units(6,140),strict=True):
        root=w[::4].mean(0);top=w[3::4].mean(0);axis=top-root
        st.plant(root,'橋ぎわのつるの垂れ幕')
        bend=root+.49*axis+np.r_[st.rng.uniform(-.26,.26,2),0.]
        st.wood([root,bend,top],[.047,.033,0],5)
        for j,b in enumerate(leaf.reshape(7,20,3)):
            lo,hi=b.min(0),b.max(0);center=(lo+hi)*.5
            st.crown(center,np.maximum(hi-lo,.3)*[.96,.97,1.09],6)
            for k in range(3):
                a=st.rng.uniform(-.42,.42)+j*2.4+k*2.1
                side=np.r_[np.cos(a),np.sin(a),0.]
                head=center+.44*side
                tail=head+.48*side+[0,0,-min(.95,.22*axis[2])]
                spray(st,head,tail,st.rng.uniform(.49,.75),a+1.48,st.rng.integers(4,7))
        grass(st,root,.85,1.02,n=3)
    for batch,stem,fol,stride in [(2,7,8,28),(3,9,10,96)]:
        st.batch=batch
        for (_,w,_),(_,p,_) in zip(st.units(stem,20),st.units(fol,stride),strict=True):
            root=w[::4].mean(0);span=np.ptp(p,axis=0);span[2]=p[:,2].max()-root[2]
            st.plant(root,'林床の草と低木' if batch==2 else '分岐の植え込み')
            low_growth(st,root,span,'fern' if batch==2 else 'vine')


def build_m16(st):
    st.input_groups=[[0,1,2],[3,4,5]]
    west=components(st.points[1],st.parts[1][1]);centers=np.array([p.mean(0) for p in west])
    for i,w,_ in st.units(0,20):
        root=w[::4].mean(0)
        pts=west[np.linalg.norm(centers[:,:2]-root[:2],axis=1).argmin()]
        lo,hi=pts.min(0),pts.max(0);lo[2]=root[2]+.052
        st.plant(root,'西のツツジの刈り込み')
        st.wood([root,root+[.03,.04,.32]],[.041,.023],5)
        clipped(st,root,lo,hi,10)
    st.batch=1
    for (_,w,_),(_,p,_) in zip(st.units(3,36),st.units(4,32),strict=True):
        root=w.reshape(-1,3,3)[:,:2].reshape(-1,3).mean(0)
        height=p[:,2].max()-root[2]
        r=np.maximum(np.ptp(p[:,:2],axis=0)*.52,.4)
        st.plant(root,'林床のつるとシダ')
        for j in range(3):
            a=j*2.4+st.rng.uniform(-.5,.5);side=np.array([np.cos(a),np.sin(a)])
            mid=root+np.r_[side*r*.23,height*(.26+j*.19)]
            st.crown(mid,np.r_[r*1.39,height*.72],9)
        for j in range(7):
            a=j*2.4+st.rng.uniform(-.35,.35)
            side=np.r_[r*[np.cos(a),np.sin(a)],0]
            end=root+.77*side+[0,0,height*.10]
            shoulder=root+.45*side+[0,0,height*st.rng.uniform(.61,.89)]
            if j%3==0:
                spray(st,root+.30*side,root+.69*side+[0,0,min(.81,height*.37)],min(.94,min(r)*.55),a+.9,7)
            else:spray(st,shoulder,end,min(r)*.73,a+1.45,st.rng.integers(4,7))
    for i,p,_ in st.units(5,12):
        bottom=p.reshape(3,4,3)[:,:2,:].mean((0,1))
        span=np.ptp(p,axis=0)
        st.plant(bottom,'林床から垂れる長草')
        grass(st,bottom,span[2],max(span[:2]),n=3)


def build_m17(st):
    for i in (0,1):
        pts=st.used(i);root=basal(pts);st.plant(root,'中央の広葉樹')
        st.tree(root,pts.min(0),pts.max(0))
    for i,wood,_ in st.units(2,18):
        tris=wood.reshape(6,3,3);root=tris[:,:2].mean((0,1))
        high=tris[:,2,:];h=(high[:,2].mean()-root[2])/.58
        radius=np.median(np.linalg.norm(high[:,:2]-root[:2],axis=1))/.25
        st.plant(root,'石垣沿いのツツジ類')
        # 元の茶色い尖端は一株の2本の叉。位置を残し、外周には細かい新梢を足す。
        h=.55+.58*h
        a=st.rng.uniform(0,2*np.pi);side=np.r_[np.cos(a),np.sin(a),0.]
        lower=root+[0,0,.33*h]
        st.crown(lower,[radius*2.42,radius*2.37,h*.72],3)
        crest=root+.15*radius*side+[0,0,.68*h]
        st.crown(crest,[radius*2.49,radius*2.53,h*.64],4)
        if i%7==0:
            st.wood([root,lower],[.040,0],3)
        if i%4==0:
            foot=crest+.53*radius*side
            spray(st,foot,foot+.33*radius*side+[0,0,.18*h],radius*.70,a+1.45,st.rng.integers(0,4))


def bamboo_axis(st,path,radii,sides):
    """竹稈の断面は曲線の接線に直交させる。節と縦筋は専用UV区画から読む。"""
    path=np.asarray(path);tangent=np.gradient(path,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    basis=np.cross(tangent,[0.,1.,0.]);basis/=np.linalg.norm(basis,axis=1)[:,None]
    other=np.cross(tangent,basis)
    a=np.arange(sides)*2*np.pi/sides+st.rng.uniform(0,2*np.pi)
    dirs=basis[:,None]*np.cos(a)[None,:,None]+other[:,None]*np.sin(a)[None,:,None]
    ring=path[:,None]+np.asarray(radii)[:,None,None]*dirs
    start=len(st.mesh.faces)
    for j in range(len(path)-1):
        for k in range(sides):
            end=(k+1)%sides
            u=.752+.245*np.array([k,k+1])/sides
            corners=[ring[j,k],ring[j,end],ring[j+1,end],ring[j+1,k]]
            normals=[dirs[j,k],dirs[j,end],dirs[j+1,end],dirs[j+1,k]]
            st.mesh.patch(corners,[[u[0],.003],[u[1],.003],[u[1],.247],[u[0],.247]],normals)
    st.section(start,'minoge_sprigs.png','竹の稈・小枝')


def build_m18(st):
    st.input_groups=[[0,1],[2,3]]
    for i,wood,_ in st.units(0,544):
        root=wood[:32:4].mean(0)
        leaves=st.points[1][i*792:(i+1)*792].reshape(-1,3)
        st.plant(root,'南の庭の仕立て木')
        st.tree(root,leaves.min(0),leaves.max(0))
    st.batch=1
    for (_,stem,_),(_,leaves,_) in zip(st.units(2,28),st.units(3,36),strict=True):
        base=stem[:16:4].mean(0);tip=stem[3:16:4].mean(0)
        reach=tip-base;h=reach[2]
        st.plant(base,'北岸の竹')
        def stalk(t):
            return base+np.r_[reach[:2]*(.29*t+.71*t*t),h*t]
        tt=np.linspace(0,1,5)
        diameter=st.rng.uniform(.083,.109)
        bamboo_axis(st,[stalk(t) for t in tt],diameter*.5*(1-.86*tt**1.19),7)
        phase=st.rng.uniform(0,2*np.pi)
        shoulder=leaves.reshape(3,12,3).mean(axis=1)
        for j,t in enumerate([.42,.53,.64,.70,.78,.83,.89,.94]):
            joint=stalk(t)
            aim=shoulder[min(2,j//3)]-joint
            a=np.arctan2(aim[1],aim[0])+(j%3-1)*.96+st.rng.uniform(-.30,.30)
            side=np.array([np.cos(a),np.sin(a)]);across=side[[1,0]]*[-1,1]
            length=st.rng.uniform(.91,1.69)*(1-.23*t)
            elbow=joint+np.r_[side*.46*length,.051*h]
            twig=joint+np.r_[side*length,.048*h]
            bamboo_axis(st,[joint,elbow,twig],[.018,.011,.0045],3)
            for k in ([0,2] if j in (0,7) else [0,1,2]):
                s=k-1
                foot=joint+.48*(twig-joint)+np.r_[.05*across,.023*h]
                end=twig+np.r_[.69*side+across*s*st.rng.uniform(.42,.78),-st.rng.uniform(.41,.83)]
                spray(st,foot,end,st.rng.uniform(.94,1.41),a+1.3+s*.78,st.rng.integers(10,12))
        for j in range(3):
            a=phase+2.4*j
            spray(st,stalk(.95),tip+np.r_[np.cos(a)*.29,np.sin(a)*.29,-.055*h],.55,a+1.45,10+j%2)
