"""北原の元の幹断面、草の基線、製材所の植え床を利用する。"""
import numpy as np
from p02_botany import components,spray
from p04_banks import fan

def dir3(a):
    return np.array([np.cos(a),np.sin(a),0.])

def patch_centers(st,indices):
    rows=[]
    for i in indices:
        for j in np.unique(st.parts[i][1][:,0]//4):
            p=st.points[i][4*j:4*j+4]
            if len(p)<4:continue
            base=(p[0]+p[1])*.5
            height=(p[2:,2]-p[:2,2][::-1]).mean()
            rows.append((base,np.clip(height,.32,1.28),np.linalg.norm(p[0,:2]-p[1,:2])))
    return rows

def choose(st,rows,spacing,maximum):
    selected=[]
    for i in st.rng.permutation(len(rows)):
        root=rows[i][0]
        if any(np.linalg.norm(row[0][:2]-root[:2])<spacing for row in selected):continue
        selected.append(rows[i])
        if len(selected)>=maximum:break
    return selected

def rooted_shrub(st,root,w,h,detail):
    a=st.rng.uniform(0,6.28)
    for j in range(2):
        r=w*st.rng.uniform(.65,.90)
        center=root+dir3(a+j*2.86)*.21*w+[0,0,h*(.39+.14*j)]
        st.crown(center,[r,r*1.07,h*.84],detail)
    tip=root+dir3(a+.81)*.51*w+[0,0,h*.48]
    spray(st,root+[0,0,.18*h],tip,.64*w,a+1.7,st.rng.integers(0,7),.18)

def woods(st):
    short=st.key=='k05'
    treeparts=(0,) if short else (0,5)
    roots=[]
    for i in treeparts:
        for block in components(st.points[i],st.parts[i][1]):
            h=np.ptp(block[:,2])
            if h<2 or np.linalg.norm(np.ptp(block[:,:2],axis=0))>h*.35:continue
            lower=block[block[:,2]<block[:,2].min()+.39*h]
            upper=block[block[:,2]>block[:,2].max()-.17*h]
            root=lower.mean(0);h=upper[:,2].mean()-root[2]
            roots.append(root)
            st.plant(root,'北原の若木' if short else '斜面の枝付き広葉樹')
            a=st.rng.uniform(0,6.28);radius=h*st.rng.uniform(.19,.29)
            top=upper.mean(0);fork=root+.44*(top-root)
            st.wood([root,fork,top],[h*.021,h*.014,.008],4 if short else 6)
            for j in range(3 if short else 6):
                t=j/(2 if short else 5);side=dir3(a+j*2.4)
                center=root+(top-root)*(.51+.44*t)+side*radius*(.66-.38*t)
                start=root+(.31+.46*t)*(top-root)
                st.wood([start,center],[h*(.008-.003*t),.005],3)
                extent=radius*(1.50-.30*t)
                st.crown(center,[extent,extent*.86,h*(.31-.08*t)],4 if short else 9)
    if short:
        items=choose(st,patch_centers(st,[3,4]),.62,12)
        for i,(root,h,w) in enumerate(items):
            st.plant(root,'足元のシダと長草')
            a=st.rng.uniform(0,6.28)
            for j in range(3):
                side=dir3(a+j*2.4)
                fern=(i+j)%5==0
                height=min(h,.60 if fern else .93)
                width=np.clip(w*.61,.34,.80 if fern else .92)
                spray(st,root,root+side*height*(.82 if fern else .42)+[0,0,height*(.70+.09*j)],
                      width,a+j*2.4+1.52,7 if fern else (8,9,14)[j],.20)
        def preserve(st,v,f):
            v[:]=np.array(st.mesh.verts)
        st.after_fit=preserve
    else:
        rows=patch_centers(st,[3,4,8,9])
        for j,(root,h,w) in enumerate(choose(st,rows,.85,32)):
            st.plant(root,'林床の幼木と草')
            if j%4:
                rooted_shrub(st,root,np.clip(w*1.32,.72,2.00),h,6)
            else:
                a=st.rng.uniform(0,6.28)
                for k in range(3):fan(st,root,h,w*.54,a+k*2.4,(8,9,14)[k])

def low(st):
    rows=patch_centers(st,[2,3,6])
    stocks=choose(st,rows,1.04,24)
    roots=np.array([r for r,h,w in stocks])
    st.additional_ground={0:[]}
    def ground(xy):
        d=np.linalg.norm(roots[:,:2]-xy,axis=1)
        return np.average(roots[:,2],weights=1/np.maximum(.035,d)**3.6)
    for j,(root,h,w) in enumerate(stocks):
        st.plant(root,'斜面の低木と草')
        first=len(st.mesh.verts)
        a=st.rng.uniform(0,6.28)
        if j%6==4:
            for k in range(3):fan(st,root,h*.85,w*.49,a+k*2.4,(8,9,14)[k])
        else:
            height=min(h*1.15,1.28);size=np.clip(w*1.8,1.05,2.1)
            rooted_shrub(st,root,size,height,5)
            fork=root+[0,0,height*.22]
            st.wood([root-[0,0,.045],fork],[.047,.035],3)
            st.wood([fork,fork+dir3(a)*.32*size+[0,0,.22*height]],[.036,.012],3)
            st.crown(root+[0,0,height*.23],[size*.68,size*.64,height*.62],2)
        for vid in range(first,len(st.mesh.verts)):
            v=np.array(st.mesh.verts[vid]);z=ground(v[:2])
            st.additional_ground[0].append([*v[:2],z])
            v[2]+=z-root[2];st.mesh.verts[vid]=v
    def preserve(st,v,f):
        v[:]=np.asarray(st.mesh.verts)
    st.after_fit=preserve

def mill(st):
    ground=st.used(0);org=ground.mean(0)
    slope=np.linalg.lstsq(ground[:,:2]-org[:2],ground[:,2]-org[2],rcond=None)[0]
    old=np.vstack([st.used(i) for i in range(1,6)])
    roots=[]
    for n in st.rng.permutation(len(old)):
        xy=old[n,:2]
        if any(np.linalg.norm(root[:2]-xy)<.38 for root in roots):continue
        z=org[2]+(xy-org[:2])@slope
        roots.append(np.r_[xy,z])
    for j,root in enumerate(roots):
        st.plant(root,'製材所の植え床の草本')
        near=np.linalg.norm(old[:,:2]-root[:2],axis=1)<.53
        h=np.clip(np.quantile(old[near,2],.91)-root[2],.18,.77)
        w=st.rng.uniform(.40,.70);a=st.rng.uniform(0,6.28)
        if j%5 in (0,1):
            rooted_shrub(st,root,w*1.21,h,4)
        else:
            for k in range(3):
                side=dir3(a+2.4*k)
                spray(st,root,root+side*w*.37+[0,0,h*st.rng.uniform(.78,1.14)],w,a+2.4*k+1.53,
                      7 if j%5==3 else (8,9,14)[k],.19)
