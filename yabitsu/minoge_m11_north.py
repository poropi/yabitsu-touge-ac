"""M11の蓑毛橋、仁王門の登り口、案内図、駐車場、春陽橋。"""
import numpy as np
import shapely
from PIL import Image, ImageDraw

from . import kn5, kn5_patch
from .house_kit import Parts
from .kominoge_stage import clip_triangles,circle_hits
from .kominoge_t02b_greenery import leaf_cluster,leaf_picture
from .minoge_m02_ground import MAIN
from .minoge_m02_stage import MODEL
from .minoge_m07_banks import Stream
from .minoge_m10_west import update_file
from .minoge_m11_north_ground import (ground_layers,improve_house_lot,lower_parking,outline,
                                      surface_patches,upstream_trees,photographed_verges)
from .town import grid_drape


def textures(manifest):
    for name,color in {'trim':(.19,.22,.19),'mapframe':(.13,.16,.13),'paper':(.77,.79,.71),
                       'bamboo':(.37,.46,.21),'bucket':(.83,.80,.69),'lid':(.88,.52,.10),
                       'red':(.58,.18,.13),'greenwire':(.46,.67,.59)}.items():
        manifest.add_material('m11_north_'+name,color=color)
    rng=np.random.default_rng(4476)
    im=Image.new('RGB',(192,312),'#d7daca')
    draw=ImageDraw.Draw(im)
    draw.rectangle((9,9,183,37),fill='#afc0a8')
    for i in range(21):
        x,y=rng.integers([18,49],[161,250]);dx,dy=rng.integers(5,31,2)
        draw.ellipse((x,y,x+dx,y+dy),fill=('#9eae92','#bac9a7','#a4b99e')[i%3])
    draw.line([(39,275),(64,241),(85,209),(68,183),(108,155),(102,128),(145,85),(139,59)],fill='#a37970',width=3)
    draw.line([(14,259),(47,230),(57,211),(111,190),(151,152),(177,139)],fill='#8dabb1',width=2)
    for i in range(5):draw.rectangle((14,282+4*i,127-i*10,283+4*i),fill='#9c9e92')
    def save(name,img,alpha=False):
        n='m11_north_'+name
        (manifest.root/(n+'.dds')).write_bytes(kn5.dds_bytes(img,alpha_ref=.28 if alpha else None))
        manifest.add_material(n,texture=n+'.dds',alpha=alpha,alpha_ref=.28 if alpha else None,two_sided=alpha)
    save('map',im)
    # Low-contrast granular stone, instead of the river-bed texture whose
    # long white streaks turn small stones into jagged vertical stripes.
    from .textures import periodic_noise
    tone=95+31*(periodic_noise(256,6,rng)-.5)+rng.normal(0,6,(256,256))
    save('worn_stone',Image.fromarray(np.uint8(np.clip(tone[:,:,None]*[1.03,1.02,.98],0,255))))
    bamboo=leaf_picture(bamboo=True).convert('RGBA')
    bamboo.alpha_composite(bamboo.rotate(48,Image.Resampling.BICUBIC))
    bamboo.alpha_composite(bamboo.rotate(-72,Image.Resampling.BICUBIC))
    save('bamboo_leaf',bamboo,True)
    im=Image.new('RGBA',(256,256));dr=ImageDraw.Draw(im)
    for j in range(-256,514,32):
        for x in (j,j+1):
            dr.line((x,0,x+256,256),fill=(139,181,164,255),width=2)
            dr.line((x,0,x-256,256),fill=(128,165,148,255),width=2)
    save('mesh',im,True)


def static_edits(track,layout):
    pole='1WALL_hk_m02_post_info_arm_m02_rust'
    origin=layout.features['info_arm'][0];target=layout.at(175.44,4.33)[0]
    _,floor=ground_layers(track,layout)
    gate_area=outline(layout,[(171.30,-3.8),(176.36,-3.8),(178.7,-11.5),(181.05,-17.0),
                              (178.46,-18.3),(175.15,-11.3)])
    center=layout.at(235)[0]
    # The finial of the principal H00 roof sits north of the secondary wing.
    # Clearing a line to the centre of both wings leaves this finial occluded.
    from .minoge_m06_audit import source_placements
    from .minoge_m11_north_ground import BASE
    import json
    house=source_placements(json.loads((BASE/'m10_placement.json').read_text()))['m03_H00']
    roof=house.xyz[house.xyz[:,2]>house.xyz[:,2].max()-.09].mean(axis=0)
    eye=np.r_[layout.at(235,1.23)[0],layout.z(center)[0]+2.5]
    ray=roof-eye;length=np.linalg.norm(ray)
    across=np.cross(ray,[0,0,1]);across/=np.linalg.norm(across)
    roof_rays=[ray+across*x+[0,0,z] for x in (-4.1,-1.8,0.,1.8,4.1) for z in (-2.05,-.64,.32,.85)]
    def edit(flat):
        edits={}; stats={};node=flat.nodes[pole];v,f=node.mesh(flat.data)
        xyz=kn5_patch.world_vertices(v);base=xyz[:,2].min()
        shift=np.r_[target-origin,floor(target)[0]-.015-base]
        for k,n in flat.nodes.items():
            if k.startswith('hk_m08_north_m02_wiremesh'): # retain posts and the physical railing
                v,f=n.mesh(flat.data)
                edits[k]=kn5_patch.indices_payload(flat,n,f[:0])
            elif k in (pole,'hk_m02_signs_m02_rust','hk_m02_signs_m02_sign_info','hk_m02_signs_m02_sign_metal'):
                v,f=n.mesh(flat.data);xyz=kn5_patch.world_vertices(v);s,d=layout.coordinates(xyz[:,:2])
                if k==pole: sel=np.full(len(v),True)
                else:sel=(abs(s-168.8)<1.0)&(d>.8)&(d<5.15)&(xyz[:,2]>base+4.3)&(xyz[:,2]<base+6.4)
                if np.any(sel[f].any(1)!=sel[f].all(1)):raise ValueError('電光掲示板の腕の分離に失敗')
                if sel.any():
                    vv=v.copy();vv[sel,:3]+=shift@kn5.C.T
                    payload=kn5_patch.indices_payload(flat,n,f,vv)
                    if k==pole:
                        import struct
                        c=vv[:,:3].mean(0);rr=np.linalg.norm(vv[:,:3]-c,axis=1).max()+.001
                        payload=payload[:-17]+struct.pack('<4f',*c,rr)+payload[-1:]
                    edits[k]=payload;stats[k]=int(sel.sum())
            elif k.startswith('1WALL_m02_east_upper'):
                v,f=n.mesh(flat.data);q=kn5_patch.world_vertices(v)[f].mean(axis=1)[:,:2]
                inside=shapely.contains_xy(gate_area.buffer(.10),*q.T)
                if inside.any():edits[k]=kn5_patch.indices_payload(flat,n,f[~inside]);stats[k]=int(inside.sum())
            elif k.startswith('hk_m04_copse_') and ('_m04_crown' in k):
                v,f=n.mesh(flat.data)
                # Every branch consists of three crossed quads, forward and back in separate nodes.
                if len(v)%12: continue
                centers=kn5_patch.world_vertices(v).reshape(-1,12,3).mean(axis=1)
                t=(centers-eye)@ray/(length*length)
                residual=centers-eye-t[:,None]*ray
                cut=(t>.026)&(t<.92)&(np.linalg.norm(residual[:,:2],axis=1)<(1.6+3.7*t))&(abs(residual[:,2])<1.25+2.1*t)
                # A leaf card can graze the finial even if its supporting branch
                # centre is outside this opening. Cut complete branches hit on the
                # way to the observed roof and a narrow margin of sky above it.
                verts=kn5_patch.world_vertices(v);tri=verts[f]
                a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];delta=eye-tri[:,0];q=np.cross(delta,a)
                for axis in roof_rays:
                    h=np.cross(axis,b);det=(a*h).sum(1)
                    det[abs(det)<1.e-9]=np.nan
                    u=(delta*h).sum(1)/det;vv=(q*axis).sum(1)/det;depth=(b*q).sum(1)/det
                    hit=(u>=0)&(vv>=0)&(u+vv<=1)&(depth>.01)&(depth<.995)
                    cut[f[hit,0]//12]=True
                if cut.any():
                    edits[k]=kn5_patch.indices_payload(flat,n,f[~cut[f[:,0]//12]])
                    stats[k]=int(cut.sum())
        return edits,(stats,[*target,float(base+shift[2])])
    stats,foot=update_file(track/MODEL,edit)
    return stats,foot


def fit_lane(track,layout,manifest,group,land,floor):
    # A gravel path turns north behind the trees; 16_R shows the opening at the pole.
    path=outline(layout,[(171.3,-3.8),(176.43,-3.8),(178.7,-11.5),(181.05,-17.0),
                         (178.46,-18.3),(175.15,-11.3)]).difference(layout.gutter_area.buffer(.008))
    region=path.buffer(.86,join_style='mitre').difference(layout.gutter_area.buffer(.005))
    def grade(x,y):
        xy=np.c_[x,y]; s,d=layout.coordinates(xy);pts=shapely.points(xy)
        road=layout.z(layout.at(s))
        near=np.clip((-d-3.85)/10.5,0,1)
        z=road-.09+.052*np.maximum(-d-3.85,0.)
        z=z*(1-near**2)+floor(xy)*near**2
        dist=shapely.distance(path,pts);w=np.clip(1-dist/.84,0,1)
        return floor(xy)+(z-floor(xy))*w
    for file in (MAIN,MODEL):
        def change(flat):
            edits={}
            for k,n in flat.nodes.items():
                if not n.sphere or not circle_hits(n.sphere,region.bounds) or not (k.startswith('1GRASS_') or k.startswith('m02_parking_gravel')):continue
                v,f=n.mesh(flat.data);v,f,r=clip_triangles(v,f,region)
                if r['clipped_triangles'] or r['removed_triangles']:
                    edits[k]=kn5_patch.indices_payload(flat,n,f,v)
            return edits,list(edits)
        update_file(track/file,change)
    from .kominoge_t04_placement import Height
    tris=[]
    for tag,p,mat in [('drive',path,'m05_gravel'),('soil',region.difference(path),'m07_bank_soil')]:
        for i,(v,f,uv) in enumerate(grid_drape(p,grade,cell=.51,uv_scale=2.0)):
            manifest.add_mesh(group,f'1GRASS_m11_north_lane_{tag}_{i}',v,f,uv,mat)
            tris.append(v[f])
    return Height(np.concatenate(tris))


class Details:
    def __init__(self,layout,floor,manifest,group):
        self.layout,self.floor,self.manifest,self.group=layout,floor,manifest,group
        self.parts=Parts();self.contacts=[];self.rng=np.random.default_rng(44164536)
        self.leaves={}
    def root(self, key, xy, sink=.012):
        point=np.r_[xy,self.floor(xy)[0]-sink]
        self.contacts.append(dict(id='m11_north_'+key,xyz=[point.tolist()]))
        return point
    def at(self,s,d):
        return self.layout.at(s,d)[0]
    def post(self,key,s,d,h,r,mat):
        p=self.root(key,self.at(s,d))
        self.parts.cyl(mat,p,p+[0,0,h],r,seg=8)
        return p
    def box(self,p,t,a,b,low,high,mat):
        n=np.array([-t[1],t[0]])
        local=lambda x,y,z:np.r_[p[:2]+x*t+y*n,p[2]+z]
        self.parts.box(mat,local,-a/2,a/2,-b/2,b/2,low,high)
    def card(self,mat,p,across,low,high,uv=None):
        left=p+np.r_[-across,0];right=p+np.r_[across,0]
        self.parts.quad(mat,[left+[0,0,low],right+[0,0,low],right+[0,0,high],left+[0,0,high]],
                        uv if uv is not None else [[0,0],[1,0],[1,1],[0,1]])
    def unit(self,s):
        vec=self.at(s+.1,0)-self.at(s-.1,0)
        return vec/np.linalg.norm(vec)
    def pipe(self,key,coords,h,mat,r=.022):
        pts=[self.root(key+str(i),xy) for i,xy in enumerate(coords)]
        for p in pts:self.parts.cyl(mat,p,p+[0,0,h],r,seg=7)
        for p,q in zip(pts,pts[1:]):self.parts.cyl(mat,p+[0,0,h-.02],q+[0,0,h-.02],r*.88,seg=7)
        return np.array(pts)
    def bush(self,key,xy,h,r,mat='m10_ref_forest_sprig'):
        p=self.root(key,xy)
        tip=p+np.r_[self.rng.uniform(-.18,.18,2),.73*h]
        self.parts.cyl('m04_bark',p,tip,max(.019,.025*h),seg=5)
        self.sprigs(mat,p+[0,0,.43*h],r*.98,.42*h,3)
        self.sprigs(mat,tip,r*.98,.32*h,4)
    def sprigs(self,mat,at,r,h,count):
        buf=self.leaves.setdefault(mat,[])
        for v,_,uv in leaf_cluster(at,[r,r,h],self.rng,count):buf.append((v,uv))
    def finish(self):
        for n,v,f,uv,mat,show in self.parts.items('m11_north',None):self.manifest.add_mesh(self.group,n,v,f,uv,mat,show)
        for mat,items in self.leaves.items():
            v=np.concatenate([r[0] for r in items]);uv=np.concatenate([r[1] for r in items])
            self.manifest.add_mesh(self.group,'m11_north_leaves_'+mat,v,np.arange(len(v)).reshape(-1,4),uv,mat,cast_shadows=False)


def signs(D):
    near='m11_north_'
    # The map is parallel to the verge, with a slight lean towards the approaching driver.
    s,d=180.83,4.95;t=D.unit(s);face=np.array([t[1],-t[0]])
    feet=[]
    for i,off in enumerate([-.55,.55]):
        p=D.root('map_post_'+str(i),D.at(s,d)+off*t);feet.append(p)
        D.parts.cyl(near+'mapframe',p,p+[0,0,2.33],.038,seg=7)
    mid=np.mean(feet,axis=0);D.box(mid,t,1.18,.105,.40,2.34,near+'mapframe')
    D.card(near+'map',mid+np.r_[.056*face,0],t*.527,.48,2.24)
    # Opposite face is visible from the inland side of the hairpin.
    D.card(near+'map',mid-np.r_[.056*face,0],-t*.527,.48,2.24)
    stop=D.post('bus_stop',184.89,4.12,2.30,.035,'m02_metal'); D.box(stop,face,.38,.08,.65,2.06,near+'paper')
    D.box(stop,face,.36,.086,1.43,1.60,near+'lid')
    for z in (1.10,1.18,1.24):D.box(stop,face,.27,.087,z,z+.012,'m02_rail')
    D.box(stop,face,.29,.089,1.89,2.00,'m02_orange_faded')
    util=D.post('utility',178.98,5.45,9.8,.135,'m02_pole')
    # Low brown cabinet visible just landward of the mast in 16_L.
    p=D.root('mast_box',D.at(175.63,4.81));D.box(p,t,.65,.36,0.,.77,'m06_fudo_timber')
    for h in (7.95,9.18):
        D.parts.cyl('m02_rust',util+np.r_[t*-.52,h],util+np.r_[t*.52,h],.039,seg=6)
    sign=D.post('display',191.51,4.19,5.85,.093,'m02_sign_metal')
    D.box(sign,t,.42,.27,1.1,4.65,'m08_north_metal')
    D.box(sign+np.r_[t*.24,0],t,.38,.32,.20,.95,'m02_sign_metal')
    D.box(sign+np.r_[t*-.23,0],t,.29,.29,.20,1.36,'m08_north_metal')
    D.box(sign+np.r_[face*.18,0],t,.33,.27,5.58,5.84,near+'trim')
    for i,s in enumerate((190.51,194.42,196.01)):
        p=D.post('bucket_'+str(i),s,4.10,.52,.187,near+'bucket')
        for z,r in ((.44,.205),(.51,.19)):
            D.parts.cyl(near+'lid',p+[0,0,z],p+[0,0,z+.035],r,seg=12)
        # The top is covered; cylinder side alone would leave a visible hole.
        for j in range(12):
            a=j*np.pi/6;b=a+np.pi/6
            ring=lambda angle:p+[r*np.cos(angle),r*np.sin(angle),.547]
            D.parts.quad(near+'lid',[p+[0,0,.547],ring(a),ring((a+b)/2),ring(b)],[[0,0],[1,0],[1,1],[0,1]])
    p=D.post('lane_board',146.,-4.74,1.25,.056,'m06_fudo_timber'); D.box(p,D.unit(146),.46,.07,.85,1.22,'m06_fudo_timber')


def bridge(D):
    stream=Stream(D.layout)
    # A vertical rubble face supports the narrow strip in front of H09. Previous
    # treatment painted the material directly onto the inclined riverbank.
    chain=np.linspace(5.15,23.5,38)
    toe=stream.xy(chain,-6.63);crest=stream.xy(chain,-8.26);rear=stream.xy(chain,-9.11)
    lo=D.floor(toe)-.02;hi=D.floor(rear);deep=np.c_[rear,hi+.014]
    cap=np.c_[crest,hi+.014];foot=np.c_[toe,lo]
    keep=(hi>lo+.15); chain=chain[keep];deep,cap,foot=deep[keep],cap[keep],foot[keep];n=len(foot)
    idx=np.arange(n-1);f=np.c_[idx,idx+n,idx+n+1,idx+1];xyz=np.r_[foot,cap]
    uv=np.c_[np.tile(chain/2.1,2),xyz[:,2]/1.8]
    D.manifest.add_mesh(D.group,'m11_north_downstream_stone',xyz,np.r_[f,f[:,::-1]],uv,'m07_bank_masonry')
    xyz=np.r_[cap,deep]; D.manifest.add_mesh(D.group,'m11_north_downstream_lip',xyz,np.r_[f,f[:,::-1]],xyz[:,:2]/2.5,'m05_gravel')
    D.contacts.append({'id':'m11_downstream_bank','xyz':foot.tolist()})
    # White mesh behind the crest as seen in bridge_w, below the red shutters.
    xy=stream.xy(np.linspace(6.0,18.1,7),-9.22)
    posts=D.pipe('H09_fence',xy,.92,'m02_white')
    for p,q in zip(posts,posts[1:]):
        D.parts.quad('m11_north_mesh',[p+[0,0,.08],q+[0,0,.08],q+[0,0,.86],p+[0,0,.86]],
                     [[0,0],[3.0,0],[3.0,1.2],[0,1.2]])
    # bridge_e shows lower foliage extending down the high left bank, and the
    # gables alongside the far right bank; keep the river opening through the centre.
    for j,ch in enumerate(np.arange(-32.,-8.,1.23)):
        xy=stream.xy(ch,-5.15)[0];D.bush('up_vine_'+str(j),xy,D.rng.uniform(2.4,3.5),1.6)
    # Japanese gravel yard on the near bank. Pipe fence follows the grass beside
    # the access, not across its opening.
    D.pipe('H09_drive_pipe',D.layout.at(np.linspace(135.65,139.4,4),4.46),.64,'m08_north_metal')
    for j,s in enumerate(np.arange(125.9,136.,.69)):
        xy=D.at(s,-4.52-D.rng.uniform(.00,.18));D.bush('bridge_verge_'+str(j),xy,D.rng.uniform(.95,1.6),.60)


def temple_and_lane(D):
    # The two existing Jizo stones stand at +160.5, in front of the gate. Keep a gap
    # directly in front of their shelf, with a taller deciduous tree to its south.
    for j,(s,d,h,r) in enumerate([(157,-6.7,2.8,1.7),(158.1,-7.3,3.4,1.4),(159.2,-8.7,4.7,1.8),
                                  (162.85,-6.35,5.0,1.7),(163.65,-8.6,4.0,1.6),(156.4,-9.1,4.3,1.9)]):
        D.bush('nio_tree_'+str(j),D.at(s,d),h,r)
    for j,s in enumerate(np.arange(176.85,186.9,.82)):
        D.bush('lane_hedge_'+str(j),D.at(s,-8.4-D.rng.uniform(0,.7)),D.rng.uniform(2.2,4.0),1.25)
    for j,(s,d) in enumerate([(172.7,-12.8),(171.7,-16.8),(170.8,-20.5),(175.7,-22.1)]):
        D.bush('lane_rear_'+str(j),D.at(s,d),D.rng.uniform(3.85,4.65),2.85)
    for j,s in enumerate(np.arange(166.2,172.3,.88)):
        D.bush('lane_south_'+str(j),D.at(s,-7.0-D.rng.uniform(0,2.)),D.rng.uniform(2.0,3.8),1.15)
    # Rounded river stones in the face alongside the path, with irregular top boulders.
    def stone(key,xy,radius,height):
        # Seat each ring on the actual grade (including the sloping bank), so even
        # the outermost point of a broad stone has a measured contact.
        a=np.arange(7)*2*np.pi/7+D.rng.uniform(-.14,.14,7)+D.rng.uniform(0,np.pi)
        axes=np.c_[np.cos(a),np.sin(a)]*np.asarray(radius)*D.rng.uniform(.76,1.07,(7,1))
        height*=D.rng.uniform(.70,1.16)
        ring=xy+.84*axes
        z=D.floor(ring)
        feet=np.c_[ring,z-.024]
        D.contacts.append(dict(id='m11_north_'+key,xyz=feet.tolist()))
        waist=np.c_[xy+axes,z+.39*height]
        if height>.50:
            crown=np.c_[xy+.63*axes,np.maximum(z+.52*height,np.median(z)+height*D.rng.uniform(.72,.97,7))]
            tiers=(feet,waist,crown)
        else:
            tiers=(feet,waist)
        start=len(rock_vertices)
        for tier in tiers:rock_vertices.extend(tier)
        for j in range(len(tiers)-1):
            a0=start+7*j
            for i in range(7):
                k=(i+1)%7
                rock_faces.extend([(a0+i,a0+k,a0+k+7),(a0+i,a0+k+7,a0+i+7)])
        peak=np.r_[xy,np.median(z)+height]
        k=len(rock_vertices);rock_vertices.append(peak);last=k-7
        rock_faces.extend([(last+i,last+(i+1)%7,k) for i in range(7)])
    rock_vertices=[];rock_faces=[]
    for i,s in enumerate(np.arange(176.63,186.12,.49)):
        for j,(d,radius,h) in enumerate(((-4.84,(.27,.20),.29),(-5.25,(.31,.24),.42))):
            stone(f'wall_stone_{i}_{j}',D.at(s+.24*j,d),radius,h)
        if i in (2,5,10,15):
            stone('boulder_'+str(i),D.at(s,-5.76),(.49,.41),.58)
    for j,s in enumerate(np.arange(188.9,199.4,.50)):
        d=np.interp(s,[188.9,194.1,199.4],[-4.86,-4.65,-4.13])
        stone('parking_stone_'+str(j),D.at(s,d),(.26,.19),.205)
    xyz=np.asarray(rock_vertices)
    D.manifest.add_mesh(D.group,'m11_north_rounded_stones',xyz,rock_faces,xyz[:,:2]*1.5,'m11_north_worn_stone')



def bamboo_and_fence(D):
    # A wooded bank stands on each side of the water; the bamboo arches above
    # the channel. The roots stay off its low, wet centre.
    for j in range(38):
        s=D.rng.uniform(215.4,218.7) if j%2 else D.rng.uniform(223.6,228.4)
        d=D.rng.uniform(-17.2,-6.7)
        if j>=34:
            s=D.rng.uniform(218.3,224.5);d=D.rng.uniform(-22.7,-18.9)
        if 26<=j<34:
            # The residual glimpse of a white gable projects between the two
            # signs and the near clump. Grow these branches from the south bank.
            d=-10.3-(j-26)*1.03
            s=215.72-.323*(-d-10.)-.7+D.rng.uniform(-.55,.55)
        xy=D.at(s,d);p=D.root('bamboo_'+str(j),xy)
        h=D.rng.uniform(5.35,9.4); reach=D.rng.uniform(1.05,3.6)*(1 if s<221 else -1)
        if 26<=j<34:h,reach=6.7,1.4
        tip=p+np.r_[D.unit(s)*reach,h];mid=.55*tip+.45*p
        D.parts.cyl('m11_north_bamboo',p,tip,.039,seg=4)
        for level in (.43,.68,.89):
            pt=p+(tip-p)*level
            a=D.rng.uniform(0,2*np.pi);dx=np.array([np.sin(a),np.cos(a)])*D.rng.uniform(.62,1.5)
            end=pt+np.r_[dx,.46]
            D.parts.quad('m11_north_bamboo',[pt+[0,0,-.019],end+[0,0,-.004],end+[0,0,.004],pt+[0,0,.019]],
                         [[0,0],[1,0],[1,1],[0,1]])
            D.sprigs('m11_north_bamboo_leaf',end,1.76,1.15,3)
    ss=D.layout.samples(226.65,274.,2.);pts=D.layout.at(ss,3.72);z=D.floor(pts)
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        v=[[*a,z[i]+.1],[*b,z[i+1]+.1],[*b,z[i+1]+.86],[*a,z[i]+.86]]
        length=np.linalg.norm(b-a)
        D.parts.quad('m11_north_mesh',v,[[0,0],[length/.50,0],[length/.50,1.52],[0,1.52]])


def roadside_bank(track,layout,manifest,group,floor):
    from .kominoge_t04_placement import Height
    core=layout.ribbon(123.2,133.,-5.05,-4.102).difference(layout.gutter_area.buffer(.001))
    for file in (MAIN,MODEL):
        def edit(flat):
            updates={}
            for key,node in flat.nodes.items():
                if not node.sphere or not circle_hits(node.sphere,core.buffer(.3).bounds):continue
                if key=='1WALL_m06_m03_g_stream_bank':
                    v,f=node.mesh(flat.data);s,_=layout.coordinates(kn5_patch.world_vertices(v)[f].mean(1)[:,:2])
                    updates[key]=kn5_patch.indices_payload(flat,node,f[s>132.6])
                elif key.startswith('1GRASS_'):
                    v,f=node.mesh(flat.data);v,f,r=clip_triangles(v,f,core)
                    if r['removed_triangles'] or r['clipped_triangles']:
                        updates[key]=kn5_patch.indices_payload(flat,node,f,v)
            return updates,list(updates)
        update_file(track/file,edit)
    # From the drain to the intact root band, give the bank a continuous
    # stony toe. Retain all M08 vine roots behind d=-5.05 m.
    def grade(x,y):
        xy=np.c_[x,y];s,d=layout.coordinates(xy)
        frac=np.clip((-d-4.102)/.948,0,1)
        near=floor(layout.at(s,-4.093));far=floor(layout.at(s,-5.055))
        level=near+(far-near)*frac**1.12
        blend=np.clip((s-123.2)/.65,0,1)*np.clip((133.-s)/.55,0,1)
        return floor(xy)*(1-blend)+level*blend
    tri=[]
    # The boundary and its neighbour round to different float32 ENU coordinates
    # in a KN5. Share 0.8 mm of the old end triangles at both cross-sections.
    # The longitudinal gutter and the unaffected root band stay unchanged.
    skin=layout.ribbon(123.1992,133.0008,-5.05,-4.102).difference(layout.gutter_area.buffer(.001))
    for i,(v,f,uv) in enumerate(grid_drape(skin,grade,cell=.30,uv_scale=1.4)):
        manifest.add_mesh(group,f'1GRASS_m11_north_stream_toe_{i}',v,f,uv,'m07_bank_soil')
        tri.append(v[f])
    return Height(np.concatenate(tri))


def apply(track,layout,manifest,group):
    textures(manifest)
    shift=improve_house_lot(track,layout,manifest,group)
    pipe,parking,notice,bushes=lower_parking(track,layout);shift.update(pipe)
    trees=upstream_trees(track,layout)
    edits,info=static_edits(track,layout)
    land,original=ground_layers(track,layout)
    from .kominoge_t04_placement import Height
    new_lot=[]
    for name,mesh in manifest.meshes.items():
        if name.startswith('1GRASS_m11_north_H09_'):
            with np.load(manifest.root/mesh['file']) as data:new_lot.extend(data['verts'][data['faces']])
    replaced=Height(np.asarray(new_lot))
    def previous(xy):
        xy=np.atleast_2d(xy);z=replaced(xy);return np.where(np.isfinite(z),z,original(xy))
    bank=roadside_bank(track,layout,manifest,group,previous)
    local=fit_lane(track,layout,manifest,group,land,previous)
    # Preserve parcel and wall support heights everywhere beyond the replaced lane.
    def floor(xy):
        xy=np.atleast_2d(xy);sample=local(xy)
        bank_z=bank(xy)
        return np.where(np.isfinite(sample),sample,np.where(np.isfinite(bank_z),bank_z,previous(xy)))
    cladding=photographed_verges(track,layout,manifest,group)
    details=Details(layout,floor,manifest,group)
    details.contacts.extend(trees.pop('contacts'))
    details.contacts.extend(bushes)
    details.contacts.extend([dict(id='m11_north_info_post',xyz=[info]),dict(id='m11_north_parking_notice',xyz=[notice])])
    patches=surface_patches(manifest,group,layout,np.concatenate([land,new_lot]))
    signs(details);bridge(details);temple_and_lane(details);bamboo_and_fence(details);details.finish()
    return dict(contacts=details.contacts,placement_shifts=shift,parking_affected_nodes=parking,
                vegetation_removed_from_stream=trees,changed_nodes=edits,verge_finish_faces=cladding,surface_patch_areas=patches,
                sources=['side_12_L','side_12_R','side_13_L','side_14_R','side_15_R','side_16_L','side_16_R',
                         'side_17_L','side_17_R','side_18_R','side_19_R','side_20_L','nio_summer',
                         'nio_stairs_21','nio_stairs_25','bridge_w','bridge_e','m05_15_f','m05_16_f','m05_17_b'])
