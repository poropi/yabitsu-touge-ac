"""蓑毛東側の段畑、進入路の奥の石積み、岩のり面の夏の植生。"""
from collections import defaultdict

import numpy as np
import shapely
from PIL import Image

from . import kn5, kn5_patch, textures
from .house_kit import Parts
from .kominoge_stage import clip_triangles
from .minoge_m10_forest import _materials as forest_materials, _thicket
from .kominoge_t02b_greenery import leaf_cluster
from .kominoge_t04_placement import Height, footprints
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces
from .minoge_m07_banks import _paint_surface


def field_outline(layout):
    # South and north ends of the foreground white fence are located at about
    # S2+16.1/+26.3 by the 05_f/06_b and 06_f/07_b camera pairs respectively.
    # Its soil bed sits between the top of that wall and the rising driveway.
    s = np.linspace(11.35, 26.38, 68)
    near = np.interp(s, [11.35, 16.5, 20.5, 26.38], [-5.16, -5.38, -5.27, -5.34])
    width = np.interp(s, [11.35, 13., 16., 21., 24.6, 26.38], [.08, 1.1, 2.10, 1.94, 1.48, .055])
    a, b = layout.at(s, near), layout.at(s, near-width)
    return shapely.Polygon(np.r_[a, b[::-1]]), (s, near, width)


def field_surface(layout, geometry, original, manifest, group):
    s, near, width = geometry
    front = original(layout.at(s, near))
    back = original(layout.at(s, near-width))
    rows = []
    for t in (0., .38, .83, .90, 1.):
        xy = layout.at(s, near-t*width)
        level = front + .038*t*width
        if t > .83:
            w = (t-.83) / .17
            level = level*(1-w)+back*w
        # Taper the two ends into the original terrain.
        w=np.clip(np.minimum(s-s[0],s[-1]-s)/.50,0,1)
        rows.append(np.c_[xy, level*w+original(xy)*(1-w)])
    strips=[]
    for j, (a,b) in enumerate(zip(rows[:-1], rows[1:], strict=True)):
        xyz=np.concatenate([a,b]); n=len(a); i=np.arange(n-1)
        f=np.vstack([np.c_[i,i+1,i+n],np.c_[i+1,i+n+1,i+n]])
        tri=xyz[f]; flip=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]<0
        f[flip]=f[flip,::-1]
        mat="m07_bank_soil" if j<2 else "m07_bank_masonry"
        manifest.add_mesh(group,f"1GRASS_m10_east_field_{j}",xyz,f,xyz[:,:2]/2.,mat)
        strips.append(xyz[f])
    return Height(np.concatenate(strips))


def south_transition(layout):
    # Join both toes at the bottom of the old access. The M06 terrain and
    # gravel separately rise by 20–50 cm in the middle of this entrance.
    s=np.r_[[-17.36,-17.25], np.linspace(-17.05,-14.7,14), [-14.54,-14.47]]
    outer=np.full(len(s),-4.135)
    inner=np.full(len(s),-7.24)
    return shapely.Polygon(np.r_[layout.at(s,outer),layout.at(s,inner)[::-1]]), (s,outer,inner)


def entrance_surface(layout, geometry, original, manifest, group):
    s,outer,inner=geometry
    a=original(layout.at(s,outer))
    b=original(layout.at(s,inner))
    rows=[]
    for t in np.linspace(0.,1.,14):
        d=outer*(1-t)+inner*t
        xy=layout.at(s,d)
        blend=np.clip(np.minimum(s-s[0],s[-1]-s)/.32,0,1)
        # A gentle grade at the mouth joins the original upper lane.
        level=a+(b-a)*(.7*t+.3*t*t)
        rows.append(np.c_[xy,level*blend+original(xy)*(1-blend)])
    vertices=np.concatenate(rows)
    n=len(s)
    f=[]
    for j in range(len(rows)-1):
        for i in range(n-1):
            k=n*j+i
            f.extend([[k,k+1,k+n+1],[k,k+n+1,k+n]])
    f=np.array(f);tri=vertices[f]
    flip=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]<0
    f[flip]=f[flip,::-1]
    manifest.add_mesh(group,"1ROAD_m10_east_lane_threshold",vertices,f,vertices[:,:2]/3., "m10_east_worn_asphalt")
    return Height(vertices[f])


def existing(track, layout, crop, mouth):
    surfaces, _ = read_surfaces(track, layout)
    regions = list(surfaces.values())
    lanes = {}
    original_walls = {}
    path = track / MODEL
    temp = path.with_suffix(".east.tmp")
    with kn5_patch.open_flat(path) as model:
        edits, removed = {}, {}
        for index in range(3):
            # The coarse M02 hoops duplicate the surveyed M03 pickets at the
            # front and run across the two open mouths. Neither set of hoops
            # is visible from the opposite July 2025 Street View panoramas.
            name = f"1WALL_hk_m02_rail_{index}_m02_rail"
            node = model.nodes[name]
            _, f = node.mesh(model.data)
            edits[name] = kn5_patch.indices_payload(model, node, f[:0])
            removed[name] = len(f)
        field_screens = {}
        for name, node in model.nodes.items():
            if name in ("hk_m04_screen_m04_crown","hk_m04_screen_m04_crown_back"):
                # These M04 six-card clumps stand *in* the July 2025 row of
                # pots; both the 05 side view and the forward view show open
                # pots and netting in their place, not a continuous hedge.
                vertices, faces=node.mesh(model.data)
                clumps=kn5_patch.world_vertices(vertices).reshape(-1,24,3)
                s,d=layout.coordinates(clumps.mean(axis=1)[:,:2])
                drop=(s>11.3)&(s<18.6)&(d< -5.)&(d> -6.15)
                if drop.any():
                    keep=~np.repeat(drop,24)[faces[:,0]]
                    edits[name]=kn5_patch.indices_payload(model,node,faces[keep])
                    field_screens[name]=int((~keep).sum())
            if name.startswith(("1GRASS_m07_", "1GRASS_m08_", "1GRASS_m09_",
                                "1ROAD_m07_", "1ROAD_m08_", "1ROAD_m09_")):
                v, f = node.mesh(model.data)
                regions.append(kn5_patch.world_vertices(v)[f])
            if name in ("1ROAD_m06_east_incline_00", "1ROAD_m06_south_gravel_00",
                        "1GRASS_m06_parcels_00", "1GRASS_m06_parcels_01"):
                v, f = node.mesh(model.data)
                nv, nf, metrics = clip_triangles(v, f, crop.union(mouth))
                if metrics["removed_triangles"] or metrics["clipped_triangles"]:
                    edits[name] = kn5_patch.indices_payload(model, node, nf, nv)
            if name in ("1ROAD_m06_south_gravel_00", "1ROAD_m06_east_incline_00"):
                v, f = node.mesh(model.data)
                lanes[name] = kn5_patch.world_vertices(v)[f].astype(float)
            if name.startswith("1WALL_m06_m03_g_east_"):
                v, f = node.mesh(model.data)
                original_walls[name] = kn5_patch.world_vertices(v)[f].astype(float)
        model.patch(temp, edits)
        kn5_patch.verify_patch(model, temp, edits)
    temp.replace(path)
    return Height(np.concatenate(regions)), surfaces["parcels"], lanes, original_walls, removed, field_screens


def make_textures(manifest):
    forest_materials(manifest)
    # The old M05 gravel apron is a light stone aggregate. The nearer lane
    # is dark, worn asphalt with moss at its cracked edges (side_03_R).
    rng = np.random.default_rng(4281)
    n = 512
    field = textures.periodic_noise(n, 49, rng)
    fine = textures.periodic_noise(n, 7, rng)
    moss = np.clip((field - .62) * 4.5, 0., .9)
    light = 72 + (field - .5) * 28 + (fine - .5) * 29 + rng.normal(0, 4.8, (n, n))
    paving = light[..., None] * [1.02, 1.01, 1.] + moss[..., None] * [-6., 12., -18.]
    image = Image.fromarray(np.uint8(np.clip(paving, 0, 255)))
    name = "m10_east_worn_asphalt"
    (manifest.root / (name + ".dds")).write_bytes(kn5.dds_bytes(image))
    manifest.add_material(name, texture=name + ".dds")
    # Open-weave crop netting, stretched on bowed supports. The double-sided
    # alpha test keeps the vegetables and stone behind the net visible.
    y, x = np.indices((128, 128))
    alpha = np.maximum(np.where(x % 8 < 2, 255, 0), np.where(y % 8 < 2, 230, 0))
    tint = np.clip(1 + (textures.periodic_noise(128, 12, rng) - .5) * .36, .72, 1.2)
    image = Image.fromarray(np.uint8(np.dstack((tint[..., None] * [39, 105, 159], alpha))))
    name = "m10_east_crop_net"
    (manifest.root / (name + ".dds")).write_bytes(kn5.dds_bytes(image, alpha_ref=.3))
    manifest.add_material(name, texture=name + ".dds", alpha=True, alpha_ref=.3, two_sided=True)


def return_wall(layout, floor, manifest, group, key, profile, contacts):
    """Join the outer side of a rising drive to the bank behind it."""
    points = np.array(profile)
    station = np.linspace(points[0, 0], points[-1, 0], int(np.ptp(points[:, 0]) * 3) + 1)
    d, h = [np.interp(station, points[:, 0], col) for col in points[:, 1:].T]
    toe = layout.at(station, d)
    crest = layout.at(station, d - .08 - .24 * h)
    back = layout.at(station, d - .24 * h - 2.85)
    low_z = floor(toe) - .016
    lip_z = np.maximum(low_z + h, floor(crest) + .005)
    rows = [np.c_[toe, low_z], np.c_[crest, lip_z]]
    part = Parts()
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(toe, axis=0), axis=1))]
    for i in range(len(station)-1):
        # Facing west, with the retaining face leaning back to the east.
        verts = np.array([rows[0][i], rows[0][i+1], rows[1][i+1], rows[1][i]])
        uv = [[distance[i], 0.], [distance[i+1], 0.], [distance[i+1], h[i+1]], [distance[i], h[i]]]
        if np.cross(verts[1]-verts[0], verts[2]-verts[0])[2] < 0:
            verts, uv = verts[::-1], uv[::-1]
        part.quad("m04_material_149", verts, np.array(uv) / 3.5)
    for name, v, f, uv, mat, _ in part.items("m10_east_" + key, "m04_material_149"):
        manifest.add_mesh(group, name, v, f, uv, mat)
    rows = []
    for t in (0., .22, .54, 1.):
        xy = crest * (1-t) + back * t
        # Exact edge into the old parcel, with a little soil below its crest.
        z = np.maximum(floor(xy) + .002, lip_z * (1-t) + floor(back) * t)
        rows.append(np.c_[xy, z])
    vertices = np.concatenate(rows)
    n = len(station)
    faces = []
    for strip in range(len(rows)-1):
        for i in range(n-1):
            a = strip*n+i
            faces.extend([[a, a+1, a+n+1], [a, a+n+1, a+n]])
    faces = np.array(faces)
    tri = vertices[faces]
    flip = np.cross(tri[:, 1]-tri[:, 0],tri[:, 2]-tri[:, 0])[:, 2] < 0
    faces[flip] = faces[flip, ::-1]
    manifest.add_mesh(group, "1GRASS_m10_east_backfill_" + key, vertices, faces,
                      vertices[:, :2] / 3, "m07_bank_soil")
    contacts.append(dict(id="m10_east_wall_"+key, xyz=np.c_[toe,low_z].tolist()))
    return vertices[faces], np.c_[station,d,h], float(distance[-1])


class Planting:
    def __init__(self, layout, floor, rng):
        self.layout, self.floor, self.rng = layout, floor, rng
        self.meshes = Parts()
        self.sprays, self.grass, self.contacts = [], [], []
        self.cards, self.stems = defaultdict(list), []

    def shrub(self, s, d, radius, height, *, garden=False):
        xy = self.layout.at(s,d)[0]
        root = self.floor(xy)[0]
        support = _thicket(self.cards,self.stems,xy,root,height,radius,self.rng,self.floor)
        self.contacts.append(dict(id=f"m10_east_shrub_{len(self.contacts):03d}",xyz=support))

    def sedge(self,s,d,h):
        # On the crest the grass droops down the road-facing side. Its root
        # remains above the rock, and individual blade tips break the outline.
        theta=self.rng.uniform(0,np.pi)
        xy=self.layout.at(s,d)[0]
        along=self.layout.at(s+.4,d)[0]-self.layout.at(s-.4,d)[0]
        along/=np.linalg.norm(along)
        outward=self.layout.at(s,d+.6)[0]-xy
        outward/=np.linalg.norm(outward)
        feet=[]
        for j in range(3):
            angle=theta+j*np.pi/3.
            w=self.rng.uniform(.45,.74)*h
            delta=np.r_[np.array([np.cos(angle),np.sin(angle)])*w,0.]
            # The shortest edge follows the soil. A fanning curved strip of
            # thin grass spills over the face toward the road.
            pts=xy+np.array([-1.,1.])[:,None]*delta[:2]*.42
            bottom=np.c_[pts,self.floor(pts)-.009]
            middle=np.r_[xy+.26*h*outward,self.floor(xy)[0]+.74*h]
            top=np.r_[xy+h*(.58*outward+self.rng.uniform(-.14,.14)*along),self.floor(xy)[0]+h]
            self.cards["m10_ref_forest_grass"].append([*bottom,top+delta,top-delta])
            if j==0:
                # Lower wisp in front of the rock face, tucked into this root.
                end=middle+np.r_[outward*.39*h,-.82*h]
                self.cards["m10_ref_forest_grass"].append([*bottom,end+delta,end-delta])
            feet.extend(bottom.tolist())
        self.contacts.append(dict(id=f"m10_east_grass_{len(self.contacts):03d}",xyz=feet))

    def vine(self, top, foot, span, width, *, fraction=1.):
        """Small individual textured leaf bunches follow the actual face."""
        rng = self.rng
        root=top.copy()
        self.contacts.append(dict(id=f"m10_east_ivy_{len(self.contacts):03d}",xyz=[root.tolist()]))
        end = top*(1-fraction) + foot*fraction
        count=max(3,int(abs(top[2]-end[2])/.20)+1)
        for t in np.linspace(.05,1.,count):
            p=(1-t)*top + t*end
            p[:2] += np.array([-span[1],span[0]])*.035 + span*.08*np.sin(t*6)
            spread=width*(1-.56*t)
            w=spread*rng.uniform(.76,1.20)
            # Loose edging, as opposed to an opaque ivy strip. A single
            # front-facing quad is enough for each cluster on the rock face.
            q=np.array([p-np.r_[w*span,.20],p+np.r_[w*span,-.20],
                        p+np.r_[w*span,.20],p-np.r_[w*span,-.20]])
            self.sprays.append((q, None, np.array([[0,0],[1,0],[1,1],[0,1]])))

    def save(self, manifest, group):
        for name,v,f,uv,mat,_ in self.meshes.items("m10_east_border",""):
            manifest.add_mesh(group,name,v,f,uv,mat)
        v=np.concatenate([v for v,_,_ in self.sprays])
        uv=np.concatenate([u for _,_,u in self.sprays])
        manifest.add_mesh(group,"m10_east_leaf_sprays",v,np.arange(len(v)).reshape(-1,4),uv,
                          "m07_bank_leaf",cast_shadows=False)
        for mat,quads in self.cards.items():
            xyz=np.array(quads).reshape(-1,3)
            manifest.add_mesh(group,"m10_east_"+mat,xyz,np.arange(len(xyz)).reshape(-1,4),
                              np.tile([[0,0],[1,0],[1,1],[0,1]],(len(quads),1)),mat,cast_shadows=False)
        tri=np.array(self.stems).reshape(-1,3)
        manifest.add_mesh(group,"m10_east_shrub_stems",tri,np.arange(len(tri)).reshape(-1,3),
                          tri[:,:2],"m04_bark")


def rocky_bank(planting, manifest, group, triangles):
    """Sample each six-vertex M06 section and follow its actual sloping face."""
    layout, rng = planting.layout, planting.rng
    xyz=triangles.reshape(-1,3)
    station, lateral = layout.coordinates(xyz[:,:2])
    cuts=[np.array(a) for a in np.split(np.argsort(station),
          np.flatnonzero(np.diff(np.sort(station))>.075)+1)]
    crest, foot, chain = [], [], []
    for idx in cuts:
        chain.append(station[idx].mean())
        crest.append(lateral[idx[np.argmax(xyz[idx,2])]])
        foot.append(lateral[idx[np.argmin(xyz[idx,2])]])
    zmax=np.array([xyz[idx,2].max() for idx in cuts])
    zmin=np.array([xyz[idx,2].min() for idx in cuts])
    def face(s,t,offset=0.):
        s=np.atleast_1d(s)
        cf=np.interp(s,chain,crest)
        ff=np.interp(s,chain,foot)
        d=cf*(1-t)+ff*t+offset
        z=np.interp(s,chain,zmax)*(1-t)+np.interp(s,chain,zmin)*t
        return np.c_[layout.at(s,d),z]

    # Moss on the bare weathered outcrops below the grass. Two uneven
    # shoulders project from the retained face; gaps still show the ashlar.
    image_noise=textures.periodic_noise(256,29,rng)
    grain=textures.periodic_noise(256,7,rng)
    moss=np.clip((image_noise-.48)*2.5,0,.73)
    light=108+(image_noise-.5)*40+(grain-.5)*59+rng.uniform(-12.,12.,(256,256))
    rgb=light[...,None]*[1.01,1.02,.99]+moss[...,None]*[-50,-27,-63]
    tex="m10_east_weathered_rock"
    (manifest.root/(tex+".dds")).write_bytes(kn5.dds_bytes(Image.fromarray(np.uint8(np.clip(rgb,0,255)))))
    manifest.add_material(tex,texture=tex+".dds")
    for i,(s0,s1) in enumerate(((36.7,40.6),(41.9,45.2),(46.6,48.15))):
        steps=np.linspace(s0,s1,10)
        bulb=np.sin(np.linspace(0,np.pi,10))**.62
        base=face(steps,1,.025)
        base[:,2]=planting.floor(base[:,:2])-.024
        peak=np.clip(1-(.73+rng.uniform(-.09,.09,len(steps)))*bulb,.14,.98)
        rows=[base]
        for h,bulge in ((.18,.21),(.53,.29),(1.,.028)):
            t=1-h*(1-peak)
            offset=.025+bulb*bulge*rng.uniform(.47,1.03,len(steps))
            rows.append(face(steps,t,offset))
        for a,b in zip(rows[:-1],rows[1:],strict=True):
            for k in range(len(a)-1):
                quad=np.array([a[k],b[k],b[k+1],a[k+1]])
                if np.cross(quad[1]-quad[0],quad[2]-quad[0])[2]<0:
                    quad=quad[::-1]
                planting.meshes.quad(tex,quad,np.c_[quad[:,:2]@np.array([-.3,.954]),quad[:,2]]/.86)
        planting.contacts.append(dict(id=f"m10_east_outcrop_{i}",xyz=base.tolist()))

    # Curtains of ivy bend over the top, following the rock rather than
    # running behind its upper edge. Dark leafy banks have variable lengths.
    for i,s in enumerate(np.arange(35.45,50.0,.28)):
        s+=rng.uniform(-.09,.09)
        top=face(s,0,-.04)[0]
        top[2]=planting.floor(top[:2])[0]-.008
        reach=np.clip(.40+.24*np.sin(s*1.16)+.18*np.cos(s*2.6)+rng.uniform(-.10,.16),.20,.86)
        # Individual sprigs have a tapered distal end and a dense base.
        for ds in (0.,.16):
            a=s+ds
            width=rng.uniform(.23,.57)
            ends=face(np.array([a-width,a+width]),.015,.11)
            tips=face(np.array([a+.42*width,a-.42*width]),reach,.11)
            rooted=face(np.array([a-width,a+width]),0,-.05)
            rooted[:,2]=planting.floor(rooted[:,:2])-.009
            planting.cards["m10_ref_forest_sprig"].append([rooted[0],rooted[1],ends[1],ends[0]])
            planting.cards["m10_ref_forest_sprig"].append([ends[0],ends[1],tips[0],tips[1]])
        planting.contacts.append(dict(id=f"m10_east_trailing_ivy_{i:02d}",xyz=[top.tolist()]))

    # The long grass visible from the road crests 0.3–0.8 m above the
    # rim and arches down it. Geometry gives the low side view real depth.
    n=64
    y,x=np.indices((n,n))
    mid=(1-abs(x-(n-1)*.5)/(n/2))
    value=.77+.22*mid+.14*(y/n)
    rgb=value[...,None]*[113.,137.,70.]
    tex="m10_east_live_blade"
    (manifest.root/(tex+".dds")).write_bytes(kn5.dds_bytes(Image.fromarray(np.uint8(rgb))))
    manifest.add_material(tex,texture=tex+".dds",two_sided=True)
    blades=[]; faces=[]; uv=[]
    # 4296 m has one tall tuft directly in front, where side_04_R shows
    # long blades hanging over the ashlar. The road-side edge of east_old
    # there is d=-5.55 to -5.61, measured on its actual M06 triangles.
    northern=np.arange(35.3,50.,.32)
    shed_edge=np.r_[np.arange(-8.15,-5.05,.23),np.arange(-.68,.04,.31)]
    positions=np.r_[northern,shed_edge]
    edges=np.r_[np.interp(northern,chain,crest),np.interp(shed_edge,[-8.2,-5.,.1],[-5.56,-5.59,-5.56])]
    for i,(s,edge_d) in enumerate(zip(positions,edges,strict=True)):
        s+=rng.uniform(-.15,.15)
        lush=.57+.43*(.5+.5*np.sin(s*1.06))*rng.uniform(.72,1.20)
        if s<1.:
            lush*=1.43
        points=[]
        for _ in range(rng.integers(10,15)):
            a=s+rng.uniform(-.29,.29)
            d=edge_d-rng.uniform(.025,.18)
            xy=layout.at(a,d)[0]
            base=np.r_[xy,planting.floor(xy)[0]-.009]
            along=layout.at(a+.35,d)[0]-layout.at(a-.35,d)[0]
            along/=np.linalg.norm(along)
            out=layout.at(a,d+.4)[0]-xy;out/=np.linalg.norm(out)
            sweep=rng.uniform(-.61,.61)*along
            length=lush*rng.uniform(.7,1.37)
            p1=base+length*np.r_[sweep*.24+out*.12,1.13]
            p2=base+length*np.r_[sweep*.58+out*.58,1.02]
            end=base+length*np.r_[sweep+out*rng.uniform(.57,1.02),rng.uniform(-.87,.23)]
            t=np.array([0.,.24,.52,.78,1.])[:,None]; center=(1-t)**3*base+3*t*(1-t)**2*p1+3*(1-t)*t**2*p2+t**3*end
            across=np.r_[along,0]*rng.uniform(.013,.029)
            widths=np.array([.15,.93,1.,.62,.015])[:,None]*across
            start=len(blades)
            for j in range(len(t)):
                blades.extend([center[j]-widths[j],center[j]+widths[j]])
                uv.extend([[0,float(t[j,0])],[1,float(t[j,0])]])
            for j in range(len(t)-1):
                k=start+j*2;faces.append([k,k+1,k+3,k+2])
            points.append(base.tolist())
        planting.contacts.append(dict(id=f"m10_east_drooping_sedge_{i:02}",xyz=points))
    manifest.add_mesh(group,"m10_east_drooping_sedge",blades,faces,uv,tex,cast_shadows=False)


def vegetable_plot(planting, manifest, group):
    layout,floor,rng=planting.layout,planting.floor,planting.rng
    contacts=planting.contacts
    for start,end,d,radius in ((12.95,15.72,-6.08,.29),(15.95,21.25,-6.38,.39),(21.6,24.85,-6.0,.30)):
        # A loosely draped net over a cultivated row, with seine-like sag
        # between each pair of thin hoops. The right photo shows vegetation
        # through the blue mesh and several black and pale pots in front.
        stations=np.linspace(start,end,9)
        bands=[]
        for i,s in enumerate(stations):
            offsets=np.linspace(-1,1,7)
            xy=layout.at(np.full(7,s),d+radius*offsets)
            z=floor(xy)+.014+(.94-.12*(i%2))*np.sqrt(np.maximum(0,1-offsets**2))
            edge=np.c_[xy,z]
            bands.append(edge)
            if i%4==0:
                for a,b in zip(edge[:-1],edge[1:],strict=True):
                    planting.meshes.cyl("m02_metal",a,b,.010,seg=4)
                contacts.append(dict(id=f"m10_east_net_foot_{start}_{i}",xyz=edge[[0,-1]].tolist()))
        for i,(a,b) in enumerate(zip(bands[:-1],bands[1:],strict=True)):
            for k in range(6):
                mat="m02_wiremesh" if start<14. and i<5 else "m10_east_crop_net"
                planting.meshes.quad(mat,[a[k],a[k+1],b[k+1],b[k]],
                                    [[k/2,i],[(k+1)/2,i],[(k+1)/2,i+1],[k/2,i+1]])
        for s in np.linspace(start+.25,end-.25,5):
            planting.shrub(s,d,rng.uniform(.18,.26),rng.uniform(.42,.70),garden=True)
    for i,(s,d) in enumerate([(11.9,-5.28),(12.47,-5.32),(13.16,-5.36),(13.68,-5.41),
                                (14.45,-5.45),(15.54,-5.44),(17.1,-5.53),(18.8,-5.54),
                                (20.35,-5.52),(21.0,-5.5),(22.2,-5.48),(23.1,-5.46)]):
        xy=layout.at(s,d)[0]
        radius=rng.uniform(.17,.215)
        theta=np.arange(9)*2*np.pi/9
        wheel=np.c_[np.cos(theta),np.sin(theta)]
        base=xy+wheel*radius*.72
        feet=np.c_[base,floor(base)-.014]
        height=float(feet[:,2].mean()+rng.uniform(.27,.38))
        lip=np.c_[xy+radius*wheel,np.full(9,height)]
        soil=lip.copy();soil[:,:2]=xy+radius*.86*wheel;soil[:,2]-=.03
        mat=("m02_rust","m07_plaza_picket","m02_metal")[i%3]
        for j in range(9):
            k=(j+1)%9;uv=[[0,0],[.3,0],[.3,.6],[0,.6]]
            planting.meshes.quad(mat,[feet[j],feet[k],lip[k],lip[j]],uv)
            planting.meshes.quad(mat,[lip[j],lip[k],soil[k],soil[j]],uv)
            q=np.array([soil[j],soil[k],[*xy,height-.03]])
            planting.meshes.tri("m07_bank_soil",q,q[:,:2])
        contacts.append(dict(id=f"m10_east_pot_{i:02d}",xyz=feet.tolist()))
        planting.sprays.extend(leaf_cluster(np.r_[xy,height+.14],[.18,.18,.23],rng,5))


def apply(track, layout, manifest, group):
    crop, geometry=field_outline(layout)
    mouth,join=south_transition(layout)
    old_floor, parcels, lanes, walls, removed, field_screens = existing(track,layout,crop,mouth)
    joined_floor=entrance_surface(layout,join,old_floor,manifest,group)
    crop_floor=field_surface(layout,geometry,old_floor,manifest,group)
    def floor(xy):
        transition=joined_floor(xy)
        old=np.where(np.isfinite(transition),transition,old_floor(xy))
        cultivated=crop_floor(xy)
        return np.where(np.isfinite(cultivated),cultivated,old)
    make_textures(manifest)
    contacts=[]
    profiles = {
        "south": [(-30.,-11.2,.025),(-27.,-10.6,.68),(-23.,-9.98,1.28),
                  (-19.,-8.60,1.48),(-16.,-7.34,1.44),(-13.,-6.25,1.18),(-10.3,-5.92,.025)],
        "north": [(16.,-11.6,.025),(18.,-11.2,.55),(22.,-10.5,1.12),
                  (26.,-9.7,1.51),(30.,-8.1,1.55),(33.,-6.28,1.33),(35.,-5.7,.025)],
    }
    backfills, returns, lengths = [], {}, {}
    for key,profile in profiles.items():
        field, row, length=return_wall(layout,floor,manifest,group,key,profile,contacts)
        backfills.append(field);returns[key]=row;lengths[key]=length
    back=Height(np.concatenate(backfills))
    def surface(xy):
        return np.fmax(floor(xy),back(xy))
    south=lanes["1ROAD_m06_south_gravel_00"]
    area=footprints(south).difference(mouth)
    paving_area=mouth.area+_paint_surface(manifest,group,south,area,"1ROAD_m10_east_weathered_lane","m10_east_worn_asphalt")
    # The real south entrance runs out along the west-facing stonework.
    # Its northern corner falls near S2-11.8 in 03_f / 04_b; the old gravel
    # stops at -15.2, leaving triangular turf at the foot of the masonry.
    corners=np.array([[-25.,-9.7],[-18.1,-8.44],[-12.25,-5.94],[-11.82,-4.17],
                      [-15.5,-4.18],[-18.2,-6.20],[-23.4,-8.55]])
    continuation=shapely.Polygon(layout.at(*corners.T)).buffer(0).difference(area)
    wall_plan=shapely.union_all([footprints(tri) for tri in walls.values()])
    continuation=continuation.difference(wall_plan).difference(mouth)
    paving_area+=_paint_surface(manifest,group,parcels,continuation,
                         "1ROAD_m10_east_south_lane_mouth","m10_east_worn_asphalt")
    upper_lane=lanes["1ROAD_m06_east_incline_00"]
    upper_area=footprints(upper_lane).difference(crop)
    _paint_surface(manifest,group,upper_lane,upper_area,"1ROAD_m10_east_upper_lane","m10_east_worn_asphalt")
    rng=np.random.default_rng(4341)
    beds=Planting(layout,surface,rng)
    lane_area=shapely.union_all([footprints(t) for t in lanes.values()])
    # Retain the boarded shed seen behind the black fence at 4311 m.
    # Potted plants occupy the northern side, beside the taller white pickets.
    runs=[(-57.4,-30.4,-6.8,.95,1.9,1.10),(-55.,-31.0,-9.2,1.5,3.3,2.25),
          (-29.,-12.,-11.65,1.55,3.75,1.48),(-14.,-2.9,-6.7,1.3,2.15,1.40),
          (-13.4,-2.0,-8.7,1.35,3.35,1.5),(8.4,15.0,-7.3,.8,1.25,1.65),
          (14.2,34.,-12.8,1.65,3.35,1.64),(34.7,50.,-6.25,1.2,2.15,1.24),
          (33.4,49.4,-8.8,1.55,3.05,1.65)]
    for lo,hi,d,r,h,spacing in runs:
        for s in np.arange(lo,hi,spacing):
            lateral=d+rng.uniform(-.45,.42)
            sx=s+rng.uniform(-.28,.28)
            xy=layout.at(sx,lateral)[0]
            if lane_area.buffer(.27).covers(shapely.Point(xy)):
                continue
            beds.shrub(sx,lateral,r*rng.uniform(.78,1.28),h*rng.uniform(.7,1.26))
    for key, rows in returns.items():
        for s in np.arange(rows[2,0],rows[-3,0],.61):
            d=np.interp(s,rows[:,0],rows[:,1]);h=np.interp(s,rows[:,0],rows[:,2])
            crest_d=d-.08-.24*h
            xy=layout.at(s,crest_d-.12)[0]
            top=np.r_[xy,surface(xy)[0]-.008]
            toe=layout.at(s,d+.08)[0]
            bottom=np.r_[toe,floor(toe)[0]+.07]
            along=layout.at(s+.5,crest_d)[0]-layout.at(s-.5,crest_d)[0]
            beds.vine(top,bottom,along/np.linalg.norm(along),rng.uniform(.36,.69),
                      fraction=rng.uniform(.28,.95))
            beds.grass.append((s,crest_d-.2,rng.uniform(.42,1.18)))
            if s%2<.8:
                beds.shrub(s,crest_d-.72,rng.uniform(.68,1.13),rng.uniform(.80,1.78))
    for key, intervals in {
        "low":[(-54.,-47.6,.18)],"high":[(-46.9,-29.9,.29)],
        "old":[(-13.8,-2.3,.60),(8.7,14.5,.41)],
        "lip":[(35.12,50.,1.)]
    }.items():
        # Sample the finished M06 wall itself, retaining the exact toe and
        # batter. Group same-station ends by nearest slice of triangles.
        xyz=np.unique(walls["1WALL_m06_m03_g_east_"+key].reshape(-1,3),axis=0)
        ss,dd=layout.coordinates(xyz[:,:2])
        for lo,hi,cover in intervals:
            for s in np.arange(lo,hi,.45 if key=="lip" else .70):
                idx=np.argsort(abs(ss-s))[:8]
                d=dd[idx].min()
                face_width=max(.18,np.ptp(dd[idx]))
                top_xy=layout.at(s,d-.12)[0]
                foot_xy=layout.at(s,d+face_width+.025)[0]
                top=np.r_[top_xy,surface(top_xy)[0]-.009]
                bottom=np.r_[foot_xy,floor(foot_xy)[0]+.04]
                along=layout.at(s+.5,d)[0]-layout.at(s-.5,d)[0]
                beds.vine(top,bottom,along/np.linalg.norm(along),rng.uniform(.45,.86),
                          fraction=cover*rng.uniform(.5,1.))
                beds.grass.append((s+rng.uniform(-.22,.22),d-.22,rng.uniform(.50,1.45)))
                if key=="lip" and s>36. and np.sin(s*1.03)+np.sin(s*.46)>.27:
                    # Toe vegetation beside the bare rock in 07_f / 08_b.
                    ground_point=layout.at(s,d+face_width+.08)[0]
                    if not layout.gutter_area.covers(shapely.Point(ground_point)):
                        beds.shrub(s,d+face_width+.08,rng.uniform(.31,.55),rng.uniform(.45,.92))
    # 04_R looks into the high broadleaf foliage and grass on the south
    # corner of H29. 05_R, looking back across the black bars, still sees
    # its boarded front to the right. Retain the trunks and the building.
    for s,d,h,r in ((-3.1,-7.65,4.65,1.72),(-1.65,-6.47,5.05,1.67),
                    (-.52,-6.02,4.24,1.45),(.52,-5.86,4.72,1.58),
                    (1.78,-5.68,4.18,1.32),(2.77,-5.59,4.54,1.36)):
        beds.shrub(s,d,r,h)
    for s,d in ((-1.26,-5.98),(-.57,-5.93),(.12,-5.84),(.83,-5.77),
                (1.52,-5.66),(2.30,-5.66),(2.99,-5.62)):
        beds.shrub(s,d,rng.uniform(.75,.94),rng.uniform(1.26,1.86))
    # The leafy tree at the north end of the shed hides the distant wall
    # in the gap between the trunks (05_R). Leave the black fence along
    # the south side of this tree and the cultivated row to its north.
    for s,d,h,r in ((8.68,-8.08,4.85,1.68),(9.40,-6.72,4.72,1.39),
                    (10.4,-7.15,5.35,1.78),(11.45,-7.01,4.91,1.36),
                    (12.33,-8.26,4.28,1.37)):
        beds.shrub(s,d,r,h)
    # Fill cultivated soil down to the pots with a ragged crop edge. Remain
    # behind the M03 fence. Soil and nets end at the triangulated fence end.
    for s in np.arange(12.3,25.85,.46):
        d=np.interp(s,geometry[0],geometry[1])
        width=np.interp(s,geometry[0],geometry[2])
        if s<15.8:
            beds.shrub(s,d-width*rng.uniform(.70,.84),rng.uniform(.20,.37),rng.uniform(.25,.66),garden=True)
        else:
            beds.shrub(s,d-width*rng.uniform(.4,.7),rng.uniform(.28,.58),rng.uniform(.52,1.12),garden=True)
    rocky_bank(beds,manifest,group,walls["1WALL_m06_m03_g_east_lip"])
    for s,d,h in beds.grass:
        if not 11.25 < s < 15.9:
            beds.sedge(s,d,h)
    vegetable_plot(beds,manifest,group)
    beds.save(manifest,group)
    return dict(contacts=contacts+beds.contacts,removed_redundant_handrail_triangles=removed,
                preserved_pickets=["m03_g_east_white_a","m03_g_east_white_b"],
                paved_lane_m2=paving_area,return_wall_lengths_m=lengths,estimated_dimensions=True,
                removed_field_screen_triangles=field_screens,garden_pots=12,netted_rows=3,field_area_m2=crop.area,smooth_south_entrance_m2=mouth.area,shrub_count=sum("shrub" in r["id"] for r in beds.contacts),
                ivy_count=sum("ivy" in r["id"] for r in beds.contacts),
                grass_clumps=sum("east_grass_" in r["id"] or "drooping_sedge" in r["id"] for r in beds.contacts),
                photo_ids=[f"side_{i:02d}_R" for i in range(1,8)],
                directional_photo_ids=[f"m05_{i:02d}_{k}" for i in range(9) for k in ("f","b")])
