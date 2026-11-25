"""Build the Minoge parked bus at the origin. +Y is the front, +X the driver side."""
from math import cos, sin, pi, tau
from pathlib import Path

import bpy
from mathutils import Vector

ART = Path(__file__).resolve().parents[1] / 'assets/landmarks/minoge_bus/artwork'
LENGTH, WIDTH = 8.990, 2.300
AXLES = (-LENGTH/2 + 2.78, LENGTH/2 - 1.81)
RADIUS = .418
ARCH = .483


def material(name, rgb, rough=.62, art=None, metallic=0):
    mat=bpy.data.materials.new('M01_Bus_'+name)
    mat.diffuse_color=(*rgb,1)
    mat.use_nodes=True
    shader=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value=(*rgb,1)
    shader.inputs['Roughness'].default_value=rough
    shader.inputs['Metallic'].default_value=metallic
    if art:
        node=mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image=bpy.data.images.load(str(ART/f'bus_{art}.png'),check_existing=True)
        node.image.pack()
        if art != 'wheel':
            mat.node_tree.links.new(node.outputs['Alpha'],shader.inputs['Alpha'])
        node.extension='EXTEND'
        mat.node_tree.links.new(node.outputs['Color'],shader.inputs['Base Color'])
    return mat


class Shape:
    """Collect faces, materials and metre-aligned UVs before creating one Blender mesh."""
    def __init__(self, mats):
        self.mats=mats
        self.verts=[]
        self.faces=[]
        self.indices=[]
        self.uvs=[]
        self.smooth=[]

    def points(self, coords):
        start=len(self.verts)
        self.verts.extend(coords)
        return list(range(start,len(self.verts)))

    def face(self, ids, mat, uv=None, smooth=False):
        self.faces.append(ids)
        self.indices.append(self.mats.index(mat))
        self.uvs.append(uv or [(0,0)]*len(ids))
        self.smooth.append(smooth)

    def object(self, name, root):
        mesh=bpy.data.meshes.new('Bus_'+name)
        mesh.from_pydata(self.verts,[],self.faces)
        mesh.update()
        ob=bpy.data.objects.new('Bus_'+name,mesh)
        bpy.context.collection.objects.link(ob)
        ob.parent=root
        for m in self.mats:
            mesh.materials.append(m)
        layer=mesh.uv_layers.new(name='UVMap')
        for i,p in enumerate(mesh.polygons):
            p.material_index=self.indices[i]
            p.use_smooth=self.smooth[i]
            for j,uv in zip(p.loop_indices,self.uvs[i]):
                layer.data[j].uv=uv
        return ob


def shell(root,m):
    mats=[m[k] for k in ('right','left','front','rear','roof','under')]
    s=Shape(mats)
    end=LENGTH/2
    path=[(-end,.24),(-end+.07,.235),(-end+.18,.225)]
    for axle in AXLES:
        path.append((axle-ARCH-.006,.225))
        for i in range(17):
            a=pi-i*pi/16
            path.append((axle+cos(a)*ARCH, RADIUS+sin(a)*ARCH))
        path.append((axle+ARCH+.006,.225))
    path.extend([(end-.20,.255),(end-.07,.27),(end,.28)])
    sections=[]
    for y,bottom in path:
        w=1.15
        if abs(y)>end-.07+1.e-6:
            w-=.08
        elif abs(y)>end-.18+1.e-6:
            w-=.025
        # Roof shoulders and lower edges are curved in cross section. The front
        # glazing tilts backwards slightly with height, as in the side photograph.
        cross=[(-w+.025,bottom),(w-.025,bottom),(w,bottom+.028),
               (w,2.53),(w-.025,2.67),(w-.085,2.735),(w-.22,2.763),
               (0,2.775),(-w+.22,2.763),(-w+.085,2.735),(-w+.025,2.67),
               (-w,2.53),(-w,bottom+.028)]
        row=[]
        for x,z in cross:
            front=max(0,(y-(end-.9))/.9)*max(0,z-1.10)*.072
            rear=max(0,(-y-(end-.5))/.5)*max(0,z-1.8)*.025
            row.append((x,y-front+rear,z))
        sections.append(s.points(row))
    n=len(sections[0])
    for first,second in zip(sections,sections[1:]):
        for i in range(n):
            j=(i+1)%n
            ids=[first[i],second[i],second[j],first[j]]
            if i==0:
                mat=m['under']
            elif i<=5:
                mat=m['right']
            elif i in (6,7):
                mat=m['roof']
            else:
                mat=m['left']
            uv=[((s.verts[k][1]+end)/LENGTH if mat==m['right'] else (end-s.verts[k][1])/LENGTH,
                 s.verts[k][2]/3.1) for k in ids]
            s.face(ids,mat,uv)
    for ids,mat,orient in [(sections[0],m['rear'],1),(sections[-1][::-1],m['front'],-1)]:
        s.face(ids,mat,[((orient*s.verts[k][0]+1.15)/WIDTH,s.verts[k][2]/3.1) for k in ids])
    s.object('painted_shell',root)


def tyres(root,m):
    for side in (-1,1):
        for i,y in enumerate(AXLES):
            s=Shape([m['rubber'],m['rim'],m['dark']])
            # Full sidewall has a rounded shoulder. Rear wheels have a recessed centre.
            inset=.034 if i==0 else 0
            steps=24
            radii=[(.86,.23),(.90,.37),(.96,RADIUS),
                   (1.074,RADIUS),(1.12,.396),(1.14,.265),
                   (1.134,.25),(1.12-inset,.225)]
            rings=[]
            for x,r in radii:
                ring=s.points([(side*x, y+r*cos(t*tau/steps),RADIUS+r*sin(t*tau/steps)) for t in range(steps)])
                rings.append(ring)
            for k,(a,b) in enumerate(zip(rings,rings[1:])):
                for j in range(steps):
                    nxt=(j+1)%steps
                    ids=[a[j],a[nxt],b[nxt],b[j]]
                    # (angle tangent x axle) points towards the tread at angle zero.
                    if side<0:
                        ids=ids[::-1]
                    s.face(ids,m['rubber'] if k<8 else m['dark'],smooth=True)
            face=rings[-1] if side>0 else rings[-1][::-1]
            s.face(face,m['rim'],[(.5+(s.verts[k][1]-y)/.45,.5+(s.verts[k][2]-RADIUS)/.45) for k in face])
            s.face(rings[0][::-1] if side>0 else rings[0],m['dark'])
            s.object(f'wheel_{i}_{side}',root)
            # Dark folded lip and inset edges of the wheel housing.
            lip=Shape([m['dark']])
            curves=[]
            for x,r in [(1.151,.509),(1.152,ARCH),(1.107,ARCH)]:
                pts=[(side*x,y-r,.228)]
                pts += [(side*x,y+r*cos(pi-j*pi/16),RADIUS+r*sin(pi-j*pi/16)) for j in range(17)]
                pts.append((side*x,y+r,.228))
                curves.append(lip.points(pts))
            for a,b in zip(curves,curves[1:]):
                for j in range(len(a)-1):
                    ids=[a[j],b[j],b[j+1],a[j+1]]
                    lip.face(ids if side>0 else ids[::-1],m['dark'])
            lip.object(f'arch_{i}_{side}',root)


def extrusion(root,name,cross,lo,hi,mat):
    """Extrude a y/z profile between x=lo and hi."""
    s=Shape([mat])
    a=s.points([(lo,y,z) for y,z in cross])
    b=s.points([(hi,y,z) for y,z in cross])
    s.face(a[::-1],mat)
    s.face(b,mat)
    for i in range(len(a)):
        j=(i+1)%len(a)
        s.face([a[i],a[j],b[j],b[i]],mat)
    return s.object(name,root)


def block(root,name,loc,size,mat):
    x,y,z=loc
    dx,dy,dz=(v/2 for v in size)
    return extrusion(root,name,[(y-dy,z-dz),(y+dy,z-dz),(y+dy,z+dz),(y-dy,z+dz)],
                     x-dx,x+dx,mat)


def tube(root,name,start,end,r,mat):
    delta=Vector(end)-Vector(start)
    center=(Vector(start)+Vector(end))*.5
    bpy.ops.mesh.primitive_cylinder_add(vertices=8,radius=r,depth=delta.length,location=center)
    ob=bpy.context.object
    ob.name='Bus_'+name
    ob.rotation_euler=delta.to_track_quat('Z','Y').to_euler()
    ob.data.materials.append(mat)
    ob.parent=root
    return ob


def equipment(root,m):
    # Four rear placard holder rails and the intermediate sliding holder.
    for i,z in enumerate((.92,1.40)):
        block(root,f'advert_rail_{i}',(0,-4.515,z),(1.08,.038,.031),m['silver'])
    for i,x in enumerate((-.525,-.23,.37,.525)):
        block(root,f'advert_upright_{i}',(x,-4.515,1.16),(.033,.039,.46),m['silver'])
    profile=[(-.73,2.763),(2.55,2.763),(2.54,2.864),(2.41,3.014),
             (2.32,3.045),(-.49,3.045),(-.57,3.02),(-.71,2.88)]
    extrusion(root,'air_conditioner',profile,-.56,.56,m['roof'])
    for i,y in enumerate((-.34,.17,.73,1.30,1.88)):
        for side in (-1,1):
            block(root,f'cooler_joint_{side}_{i}',(side*.561,y,2.907),(.003,.009,.245),m['gasket'])
    for i,y in enumerate((.30,1.50)):
        block(root,f'roof_grille_{i}',(0,y,3.044),(.63,.56,.002),m['gasket'])
        for j in range(10):
            block(root,f'grille_louvre_{i}_{j}',(0,y-.25+.056*j,3.045),(.61,.029,.001),m['roof'])
    for i,y in enumerate((-3.74,3.50)):
        extrusion(root,f'roof_vent_{i}',[(y-.33,2.771),(y+.32,2.771),(y+.27,2.817),
                                         (y+.14,2.84),(y-.12,2.84),(y-.29,2.808)],-.30,.30,m['roof'])
    # Mirror arms have a fold at the upper corner. X outside 1.15 is their real overhang.
    for side in (-1,1):
        y=4.22 if side>0 else 4.35
        a=(side*1.13,y,2.38)
        b=(side*(1.27 if side>0 else 1.42),y+.10,2.41)
        c=(side*(1.34 if side>0 else 1.49),y+.14,2.21)
        tube(root,f'mirror_stay_{side}_1',a,b,.013,m['silver'])
        tube(root,f'mirror_stay_{side}_2',b,c,.014,m['silver'])
        block(root,f'mirror_{side}',(c[0],c[1],2.14),(.112,.081,.205),m['silver'])
        block(root,f'mirror_glass_{side}',(c[0],c[1]-.042,2.14),(.096,.006,.184),m['mirror'])
    block(root,'underfloor',(0,.10,.257),(1.62,6.75,.20),m['under'])


def cabin(root,m):
    upholstery=material('seat_fabric',(.035,.086,.125),.93)
    inside=Shape([upholstery])
    for x in (-.79,.79):
        for i,y in enumerate((-3.49,-2.76,-2.03,-1.30,-.57,.16,.89,1.62,2.35)):
            if x<0 and -1.0<y<.5:
                continue
            raised=.22 if i<4 else 0.
            z=.84+raised
            profile=[(y-.14,z),(y+.24,z),(y+.24,z+.075),(y-.045,z+.095),
                     (y-.11,z+.43),(y-.15,z+.48),(y-.20,z+.465)]
            a=inside.points([(x-.192,yy,zz) for yy,zz in profile])
            b=inside.points([(x+.192,yy,zz) for yy,zz in profile])
            inside.face(a[::-1],upholstery)
            inside.face(b,upholstery)
            for j in range(len(a)):
                k=(j+1)%len(a)
                inside.face([a[j],a[k],b[k],b[j]],upholstery)
    inside.object('passenger_seats',root)
    rail=material('handrail',(.32,.18,.073),.48)
    for i,y in enumerate((-2.8,-1.15,.45,1.9)):
        tube(root,'saloon_rail_'+str(i),(.38,y,.84),(.38,y,2.53),.018,rail)
    block(root,'dash',(.49,4.02,1.22),(1.15,.43,.22),m['dark'])
    tube(root,'steering_column',(.64,3.90,1.11),(.64,3.76,1.39),.042,m['dark'])

def build():
    root=bpy.data.objects.new('kanachu_bus',None)
    bpy.context.collection.objects.link(root)
    root.empty_display_size=.55
    root['label_ja']='神奈川中央交通の中型路線バス・は45'
    root['front_axis']='+Y'
    root['placement']='M02 decides placement; group origin at ground level'
    m={}
    for key,tex in [('right','driver_side'),('left','door_side'),('front','front'),('rear','rear')]:
        m[key]=material(key,(.65,.51,.29),.55,tex)
    m.update(roof=material('paint',(.753,.584,.275),.50),
             rim=material('rim',(.51,.53,.50),.47,'wheel',.2),
             dark=material('black_trim',(.018,.022,.024),.53),
             under=material('underbody',(.027,.029,.031),.87),
             rubber=material('rubber',(.021,.023,.025),.88),
             silver=material('polished_metal',(.51,.54,.56),.39,metallic=.55),
             gasket=material('roof_joints',(.40,.34,.20)),
             mirror=material('mirror',(.21,.32,.36),.25,metallic=.6))
    shell(root,m)
    tyres(root,m)
    equipment(root,m)
    cabin(root,m)
    bpy.context.view_layer.update()
    return root
