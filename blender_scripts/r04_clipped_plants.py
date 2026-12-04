"""S1 刈り込み見本。 .venv/bin/python blender_scripts/r04_clipped_plants.py [slug ...]
--views で形状の検査・書き出し後に比較写真も更新する。配置データは読まない。
"""
import argparse
from collections import defaultdict
import json
from math import cos, floor, pi, sin, sqrt, tau
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / 'assets/landmarks/s1_roadside_kit'
WORK = ROOT / 'export/s1_roadside/work/r04'
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT / 'assets/landmarks/s1_ground_kit'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT.parent))

SPECS = {
    'trained_pine_0800': (71, '段刈りの大株と根元の低木', 800, 'R071の高さ目安3.2 mと指定幅3.5〜4 m。写真右の大きい株。'),
    'trained_pine_1500': (117, '枝の見える仕立松', 1500, 'R117の高さ目安3.2 m。住宅側の曲がる幹と横枝、枝越しに見える空と壁を参照。'),
    'trained_pine_2000': (153, '石塀内の段を仕立てた大株', 2000, 'R153の高さ目安1.5 m、指定幅2.8 m。裾の背面は写真で隠れる。'),
    'hedge_green_v2': (31, '緑の刈り込み生け垣', 300, 'R031の石積み上の植栽面から約1.3 m。長さ10 mの継ぎ足し単位。'),
    'hedge_red_v2': (217, '赤い新芽を含む生け垣', 3000, 'R217の高さ目安2 m。赤い新芽は主に肩と天端、道路側に小さな根元の隙間。'),
    'round_shrub_v2': (61, '芝生の丸い刈り込み低木', 2000, '800・2000 mのゲーム画面の芝生の小株。G02cの丸低木を置き換えるための代表寸法。'),
}
SUN = (-.45, -.55, .72)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def make_material(slug, folder, properties):
    """Linear albedo * (ambient + diffuse * clamped N.L), with binary alpha."""
    import bpy
    from mathutils import Vector
    mat = bpy.data.materials.new('R04_' + slug)
    mat.use_nodes = True
    mat.use_backface_culling = True
    mat['ac_spec'] = json.dumps(dict(shader='ksTree', alpha_test=True, two_sided=False,
                                    properties=properties, textures={'txDiffuse': f'r04_{slug}_atlas.dds'}))
    tree = mat.node_tree
    tree.nodes.clear()
    def node(kind, name):
        result = tree.nodes.new(kind)
        result.label = name
        return result
    link = tree.links.new
    image = node('ShaderNodeTexImage', '自作アトラス / sRGB')
    image.image = bpy.data.images.load(str(folder / f'r04_{slug}_atlas.png'))
    image.image.pack()
    image.image.filepath = '//' + image.image.name
    geo = node('ShaderNodeNewGeometry', 'ワールド法線')
    dot = node('ShaderNodeVectorMath', 'max(0, N・L)')
    dot.operation = 'DOT_PRODUCT'
    dot.inputs[1].default_value = Vector(SUN).normalized()
    link(geo.outputs['Normal'], dot.inputs[0])
    clamp = node('ShaderNodeMath', '日照')
    clamp.operation = 'MAXIMUM'
    clamp.inputs[1].default_value = 0
    link(dot.outputs['Value'], clamp.inputs[0])
    illumination = node('ShaderNodeMath', 'ksDiffuse × 日照 + ksAmbient')
    illumination.operation = 'MULTIPLY_ADD'
    illumination.inputs[1].default_value = properties['ksDiffuse']
    illumination.inputs[2].default_value = properties['ksAmbient']
    link(clamp.outputs[0], illumination.inputs[0])
    emit = node('ShaderNodeEmission', '線形の反射色')
    link(image.outputs['Color'], emit.inputs[0])
    link(illumination.outputs[0], emit.inputs[1])
    clip = node('ShaderNodeMath', 'ksAlphaRef')
    clip.operation = 'GREATER_THAN'
    clip.inputs[1].default_value = properties['ksAlphaRef']
    link(image.outputs['Alpha'], clip.inputs[0])
    front = node('ShaderNodeMath', '表面のみ')
    front.operation = 'LESS_THAN'
    link(geo.outputs['Backfacing'], front.inputs[0])
    link(clip.outputs[0], front.inputs[1])
    mix = node('ShaderNodeMixShader', 'アルファテスト')
    link(front.outputs[0], mix.inputs[0])
    link(node('ShaderNodeBsdfTransparent', '透過').outputs[0], mix.inputs[1])
    link(emit.outputs[0], mix.inputs[2])
    link(mix.outputs[0], node('ShaderNodeOutputMaterial', '出力').inputs[0])
    return mat


class Shape:
    def __init__(self, name, vertices, faces):
        from mathutils.bvhtree import BVHTree
        self.name, self.v, self.f = name, vertices, faces
        self.bvh = BVHTree.FromPolygons(vertices, faces)
        self.lo = np.min(vertices, axis=0)
        self.hi = np.max(vertices, axis=0)
        self.normals = [V((0, 0, 0)) for _ in vertices]
        self.triangles = []
        for face in faces:
            for j in range(1, len(face)-1):
                a, b, c = face[0], face[j], face[j+1]
                normal = (vertices[b]-vertices[a]).cross(vertices[c]-vertices[a])
                self.triangles.append((a, b, c, normal.length / 2))
                for i in (a, b, c):
                    self.normals[i] += normal
        self.normals = [n.normalized() for n in self.normals]

    def contains(self, pt):
        if any(pt[i] < self.lo[i] or pt[i] > self.hi[i] for i in range(3)):
            return False
        near, normal, _, _ = self.bvh.find_nearest(pt)
        return (pt-near).dot(normal) < -.025


def loft(name, rings):
    """Closed, outward wound rings, starting at the bottom or the left end."""
    n = len(rings[0])
    vertices = [point for ring in rings for point in ring]
    faces = []
    for k in range(len(rings)-1):
        for i in range(n):
            j = (i+1) % n
            faces.append((k*n+i, k*n+j, (k+1)*n+j, (k+1)*n+i))
    for k in [0, len(rings)-1]:
        center = len(vertices)
        vertices.append(sum(rings[k], V((0, 0, 0))) / n)
        for i in range(n):
            face = (k*n+i, k*n+(i+1)%n, center)
            faces.append(face[::-1] if k == 0 else face)
    return Shape(name, vertices, faces)


def crown(name, center, radii, profile, seed, lean=(0, 0), slope=(0, 0), sides=16):
    """A cut crown with displaced rings, a domed top and a shallow underside."""
    x,y,z = center
    rx,ry = radii
    rings = []
    for rr,dz in profile:
        h = (dz-profile[0][1])/(profile[-1][1]-profile[0][1])
        ring = []
        for i in range(sides):
            a = tau*i/sides + .041*sin(h*5+seed)
            ripple = 1 + .048*sin(3*a+seed+.9*h) + .036*sin(5*a-2*h+seed) + .025*cos(2*a+3*h-seed)
            dx,dy = rx*rr*ripple*cos(a), ry*rr*ripple*sin(a)
            warp = rr*(.033*sin(3*a+seed+2*h)+.028*sin(a+4*h))
            ring.append(V((x+dx+h*lean[0], y+dy+h*lean[1], z+dz+dx*slope[0]+dy*slope[1]+warp)))
        rings.append(ring)
    return loft(name, rings)


def pad(name, center, radii, under, height, seed, **kwargs):
    profile = [(.24,-under),(.76,-under*.86),(1,0),(.91,height*.43),
               (.68,height*.76),(.36,height*.94),(.11,height)]
    return crown(name, center, radii, profile, seed, **kwargs)


def trunk(name, points, sides=9):
    if name == 'Trunk':
        # Round the turns of the old trunk while retaining the branch junctions.
        rounded = []
        for k in range(len(points)-1):
            a,b,c,d = (np.array(points[i]) for i in (max(0,k-1),k,k+1,min(k+2,len(points)-1)))
            rounded.extend((points[k], ((9*b+9*c-a-d)/16).tolist()))
        points = [*rounded, points[-1]]
    rings = []
    for k,(x,y,z,r) in enumerate(points):
        before = V(points[max(0,k-1)][:3])
        after = V(points[min(len(points)-1,k+1)][:3])
        axis = (after-before).normalized()
        u = axis.cross(V((0,1,0))).normalized()
        v = axis.cross(u).normalized()
        rings.append([V((x,y,z)) + r*(u*cos(tau*i/sides)+v*sin(tau*i/sides)) *
                      (1+.11*cos(3*tau*i/sides+.4*k)) for i in range(sides)])
    return loft(name, rings)


def hedgerow(red):
    """One continuous clipped surface, with the same section at both module ends."""
    h, w = (1.84, .83) if red else (1.22, .69)
    # Section in the y/z plane, in positive winding about the road axis X.
    outline = [(-.86,-.13),(.86,-.13),(.98,.11),(1,.63),(.96,.85),(.81,.975),
               (.44,1.0),(-.45,1.0),(-.80,.975),(-.96,.87),(-1,.52),(-.97,.13)]
    rings = []
    for j in range(32):
        x = 10*j/31
        k = tau*x/10
        bulge = .066*sin(k+.6)+.035*sin(3*k+1.3)+.018*cos(7*k-.4)
        center = .038*sin(2*k-.5)+.027*cos(5*k)
        ring = []
        for yy,zz in outline:
            y = center + yy*(w+bulge+.034*sin(4*k+zz*4+yy))
            z = zz*h if zz >= 0 else zz
            z += max(zz,0)*(.025*sin(2*k+.8)+.014*sin(5*k+yy))
            # A small recess along the foot of the R217 road face, showing two trunks.
            if red and yy < -.7 and zz < .2:
                pocket = max(0, 1-abs(x-2.8)/.76)
                y += .46*pocket
                z += .30*pocket
            ring.append(V((x,y,z)))
        rings.append(ring)
    return loft('Hedge', rings)


def design(slug):
    shapes, wood = [], []
    if slug.endswith('0800'):
        # One connected crown: the cut recesses pass through its flank, not the entire tree.
        profile = [(.62,.38),(.86,.67),(1,.86),(.96,1.07),(.78,1.22),(.91,1.29),
                   (.94,1.40),(.85,1.62),(.70,1.71),(.84,1.82),(.82,1.96),(.66,2.10),
                   (.59,2.18),(.76,2.25),(.74,2.44),(.59,2.76),(.40,2.97),(.20,3.08),(.07,3.11)]
        shapes.append(crown('Tiered', (0,.03,0), (1.73,1.27), profile, 2, (.18,.11), (.028,-.025), 22))
        for i,(x,y,rx,ry,h) in enumerate([(-1.00,-.42,.82,.71,.73),(.33,-.67,1.00,.64,.58),
                                             (1.00,.17,.67,.85,.72),(-.23,.54,1.04,.73,.76)]):
            shapes.append(pad('Base', (x,y,.22), (rx,ry), .32,h, 8+i, sides=12))
    elif slug.endswith('1500'):
        stem = [(-.23,.07,-.09,.215),(-.18,.06,.31,.172),(.05,.13,.67,.150),(.19,.12,1.03,.137),
                (.07,.08,1.32,.12),(-.13,.13,1.67,.10),(-.06,.22,1.96,.086),
                (.18,.15,2.24,.072),(.31,.12,2.63,.051),(.18,.08,2.95,.024)]
        wood.append(trunk('Trunk', stem, 12))
        # Heights, footprints, forward reach and tilt are independent for each terminal.
        tips = [
            (2,(-.78,-.18,.79),(-1.32,-.31,.97),(.69,.48),.11,.23,-.07),
            (3,(.76,-.25,1.23),(1.05,-.57,1.51),(.83,.54),.12,.30,.055),
            (4,(-.40,.52,1.36),(-.89,.86,1.61),(.71,.49),.10,.25,-.09),
            (5,(-.67,-.10,1.78),(-1.04,-.20,2.02),(.74,.53),.11,.23,.09),
            (6,(.45,-.30,2.02),(.76,-.61,2.27),(.66,.52),.105,.28,-.045),
            (7,(.72,.49,2.34),(1.01,.53,2.60),(.53,.44),.085,.22,.08),
            (8,(.16,.07,2.78),(.09,.03,2.90),(.75,.58),.115,.27,.012),
        ]
        for i,(k,elbow,tip,radii,under,h,tilt) in enumerate(tips):
            base = stem[k]
            ex,ey,ez = elbow
            tx,ty,tz = tip
            wood.append(trunk('Limb', [(*base[:3],base[3]*.64), (ex,ey,ez,.068),
                                       (tx-.08,ty+.04,tz-.13,.048),(tx,ty,tz+.07,.029)], 7))
            for j,sign in enumerate((-1,1)):
                wood.append(trunk('Fork', [(ex,ey,ez,.046), (tx+sign*.15,ty+.08, tz-.12,.034),
                                           (tx+sign*radii[0]*.58,ty+(.12 if j else -.16),tz+.05,.015)], 6))
            shapes.append(pad('Pad',tip,radii,under,h,i+.9, lean=(.08*sin(i),-.05), slope=(tilt,.04)))
    elif slug.endswith('2000'):
        shapes.append(pad('Body', (.08,.28,.64), (1.08,.73), .73,.91,2, lean=(.11,.04),sides=18))
        lobes = [(-.39,-.57,.37,.60,.47,.21),(.55,-.38,.58,.67,.44,.19),
                 (-.70,-.43,.79,.55,.41,.21),(.21,-.61,.96,.53,.42,.19),
                 (.76,-.22,1.15,.48,.40,.18),(-.46,-.45,1.17,.44,.37,.18),(-.04,-.16,1.41,.87,.60,.28)]
        for i,(x,y,z,rx,ry,h) in enumerate(lobes):
            shapes.append(pad('Rise',(x,y,z),(rx,ry),.12,h,i+.3,slope=(.045*(-1)**i,-.03),sides=12))
    elif slug.startswith('hedge'):
        red = slug == 'hedge_red_v2'
        shapes.append(hedgerow(red))
        if red:
            for x in (2.62,2.99):
                wood.append(trunk('Stem', [(x,-.56,-.12,.046),(x+.04,-.50,.24,.039),
                                           (x-.03,-.48,.51,.023)],6))
    else:
        shapes.append(crown('Shrub',(0,0,0),(.70,.50),[(.73,-.10),(.94,.14),(1,.28),
                            (.90,.44),(.68,.55),(.34,.61),(.09,.625)],5,(-.08,.04),(.028,.03)))
    return shapes,wood


def mesh_object(name, points, faces, uvs, normals, mat, collection):
    import bpy
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    layer = mesh.uv_layers.new(name='atlas')
    layer.data.foreach_set('uv', np.array(uvs, dtype='f').reshape(-1))
    mesh.polygons.foreach_set('use_smooth', np.ones(len(faces), dtype=bool))
    mesh.normals_split_custom_set_from_vertices(normals)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    mesh.materials.append(mat)
    return obj


def structure(shape, mat, collection, is_wood, is_hedge):
    # The reduced shell sits behind the leaves, except the buried foot and module ends.
    points = []
    for i,(p,n) in enumerate(zip(shape.v, shape.normals)):
        depth = min(.055, (shape.hi[2]-shape.lo[2])*.09)
        if shape.name == 'Shrub':
            depth = .029
        q = p.copy() if is_wood else p - n*depth
        if shape.name == 'Hedge' and (p.x < .001 or p.x > 9.999):
            # The perimeter is an identical section at 0 and 10 m. Only the
            # cap center recedes, leaving space for the end-facing leaves.
            end_center = shape.v[-2] if p.x < .001 else shape.v[-1]
            q = end_center + (p-end_center)*.94
            if i >= len(shape.v)-2:
                q.x += .13 if p.x < .001 else -.13
        if p.z < -.09:
            q.z = max(-.10, p.z) if is_hedge else p.z
        points.append(q)
    uvs = []
    for face in shape.f:
        # Bark follows the branch rather than a projected horizontal plane.
        tex = [(.52,.025),(.97,.025),(.97,.475),(.52,.475)] if is_wood else [
            (.015,.02),(.48,.045),(.48,.48),(.025,.445)]
        uvs.extend(tex[:len(face)])
    prefix = 'Wood_' if is_wood else 'Core_'
    mesh_object(prefix+shape.name, points, shape.f, uvs, shape.normals, mat, collection)


def leaf_cards(slug, shapes, count, rng, mat, collection):
    # Stratification by triangle area avoids concentrating cards at poles or ridges.
    # Reject the portions of one crown actually buried in another before spending its budget.
    is_hedge = slug.startswith('hedge')
    red = slug == 'hedge_red_v2'
    candidates = []
    for shape in shapes:
        for a,b,c,area in shape.triangles:
            center = (shape.v[a]+shape.v[b]+shape.v[c])/3
            if center.z < -.085 or any(other.contains(center) for other in shapes if other is not shape):
                continue
            # End faces keep their own foliage so a standalone 10 m sample has a finished end.
            candidates.append((shape,a,b,c,area))
    total = sum(t[-1] for t in candidates)
    batches = defaultdict(lambda: ([],[],[],[]))
    # Oversample before filtering individual buried buds and shuffling to an exact budget.
    samples = []
    offset = rng.random()
    cumulative = 0.
    for shape,a,b,c,area in candidates:
        quota = count * 1.35 * area/total
        n = floor(cumulative+quota+offset) - floor(cumulative+offset)
        cumulative += quota
        phase = rng.random()
        strata = list(range(n))
        rng.shuffle(strata)
        for j in strata:
            t = sqrt((j+rng.random())/n)
            s = (j*.61803398875+phase+rng.uniform(-.11,.11))%1
            weights = (1-t, t*(1-s), t*s)
            p = sum((shape.v[i]*w for i,w in zip((a,b,c),weights)), V((0,0,0)))
            if any(other.contains(p) for other in shapes if other is not shape):
                continue
            normal = sum((shape.normals[i]*w for i,w in zip((a,b,c),weights)), V((0,0,0))).normalized()
            samples.append((shape,p,normal))
    rng.shuffle(samples)
    if len(samples) < count:
        raise ValueError(f'{slug}: exposed surface produced only {len(samples)} samples')
    seam_count = 76 if is_hedge else 0
    for shape,p,n in samples[:count-2*seam_count]:
        up = V((0,0,1))
        guide = (up - n*up.dot(n))
        if guide.length < .2:
            guide = V((0,1,0))-n*n.y
        guide.normalize()
        right = guide.cross(n).normalized()
        # Alternate tangent-aligned outer sprays and tips that break the clipped outline.
        angle = rng.uniform(-pi,pi) if n.z > .68 else rng.uniform(-1.45,1.45)
        turn = guide*cos(angle)+right*sin(angle)
        width_axis = turn.cross(n).normalized()
        tilt = rng.uniform(-.22,.78) if rng.random() > .16 else rng.uniform(.77,1.16)
        direction = turn*cos(tilt)+n*sin(tilt)
        if is_hedge:
            length, width = rng.uniform(.235,.300),rng.uniform(.22,.30)
        elif slug.endswith('2000'):
            # Leave room to fit the footprint to 2.80 m after scattering.
            length, width = rng.uniform(.17,.28),rng.uniform(.155,.28)
        elif slug == 'round_shrub_v2':
            length, width = rng.uniform(.125,.177),rng.uniform(.12,.168)
        else:
            length, width = rng.uniform(.17,.295),rng.uniform(.155,.29)
        # Small tangent cards sit in the crown; the tilted tips alone cross its outline.
        recess = rng.uniform(.018,.035) if shape.name == 'Shrub' else rng.uniform(.01,.027)
        center = p - n*recess
        # The plane is always an outward winding. Foliage normals follow the parent branch mass.
        corners = [center+width_axis*(x*width)+direction*(y*length) for x,y in
                   [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
        if is_hedge:
            # Keep the whole card within the module while preserving its area, incl. its end faces.
            shift = max(0,-min(q.x for q in corners))-max(0,max(q.x for q in corners)-10)
            raise_z = max(0, -.10-min(q.z for q in corners))
            for q in corners:
                q.x += shift
                q.z += raise_z
        tile = rng.randrange(4)
        if slug.endswith('0800'):
            tile = 3 if shape.name == 'Base' else rng.randrange(2)
        if slug.endswith(('0800','2000')) and shape.name != 'Base':
            # A shaded sprig on the underside of the shear cuts makes the
            # recess legible even with the same game ambient/diffuse values.
            if n.z < .06 or (shape.name == 'Body' and p.y < .18):
                tile = 2
            elif tile == 2:
                tile = 1
        if red:
            # Copper shoots are in irregular patches across the upper third of the hedge.
            upper = max(0,min(1,(p.z/1.84-.38)/.62))
            patch = .009 + upper**1.35*(.48 + .23*sin(1.7*p.x+.6*p.y) + .12*sin(3.9*p.x))
            tile = rng.choice((2,3)) if rng.random()<patch else rng.choice((0,1))
        name = 'Leaves_Base' if shape.name == 'Base' else 'Leaves_Crown'
        verts,faces,uvs,normals = batches[name]
        start = len(verts)
        verts.extend(corners)
        faces.append(tuple(range(start,start+4)))
        u0,u1 = tile/4,(tile+1)/4
        uvs.extend(((u0,.5),(u1,.5),(u1,1),(u0,1)))
        leaf_normal = (n + turn*rng.uniform(-.24,.24) + up*.16).normalized()
        normals.extend([leaf_normal]*4)
    if seam_count:
        # Pair the two halves of each spray across the pitch: adjacent modules
        # share its UV and orientation even while the mesh stays within [0,10].
        vertices,faces,uvs,normals = batches['Leaves_Crown']
        end_ring = [v for v in shapes[0].v[:-2] if v.x == 0]
        segments = []
        distances = []
        for a,b in zip(end_ring, end_ring[1:]+end_ring[:1]):
            if max(a.z,b.z) <= -.099:
                continue
            segments.append((a,b))
            distances.append((distances[-1] if distances else 0)+(b-a).length)
        along = V((1,0,0))
        for j in range(seam_count):
            s = (j+rng.uniform(.12,.88))*distances[-1]/seam_count
            k = int(np.searchsorted(distances,s))
            a,b = segments[k]
            n = (b-a).cross(along).normalized()
            p = a.lerp(b,(s-(distances[k-1] if k else 0))/(b-a).length)
            p += n*rng.uniform(-.008,.023)
            direction = (n.cross(along)+n*rng.uniform(-.25,.36)).normalized()
            half_width,half_length = rng.uniform(.12,.148),rng.uniform(.11,.145)
            p.z = max(p.z,-.10+abs(direction.z)*half_length)
            tile = rng.randrange(4)
            if red:
                tile = rng.choice((2,3)) if p.z>1.35 and rng.random()<.38 else rng.randrange(2)
            for x0,x1,u0,u1 in [(0,half_width,.5,1),(10-half_width,10,0,.5)]:
                first = len(vertices)
                for x,y in ((x0,-1),(x1,-1),(x1,1),(x0,1)):
                    vertices.append(p+along*x+direction*y*half_length)
                faces.append(tuple(range(first,first+4)))
                uvs.extend((((tile+u0)/4,.5),((tile+u1)/4,.5),((tile+u1)/4,1),((tile+u0)/4,1)))
                normals.extend([n]*4)
    for name,(v,f,uv,n) in batches.items():
        mesh_object(name,v,f,uv,n,mat,collection)
    return {name:len(f) for name,(_,f,_,_) in batches.items()}


def build_one(slug, properties):
    import bpy
    global V
    from mathutils import Vector as V
    folder = KIT / slug
    seed,label,station,evidence = SPECS[slug]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.view_settings.view_transform = 'Standard'
    collection = bpy.data.collections.new('GAME')
    scene.collection.children.link(collection)
    mat = make_material(slug, folder, properties)
    shapes, wood = design(slug)
    for s in shapes:
        structure(s,mat,collection,False,slug.startswith('hedge'))
    for s in wood:
        structure(s,mat,collection,True,False)
    # Budget is measured again on the emitted game triangles.
    count = {'trained_pine_0800':1880,'trained_pine_1500':1500,'trained_pine_2000':1650,
             'hedge_green_v2':2010,'hedge_red_v2':2010,'round_shrub_v2':650}[slug]
    cards = leaf_cards(slug,shapes,count,random.Random(seed),mat,collection)
    bpy.context.view_layer.update()
    vertices = np.array([v.co[:] for obj in collection.objects for v in obj.data.vertices])
    if slug.endswith('2000'):
        from mathutils import Matrix
        width_factor = 2.8 / np.ptp(vertices[:,0])
        scale = Matrix.Diagonal((width_factor,1,1,1))
        for obj in collection.objects:
            obj.data.transform(scale)
        vertices[:,0] *= width_factor
    lo,hi = vertices.min(0),vertices.max(0)
    limit = 5000 if slug.startswith('hedge') else 6000
    ntris = sum(len(f.vertices)-2 for obj in collection.objects for f in obj.data.polygons)
    if ntris > limit:
        raise ValueError(f'{slug}: {ntris} > {limit}')
    bounds = [lo.tolist(),hi.tolist()]
    scene['r04_sun_toward_world'] = list(SUN)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/(slug+'.blend')),compress=True)
    write_json(folder/'asset.json',dict(slug=slug,label=label,source=slug+'.blend',units='m',up='+Z',front='-Y',
               origin='地表・10m部材の始端' if slug.startswith('hedge') else '地表・株元',
               length_axis='+X',length=10 if slug.startswith('hedge') else 0,license='CC0-1.0',
               generator='blender_scripts/r04_clipped_plants.py',atlas_generator='blender_scripts/r04_clipped_atlas.py',
               ref=f'.playwright-mcp/s1sv/sv_{station:04}.png',details=evidence,
               limits='単写真からの推定形状。奥行き、背面、枝ぶりは実測していない。',
               game_shader='ksTree',properties=properties,texture=f'r04_{slug}_atlas.png',
               dds=f'r04_{slug}_atlas.dds',card_counts=cards,triangles=ntris,bounds_m=bounds,
               dimensions_m=(hi-lo).tolist(),course_placement=False))


def pack(slug, temp):
    import export_samples
    folder = KIT/slug
    asset = json.loads((folder/'asset.json').read_text())
    src = json.loads((temp/(slug+'.json')).read_text())
    material, = src['materials']
    # Same atlas/shader on all parts; one draw node per standalone model.
    with np.load(temp/(slug+'.npz')) as data:
        points,faces = [],[]
        offset = 0
        for i,_ in enumerate(src['meshes']):
            v,f = data[f'v{i}'],data[f'f{i}']
            faces.append(f+offset)
            points.append(v)
            offset += len(v)
    parts = [dict(object=slug,material=material,slot=0,terminal_source_face_ranges=[])]
    arrays = dict(v0=np.concatenate(points),f0=np.concatenate(faces))
    np.savez_compressed(temp/(slug+'.npz'), **arrays)
    write_json(temp/(slug+'.json'),dict(meshes=parts,materials=src['materials']))
    verified = export_samples.pack(slug,temp,folder,texture_root=folder)
    assert verified['kn5_triangles'] == asset['triangles']
    shutil.copyfile(temp/(slug+'.npz'),folder/(slug+'.npz'))
    write_json(WORK/slug/'kn5_check.json',verified)
    model = dict(name=slug,blend=slug+'.blend',npz=slug+'.npz',kn5=slug+'.kn5',parts=parts,
                 bounds_m=asset['bounds_m'],module_m=asset['length'],triangles=asset['triangles'],
                 textures=verified['textures'],draw_nodes=len(verified['nodes']),reverse_triangles=0)
    write_json(folder/'models.json',dict(units='m',up='+Z',front='-Y',axis_conversion='KN5 (x,z,-y)',
               uv='NPZ: Blender bottom-left; KN5: V inverted',mesh_format='vN = x,y,z,nx,ny,nz,u,v ; fN = triangle indices',
               materials=src['materials'],models=[model]))


def main(argv):
    from scripts.plants_std_kn5 import LEAF_PROPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slugs',nargs='*')
    parser.add_argument('--views',action='store_true')
    args = parser.parse_args(argv)
    slugs = args.slugs or list(SPECS)
    if any(s not in SPECS for s in slugs):
        parser.error('未知のslug')
    subprocess.run([sys.executable,str(SCRIPT.with_name('r04_clipped_atlas.py')),*slugs],check=True)
    blender = [shutil.which('blender'),'-b','--factory-startup','--python-exit-code','1']
    checker = ROOT/'.agents/skills/yabitsu-object-modeling/scripts/check_asset.py'
    with tempfile.TemporaryDirectory(prefix='r04-plants-') as tmp:
        temp = Path(tmp)
        write_json(temp/'leaf_props.json',LEAF_PROPS)
        subprocess.run([*blender,'--python',str(SCRIPT),'--','build',tmp,*slugs],check=True)
        for slug in slugs:
            out = WORK/slug
            out.mkdir(parents=True,exist_ok=True)
            blend = KIT/slug/(slug+'.blend')
            cmd = [*blender,str(blend),'--python',str(checker),'--','--collection','GAME',
                   '--closed','Core_','--require','Leaves_Crown','--out',str(out/'shape.json')]
            if slug.endswith('0800'):
                cmd.extend(['--require','Leaves_Base'])
            if slug.endswith('1500'):
                cmd.extend(['--require','Wood_Trunk','--require','Wood_Limb','--require','Wood_Fork'])
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
            pack(slug,temp)
    if args.views:
        subprocess.run([sys.executable,str(SCRIPT.with_name('r04_clipped_views.py')),'all',*slugs],check=True)


if __name__ == '__main__':
    if '--' in sys.argv and 'build' in sys.argv:
        import export_samples
        tmp_arg,*chosen = sys.argv[sys.argv.index('build')+1:]
        temp = Path(tmp_arg)
        for slug in chosen:
            build_one(slug,json.loads((temp/'leaf_props.json').read_text()))
            export_samples.extract(KIT/slug/(slug+'.blend'),temp)
    else:
        main(sys.argv[1:])
