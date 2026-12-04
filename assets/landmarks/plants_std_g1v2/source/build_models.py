"""G1版2の近景木6本。個体ローカル座標で、幹から枝を分けながら組み立てる。"""
import json
from pathlib import Path

import numpy as np

ASSET = Path(__file__).resolve().parents[1]
PREVIOUS = ASSET.parent / 'plants_std' / 'export'
OUT = ASSET / 'export'
UP = np.array([0., 0., 1.])


def unit(vector):
    return vector / np.linalg.norm(vector)


def horizontal(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.])


class TreeMesh:
    def __init__(self, species):
        self.packed_broadleaf = species == "broadleaf"
        self.vertices = []
        self.normals = []
        self.uv = []
        self.faces = []

    def polygon(self, points, normals, uv, two_sided=False):
        start = len(self.vertices)
        self.vertices.extend(points)
        self.normals.extend(normals)
        self.uv.extend(uv)
        for i in range(1, len(points) - 1):
            face = (start, start + i, start + i + 1)
            self.faces.append(face)
            if two_sided:
                self.faces.append(face[::-1])

    def wood(self, path, radii, sides, angle):
        # 幹のテクスチャは右下セルの内側を用いる。各節で樹皮の縦横比を保つ。
        path = np.asarray(path, dtype=float)
        axis = unit(path[-1] - path[0])
        side = unit(np.cross([0, 1, 0], axis))
        perp = np.cross(axis, side)
        phase = angle + np.arange(sides) * 2 * np.pi / sides
        ring = np.outer(np.cos(phase), side) + np.outer(np.sin(phase), perp)
        rings = [p + r * ring for p, r in zip(path, radii)]
        if path[0, 2] < 0:
            rings[0][:, 2] = path[0, 2]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        v_coords = .018 + .464 * arc / arc[-1]
        for k, (bottom, top) in enumerate(zip(rings, rings[1:])):
            # 継ぎ目を重ねても枝葉のセルへはみ出さない。
            for i in range(sides):
                j = (i + 1) % sides
                u0 = .519 + .461 * i / sides
                u1 = .519 + .461 * (i + 1) / sides
                points = [bottom[i], bottom[j], top[j], top[i]]
                normals = [ring[i], ring[j], ring[j], ring[i]]
                uv = [(u0, v_coords[k]), (u1, v_coords[k]), (u1, v_coords[k+1]), (u0, v_coords[k+1])]
                if self.packed_broadleaf:
                    # 広葉だけはアトラス右端の樹皮を各面で往復して読む。
                    u0, u1 = (.881, .993) if i % 2 == 0 else (.993, .881)
                    uv = [(u0, .02+v_coords[k]*1.98), (u1, .02+v_coords[k]*1.98),
                          (u1, .02+v_coords[k+1]*1.98), (u0, .02+v_coords[k+1]*1.98)]
                n = 3 if radii[k + 1] == 0 else 4
                self.polygon(points[:n], normals[:n], uv[:n])

    def sprig(self, root, delta, width, roll, tile, shade_direction, mirror, fold=0., pattern=0):
        # 本物の枝の付け根に UV (512,994) を通す。直交基底なのでUVを台形に潰さない。
        tangent = unit(delta)
        side = unit(np.cross(UP, tangent))
        lateral = side * np.cos(roll) + np.cross(tangent, side) * np.sin(roll)
        if mirror:
            lateral = -lateral
        if self.packed_broadleaf and tile != 2:
            # 三角形の底辺を付け根で二分し、主脈で左右を折る。4頂点のUVは同じ枝1本を指す。
            pixels = np.array([(512, 4), (4, 1018), (512, 1018), (1020, 1018)])
            width *= 1.30
        elif tile == 2:
            pixels = np.array([(4, 1018), (1020, 1018), (512, 4)])
        else:
            pixels = np.array([(4, 1018), (1020, 1018), (1020, 4), (4, 4)])
        # 大まかな樹冠の法線を使い、面の裏返りで色が交互に変わるのを防ぐ。
        normal = unit(shade_direction)
        points = root + np.outer((994 - pixels[:, 1]) / 990, delta)
        points += np.outer((pixels[:, 0] - 512) / 1016 * width, lateral)
        if fold:
            # 四角い主枝面の対角線を稜線にし、片側の葉を下へ垂らす。
            # 剛体回転なので両三角形の実寸・UVの縮尺と枝元はそのまま。
            hinge = unit(points[2] - points[0])
            edge = points[3] - points[0]
            along = hinge*np.dot(hinge, edge)
            across = edge-along
            tilt = np.cross(hinge, across)
            sign = -1 if tilt[2] > 0 else 1
            points[3] = points[0]+along+np.cos(fold)*across+sign*np.sin(fold)*tilt
        if self.packed_broadleaf:
            height = (1018-pixels[:, 1])/1014
            right = (pixels[:, 0]-4)/1016 - .5*height
            packed = np.column_stack([8+1775*right, 8+2031*height])
            if (pattern if tile == 2 else tile) % 2:
                packed = [1791, 2047] - packed
            uv = packed / 2048.
        else:
            uv = (pixels + [tile % 2 * 1024, tile // 2 * 1024]) / 2048.
        uv[:, 1] = 1. - uv[:, 1]
        self.polygon(points, [normal] * len(points), uv, two_sided=True)


def conifer(mesh, species, h, r, rng):
    sugi = species == 'sugi'
    lean = horizontal(rng.uniform(0, 2*np.pi)) * r * .075

    def stem(z):
        return UP * z + lean * (max(0., z) / h) ** 1.7

    mesh.wood([stem(-.3), stem(.42*h), stem(.77*h), stem(h)],
              np.array([.014, .0105, .0057, 0]) * h, 6, .24)
    wood_end = len(mesh.faces)
    # 29本の主枝を不均一な高さの螺旋に配り、うち20本は左右へ、9本は片側へもう一度分岐。
    phase = rng.uniform(0, 2*np.pi)
    both = set(rng.choice(np.arange(27), 20, replace=False))
    for i in range(29):
        t = (i + rng.uniform(-.32, .32)) / 28
        z = h * (.40 + .565 * t)
        a = phase + i * 2.39996 + .34*np.sin(i*1.7) + rng.uniform(-.18, .18)
        reach = r * (1. - .59 * t**2.2) * rng.uniform(.82, 1.08)
        # スギは垂れる下枝から立つ梢へ移る。ヒノキは横に広がる枝の先がやや垂れる。
        pitch = (-.44 + .80*t**1.7) if sugi else (-.24 + .63*t**2.3)
        pitch += rng.uniform(-.15, .16)
        vec = (horizontal(a) + UP*pitch) * reach
        base = stem(z)
        roll = (-1 if i % 2 else 1) * rng.uniform(1.03, 1.28)
        normal = horizontal(a) * .85 + UP*rng.uniform(.26, .56)
        mesh.sprig(base, vec, np.linalg.norm(vec)*rng.uniform(.89, 1.14),
                   roll, i % 2, normal, i % 3 == 0, fold=np.deg2rad(16 + (i%5)*3))
        signs = (-1, 1) if i in both else ((-1 if i % 2 else 1),)
        for sign in signs:
            split = rng.uniform(.23, .59)
            angle = a + sign*rng.uniform(.48, .96)
            side_pitch = pitch + rng.uniform(-.70, -.15) if sugi else pitch + rng.uniform(-.33, .27)
            length = reach * rng.uniform(.75, 1.02)
            side_vec = (horizontal(angle) + UP*side_pitch) * length
            side_normal = horizontal(angle)*.92 + UP*rng.uniform(.21, .57)
            mesh.sprig(base + vec*split, side_vec, np.linalg.norm(side_vec)*rng.uniform(1.02, 1.34),
                       -np.sign(roll)*rng.uniform(1.00, 1.24), 2, side_normal, sign < 0)
    return wood_end


def broadleaf(mesh, h, r, rng, variant):
    phase = -.61 if variant == 'a' else .35
    lean = horizontal(phase + 1.5)*r*.08
    fork = lean + UP*h*(.26 if variant == 'a' else .29)
    shoulder = -.4*lean + UP*.47*h
    spine = -1.9*lean + UP*.72*h
    mesh.wood([UP*-.30, fork, shoulder, spine], [.0118*h, .0089*h, .0058*h, 0], 4, .24)

    # 三本の主枝を異なる高さで分ける。外の葉先の手前まで木質部を残す。
    scaffolds = []
    for i in range(3):
        a = phase + i*2.28 + rng.uniform(-.13, .13)
        attach = fork + (shoulder-fork)*(.05+.27*i)
        bend = horizontal(a-.22)*r*(.32-.032*i) + UP*h*(.44+.056*i)
        end = horizontal(a+.12)*r*(.66-.09*i) + UP*h*(.54+.066*i)
        mesh.wood([attach, bend, end], [.0076*h*(1-.12*i), .004*h, 0], 3, .31)
        alt = bend + horizontal(a+(-1)**i*1.12)*r*.33 + UP*h*(.080+.009*i)
        mesh.wood([bend, alt], [.0038*h, 0], 3, .16)
        scaffolds.append((a, bend, end, alt))
    wood_end = len(mesh.faces)

    # 木質部から広がる26本。正面の肩どうしの間にも、手前・奥の枝を通す。
    shoots = []
    for i, (a, bend, end, alt) in enumerate(scaffolds):
        sign = (-1)**i
        for j, (root, sweep, pitch) in enumerate([
            (bend+(end-bend)*.34, -.88, .27), (bend+(end-bend)*.61, .33, .97),
            (end, -.19, -.26), (end, .93, .32),
            (bend+(alt-bend)*.62, sign*1.50, .89), (alt, sign*1.11, -.22),
        ]):
            shoots.append((root, a+sweep, pitch, .53 if j in (0,4) else .60))
    for j in range(8):
        t = j/7
        root = shoulder + (spine-shoulder)*(.29+.71*t)
        shoots.append((root, phase+.95+2.39996*j, .51+.45*t, .68-.14*t))

    # 交差する二次枝40本。根元側も葉を持つ枝を使い、肩から梢まで樹冠をつなぐ。
    for i, (root, angle, lift, rel_length) in enumerate(shoots):
        angle += rng.uniform(-.16, .16)
        length = r*rel_length*rng.uniform(.91, 1.13)
        vec = length*(horizontal(angle) + UP*(lift+rng.uniform(-.12,.12)))
        tilt = (-1)**i*rng.uniform(1.01,1.27)
        normal = horizontal(angle)*.87 + UP*rng.uniform(.27,.66)
        mesh.sprig(root, vec, np.linalg.norm(vec)*rng.uniform(1.02,1.29),
                   tilt, i%2, normal, i%3==0, fold=np.deg2rad(20 + (i%5)*3))
        signs = (-1,1) if i%2==0 or i==25 else ((-1 if i%4==1 else 1),)
        for sign in signs:
            side_angle = angle + sign*rng.uniform(.67, 1.40)
            side_pitch = rng.uniform(-.55,.47) if lift<.6 else rng.uniform(-.22,.82)
            twig = length*rng.uniform(.76,.99)*(horizontal(side_angle) + UP*side_pitch)
            mesh.sprig(root+vec*rng.uniform(.27,.66), twig, np.linalg.norm(twig)*rng.uniform(1.22,1.60),
                       -np.sign(tilt)*rng.uniform(.98,1.23), 2,
                       horizontal(side_angle)*.84+UP*.42, sign<0, pattern=i+(sign<0))
    return wood_end


def build(record):
    name = record['name']
    species, variant = name.split('_')[1:]
    previous = np.load(PREVIOUS / record['npz'])['verts']
    low, high = previous.min(0), previous.max(0)
    rng = np.random.default_rng(8109 + ['sugi', 'hinoki', 'broadleaf'].index(species)*255
                                + (variant == 'b')*742)
    mesh = TreeMesh(species)
    h, r = high[2], (high-low)[:2].mean()*.5
    if species == 'broadleaf':
        wood_end = broadleaf(mesh, h, r, rng, variant)
    else:
        wood_end = conifer(mesh, species, h, r, rng)

    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.normals)
    # 原点を固定したままP13が使用した個体寸法に戻す。各軸の正負を別々に合わせる。
    for axis in range(3):
        for mask, extent in ((v[:, axis] < 0, low[axis]), (v[:, axis] > 0, high[axis])):
            factor = abs(extent) / np.abs(v[mask, axis]).max()
            v[mask, axis] *= factor
            n[mask, axis] /= factor
    n /= np.linalg.norm(n, axis=1)[:, None]
    f = np.asarray(mesh.faces, np.int32)
    assert len(f) == record['triangles'], (name, wood_end, len(f))
    np.testing.assert_allclose([v.min(0), v.max(0)], [low, high], atol=1e-5)
    # 同じ幹の節を共有する。UVの継ぎ目とカスタム法線は分けて残す。
    packed = np.column_stack([v, mesh.uv, n]).astype('f4')
    vertices, inverse = np.unique(packed, axis=0, return_inverse=True)
    np.savez_compressed(OUT / record['npz'], verts=vertices[:, :3], uvs=vertices[:, 3:5],
                        faces=inverse.ravel()[f].astype('i4'), normals_blender=vertices[:, 5:])
    texture = f'../near_{species}.png'
    parts = [dict(name=part, texture=texture, face_start=a, face_end=b) for part, a, b in
             [('幹・枝', 0, wood_end), ('両面の小枝', wood_end, len(f))]]
    return dict(record, texture=texture, texture_dark=texture, textures=[texture], parts=parts)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    records = json.loads((PREVIOUS / 'models.json').read_text())['models']
    trees = [build(row) for row in records if row['name'].startswith('near_')]
    catalog = dict(units='m', up='+Z', origin='地表の根元中心', uv='Blender bottom-left',
                   sample_origin_blender=[0, 0, 0],
                   material=dict(shader='ksPerPixelAT', alpha_ref=.3, texture=trees[0]['texture'],
                                 alternate=trees[0]['texture'], add_backfaces=False, backface_culling=True),
                   models=trees)
    (OUT/'models.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2)+'\n')
