"""蓑毛・春陽橋の南詰。金網の裏の林床と、橋手前のススキの茂みを作る。"""
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from . import config, kn5, kn5_patch
from .kominoge_stage import in_bbox
from .kominoge_t04_placement import Height
from .minoge_m02_ground import WORK
from .minoge_m02_stage import MODEL
from .minoge_m06_audit import read_surfaces

# 真横15～19とその前後の写真。原点は S2 の始点、左が正。
# 最前列の草丈と後列の低木の高さは、写真の柵・標識との比からの推定。
STATIONS = (155., 160., 173., 181., 190., 201., 210., 217.)
GRASS_HEIGHT = (.48, .59, .62, .91, 1.32, 1.51, 1.27, .80)
SHRUB_HEIGHT = (2.35, 3.77, 4.25, 3.42, 1.75, 1.54, 3.00, 4.10)
UV = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])


def _forest_floor(track, layout):
    bounds = layout.ribbon(151., 232., 3., 20.).bounds
    surfaces, _ = read_surfaces(track, layout)
    ground = [tri[in_bbox(tri[:, :, :2], bounds)]
              for kind, tri in surfaces.items() if kind != 'photo_wall']
    with kn5_patch.open_flat(track / MODEL) as flat:
        for name, node in flat.nodes.items():
            if name.startswith(('1GRASS_m07_', '1ROAD_m07_', '1GRASS_m08_', '1ROAD_m08_',
                                '1GRASS_m09_', '1ROAD_m09_')):
                v, f = node.mesh(flat.data)
                tri = kn5_patch.world_vertices(v)[f]
                ground.append(tri[in_bbox(tri[:, :, :2], bounds)])
    return Height(np.concatenate(ground))


def _leaf_spray(cards, material, xy, z, angle, reach, height, width):
    direction = np.array([np.cos(angle), np.sin(angle)])
    across = width * np.array([-direction[1], direction[0]])
    bottom = np.r_[xy, z]
    top = bottom + np.r_[reach * direction, height]
    width3 = np.r_[across, 0.]
    cards[material].append([bottom - width3, bottom + width3, top + width3, top - width3])


def _materials(manifest):
    if all(key in manifest.materials for key in ('m10_ref_forest_sprig', 'm10_ref_forest_grass')):
        return
    # 周辺の承認済みモデルに使った小枝を、大小の枝が重なる1株の輪郭にする。
    sources = config.PROJECT_ROOT/'assets/landmarks/minoge_around/textures'
    leaves = [Image.open(sources/(name+'.png')).convert('RGBA') for name in ('m03_crown', 'm03_broadleaf')]
    bush = Image.new('RGBA', (512, 512))
    rng = np.random.default_rng(4461)
    for k in range(50):
        # 根元付近は小枝を下から伸ばし、内側と日向で葉色を変える。
        t = (k + .5)/50
        theta = rng.uniform(-1.46, 1.46)
        distance = rng.uniform(.16, .91)
        x = 256 + 167*distance*np.sin(theta)
        y = 456 - 287*distance*np.cos(theta) - rng.uniform(0, 50)
        width = int(rng.uniform(102, 184) * (1.15-.35*distance))
        src = leaves[k % len(leaves)]
        sprig = src.resize((width, int(width*rng.uniform(.62, .85))), Image.Resampling.LANCZOS)
        sprig = sprig.rotate(-theta*32+rng.uniform(-12, 12), Image.Resampling.BICUBIC, expand=True)
        sprig = np.array(sprig)
        sprig[:, :, :3] = np.clip(sprig[:, :, :3].astype(float) *
                                  (rng.uniform(.67, 1.33)+.09*t) + [5, 8, 4], 0, 255)
        h, w = sprig.shape[:2]
        bush.alpha_composite(Image.fromarray(sprig), (round(x-w/2), round(y-h)))
    # ススキは既存の川岸の草と同じ透過株。根元を集め弧を描いて葉先を垂らす。
    grass = Image.new('RGBA', (512, 512))
    d = ImageDraw.Draw(grass)
    ts = np.linspace(0., 1., 18)[:, None]
    for i in range(540):
        side = rng.uniform(-1., 1.)
        root = np.array([256 + rng.normal(0, 29), 512.])
        spread = rng.uniform(47, 173)*side
        h = rng.uniform(152, 412)*(1-.20*abs(side))
        tip = root + [spread, -h*(1-.38*abs(side))]
        bend = root + [spread*.41, -h*1.14]
        stalk = (1-ts)**2*root + 2*(1-ts)*ts*bend + ts**2*tip
        tangent = np.gradient(stalk, axis=0)
        perp = tangent[:, [1,0]] * [-1,1]
        perp /= np.linalg.norm(perp, axis=1)[:, None]
        blade = perp * rng.uniform(1.7, 4.0) * np.maximum((1-ts)**.62, .07)
        shade = rng.uniform(.63, 1.38)
        rgb = tuple(np.uint8(np.clip(np.array([107, 133, 64])*shade, 0, 255)))
        shape = np.r_[stalk-blade, (stalk+blade)[::-1]]
        d.polygon([tuple(p) for p in shape], fill=(*rgb, 255))
    for name, image in (('m10_ref_forest_sprig', bush), ('m10_ref_forest_grass', grass)):
        file = name+'.dds'
        (manifest.root/file).write_bytes(kn5.dds_bytes(image, alpha_ref=.29))
        manifest.add_material(name, texture=file, alpha=True, two_sided=True, alpha_ref=.29)


def _thicket(cards, stems, xy, base, height, radius, rng, floor):
    a = rng.uniform(0., 2*np.pi)
    support = []
    for i in range(4):
        angle = a + i * np.pi/2 + rng.uniform(-.22, .22)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        at = xy+radius*.15*direction
        high = np.r_[xy + radius*.25*direction, base + height*.58]
        r = min(.042, height*.013)
        around = np.array([direction, -.5*direction + .866*normal, -.5*direction - .866*normal])
        base_xy = xy + r*around
        ring = np.c_[base_xy, floor(base_xy)-.012]
        support.extend(ring.tolist())
        for k in range(3):
            stems.append([ring[k], ring[(k+1)%3], high])
        # 濃い芯を透過する枝葉で重ね、幹と草地の間を不揃いな高さでふさぐ。
        _leaf_spray(cards, 'm10_ref_forest_sprig', at, base+height*.06, angle,
                    radius*rng.uniform(.44, .91), height*rng.uniform(.80, 1.15),
                    radius*rng.uniform(.96, 1.34))
        _leaf_spray(cards, 'm10_ref_forest_sprig', at, base+height*.04, angle+.56,
                    radius*rng.uniform(.54, .95), height*rng.uniform(.40, .69),
                    radius*rng.uniform(.85, 1.17))
    return support


def apply(track, layout, manifest, group):
    floor = _forest_floor(track, layout)
    rng = np.random.default_rng(44614521)
    _materials(manifest)
    cards, stems = defaultdict(list), []
    contacts, shrubs, grasses = [], [], []
    # 地理院の空中写真に写る南の家の軒と、承認済みの石柱を避ける。
    placement = json.loads((WORK/'build_m09.final/m09_placement.json').read_text())['placement']
    forbidden = [np.asarray(placement[k]['final_bounds_m'])[:, :2] for k in ('m03_H08', 'horen_pillar')]

    def clear(xy, radius):
        return all(((xy < lo - radius) | (xy > hi + radius)).any() for lo, hi in forbidden)

    def sedge(xy, s, d, h, radius):
        feet = []
        angle = rng.uniform(0, np.pi)
        for a in angle + np.arange(3)*np.pi/3.:
            u = radius*np.array([np.cos(a), np.sin(a)])
            ends = np.array([xy-u, xy+u])
            bottom = np.c_[ends, floor(ends)-.011]
            if not np.isfinite(bottom).all():
                continue
            above = bottom + np.r_[rng.uniform(-.17, .17, 2)*h, h]
            cards['m10_ref_forest_grass'].append([*bottom, above[1], above[0]])
            feet.extend(bottom.tolist())
        if feet:
            contacts.append(dict(id=f'm10_forest_sedge_{len(grasses):03}', xyz=feet))
            grasses.append([s, d, h])

    # 近景の土手の草、柵の少し奥の低木、低く下がった敷地の奥のやぶ。
    # 電光掲示の下から橋までは林の手前が草むら。端の橋の水路には置かない。
    for band, (start, stop, spacing) in enumerate(((156.1, 216.9, 1.08),
                                                   (155.8, 217.0, 1.63),
                                                   (157.0, 216.9, 2.14),
                                                   (158.4, 216.8, 2.63))):
        for marker in np.arange(start, stop, spacing):
            s = marker + rng.uniform(-.31, .31)*spacing
            exposed = 184.0 < s < 209.0
            is_grass = band == 0 or (exposed and (band == 1 or (band == 2 and 189. < s < 205.)))
            d = (5.55, 7.58, 10.65, 14.39)[band] + rng.uniform(-.45, .45)*(1+band*.36)
            xy = layout.at(s, d)[0]
            z = floor(xy)[0]
            if not np.isfinite(z):
                continue
            if is_grass:
                if band == 0 and s < 176. and rng.random() < .30:
                    continue
                h = np.interp(s, STATIONS, GRASS_HEIGHT)*rng.uniform(.51, 1.11)*(1.+.18*band)
                radius = min(d-4.38, rng.uniform(.44, .83)*(1.+.28*band))
                if not clear(xy, radius):
                    continue
                sedge(xy, s, d, h, radius)
            else:
                offset = max(0., float(layout.z(layout.at(s))[0]-z))
                h = np.interp(s, STATIONS, SHRUB_HEIGHT) * (.62, .65, .79, 1.0)[band]
                h += offset * (.22, .32, .61, .91)[band]
                if band == 3 and exposed:
                    h += 1.1
                h *= rng.uniform(.80, 1.17)
                radius = rng.uniform(1.05, 1.67)*(band*.12+.80)
                if not clear(xy, radius*1.32):
                    continue
                support = _thicket(cards, stems, xy, z, h, radius, rng, floor)
                contacts.append(dict(id=f'm10_forest_shrub_{len(shrubs):03}', xyz=support))
                shrubs.append([s, d, h])

    # 案内図を過ぎた電光掲示・橋南詰の草地。列状の苗に見えないよう、
    # 低い株が互いに重なる中から丈の高いススキを所々に立ち上げる。
    for s, d in zip(rng.uniform(176., 217.1, 340), rng.uniform(5., 11.2, 340), strict=True):
        xy = layout.at(s, d)[0]
        radius = min(d-4.22, rng.uniform(.72, 1.45))
        if clear(xy, radius) and np.isfinite(floor(xy)[0]):
            clump = .5+.5*np.cos(s*.49+d*.75)
            h = (.25 + rng.uniform(.16, .83)*clump)*np.interp(s, STATIONS, GRASS_HEIGHT)
            sedge(xy, s, d, h, radius)

    # 4491 m真正面の緩斜面の下で、M09の家の白壁が木と木の隙間に出ていた位置。
    # 実写の草の肩は低く保ち、その奥の木立にだけ小枝を重ねる。
    for s, d, h, radius in ((189.8, 12.9, 4.75, 1.71), (192.0, 13.7, 4.45, 1.67),
                           (196.1, 14.4, 4.65, 1.53), (203.8, 14.1, 4.65, 1.65)):
        xy = layout.at(s, d)[0]
        z = floor(xy)[0]
        support = _thicket(cards, stems, xy, z, h, radius, rng, floor)
        contacts.append(dict(id=f'm10_forest_shrub_{len(shrubs):03}', xyz=support))
        shrubs.append([s, d, h])

    # 橋の北岸の木立。中央は空いた水路で、写真にはその向こうの小さな屋根が見える。
    # 南側の植生を水路へ延長せず、北岸で既存木の低い枝と下草を回復する。
    for s, d in ((227.4, 7.8), (228.5, 9.2), (227.5, 11.3), (229.3, 13.0),
                 (228.8, 16.), (230.3, 8.2), (229.9, 11.3), (230.4, 14.3)):
        xy = layout.at(s, d)[0]
        z = floor(xy)[0]
        if not np.isfinite(z):
            continue
        h = rng.uniform(2.4, 3.5)
        support = _thicket(cards, stems, xy, z, h, 1.23, rng, floor)
        contacts.append(dict(id=f'm10_forest_shrub_{len(shrubs):03}', xyz=support))
        shrubs.append([s, d, h])

    for mat, quads in cards.items():
        vertices = np.asarray(quads).reshape(-1, 3)
        uvs = np.tile(UV, (len(quads), 1))
        manifest.add_mesh(group, 'm10_forest_'+mat, vertices, np.arange(len(vertices)).reshape(-1, 4),
                          uvs, mat, cast_shadows=False, lod_out=175.)
    vertices = np.asarray(stems).reshape(-1, 3)
    manifest.add_mesh(group, 'm10_forest_stems', vertices, np.arange(len(vertices)).reshape(-1, 3),
                      vertices[:, :2], 'm04_bark', cast_shadows=False, lod_out=175.)
    return dict(contacts=contacts, shrubs_s2_offset_height_m=shrubs, sedges_s2_offset_height_m=grasses,
                photo_ids=[f'side_{i:02}_L' for i in range(15, 20)],
                forward_photo_ids=[f'm05_{i:02}_{side}' for i in range(15, 20) for side in ('f', 'b')],
                basis='2025年7月の真横15～19と上り・下り。地理院空中写真と照合。株の個別位置・丈は推定。')
