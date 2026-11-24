"""小蓑毛の石灯籠と石碑。幅・奥行・丈に対する比は現地写真から推定。"""

from math import cos, pi, sin, sqrt


def _loft(rings):
    count = len(rings[0])
    vertices = [v for ring in rings for v in ring]
    faces = [tuple(reversed(range(count)))]
    for row in range(len(rings) - 1):
        for col in range(count):
            a = row * count + col
            b = row * count + (col + 1) % count
            faces.append((a, b, b + count, a + count))
    faces.append(tuple(range(len(vertices) - count, len(vertices))))
    return vertices, faces


def _rect_ring(x0, x1, y0, y1, z, clip):
    # 切石の角落ち。四辺の中央は平面のまま残す。
    c = min(clip, (x1 - x0) * .15, (y1 - y0) * .15)
    return [(x0+c, y0, z), (x1-c, y0, z), (x1, y0+c, z), (x1, y1-c, z),
            (x1-c, y1, z), (x0+c, y1, z), (x0, y1-c, z), (x0, y0+c, z)]


def _square_profile(name, profile, finish, emit, clip=.009):
    rings = [_rect_ring(-w/2, w/2, -w/2, w/2, z, clip) for z, w in profile]
    emit(name, *_loft(rings), finish)


def _courses(group, emit):
    # 西側の大写しで、下から根石、厚い胴、出のある薄石、大小三段を確認。
    # 横継ぎは積み重ね、縦の突き合わせは実体の異なる切石で表す。
    courses = [
        (0., .065, 1., .983, 'dark', .08),
        (.065, .158, .983, .955, 'dark', -.25),
        (.158, .205, .970, .948, 'dark', .16),
        (.205, .275, .795, .780, 'dark', -.24),
        (.275, .375, .658, .642, 'moss', .24),
        (.375, .470, .520, .509, 'moss', None),
    ]
    for i, (z0, z1, lower, upper, finish, joint) in enumerate(courses):
        if joint is not None and group == 'east':
            joint = -joint * .84
        spans = [(-.5, .5)] if joint is None else [(-.5, joint-.0012), (joint+.0012, .5)]
        for j, (start, end) in enumerate(spans):
            rings = []
            for z, w, inset in [(z0, lower, 0),
                                 (z1-.004, upper, 0), (z1, upper, .004)]:
                if i == 0 and z == z1-.004:
                    continue
                rings.append(_rect_ring(start*w+inset, end*w-inset, -w/2+inset, w/2-inset,
                                        z, .012 if i < 2 else .007))
            name = 'plinth_inscribed_front' if joint is None else f'plinth_{i+1}_{j+1}'
            emit(name, *_loft(rings), finish)


def _scroll_feet(emit):
    """四隅の巻き足。下で内へ巻き込む先端と、足の間の透かしを実形状にする。"""
    # 石座の側面を深くえぐった形。角の垂れと側面中央の浅い二つの弧をつなぐ。
    side = [(-.87,-1.,.001),(-.72,-1.,.018),(-.55,-1.,.036),(-.31,-1.,.032),
            (0.,-1.,.028),(.31,-1.,.032),(.55,-1.,.036),(.72,-1.,.018),(.87,-1.,.001)]
    outline = []
    for _ in range(4):
        outline += side
        side = [(-y,x,rise) for x,y,rise in side]
    rings = []
    for z,span,relief in [(.472,.380,1.),(.481,.428,.83),(.521,.447,.11),(.542,.360,0.)]:
        rings.append([(x*span/2,y*span/2,z+rise*relief) for x,y,rise in outline])
    emit('scroll_table',*_loft(rings),'moss')
    # 角から内側に巻き込む先は丸い。上の側面と交差して一つの石の足になる。
    for corner in range(4):
        a = (corner+.5)*pi/2
        dx,dy = cos(a),sin(a)
        rings = []
        for z,rad,along,across in [(.470,.186,.035,.041),(.476,.184,.065,.069),
                                    (.490,.181,.078,.080),(.502,.184,.072,.074),(.513,.197,.041,.052)]:
            ring = []
            for j in range(8):
                theta = 2*pi*j/8
                r = rad+along*cos(theta)
                t = across*sin(theta)
                ring.append((dx*r-dy*t,dy*r+dx*t,z))
            rings.append(ring)
        emit(f'scroll_foot_{corner+1}',*_loft(rings),'moss')


def _firebox(emit):
    # 各面の開口から反対側の風景が見えるよう、窓四面の内壁をつなぐ。
    points, faces, index = [], [], {}
    def face(coords):
        ids = []
        for p in coords:
            key = tuple(round(q, 7) for q in p)
            if key not in index:
                index[key] = len(points)
                points.append(key)
            ids.append(index[key])
        faces.append(tuple(ids))

    outer, inner = .116, .086
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    bottom, top = .738, .815
    for side in range(4):
        c1, c2 = corners[side], corners[(side+1) % 4]
        def frame(distance, half_open, low, high):
            mx, my = (c1[0]+c2[0])/2, (c1[1]+c2[1])/2
            tx, ty = (c2[0]-c1[0])/2, (c2[1]-c1[1])/2
            return [(mx*distance+tx*x, my*distance+ty*x, z) for x, z in
                    [(-half_open, low), (half_open, low), (half_open, high), (-half_open, high)]]
        loops = [frame(outer, outer, bottom, top), frame(outer, .061, .747, .802),
                 frame(outer-.006, .057, .750, .799), frame(inner, .057, .750, .799),
                 frame(inner, inner, bottom, top)]
        for a, b in zip(loops, loops[1:]):
            for i in range(4):
                j = (i+1) % 4
                face((a[i], a[j], b[j], b[i]))
        face((loops[-1][0], loops[-1][1], loops[0][1], loops[0][0]))
        face((loops[0][3], loops[0][2], loops[-1][2], loops[-1][3]))
    emit('firebox', points, faces, 'granite')


def _roof(group, emit):
    # 隅先が持ち上がり、軒下が二段に迫り出す。笠の肩は低い丸屋根。
    side = [(-.72, -1.), (-.30, -1.), (.30, -1.), (.72, -1.)]
    outline = []
    for _ in range(4):
        outline += side
        side = [(-y, x) for x, y in side]
    levels = [(.806,.259,0.), (.812,.314,0.), (.814,.386,.001),
              (.827,.393,.002), (.829,.459,.003), (.844,.478,.004),
              (.847,.554,.006), (.855,.558,.006), (.865,.449,.002),
              (.895,.338,0.), (.913,.154,0.)]
    rings = []
    for z, span, lift in levels:
        loop = []
        for i, (x, y) in enumerate(outline):
            t = min(abs(x), abs(y))/.72
            # 東の写真では車線側の隅先が比較的丸く摩耗している。
            damage = .004 if group == 'east' and i == 3 and lift > .01 else 0.
            loop.append((x*(span/2-damage), y*(span/2-damage), z+lift*t**3-damage))
        rings.append(loop)
    emit('roof', *_loft(rings), 'roofstone')


def _finial(group, emit):
    levels = [(.911, .056, 0), (.920, .058, 0), (.932, .057, 0),
              (.948, .090, .003), (.957, .093, .005),
              (.958, .076, .001), (.956, .055, 0)]
    rings = []
    for z, r, amplitude in levels:
        loop = []
        for i in range(12):
            a = 2*pi*i/12
            tip = (.5 + .5*cos(4*a))
            radius = r*(1 + tip*.065) if amplitude else r
            loop.append((cos(a)*radius, sin(a)*radius, z+amplitude*tip))
        rings.append(loop)
    emit('jewel_calyx', *_loft(rings), 'dark')
    bud = [(.955, .058), (.970, .066), (.978, .057),
           (.985, .043), (.992, .024), (1., .002)]
    rings = []
    for z, r in bud:
        lean = (z-.955)*(.21 if group == 'east' else -.10)
        rings.append([(r*cos(2*pi*i/10)+lean, r*sin(2*pi*i/10), z) for i in range(10)])
    emit('jewel', *_loft(rings), 'moss')


def _lantern(group, emit):
    _courses(group, emit)
    _scroll_feet(emit)
    # 足の裏側の石芯を残し、深い凹みには横から光が回る。
    _square_profile('scroll_core',[(.470,.132),(.516,.165)],'dark',emit)
    _square_profile('shaft', [
        (.539, .325), (.541, .366), (.562, .400),
        (.567, .398), (.582, .302), (.600, .228), (.622, .181),
        (.645, .161), (.661, .166), (.676, .181), (.686, .207),
        (.694, .220), (.707, .194)], 'granite', emit)
    _square_profile('firebox_sill', [
        (.705, .191), (.709, .254), (.716, .341), (.722, .394),
        (.735, .394), (.742, .324), (.750, .275),
        (.7505, .239)], 'granite', emit)
    _firebox(emit)
    _roof(group, emit)
    _finial(group, emit)


def _monument(emit, size):
    # t01_monument_e は厚み方向、t01_monument_w は長辺側と左肩の角落ちを示す。
    rings = [_rect_ring(-w/2, w/2, -d/2, d/2, z, .014) for z, w, d in
             [(0., 1., 1.), (.127, .945, .941), (.135, .930, .921)]]
    base = size['pedestal_height_m']/size['height']
    rings = [[(x,y,z*base/.135) for x,y,z in row] for row in rings]
    emit('monument_footing', *_loft(rings), 'dark')
    rings = [_rect_ring(-w/2, w/2, -d/2, d/2, z, clip) for z, w, d, clip in
             [(.133, .701, .262, .008), (.969, .701, .262, .008),
              (.998, .678, .250, .011),
              (1., .664, .233, .012)]]
    width = size['body_width_m']/(size['width']*.701)
    depth = size['body_depth_m']/(size['depth']*.262)
    rings = [[(x*width,y*depth,base+(z-.133)/.867*(1-base)) for x,y,z in row] for row in rings]
    emit('monument_slab', *_loft(rings), 'dark')


def build_stones(parts, make_mesh):
    """make_mesh に各物の正面を−Yにしたメートル単位の頂点を渡す。"""
    for group in ('west', 'east', 'monument'):
        size = parts[group]
        def emit(name, verts, faces, finish):
            # 東側面の読取りでは積み台上端は総高の44%。追加計測があれば使う。
            def level(z):
                if group == 'monument':
                    return z
                plinth = size.get('plinth_height', .44*size['height']) / size['height']
                if z <= .470:
                    return z * plinth/.470
                return plinth + (z-.470) * (1-plinth)/.530
            factor = .91 if name in ('shaft','firebox_sill') else 1.
            scaled = [(x*size['width']*factor, y*size['depth']*factor, level(z)*size['height'])
                      for x, y, z in verts]
            make_mesh(group, name, scaled, faces, finish)
        if group == 'monument':
            _monument(emit,size)
        else:
            _lantern(group, emit)
