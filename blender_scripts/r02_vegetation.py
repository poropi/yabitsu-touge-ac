"""Roadside pruning forms in metres. No scanned textures or camera geometry."""
from collections import defaultdict
from math import cos, sin, tau
import random


SPECS = {
    'hedge_green': dict(label='刈り込み生け垣・緑', group='hedge', photo_u=.235, ids=['R031', 'R233'],
        ref='.playwright-mcp/s1sv/sv_0300.png', side='左', length=10,
        details='R031の石積み上の低い連続植栽。台帳の高さ目安は1.3 m。樹冠芯は植栽面から最高1.40 m、幅1.50 m。枝葉・根元を含む全高1.54 m、全幅1.84 m。刈込面には株ごとの膨らみと細かい飛び葉を残した。R233は石積み上で高さと葉色が変わる例。',
        limits='奥行き・樹種・本数は推定。R233の約2 mの高さは設置時の調整対象。基準の足元は植栽地の天端。石積みは別部材。',
        require=['Crown', 'Leaf', 'Stem']),
    'hedge_red': dict(label='刈り込み生け垣・赤い新芽', group='hedge', photo_u=.105, ids=['R217'],
        ref='.playwright-mcp/s1sv/sv_3000.png', side='左', length=10,
        details='R217の玄関前。台帳の高さ目安は2 m。樹冠芯は植栽面から最高1.85 m、幅1.96 m。新芽・根元を含む全高1.99 m、全幅2.28 m。丸まった肩、葉の下の複数の幹、天端から道路側上部にまとまる銅赤の新芽を再現。',
        limits='樹種、背後の枝分かれ、個々の株間、季節ごとの新芽の量は推定。',
        require=['Crown', 'Leaf', 'Stem']),
    'trained_pine': dict(label='仕立松・段刈り', group='pine', photo_u=.845, ids=['R071'],
        ref='.playwright-mcp/s1sv/sv_0800.png', side='右', length=0,
        details='800 m右の庭木。R01の高さ約3.2 mを基準に、正面の丸い天冠、水平に広がる下三段、段間の影と足元の幹を再現。葉先・根元を含む全高3.25 m、樹冠の全幅3.39 m、奥行き2.52 m。',
        limits='写真右端に掛かった一株と奥の一株を参照。幹・枝の裏側、奥行き、針葉の実際の種は推定。下の植え込みや縁の外構は含まない。',
        require=['Crown', 'Needle', 'Stem']),
}


class Batches:
    def __init__(self):
        self.parts = defaultdict(lambda: ([], [], []))

    def face(self, name, material, points, uv=None):
        verts, faces, uvs = self.parts[name, material]
        start = len(verts)
        verts.extend(points)
        faces.append(tuple(range(start, len(verts))))
        uvs.append(uv if uv else ((.035,.04),(.965,.075),(.46,.96)))

    def emit(self, builder, height_scale):
        for (name, material), (verts, faces, uvs) in self.parts.items():
            if height_scale != 1:
                verts = [(x,y,z*height_scale) for x,y,z in verts]
            builder.mesh(name, verts, faces, material, uvs=uvs)


def _sgn_pow(x, power):
    return (1 if x >= 0 else -1) * abs(x) ** power


def build(key, b):
    pine = key == 'trained_pine'
    red = key == 'hedge_red'
    rng = random.Random({'hedge_green': 31, 'hedge_red': 217, 'trained_pine': 71}[key])
    colors = ((55,66,31), (85,99,44), (111,122,55), (138,140,65)) if pine else (
        (66,79,43), (71,84,46), (78,89,46), (82,94,51))
    if red:
        colors += ((114,68,37), (146,77,45))
    foliage = [b.mat(f'{key}_foliage_{i}', rgb, 'pine_crown' if pine else 'hedge_crown') for i, rgb in enumerate(colors)]
    wood = b.mat(f'{key}_wood', (79,68,54) if pine else (93,83,65), 'wood')
    batches = Batches()
    height_scale = .895 if red else 1.0

    spray_color = colors[2] if pine else (98,113,55)
    spray = b.mat(f'{key}_spray', spray_color, 'pine_spray' if pine else 'hedge_spray')
    russet = b.mat(f'{key}_new_spray', colors[5], 'hedge_spray') if red else spray

    def spray_face(x,y,z,a,k,young):
        # Each small triangular twig tilts out from the surface in a different
        # direction. Its alpha tile resolves individual leaves between branches.
        width = rng.uniform(.068,.097) if pine else rng.uniform(.080,.115)
        length = rng.uniform(.12,.18) if pine else rng.uniform(.15,.215)
        a += rng.uniform(-.91,.91)
        if pine:
            angle = rng.uniform(-.95,-.30) if 1 <= k <= 4 else rng.uniform(.15,.78)
        else:
            angle = rng.uniform(.46,1.10) if k>=5 else rng.uniform(-.31,.92)
        sx,sy = -sin(a)*width,cos(a)*width
        sz = rng.uniform(-.035,.035)
        dx,dy = cos(a)*cos(angle)*length,sin(a)*cos(angle)*length
        tip = (x+dx,y+dy,z+length*sin(angle))
        corners = ((x+sx,y+sy,z+sz),(x-sx,y-sy,z-sz),tip)
        if not pine and any(not 0 <= p[0] <= 10 for p in corners):
            return
        name = ('Needle' if pine else 'Leaf')+('_new' if young else '_green')
        batches.face(name,russet if young else spray,corners,((0,0),(1,0),(.5,1)))

    def copper_amount(x,y,z,center_z,above):
        height = (z-center_z)/above
        return height*.84 + .39*sin(x*3.0 + .83*y) + .23*sin(x*6.7 + y*4.3)

    def canopy(unit, cx, cy, cz, rx, ry, low, high, samples, red_patch=False):
        # Horizontal rings follow the actual clip profile. A deep rounded top
        # and a thin lip are separate profiles on the trained pine.
        if pine:
            rings = [(0.20,-.98),(.76,-.82),(.95,-.51),(1,0),(.94,.28),
                     (.80,.59),(.57,.82),(.29,.96)]
        else:
            rings = [(.38,-1),(.90,-.83),(1,-.38),(1,.10),
                     (.98,.53),(.89,.8),(.54,.97)]
        count = 14 if pine else 12
        phase = rng.uniform(0,tau)
        radial = [rng.uniform(-.036,.036) for _ in range(count)]
        rows = []
        for k,(rr,zz) in enumerate(rings):
            row = []
            for j in range(count):
                a = tau*j/count + phase
                if pine:
                    a += .055*sin(k*1.2+phase)
                else:
                    a += .17*sin(k*1.86+phase)
                r = rr*(1+radial[j]+.024*sin(3*a+phase)+rng.uniform(-.022,.022))
                if pine:
                    r *= 1+.08*sin(3*a+phase)+.046*cos(2*a+unit)
                else:
                    r *= 1+.07*sin(2*a+unit)+.045*cos(3*a+k*1.05)
                power = 1.0 if pine else .77
                x = cx+rx*r*_sgn_pow(cos(a),power)
                y = cy+ry*r*_sgn_pow(sin(a),power)
                z = cz+zz*(low if zz<0 else high) + rr*(.022*sin(a*3+phase)+rng.uniform(-.025,.025))
                if pine:
                    z += rr*(.060*cos(2*a+phase)+.045*sin(a*3+unit))
                else:
                    x += .07*zz*sin(phase)
                    x = max(.04,min(9.96,x))
                    y += .065*zz*cos(phase)
                    z += .058*rr*cos(2*a+phase)+rng.uniform(-.027,.027)
                row.append((x,y,z))
            rows.append(row)
        polygons = []
        for k in range(len(rings)-1):
            for j in range(count):
                jj = (j+1)%count
                a,c = rows[k][j], rows[k+1][jj]
                polys = [(a,rows[k][jj],c),(a,c,rows[k+1][j])]
                for tri in polys:
                    shade = 0 if k<=1 else (1 if k<4 else 2)
                    if not pine:
                        patch = sin(2*a[0]+1.4*a[1]+.87*a[2]+unit*.73)
                        shade = int(max(0,min(3,1.5+patch+rng.uniform(-.53,.53))))
                        # Copper admits dark green parent leaves within the
                        # same tile; neighboring coarse faces do not turn solid red.
                        if red_patch and k>=3 and copper_amount(a[0],a[1],a[2],cz,high)>.54:
                            shade = 4
                    batches.face('Crown_'+str(shade),foliage[shade],tri)
                    polygons.append((tri,k,j))
        top = (cx,cy,cz+high)
        bottom = (cx,cy,cz-low-.005)
        for j in range(count):
            jj = (j+1)%count
            upper = (rows[-1][j],rows[-1][jj],top)
            shade = 2 if pine else unit%3
            if red_patch and copper_amount(rows[-1][j][0],rows[-1][j][1],top[2],cz,high)>.50:
                shade = 4
            batches.face('Crown_'+str(shade),foliage[shade],upper)
            batches.face('Crown_0',foliage[0],(rows[0][jj],rows[0][j],bottom))
            polygons.append((upper,len(rings)-1,j))
        # Scatter small sprays on the triangulated envelope, with clustered
        # leaves growing from a shared point rather than camera-facing cards.
        road_face = [poly for poly in polygons
                     if not pine and 1 <= poly[1] <= 5 and
                     sum(p[1] for p in poly[0])/3 < cy-.35*ry]
        for i in range(samples):
            (p,q,s),k,j = rng.choice(road_face if road_face and i%3==0 else polygons)
            u,v = rng.random(),rng.random()
            if u+v>1:
                u,v = 1-u,1-v
            x,y,z = [p[t]+u*(q[t]-p[t])+v*(s[t]-p[t]) for t in range(3)]
            a = tau*(j+.5)/count+phase
            young = red_patch and k>=3 and copper_amount(x,y,z,cz,high) + rng.uniform(-.23,.23)>.42
            spray_face(x+.008*cos(a),y+.008*sin(a),z+.005,a,k,young)

    if pine:
        pts = [(0,0,0),(.08,-.035,.67),(-.06,.05,1.29),(.09,.04,1.89),(.02,.06,2.52)]
        for i,(p,q) in enumerate(zip(pts,pts[1:])):
            b.rod(f'Stem_trunk_{i}',p,q,.128-.019*i,wood,sides=9)
        # Short undercut below every lip keeps the stepped silhouette open.
        for i,(x,y,z,rx,ry,under,above) in enumerate([
                (-.11,.02,1.06,1.50,1.14,.15,.32),(.13,-.05,1.50,1.35,1.12,.17,.30),
                (-.14,.09,1.96,1.29,1.00,.15,.35),(.09,.01,2.45,1.20,1.01,.14,.70)]):
            for j in range(4):
                a = j*tau/4+.37*i
                end = (x+rx*.76*cos(a),y+ry*.76*sin(a),z+.015)
                elbow = (x+.38*cos(a),y+.38*sin(a),z-.14)
                b.rod(f'Stem_branch_{i}_{j}',(x,y,z-.35),elbow,.045,wood,sides=6)
                b.rod(f'Stem_limb_{i}_{j}',elbow,end,.027,wood,sides=5)
            canopy(i,x,y,z,rx,ry,under,above,170)
    else:
        n = 9 if red else 12
        lengths = [rng.uniform(.77,1.25) for _ in range(n)]
        total = sum(lengths)
        spans = [10*w/total for w in lengths]
        left = 0
        for i,step in enumerate(spans):
            x = left+.5*step
            left += step
            y = .09*sin(i*1.7)+rng.uniform(-.065,.065)
            cz = (1.22 if red else .74)+rng.uniform(-.045,.045)
            top = (1.90 if red else 1.22)+.10*sin(.94*i+.2)+.06*cos(1.53*i)+rng.uniform(-.055,.055)
            foot = (.52 if red else .12)+rng.uniform(-.035,.035)
            knee = (x+rng.uniform(-.13,.13),y,foot+.12)
            scaled_knee = (knee[0],knee[1],knee[2]*height_scale)
            b.rod(f'Stem_{i}',(x,y,0),scaled_knee,.055 if red else .032,wood,sides=7)
            for j in range(3):
                a = j*tau/3+rng.random()
                b.rod(f'Stem_fork_{i}_{j}',scaled_knee,(x+.28*cos(a),y+.26*sin(a),cz*height_scale),
                      .034 if red else .021,wood,sides=5)
            # Each stock has its own rounded crown and a separate scalloped edge.
            radius_x = step*(.50 if i in (0,n-1) else .74)
            canopy(i,x,y,cz,radius_x,(.75 if red else .59)*rng.uniform(.85,1.13),
                   cz-foot,top-cz,148 if red else 112,red and i%4!=2)
    batches.emit(b,height_scale)
