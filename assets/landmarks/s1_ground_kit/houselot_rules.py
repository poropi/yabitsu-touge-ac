"""G02c 住宅敷地。距離は m、座標は G01 の Blender XY。Shapely 2.1 以上。

build_layout(G01敷地, 敷地側の道路端の線, 建物外周の列, seed=地物ID)。
道路端を取得できない試作では中心線からも前後の向きを求められる。
建物投影を除く全地面を重ならない Polygon に分解する。実際の筆界がないため、
建物中心の近接領域を一敷地と仮定。道路と建物の間に車庫を取り、側方に庭と砂利帯を取る。
道路舗装・歩道などの確定領域は、呼び出し時に敷地ポリゴンから引いておく。
patch.uv(x,y) は Blender の UV。DDS は textures/houselot_{kind}_{color,normal}.dds。
地図の建物とゲーム内の屋根にずれがある場合は footprint_base(敷地, 建物外周の列) の
無植栽の基礎地面も対象にする。どちらも既存の車道・建物の描画面には適用しない。
各地形三角面を切り出すときは surface_on_grade(patch.kind, 地面の傾斜角度) で材質を確定。
ACへの変換でVを1回だけ反転。凹凸はDirectX法線。植え込みは terrain_z(x,y) に接地させる。
"""
from dataclasses import dataclass
import math
import random
from typing import NamedTuple

from shapely import MultiPoint, Point, box, union_all, voronoi_polygons
from shapely.affinity import affine_transform


TILE_M = 12.
KINDS = ("concrete", "asphalt", "gravel", "lawn", "soil")


def surface_on_grade(kind, slope_deg):
    """水平からの実面の傾斜角（度）。20°以上の車庫・砂利割付を同じUVの法面に替える。"""
    if kind in ("concrete", "asphalt", "gravel") and abs(slope_deg) >= 20:
        return "bank"
    return kind


@dataclass
class Patch:
    kind: str
    geometry: object
    origin: tuple
    depth_axis: tuple
    phase: tuple

    def uv(self, x, y):
        """u が道路から建物の向き。スカラー、NumPy配列のどちらも可。"""
        dx, dy = x - self.origin[0], y - self.origin[1]
        a, b = self.depth_axis
        return ((a*dx + b*dy) / TILE_M + self.phase[0],
                (-b*dx + a*dy) / TILE_M + self.phase[1])


class Shrub(NamedTuple):
    x: float
    y: float
    height: float
    radius: float
    seed: int


def polygons(g):
    if g.is_empty:
        return
    if g.geom_type == "Polygon":
        if g.area > 1e-8:
            yield g
    elif g.geom_type in ("GeometryCollection", "MultiPolygon"):
        for part in g.geoms:
            yield from polygons(part)


def footprint_base(parcel, buildings):
    """屋根の下に当たる01地面。モデルとの位置ずれで見える部分も砂利か法面になる。"""
    roofs = union_all([roof for roof in buildings if parcel.intersects(roof)])
    return [Patch("gravel", poly, (0., 0.), (1., 0.), (0., 0.))
            for poly in polygons(parcel.intersection(roofs))]


def split_area(g, axis, fraction):
    """指定面積の手前側を直線で切る。階段状の外周・穴も保持する。"""
    x0, y0, x1, y1 = g.bounds
    low, high = ((x0, x1), (y0, y1))[axis]
    target = g.area * fraction
    for _ in range(15):
        m = (low + high) / 2
        half = box(x0-1, y0-1, m if axis == 0 else x1+1, m if axis == 1 else y1+1)
        left = g.intersection(half)
        if left.area < target:
            low = m
        else:
            high = m
    return left, g.difference(half)


def _sites(parcel, buildings):
    # 近隣の屋根と隣家の中間を推定境界とする。建物情報の空白では約16m間隔で敷地を仮定。
    sites = []
    for roof in buildings:
        if roof.area >= 8 and roof.distance(parcel) < 12:
            sites.append(roof.representative_point())
    x0, y0, x1, y1 = parcel.bounds
    for i in range(math.floor(x0 / 16), math.ceil(x1 / 16)):
        for j in range(math.floor(y0 / 16), math.ceil(y1 / 16)):
            center = Point(16*i+8, 16*j+8)
            if center.distance(parcel) > 5:
                continue
            if not any(center.distance(p) < 17.5 for p in sites):
                sites.append(center)
    if not sites:
        sites.append(parcel.representative_point())
    return sorted({(round(p.x, 4), round(p.y, 4)) for p in sites})


def build_layout(parcel, road, buildings, seed=0):
    """同じ地物・seedから常に同じ地表区画と植え込みを返す。穴や離れた島を許す。"""
    buildings = [b for b in buildings if not b.is_empty and b.distance(parcel) < 18]
    visible = parcel.difference(union_all(buildings)) if buildings else parcel
    if visible.is_empty:
        return [], []
    sites = _sites(visible, buildings)
    if len(sites) == 1:
        cells = [visible]
    else:
        cells = voronoi_polygons(MultiPoint(sites), extend_to=visible.envelope,
                                 ordered=True).geoms
    patches, shrubs = [], []
    for anchor, domain in zip(sites, cells):
        cell = visible.intersection(domain)
        if cell.area < 1e-8:
            continue
        p = Point(anchor)
        station = road.project(p)
        r = road.interpolate(station)
        # 道路の局所接線に直交させる。道の端点でもその先に向かって車庫を傾けない。
        l = road.interpolate(max(0., station-2.5))
        h = road.interpolate(min(road.length, station+2.5))
        tx, ty = h.x-l.x, h.y-l.y
        norm = max(math.hypot(tx,ty), 1e-8)
        a,b = ty/norm, -tx/norm
        if (p.x-r.x)*a+(p.y-r.y)*b < 0:
            a,b = -a,-b
        ox,oy = anchor
        local = affine_transform(cell, [a,b,-b,a,-a*ox-b*oy,b*ox-a*oy])
        rng = random.Random(f"G02c/{seed}/{anchor}")
        front_share = rng.uniform(.48, .58)
        pave_share = rng.uniform(.40, .46)
        gravel_share = rng.uniform(.185, .22)
        soil_share = rng.uniform(.034, .065)
        front, back = split_area(local, 0, front_share)
        right = rng.choice((False, True))
        # 片側に生け垣の根元になる庭を道まで通し、他方は前面いっぱいを乗り入れ口にする。
        if right:
            front_garden, pave = split_area(front, 1, 1-pave_share/front_share)
        else:
            pave, front_garden = split_area(front, 1, pave_share/front_share)
        if right:
            back_garden, gravel = split_area(back, 1, 1-gravel_share/(1-front_share))
        else:
            gravel, back_garden = split_area(back, 1, gravel_share/(1-front_share))
        lawn, bed = split_area(back_garden, 0, 1-soil_share/(1-front_share-gravel_share))
        garden = union_all([lawn, front_garden])
        surface = "asphalt" if rng.random() < .31 else "concrete"
        for kind, area in ((surface,pave),("gravel",gravel),("lawn",garden),("soil",bed)):
            phase = (rng.random(), rng.random())
            world = affine_transform(area, [a,-b,b,a,ox,oy])
            for part in polygons(world):
                patches.append(Patch(kind,part,anchor,(a,b),phase))
        # 葉の半径分を後退させてから配置するので、舗装や屋根にかからない。
        # ごく狭い地物に1株ずつ置くと面積当たりの三角形が膨らむため、最小面積を設ける。
        for planting, density, flowerbed in ((front_garden,.15,False),(lawn,.033,False),(bed,.12,True)):
            if planting.area < 4:
                continue
            count = min(6, int(planting.area*density + rng.random()))
            points = []
            for _ in range(count):
                radius = rng.uniform(.22,.34) if flowerbed else rng.uniform(.44,.78)
                inner = planting.buffer(-radius, quad_segs=3)
                if inner.is_empty:
                    continue
                x0,y0,x1,y1 = inner.bounds
                for _ in range(32):
                    u,v = rng.uniform(x0,x1),rng.uniform(y0,y1)
                    if inner.covers(Point(u,v)) and all(math.hypot(u-px,v-py) > .85*(radius+pr)
                                                       for px,py,pr in points):
                        points.append((u,v,radius))
                        height = rng.uniform(.50,.62) if flowerbed else rng.uniform(.54,1.14)
                        variant = rng.randrange(1,2**31)
                        shrubs.append(Shrub(ox+a*u-b*v, oy+b*u+a*v, height, radius,
                                            -variant if flowerbed else variant))
                        break
    return patches, shrubs


def sample_layout():
    from shapely import LineString
    # 試験区画は道路端から建物正面まで。屋根の内側には見本の面積を取らない。
    buildings = [box(16,y-4.3,23,y+4.3) for y in (-12,3.5,21,36)]
    return build_layout(box(0,-20,16,44), LineString([(0,-35),(0,60)]), buildings, 101)
