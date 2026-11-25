"""蓑毛不動堂。旧汎用家屋をソース面と照合して除き、文化財台帳と秦野市写真から外観を作る。"""
from functools import lru_cache

import numpy as np
import shapely
from PIL import Image, ImageDraw

from . import buildings, house_kit, kn5, kn5_patch
from .kominoge_surround import SOURCE_BUILDINGS, _face_signature, _house_signatures

ID = "osm775820306"
CITY = "https://www.city.hadano.kanagawa.jp/soshiki/4/1019/8/5/3/2/1295.html"
PHOTO = "https://www.city.hadano.kanagawa.jp/material/images/group/20/171026151709_2.jpg"
REGISTER = "https://online.bunka.go.jp/heritages/detail/286306"


@lru_cache(None)
def old_building():
    return next(row for row in buildings.load(SOURCE_BUILDINGS) if row.id == ID)


def remove_old(flat):
    """同一材質の他の建物を保つ。旧家屋は main（上部）と s4（基礎）に分割されている。"""
    parts = buildings.building_meshes([old_building()], lambda x, y: np.zeros_like(x))
    signatures = _house_signatures({ID: parts})
    expected = {"1WALL_bld_facade_siding_E6E1D8_w_trk_00": 16,
                "bld_facade_siding_E6E1D8_w_trk_00": 2, "bld_roofc_9A9A9A_trk_00": 4,
                "1WALL_bld_concrete_trk_00": 16}
    edits, counts = {}, {}
    for name, count in expected.items():
        node = flat.nodes.get(name)
        if node is None:
            continue
        vertices, faces = node.mesh(flat.data)
        match = np.isin(_face_signature(vertices[faces]), signatures[flat.materials[node.material]][0][1])
        if match.sum() != count:
            raise ValueError(f"{ID} {name}: {match.sum()}/{count} 面")
        edits[name] = kn5_patch.indices_payload(flat, node, faces[~match])
        counts[name] = count
    return edits, counts


COLORS = {"plaster": (214, 210, 195), "timber": (70, 51, 42), "copper": (76, 71, 68),
          "vermilion": (129, 54, 40), "brick": (143, 83, 64), "lattice": (48, 44, 39),
          "door": (68, 69, 62)}


def materials(manifest):
    for key, rgb in COLORS.items():
        name = "m06_fudo_" + key
        image = Image.new("RGB", (128, 128), rgb)
        pen = ImageDraw.Draw(image)
        if key == "brick":
            for y in range(0, 128, 16):
                pen.line((0, y, 127, y), (113, 91, 78))
                for x in range(y % 32, 128, 32):
                    pen.line((x, y, x, y + 15), (113, 91, 78))
        if key == "copper":
            for x in (0, 64):
                pen.line((x, 0, x, 127), (91, 85, 80), 2)
                pen.line((x+2, 0, x+2, 127), (58, 54, 53))
        if key == "timber":
            for y in (3, 29, 34, 58, 75, 110, 114):
                pen.line((0, y, 127, y+1), (75, 55, 46))
        if key == "lattice":
            for x in range(0, 128, 14):
                pen.rectangle((x, 0, x+3, 127), (94, 70, 56))
            for y in (21, 70, 113):
                pen.rectangle((0, y, 127, y+3), (88, 65, 55))
        if key == "door":
            pen.rectangle((0, 0, 127, 127), outline=(77, 59, 45), width=5)
            pen.line((64, 0, 64, 127), (77, 59, 45), 4)
            pen.line((0, 57, 128, 57), (88, 72, 55), 4)
        file = name + ".dds"
        (manifest.root / file).write_bytes(kn5.dds_bytes(image))
        manifest.add_material(name, texture=file, two_sided=False)


def add_temple(manifest, layout, ground, group):
    # OSM's entrance projection is on the south-southwest gable. The registry
    # gives three by four bays and 60 m² including the single-bay entrance.
    footprint = old_building().footprint
    center = np.asarray(footprint.centroid.coords[0])
    edge = np.asarray(footprint.exterior.coords)
    long_axis = edge[0] - edge[1]
    long_axis /= np.linalg.norm(long_axis)
    right = np.array([long_axis[1], -long_axis[0]])
    center += long_axis * .5
    xhalf, yhalf = 3.15, 4.15
    xy = lambda x, y: center + x * right + y * long_axis
    plan = np.array([xy(x, y) for x, y in ((-xhalf, -yhalf), (xhalf, -yhalf),
                                             (xhalf, yhalf), (-xhalf, yhalf))])
    # The building follows the intact hillside. Extend the actual walls down to
    # the terrain at each corner rather than adding a stone box underneath it.
    bottom = np.asarray(ground.z(plan)) - .04
    porch = float(ground.z(np.array([xy(0., -6.4)]))[0])
    datum = max(porch + .47, float(bottom.max()) + .06)
    local = lambda x, y, z: np.r_[xy(x, y), datum + z]
    parts = house_kit.Parts()
    def box(mat, a, b, c, d, low, high):
        parts.box(mat, local, a, b, c, d, low, high)
    def face(mat, points, repeats=(1., 1.)):
        u, v = repeats
        fn = parts.tri if len(points) == 3 else parts.quad
        uv = [(0., 0.), (u, 0.), (u/2, v)] if len(points) == 3 else [(0., 0.), (u, 0.), (u, v), (0., v)]
        fn(mat, [local(*p) for p in points], uv)

    corners = [(-xhalf,-yhalf), (xhalf,-yhalf), (xhalf,yhalf), (-xhalf,yhalf)]
    for i, (x, y) in enumerate(corners):
        j = (i + 1) % 4
        bx, by = corners[j]
        face("plaster", [(x,y,bottom[i]-datum), (bx,by,bottom[j]-datum), (bx,by,2.75), (x,y,2.75)])
    for x in (-xhalf, xhalf):
        for y in np.linspace(-yhalf, yhalf, 5):
            box("timber", x-.07,x+.07,y-.08,y+.08,-.05,2.81)
        for height in (.05, 2.13, 2.60):
            box("timber", x-.055,x+.055,-yhalf,yhalf,height,height+.13)
        for y in (-2.15,.15,2.30):
            coords = [(x*1.024,y-.70,.85), (x*1.024,y+.70,.85),
                      (x*1.024,y+.70,1.96), (x*1.024,y-.70,1.96)]
            face("lattice", coords if x>0 else coords[::-1])
    for y in (-yhalf, yhalf):
        for height in (.06,2.12,2.62):
            box("timber",-xhalf,xhalf,y-.065,y+.065,height,height+.14)
    for x in (-1.15, 1.15):
        box("timber",x-.065,x+.065,-yhalf-.07,-yhalf+.07,0,2.65)
        box("timber",x-.115,x+.115,-5.93,-5.71,porch-datum,2.49)
    face("door", [(-1.06,-4.23,.04),(1.06,-4.23,.04),(1.06,-4.23,2.13),(-1.06,-4.23,2.13)])
    for x in (-2.05,2.05):
        face("lattice",[(x-.72,-4.24,.77),(x+.72,-4.24,.77),(x+.72,-4.24,1.86),(x-.72,-4.24,1.86)])
    for i in range(5):
        end = -6.77 + i*.29
        box("brick",-1.20,1.20,end,-4.22,porch-datum-.04,(porch-datum)*(1-(i+1)/5))
    box("vermilion",-1.40,1.40,-5.99,-5.69,2.20,2.46)

    # The lower roof covers all four sides. The two short vertical gables
    # begin above that hip, below the upper pair of gently curved copper slopes.
    x0,y0,x1,y1 = 4.08,5.13,2.64,3.87
    outer = [(-x0,-y0,2.67),(x0,-y0,2.67),(x0,y0,2.67),(-x0,y0,2.67)]
    inner = [(-x1,-y1,3.34),(x1,-y1,3.34),(x1,y1,3.34),(-x1,y1,3.34)]
    for i in range(4):
        j=(i+1)%4
        face("copper",[outer[i],outer[j],inner[j],inner[i]], (7.,2.))
        face("timber",[(outer[i][0],outer[i][1],2.53),(outer[j][0],outer[j][1],2.53),outer[j],outer[i]],(7.,1.))
    for y, sign in ((-y1,-1),(y1,1)):
        pts=[(-x1,y,3.33),(x1,y,3.33),(0,y,5.45)]
        face("lattice",pts if sign<0 else pts[::-1],(4.,2.))
    for sign in (-1,1):
        profile=[(sign*x1,3.33),(sign*1.25,4.32),(0.,5.50)]
        for (a,za),(b,zb) in zip(profile,profile[1:]):
            pts=[(a,-y1-.22,za),(a,y1+.22,za),(b,y1+.22,zb),(b,-y1-.22,zb)]
            face("copper",pts if sign>0 else pts[::-1],(7.,2.))
    box("copper",-.105,.105,-4.19,4.19,5.42,5.58)
    face("copper",[(-1.70,-6.24,2.51),(1.70,-6.24,2.51),(1.70,-4.43,2.96),(-1.70,-4.43,2.96)],(4.,2.))
    box("timber",-1.70,1.70,-6.24,-6.14,2.39,2.51)
    materials(manifest)
    count = 0
    for name, vertices, faces, uv, mat, visible in parts.items("m06_fudo","plaster"):
        if not shapely.covers(layout.scope, shapely.points(vertices[:, :2])).all():
            raise ValueError("不動堂が変更範囲から出ています")
        tri = kn5._triangles(faces)
        manifest.add_mesh(group, name, vertices, tri, uv, "m06_fudo_" + mat, visible)
        count += len(tri)
    return {"old_id": ID, "triangles": count, "registry": REGISTER, "photo": PHOTO,
            "footprint_area_m2": round((2*xhalf)*(2*yhalf)+2.4*2.6,2),
            "estimated": "軒高・勾配・背面・側面の建具・地表高は写真、輪郭、試験版の地形から推定"}
