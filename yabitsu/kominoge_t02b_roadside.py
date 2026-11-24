"""小蓑毛の標識・支柱・電線と、写真から読める下りの白い標示。"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely
from shapely.geometry import Point, Polygon

from . import config, dress_mountain, dress_parts, landmarks, s1_roadside, textures
from .house_kit import Parts
from .town import grid_drape
from .town_objects import _prism

SIGN_METAL = "t02b_sign_metal"
SIGN_POST = "t02b_sign_post"
CIRCLE = np.c_[.5 + .5*np.cos(np.linspace(0, 2*np.pi, 48, endpoint=False)),
               .5 + .5*np.sin(np.linspace(0, 2*np.pi, 48, endpoint=False))]
RECTANGLE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
DIAMOND = np.array([[.5, 0], [1, .5], [.5, 1], [0, .5]])
HEXAGON = np.array([[.24, 0], [.76, 0], [1, .5], [.76, 1], [.24, 1], [0, .5]])
LEFT_ARROW = [(48, 127), (208, 41), (191, 93), (466, 93), (466, 162), (191, 162), (208, 213)]


def center_text(draw, position, label, size, fill, font="gothic_bold"):
    draw.text(position, label, font=ImageFont.truetype(config.font_file(font), size),
              fill=fill, anchor="mm")


def curved_arrow(draw, cx, top, size):
    shape = [(0,1), (-.01,.90), (-.10,.80), (-.12,.68), (-.06,.59), (.10,.52),
             (.18,.44), (.17,.36), (.12,.29), (.07,.20)]
    points = [(cx+x*size, top+y*size) for x,y in shape]
    width = round(.105*size)
    draw.line(points, fill="#191b18", width=width, joint="curve")
    draw.polygon([(cx+.048*size, top+.03*size), (cx-.065*size, top+.25*size),
                  (cx+.229*size, top+.205*size)], fill="#191b18")


def signs():
    red = Image.new("RGB", (512, 512), "#d82b26")
    p = ImageDraw.Draw(red)
    p.ellipse((4, 4, 508, 508), outline="#f2eddd", width=9)
    p.rectangle((43, 205, 468, 306), fill="#f3f1e8")
    yield "no_entry", red

    for side in ("left", "right"):
        blue = Image.new("RGB", (512, 256), "#2269aa")
        p = ImageDraw.Draw(blue)
        p.rounded_rectangle((9, 9, 503, 247), radius=17, outline="#e6e7df", width=8)
        p.polygon([(512-x if side == "right" else x, y) for x,y in LEFT_ARROW], fill="#eeeadd")
        yield side, blue

    start = Image.new("RGB", (512, 145), "#ede9d6")
    p = ImageDraw.Draw(start)
    p.rounded_rectangle((6, 6, 505, 138), radius=12, outline="#7a795f", width=5)
    center_text(p, (256, 72), "ここから", 102, "#282923")
    yield "start", start

    east = Image.new("RGB", (512, 150), "#ece6ce")
    p = ImageDraw.Draw(east)
    p.rounded_rectangle((6, 6, 505, 143), radius=12, outline="#918c71", width=5)
    p.polygon([(512 - x, int(y*.47 + 14)) for x,y in LEFT_ARROW], fill="#aa523e")
    yield "east_plate", east

    route = Image.new("RGB", (512, 512), "#115992")
    p = ImageDraw.Draw(route)
    p.polygon([tuple(v) for v in HEXAGON*475 + 18], outline="#e7e7d6", width=10)
    center_text(p, (256, 86), "県　道", 68, "#f0eedc")
    center_text(p, (256, 249), "70", 226, "#f0eedc", "arial_bold")
    center_text(p, (256, 426), "神奈川", 61, "#f0eedc")
    yield "route", route

    locality = Image.new("RGB", (440, 260), "#e6e6d9")
    p = ImageDraw.Draw(locality)
    p.rounded_rectangle((8, 8, 431, 251), radius=13, outline="#757b75", width=5)
    center_text(p, (220, 78), "秦野市", 92, "#292f2a")
    center_text(p, (220, 184), "小蓑毛", 92, "#292f2a")
    yield "locality", locality

    warning = Image.new("RGB", (512, 512), "#e7ad26")
    p = ImageDraw.Draw(warning)
    p.polygon([tuple(v) for v in (DIAMOND*470+21)], outline="#272920", width=12)
    curved_arrow(p, 252, 75, 380)
    yield "curves", warning

    supplementary = Image.new("RGB", (300, 385), "#f0eabe")
    p = ImageDraw.Draw(supplementary)
    p.rectangle((0, 0, 300, 113), fill="#dab33f")
    center_text(p, (150, 56), "注意!!", 68, "#42391b")
    for x, line in ((205, "事故"), (93, "多し")):
        for row, c in enumerate(line):
            center_text(p, (x, 179 + row*115), c, 96, "#204474")
    yield "curves_plate", supplementary

    slow = Image.new("RGB", (360, 510), "#ecebdc")
    p = ImageDraw.Draw(slow)
    p.rectangle((120, 0, 239, 510), fill="#e1ba3e")
    for x, line in ((61, "速度落とせ"), (301, "カーブ連続")):
        for row, c in enumerate(line):
            center_text(p, (x, 64+77*row), c, 65, "#b23123")
        center_text(p, (x, 463), "!!", 73, "#24251f", "arial_bold")
    p.rounded_rectangle((137, 99, 221, 149), radius=16, fill="#25241e")
    p.polygon([(141, 114), (154, 85), (202, 85), (219, 116)], fill="#25241e")
    p.polygon([(151, 111), (159, 92), (198, 92), (208, 111)], fill="#e1ba3e")
    p.ellipse((139, 137, 160, 160), fill="#25241e")
    p.ellipse((201, 137, 222, 160), fill="#25241e")
    curved_arrow(p, 175, 230, 206)
    yield "slow", slow

    # A matte, distorted impression of sky, verge and lane on the convex plate.
    im = Image.new("RGB", (512, 512), "#a2b7c0")
    p = ImageDraw.Draw(im)
    p.polygon([(0, 263), (123, 191), (271, 187), (512, 220), (512, 512), (0, 512)], fill="#8a946f")
    p.polygon([(227, 232), (276, 222), (347, 302), (459, 512), (30, 512), (171, 351)], fill="#686b6b")
    p.line([(256, 229), (264, 282), (268, 342), (246, 512)], fill="#b7aa7e", width=5)
    p.arc((3, 3, 509, 509), 0, 360, fill="#8a9090", width=14)
    yield "mirror", im


def board(parts, xy, z, bearing, width, height, shape, picture, *, depth=.025, bulge=0., rim=SIGN_METAL):
    bearing = np.radians(bearing)
    normal = np.array([np.sin(bearing), np.cos(bearing), 0])
    right = np.array([-normal[1], normal[0], 0])
    origin = np.r_[xy, z]
    face = origin + (shape[:, 0]-.5)[:,None]*right*width + np.c_[np.zeros((len(shape),2)), (shape[:,1]-.5)*height]
    back = face - depth*normal
    for i,j in zip(range(len(shape)), np.roll(np.arange(len(shape)), -1), strict=True):
        parts.quad(rim, [face[j], face[i], back[i], back[j]], np.array([[0,0], [1,0], [1,1], [0,1]]))
        parts.tri(SIGN_METAL, [origin-depth*normal, back[j], back[i]], [[.5,.5], shape[j], shape[i]])
        parts.tri(f"t02b_sign_{picture}", [origin+bulge*normal, face[i], face[j]],
                  [[.5,.5], shape[i], shape[j]])


def place_signs(supports, bases, *, only=None):
    parts = Parts()
    poles = []
    for name, top, radius in (("entry_south", 2.60, .034), ("entry_north", 2.60, .034),
                              ("route", 6.45, .081), ("slow", 1.38, .028), ("mirror", 2.01, .045),
                              ("curves", 2.48, .035), ("entry_east", 2.13, .035)):
        if only is not None and name != only:
            continue
        xy = np.asarray(supports[name]["xy"])
        z = bases[name]
        bearing = supports[name]["bearing"]
        right = np.array([-np.cos(np.radians(bearing)), np.sin(np.radians(bearing))])
        poles.append((f"1WALL_t02b_{name}_post", *_prism(xy, radius, z-.25, z+top, 10), SIGN_POST, True))
        if name.startswith("entry_") and name != "entry_east":
            parts.cyl(SIGN_METAL, np.r_[xy-right*.43,z+2.43], np.r_[xy+right*.45,z+2.43], .022, seg=6)
            board(parts, xy+right*.41, z+2.42, bearing, .60, .60, CIRCLE, "no_entry")
            board(parts, xy-right*.36, z+2.53, bearing, .60, .30, RECTANGLE, "left")
            board(parts, xy-right*.36, z+2.27, bearing, .43, .14, RECTANGLE, "start")
        elif name == "route":
            outward = np.array([np.sin(np.radians(bearing)), np.cos(np.radians(bearing))])
            board(parts, xy+outward*.094, z+3.02, bearing, .45, .45, HEXAGON, "route")
            board(parts, xy+outward*.094, z+2.70, bearing, .36, .17, RECTANGLE, "locality")
            parts.cyl(SIGN_METAL, np.r_[xy,z+6.37], np.r_[xy+outward*.42,z+6.52], .027, seg=6)
            parts.cyl(SIGN_METAL, np.r_[xy+outward*.36,z+6.51], np.r_[xy+outward*.64,z+6.51], .055, seg=9)
        elif name == "slow":
            board(parts, xy, z+1.29, bearing, .70, 1.05, RECTANGLE, "slow", depth=.024)
        elif name == "mirror":
            board(parts, xy, z+1.93, bearing, .62, .62, CIRCLE, "mirror", depth=.085,
                  bulge=.065, rim="t02b_mirror_rim")
        elif name == "curves":
            board(parts, xy, z+2.32, bearing, .45*np.sqrt(2), .45*np.sqrt(2), DIAMOND, "curves")
            board(parts, xy, z+1.27, bearing, .23, .30, RECTANGLE, "curves_plate")
        else:
            board(parts, xy, z+1.99, bearing, .60, .30, RECTANGLE, "right")
            board(parts, xy, z+1.73, bearing, .44, .13, RECTANGLE, "east_plate")
    return poles + parts.items("t02b_signs", "")


def utility(supports, bases):
    coordinates = {name: [*support["xy"], bases[name]] for name, support in supports.items()
                   if name.startswith("utility_")}
    order = ["utility_east_north", "utility_east_south", "utility_south"]
    parts = landmarks.load("r70_utility_pole", "concrete")
    transformer = landmarks.load("r70_utility_pole", "concrete_transformer")
    west = "utility_west"
    for middle, neighbor in zip([*order, west], [order[1], order[0], order[1], order[0]], strict=True):
        xy = coordinates[middle]
        pos, f, uv = dress_mountain.r70_pole_mesh([xy, coordinates[neighbor]],
                                                  transformer if middle == order[1] else parts)
        size = len(pos)//2
        v = pos[:size]
        f = f[:len(f)//2]
        yield f"t02b_{middle}", v, f, uv[:size], ("t02b_transformer" if middle == order[1] else "t02b_concrete_pole"), True
        yield (f"1WALL_t02b_{middle}_contact", *_prism(xy[:2], .18, xy[2]-.27, xy[2]+3.2, 10),
               "t02b_concrete_pole", False)
    for i, pair in enumerate((order, [west, order[0]])):
        network = [coordinates[n] for n in pair]
        yield f"t02b_wires_power_{i}", *dress_parts.wire_mesh(network, n_wires=3, top=9.66, sag=.87,
                                                            width=.021, steps=16), "t02b_wire", True
        yield f"t02b_wires_phone_{i}", *dress_parts.wire_mesh(network, n_wires=4, top=7.61, sag=1.11,
                                                            width=.028, steps=16), "t02b_wire", True


def marking_image(character):
    image = Image.new("L", (384, 384))
    draw = ImageDraw.Draw(image)
    if character == "forward_bent":
        draw.polygon([(40, 347), (264, 347), (264, 69), (240, 69), (285, 2),
                      (332, 69), (308, 69), (308, 376), (40, 376)], fill=255)
    elif character == "forward_edge":
        draw.polygon([(144, 376), (134, 194), (184, 13), (239, 200), (242, 376)], fill=255)
    else:
        center_text(draw, (191, 191), character, 315, 255, "gothic")
    rng = np.random.default_rng(108)
    noise = textures.periodic_noise(384, 5, rng)
    coarse = textures.periodic_noise(384, 23, rng)
    damage = (noise + .55*coarse) > 1.05
    alpha = np.asarray(image)
    rgb = np.full((384, 384, 4), [230, 228, 211, 255], dtype=np.uint8)
    rgb[..., 3] = np.where(damage, alpha//10, alpha)
    return Image.fromarray(rgb).resize((512, 512), Image.Resampling.BICUBIC)


def road_paint(split, spec):
    line = split.drive_section(-1)
    start, end = split.end_rows
    rows = slice(start, end+1)
    y_order = np.argsort(line.y[rows])
    corridor = split.carriageway.difference(shapely.union_all([*split.hatches, split.red])).buffer(-.09)
    labels = [(f"letter_{i}", c, y, length, 1.62, 0.) for i,(c,(y,length)) in enumerate(spec["down_mid.png"].items())]
    for key, arrow in spec["down_far.png"].items():
        a,b = arrow["northings"]
        labels.append((key, key, (a+b)/2, a-b, arrow["width"], .60 if key == "forward_edge" else .17))
    for name, glyph, y, length, width, offset in labels:
        # Use the same center and direction that the finished trial's down lane follows.
        i = start + np.argmin(abs(line.y[rows]-y))
        x = np.interp(y, line.y[rows][y_order], line.x[rows][y_order])
        near = np.array([np.cos(line.heading[i]), np.sin(line.heading[i])])
        right = np.array([-near[1], near[0]])
        center = np.array([x,y]) + offset*right
        corners = np.array([center+a*width*right+b*length*near for a,b in RECTANGLE-.5])
        footprint = Polygon(corners).intersection(corridor)
        if footprint.area < width*length*.68:
            raise ValueError(f"下りの白い標示が車線内に収まりません: {glyph} {footprint.area/(width*length):.2f}")
        for j, (v,f,_) in enumerate(grid_drape(footprint, split.ground.z, .013, cell=.38)):
            local = v[:,:2]-center
            uv = np.c_[.5+local@right/width, .5-local@near/length]
            yield f"t02b_paint_{name}_{j}", (v, f, uv), glyph


def support_bases(track, split, terrain, supports, files):
    points = np.array([entry["xy"] for entry in supports.values()])
    neighborhoods = s1_roadside.read_ground(track, files, points, radius=.5)
    out, report = {}, {}
    for (name, info), p, nearby in zip(supports.items(), points, neighborhoods, strict=True):
        footprint = Point(p).buffer(.205 if name.startswith("utility_") else .095)
        road_distance = footprint.distance(split.carriageway)
        wall_distance = footprint.distance(terrain.face)
        on_island = name in {"entry_south", "entry_north", "route", "slow", "mirror"}
        if road_distance <= 0 or wall_distance <= 0 or (on_island and not split.island.contains(footprint)):
            raise ValueError(f"柱が車道か石積みに干渉、または島の外に出ています: {name} {p}")
        from .branches import ISLAND_H
        if on_island:
            z = float(split.ground.z(*p)[0] + ISLAND_H)
            support = "島"
        else:
            eligible = [patch for patch in nearby if not patch.wall and not patch.carriageway]
            z, support = s1_roadside.highest_ground(eligible, p)
            for patch in nearby:
                if patch.carriageway:
                    tri = patch.triangles[:, :, :2]
                    if shapely.intersects(shapely.polygons(tri), footprint).any():
                        raise ValueError(f"柱が車道に干渉しています: {name} {patch.source}")
        report[name] = {"xyz_m": [*info["xy"], z], "road_clearance_m": road_distance,
                        "west_wall_clearance_m": wall_distance, "support": support}
        out[name] = z
    return out, report
