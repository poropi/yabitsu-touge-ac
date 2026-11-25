"""北原試験版の舗装・擁壁・下草と、描画に使わない部品の整理。"""
from collections import defaultdict
from io import BytesIO
import struct

import numpy as np
from PIL import Image
import shapely
from shapely.geometry import LineString

from . import kn5, kn5_patch
from .kitahara_k02_plants import UV, _crown, _ground_cover
from .kitahara_k02_scene import START
from .kitahara_k02_surface import _add
from .manifest import Manifest

RIGHT_WALLS = ("wall_east_between", "wall_east_bridge_end", "wall_east_yard_end")
STRIPES = (29731.1, 29808.3, 2.65, .76)


def picture(flat, name):
    a, b = flat.texture_ranges[name]
    with Image.open(BytesIO(flat.data[a:b])) as img:
        return img.convert("RGBA")


def tint(img, gain, lift):
    rgba = np.array(img)
    rgba[:, :, :3] = np.clip(rgba[:, :, :3] * gain + lift, 0, 255)
    return Image.fromarray(rgba)


def write_model(path, flat, edits, *, additions=None, textures=None, materials=()):
    """Keep all untouched bytes, adding material variants only to the selected model."""
    textures = textures or {}
    additions = additions or {}
    if not textures and not materials:
        flat.patch(path, edits, additions=additions)
        kn5_patch.verify_patch(flat, path, edits, additions=additions)
        return
    o = kn5._Out()
    o.raw(flat.data[:10])
    names = dict.fromkeys([*flat.textures, *textures])
    o.pack("i", len(names))
    for name in names:
        data = textures.get(name)
        if data is None:
            a, b = flat.texture_ranges[name]
            data = flat.data[a:b]
        o.pack("i", 1)
        o.string(name)
        o.pack("i", len(data))
        o.raw(data)
    o.pack("i", len(flat.materials) + len(materials))
    a, b = flat.material_ranges[0][0], flat.material_ranges[-1][1]
    o.raw(flat.data[a:b])
    for data in materials:
        o.raw(data)
    o.raw(flat.data[b:flat.count_at])
    o.pack("i", len(flat.nodes) + len(additions) - sum(not v for v in edits.values()))
    o.raw(flat.data[flat.count_at+4:flat.children_at])
    with path.open("wb") as out:
        out.write(o.b.getvalue())
        for node in flat.nodes.values():
            out.write(edits[node.name] if node.name in edits else flat.raw(node))
        for data in additions.values():
            out.write(data)
    with kn5_patch.open_flat(path) as saved:
        assert list(saved.nodes) == [n for n in flat.nodes if edits.get(n, True)] + list(additions)
        assert all(saved.raw(n) == (edits[n.name] if n.name in edits else flat.raw(flat.nodes[n.name]))
                   for n in saved.nodes.values() if n.name not in additions)


def new_wall_materials(flat, objects, edits):
    textures, materials, variants = {}, [], {}
    for ident in (*RIGHT_WALLS, "wall_junction_front"):
        front = ident == "wall_junction_front"
        for name in objects[ident]:
            node = flat.nodes[name]
            tex = flat.diffuse_textures[node.material]
            if tex not in ("k04_img_21.dds", "k04_img_22.dds", "k04_img_23.dds"):
                continue
            variant = (tex, front)
            if variant not in variants:
                new_tex = f"k05_{tex}"
                gain = (1.55, 1.36, 1.15) if front else (1.53, 1.49, 1.31)
                lift = (14, 13, 10) if front else (13, 15, 13)
                textures[new_tex] = kn5.dds_bytes(tint(picture(flat, tex), gain, lift))
                a, b = flat.material_ranges[node.material]
                r = kn5._In(flat.data[a:b])
                r.string()
                o = kn5._Out()
                o.string(f"k05_wall_{len(variants)}")
                token = struct.pack("<i", len(tex)) + tex.encode()
                replace = struct.pack("<i", len(new_tex)) + new_tex.encode()
                o.raw(r.d[r.p:].replace(token, replace))
                variants[variant] = len(flat.materials) + len(materials)
                materials.append(o.b.getvalue())
            payload = bytearray(edits[name] if name in edits else flat.raw(node))
            struct.pack_into("<i", payload, len(payload)-33, variants[variant])
            edits[name] = bytes(payload)
    return textures, materials


def lighten_textures(flat):
    # Retain alpha-tested foliage and normal maps in their original format.
    selected = {}
    locked = set(flat.normal_textures)
    locked.update(n for n, alpha in zip(flat.diffuse_textures, flat.alpha_tested) if alpha)
    for name in flat.textures:
        if name in locked or not name.startswith("k04_img_"):
            continue
        a, b = flat.texture_ranges[name]
        if b - a < 2**20:
            continue
        img = picture(flat, name)
        if img.getchannel("A").getextrema() == (255, 255):
            selected[name] = kn5.dds_bytes(img, pixel_format="DXT1")
    return selected


def mesh_payload(name, xyz, faces, uv, material, *, lod_out=0.):
    pos = xyz @ kn5.C.T
    uv = uv.copy()
    uv[:, 1] = 1. - uv[:, 1]
    normal = kn5._normals(pos, faces)
    tangent = kn5._tangents(pos, uv, normal, faces)
    out = kn5._Out()
    kn5._write_mesh(out, name, pos, normal, uv, tangent, faces, material, True,
                    cast_shadows=False, lod_out=lod_out)
    return out.b.getvalue()


def pavement(flat, original, placement, temporary):
    edits = {n: b"" for n in flat.nodes if n.startswith("LINES_k02_green_")}
    texture_key = flat.diffuse_textures[flat.materials.index("k02_deck")]
    asphalt = picture(original, "asphalt.dds")
    textures = {texture_key: kn5.dds_bytes(tint(asphalt, 1.10, (2, 2, 2)))}
    manifest = Manifest(temporary / "stripes")
    first, last, pitch, length = STRIPES
    starts = np.arange(first, last, pitch)
    surface = placement.surface
    for i, s in enumerate(starts):
        strip = placement.layout.ribbon(s, s+length, -3.11, -.13, step=.24)
        _add(manifest, f"LINES_k05_green_{i:02}", strip,
             lambda x, y: surface.road_z(np.column_stack([x, y])),
             "green", cell=.75, lift=.016, uv_scale=4.)
    additions = {}
    mat = flat.materials.index("k02_green")
    for name, info in manifest.meshes.items():
        with np.load(manifest.root / info["file"]) as arrays:
            additions[name] = mesh_payload(name, arrays["verts"], kn5._triangles(arrays["faces"]), arrays["uvs"], mat)
    return edits, additions, textures, starts.tolist()


def front_zone(layout):
    return layout.north_wall.buffer(9.4, single_sided=True)


def replace_front_row(flat, layout):
    removed = {}
    zone = front_zone(layout)
    edits = {}
    for n, node in flat.nodes.items():
        if not n.startswith("k02_plants_"):
            continue
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        erase = shapely.intersects_xy(zone, *xyz[f, :2].mean(1).T)
        if erase.any():
            edits[n] = kn5_patch.indices_payload(flat, node, f[~erase])
            removed[n] = int(erase.sum())
    return edits, removed


def add_plants(flat, placement, profiles, protected):
    layout = placement.layout
    rng = np.random.default_rng(50529)
    batches = defaultdict(list)
    contacts, roots = [], []
    wall = layout.north_wall

    def add(xy, height, radius, grass, tree=False):
        def floor(x, y):
            return placement.floor(x, y)
        ground = floor(*xy)[0]
        if not np.isfinite(ground):
            return
        if tree:
            parts, feet = _crown(xy, ground, height, radius, rng, floor, distant=True)
        else:
            parts, feet = _ground_cover(xy, height, radius, rng, floor, grass)
        points = np.array([v for cards in parts.values() for card in cards for v in card])
        if not len(points):
            return
        xy_all = shapely.points(points[:, :2])
        if (not layout.on_or_after_start(points[:, :2]).all() or
                shapely.intersects(protected, xy_all).any() or
                shapely.intersects(placement.carriageway.buffer(.2), xy_all).any()):
            return
        station = layout.coordinates(xy)[0][0]
        for mat, cards in parts.items():
            if tree or grass:
                use = cards
            elif mat == "m10_ref_forest_sprig":
                use = cards[::2]
            else:
                use = cards[:1]
            batches[int((station-START)//25), mat].extend(use)
        contacts.extend(feet)
        roots.append([*xy, height])

    # The photo shows several distinct colonies of tall grasses and young
    # shrubs between the low white rail and the green net.
    for a, b in ((.7, 16.0), (18.5, 35.), (37., 53.), (55., 75.), (78., 103.)):
        for near, far, count in ((1.45, 2.65, 20), (2.8, 4.2, 11), (4.45, 7.2, 5)):
            for u, depth in zip(rng.uniform(a, b, count), rng.uniform(near, far, count)):
                xy = np.asarray(wall.interpolate(u).coords[0])
                tangent = np.asarray(wall.interpolate(u+.08).coords[0]) - xy
                normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
                add(xy+normal*depth, rng.uniform(1.38, 2.25) if near<3. else rng.uniform(2.0, 3.5),
                    rng.uniform(.46, .90) if near<3. else rng.uniform(.74, 1.50),
                    near < 3. and rng.random() < .79, near > 4. and rng.random() < .31)

    # The near crest has lower ground cover. A darker shrub layer sits uphill
    # in the cuts where the driver's view can pass between existing trees.
    for ident in ("wall_west_between", "wall_west_after", "wall_west_middle", "wall_west_end", *RIGHT_WALLS):
        profile = profiles[ident]
        xy = np.asarray(profile["line"])[:, :2] + layout.offset_point(ident)
        line = LineString(xy)
        side = 1 if profile["side"] == "L" else -1
        for offset, pitch in ((1.09, 2.0), (2.6, 2.5), (5.0, 3.8)):
            if ident == "wall_west_end" and offset == 5.0:
                continue
            for u in np.arange(.9, line.length-.5, pitch):
                if rng.random() < .20:
                    continue
                u = np.clip(u+rng.uniform(-.55,.55), .1, line.length-.12)
                foot = np.array(line.interpolate(u).coords[0])
                tangent = np.array(line.interpolate(u+.10).coords[0]) - foot
                normal = side * np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
                add(foot+normal*(offset+rng.uniform(-.25,.36)), rng.uniform(.64,1.48)+offset*.12,
                    rng.uniform(.47,.97), offset < 2. and rng.random() < .74)

    additions = {}
    for (batch, material), cards in sorted(batches.items()):
        name = f"k05_undergrowth_{batch:02}_{material}"
        xyz = np.asarray(cards).reshape(-1, 3)
        uv = np.tile(UV, (len(cards), 1))
        faces = kn5._triangles(np.arange(len(xyz)).reshape(-1, 4))
        mat = flat.materials.index(material)
        for label, triangles in ((name, faces), (name+"_back", faces[:, ::-1])):
            if label.endswith("_back") and not flat.alpha_tested[mat]:
                continue
            additions[label] = mesh_payload(label, xyz, triangles, uv, mat, lod_out=145.)
    return additions, np.asarray(contacts).reshape(-1, 3), len(roots)


def invisible_faces(flat, placement, objects, edits):
    result = defaultdict(int)
    for ident, names in objects.items():
        if not ident.startswith(("mill_", "kh_")):
            continue
        for name in names:
            if name in edits:
                continue
            node = flat.nodes[name]
            v, f = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(v)
            if not placement.layout.on_or_after_start(xyz[np.unique(f), :2]).all():
                continue
            ground = placement.floor(*xyz[:, :2].T)
            triangles = xyz[f]
            mid = triangles.mean(1)
            below = placement.floor(*mid[:, :2].T) - mid[:, 2]
            buried = (xyz[:, 2] < ground - .14)[f].all(1) & (below > .14)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            # Keep exterior building faces and the open underside of the stilt shed.
            bottom = (normals[:, 2] < -.97*lengths) & (triangles[:, :, 2].max(1) < xyz[:, 2].min() + .12)
            if ident == "mill_stilt_shed":
                bottom[:] = False
            removed = buried | bottom
            if removed.any() and not removed.all():
                edits[name] = kn5_patch.indices_payload(flat, node, f[~removed])
                result["地下"] += int(buried.sum())
                result["建物底面"] += int((bottom & ~buried).sum())
    return dict(result)
