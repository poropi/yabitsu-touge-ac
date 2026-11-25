"""北原の試験版で、現地写真の歩道端・柵外と斜面に既存の植生を合わせる。"""
from collections import Counter
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import shapely

from . import kn5, kn5_patch
from .kitahara_k02_infra import _mesh_payload, contact_result
from .kitahara_k02_plants import BARK, BRIGHT, GRASS, LEAF, NEEDLES, SPRIG
from .kitahara_k02_scene import MODEL, WORK
from .kitahara_k04_layout import NEW_MODEL, TARGET, fit_height
from .kitahara_k05_finish import write_model
from .kominoge_stage import circle_hits
from .kominoge_t02b_greenery import ground_texture, leaf_picture
from .s1_roadside import read_json


def bank_picture():
    """蓑毛の林床とつるの葉を、繰り返し可能な不透明の地表画像にする。"""
    rng = np.random.default_rng(60606)
    base = ground_texture("forest").convert("RGBA")
    leaves = leaf_picture()
    size = base.width
    for _ in range(225):
        width = int(rng.integers(37, 99))
        patch = leaves.resize((width, width), Image.Resampling.LANCZOS)
        patch = patch.rotate(int(rng.integers(0, 360)), Image.Resampling.BICUBIC)
        x, y = rng.integers(0, size, 2)
        for px in (x, x-size):
            for py in (y, y-size):
                base.alpha_composite(patch, (int(px), int(py)))
    return kn5.dds_bytes(base.convert("RGB"))


def bank_weight(station, lateral):
    """開始の切断面と斜面奥の接線より内側で、草色の濃さを滑らかに戻す。"""
    def smooth(x):
        t = np.clip(x, 0., 1.)
        return t * t * (3. - 2. * t)
    return (smooth((station-29507.5)/8.) * smooth((29898.-station)/7.)
            * smooth((19.2-lateral)/5.7) * smooth((lateral-3.6)/1.3))


def add_bank_material(flat, index, label, texture):
    a, b = flat.material_ranges[index]
    r = kn5._In(flat.data[a:b])
    r.string()
    writer = kn5._Out()
    writer.string(label)
    old = flat.diffuse_textures[index].encode()
    new = texture.encode()
    writer.raw(r.d[r.p:].replace(struct.pack("<i", len(old))+old, struct.pack("<i", len(new))+new))
    return writer.b.getvalue()


def repeat_sample(image, uv):
    """KN5の左上原点のUVを、周期境界と半画素位置を含めて補間する。"""
    size = np.array([image.shape[1], image.shape[0]])
    p = np.remainder(uv, 1.)*size - .5
    lower = np.floor(p).astype(int)
    frac = (p-lower)[...,None]
    x, y = np.moveaxis(lower % size, -1, 0)
    xx, yy = np.moveaxis((lower+1) % size, -1, 0)
    xw, yw = frac[...,0,:], frac[...,1,:]
    return ((image[y,x]*(1-xw) + image[y,xx]*xw)*(1-yw)
            + (image[yy,x]*(1-xw) + image[yy,xx]*xw)*yw)


def fade_tiles(vertices, face, coords, ivy_uv, base_image, ivy_image):
    """元のUVとつるのUVを同じ三角形上で補間し、境界だけを画像に焼く。"""
    count = len(face)
    cell, margin = 64, 4
    cols = min(32, 2**int(np.ceil(np.log2(np.sqrt(count)))))
    rows = 2**int(np.ceil(np.log2(np.ceil(count/cols))))
    atlas = np.empty((rows*cell, cols*cell, 3), dtype=np.uint8)
    atlas[:] = base_image.mean((0,1)).astype(np.uint8)
    u = (np.arange(cell) + .5 - margin) / (cell - 2*margin)
    x, y = np.meshgrid(u,u)
    # 境界の隣の画素にも同じ三角形の地表を延ばし、ミップの色にじみを防ぐ。
    x = np.clip(x,0.,1.)
    y = np.clip(y,0.,1.)
    norm = np.maximum(x+y,1.)
    x, y = x/norm, y/norm
    bary = np.stack([1.-x-y,x,y],axis=-1).reshape(-1,3)
    corners = np.array([[margin,margin],[cell-margin,margin],[margin,cell-margin]])
    baked = vertices[face].copy()
    for start in range(0, count, 24):
        group = face[start:start+24]
        st, d = (bary @ coords[group]).transpose(2,0,1)
        weight = bank_weight(st,d)[...,None]
        original_uv = vertices[group,6:8]
        old = repeat_sample(base_image, bary@original_uv)
        # 頂点間に画像が何十回も繰り返される区画は、K05でもミップの平均色になる。
        footprint = np.max(np.ptp(original_uv, axis=1), axis=1) * base_image.shape[0] / (cell-2*margin)
        lowpass = np.clip((footprint-1.)/5.,0.,1.)[:,None,None]
        old = old*(1.-lowpass) + base_image.mean((0,1))*lowpass
        green = repeat_sample(ivy_image, bary@ivy_uv[group])
        colors = np.round(np.clip(old*(1.-weight)+green*weight,0,255)).astype("u1")
        for offset, pixels in enumerate(colors):
            i = start + offset
            r, c = divmod(i, cols)
            atlas[r*cell:(r+1)*cell,c*cell:(c+1)*cell] = pixels.reshape(cell,cell,3)
            baked[i,:,6:8] = (corners + [c*cell,r*cell]) / [cols*cell,rows*cell]
    return baked.reshape(-1,11), kn5.dds_bytes(Image.fromarray(atlas), pixel_format="DXT1")


def change_ground(flat, layout, edits, additions, ivy):
    """既存面の位置を保持し、壁の上とつるの奥に切り替え線を作らない。"""
    from io import BytesIO
    from .kitahara_k05_finish import picture

    ribbon = layout.ribbon(29503., 29901.5, 4., 21.)
    ivy_image = np.asarray(Image.open(BytesIO(ivy)).convert("RGB"))
    base_images = {}
    materials, textures = [], {}
    moved = 0
    for name, node in flat.nodes.items():
        if not name.startswith(("1GRASS_s1_terrain_", "1GRASS_k02_wall_bank_",
                                "1GRASS_k04_left_before_junction_crest_")):
            continue
        if not circle_hits(node.sphere, ribbon.bounds):
            continue
        v, faces = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        xy = xyz[:, :2]
        bounds = shapely.intersects_xy(ribbon, *xy[faces].mean(1).T)
        inside = layout.on_or_after_start(xy) & shapely.intersects_xy(layout.read_scope, *xy.T)
        candidate = bounds & inside[faces].all(1)
        if not candidate.any():
            continue
        s, d = layout.coordinates(xy)
        sd = np.column_stack((s,d))
        weight = bank_weight(s,d)
        touched = candidate & (weight[faces].max(1) > .001)
        if not touched.any():
            continue
        full = touched & (weight[faces].min(1) >= .999)
        transition = touched & ~full
        ivy_uv = np.column_stack(((s-29503.)/2.9, -(d*.70+xyz[:,2]*.72)/2.9))
        edits[name] = kn5_patch.indices_payload(flat, node, faces[~touched])

        def add(label, points, triangles, material_index):
            blob = bytearray(_mesh_payload(flat, node, triangles, points))
            struct.pack_into("<i",blob,len(blob)-33,material_index)
            raw = label.encode()
            additions[label] = (blob[:4] + struct.pack("<i",len(raw))+raw
                                + blob[8+len(name.encode()):])

        if full.any():
            label = "k06_slope_ivy"
            if label+".dds" not in textures:
                materials.append(add_bank_material(flat,node.material,label,label+".dds"))
                textures[label+".dds"] = ivy
                ivy_material = len(flat.materials) + len(materials)-1
            ids, tri = np.unique(faces[full],return_inverse=True)
            part = v[ids].copy()
            part[:,6:8] = ivy_uv[ids]
            add(name+"_k06_kusa",part,tri.reshape(-1,3),ivy_material)
        if transition.any():
            source = flat.diffuse_textures[node.material]
            if source not in base_images:
                base_images[source] = np.asarray(picture(flat,source).convert("RGB"))
            blended = faces[transition]
            for page, start in enumerate(range(0,len(blended),1024)):
                label = f"k06_slope_{flat.materials[node.material]}_{len(materials):02}"
                material_index = len(flat.materials)+len(materials)
                materials.append(add_bank_material(flat,node.material,label,label+".dds"))
                part, texture = fade_tiles(v,blended[start:start+1024],sd,ivy_uv,base_images[source],ivy_image)
                textures[label+".dds"] = texture
                add(f"{name}_k06_turu_{page}",part,np.arange(len(part)).reshape(-1,3),material_index)
        moved += int(touched.sum())
    return materials, textures, moved


def move_bridge_trees(flat, placement, edits):
    """K02の樹木台帳と出力順で、幹・枝・葉と裏面を同じ立木に対応させる。"""
    layout = placement.layout
    targets = {"k02_broadleaf_0420": (29510.0, -5.63),
               "k02_broadleaf_0421": (29515.6, -6.25),
               "k02_broadleaf_0521": (29511.7, -6.60)}
    ledger = read_json(WORK / "build_k02.final/k02_build_audit.json")["plants"]["contacts"]
    spans = Counter()
    transformed = {}
    report = {}
    for row in ledger:
        if int((row["station_m"] - 29443.) // 32) != 2:
            continue
        ident = row["id"]
        kind = ident.split("_")[1]
        root = np.array(row["root_xy_m"])
        old_s, old_d = layout.coordinates(root)
        far = abs(old_d[0]) > 16.
        if kind == "grass":
            sizes = {GRASS: len(row["xyz"])//2}
        elif kind == "shrub":
            assert len(row["xyz"]) == 14
            sizes = {SPRIG: 6, BRIGHT: 1, LEAF: 3}
        else:
            sizes = {BARK: 25 if far else 35}
            if kind == "sugi":
                sizes[NEEDLES] = 16
            else:
                sizes.update({BRIGHT: 8 if far else 15, LEAF: 8 if far else 12})
        if ident in targets:
            s, d = targets[ident]
            xy = layout.at(s, d)[0]
            delta = xy - root
            feet = np.asarray(row["xyz"])
            floor = placement.floor(*(feet[:, :2]+delta).T)
            # 幹を移植先へ垂直に立て、五角の根元だけは地表の傾斜に追従させる。
            rise = np.median(floor - feet[:, 2])-.018
            clearances = []
            for mat, count in sizes.items():
                for suffix in (("",) if mat == BARK else ("", "_back")):
                    name = f"k02_plants_02_{mat}{suffix}"
                    node = flat.nodes[name]
                    v, f = node.mesh(flat.data)
                    start, stop = spans[mat]*4, (spans[mat]+count)*4
                    xyz = kn5_patch.world_vertices(v[start:stop])
                    if name not in transformed:
                        transformed[name] = v.copy()
                    moved = xyz + np.r_[delta, rise]
                    if mat == BARK:
                        for i in range(5):
                            base = [4*i, 4*i+1]
                            moved[base, 2] = placement.floor(*moved[base, :2].T) - .018
                        ring = moved[np.arange(0, 20, 4)]
                        contact = contact_result(placement.floor(*ring[:, :2].T)[:, None],
                                                 ring[:, 2], ring[:, :2])
                    assert layout.on_or_after_start(xyz[:, :2]).all() and layout.on_or_after_start(moved[:, :2]).all()
                    assert shapely.intersects_xy(layout.read_scope, *moved[:, :2].T).all()
                    active = f[(f[:, 0] >= start) & (f[:, 0] < stop)]
                    assert len(np.unique(active)) == len(moved)
                    if suffix == "":
                        assert placement.violations(moved, active.astype(int)-start) == 0, ident
                        _, offset = layout.coordinates(moved[:, :2])
                        clearances.append(float(offset.max()))
                    transformed[name][start:stop, :3] = moved @ kn5.C.T
            report[ident] = {"移動前距離と横位置m": [float(old_s[0]), float(old_d[0])],
                             "移動後距離と横位置m": [s, d], "枝先の道路側横位置m": max(clearances),
                             "接地": contact}
        spans.update(sizes)
    assert report.keys() == targets.keys()
    for name, v in transformed.items():
        node = flat.nodes[name]
        _, f = node.mesh(flat.data)
        edits[name] = _mesh_payload(flat, node, f, v)
    return report


def move_grass(flat, placement, edits):
    layout = placement.layout
    total = 0
    support = []
    for name, node in flat.nodes.items():
        if not (name.startswith("k02_plants_") and name.endswith(GRASS)):
            continue
        v, faces = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        # 同一の株の3枚は下辺の中点を共有する。切り戻された株は元のまま残す。
        if len(xyz) % 12:
            continue
        cards = xyz.reshape(-1, 3, 4, 3)
        midpoint = cards[:, :, :2, :2].mean(2)
        ok = np.max(np.abs(midpoint-midpoint[:, :1]), axis=(1, 2)) < .002
        centers = midpoint.mean(1)
        s, d = layout.coordinates(centers)
        use = ok & (s > 29504.) & (s < 29893.) & (d > 5.3) & (d < 7.7)
        use &= (cards[:, :, :, 2].max((1,2))-cards[:, :, :, 2].min((1,2))) < 2.4
        indices = np.flatnonzero(use)
        if not len(indices):
            continue
        adjusted = v.copy()
        touched = 0
        active = np.bincount(np.unique(faces)//12, minlength=len(cards))
        for i in indices:
            if active[i] != 12:
                continue
            offset = d[i] - .42
            dst = layout.at(s[i], offset)[0]
            disp = dst - centers[i]
            block = cards[i].copy()
            block[:, :, :2] += disp
            if not layout.on_or_after_start(block[:, :, :2].reshape(-1, 2)).all():
                continue
            ends = block[:, :2].reshape(-1,3)
            ground = placement.floor(*ends[:, :2].T)
            z = ground.reshape(3,2) - .015
            dz = z - block[:, :2, 2]
            block[:, :, 2] += dz[:,[0,1,1,0]]
            adjusted[i*12:(i+1)*12, :3] = block.reshape(-1, 3) @ kn5.C.T
            support.extend(block[:, :2].reshape(-1,3))
            touched += 1
        if not touched:
            continue
        total += touched
        for key in (name, name+"_back"):
            v0, f = flat.nodes[key].mesh(flat.data)
            assert np.array_equal(v0[:, :3], v[:, :3])
            out = v0.copy()
            out[:, :3] = adjusted[:, :3]
            edits[key] = _mesh_payload(flat, flat.nodes[key], f, out)
    pts = np.asarray(support).reshape(-1,3)
    return {"移動した下草の株": total,
            "接地": contact_result(placement.floor(*pts[:, :2].T)[:,None], pts[:,2], pts[:,:2])}


def move_yard(flat, placement, edits):
    layout = placement.layout
    groups = read_json(TARGET / "k04_build_audit.json")["objects"]
    # 製材所への二つの車両入口を残し、既存の4本を17 mの植え込みの中で並べる。
    offsets = {"yard_border": (5.9, 1.06), "yard_tree_south": (4.4, -.10),
               "yard_tree_center": (15.5, 0.), "yard_tree_young": (5.1, 1.20),
               "yard_tree_bush": (4.7, .7), "yard_board": (7.4, .5), "yard_stump": (5.9, 0.)}
    results = {}
    def yard_floor(xy):
        # K04で切り取った地形の穴では、実際に描画する造成面を使う。
        # 旧地形DEMは砂利より最大約1 m高く、この位置の接地面にはできない。
        terrain = placement.surface.land(xy)
        surface = np.fmax(terrain, placement.additional_ground(xy))
        assert np.isfinite(surface).all()
        return surface

    for key, (along, lateral) in offsets.items():
        names = groups[key]
        pieces = [(flat.nodes[n], *flat.nodes[n].mesh(flat.data)) for n in names]
        cloud = np.vstack([kn5_patch.world_vertices(v)[np.unique(f)] for _, v, f in pieces])
        feet = np.unique(cloud[cloud[:, 2] < cloud[:, 2].min()+.018], axis=0)
        center = feet[:, :2].mean(0)
        s, d = layout.coordinates(center)
        delta = layout.at(s+along, d+lateral)[0]-center
        gr = yard_floor(feet[:, :2]+delta)
        height, _ = fit_height(feet[:, 2], gr)
        supports = []
        positions = []
        for node, v, faces in pieces:
            xyz = kn5_patch.world_vertices(v)
            moved = xyz + np.r_[delta, height]
            if key == "yard_border":
                # 土留め最下端の高さは制作元の基準面。個々の丸太と草を新しい地表に沿わせる。
                floor = yard_floor(moved[:, :2])
                moved[:,2] = floor + xyz[:,2] - cloud[:,2].min() - .068
            assert placement.violations(moved, faces) == 0, key
            support = xyz[:,2] < cloud[:,2].min()+.018
            supports.extend(moved[support])
            if key == "yard_border" and node.name == "k04_yard_border_02_0":
                # 35本の切り株は各8側面。斜面に合わせた後も、各木口の下端8点を調べる。
                for stump in faces.reshape(35, 16, 3):
                    ids = np.unique(stump)
                    _, first = np.unique(xyz[ids], axis=0, return_index=True)
                    ring = ids[first]
                    assert len(ring) == 16
                    supports.extend(moved[ring[np.argsort(xyz[ring, 2])[:8]]])
            positions.append(moved)
            vv = v.copy()
            vv[:, :3] = moved @ kn5.C.T
            edits[node.name] = _mesh_payload(flat, node, faces, vv)
        ring = np.unique(supports, axis=0)
        bounds = np.concatenate(positions)
        track_s, off = layout.coordinates(bounds[:, :2])
        results[key] = {"移動前距離と横位置m": [float(s[0]), float(d[0])],
                        "移動後距離と横位置m": [float(s[0]+along), float(d[0]+lateral)],
                        "距離範囲m": [float(track_s.min()), float(track_s.max())],
                        "横位置範囲m": [float(off.min()), float(off.max())],
                        "接地": contact_result(yard_floor(ring[:,:2])[:,None], ring[:,2], ring[:,:2])}
        assert results[key]["接地"]["outside_tolerance"] == 0, key
    return results


def apply_planting(track, placement):
    """K05を複製した試験コースに植生と法面材質を適用する（軽量化の前に実行）。"""
    track = Path(track)
    texture = bank_picture()
    report = {"地表材質だけを変更した三角形": {}, "changed_nodes": {}}
    with TemporaryDirectory(dir=track.parent, prefix="k06_planting_") as tmp:
        for filename in ("yabitsu_s5.kn5", MODEL, NEW_MODEL):
            edits, additions = {}, {}
            path = track / filename
            out = Path(tmp) / filename
            with kn5_patch.open_flat(path) as flat:
                materials, textures, count = change_ground(flat, placement.layout, edits, additions, texture)
                report["地表材質だけを変更した三角形"][filename] = count
                if filename == MODEL:
                    report["橋手前の立木"] = move_bridge_trees(flat, placement, edits)
                    report["左斜面の下草"] = move_grass(flat, placement, edits)
                elif filename == NEW_MODEL:
                    report["製材所前"] = move_yard(flat, placement, edits)
                write_model(out, flat, edits, additions=additions, materials=materials,
                            textures=textures)
            out.replace(path)
            report["changed_nodes"][filename] = sorted(edits.keys() | additions.keys())
    return report
