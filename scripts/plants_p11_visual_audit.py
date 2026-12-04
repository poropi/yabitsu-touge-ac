"""指定画面の画素からKN5の材質とアルファ通過面を追う。"""
from collections import Counter
from io import BytesIO
import json
import math

import numpy as np
from PIL import Image

from scripts.plants_p11_build import FINAL, FORMAL, MODEL, OUTPUT
from yabitsu import kn5_patch
from yabitsu.kominoge_stage import write_json


BOXES = {
    "①左の樹冠": (235, 70, 565, 265),
    "①右の樹冠": (775, 70, 1145, 245),
    "②古葉": (1185, 30, 1370, 325),
    "③幹": (1370, 110, 1446, 344),
    "④左手前のつる": (30, 235, 310, 345),
}


def geometry(track, camera, radius=60):
    point = np.asarray(camera["position"])
    texture, meta, chunks = {}, {}, []
    with kn5_patch.open_flat(track / MODEL) as flat:
        for node in flat.nodes.values():
            if not node.sphere or not flat.data[node.end - 1]:
                continue
            if np.linalg.norm(point - np.array([node.sphere[0], -node.sphere[2], node.sphere[1]])) > radius+node.sphere[3]:
                continue
            v, faces = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(v)[faces] - point
            keep = (np.abs(xyz[:, :, :2]).min(1) <= radius).all(1)
            if not keep.any():
                continue
            mat = node.material
            if mat not in meta:
                diffuse = flat.diffuse_textures[mat]
                if flat.alpha_tested[mat]:
                    if diffuse not in texture:
                        lo, hi = flat.texture_ranges[diffuse]
                        with Image.open(BytesIO(flat.data[lo:hi])) as img:
                            texture[diffuse] = np.asarray(img.convert("RGBA").getchannel("A"), dtype="f4") / 255.
                    alpha = texture[diffuse]
                else:
                    alpha = None
                meta[mat] = flat.materials[mat], flat.alpha_ref[mat], alpha
            chunks.append((node.name, mat, xyz[keep], v[faces[keep], 6:8]))
    names = np.concatenate([np.repeat(k, len(t)) for k, _, t, _ in chunks])
    mats = np.concatenate([np.repeat(m, len(t)) for _, m, t, _ in chunks])
    t = np.concatenate([x for _, _, x, _ in chunks])
    uv = np.concatenate([u for _, _, _, u in chunks])
    a, b, c = t.transpose(1, 0, 2)
    return a, b - a, c - a, uv, names, mats, meta


def camera_ray(camera, x, y):
    look = np.array(camera["aim"])
    right = np.cross(look, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    w, h = camera["size"]
    sx, sy = camera["shift"]
    f = w / (2 * math.tan(math.radians(camera["fov"]) / 2))
    return look + (x+.5-w/2+sx*w)/f*right + (h/2+sy*w-y-.5)/f*up


def trace(camera, xy, data):
    a, ab, ac, uv, names, mats, meta = data
    ray = camera_ray(camera, *xy)
    p = np.cross(ray, ac)
    divisor = np.einsum("ij,ij->i", ab, p)
    # KN5 two-sided foliage uses either a second winding or CSP. Old opaque
    # surfaces are also checked here because they can occlude the vegetation.
    test = np.abs(divisor) > 1e-9
    inv = np.divide(1., divisor, out=np.zeros(len(a)), where=test)
    u = np.einsum("ij,ij->i", -a, p) * inv
    q = np.cross(-a, ab)
    v = (q @ ray) * inv
    distance = np.einsum("ij,ij->i", ac, q) * inv
    hit = np.flatnonzero(test & (u >= 0) & (v >= 0) & (u+v <= 1) & (distance > .02))
    skipped = 0
    for i in hit[distance[hit].argsort()]:
        material, cutoff, alpha = meta[mats[i]]
        if alpha is not None:
            p, b, c = uv[i]
            sx, sy = np.mod(p+(b-p)*u[i]+(c-p)*v[i], 1.) * alpha.shape[::-1]
            if alpha[int(sy),int(sx)] < cutoff:
                skipped += 1
                continue
        return str(names[i]), material, round(float(distance[i]), 3), skipped
    return None, None, None, skipped


def count_hits(camera, data, box):
    x0, y0, x1, y1 = box
    hits = Counter()
    for y in np.linspace(y0, y1, 8):
        for x in np.linspace(x0, x1, 11):
            name, mat, _, _ = trace(camera, (x, y), data)
            if name:
                hits[f"{name} / {mat}"] += 1
    return dict(hits.most_common())


def main():
    jobs = json.loads((OUTPUT / "work/p10_views/cameras.json").read_text())
    bridge, gate = jobs[:2]
    both = {"formal": FORMAL, "p10": OUTPUT / "build_p10.final/yabitsu", "p11": FINAL / "yabitsu"}
    output = {}
    for version, track in both.items():
        geo = geometry(track, gate)
        rows = {label: count_hits(gate, geo, box) for label, box in BOXES.items()}
        if version == "p11":
            rows["③幹の移動先"] = count_hits(gate, geo, (1460, 120, 1580, 347))
            extended = json.loads((OUTPUT / "work/p11_views/niomon_shuro_camera.json").read_text())
            rows["②画角を上に広げたシュロの葉"] = count_hits(
                extended, geometry(track, extended), (1285, 78, 1730, 390))
            for label in ("③幹の移動先", "②画角を上に広げたシュロの葉"):
                if not any(mesh.startswith("plants_m03_shuro_") for mesh in rows[label]):
                    raise ValueError(f"シュロの面が画角に入りません: {label}")
        geo = geometry(track, bridge)
        samples = [(x, y) for x in range(940, 1221, 28) for y in range(75, 226, 15)]
        hits = [trace(bridge, xy, geo) for xy in samples]
        rows["橋右上"] = {
            "front_mesh": dict(Counter(f"{n} / {m}" for n, m, _, _ in hits).most_common()),
            "alpha_discarded_surfaces": sum(hit[-1] for hit in hits),
            "rays": len(hits),
        }
        output[version] = rows
    write_json(OUTPUT / "work/p11_visual_audit.json", output)


if __name__ == "__main__":
    main()
