"""manifest から AC の .kn5 を直接書き出す（ksEditor を使わない）。

形式は実際の kn5（3DSimED / ksEditor 製）を読んで確かめた：
バージョン 5、テクスチャは DDS、ダミーの前方はローカル +Z、行列は行ベクトル形式（4行目が位置）、
UV の V は上下反転、三角形は右手系の巻き順で法線側が表。
"""
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .acdata import blender_to_ac
from .config import assert_writable

VERSION = 5
NODE_BASE, NODE_MESH = 1, 2
C = np.array([blender_to_ac(*e) for e in np.eye(3)], float).T  # Blender → AC の回転（列ベクトル形式）

# ksPerPixel の値は実在のコースでよく使われる標準値（S1 の見た目確認で調整する）
MATERIAL_PROPS = {"ksAmbient": 0.5, "ksDiffuse": 0.6, "ksSpecular": 0.05, "ksSpecularEXP": 10.0,
                  "ksEmissive": 0.0, "ksAlphaRef": 0.0}
ALPHA_REF = 0.3


# ---------- DDS（無圧縮 32bit BGRA、ミップマップ付き） ----------

def _coverage_scale(alpha, coverage, cutoff):
    values = np.sort(alpha.ravel())
    split = max(np.searchsorted(values, 0, side="right"),
                len(values) - round(coverage * len(values)))
    if split == len(values):
        return min(1., (cutoff - 0.001) / max(cutoff, values[-1]))
    if split == 0:
        return max(1., (cutoff + 0.001) / values[0])
    below, above = values[split - 1:split + 1]
    if below == above:
        first = np.searchsorted(values, above, side="left")
        last = np.searchsorted(values, above, side="right")
        return (cutoff + (0.001 if split - first <= last - split else -0.001)) / above
    return cutoff / ((float(below) + above) / 2)


def _coverage_mips(img, alpha_ref, grid):
    if not 0 < alpha_ref <= 1 or grid < 1:
        raise ValueError("alpha_ref must be in (0, 1] and grid must be positive")
    threshold = math.ceil(alpha_ref * 255)
    cutoff = threshold - 0.5  # 8bit に丸めた後で閾値を通過する境界
    source_alpha = img.getchannel("A")
    visible = np.asarray(source_alpha) >= threshold
    rgb = np.array(img.convert("RGB"))
    if visible.any() and not visible.all():
        transparent = ~visible
        nearest = distance_transform_edt(transparent, return_distances=False, return_indices=True)
        rgb[transparent] = rgb[nearest[0][transparent], nearest[1][transparent]]
    color = Image.fromarray(rgb)
    alpha = source_alpha.convert("F")
    width, height = img.size
    while alpha.size != (1, 1):
        w, h = (max(1, alpha.width // 2), max(1, alpha.height // 2))
        # 補正前の版から縮小し、補正や 8bit への丸めを累積させない。
        color = color.resize((w, h), Image.BOX)
        alpha = alpha.resize((w, h), Image.BOX)
        raw = np.asarray(alpha)
        cols, rows = min(grid, w), min(grid, h)
        xs = np.linspace(0, w, cols + 1, dtype=int)
        ys = np.linspace(0, h, rows + 1, dtype=int)
        src_xs = np.linspace(0, width, cols + 1, dtype=int)
        src_ys = np.linspace(0, height, rows + 1, dtype=int)
        scales = np.empty((rows, cols), dtype=np.float32)
        for y in range(rows):
            for x in range(cols):
                block = raw[ys[y]:ys[y + 1], xs[x]:xs[x + 1]]
                target = visible[src_ys[y]:src_ys[y + 1], src_xs[x]:src_xs[x + 1]].mean()
                scales[y, x] = _coverage_scale(block, target, cutoff)
        smooth = np.asarray(Image.fromarray(scales).resize((w, h), Image.BILINEAR))
        adjusted = np.clip(np.floor(raw * smooth + 0.5), 0, 255).astype(np.uint8)
        mip = color.copy()
        mip.putalpha(Image.fromarray(adjusted))
        yield mip


def dds_bytes(img: Image.Image, *, alpha_ref: float | None = None, grid: int = 8,
              pixel_format: str | None = None, mipmaps: bool = True) -> bytes:
    """alpha_ref 指定時は grid×grid の区画別にミップの被覆率を補正する。"""
    img = img.convert("RGBA")
    w, h = img.size
    levels = [img]
    if alpha_ref is None:
        while mipmaps and levels[-1].size != (1, 1):
            lw, lh = levels[-1].size
            levels.append(levels[-1].resize((max(1, lw // 2), max(1, lh // 2)), Image.BOX))
    else:
        levels.extend(_coverage_mips(img, alpha_ref, grid))
    flags = 0x1 | 0x2 | 0x4 | 0x1000  # CAPS HEIGHT WIDTH PIXELFORMAT
    caps = 0x1000
    if len(levels) > 1:
        flags |= 0x20000  # MIPMAPCOUNT
        caps |= 0x400000 | 0x8  # MIPMAP COMPLEX
    if pixel_format is None:
        flags |= 0x8  # PITCH
        pitch = w * 4
        pixfmt = struct.pack("<8I", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
        payload = [level.tobytes("raw", "BGRA") for level in levels]
    else:
        if pixel_format not in {"DXT1", "DXT5"}:
            raise ValueError(f"Unsupported DDS compression: {pixel_format}")
        flags |= 0x80000  # LINEARSIZE
        pixfmt = struct.pack("<2I4s5I", 32, 4, pixel_format.encode("ascii"), *([0] * 5))
        payload = []
        for level in levels:
            stream = io.BytesIO()
            level.save(stream, format="DDS", pixel_format=pixel_format)
            payload.append(stream.getvalue()[128:])
        pitch = len(payload[0])
    header = struct.pack("<7I", 124, flags, h, w, pitch, 0, len(levels)) + b"\0" * 44 + pixfmt \
        + struct.pack("<5I", caps, 0, 0, 0, 0)
    return b"DDS " + header + b"".join(payload)


# ---------- 書き出し ----------

class _Out:
    def __init__(self, stream=None):
        self.b = io.BytesIO() if stream is None else stream

    def pack(self, fmt, *v):
        self.b.write(struct.pack("<" + fmt, *v))

    def string(self, s):
        e = s.encode("utf-8"); self.pack("i", len(e)); self.b.write(e)

    def raw(self, data):
        self.b.write(data)


def _triangles(faces):
    faces = np.asarray(faces)
    tris = np.concatenate([faces[:, [0, k, k + 1]] for k in range(1, faces.shape[1] - 1)])
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return tris[ok]


def _normals(pos, tris):
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(b - a, c - a)  # 長さ = 面積の2倍 → 面積で重み付け
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), [0.0, 1.0, 0.0])


def vertex_normals(mesh, pos, tris):
    """明示法線がある場合、座標系は書き出し後と同じ AC 座標。"""
    return mesh["normals"] if "normals" in mesh else _normals(pos, tris)


def retain_grid_normals(verts, faces, before):
    """移動していない格子点は控えの法線を保つ。"""
    c = np.searchsorted(before["xs"], verts[:, 0])
    r = np.searchsorted(before["ys"], verts[:, 1])
    old_z = before["Z"][r, c]
    unchanged = old_z == verts[:, 2]
    if unchanged.all():
        return None
    old_v = verts.copy()
    old_v[:, 2] = old_z
    tris = _triangles(faces)
    normals = _normals(verts @ C.T, tris)
    normals[unchanged] = _normals(old_v @ C.T, tris)[unchanged]
    return normals


def _tangents(pos, uv, nrm, tris):
    a, b, c = (tris[:, k] for k in range(3))
    e1, e2 = pos[b] - pos[a], pos[c] - pos[a]
    d1, d2 = uv[b] - uv[a], uv[c] - uv[a]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) > 1e-12, 1.0 / np.where(np.abs(r) > 1e-12, r, 1.0), 0.0)
    ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r[:, None]
    t = np.zeros_like(pos)
    for k in range(3):
        np.add.at(t, tris[:, k], ft)
    t -= nrm * np.sum(t * nrm, 1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    fallback = np.cross(nrm, [0.0, 0.0, 1.0]); fallback[np.linalg.norm(fallback, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
    fallback /= np.linalg.norm(fallback, axis=1, keepdims=True)
    return np.where(ln > 1e-9, t / np.maximum(ln, 1e-9), fallback)


def _write_mesh(o, name, pos, nrm, uv, tan, tris, material_id, renderable, *, cast_shadows=None, lod_out=0.0):
    o.pack("i", NODE_MESH); o.string(name); o.pack("i?", 0, True)
    shadows = renderable if cast_shadows is None else cast_shadows
    o.pack("???", shadows, renderable, not renderable)  # 影を落とす / 見える / 透明（隠し壁は実例に合わせる）
    v = np.hstack([pos, nrm, uv, tan]).astype("<f4")
    o.pack("i", len(v)); o.raw(v.tobytes())
    idx = tris.astype("<u2").ravel()
    o.pack("i", len(idx)); o.raw(idx.tobytes())
    center = (pos.min(0) + pos.max(0)) / 2
    radius = float(np.linalg.norm(pos - center, axis=1).max())
    o.pack("ii", material_id, 0)                 # マテリアル番号、レイヤー
    o.pack("ff", 0.0, lod_out)                   # LOD in/out（0 = 常に表示）
    o.pack("4f", *center, radius * 1.0001 + 1e-4)
    o.pack("?", renderable)


def _dummy_matrix(location, rotation_z):
    cz, sz = math.cos(rotation_z), math.sin(rotation_z)
    rb = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    m = np.eye(4)
    m[:3, :3] = (C @ rb @ C.T).T     # 行 i = ローカル軸 i の向き（AC 座標）
    m[3, :3] = C @ np.asarray(location, float)
    return m


def write_from_manifest(manifest_path, group, out_path) -> Path:
    out_path = assert_writable(out_path)
    mpath = Path(manifest_path); root = mpath.parent
    m = json.loads(mpath.read_text(encoding="utf-8"))
    g = m["groups"][group]
    mat_names = list(dict.fromkeys(m["meshes"][n]["material"] for n in g["meshes"]))

    textures, tex_of, source_of, normal_of = {}, {}, {}, {}
    for name in mat_names:
        spec = m["materials"][name]
        if spec.get("normal_texture"):
            normal = Path(spec["normal_texture"])
            normal_of[name] = normal.name
            if normal.name not in textures:
                textures[normal.name] = (root / normal).read_bytes()
                source_of[normal.name] = str(normal)
        source = spec.get("texture")
        tex_name = (Path(source).stem if source else name) + ".dds"
        tex_of[name] = tex_name
        if tex_name in textures:
            if not source or source_of[tex_name] != source:
                raise ValueError(f"Two texture sources for {tex_name}")
            continue
        source_of[tex_name] = source
        if source and Path(source).suffix.lower() == ".dds":
            textures[tex_name] = (root / source).read_bytes()
        elif source:
            with Image.open(root / source) as img:
                textures[tex_name] = dds_bytes(img)
        else:
            rgb = tuple(int(round(c * 255)) for c in (spec.get("color") or (1.0, 0.0, 1.0)))
            textures[tex_name] = dds_bytes(Image.new("RGBA", (4, 4), (*rgb, round(spec.get("opacity", 1.) * 255))))

    o = _Out()
    o.raw(b"sc6969"); o.pack("i", VERSION)
    o.pack("i", len(textures))
    for tname, data in textures.items():
        o.pack("i", 1); o.string(tname); o.pack("i", len(data)); o.raw(data)
    o.pack("i", len(mat_names))
    for name in mat_names:
        spec = m["materials"][name]; alpha = bool(spec.get("alpha"))
        blend = spec.get("opacity", 1.) < 1.
        shader = "ksPerPixelNM" if name in normal_of else "ksPerPixelAT" if alpha else "ksPerPixel"
        o.string(name); o.string(shader)
        o.pack("B?i", int(blend), alpha, 0)
        props = {**MATERIAL_PROPS, **({"ksAlphaRef": spec.get("alpha_ref", ALPHA_REF)} if alpha else {})}
        o.pack("i", len(props))
        for pname, val in props.items():
            o.string(pname); o.pack("10f", val, *([0.0] * 9))
        o.pack("i", 1 + (name in normal_of)); o.string("txDiffuse"); o.pack("i", 0); o.string(tex_of[name])
        if name in normal_of:
            o.string("txNormal"); o.pack("i", 1); o.string(normal_of[name])

    children = []
    for name in g["meshes"]:
        info = m["meshes"][name]; spec = m["materials"][info["material"]]
        d = np.load(root / info["file"])
        pos = d["verts"] @ C.T
        uv = np.c_[d["uvs"][:, 0], 1.0 - d["uvs"][:, 1]]
        tris = _triangles(d["faces"])
        nrm = vertex_normals(d, pos, tris); tan = _tangents(pos, uv, nrm, tris)
        mid = mat_names.index(info["material"])
        flags = {key: info[key] for key in ("cast_shadows", "lod_out") if key in info}
        children.append(((name, pos, nrm, uv, tan, tris, mid, info["renderable"]), flags))
        if spec.get("two_sided"):
            children.append(((f"{name}_back", pos, -nrm, uv, tan, tris[:, ::-1], mid, info["renderable"]), flags))
    empties = [m["empties"][k] for k in g["empties"]]

    o.pack("i", NODE_BASE); o.string(group); o.pack("i?", len(children) + len(empties), True)
    o.pack("16f", *np.eye(4).ravel())
    for c, flags in children:
        _write_mesh(o, *c, **flags)
    for e in empties:
        o.pack("i", NODE_BASE); o.string(e["name"]); o.pack("i?", 0, True)
        o.pack("16f", *_dummy_matrix(e["location"], e["rotation_z"]).ravel())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(o.b.getvalue())
    return out_path


# ---------- 読み込み（書き出した kn5 の確認用） ----------

class _In:
    def __init__(self, data):
        self.d, self.p = data, 0

    def unpack(self, fmt):
        fmt = "<" + fmt; v = struct.unpack_from(fmt, self.d, self.p); self.p += struct.calcsize(fmt); return v

    def one(self, fmt):
        return self.unpack(fmt)[0]

    def string(self):
        n = self.one("i"); s = self.d[self.p:self.p + n].decode("utf-8", "replace"); self.p += n; return s

    def take(self, n):
        b = self.d[self.p:self.p + n]; self.p += n; return b


def _read_node(r):
    cls = r.one("i"); name = r.string(); nch = r.one("i"); active = r.one("?")
    node = {"cls": cls, "name": name, "active": active}
    if cls == NODE_BASE:
        node["matrix"] = np.array(r.unpack("16f")).reshape(4, 4)
    elif cls == NODE_MESH:
        node["cast_shadows"], node["visible"], node["transparent"] = r.unpack("???")
        nv = r.one("i"); node["vertices"] = np.frombuffer(r.take(nv * 44), "<f4").reshape(nv, 11)
        ni = r.one("i"); node["indices"] = np.frombuffer(r.take(ni * 2), "<u2")
        node["material"], node["layer"] = r.unpack("ii")
        node["lod"] = r.unpack("ff")
        *center, radius = r.unpack("4f"); node["bsphere_center"], node["bsphere_radius"] = tuple(center), radius
        node["renderable"] = r.one("?")
    else:
        raise ValueError(f"未対応のノード種類 {cls}（{name}）")
    node["children"] = [_read_node(r) for _ in range(nch)]
    return node


def read_kn5(path) -> dict:
    r = _In(Path(path).read_bytes())
    if r.take(6) != b"sc6969":
        raise ValueError(f"{path} は kn5 ではありません")
    version = r.one("i")
    if version > 5:
        r.one("i")
    textures = {}
    for _ in range(r.one("i")):
        r.one("i"); name = r.string(); textures[name] = r.take(r.one("i"))
    materials = []
    for _ in range(r.one("i")):
        mat = {"name": r.string(), "shader": r.string()}
        mat["blend"], mat["alpha_tested"], mat["depth"] = r.unpack("B?i")
        mat["props"] = {}
        for _ in range(r.one("i")):
            pname = r.string(); mat["props"][pname] = r.unpack("10f")[0]
        mat["textures"] = [(r.string(), r.one("i"), r.string()) for _ in range(r.one("i"))]
        materials.append(mat)
    root = _read_node(r)
    if r.p != len(r.d):
        raise ValueError(f"{path}: 末尾に {len(r.d) - r.p} バイト余りがあります")
    return {"version": version, "textures": textures, "materials": materials, "root": root}
