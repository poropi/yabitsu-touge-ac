"""見た目を変えずに kn5 を小さくする（容量を減らす 1 段目。調べた結果は docs/course_size_survey_20261204.md）。

削る物（どれも、今のコースで描かれていない物か、同じ物の重複）:
- CSP の設定で描かない部品（MESH_ADJUSTMENT の IS_ACTIVE=0 / IS_RENDERABLE=0、名前の指定だけ）。
  名前が数字で始まる部品（1ROAD・1WALL など当たり判定）は残す。
- 設定で別の画像に差し替えている画像（材質の指定で、条件の付かない SHADER_REPLACEMENT の RESOURCE_FILE）。
  画像の場所は残し、中身を 4×4 の平均色にする。
- 同じ kn5 の中のまったく同じ画像（名前違い）を 1 つにまとめ、材質の参照を付け替える。
- 位置・向き・貼り方がまったく同じ頂点を 1 つにまとめ、どの面も使っていない頂点を消す（面の並びは変えない）。
"""
import io
import re
import struct
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .kn5 import NODE_BASE, NODE_MESH, dds_bytes


# ---------- 読み書き（元のバイトをそのまま書き戻せる形で持つ） ----------

@dataclass
class Material:
    name: str
    shader: str
    head: bytes                    # blend(B) alpha_tested(?) depth(i)
    props: list                    # [(名前, 40 バイト)]
    textures: list                 # [(スロット, 番号, 画像の名前)]


@dataclass
class Node:
    cls: int
    name: str
    active: bool
    matrix: bytes = b""            # NODE_BASE の 4×4
    flags: bytes = b""             # 影を落とす・見える・透明
    vertices: np.ndarray = None    # (n, 11) float32
    indices: np.ndarray = None     # uint16
    tail: bytes = b""              # 材質・レイヤー・LOD・外接球・描くか（材質番号は先頭 4 バイト）
    children: list = field(default_factory=list)

    @property
    def material(self):
        return struct.unpack_from("<i", self.tail, 0)[0]

    @property
    def renderable(self):
        return bool(self.tail[-1])


@dataclass
class Kn5:
    head: bytes                    # sc6969 + 版（+ 版 6 以上の追加の値）
    textures: list                 # [(種類, 名前, バイト)]
    materials: list
    root: Node


class _R:
    def __init__(self, d):
        self.d, self.p = d, 0

    def take(self, n):
        b = self.d[self.p:self.p + n]; self.p += n; return bytes(b)

    def i(self):
        v, = struct.unpack_from("<i", self.d, self.p); self.p += 4; return v

    def s(self):
        return self.take(self.i()).decode("utf-8")


def _node(r):
    cls = r.i(); name = r.s(); nch = r.i(); active = bool(r.take(1)[0])
    n = Node(cls, name, active)
    if cls == NODE_BASE:
        n.matrix = r.take(64)
    elif cls == NODE_MESH:
        n.flags = r.take(3)
        nv = r.i(); n.vertices = np.frombuffer(r.take(nv * 44), "<f4").reshape(nv, 11)
        ni = r.i(); n.indices = np.frombuffer(r.take(ni * 2), "<u2")
        n.tail = r.take(8 + 8 + 16 + 1)
    else:
        raise ValueError(f"未対応のノード種類 {cls}（{name}）")
    n.children = [_node(r) for _ in range(nch)]
    return n


def parse(data) -> Kn5:
    r = _R(data)
    if r.take(6) != b"sc6969":
        raise ValueError("kn5 ではありません")
    version = r.i()
    head = b"sc6969" + struct.pack("<i", version) + (r.take(4) if version > 5 else b"")
    textures = []
    for _ in range(r.i()):
        kind = r.i(); name = r.s(); textures.append((kind, name, r.take(r.i())))
    materials = []
    for _ in range(r.i()):
        name, shader = r.s(), r.s()
        head_m = r.take(6)
        props = [(r.s(), r.take(40)) for _ in range(r.i())]
        texs = []
        for _ in range(r.i()):
            slot = r.s(); num = r.i(); texs.append((slot, num, r.s()))
        materials.append(Material(name, shader, head_m, props, texs))
    root = _node(r)
    if r.p != len(data):
        raise ValueError(f"末尾に {len(data) - r.p} バイト余りがあります")
    return Kn5(head, textures, materials, root)


def _s(out, text):
    b = text.encode("utf-8"); out += struct.pack("<i", len(b)); out += b


def _write_node(out, n):
    out += struct.pack("<i", n.cls); _s(out, n.name); out += struct.pack("<i?", len(n.children), n.active)
    if n.cls == NODE_BASE:
        out += n.matrix
    else:
        out += n.flags
        out += struct.pack("<i", len(n.vertices)); out += np.ascontiguousarray(n.vertices, "<f4").tobytes()
        out += struct.pack("<i", len(n.indices)); out += np.ascontiguousarray(n.indices, "<u2").tobytes()
        out += n.tail
    for c in n.children:
        _write_node(out, c)


def write(k: Kn5) -> bytes:
    out = bytearray(k.head)
    out += struct.pack("<i", len(k.textures))
    for kind, name, b in k.textures:
        out += struct.pack("<i", kind); _s(out, name); out += struct.pack("<i", len(b)); out += b
    out += struct.pack("<i", len(k.materials))
    for m in k.materials:
        _s(out, m.name); _s(out, m.shader); out += m.head
        out += struct.pack("<i", len(m.props))
        for pname, raw in m.props:
            _s(out, pname); out += raw
        out += struct.pack("<i", len(m.textures))
        for slot, num, tex in m.textures:
            _s(out, slot); out += struct.pack("<i", num); _s(out, tex)
    _write_node(out, k.root)
    return bytes(out)


def meshes(node):
    if node.cls == NODE_MESH:
        yield node
    for c in node.children:
        yield from meshes(c)


# ---------- CSP の設定（ext_config.ini）を読む ----------

_CONDITIONAL = ("CONDITION", "SKIN", "SEASON")


def _blocks(ini):
    for b in re.split(r"\n(?=\[)", ini):
        head = b.lstrip().split("\n", 1)[0]
        kv = dict((k, v.strip()) for k, v in re.findall(r"^([A-Z_0-9]+)\s*=(.*)$", b, re.M))
        yield head, kv


def _unconditional(kv):
    return kv.get("ACTIVE", "1") == "1" and not any(k.startswith(_CONDITIONAL) for k in kv)


def _names(value):
    return [x.strip() for x in value.split(",") if x.strip()]


def hidden_meshes(ini) -> set:
    """設定で描かない部品の名前（条件なし・名前の指定だけ。数字で始まる当たり判定の部品は入れない）。"""
    hidden, shown = set(), set()
    for head, kv in _blocks(ini):
        if not head.startswith("[MESH_ADJUSTMENT") or "MESHES" not in kv:
            continue
        names = {n for n in _names(kv["MESHES"]) if not any(c in n for c in "*?:{}")}
        off = kv.get("IS_ACTIVE") == "0" or kv.get("IS_RENDERABLE") == "0" or kv.get("IS_HIDDEN") == "1"
        if off and _unconditional(kv):
            hidden |= names
        elif kv.get("IS_ACTIVE") == "1" or kv.get("IS_RENDERABLE") == "1":
            shown |= names
    return {n for n in hidden - shown if not n[:1].isdigit()}


def replaced_slots(ini) -> dict:
    """{材質名: {差し替え済みのスロット}}（条件なし・材質の指定だけの SHADER_REPLACEMENT）。"""
    out = {}
    for head, kv in _blocks(ini):
        if not head.startswith("[SHADER_REPLACEMENT") or "MATERIALS" not in kv or "MESHES" in kv or not _unconditional(kv):
            continue
        slots = {v for k, v in kv.items() if re.fullmatch(r"RESOURCE_\d+", k) and f"RESOURCE_FILE_{k[9:]}" in kv}
        for m in _names(kv["MATERIALS"]):
            if not any(c in m for c in "*?:{}"):
                out.setdefault(m, set()).update(slots)
    return out


# ---------- 削る ----------

def _placeholder(b):
    """差し替え済みの画像の代わり：元の平均色の 4×4。"""
    im = Image.open(io.BytesIO(b)).convert("RGBA")
    im.thumbnail((64, 64))
    mean = tuple(int(round(x)) for x in np.asarray(im, float).reshape(-1, 4).mean(0))
    return dds_bytes(Image.new("RGBA", (4, 4), mean))


def weld(n: Node):
    """同じ頂点をまとめ、使われない頂点を消す。面（頂点の中身の並び）は変わらない。"""
    v, idx = n.vertices, n.indices.astype(np.int64)
    if not len(v) or not len(idx):
        return
    keys = np.ascontiguousarray(v).view(np.dtype((np.void, 44))).ravel()
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    inv = inv.ravel()
    used = np.unique(inv[idx])
    order = used[np.argsort(first[used])]           # 元の並びの順に残す
    remap = np.full(len(first), -1, np.int64); remap[order] = np.arange(len(order))
    n.vertices = v[first[order]]
    n.indices = remap[inv[idx]].astype("<u2")


def slim(k: Kn5, hidden: set, replaced: dict) -> dict:
    """k をその場で小さくする。何をしたかの数を返す。"""
    stats = {"removed_meshes": 0, "placeholder_textures": 0, "merged_textures": 0, "vertices_before": 0, "vertices_after": 0}

    def prune(node):
        keep = []
        for c in node.children:
            if c.cls == NODE_MESH and c.name in hidden:
                stats["removed_meshes"] += 1
                continue
            prune(c); keep.append(c)
        node.children = keep
    prune(k.root)

    # 差し替え済みの画像（使うスロットがすべて設定で差し替えられている物）
    users = {}
    for m in k.materials:
        for slot, _, tex in m.textures:
            users.setdefault(tex, []).append((m.name, slot))
    tex = []
    for kind, name, b in k.textures:
        u = users.get(name, [])
        if u and len(b) > 4096 and all(slot in replaced.get(mat, ()) for mat, slot in u):
            b = _placeholder(b); stats["placeholder_textures"] += 1
        tex.append((kind, name, b))

    # 同じ画像を 1 つに
    seen, rename, merged = {}, {}, []
    for kind, name, b in tex:
        key = (kind, b)
        if key in seen:
            rename[name] = seen[key]; stats["merged_textures"] += 1
        else:
            seen[key] = name; merged.append((kind, name, b))
    k.textures = merged
    for m in k.materials:
        m.textures = [(slot, num, rename.get(t, t)) for slot, num, t in m.textures]

    for n in meshes(k.root):
        stats["vertices_before"] += len(n.vertices)
        weld(n)
        stats["vertices_after"] += len(n.vertices)
    return stats


# ---------- 見た目が同じかを確かめる ----------

def check_same_look(before: Kn5, after: Kn5, hidden: set, replaced: dict):
    """消した部品以外の全部の部品で、面（頂点の中身の並び）・旗・材質・使う画像の中身が元と同じことを確かめる。
    違えば ValueError。差し替え済みのスロットの画像だけは中身が変わってよい。"""
    bt = {name: b for _, name, b in before.textures}
    at = {name: b for _, name, b in after.textures}
    if [(m.name, m.shader, m.head, m.props) for m in before.materials] != \
       [(m.name, m.shader, m.head, m.props) for m in after.materials]:
        raise ValueError("材質の並びか値が変わった")
    for mb, ma in zip(before.materials, after.materials):
        if [(s, n) for s, n, _ in mb.textures] != [(s, n) for s, n, _ in ma.textures]:
            raise ValueError(f"材質 {mb.name} のスロットが変わった")
        for (slot, _, tb), (_, _, ta) in zip(mb.textures, ma.textures):
            if ta not in at:
                raise ValueError(f"材質 {mb.name} の画像 {ta} が無い")
            if slot not in replaced.get(mb.name, ()) and bt[tb] != at[ta]:
                raise ValueError(f"材質 {mb.name} の {slot} の画像の中身が変わった")

    def flat(node, path=()):
        out = []
        for c in node.children:
            p = path + (c.name,)
            out.append((p, c))
            out += flat(c, p)
        return out
    fb = [(p, n) for p, n in flat(before.root) if not (n.cls == NODE_MESH and n.name in hidden)]
    fa = flat(after.root)
    if [p for p, _ in fb] != [p for p, _ in fa]:
        raise ValueError("部品の並びが変わった")
    for (_, b), (_, a) in zip(fb, fa):
        if (b.cls, b.active, b.matrix, b.flags, b.tail) != (a.cls, a.active, a.matrix, a.flags, a.tail):
            raise ValueError(f"部品 {b.name} の設定が変わった")
        if b.cls == NODE_MESH:
            tb = np.ascontiguousarray(b.vertices[b.indices.astype(np.int64)])
            ta = np.ascontiguousarray(a.vertices[a.indices.astype(np.int64)])
            if tb.shape != ta.shape or tb.tobytes() != ta.tobytes():
                raise ValueError(f"部品 {b.name} の面が変わった")


# ---------- extension の画像 ----------

TEXT_SUFFIXES = (".ini", ".lua", ".json", ".txt", ".cfg")


def unreferenced_extension_images(track_dir):
    """extension の直下の dds で、コースのどの文字のファイル（ini・lua・json・txt）にも名前が出てこない物。
    下のフォルダ（森の zip・駐車の車など）は、ほかの仕組みが読むので対象にしない。"""
    texts = []
    for p in track_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            texts.append(p.read_text("utf-8", errors="replace").casefold())
    blob = "\n".join(texts)
    return sorted(p for p in (track_dir / "extension").glob("*.dds") if p.name.casefold() not in blob)
