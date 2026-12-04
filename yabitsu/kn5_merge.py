"""別々の kn5 に入っている同じ画像を、extension に 1 枚だけ置いて、設定（SHADER_REPLACEMENT）から使わせる。
kn5 の中の写しは 4×4 の平均色の画像に置き換える。

CSP の SHADER_REPLACEMENT の MATERIALS はコースの全部の kn5 の材質名に効く。そこで、ある画像をまとめてよいのは、
その画像を使う材質の名前が、どの kn5 でも同じ枠に同じ画像を使っているときだけにする。設定ですでに差し替えている
（材質・枠）や、部品の指定（MESHES）で差し替えている枠の材質は対象にしない。

大きな kn5 を全部同時に読まないよう、1 本ずつ要約（summarize）を作ってから計画（plan）し、1 本ずつ直す（apply_one）。
"""
import fnmatch
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

from . import kn5_slim

MIN_BYTES = 64 * 1024
PREFIX = "mg_"


@dataclass
class Summary:
    materials: list            # [(材質名, [(枠, 画像名)])]
    hashes: dict               # 画像名 → 照合値
    meshes: list               # [(部品名, 材質名)]
    sizes: dict = field(default_factory=dict)  # 照合値 → バイト数


def summarize(k: kn5_slim.Kn5, min_bytes=MIN_BYTES) -> Summary:
    hashes, sizes = {}, {}
    for _, n, b in k.textures:
        h = hashlib.sha256(b).hexdigest()
        hashes[n] = h
        sizes[h] = len(b)
    mats = [(m.name, [(s, t) for s, _, t in m.textures]) for m in k.materials]
    meshes = [(n.name, k.materials[n.material].name) for n in kn5_slim.meshes(k.root) if n.material < len(k.materials)]
    return Summary(mats, hashes, meshes, sizes)


def _blocks(ini):
    for block in re.split(r"\n(?=\[)", ini):
        head = block.split("\n", 1)[0].strip()
        kv = {}
        for line in block.splitlines()[1:]:
            line = line.split(";", 1)[0]
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip().upper()] = v.strip()
        yield head, kv


def _names(value):
    return [x.strip() for x in value.split(",") if x.strip()]


def replaced_targets(ini, sums):
    """設定ですでに差し替えている（材質名, 枠）。条件付きも含め、MESHES の指定は部品の材質に直して数える。"""
    all_mats = {m for s in sums.values() for m, _ in s.materials}
    all_meshes = [mm for s in sums.values() for mm in s.meshes]
    out = set()
    for head, kv in _blocks(ini):
        if not head.upper().startswith("[SHADER_REPLACEMENT"):
            continue
        slots = {v for k, v in kv.items() if re.fullmatch(r"RESOURCE_\d+", k)}
        if not slots:
            continue
        mats = set()
        for pat in _names(kv.get("MATERIALS", "")):
            mats |= {m for m in all_mats if fnmatch.fnmatchcase(m, pat)}
        for pat in _names(kv.get("MESHES", "")):
            mats |= {m for n, m in all_meshes if fnmatch.fnmatchcase(n, pat)}
        out |= {(m.lower(), s) for m in mats for s in slots}
    return out


def plan(sums, ini, min_bytes=MIN_BYTES):
    """まとめる画像の一覧。各要素は dict(hash, file, data=None, slots={枠: {材質名}}, users={(kn5, 画像名)})。
    材質名は大文字・小文字を区別せずに数える（CSP の名前の当てはめが区別しなくても、別の材質に効かないように）。
    data は apply_one が kn5 から埋める。"""
    taken = replaced_targets(ini, sums)
    uses, users, size, names = defaultdict(set), defaultdict(set), {}, defaultdict(set)
    for f, s in sums.items():
        size.update(s.sizes)
        for mat, slots in s.materials:
            for slot, t in slots:
                h = s.hashes.get(t)
                uses[(mat.lower(), slot)].add(h)
                names[(mat.lower(), slot)].add(mat)
                users[h].add((f, t))
    by_hash = defaultdict(lambda: defaultdict(set))
    for (mat, slot), hs in uses.items():
        for h in hs:
            by_hash[h][slot].add(mat)
    groups = []
    for h, slots in by_hash.items():
        if h is None or size.get(h, 0) < min_bytes or len({f for f, _ in users[h]}) < 2:
            continue
        pairs = [(m, s) for s, ms in slots.items() for m in ms]
        if any(len(uses[p]) != 1 or p in taken for p in pairs):
            continue
        stem = re.sub(r"[^0-9a-zA-Z_]", "_", sorted(n for _, n in users[h])[0].rsplit(".", 1)[0])[:40]
        groups.append({"hash": h, "file": f"{PREFIX}{stem}_{h[:8]}.dds", "data": None,
                       "slots": {s: {n for m in ms for n in names[(m, s)]} for s, ms in slots.items()},
                       "users": set(users[h])})
    return sorted(groups, key=lambda g: g["file"])


def apply_one(name, k: kn5_slim.Kn5, groups):
    """1 本の kn5 の中の写しを平均色の 4×4 に置き換える。戻り値は減ったバイト数。"""
    mine = {n: g for g in groups for f, n in g["users"] if f == name}
    saved, out = 0, []
    for kind, n, b in k.textures:
        if n in mine:
            g = mine[n]
            if g["data"] is None:
                g["data"] = b
            elif g["data"] != b:
                raise ValueError(f"{name}: 画像 {n} の中身が計画と違う")
            nb = kn5_slim._placeholder(b)
            saved += len(b) - len(nb)
            b = nb
        out.append((kind, n, b))
    k.textures = out
    return saved


def ini_text(groups):
    lines = ["; kn5 をまたいで同じ画像を extension に 1 枚だけ置く（yabitsu/kn5_merge.py が書いた）"]
    for g in groups:
        for slot, mats in sorted(g["slots"].items()):
            lines += ["", "[SHADER_REPLACEMENT_...]", "ACTIVE=1", "MATERIALS=" + ", ".join(sorted(mats)),
                      "RESOURCE_0=" + slot, "RESOURCE_FILE_0=" + g["file"]]
    return "\n".join(lines) + "\n"


def check_one(b: kn5_slim.Kn5, a: kn5_slim.Kn5, groups):
    """1 本の kn5 で、全部の材質・枠の「実際に使われる画像」の中身がまとめる前と同じことを確かめる。
    まとめた（材質, 枠）は extension の画像を、それ以外は kn5 の中の画像を使うとして比べる。"""
    ext = {(m, s): g["data"] for g in groups for s, ms in g["slots"].items() for m in ms}
    bt, at = dict((n, x) for _, n, x in b.textures), dict((n, x) for _, n, x in a.textures)
    if [t[1] for t in b.textures] != [t[1] for t in a.textures]:
        raise ValueError("画像の並びが変わった")
    if [(m.name, m.shader, m.head, m.props, m.textures) for m in b.materials] != \
       [(m.name, m.shader, m.head, m.props, m.textures) for m in a.materials]:
        raise ValueError("材質が変わった")
    used = set()
    for m in b.materials:
        for slot, _, t in m.textures:
            used.add(t)
            if ext.get((m.name, slot), at[t]) != bt[t]:
                raise ValueError(f"材質 {m.name} の {slot} の見える画像が変わった")
    for n in bt:
        if n not in used and bt[n] != at[n]:
            raise ValueError(f"使われていない画像 {n} が変わった")
    if kn5_slim.write(kn5_slim.Kn5(b.head, [], [], b.root)) != kn5_slim.write(kn5_slim.Kn5(a.head, [], [], a.root)):
        raise ValueError("部品が変わった")
