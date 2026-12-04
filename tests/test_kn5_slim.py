import struct

import numpy as np
import pytest
from PIL import Image

from yabitsu import kn5_slim
from yabitsu.kn5 import NODE_BASE, NODE_MESH, dds_bytes
from scripts import slim_track

INI = """[MESH_ADJUSTMENT_...]
MESHES=OLD_far,OLD_far_back,1WALL_fence
ACTIVE=1
IS_RENDERABLE=0

[MESH_ADJUSTMENT_...]
MESHES=NIGHT_only
ACTIVE=1
CONDITION=NIGHT
IS_RENDERABLE=0

[SHADER_REPLACEMENT_...]
ACTIVE=1
MATERIALS=far
RESOURCE_0=txDiffuse
RESOURCE_FILE_0=far_summer.dds

[SHADER_REPLACEMENT_...]
ACTIVE=1
MESHES=ROAD_a
RESOURCE_0=txDiffuse
RESOURCE_FILE_0=road_alt.dds
"""


def _dds(rgb, size=64):
    return dds_bytes(Image.new("RGBA", (size, size), (*rgb, 255)))


def _tail(material):
    return struct.pack("<ii", material, 0) + struct.pack("<ff", 0, 0) + struct.pack("<4f", 0, 0, 0, 10) + b"\x01"


def _mesh(name, material, verts, idx):
    return kn5_slim.Node(NODE_MESH, name, True, flags=b"\x01\x01\x00",
                         vertices=np.asarray(verts, "<f4").reshape(-1, 11), indices=np.asarray(idx, "<u2"),
                         tail=_tail(material))


def _quad(z=0.0, dup=False):
    v = [[0, z, 0, 0, 1, 0, 0, 0, 1, 0, 0], [1, z, 0, 0, 1, 0, 1, 0, 1, 0, 0],
         [1, z, 1, 0, 1, 0, 1, 1, 1, 0, 0], [0, z, 1, 0, 1, 0, 0, 1, 1, 0, 0]]
    if dup:   # 三角形ごとに頂点を持つ（同じ頂点が 2 回ずつ）＋使われない頂点 1 つ
        v = [v[0], v[1], v[2], v[0], v[2], v[3], [9] * 11]
        return v, [0, 1, 2, 3, 4, 5]
    return v, [0, 1, 2, 0, 2, 3]


def _mat(name, tex):
    return kn5_slim.Material(name, "ksPerPixel", b"\x00\x00" + struct.pack("<i", 1),
                             [("ksDiffuse", struct.pack("<10f", *[0.5] * 10))], [("txDiffuse", 0, tex)])


def _kn5():
    road = _dds((70, 70, 72))
    textures = [(0, "road.dds", road), (0, "road_copy.dds", road), (0, "far.dds", _dds((10, 200, 10))),
                (0, "grass.dds", _dds((20, 120, 20)))]
    materials = [_mat("road", "road.dds"), _mat("road2", "road_copy.dds"), _mat("far", "far.dds"), _mat("grass", "grass.dds")]
    root = kn5_slim.Node(NODE_BASE, "root", True, matrix=struct.pack("<16f", *np.eye(4).ravel()))
    root.children = [
        _mesh("ROAD_a", 0, *_quad(dup=True)),
        _mesh("ROAD_b", 1, *_quad(1.0)),
        _mesh("OLD_far", 2, *_quad(5.0)),
        _mesh("OLD_far_back", 2, *_quad(5.0)),
        _mesh("1WALL_fence", 3, *_quad(2.0)),
        _mesh("NIGHT_only", 3, *_quad(3.0)),
    ]
    return kn5_slim.Kn5(b"sc6969" + struct.pack("<i", 5), textures, materials, root)


def test_write_parse_round_trip_is_byte_identical():
    blob = kn5_slim.write(_kn5())
    assert kn5_slim.write(kn5_slim.parse(blob)) == blob


def test_ini_rules_keep_collision_and_conditional_meshes():
    assert kn5_slim.hidden_meshes(INI) == {"OLD_far", "OLD_far_back"}
    assert kn5_slim.replaced_slots(INI) == {"far": {"txDiffuse"}}   # 部品の指定（MESHES）の差し替えは数えない


def test_slim_keeps_look_and_shrinks():
    blob = kn5_slim.write(_kn5())
    before, after = kn5_slim.parse(blob), kn5_slim.parse(blob)
    hidden, replaced = kn5_slim.hidden_meshes(INI), kn5_slim.replaced_slots(INI)
    st = kn5_slim.slim(after, hidden, replaced)
    out = kn5_slim.write(after)
    kn5_slim.check_same_look(before, kn5_slim.parse(out), hidden, replaced)
    assert len(out) < len(blob)
    k = kn5_slim.parse(out)
    names = [n.name for n in k.root.children]
    assert names == ["ROAD_a", "ROAD_b", "1WALL_fence", "NIGHT_only"]
    assert st["removed_meshes"] == 2 and st["merged_textures"] == 1 and st["placeholder_textures"] == 1
    assert [t[1] for t in k.textures] == ["road.dds", "far.dds", "grass.dds"]
    assert k.materials[1].textures[0][2] == "road.dds"
    assert len(k.root.children[0].vertices) == 4            # 7 → 4（重複 2・未使用 1）
    far = Image.open(__import__("io").BytesIO(dict((t[1], t[2]) for t in k.textures)["far.dds"]))
    assert far.size == (4, 4) and far.convert("RGBA").getpixel((0, 0)) == (10, 200, 10, 255)


def test_check_same_look_catches_changed_faces_and_textures():
    blob = kn5_slim.write(_kn5())
    hidden, replaced = kn5_slim.hidden_meshes(INI), kn5_slim.replaced_slots(INI)
    bad = kn5_slim.parse(blob); kn5_slim.slim(bad, hidden, replaced)
    bad.root.children[1].vertices = bad.root.children[1].vertices.copy(); bad.root.children[1].vertices[0, 0] += 0.01
    with pytest.raises(ValueError, match="面が変わった"):
        kn5_slim.check_same_look(kn5_slim.parse(blob), bad, hidden, replaced)
    bad = kn5_slim.parse(blob); kn5_slim.slim(bad, hidden, replaced)
    bad.textures = [(k, n, _dds((0, 0, 0)) if n == "grass.dds" else b) for k, n, b in bad.textures]
    with pytest.raises(ValueError, match="画像の中身"):
        kn5_slim.check_same_look(kn5_slim.parse(blob), bad, hidden, replaced)
    bad = kn5_slim.parse(blob); kn5_slim.slim(bad, set(), replaced)
    bad.root.children = bad.root.children[:-1]
    with pytest.raises(ValueError, match="部品の並び"):
        kn5_slim.check_same_look(kn5_slim.parse(blob), bad, set(), replaced)


def test_slim_track_copies_folder_and_drops_only_unreferenced_images(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "extension" / "trees").mkdir(parents=True)
    (src / "extension" / "ext_config.ini").write_text(INI + "\n[X]\nRESOURCE_FILE_0=used.dds\n", "utf-8")
    (src / "extension" / "used.dds").write_bytes(b"u")
    (src / "extension" / "unused.dds").write_bytes(b"x")
    (src / "extension" / "trees" / "deep.dds").write_bytes(b"d")   # 下のフォルダは対象外
    (src / "s1" / "ai").mkdir(parents=True); (src / "s1" / "ai" / "fast_lane.ai").write_bytes(b"ai")
    (src / "track.kn5").write_bytes(kn5_slim.write(_kn5()))
    slim_track.main(src, dst)
    files = sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file())
    assert files == ["extension/ext_config.ini", "extension/trees/deep.dds", "extension/used.dds", "s1/ai/fast_lane.ai", "track.kn5"]
    assert (dst / "track.kn5").stat().st_size < (src / "track.kn5").stat().st_size
    with pytest.raises(SystemExit):
        slim_track.main(src, dst)   # 空でない出力先には書かない
