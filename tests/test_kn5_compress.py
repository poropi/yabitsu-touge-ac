import io
import struct
import zipfile

import numpy as np
import pytest
from PIL import Image

from yabitsu import dxt, kn5_compress, kn5_slim
from yabitsu.kn5 import NODE_BASE, dds_bytes
from scripts import shrink_track
from tests.test_kn5_slim import _mesh, _quad


def _smooth(w, h=None, alpha=None, seed=0):
    h = h or w
    y, x = np.mgrid[:h, :w]
    a = np.stack([80 + 3 * x % 120 + seed, 90 + 2 * y % 100, 100 + (x + y) % 90, x], -1).astype(np.uint8)
    a[..., 3] = 255 if alpha is None else alpha
    return Image.fromarray(a, "RGBA")


def _noise(size, seed=4):
    a = np.random.default_rng(seed).integers(0, 255, (size, size, 4), np.uint8)
    a[..., 3] = 255
    return Image.fromarray(a, "RGBA")


def _decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"), np.int16)


def _mat(name, slots, shader="ksPerPixelNM"):
    return kn5_slim.Material(name, shader, b"\x00\x00" + struct.pack("<i", 1),
                             [("ksDiffuse", struct.pack("<10f", *[0.5] * 10))], [(s, i, t) for i, (s, t) in enumerate(slots)])


def _kn5():
    cut = np.zeros((32, 32), np.uint8); cut[:, 16:] = 255
    textures = [(0, "wall.dds", dds_bytes(_smooth(32))),
                (0, "leaf.dds", dds_bytes(_smooth(32, alpha=cut, seed=1))),
                (0, "wall_bump.dds", dds_bytes(_smooth(32, seed=2))),
                (0, "rock_nm.dds", dds_bytes(_smooth(32, seed=3))),
                (0, "sign.dds", dds_bytes(_noise(32))),
                (0, "maps.dds", dds_bytes(_smooth(32, seed=5))),
                (0, "odd.dds", dds_bytes(_smooth(30, 18, seed=6)))]
    materials = [_mat("wall", [("txDiffuse", "wall.dds"), ("txNormal", "wall_bump.dds"), ("txMaps", "maps.dds")]),
                 _mat("leaf", [("txDiffuse", "leaf.dds")]), _mat("rock", [("txDiffuse", "rock_nm.dds")]),
                 _mat("sign", [("txDiffuse", "sign.dds")]), _mat("odd", [("txDiffuse", "odd.dds")])]
    root = kn5_slim.Node(NODE_BASE, "root", True, matrix=struct.pack("<16f", *np.eye(4).ravel()))
    root.children = [_mesh(m.name.upper(), i, *_quad(float(i))) for i, m in enumerate(materials)]
    return kn5_slim.Kn5(b"sc6969" + struct.pack("<i", 5), textures, materials, root)


def _fourcc(b):
    return b[84:88]


def _mips(b):
    return struct.unpack("<I", b[28:32])[0]


def test_dxt_is_close_and_keeps_binary_alpha_and_block_counts():
    img = np.asarray(_smooth(64))
    out = kn5_compress.dds([Image.fromarray(img)], "DXT1")
    assert np.abs(_decode(out) - img).mean() < 3
    cut = np.zeros((16, 16), np.uint8); cut[:, 7:] = 255
    out = _decode(kn5_compress.dds([_smooth(16, alpha=cut)], "DXT5"))
    assert (out[:, :7, 3] == 0).all() and (out[:, 7:, 3] == 255).all()
    for w, h in [(1, 1), (2, 2), (8, 4), (26, 17)]:
        n = ((w + 3) // 4) * ((h + 3) // 4)
        assert len(dxt.compress(np.zeros((h, w, 4), np.uint8), "DXT1")) == 8 * n
        assert len(dxt.compress(np.zeros((h, w, 4), np.uint8), "DXT5")) == 16 * n


def test_kinds_come_from_slots():
    kinds = kn5_compress.textures_by_kind(_kn5())
    assert kinds == {"wall.dds": "color", "leaf.dds": "color", "wall_bump.dds": "normal",
                     "sign.dds": "color", "odd.dds": "color"}   # txMaps と、色の枠で使う _nm は除く


def test_compress_color_keeps_mips_shape_and_rounds_up_odd_sizes():
    before = _kn5()
    after = kn5_slim.parse(kn5_slim.write(before))
    rows = {r[0]: r[1] for r in kn5_compress.compress(after)}
    assert rows == {"wall.dds": "DXT1", "leaf.dds": "DXT5", "sign.dds": kn5_compress.KEPT, "odd.dds": "DXT1"}
    at, bt = {n: b for _, n, b in after.textures}, {n: b for _, n, b in before.textures}
    for n in ("wall_bump.dds", "rock_nm.dds", "maps.dds", "sign.dds"):
        assert at[n] == bt[n]
    assert _mips(at["wall.dds"]) == _mips(bt["wall.dds"]) == 6
    assert Image.open(io.BytesIO(at["odd.dds"])).size == (32, 20)
    kn5_compress.check_same_except_images(before, after, {n for n, f in rows.items() if f != kn5_compress.KEPT})


def test_check_catches_shape_and_big_image_changes():
    before = _kn5()
    after = kn5_slim.parse(kn5_slim.write(before))
    changed = {r[0] for r in kn5_compress.compress(after) if r[1] != kn5_compress.KEPT}
    bad = kn5_slim.parse(kn5_slim.write(after))
    bad.textures = [(k, n, kn5_compress.dds([Image.new("RGBA", (32, 32), (0, 0, 0, 255))], "DXT1") if n == "wall.dds" else b)
                    for k, n, b in bad.textures]
    with pytest.raises(ValueError, match="変わりすぎた"):
        kn5_compress.check_same_except_images(before, bad, changed)
    bad = kn5_slim.parse(kn5_slim.write(after))
    bad.root.children[0].vertices = bad.root.children[0].vertices + 0.01
    with pytest.raises(ValueError, match="面が変わった"):
        kn5_compress.check_same_except_images(before, bad, changed)


def _track(tmp_path):
    src = tmp_path / "src"
    (src / "extension" / "trees").mkdir(parents=True)
    (src / "extension" / "ext_config.ini").write_text(
        "[SHADER_REPLACEMENT_0]\nMATERIALS=x\nRESOURCE_0=txDiffuse\nRESOURCE_FILE_0=ground.dds\n"
        "RESOURCE_1=txNormal\nRESOURCE_FILE_1=ground_nm.dds\n", "utf-8")
    (src / "extension" / "ground.dds").write_bytes(dds_bytes(_smooth(64)))
    (src / "extension" / "ground_nm.dds").write_bytes(dds_bytes(_smooth(64, seed=9)))
    (src / "extension" / "loose.dds").write_bytes(dds_bytes(_smooth(64, seed=7)))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("tree.ini", "[BASIC]\n"); z.writestr("leaf.dds", dds_bytes(_smooth(64))); z.writestr("leaf_nm.dds", dds_bytes(_smooth(64, seed=8)))
    (src / "extension" / "trees" / "oak.zip").write_bytes(buf.getvalue())
    (src / "track.kn5").write_bytes(kn5_slim.write(_kn5()))
    return src


def test_shrink_track_color_pass(tmp_path):
    src, dst = _track(tmp_path), tmp_path / "dst"
    shrink_track.main(src, dst, ["color"], tmp_path / "r.tsv")
    assert _fourcc((dst / "extension" / "ground.dds").read_bytes()) == b"DXT1"
    for rel in ("extension/ground_nm.dds", "extension/loose.dds", "extension/ext_config.ini"):   # 凹凸用・枠の分からない物はそのまま
        assert (dst / rel).read_bytes() == (src / rel).read_bytes()
    z = zipfile.ZipFile(dst / "extension" / "trees" / "oak.zip")
    assert z.namelist() == ["tree.ini", "leaf.dds", "leaf_nm.dds"]
    assert _fourcc(z.read("leaf.dds")) == b"DXT1" and z.read("leaf_nm.dds") == zipfile.ZipFile(src / "extension" / "trees" / "oak.zip").read("leaf_nm.dds")
    assert (dst / "track.kn5").stat().st_size < (src / "track.kn5").stat().st_size
    assert (tmp_path / "r.tsv").read_text("utf-8").count("\n") > 3
    with pytest.raises(SystemExit):
        shrink_track.main(src, dst, ["color"])


def test_shrink_track_normal_pass_only_touches_normals(tmp_path):
    src, dst = _track(tmp_path), tmp_path / "dst"
    shrink_track.main(src, dst, ["normal"])
    assert _fourcc((dst / "extension" / "ground_nm.dds").read_bytes()) == b"DXT1"
    assert (dst / "extension" / "ground.dds").read_bytes() == (src / "extension" / "ground.dds").read_bytes()
    k = kn5_slim.parse((dst / "track.kn5").read_bytes())
    t = {n: b for _, n, b in k.textures}
    assert _fourcc(t["wall_bump.dds"]) == b"DXT1" and _fourcc(t["wall.dds"]) != b"DXT1"


def _kn5_two(textures, mats):
    root = kn5_slim.Node(NODE_BASE, "root", True, matrix=struct.pack("<16f", *np.eye(4).ravel()))
    root.children = [_mesh(f"M_{m[0]}", i, *_quad(float(i))) for i, m in enumerate(mats)]
    return kn5_slim.Kn5(b"sc6969" + struct.pack("<i", 5), textures,
                        [_mat(n, [(s, t)], "ksPerPixel") for n, s, t in mats], root)


def test_merge_shares_identical_images_only_when_safe(tmp_path):
    from yabitsu import kn5_merge
    big = dds_bytes(_smooth(256))                      # 256 KB を超える同じ画像
    other = dds_bytes(_smooth(256, seed=40))
    taken = dds_bytes(_smooth(256, seed=50))
    gravel = dds_bytes(_smooth(256, seed=60))
    a = _kn5_two([(0, "rock.dds", big), (0, "gravel_a.dds", gravel), (0, "wall.dds", taken)],
                 [("rock", "txDiffuse", "rock.dds"), ("gravel", "txDiffuse", "gravel_a.dds"), ("wall", "txDiffuse", "wall.dds")])
    b = _kn5_two([(0, "rock2.dds", big), (0, "gravel_b.dds", other), (0, "wall.dds", taken)],
                 [("Rock", "txDiffuse", "rock2.dds"), ("gravel", "txDiffuse", "gravel_b.dds"), ("wall", "txDiffuse", "wall.dds")])
    src = tmp_path / "src"; (src / "extension" / "parts").mkdir(parents=True)
    ini = "[SHADER_REPLACEMENT_...]\nACTIVE=1\nCONDITION=NIGHT\nMATERIALS=wall\nRESOURCE_0=txDiffuse\nRESOURCE_FILE_0=n.dds\n"
    (src / "extension" / "ext_config.ini").write_text(ini, "utf-8")
    (src / "extension" / "parts" / "night.ini").write_text(ini, "utf-8")
    (src / "a.kn5").write_bytes(kn5_slim.write(a)); (src / "b.kn5").write_bytes(kn5_slim.write(b))
    shrink_track.main(src, tmp_path / "dst", ["merge"])
    dst = tmp_path / "dst"
    merged = sorted(p.name for p in (dst / "extension").glob("mg_*.dds"))
    assert len(merged) == 1                                  # gravel は名前が同じで中身が違う、wall は設定で差し替え済み
    assert (dst / "extension" / merged[0]).read_bytes() == big
    text = (dst / "extension" / "ext_config.ini").read_text("utf-8")
    assert text.startswith(ini.rstrip("\n")) and "MATERIALS=Rock, rock" in text and "RESOURCE_FILE_0=" + merged[0] in text
    assert (dst / "extension" / "parts" / "merged_textures.ini").is_file()
    ka = {n: x for _, n, x in kn5_slim.parse((dst / "a.kn5").read_bytes()).textures}
    kb = {n: x for _, n, x in kn5_slim.parse((dst / "b.kn5").read_bytes()).textures}
    assert len(ka["rock.dds"]) < 1024 and ka["gravel_a.dds"] == gravel and ka["wall.dds"] == taken
    assert len(kb["rock2.dds"]) < 1024 and kb["gravel_b.dds"] == other
    sums = {"a.kn5": kn5_merge.summarize(a), "b.kn5": kn5_merge.summarize(b)}
    groups = kn5_merge.plan(sums, ini)
    bad = kn5_slim.parse(kn5_slim.write(a)); kn5_merge.apply_one("a.kn5", bad, groups)
    bad.textures = [(k, n, x if n != "gravel_a.dds" else other) for k, n, x in bad.textures]
    with pytest.raises(ValueError, match="見える画像"):
        kn5_merge.check_one(a, bad, groups)


def test_ai_pass_keeps_points_and_nearest_neighbours(tmp_path):
    from types import SimpleNamespace
    from yabitsu import ailine
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    sec = SimpleNamespace(x=np.cos(t) * 120, y=np.sin(t) * 80, z=np.zeros_like(t), hw_left=np.full_like(t, 3),
                          hw_right=np.full_like(t, 3), slope=np.zeros_like(t), curvature=np.full_like(t, 0.01))
    src = tmp_path / "src"; (src / "extension").mkdir(parents=True)
    (src / "extension" / "ext_config.ini").write_text("", "utf-8")
    ailine.write_fast_lane(src / "lay" / "ai" / "fast_lane.ai", sec, 1)
    (src / "track.kn5").write_bytes(kn5_slim.write(_kn5()))
    shrink_track.main(src, tmp_path / "dst", ["ai"])
    a, b = ailine.read_fast_lane(src / "lay" / "ai" / "fast_lane.ai"), ailine.read_fast_lane(tmp_path / "dst" / "lay" / "ai" / "fast_lane.ai")
    assert np.array_equal(a["pos"], b["pos"]) and all(np.array_equal(a["extra"][k], b["extra"][k]) for k in a["extra"])
    assert b["grid"]["neighbours"] == 3 and (b["grid"]["cols"], b["grid"]["rows"]) == (a["grid"]["cols"], a["grid"]["rows"])
    for ca, cb in zip(a["grid"]["cells"], b["grid"]["cells"]):
        for x, y in zip(ca, cb):
            assert np.array_equal(x[:3], y)
    assert (tmp_path / "dst" / "track.kn5").read_bytes() == (src / "track.kn5").read_bytes()
    assert (tmp_path / "dst" / "lay" / "ai" / "fast_lane.ai").stat().st_size < (src / "lay" / "ai" / "fast_lane.ai").stat().st_size / 2
