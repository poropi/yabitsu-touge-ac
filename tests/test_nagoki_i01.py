import importlib.util
from io import BytesIO
import struct
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from scripts import nagoki_i01, nagoki_i01_deploy
from yabitsu import kn5, kn5_patch, nagoki_checks, nagoki_legacy, nagoki_signals, nagoki_start, nagoki_surface, nagoki_trees
from yabitsu.acobjects import Dummy
from yabitsu.manifest import Manifest


def test_clip_keeps_road_and_texture_edges():
    triangle = np.array([[[0, 0, 10, 0, 0], [2, 0, 12, 1, 0], [0, 2, 10, 0, 1]]], float)
    region = box(-1, -1, 1, 3)
    clipped = nagoki_start.clip_triangles(triangle, region, difference=True)
    assert len(clipped) == 1
    assert np.all(clipped[..., 0] >= 1)
    assert np.allclose(clipped[..., 2], 10 + clipped[..., 0])
    assert np.allclose(clipped[..., 3:], clipped[..., :2] / 2)
    a, b, c = clipped[0, :, :3]
    assert np.cross(b - a, c - a)[2] > 0


def test_paint_follows_road_height_on_both_sides_of_a_break():
    road = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]],
                     [[1, 0, 0], [2, 0, 1], [1, 1, 0]]])
    mark = np.array([[[.75, .1, 9, 0, 0], [1.6, .1, 9, 1, 0], [1., .5, 9, 0, 1]]])
    ground = nagoki_start.Surfaces(road)
    result = nagoki_start.project_onto(mark, ground, .016)
    centers = result[:, :, :3].mean(1)
    assert len(result) > 1
    assert np.allclose(centers[:, 2] - ground.height(centers[:, :2]), .016)


def test_kn5_patch_keeps_original_road_node_bytes(tmp_path):
    m = Manifest(tmp_path)
    m.add_material("surface", color=(.4, .4, .4))
    args = ([(0, 0, 0), (1, 0, .1), (0, 1, 0)], [(0, 1, 2)], [(0, 0), (1, 0), (0, 1)], "surface")
    m.add_mesh("town", "1ROAD_existing", *args)
    m.add_mesh("town", "old_sign", *args, cast_shadows=False, lod_out=123)
    before = kn5.write_from_manifest(m.save(), "town", tmp_path / "before.kn5")
    after = tmp_path / "after.kn5"
    sign = kn5.read_kn5(before)["root"]["children"][1]
    assert sign["lod"] == (0, 123)
    assert not sign["cast_shadows"]
    with kn5_patch.open_flat(before) as old:
        edits = {"old_sign": b""}
        old.patch(after, edits)
        kn5_patch.verify_patch(old, after, edits)
        with kn5_patch.open_flat(after) as new:
            assert list(new.nodes) == ["1ROAD_existing"]
            assert new.inventory()["1ROAD_existing"] == old.inventory()["1ROAD_existing"]


def test_forest_removal_requires_root_inside_scope():
    scope, covered, foreground = box(0, 0, 10, 10), box(1, 1, 4, 4), box(5, 5, 15, 15)
    geom = scope, covered, foreground
    assert nagoki_trees.removal((2, 2), "broadleaf", geom)
    assert nagoki_trees.removal((7, 7), "sugi", geom)
    assert not nagoki_trees.removal((7, 7), "hinoki", geom)
    assert not nagoki_trees.removal((11, 7), "sugi", geom)


def test_night_removal_preserves_other_lights_and_updates_indices():
    before = b"""[MATERIAL_ADJUSTMENT_...]
DESCRIPTION=ENV_STREET
MATERIALS=env_lamp

[LIGHT_SERIES_...]
DESCRIPTION=ENV_STREET
POSITION_0=outside
POSITION_1=remove
POSITION_2=elsewhere

[LIGHT_SERIES_...]
DESCRIPTION=ANOTHER
POSITION_0=remove
"""
    after = nagoki_i01.night_text(before, {"old_street_positions": ["remove"]})
    assert b"POSITION_0=outside\nPOSITION_1=elsewhere" in after
    assert after.endswith(b"DESCRIPTION=ANOTHER\nPOSITION_0=remove\n")
    assert b"MATERIALS=env_lamp" in after


def test_model_section_is_appended_without_rewriting_original():
    raw = b"[MODEL_0]\r\nFILE=yabitsu_nagoki.kn5\r\n[MODEL_10]\r\nFILE=other.kn5\r\n"
    patched = nagoki_i01.model_line(raw)
    assert patched.startswith(raw)
    assert b"[MODEL_11]\r\nFILE=yabitsu_nagoki_start.kn5\r\n" in patched
    with pytest.raises(ValueError, match="already present"):
        nagoki_i01.model_line(patched)


def lamp_names():
    source = nagoki_start.asset_source("signal") / "layout.json"
    return [name for row in json.loads(source.read_text())["fixtures"] for name in row.get("lamp_objects", [])]


def test_signal_bundle_matches_o07():
    lamps = lamp_names()
    assert len(lamps) == len(set(lamps)) == 42
    assert "script.update" in nagoki_signals.bundle(lamps)
    with pytest.raises(ValueError, match="灯の対応不一致"):
        nagoki_signals.bundle(lamps[:-1])


def test_full_signal_timing_and_csp_binding(tmp_path):
    # The same phase table is always checked, including on hosts without Lua.
    program = (nagoki_signals.SOURCES / "signal_program.lua").read_text()
    group, phases = program.split("phases = {")
    head_names = set(re.findall(r"'([VP]\d+)'", group))
    assert head_names == {f"{prefix}{i}" for prefix in ("V", "P") for i in range(1, 9)}
    rows = [dict(re.findall(r"(\w+) = '?([a-z0-9]+)'?", body))
            for body in re.findall(r"\{([^{}]+)\}", phases)]
    assert [int(row["seconds"]) for row in rows] == [26, 6, 2, 4, 3, 20, 6, 2, 3, 6, 3, 3]
    assert ["".join(row.get(k, "red")[0] for k in ("highway", "north", "south", "walkSide", "walkHighway"))
            for row in rows] == ["grrgr", "grrbr", "grrrr", "yrrrr", "rrrrr", "rggrg",
                                  "rggrb", "rggrr", "ryyrr", "rrrrr", "rryrr", "rrrrr"]
    assert [i for i, row in enumerate(rows) if row.get("arrowRight") == "true"] == [9]
    assert "blinkHalfMs = 500" in program
    lua = os.environ.get("NAGOKI_LUA") or shutil.which("lua5.1") or shutil.which("lua")
    if lua is None:
        return
    bundle = tmp_path / "nagoki_signals.lua"
    bundle.write_text(nagoki_signals.bundle(lamp_names()))
    subprocess.run([lua, "tests/test_nagoki_signal_cycle.lua", str(bundle), str(nagoki_signals.SOURCES)],
                   check=True, timeout=10)


def test_visible_pavement_takes_precedence_over_hidden_terrain():
    tri = np.array([[[0, 0, 1], [2, 0, 1], [0, 2, 1]]])
    ground = nagoki_start.Ground(tri[:0], tri, tri[:0], lambda x, y: np.full(len(x), .7))
    assert ground.base(np.array([[.25, .25]]))[0] == 1


def test_production_geometry_gate_rejects_feet_moved_ten_centimetres(tmp_path):
    xyz = np.array([[1440., -5360., 100], [1480., -5360., 100], [1440., -5320., 100]])
    faces = np.array([[0, 1, 2]])
    m = Manifest(tmp_path)
    m.add_material("asphalt", color=(.4, .4, .4))
    m.add_mesh("main", "1ROAD_test", xyz, faces, np.zeros((3, 2)), "asphalt")
    m.add_empty("objects", Dummy("AC_START_0", (1450., -5350., 100.3), 0.))
    data = m.save()
    road = kn5.write_from_manifest(data, "main", tmp_path / "yabitsu_main.kn5")
    kn5.write_from_manifest(data, "objects", tmp_path / "s1_up_objects.kn5")
    ground = nagoki_start.Ground(xyz[faces], xyz[faces[:0]], xyz[faces[:0]],
                                 lambda x, y: np.full(len(x), 100.))
    foot = np.array([[1450., -5350., 100.]])
    geometry = {"foot": (foot, faces[:0]), "LINES_paint": (xyz + [0, 0, .01], faces)}
    placement = {"height_checks": {"feet": {"foot": [0]}, "floors": []}}
    with kn5_patch.open_flat(road) as flat:
        def verify():
            nagoki_i01.verify_geometry(tmp_path, tmp_path, ground, flat, flat, geometry, placement, final=True)
        verify()
        foot[:, 2] += .10
        with pytest.raises(ValueError, match="当たりまたは高さ"):
            verify()
    result = nagoki_start.read(tmp_path / "checks_final_i01.json")
    assert result["height"]["bad_feet"]["foot"]["max_m"] == pytest.approx(.10)
    assert not result["height"]["bad_paint"]


def test_vertical_collision_is_checked_triangle_by_triangle():
    wall = np.array([[[.5, .5, 0], [.5, .5, 2], [.5, 1.5, 2]]])
    assert nagoki_i01.carriageway_hits(wall, box(0, 0, 2, 2)) == 1


def flat_fixture(tmp_path):
    m = Manifest(tmp_path)
    m.add_material("surface", color=(.4, .4, .4))
    verts = [(0, 0, 1), (2, 0, 1), (0, 2, 1), (3, 0, 1), (4, 0, 1), (3, 1, 1)]
    m.add_mesh("town", "1ROAD_town_sidewalk_00", verts, [(0, 1, 2), (3, 4, 5)],
               np.asarray(verts)[:, :2], "surface")
    m.add_mesh("town", "1WALL_town_block_000", [(0, 0, 0), (0, 1, 0), (0, 0, 1)],
               [(0, 1, 2)], [(0, 0)] * 3, "surface")
    return kn5.write_from_manifest(m.save(), "town", tmp_path / "fixture.kn5")


def test_clip_edit_preserves_disjoint_triangle_and_index_only_patch(tmp_path):
    path = flat_fixture(tmp_path)
    with kn5_patch.open_flat(path) as flat:
        node = flat.nodes["1ROAD_town_sidewalk_00"]
        original, indices = node.mesh(flat.data)
        payload, count = nagoki_legacy.clip_edit(flat, node, box(-1, -1, 1, 3))
        edited = nagoki_checks.patch_in_memory(flat, {node.name: payload})
        vertices, faces = edited.nodes[node.name].mesh(edited.data)
        assert count == 1
        assert (kn5_patch.world_vertices(vertices)[:, 0] >= 1).all()
        assert any(np.array_equal(tri, original[indices[1]]) for tri in vertices[faces])

        payload = kn5_patch.indices_payload(flat, node, indices[1:])
        edited = nagoki_checks.patch_in_memory(flat, {node.name: payload})
        new_node = edited.nodes[node.name]
        vertices, faces = new_node.mesh(edited.data)
        np.testing.assert_array_equal(vertices, original)
        np.testing.assert_array_equal(faces, indices[1:])
        assert new_node.sphere == node.sphere and new_node.material == node.material


@pytest.mark.parametrize("coverage,dz,removed", [("none", 0, 0), ("partial", .1, 0),
                                                 ("full", -.1, 0), ("full", .004, 1)])
def test_changes_only_removes_walk_when_wholly_replaced_and_keeps_wall(tmp_path, monkeypatch, coverage, dz, removed):
    path = flat_fixture(tmp_path)
    monkeypatch.setattr(nagoki_legacy, "nearby", lambda node: True)
    monkeypatch.setattr(nagoki_legacy, "original_signals", lambda *args: [])
    monkeypatch.setattr(nagoki_legacy, "original_buildings", lambda *args: [])
    monkeypatch.setattr(nagoki_legacy, "select_lots", lambda *args: (box(0, 0, 2, 2), []))
    with kn5_patch.open_flat(path) as flat:
        name = "1ROAD_town_sidewalk_00"
        replacement = nagoki_legacy.tris(flat, flat.nodes[name])[:1] + (0, 0, dz)
        if coverage == "none":
            replacement = replacement[:0]
        if coverage == "partial":
            replacement[:, :, :2] *= .5
        shapes = {"road": box(0, 0, 2, 2), "walks": box(0, 0, 2, 2), "lots": box(0, 0, 2, 2),
                  "replacement_physics": nagoki_start.Surfaces(replacement)}
        edits, scope = nagoki_legacy.changes(flat, None,
            {"old_objects": [], "replacement_buildings": []}, shapes)
        assert scope["nodes"].get(name, 0) == removed
        assert "1WALL_town_block_000" not in edits


def test_verify_rejects_outside_file_change(tmp_path):
    base, overlay, stage, work = [tmp_path / part for part in ("base", "overlay", "stage", "work")]
    for path in (base, overlay, stage, work):
        path.mkdir()
    (base / "outside").write_text("old")
    (stage / "outside").write_text("changed")
    (overlay / "inside").write_text("new")
    shutil.copyfile(overlay / "inside", stage / "inside")
    nagoki_i01.dump(work / "backup_i01.json", nagoki_i01.package_inventory(base))
    nagoki_i01.dump(work / "scope_i01.json", {"added_files": ["inside"], "replaced_files": []})
    with pytest.raises(ValueError, match="名古木以外"):
        nagoki_i01.verify(base, overlay, stage, work)


def test_trial_assembler_refuses_official_package_or_ledger(tmp_path):
    path = Path("export/ac_tracks/_tools/assemble.py")
    spec = importlib.util.spec_from_file_location("assemble_i01_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for output, ledger in ((module.OUT, tmp_path / "ledger"),
                           (module.OUT / "i01", tmp_path / "ledger"),
                           (tmp_path / "trial", module.OUT / "ledger"),
                           (tmp_path / "trial", module.LEDGER),
                           (module.OUT.with_name("YABITSU") / "i01", tmp_path / "ledger")):
        with pytest.raises(ValueError, match="完成品"):
            module.assemble_i01(tmp_path / "base", tmp_path / "overlay", output, ledger)


def test_verified_trial_publishes_send_list(tmp_path, monkeypatch, capsys):
    source = importlib.util.spec_from_file_location("assemble_fixture", "export/ac_tracks/_tools/assemble.py")
    assemble = importlib.util.module_from_spec(source)
    source.loader.exec_module(assemble)
    base, overlay, stage = [tmp_path / name for name in ("before", "overlay", "staging")]
    base.mkdir()
    overlay.mkdir()
    for layout in nagoki_i01.LAYOUTS:
        raw = b"[MODEL_0]\r\nFILE=yabitsu_nagoki.kn5\r\n"
        rel = f"models_{layout}.ini"
        (base / rel).write_bytes(raw)
        (overlay / rel).write_bytes(nagoki_i01.model_line(raw))
    for rel in ("extension/ext_config.ini", "extension/parts/nagoki_signals.ini", "extension/nagoki_signals.lua"):
        path = overlay / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel)
    (base / "keep.txt").write_text("stable")
    original_ledger = tmp_path / "ledger.tsv"
    original_ledger.write_text("test baseline\n")

    m = Manifest(tmp_path / "manifest")
    xyz = np.array([[1440., -5360., 100], [1480., -5360., 100], [1440., -5320., 100]])
    faces = np.array([[0, 1, 2]])
    uv = np.array([[0., 0.], [1, 0], [0, 1]])
    m.add_material("road", color=(.5, .5, .5))
    m.add_mesh("main", "1ROAD_main_test", xyz, faces, uv, "road")
    m.add_mesh("town", "1ROAD_town_sidewalk_00", xyz + [41, 0, 0], faces, uv, "road")
    m.add_mesh("town", "town_lot_00", xyz + [0, 41, 0], faces, uv, "road")
    m.add_empty("objects", Dummy("AC_START_0", (1450., -5350., 100.3), 0.))
    manifest = m.save()
    for group, name in (("main", "yabitsu_main.kn5"), ("town", nagoki_i01.TOWN),
                        ("objects", "s1_up_objects.kn5")):
        kn5.write_from_manifest(manifest, group, base / name)
    group = nagoki_start.GROUP
    for j in range(42):
        mat = f"test_light_{j:02}"
        m.add_material(mat, color=(.9, .4, .3))
        m.add_mesh(group, f"lamp_test_{j:02}", xyz + [0, 0, 7], faces, uv, mat)
    m.add_material("fresh", color=(.7, .7, .7))
    m.add_mesh(group, "foot", xyz, faces, uv, "fresh")
    m.add_mesh(group, "LINES_paint", xyz + [0, 0, .010], faces, uv, "fresh")
    wire = xyz + [0, 0, 4]
    m.add_mesh(group, "nagoki_140_wire_test_fresh", wire, faces, uv, "fresh", lod_out=140)
    kn5.write_from_manifest(m.save(), group, overlay / f"{group}.kn5")
    before, delta = map(nagoki_i01.package_inventory, (base, overlay))
    monkeypatch.setattr(nagoki_i01, "immutable_inputs", lambda: {"fixture": "stable"})
    monkeypatch.setattr(nagoki_i01, "validate_sources", lambda spec: None)
    def cli(*args):
        monkeypatch.setattr("sys.argv", ["nagoki_i01", *map(str, args)])
        nagoki_i01.main()
    cli("snapshot", "--base", base, "--work", tmp_path, "--base-ledger", original_ledger)
    nagoki_i01.dump(tmp_path / "scope_i01.json", {
        "added_files": sorted(delta.keys() - before.keys()),
        "replaced_files": sorted(delta.keys() & before.keys()), "immutable_inputs": {"fixture": "stable"}})
    nagoki_i01.dump(tmp_path / "placement_i01.json", {"height_checks": {
        "floors": [], "feet": {"foot": [0]},
        "wires": {"wire_test": {"paths": [wire[:2].tolist()], "vertices": wire.tolist()}}}})
    assemble.assemble_i01(base, overlay, stage, tmp_path / "ledger_i01.tsv")
    cli("verify", "--base", base, "--work", tmp_path, "--overlay", overlay, "--stage", stage)
    stage.rename(tmp_path / "yabitsu")
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["nagoki_i01_deploy", "list", str(tmp_path)])
    nagoki_i01_deploy.main()
    assert len(capsys.readouterr().out.splitlines()) == 17
    assert nagoki_i01.package_inventory(base) == before
    assert (tmp_path / "yabitsu/keep.txt").read_text() == "stable"


def test_steps_flags_grid_height_drop_step_and_hole():
    old = np.array([[[-10, -10, 1.], [20, -10, 1.], [-10, 20, 1.]]])
    patch = np.array([[[0, 0, 1.], [2, 0, 1.], [0, 2, 1.]]])
    xy = np.array([[0., 0.]])
    nagoki_checks.require_steps(nagoki_checks.steps([old], [old], [patch], box(0, 0, 0, 0), xy))
    rise = nagoki_checks.steps([old], [old], [patch + (0, 0, .10)], box(0, 0, 0, 0), xy)
    assert rise["grid_outside_1cm"] and rise["new_edge_step_gt_5cm"]
    drop = nagoki_checks.steps([old], [old - (0, 0, .10)], [], box(0, 0, 1, 1), xy)
    assert drop["n_drop_ge_3cm"] and drop["grid_outside_1cm"]
    hole = nagoki_checks.steps([old], [], [], box(0, 0, 1, 1), xy)
    assert hole["holes_m2"] and hole["holes_samples"]
    for result in (rise, drop, hole):
        with pytest.raises(ValueError, match="合格条件"):
            nagoki_checks.require_steps(result)


def test_markings_follow_every_overlap_and_shift_is_detected():
    vertices = np.array([[0., 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    floor = np.array([[0., 0, 1.03], [1, 0, 1.03], [1, 2, 1.06], [0, 2, 1.06]])
    older = nagoki_surface.SurfaceStack(nagoki_surface.Surfaces(vertices[faces]))
    top = nagoki_surface.SurfaceStack(nagoki_surface.Surfaces(np.r_[vertices[faces], floor[faces]]))
    tri = nagoki_surface.place(vertices[faces], top, .010)
    marks = tri.reshape(-1, 3)
    meshes = {"FLOOR_x": (floor, faces), "LINES_x": (marks, np.arange(len(marks)).reshape(-1, 3)),
              "house": (np.array([[.5, .5, 1.0375]]), faces[:0])}
    markers = {"floors": ["FLOOR_x"], "feet": {"house": [0]}}
    nagoki_checks.examine_meshes(meshes, older, markers)
    marks[:, 2] -= .1
    with pytest.raises(ValueError, match="塗装"):
        nagoki_checks.examine_meshes(meshes, older, markers)


def test_apply_and_revert_keep_original_bytes_and_ledger(tmp_path):
    base, run = tmp_path / "official", tmp_path / "run"
    trial = run / "yabitsu"
    for p in (base, trial / "new"):
        p.mkdir(parents=True)
    (base / "keep").write_bytes(b"keep")
    (base / "edit").write_bytes(b"old")
    (trial / "keep").write_bytes(b"keep")
    (trial / "edit").write_bytes(b"edit")
    (trial / "new/new").write_bytes(b"new")
    ledger = tmp_path / "ledger.tsv"
    original = "相対パス\t出どころ\t根拠\t確かさ\t大きさ\tMD5\tPC照合\nkeep\told\tmeta\tok\t4\tfoo\tok\n"
    ledger.write_text(original)
    trial_ledger = run / "ledger_i01.tsv"
    trial_ledger.write_text("trial ledger")
    before = nagoki_i01.package_inventory(base)
    delta = {k: v for k, v in nagoki_i01.package_inventory(trial).items() if before.get(k) != v}
    nagoki_i01.dump(run / "backup_i01.json", before)
    nagoki_i01.dump(run / "verified_i01.json", {"delta": delta,
        "base_ledger_sha256": nagoki_i01.digest(ledger), "trial_ledger_sha256": nagoki_i01.digest(trial_ledger)})
    nagoki_i01_deploy.apply(run, base, ledger)
    assert nagoki_i01.package_inventory(base) == before | delta
    assert original.splitlines()[1] in ledger.read_text().splitlines()
    nagoki_i01_deploy.revert(run, base, ledger)
    assert nagoki_i01.package_inventory(base) == before
    assert ledger.read_text() == original
    assert not (base / "new").exists()



@pytest.mark.parametrize("pixel_format,block_bytes", [("DXT1", 8), ("DXT5", 16)])
def test_compressed_dds_mip_chain_and_shared_palette(tmp_path, pixel_format, block_bytes):
    image = Image.new("RGBA", (16, 8), (140, 160, 200, 90))
    dds = kn5.dds_bytes(image, pixel_format=pixel_format)
    assert dds[84:88] == pixel_format.encode()
    assert struct.unpack_from("<I", dds, 28) == (5,)
    assert len(dds) == 128 + (8 + 2 + 1 + 1 + 1) * block_bytes
    assert Image.open(BytesIO(dds)).getpixel((0, 0))[3] == (90 if pixel_format == "DXT5" else 255)

    m = Manifest(tmp_path)
    (tmp_path / "palette.dds").write_bytes(dds)
    for i in (1, 2):
        m.add_material(f"lamp_{i}", texture="palette.dds")
        m.add_mesh("test", f"lamp_{i}", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                   [(0, 0), (1, 0), (0, 1)], f"lamp_{i}")
    output = kn5.write_from_manifest(m.save(), "test", tmp_path / "palette.kn5")
    with kn5_patch.open_flat(output) as model:
        assert model.textures == ["palette.dds"]
        assert len(model.materials) == 2


def test_planar_paving_keeps_original_triangle_and_uvs():
    base = np.array([[[0., 0, 1], [2, 0, 1.2], [2, 2, 1.2]],
                     [[0., 0, 1], [2, 2, 1.2], [0, 2, 1.001]]])
    support = nagoki_surface.SurfaceStack(nagoki_surface.Surfaces(base))
    mark = np.array([[[.2, .1, 8., 0, 0], [1.8, .4, 8., 1, 0], [.2, 1.8, 8., 0, 1]]])
    result = nagoki_surface.place(mark, support, .01, seam_margin=.00034)
    assert len(result) == 1
    np.testing.assert_array_equal(result[..., [0, 1, 3, 4]], mark[..., [0, 1, 3, 4]])
    stats = nagoki_surface.paint_clearance(result, support)
    assert .009 <= stats["min_m"] <= stats["max_m"] <= .011


def test_covered_legacy_walk_is_hidden_without_changing_collision(tmp_path):
    path = flat_fixture(tmp_path)
    with kn5_patch.open_flat(path) as flat:
        name = "1ROAD_town_sidewalk_00"
        triangles = nagoki_legacy.tris(flat, flat.nodes[name])
        floor = nagoki_surface.surface([triangles[:1] + [0, 0, .008]])
        edits, additions, report = nagoki_legacy.hide_covered_floors(flat, floor, {})
        output = tmp_path / "hidden.kn5"
        flat.patch(output, edits, additions=additions)
        kn5_patch.verify_patch(flat, output, edits, additions=additions)
    nodes = {n["name"]: n for n in kn5.read_kn5(output)["root"]["children"]}
    assert nodes[name]["renderable"] and len(nodes[name]["indices"]) == 3
    hidden = nodes[name + "_i03_hidden"]
    assert not hidden["renderable"] and not hidden["cast_shadows"]
    with kn5_patch.open_flat(output) as flat:
        np.testing.assert_array_equal(nagoki_legacy.tris(flat, flat.nodes[name]), triangles[1:])
        np.testing.assert_array_equal(nagoki_legacy.tris(flat, flat.nodes[hidden["name"]]), triangles[:1])
    assert report[name] == {"triangles": 1, "area_m2": 2.0}
