from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from yabitsu import acdata, ailine, kn5, kominoge_ai, layouts
from yabitsu.crosssection import Section
from yabitsu.manifest import Manifest


def road():
    s = np.arange(601.)
    zeros = np.zeros_like(s)
    widths = np.full_like(s, 3.)
    return Section(s, (s - 300.) / 100., s, s / 20., np.full_like(s, np.pi / 2), zeros,
                   np.full_like(s, 2), zeros.astype(bool), widths, widths, zeros, zeros)


def diverge(sec, direction):
    offset = np.zeros_like(sec.s)
    offset[275:326] = np.sin(np.linspace(0., np.pi, 51)) ** 2
    left = sec.hw_left - offset
    right = sec.hw_right - offset
    return replace(sec, x=sec.x - direction * offset, hw_left=left, hw_right=right)


@pytest.mark.parametrize("direction", [1, -1])
def test_ai_diversion_keeps_outside_point_attributes(tmp_path, direction):
    original = road()
    changed = diverge(original, direction)
    before = ailine.write_fast_lane(tmp_path / "before.ai", original, direction)
    candidate = ailine.write_fast_lane(tmp_path / "candidate.ai", changed, direction)
    payload, metrics = kominoge_ai.patch_ai(before.read_bytes(), candidate.read_bytes(),
                                             original.n, direction, (275, 325))
    final = tmp_path / "after.ai"
    final.write_bytes(payload)
    left, right = ailine.read_fast_lane(before), ailine.read_fast_lane(final)
    np.testing.assert_array_equal(right["pos"][:275], left["pos"][:275])
    np.testing.assert_array_equal(right["pos"][326:], left["pos"][326:])
    np.testing.assert_array_equal(right["extra"]["side_left"][:275], left["extra"]["side_left"][:275])
    np.testing.assert_array_equal(right["extra"]["side_right"][326:], left["extra"]["side_right"][326:])
    assert right["pos"][300, 0] == -direction
    assert right["extra"]["side_left"][300] == 2.
    assert np.isclose(right["length"][-1], ailine.read_fast_lane(candidate)["length"][-1])
    assert metrics["moved_points"] == 49
    assert metrics["changed_grid_cells"] > 0
    assert metrics["outside_positions_and_edges_byte_equal"]


def test_ai_rejects_candidate_movement_outside_permitted_rows(tmp_path):
    original = road()
    before = ailine.write_fast_lane(tmp_path / "before.ai", original, 1)
    candidate = ailine.write_fast_lane(tmp_path / "candidate.ai", diverge(original, 1), 1)
    with pytest.raises(ValueError, match="範囲外"):
        kominoge_ai.patch_ai(before.read_bytes(), candidate.read_bytes(), original.n, 1, (280, 320))


def test_replay_cameras_change_selected_block_only(tmp_path):
    original = road()
    layout = SimpleNamespace(direction=1)
    before_cameras = layouts.cameras(original, layout)
    changed_cameras = layouts.cameras(diverge(original, 1), layout)
    ini = acdata.write_cameras_ini(tmp_path / "before.ini", before_cameras)
    raw = ini.read_bytes()
    patched, report = kominoge_ai.patch_cameras(raw, changed_cameras, [2])
    assert patched.split(b"[CAMERA_2]")[0] == raw.split(b"[CAMERA_2]")[0]
    assert patched.split(b"[CAMERA_3]")[1] == raw.split(b"[CAMERA_3]")[1]
    assert report[0]["id"] == 2
    assert report[0]["forward_after"] != report[0]["forward_before"]


def test_game_mesh_contact_checks_between_ai_points(tmp_path):
    sec = road()
    ai = ailine.write_fast_lane(tmp_path / "test.ai", sec, 1).read_bytes()
    metrics = {"points": sec.n, "updated_rows": [100, 110]}
    fn = tmp_path / "road.kn5"
    for stop in (110.1, 105.1):
        manifest = Manifest(tmp_path / "source")
        manifest.add_material("asphalt", color=(.2, .2, .2))
        vertices = np.array([[-4, 99.9], [4, 99.9], [4, stop], [-4, stop]])
        manifest.add_mesh("test", "1ROAD_kominoge_00",
                          np.c_[vertices, vertices[:, 1] / 20], np.array([[0, 1, 2, 3]]),
                          vertices, "asphalt")
        kn5.write_from_manifest(manifest.save(), "test", fn)
        if stop > 110.:
            result, _ = kominoge_ai._check_course(tmp_path, [fn.name], ai, metrics, [], [])
            assert result["kn5_route_contact_samples"] == 41
            assert result["kn5_max_height_difference_m"] < 1e-5
        else:
            with pytest.raises(ValueError, match=r"点 105\.25"):
                kominoge_ai._check_course(tmp_path, [fn.name], ai, metrics, [], [])
