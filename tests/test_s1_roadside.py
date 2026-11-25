from io import BytesIO
import json
import shutil

import numpy as np
import pytest

from yabitsu import acdata, config, kn5, kn5_patch, layouts, nagoki, town_objects
from yabitsu import kominoge_stage
from yabitsu import s1_roadside as roadside
from yabitsu import s1_roadside_asset as asset


def test_yellow_face_points_at_approaching_left_lane():
    road = np.array([[0., 0.], [0., 20.]])
    np.testing.assert_allclose(roadside.approach(road, [-4, 8]), [0, -1])
    np.testing.assert_allclose(roadside.approach(road, [4, 8]), [0, 1])
    np.testing.assert_allclose(roadside.approach(road[::-1], [-4, 8]), [0, -1])


def test_support_uses_highest_visible_ground():
    def tri(z):
        return [[-1, -1, z], [1, -1, z], [-1, 1, z]]

    patches = [
        roadside.GroundPatch("terrain", "field", np.array([tri(2)])),
        roadside.GroundPatch("walk", "asphalt", np.array([tri(2.2)])),
    ]
    support = roadside.highest_ground(patches, [-.2, -.4])
    assert support == (2.2, "walk")
    with pytest.raises(ValueError, match="接地面"):
        roadside.highest_ground(patches, [3, 3])


def test_model_ini_preserves_original_bytes_and_increments_highest_index():
    before = b"; comment\r\n[MODEL_2]\r\nFILE=old.kn5\r\n"
    after = roadside.add_model(before)
    assert after == before + (
        b"\r\n[MODEL_3]\r\nFILE=yabitsu_s1_roadside.kn5\r\n"
        b"POSITION=0,0,0\r\nROTATION=0,0,0\r\n"
    )
    with pytest.raises(ValueError, match="登録済み"):
        roadside.add_model(after)


def flat_mesh(parts):
    out = kn5._Out()
    out.raw(b"sc6969")
    out.pack("iii", 5, 0, 3)
    for mat in roadside.LEGACY_FACES:
        out.string(mat)
        out.string("ksPerPixel")
        out.pack("B?iii", 0, False, 0, 0, 0)
    out.pack("i", kn5.NODE_BASE)
    out.string("test")
    out.pack("i?", len(parts), True)
    out.pack("16f", *np.eye(4).ravel())
    for name, vertices, faces, uv, mat, visible in parts:
        pos = vertices @ kn5.C.T
        triangles = kn5._triangles(faces)
        normals = kn5._normals(pos, triangles)
        tangents = kn5._tangents(pos, uv, normals, triangles)
        kn5._write_mesh(out, name, pos, normals, uv, tangents, triangles,
                        list(roadside.LEGACY_FACES).index(mat), visible)
    return kn5_patch.Flat(out.b.getvalue())


def test_legacy_patch_preserves_nearby_non_bus_triangles(tmp_path):
    old = {"kind": "bus_stop", "points": [[35.4, 139.2]], "facing_deg": 37}
    other = dict(old, kind="pole", height=4, material="pole_grey")
    parts = town_objects.object_meshes([old, other], lambda x, y: x * 0 + 10, "fixture")
    parts = [part for part in parts if part[4] in roadside.LEGACY_FACES]
    flat = flat_mesh(parts)
    site = roadside.Stop("one", "中丸橋", town_objects._xy(old["points"][0]), 37)
    edits, bases, counts = roadside.legacy_edits(flat, "fixture", [site])
    assert bases == {"one": 10}
    assert counts == dict(roadside.LEGACY_FACES)
    out = BytesIO()
    flat.write_patch(out, edits)
    actual = kn5_patch.Flat(out.getvalue())
    assert "fixture_sign_bus" not in actual.nodes
    name = "fixture_pole_grey"
    before_v, before_f = flat.nodes[name].mesh(flat.data)
    after_v, after_f = actual.nodes[name].mesh(actual.data)
    np.testing.assert_array_equal(before_v, after_v)
    np.testing.assert_array_equal(before_f[(before_f >= 16).all(axis=1)], after_f)

    target = tmp_path / "after.kn5"
    target.write_bytes(out.getvalue())
    kn5_patch.verify_patch(flat, target, edits)

    wrong = roadside.Stop("wrong", "中丸橋", site.xy + [1, 1], 37)
    with pytest.raises(ValueError, match="旧標識"):
        roadside.legacy_edits(flat, "fixture", [wrong])


def test_replacement_marker_only_skips_legacy_bus():
    old = {"kind": "bus_stop", "points": [[35.4, 139.2]]}
    marked = dict(old, replacement="yabitsu_s1_roadside")
    height = lambda x, y: x * 0
    assert len(town_objects.object_meshes([old], height)) == 3
    assert town_objects.object_meshes([marked], height) == []


def test_world_frame_maps_local_front_and_keeps_handedness():
    stop = roadside.Stop("one", "中丸橋", np.array([4., 7.]))
    for front in ([0., 1.], [1., 0.], [-.6, .8]):
        p = asset.Placement(stop, np.array(front), 5.)
        np.testing.assert_allclose([0, -1] @ p.frame, front)
        assert np.linalg.det(p.frame) == pytest.approx(1)
        np.testing.assert_allclose(p.origin, [4, 7, 5])


def test_sources_have_19_signs_and_no_duplicate_nakamarubashi():
    if not (config.DATA_PROCESSED / "track_section.json").is_file():
        pytest.skip("通しの測点データがありません")
    s3, town, _ = roadside.sources()
    assert [stop.name for stop in [*s3, *town]] == [
        "名古木", "上原台", "上原台", "藤棚", "藤棚", "東中学校前", "中丸橋", "久保",
        "才戸入口", "小蓑毛", "鳥居前", "青年橋", "蓑毛中", "東中学校前", "上原入口",
        "上原入口", "名古木", "落合入口", "落合入口",
    ]
    assert {stop.key for stop in town} == {"osm_9421236582", "osm_9421236583"}


def test_nagoki_replacement_selects_osm_ids():
    from yabitsu.crosssection import Section

    section = config.DATA_PROCESSED / "track_section.json"
    if not section.is_file():
        pytest.skip("通しの測点データがありません")
    town = nagoki.load_town(Section.load_json(section))
    spec = town.spec
    assert spec["bus_stop_replacements"] == {
        9421236582: roadside.GROUP, 9421236583: roadside.GROUP,
    }
    assert {e["id"] for e in town._bus_stops} == spec["bus_stop_replacements"].keys()


def test_regenerating_s3_objects_keeps_replacement_flags(tmp_path, monkeypatch):
    from scripts import s3_roadside_objects

    required = [config.DATA_PROCESSED / name for name in ("track_section.json", "track_profile.npz")]
    required.append(config.DATA_RAW / "osm_s3_busstops.json")
    if not all(path.is_file() for path in required):
        pytest.skip("道ぞいの小物の生成資料がありません")
    for pattern in ("s1_roadside.json", "*_pavements.csv"):
        for src in config.DATA_MANUAL.glob(pattern):
            shutil.copyfile(src, tmp_path / src.name)
    monkeypatch.setattr(config, "DATA_MANUAL", tmp_path)
    s3_roadside_objects.main()
    output = json.loads((tmp_path / "s3_objects.json").read_text(encoding="utf-8"))
    spec = json.loads((tmp_path / "s1_roadside.json").read_text(encoding="utf-8"))
    marked = {obj["osm_id"] for obj in output["objects"] if obj.get("replacement") == roadside.GROUP}
    assert marked == set(spec["s3_osm_bus_stops"])


def test_optional_kn5s_preserve_all_current_model_inis(tmp_path):
    formal = config.PROJECT_ROOT / "export/ac_tracks/yabitsu"
    names = [layout.name for layout in layouts.load_layouts()]
    assert len(names) == 12
    if not all((formal / f"models_{name}.ini").is_file() for name in names):
        pytest.skip("正式版のモデル INI がありません")
    for name in ("yabitsu_trees_light.kn5", "yabitsu_nagoki_start.kn5"):
        (tmp_path / name).touch()
    without_roadside = {}
    for name in names:
        formal_ini = formal / f"models_{name}.ini"
        path = tmp_path / formal_ini.name
        acdata.write_models_ini(path, layouts.kn5_files(name, track_dir=tmp_path))
        before = formal_ini.read_bytes()
        without_roadside[name] = path.read_bytes()
        registered = roadside.model_files(before)
        expected = without_roadside[name]
        if roadside.FILENAME in registered:
            expected = roadside.add_model(expected)
        if kominoge_stage.MODEL in registered:
            # The local formal install appends Kominoge after the base layout build.
            expected = kominoge_stage.register_model(expected)
        assert expected == before

    (tmp_path / roadside.FILENAME).touch()
    for name in names:
        path = tmp_path / f"models_{name}.ini"
        acdata.write_models_ini(path, layouts.kn5_files(name, track_dir=tmp_path))
        assert path.read_bytes() == roadside.add_model(without_roadside[name])
    (tmp_path / "yabitsu_nagoki_start.kn5").unlink()
    assert "yabitsu_nagoki_start.kn5" not in layouts.kn5_files(names[0], track_dir=tmp_path)


def quad(x0, x1, y0, y1, z):
    a, b, c, d = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
    return np.array([[a, b, c], [a, c, d]], dtype=float)


@pytest.mark.parametrize(("defect", "message"), [
    ("wall", "擁壁"), ("floating", "裾の浮き"), ("buried", "埋まり"),
    ("road_delta", "車道との高さ"), ("on_road", "車道に重なる"),
])
def test_kn5_contact_gate_rejects_each_defect(defect, message):
    base_z = {"floating": 5.151, "buried": 4.799}.get(defect, 5.)
    bottom = quad(-.2, .2, -.2, .2, base_z)[:, ::-1]
    road_x = .15 if defect == "on_road" else .5
    road_z = {"road_delta": 5.301, "buried": base_z}.get(defect, 5.)
    patches = [
        roadside.GroundPatch("test.kn5/1GRASS_field", "field", quad(-2, 2, -2, 2, 5)),
        roadside.GroundPatch("test.kn5/1ROAD_town_carriageway_01", "asphalt",
                             quad(road_x, 3, -2, 2, road_z)),
    ]
    control = asset.verify_contact("one", quad(-.2, .2, -.2, .2, 5.)[:, ::-1],
                                   np.zeros(2), patches[:1] + [
        roadside.GroundPatch("test.kn5/1ROAD_s1_00", "asphalt", quad(.5, 3, -2, 2, 5)),
    ])
    assert control["footprint_clearance_max_m"] == pytest.approx(0)
    if defect == "wall":
        wall = np.array([[[.1, -.3, 4.], [.1, .3, 4.], [.1, 0., 6.]]])
        patches.append(roadside.GroundPatch("test.kn5/1WALL_fixture", "wall", wall))
    with pytest.raises(ValueError, match=message):
        asset.verify_contact("one", bottom, np.zeros(2), patches)


def test_survey_is_the_single_placement_source_and_selects_shape_per_id():
    s3, town, section = roadside.sources()
    spec = roadside.read_json(config.DATA_MANUAL / "s1_roadside.json")
    assert "towards_road_m" not in spec
    assert set(spec["positions"]) == {stop.key for stop in [*s3, *town]}
    stop = next(stop for stop in s3 if stop.key == "s3_16")
    assert stop.shape == "rect"
    assert [s.key for s in s3 + town if s.shape == "rect"] == ["s3_16"]
    assert stop.survey.s_m == pytest.approx(930.892)
    assert stop.survey.lat_m == pytest.approx(4.179)
    center, tangent = roadside.station_frame(section, stop.survey.s_m)
    np.testing.assert_allclose(center + stop.survey.lat_m * np.array([-tangent[1], tangent[0]]),
                               [1488.523, -4530.486], atol=1e-2)


def test_survey_relocates_only_across_the_road_and_keeps_the_whole_base_on_sidewalk():
    stop = roadside.Stop("test", "中丸橋", np.zeros(2), survey=roadside.SurveyPosition(
        123., -1.1, "sidewalk", "road", "survey.json"))
    corners = np.pad(quad(-.2, .2, -.2, .2, 0.)[:, ::-1], ((0, 0), (0, 0), (0, 5)))
    patches = [
        roadside.GroundPatch("test/1ROAD_s1_00", "asphalt", quad(-1., 1., -2., 2., 5.)),
        roadside.GroundPatch("test/1ROAD_s1_gutterR_00", "gutter", quad(1., 1.6, -2., 2., 4.9)),
        roadside.GroundPatch("test/1ROAD_track_sidewalk_001", "concrete", quad(1.6, 3., -2., 2., 5.1)),
    ]

    placement, check = asset.find_stop(stop, np.zeros(2), np.array([0., 1.]), patches, corners, 4.)
    assert check["target_surface_kind"] == "gutter"
    assert placement.placement_status == "survey"
    assert placement.surface_kind == "sidewalk"
    np.testing.assert_allclose(placement.stop.xy, [1.8, 0.], atol=asset.LATERAL_STEP_M)
    np.testing.assert_allclose(placement.front, [0., 1.])

    placement, check = asset.find_stop(stop, np.zeros(2), np.array([0., 1.]), patches[:2], corners, 4.)
    assert placement.placement_status == "surface_alternative"
    assert placement.surface_kind == "gutter"
    assert placement.stop.xy[1] == 0.
    assert check["chosen_contact_before_write"]["carriageway_overlap_m2"] == 0.

    placement, check = asset.find_stop(stop, np.zeros(2), np.array([0., 1.]), patches[:1], corners, 4.)
    assert placement is None
    assert check["closest_candidate_lat_m"] is None
