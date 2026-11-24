import pytest

from yabitsu import s1_signal_uehara as signal


def test_marks_only_uehara_and_rejects_an_incomplete_junction():
    originals = signal.roadside.read_json(signal.config.DATA_MANUAL / "s3_objects.json")["signals"]
    rows = [{k: v for k, v in row.items() if k != "replacement"} for row in originals]
    signal.mark_replacements(rows)
    assert rows == [row if row["note"] in signal.LEGACY_NOTES
                    else {k: v for k, v in row.items() if k != "replacement"} for row in originals]
    removed = signal.legacy_signals(rows)
    assert [row["kind"] for row in removed] == ["vehicle"] * 2 + ["pedestrian"] * 4
    assert len(rows) - len(removed) == 10
    with pytest.raises(ValueError, match="6"):
        signal.mark_replacements(rows[1:])


def test_cycle_matches_model_and_rejects_missing_or_extra_lamps():
    names = signal.lamp_names(signal.roadside.read_json(signal.SOURCE / "layout.json"))
    assert len(names) == 24
    script = signal.bundle(names)
    assert "expected one mesh" in script and "ksEmissive" in script
    with pytest.raises(ValueError, match="24"):
        signal.bundle(set(names) - {"s1_uehara_lamp_main_V1_green"})
    with pytest.raises(ValueError, match="24"):
        signal.bundle(set(names) | {"s1_uehara_lamp_main_V1_blue"})


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_removes_only_the_matching_street_light(ending):
    raw = ending.join([b"[LIGHT_SERIES_...]", b"DESCRIPTION=ENV_STREET", b"POSITION_0=1,2,3",
                       b"POSITION_1=4,5,6", b"POSITION_2=7,8,9", b"", b"[LIGHT_42]",
                       b"POSITION_1=4,5,6", b""])
    expected = raw.replace(b"POSITION_1=4,5,6" + ending, b"", 1).replace(
        b"POSITION_2=7,8,9", b"POSITION_1=7,8,9", 1)
    assert signal.remove_street_position(raw, [4, 5, 6]) == expected
    with pytest.raises(ValueError, match="旧柱"):
        signal.remove_street_position(raw, [1, 3, 5])


def test_double_sided_legacy_light_requires_both_windings():
    import numpy as np

    face = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]
    expected = np.array([face, face[::-1]])
    assert signal.exact_faces(np.roll(expected[::-1], 1, axis=1), expected)
    assert not signal.exact_faces(np.array([face, face]), expected)
    changed = expected.copy()
    changed[0, 0, 0] = .01
    assert not signal.exact_faces(changed, expected)


def test_original_signal_generator_keeps_fujidana_and_2100m():
    selected, rest = signal.source_signals()
    wanted = signal.legacy_geometry(rest)
    rows = selected + rest
    meshes = signal.town_objects.signal_meshes(rows, lambda x, y: x * 0 + 150, prefix="s3_signal")
    expected = signal.town_objects.signal_meshes(rest, lambda x, y: x * 0 + 150, prefix="s3_signal")
    assert len(wanted) == len(meshes) == len(expected) == 4
    for actual, survivor in zip(meshes, expected, strict=True):
        assert actual[0] == survivor[0]
        assert (actual[1] == survivor[1]).all() and (actual[2] == survivor[2]).all()
