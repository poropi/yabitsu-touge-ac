import numpy as np

from yabitsu import s1_signals as signals


def test_all_legacy_s1_signals_are_marked_for_replacement():
    rows = signals.roadside.read_json(signals.config.DATA_MANUAL / "s3_objects.json")["signals"]
    original = [{k: v for k, v in row.items() if k != "replacement"} for row in rows]
    signals.mark_replacements(original)
    assert original == rows
    selected = [row for row in rows if row.get("replacement") == signals.roadside.GROUP]
    assert len(selected) == len(rows) == 16
    assert sum("s=21" in row["note"] for row in selected) == 4


def test_column_transform_keeps_radii_and_all_relative_vectors():
    pose = signals.Pose(np.array([10., 20., 3.]), np.array([101., 102., 99.]), 90.)
    xyz = np.array([[10., 20., 3.], [10., 22., 3.], [11., 20., 7.]])
    np.testing.assert_allclose(pose.world(xyz), [[101, 102, 99], [103, 102, 99], [101, 101, 103]])
    np.testing.assert_allclose(pose.local(pose.world(xyz)), xyz)


def test_two_sites_have_disjoint_lamps_and_same_phase_table():
    uehara, fujidana = signals.JUNCTIONS
    a, b = signals.lamp_names(uehara), signals.lamp_names(fujidana)
    assert len(a) == 24 and len(b) == 30 and set(a).isdisjoint(b)
    assert "heads = {'V1', 'V2', 'V4'}" in signals.bundle(uehara, a)
    script = signals.bundle(fujidana, b)
    assert "return time + 33000" in script
    assert "seconds = 24" in script and "ksEmissive" in script
