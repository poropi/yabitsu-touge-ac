import numpy as np
from shapely.geometry import box

from yabitsu import dress_parts, kn5, kn5_patch, nagoki_legacy_poles
from yabitsu.manifest import Manifest


def test_replaces_only_near_poles_and_preserves_wires_crossing_scope(tmp_path):
    model = Manifest(tmp_path)
    model.add_material("pole", color=(.5, .5, .5))
    model.add_material("wire", color=(.12, .12, .12), two_sided=True)
    points = [(x, 0., 0.) for x in (0., 20., 40., 60.)]
    model.add_mesh("dress", "dress_poles_00", *dress_parts.pole_mesh(points), "pole")
    model.add_mesh("dress", "dress_wires_00", *dress_parts.wire_mesh(points, n_wires=2), "wire")
    model.add_mesh("dress", "other_pole", *dress_parts.pole_mesh([points[1]]), "pole")
    before_path = kn5.write_from_manifest(model.save(), "dress", tmp_path / "before.kn5")
    after_path = tmp_path / "after.kn5"
    scope = box(-2., -2., 49., 2.)
    replacements = {"near": (20.4, 0.), "overlap": (40., 0.), "outside": (60., 0.)}
    with kn5_patch.open_flat(before_path) as before:
        edits, report = nagoki_legacy_poles.changes(before, replacements, scope)
        assert [row["new_pole"] for row in report["removed_poles"]] == ["near", "overlap"]
        assert [row["ends_xy"] for row in report["removed_spans"]] == [
            [[0., 0.], [20., 0.]], [[20., 0.], [40., 0.]],
        ]
        before.patch(after_path, edits)
        kn5_patch.verify_patch(before, after_path, edits)
        with kn5_patch.open_flat(after_path) as after:
            for name, kept in {"dress_poles_00": np.r_[0:9, 27:45, 63:72],
                               "dress_wires_00": np.r_[48:72, 120:144],
                               "dress_wires_00_back": np.r_[48:72, 120:144]}.items():
                v, f = before.nodes[name].mesh(before.data)
                new_v, new_f = after.nodes[name].mesh(after.data)
                assert new_v.tobytes() == v.tobytes()
                assert new_f.tobytes() == f[kept].tobytes()
            assert after.raw(after.nodes["other_pole"]) == before.raw(before.nodes["other_pole"])
