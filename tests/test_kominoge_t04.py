import numpy as np
from PIL import Image

from yabitsu import kn5, kn5_patch
from yabitsu.kominoge_t04_intersections import intersects
from yabitsu.kominoge_t04_placement import Height
from yabitsu.manifest import Manifest


def test_ground_uses_top_layer_and_interpolates_a_sloping_triangle():
    lower = np.array([[0., 0., 2.], [3., 0., 2.], [0., 3., 2.]])
    upper = lower + [[0., 0., 1.], [0., 0., 2.], [0., 0., 1.]]
    height = Height(np.stack([lower, upper]))
    values = height([[.75, .75], [2., 0.], [2., 2.]])
    np.testing.assert_allclose(values, [3.25, 3.6666667, np.nan])


def test_roadside_contact_distinguishes_a_crossing_from_an_overhead_part():
    road = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]])
    wall = np.array([[[.5, 0., -1.], [.5, 0., 1.], [.5, 1., 1.]]])
    assert intersects(road, wall)
    assert not intersects(road, wall + [0., 0., 2.])
    assert not intersects(road, wall + [2., 0., 0.])


def test_normal_map_is_registered_alongside_the_unchanged_color_pixels(tmp_path):
    manifest = Manifest(tmp_path)
    color = Image.new("RGBA", (4, 4), (17, 42, 53, 255))
    normal = Image.new("RGBA", (4, 4), (127, 127, 255, 255))
    (tmp_path / "base.dds").write_bytes(kn5.dds_bytes(color))
    (tmp_path / "bump.dds").write_bytes(kn5.dds_bytes(normal))
    manifest.add_material("stone", texture="base.dds", normal_texture="bump.dds")
    manifest.add_mesh("test", "wall", [[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]],
                      [[0, 0], [1, 0], [0, 1]], "stone")
    path = kn5.write_from_manifest(manifest.save(), "test", tmp_path / "test.kn5")
    with kn5_patch.open_flat(path) as model:
        assert model.diffuse_textures == ["base.dds"]
        assert model.normal_textures == ["bump.dds"]
        for name in model.textures:
            start, stop = model.texture_ranges[name]
            assert model.data[start:stop] == (tmp_path / name).read_bytes()
