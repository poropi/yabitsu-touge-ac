from pathlib import Path

import numpy as np
import pytest

from yabitsu.forest_light import CATALOG, load_assets
from yabitsu.plants_std_p12_g1 import NearTrees


def asset_models():
    return load_assets(CATALOG)[0]


@pytest.mark.parametrize("family", ["sugi", "hinoki", "broadleaf"])
@pytest.mark.parametrize("variant", ["a", "b"])
def test_tree_variant_recovers_baked_translation_yaw_and_scale(family, variant):
    old = asset_models()
    model = "near_" + family + "_" + variant
    v = old[model]
    # At course coordinates the KN5 float32 positions are less precise than
    # local model vertices. A/B needles can share identical UVs.
    angle, scale, root = 1.13, 1.72, np.array([1140.3, 9880.29, 302.14])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    world = (v.verts @ rotation.T * scale + root).astype("<f4")
    recover = NearTrees(old, Path(CATALOG).parents[2] / "plants_std/export")
    inferred = list(recover.decode(world, v.uvs, v.faces))
    assert len(inferred) == 1
    item = inferred[0]
    assert item.name == model
    np.testing.assert_allclose(item.root, root, atol=.0005)
    np.testing.assert_allclose(item.transform, rotation.T * scale, atol=.0001)
    assert item.faces == len(v.faces)


def test_fully_pruned_tree_stays_pruned_when_batched_with_active_tree():
    old = asset_models()
    v = old["near_broadleaf_b"]
    recover = NearTrees(old, Path(CATALOG).parents[2] / "plants_std/export")
    points = np.vstack([v.verts + [20, 30, 50], v.verts + [-20, -30, 60]])
    items = list(recover.decode(points, np.tile(v.uvs, (2, 1)), v.faces + len(v.verts)))
    assert [item.faces for item in items] == [0, len(v.faces)]
    assert [item.name for item in items] == ["near_broadleaf_b"] * 2
