"""morpha.algorithms.hierarchy checked against definitions."""

from __future__ import annotations

import numpy as np
import pytest

from morpha import GlobalException, from_numpy
from morpha.algorithms.flatzones.gray.GrayQFZSoille import GrayQFZSoille
from morpha.algorithms.hierarchy import (
    AlphaTree,
    ComponentTree,
    MaxTree,
    MinTree,
    OmegaTree,
    TreeOfShapes,
    WatershedHierarchy,
)

BUILDERS = [MaxTree, MinTree, AlphaTree, OmegaTree, TreeOfShapes, WatershedHierarchy]


def random_image(seed=0, shape=(9, 12), levels=6):
    return (np.random.default_rng(seed).integers(0, levels, shape) * 40).astype(np.uint8)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (7, 8)])
def test_structure(builder, shape):
    f = random_image(shape=shape)
    tree = builder.invoke(from_numpy(f))
    assert isinstance(tree, ComponentTree)
    assert tree.leaves == f.size
    assert np.all(tree.parent[:-1] > np.arange(tree.size - 1))
    assert tree.parent[tree.root] == tree.root
    assert tree.area()[tree.root] == f.size
    assert tree.members(tree.root).all()


@pytest.mark.parametrize("builder", [MaxTree, MinTree, TreeOfShapes])
def test_unfiltered_reconstruction_is_the_input(builder):
    f = random_image()
    out = builder.invoke(from_numpy(f)).reconstruct().to_numpy()
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, f)


def test_attributes_match_their_definitions():
    f = random_image(3)
    tree = MaxTree.invoke(from_numpy(f))
    area, mean, variance = tree.area(), tree.mean(), tree.variance()
    width, height = tree.extent()
    contrast = tree.height()
    for n in range(tree.size):
        mask = tree.members(n)
        ys, xs = np.nonzero(mask)
        assert area[n] == mask.sum()
        assert mean[n] == pytest.approx(f[mask].mean())
        assert variance[n] == pytest.approx(f[mask].astype(float).var(), abs=1e-8)
        assert (width[n], height[n]) == (np.ptp(xs) + 1, np.ptp(ys) + 1)
        assert contrast[n] == f[mask].max() - tree.altitude[n]


def test_increasing_filter_is_an_opening_under_every_rule():
    f = random_image(4)
    tree = MaxTree.invoke(from_numpy(f))
    keep = tree.area() >= 5
    direct = tree.reconstruct(keep).to_numpy()
    assert np.all(direct <= f) and np.any(direct < f)
    for rule in ("min", "max"):
        np.testing.assert_array_equal(tree.reconstruct(keep, rule).to_numpy(), direct)
    again = MaxTree.invoke(from_numpy(direct))
    np.testing.assert_array_equal(again.reconstruct(again.area() >= 5).to_numpy(), direct)


def test_rules_on_a_nested_peak():
    # Levels 0 < 10 < 20; only the middle component is rejected.
    f = np.array([[0, 10, 20, 10, 0]], dtype=np.uint8)
    tree = MaxTree.invoke(from_numpy(f))
    keep = tree.area() != 3
    expected = {
        "direct": [0, 0, 20, 0, 0],
        "min": [0, 0, 0, 0, 0],
        "max": [0, 10, 20, 10, 0],
        "subtractive": [0, 0, 10, 0, 0],
    }
    for rule, row in expected.items():
        assert tree.reconstruct(keep, rule).to_numpy()[0].tolist() == row, rule


def test_tree_of_shapes_is_self_dual():
    f = random_image(5)
    one = TreeOfShapes.invoke(from_numpy(f))
    two = TreeOfShapes.invoke(from_numpy(255 - f))

    def shapes(tree, altitude):
        return {(tree.members(n).tobytes(), altitude[n]) for n in range(tree.leaves, tree.size)}

    assert shapes(one, one.altitude) == shapes(two, 255 - two.altitude)


@pytest.mark.parametrize("omega", [0, 40, 80, 120, 200])
def test_omega_cut_matches_constrained_quasi_flat_zones(omega):
    f = random_image(6)
    ours = OmegaTree.invoke(from_numpy(f)).cut(omega).to_numpy()
    theirs = GrayQFZSoille.invoke(from_numpy(f), omega, omega).to_numpy()
    pairs = set(zip(ours.ravel().tolist(), theirs.ravel().tolist()))
    assert len(pairs) == len(np.unique(ours)) == len(np.unique(theirs))


def test_cut_labels_and_colour():
    f = np.zeros((2, 4, 3), np.uint8)
    f[:, 2:, 1] = 100
    tree = AlphaTree.invoke(from_numpy(f))
    assert tree.cut(99).to_numpy().tolist() == [[0, 0, 1, 1], [0, 0, 1, 1]]
    assert tree.cut(100).to_numpy().max() == 0
    assert tree.mean()[tree.root].tolist() == [0.0, 50.0, 0.0]


@pytest.mark.parametrize(
    "call",
    [
        lambda: MaxTree.invoke(from_numpy(np.zeros((2, 2, 3), np.uint8))),
        lambda: MaxTree.invoke(from_numpy(np.zeros((2, 2), np.uint8)), 6),
        lambda: MaxTree.invoke(from_numpy(np.array([[np.nan, 1.0]]))),
        lambda: WatershedHierarchy.invoke(from_numpy(random_image()), "perimeter"),
        lambda: MaxTree.invoke(from_numpy(random_image())).cut(1),
        lambda: MaxTree.invoke(from_numpy(random_image())).reconstruct(None, "median"),
        lambda: MaxTree.invoke(from_numpy(random_image())).reconstruct([True]),
    ],
)
def test_rejects(call):
    with pytest.raises(GlobalException):
        call()
