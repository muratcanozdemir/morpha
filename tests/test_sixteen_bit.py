"""``levels=65536`` keeps every value of 16-bit data."""

import numpy as np
import pytest

from morpha import GlobalException
from morpha.algorithms.hierarchy import MaxTree
from morpha.algorithms.histogram import Equalization, Histogram
from morpha.algorithms.mm.gray.connected import GAreaClosing, GAreaOpening
from morpha.algorithms.segmentation import Otsu, OtsuThreshold

RNG = np.random.default_rng(0)
BYTES = RNG.integers(0, 256, (20, 30)).astype(np.uint8)
# Values that differ only below 8-bit precision.
FINE = (30000 + RNG.integers(0, 100, (20, 30))) / 65535


def test_histogram_counts_every_level():
    counts = np.array(Histogram.invoke(FINE, False, 65536))
    assert counts.size == 65536
    assert np.array_equal(
        counts, np.bincount(np.rint(FINE.ravel() * 65535).astype(int), minlength=65536)
    )


def test_otsu_separates_close_classes():
    image = np.where(RNG.random((20, 30)) < 0.5, 30000, 30100) / 65535
    assert 30000 < Otsu.invoke(image, 65536) <= 30100
    assert np.array_equal(OtsuThreshold.invoke(image, 65536), image > 30050 / 65535)


@pytest.mark.parametrize("levels", [2, 16, 256, 65536])
def test_otsu_matches_its_definition(levels):
    image = RNG.random((9, 8)) ** 2
    values = np.rint(image.ravel() * (levels - 1)).astype(int)
    candidates = np.unique(values)[1:]
    variances = [
        (values < t).sum()
        * (values >= t).sum()
        * (values[values < t].mean() - values[values >= t].mean()) ** 2
        for t in candidates
    ]
    level = Otsu.invoke(image, levels)
    assert (values >= level).sum() == (values >= candidates[np.argmax(variances)]).sum()


def test_equalization_orders_fine_values():
    result = Equalization.invoke(FINE, 65536)
    order = np.argsort(FINE, axis=None)
    assert np.all(np.diff(result.ravel()[order]) >= 0)
    assert np.unique(result).size == np.unique(FINE).size


@pytest.mark.parametrize("operator", [GAreaOpening, GAreaClosing])
@pytest.mark.parametrize("area", [0, 5, 40, 600, 601])
def test_area_filters_agree_with_the_byte_version(operator, area):
    expected = operator.invoke(BYTES, area)
    result = operator.invoke(BYTES / 255, area, 65536)
    assert np.allclose(result, expected / 255, atol=1e-12)


def test_area_opening_keeps_fine_values():
    tree = MaxTree.invoke(FINE)
    expected = tree.reconstruct(tree.area() >= 4).to_numpy()
    result = GAreaOpening.invoke(FINE, 4, 65536)
    assert np.allclose(result, expected, atol=1e-12)
    assert np.unique(result).size > 2


@pytest.mark.parametrize("levels", [1, 65537])
def test_levels_out_of_range(levels):
    with pytest.raises(GlobalException, match="levels"):
        Histogram.invoke(BYTES, False, levels)


def test_values_outside_the_unit_range():
    with pytest.raises(GlobalException):
        Histogram.invoke(FINE + 1.0, False, 65536)
